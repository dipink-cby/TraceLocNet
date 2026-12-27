"""一阶段公共工具：随机种子、方向场掩膜后处理、批次前向、日志与断点读写。"""

import argparse
from contextlib import nullcontext
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .Trace_Net import TraceNet
from .loader import DirectionDataset, fixed_sample_seeds
from .loss_metrics import (
    DEFAULT_DIRECTION_COS_WEIGHT,
    DEFAULT_DIRECTION_WEIGHT,
    DEFAULT_MASK_DICE_WEIGHT,
    MASK_DICE_SMOOTH,
    direction_angle_totals,
    joint_direction_loss,
)


__all__ = [
    "MODEL_MODE",
    "MODEL_VARIANT",
    "set_seed",
    "resolve_device",
    "split_direction_output",
    "direction_mask_scores",
    "apply_direction_mask",
    "format_metric",
    "show_metrics",
    "make_loader",
    "forward_direction_batch",
    "save_checkpoint",
    "load_checkpoint",
    "build_model",
]

MODEL_MODE = "direction_mask"
MODEL_VARIANT = "residual_global_attn_decoupled"


def set_seed(seed):
    """固定 Python、NumPy 与 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_name="auto"):
    """解析运行设备（auto / cpu / cuda / cuda:0）。"""
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


def split_direction_output(prediction):
    """将 [B, 3, H, W] 拆分为方向场 [B, 2, H, W] 和掩膜 logits [B, H, W]。"""
    return prediction[:, :2], prediction[:, 2]


def direction_mask_scores(mask_logits):
    """以 FP32 计算 Sigmoid 置信度得分。"""
    return torch.sigmoid(mask_logits.float())


@torch.no_grad()
def apply_direction_mask(uv, mask_scores, outdoor_mask, *, threshold):
    """返回阈值过滤后的方向场与室外硬掩膜（供测试可视化与评估使用）。"""
    hard_mask = outdoor_mask & (mask_scores >= float(threshold))
    filtered_uv = uv.masked_fill(~hard_mask.unsqueeze(1), 0.0)
    return filtered_uv, hard_mask


def format_metric(value):
    return f"{value:.6f}" if value is not None else "n/a"


def show_metrics(phase, metrics):
    names = (
        "loss", "objective_loss", "total_loss",
        "direction_loss", "direction_cos_loss", "direction_weighted_loss",
        "mask_bce_loss", "mask_dice_loss", "mask_combined_loss", "los_mse", "diff_mse",
        "los_angle_deg", "diff_angle_deg", "los_angle_p90_deg", "diff_angle_p90_deg",
        "threshold", "mask_iou", "mask_precision", "los_retention_rate",
        "diff_retention_rate", "outdoor_m0_residual_rate",
    )
    parts = [f"{name}={format_metric(metrics[name])}" for name in names if name in metrics]
    print(
        f"{phase} {' '.join(parts)} | valid_images={metrics['valid_images']} "
        f"skipped_batches={metrics.get('skipped_batches', 0)}",
        flush=True,
    )


def make_loader(args, phase, device):
    dataset = DirectionDataset(
        phase=phase,
        data_root=args.data_root,
        building_dir=args.building_dir,
        direction_dir=args.direction_dir,
        los_dir=args.los_dir,
        map_count=args.map_count,
        split_seed=args.split_seed,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=phase == "train",
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        generator=torch.Generator().manual_seed(args.train_seed),
    )


def forward_direction_batch(model, sampler, batch, device, *, pos_weight,
                            fixed_seed=None, compute_angles=False, use_amp=False,
                            mask_accumulator=None,
                            mask_dice_weight=DEFAULT_MASK_DICE_WEIGHT,
                            direction_weight=DEFAULT_DIRECTION_WEIGHT,
                            direction_cos_weight=DEFAULT_DIRECTION_COS_WEIGHT):
    """执行一次前向推理，返回预测张量、联合损失与批次累计统计量。"""
    seeds = (
        fixed_sample_seeds(batch["map_id"], batch["tx_id"], seed=fixed_seed)
        if fixed_seed is not None else None
    )
    rss = batch["signal"].to(device, non_blocking=True)
    building = batch["building"].to(device, non_blocking=True)
    sparse_rss, _ = sampler.sparse_rss(rss, building, seeds=seeds)

    amp_context = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
    with amp_context:
        prediction = model(sparse_rss, building)

    target_uv = batch["uv"].to(device, non_blocking=True)
    m = batch["m"].to(device, non_blocking=True)
    los_mask = batch["los_mask"].to(device, non_blocking=True)
    outdoor_mask = batch["outdoor_mask"].to(device, non_blocking=True)
    pred_uv, mask_logits = split_direction_output(prediction)

    loss, totals = joint_direction_loss(
        pred_uv, target_uv, m, los_mask, mask_logits, outdoor_mask,
        pos_weight=pos_weight,
        mask_dice_weight=mask_dice_weight,
        direction_weight=direction_weight,
        direction_cos_weight=direction_cos_weight,
    )
    if compute_angles:
        totals.update(direction_angle_totals(pred_uv, target_uv, m, los_mask))
    if mask_accumulator is not None:
        mask_accumulator.update(direction_mask_scores(mask_logits), m, los_mask, outdoor_mask)

    if loss is not None and not torch.isfinite(loss.detach()).item():
        raise FloatingPointError(f"Non-finite loss for samples {batch['name']}")
    return prediction, loss, totals


def save_checkpoint(path, model, epoch, config, val_metrics, selection):
    """原子保存一阶段检查点（含权重、配置与验证指标）。"""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    try:
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "config": config,
            "val_metrics": val_metrics,
            "mask_threshold": val_metrics["threshold"],
            "selection": selection,
        }, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(args):
    """读取一阶段 TraceNet（S1-v3）检查点并合并命令行覆盖项。"""
    path = args.checkpoint.expanduser().resolve(strict=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"].copy()

    config["direction_weight"] = float(config.get("direction_weight", DEFAULT_DIRECTION_WEIGHT))
    config["direction_cos_weight"] = float(config.get("direction_cos_weight", DEFAULT_DIRECTION_COS_WEIGHT))
    config["mask_dice_weight"] = float(config.get("mask_dice_weight", DEFAULT_MASK_DICE_WEIGHT))
    config["mask_dice_smooth"] = float(config.get("mask_dice_smooth", MASK_DICE_SMOOTH))
    config["mask_loss_type"] = "bce_soft_dice" if config["mask_dice_weight"] > 0.0 else "bce"
    config.setdefault("model_arch", "trace_net")
    config.setdefault("model_variant", MODEL_VARIANT)

    if args.data_root is not None:
        config["data_root"] = args.data_root
    for field in ("building_dir", "direction_dir", "los_dir"):
        override = getattr(args, field)
        if override is not None or args.data_root is not None:
            config[field] = override
    for field in ("batch_size", "num_workers"):
        override = getattr(args, field)
        if override is not None:
            config[field] = override
    return path, checkpoint, argparse.Namespace(**config)


def build_model(checkpoint, config):
    """按检查点配置构造 TraceNet 并加载权重。"""
    model = TraceNet(
        sample_num=config.sample_num,
        image_size=getattr(config, "image_size", 256),
        mode=config.model_mode,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model