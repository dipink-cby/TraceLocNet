"""二阶段公共工具：一阶段冻结封装、软门控方向场输入构造、指标统计与断点读写。"""

import hashlib
import json
from pathlib import Path, PureWindowsPath
import random

import numpy as np
import torch
import torch.nn as nn

from .Trace_Net import TraceNet
from .loader import fixed_sample_seeds
from .stage2 import MODEL_TYPE, GeoLocNet


__all__ = [
    "EXPERIMENT",
    "DIRECTION_MODE",
    "METRIC_KEYS",
    "set_seed",
    "resolve_device",
    "write_json",
    "save_torch",
    "checkpoint_sha256",
    "distance_metrics",
    "print_metrics",
    "split_direction_output",
    "direction_mask_scores",
    "apply_soft_direction_mask",
    "Frozen",
    "prepare_localization_inputs",
    "dataset_directory",
    "read_run_info",
    "load_stage1",
    "load_regressor",
]

EXPERIMENT = "predicted_direction_field_input"
DIRECTION_MODE = "soft"
METRIC_KEYS = ("mean_px", "median_px", "p90_px", "s5px_pct", "s10px_pct", "s20px_pct")


def set_seed(seed):
    """固定 Python、NumPy 与 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(device_name="auto"):
    """解析运行设备（auto / cpu / cuda / cuda:0）。"""
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)


def save_torch(path, value):
    """原子写入 PyTorch 权重文件，避免中断留下损坏文件。"""
    path = Path(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(value, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distance_metrics(errors):
    return {
        "mean_px": float(errors.mean()),
        "median_px": float(np.median(errors)),
        "p90_px": float(np.percentile(errors, 90)),
        "s5px_pct": float(100 * (errors <= 5).mean()),
        "s10px_pct": float(100 * (errors <= 10).mean()),
        "s20px_pct": float(100 * (errors <= 20).mean()),
    }


def print_metrics(label, metrics):
    print(
        f"{label}: Mean={metrics['mean_px']:.3f}px, "
        f"Median={metrics['median_px']:.3f}px, P90={metrics['p90_px']:.3f}px, "
        f"S@5px={metrics['s5px_pct']:.2f}%, S@10px={metrics['s10px_pct']:.2f}%, "
        f"S@20px={metrics['s20px_pct']:.2f}%"
    )


def split_direction_output(prediction):
    """将 [B, 3, H, W] 拆分为方向场 [B, 2, H, W] 与掩膜 logits [B, H, W]。"""
    return prediction[:, :2], prediction[:, 2]


def direction_mask_scores(mask_logits):
    """以 FP32 计算 Sigmoid 置信度得分。"""
    return torch.sigmoid(mask_logits.float())


@torch.no_grad()
def apply_soft_direction_mask(uv, mask_scores, outdoor_mask):
    """按室外掩膜与连续概率权重 p 对方向场进行软门控调制（保持纯 4 通道输入）。"""
    weights = mask_scores.clamp(0.0, 1.0).masked_fill(~outdoor_mask, 0.0)
    return uv * weights.unsqueeze(1).to(dtype=uv.dtype)


class Frozen(nn.Module):
    """加载一阶段 TraceNet（S1-v3）权重，并保持参数冻结与评估模式。"""

    def __init__(self, model, checkpoint_path, checkpoint):
        super().__init__()
        self.checkpoint_path = Path(checkpoint_path)
        self.config = dict(checkpoint.get("config", {}))
        self.epoch = checkpoint.get("epoch")
        self.mask_threshold = checkpoint.get("mask_threshold")
        self.model_arch = self.config.get("model_arch", "trace_net")
        self.model_variant = self.config.get("model_variant", "residual_global_attn_decoupled")

        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state, strict=True)
        self.model = model.requires_grad_(False)
        self.eval()

    @classmethod
    def from_direction_checkpoint(cls, checkpoint_path):
        path = Path(checkpoint_path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        model = TraceNet(
            sample_num=config["sample_num"],
            image_size=config.get("image_size", 256),
            mode=config.get("model_mode", "direction_mask"),
        )
        return cls(model, path, checkpoint)

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


@torch.no_grad()
def prepare_localization_inputs(stage1, sampler, batch, device, *, sampling_epoch=0):
    """生成两阶段共用的稀疏 RSS 观测与软门控调制后的方向场 U/V。"""
    signal = batch["signal"].to(device, non_blocking=True)
    building = batch["building"].to(device, non_blocking=True)
    outdoor = batch["outdoor_mask"].to(device, non_blocking=True)
    seeds = fixed_sample_seeds(
        batch["map_id"], batch["tx_id"], seed=stage1.config["sample_seed"] + sampling_epoch,
    )
    sparse, indices = sampler.sparse_rss(signal, building, seeds=seeds)
    uv, logits = split_direction_output(stage1(sparse, building))
    uv = apply_soft_direction_mask(uv, direction_mask_scores(logits), outdoor)
    return sparse, building, uv, indices


def dataset_directory(override, saved_path, saved_root, data_root):
    """数据集迁移至新机器时，按相对路径自动重定向子目录。"""
    if override is not None:
        return override
    if data_root != Path(saved_root).expanduser().resolve():
        try:
            relative = PureWindowsPath(saved_path).relative_to(PureWindowsPath(saved_root))
        except ValueError:
            pass
        else:
            return data_root.joinpath(*relative.parts)
    return Path(saved_path).expanduser()


def read_run_info(run_dir):
    """读取二阶段训练目录中的 run_info.json。"""
    path = Path(run_dir) / "run_info.json"
    with path.open(encoding="utf-8") as file:
        run_info = json.load(file)
    run_info.setdefault("precision", "FP32")
    run_info.setdefault("amp", False)
    run_info.setdefault("head_type", MODEL_TYPE)
    run_info.setdefault("direction_mode", DIRECTION_MODE)
    return run_info


def load_stage1(checkpoint_override, run_info, device):
    """按 run_info 核对并加载对应的一阶段冻结模型。"""
    path = (checkpoint_override or Path(run_info["stage1_checkpoint"])).expanduser().resolve()
    if checkpoint_sha256(path) != run_info["stage1_checkpoint_sha256"]:
        raise ValueError(f"{path}: stage-one checkpoint sha256 does not match run_info.json.")
    return Frozen.from_direction_checkpoint(path).to(device).eval()


def load_regressor(model_path, run_info, device):
    """加载二阶段 GeoLocNet（S2-v8）回归器权重。"""
    model_path = Path(model_path)
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model = GeoLocNet(
        inputs=4,
        image_size=run_info["image_size"],
        sample_num=run_info["sample_num"],
    )
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    epoch = state.get("global_epoch", state.get("epoch"))
    best_summary = model_path.with_name("best_summary.json")
    if epoch is None and model_path.name == "Best_Model.pt" and best_summary.is_file():
        with best_summary.open(encoding="utf-8") as file:
            epoch = json.load(file).get("global_epoch")
    return model.to(device).eval(), epoch