"""一阶段方向场与有效区域掩膜训练入口（TraceNet S1-v3）。

默认自动加载 configs/default.json（也可通过 --config 指定），
命令行显式传入的参数优先级高于配置文件。
"""

import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm

from core.Trace_Net import TraceNet
from core.loader import RandomMaskingGenerator
from core.loss_metrics import (
    DEFAULT_DIRECTION_COS_WEIGHT,
    DEFAULT_DIRECTION_WEIGHT,
    DEFAULT_MASK_DICE_WEIGHT,
    DEFAULT_MASK_THRESHOLDS,
    MASK_DICE_SMOOTH,
    MaskThresholdAccumulator,
    select_mask_threshold,
    summarize_joint_metrics,
)
from core.utils import (
    MODEL_MODE,
    MODEL_VARIANT,
    forward_direction_batch,
    make_loader,
    resolve_device,
    save_checkpoint,
    set_seed,
    show_metrics,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "configs" / "default.json"
MONITOR_THRESHOLD = 0.5


def _short_metric(value):
    return f"{value:.4f}" if value is not None else "n/a"


def parse_args():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config", type=Path,
        help="JSON 配置文件路径；未指定时自动加载 configs/default.json",
    )
    pre_args, _ = pre_parser.parse_known_args()

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre_parser])
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--building-dir", help="建筑图目录，默认由 loader 查找")
    parser.add_argument("--direction-dir", help="方向标签目录，默认 data/direction")
    parser.add_argument("--los-dir", help="逐像素 LoS 掩码目录，默认由 loader 查找")
    parser.add_argument("--map-count", type=int, default=700)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--sample-seed", type=int, default=42, help="验证及测试的固定采样种子")
    parser.add_argument("--sample-num", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-step", type=int, default=24, help="学习率衰减步长（默认第 25 轮起衰减）")
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--direction-weight", type=float, default=DEFAULT_DIRECTION_WEIGHT, help="方向总损失权重")
    parser.add_argument("--direction-cos-weight", type=float, default=DEFAULT_DIRECTION_COS_WEIGHT, help="方向余弦角度损失权重")
    parser.add_argument("--mask-dice-weight", type=float, default=DEFAULT_MASK_DICE_WEIGHT, help="室外 Soft Dice 损失权重")
    parser.add_argument("--min-los-retention", type=float, default=0.95)
    parser.add_argument("--min-diff-retention", type=float, default=0.95)
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False, help="是否在 CUDA 上启用混合精度")
    parser.add_argument("--out-dir", help="训练结果目录，默认在 results 下新建")
    parser.add_argument("--log-every", type=int, default=100, help="进度条每隔多少批更新一次指标")

    config_file = pre_args.config
    if config_file is None and DEFAULT_CONFIG_PATH.is_file():
        config_file = DEFAULT_CONFIG_PATH
    loaded_config_path = None
    if config_file is not None:
        loaded_config_path = Path(config_file).expanduser().resolve()
        with loaded_config_path.open(encoding="utf-8") as file:
            parser.set_defaults(**json.load(file))

    args = parser.parse_args()
    args.config = str(loaded_config_path) if loaded_config_path is not None else None
    return args


def run_epoch(model, sampler, loader, device, *, phase, sample_seed,
              pos_weight, epoch, epochs, optimizer=None, scaler=None,
              use_amp=False, log_every=100, mask_dice_weight=DEFAULT_MASK_DICE_WEIGHT,
              direction_weight=DEFAULT_DIRECTION_WEIGHT,
              direction_cos_weight=DEFAULT_DIRECTION_COS_WEIGHT):
    training = optimizer is not None
    model.train(training)
    totals = {}
    skipped = 0
    fixed_seed = None if training else sample_seed
    mask_accumulator = None if training else MaskThresholdAccumulator()
    loss_keys = (
        "loss_sum", "direction_cos_loss_sum", "direction_cos_weighted_loss_sum",
        "direction_weighted_loss_sum", "valid_images",
        "mask_loss_sum", "mask_weight_sum",
        "mask_dice_loss_sum", "mask_dice_images", "mask_dice_weighted_loss_sum",
    )

    with tqdm(
        loader, desc=f"Ep {epoch}/{epochs} {phase}", unit="batch",
        ncols=100, ascii=True, mininterval=1.0,
    ) as progress, torch.set_grad_enabled(training):
        for step, batch in enumerate(progress, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            _, loss, batch_totals = forward_direction_batch(
                model, sampler, batch, device,
                fixed_seed=fixed_seed,
                pos_weight=pos_weight,
                compute_angles=not training,
                use_amp=use_amp,
                mask_accumulator=mask_accumulator,
                mask_dice_weight=mask_dice_weight,
                direction_weight=direction_weight,
                direction_cos_weight=direction_cos_weight,
            )
            if loss is None:
                skipped += 1
            elif training:
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

            for key, value in batch_totals.items():
                totals[key] = totals.get(key, 0) + value.detach()
            if log_every and (step == 1 or step == len(loader) or step % log_every == 0):
                running = summarize_joint_metrics({key: totals[key] for key in loss_keys if key in totals})
                progress.set_postfix(
                    obj=_short_metric(running["objective_loss"]),
                    dir=_short_metric(running["direction_loss"]),
                    cos=_short_metric(running["direction_cos_loss"]),
                    bce=_short_metric(running["mask_bce_loss"]),
                    dice=_short_metric(running["mask_dice_loss"]),
                    refresh=False,
                )

    metrics = summarize_joint_metrics(totals)
    metrics["skipped_batches"] = skipped
    return metrics, mask_accumulator.summarize() if mask_accumulator is not None else []


def train(args, model, sampler, device, scaler):
    print("Indexing the training and validation samples.", flush=True)
    train_loader = make_loader(args, "train", device)
    val_loader = make_loader(args, "val", device)
    print(f"Samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default_name = f"trace_{MODEL_VARIANT}_dpm_{args.sample_num}_{stamp}"
    output = Path(args.out_dir) if args.out_dir else Path("results") / default_name
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")

    dataset = train_loader.dataset
    with tqdm(
        total=len(dataset), desc="Counting outdoor mask classes", unit="sample",
        ncols=100, ascii=True, mininterval=1.0,
    ) as progress:
        counts = dataset.count_mask_classes(on_sample_counted=progress.update)
    positive = counts["positive_pixels"]
    negative = counts["negative_pixels"]
    pos_weight = negative / positive

    print(f"Training outdoor pixels: m=1 {positive:,}, m=0 {negative:,}, pos_weight={pos_weight:.6f}", flush=True)
    print(f"Model: trace_net/{MODEL_VARIANT} (params={sum(p.numel() for p in model.parameters()):,})", flush=True)
    print(
        f"Objective: {args.direction_weight:g} * (MSE + {args.direction_cos_weight:g} * Cos) "
        f"+ BCE + {args.mask_dice_weight:g} * Soft Dice",
        flush=True,
    )

    config = {
        **vars(args),
        "model_mode": MODEL_MODE,
        "model_arch": "trace_net",
        "model_variant": MODEL_VARIANT,
        "image_size": 256,
        "device": str(device),
        "out_dir": str(output),
        "data_root": str(Path(args.data_root).resolve()),
        "building_dir": str(dataset.building_dir.resolve()),
        "direction_dir": str(dataset.direction_dir.resolve()),
        "los_dir": str(dataset.los_dir.resolve()),
        "mask_class_counts": counts,
        "mask_pos_weight": pos_weight,
        "mask_loss_type": "bce_soft_dice" if args.mask_dice_weight > 0.0 else "bce",
        "mask_dice_smooth": MASK_DICE_SMOOTH,
        "objective_metric": "objective_loss",
        "objective_formula": (
            "direction_weight * (direction_loss + direction_cos_weight * direction_cos_loss) "
            "+ mask_bce_loss + mask_dice_weight * mask_dice_loss"
        ),
        "mask_thresholds": DEFAULT_MASK_THRESHOLDS,
        "monitor_threshold": MONITOR_THRESHOLD,
        "best_model_metric": "val_objective_loss",
    }
    with (output / "config.json").open("x", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(f"Results directory: {output}", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)
    best_val_loss = math.inf
    best_epoch = 0
    best_threshold = None
    checkpoint_path = output / "best_model.pt"
    last_path = output / "last_model.pt"

    with (output / "history.csv").open("x", newline="", encoding="utf-8") as history, \
         (output / "threshold_metrics.csv").open("x", newline="", encoding="utf-8") as threshold_log:
        writer = None
        threshold_writer = None
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch}/{args.epochs}, lr={lr:g}", flush=True)
            train_metrics, _ = run_epoch(
                model, sampler, train_loader, device,
                phase="train", sample_seed=args.sample_seed,
                pos_weight=pos_weight, epoch=epoch, epochs=args.epochs,
                optimizer=optimizer, scaler=scaler, use_amp=args.amp,
                log_every=args.log_every,
                mask_dice_weight=args.mask_dice_weight,
                direction_weight=args.direction_weight,
                direction_cos_weight=args.direction_cos_weight,
            )
            val_metrics, threshold_rows = run_epoch(
                model, sampler, val_loader, device,
                phase="val", sample_seed=args.sample_seed,
                pos_weight=pos_weight, epoch=epoch, epochs=args.epochs,
                use_amp=args.amp, log_every=args.log_every,
                mask_dice_weight=args.mask_dice_weight,
                direction_weight=args.direction_weight,
                direction_cos_weight=args.direction_cos_weight,
            )
            selected = select_mask_threshold(
                threshold_rows,
                min_los_retention=args.min_los_retention,
                min_diff_retention=args.min_diff_retention,
            )
            monitor = next(row for row in threshold_rows if row["threshold"] == MONITOR_THRESHOLD)
            val_metrics.update(selected if selected is not None else monitor)
            val_loss = val_metrics["objective_loss"]
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite validation objective loss at epoch {epoch}")

            selection = {
                "metric": config["best_model_metric"],
                "value": val_loss,
                "retention_requirements_met": selected is not None,
            }
            show_metrics("train", train_metrics)
            show_metrics("val", val_metrics)

            updated = val_loss < best_val_loss
            if updated:
                best_val_loss, best_epoch = val_loss, epoch
                best_threshold = val_metrics["threshold"]
                save_checkpoint(checkpoint_path, model, epoch, config, val_metrics, selection)
                print(
                    f"Best model updated at epoch {epoch}, val_objective_loss={best_val_loss:.6f}, "
                    f"threshold={best_threshold:.2f}",
                    flush=True,
                )
            save_checkpoint(last_path, model, epoch, config, val_metrics, selection)

            row = {
                "epoch": epoch,
                "learning_rate": lr,
                "best_updated": int(updated),
                "retention_requirements_met": int(selection["retention_requirements_met"]),
                "seconds": round(time.perf_counter() - started, 3),
            }
            row.update({f"train_{key}": value for key, value in train_metrics.items()})
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
            if writer is None:
                writer = csv.DictWriter(history, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            history.flush()

            if threshold_writer is None:
                threshold_writer = csv.DictWriter(
                    threshold_log, fieldnames=["epoch", *threshold_rows[0]],
                )
                threshold_writer.writeheader()
            threshold_writer.writerows({"epoch": epoch, **r} for r in threshold_rows)
            threshold_log.flush()
            scheduler.step()

    print(
        f"Best epoch={best_epoch}, val_objective_loss={best_val_loss:.6f}, "
        f"threshold={best_threshold:.2f}, checkpoint={checkpoint_path}",
        flush=True,
    )


def main():
    args = parse_args()
    device = resolve_device(args.device)
    set_seed(args.train_seed)

    print(
        f"Device={device}, config={args.config or 'CLI defaults'}, "
        f"samples={args.sample_num}, batch_size={args.batch_size}, "
        f"dir_w={args.direction_weight:g}, cos_w={args.direction_cos_weight:g}, "
        f"dice_w={args.mask_dice_weight:g}, AMP={args.amp}",
        flush=True,
    )
    sampler = RandomMaskingGenerator(input_size=256, sample_number=args.sample_num)
    model = TraceNet(sample_num=args.sample_num, mode=MODEL_MODE).to(device)
    scaler = torch.amp.GradScaler("cuda") if args.amp else None
    train(args, model, sampler, device, scaler)


if __name__ == "__main__":
    main()