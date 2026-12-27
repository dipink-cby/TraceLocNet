"""二阶段 Tx 定位训练入口（GeoLocNet S2-v8 + 软门控衔接，FP32，RLE + 像素距离损失）。"""

import argparse
import csv
import math
from datetime import datetime
from pathlib import Path, PureWindowsPath
import random

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.loader import LocalizationDataset
from core.stage2 import MODEL_TYPE, GeoLocNet, RLEDistanceLoss
from core.utils import (
    DIRECTION_MODE,
    EXPERIMENT,
    METRIC_KEYS,
    Frozen,
    checkpoint_sha256,
    distance_metrics,
    prepare_localization_inputs,
    print_metrics,
    resolve_device,
    save_torch,
    set_seed,
    write_json,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE1_CHECKPOINT = PROJECT_DIR / "pretrained/Trace_10_Best.pt"
DEFAULT_CONFIG = {
    "data": str(PROJECT_DIR / "dataset"),
    "data_type": "DPM",
    "numTx": 80,
    "image_size": 256,
    "batch_size": 4,
    "num_workers": 3,
    "epochs": 30,
    "lr": 1e-4,
    "min_lr": 1e-6,
    "weight_decay": 0.0,
    "warmup_epochs": 2,
    "warmup_start_factor": 0.1,
    "grad_clip": 2.0,
    "seed": 42,
    "distance_weight": 0.1,
}
LOSS_LOG_KEYS = ("distance_loss_px", "weighted_distance_loss", "objective_loss")


def build_scheduler(optimizer, config):
    """构造 Warmup + CosineAnnealingLR 学习率调度器。"""
    epochs = config["epochs"]
    warmup = min(config["warmup_epochs"], max(epochs - 1, 0))
    if warmup == 0:
        return CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=config["min_lr"])

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=config["warmup_start_factor"],
        end_factor=1.0,
        total_iters=warmup,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(epochs - warmup, 1),
        eta_min=config["min_lr"],
    )
    return SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup],
    )


def run_epoch(model, stage1, dataloader, criterion, device, *,
              description, log_every, sampling_epoch=0, optimizer=None, grad_clip=0.0):
    training = optimizer is not None
    model.train(training)
    total_losses = {key: 0.0 for key in ("rle_loss", *LOSS_LOG_KEYS)}
    count = 0
    error_batches = []
    total_error = 0.0
    total_grad_norm = 0.0
    grad_steps = 0

    with torch.set_grad_enabled(training), tqdm(
        dataloader, desc=description, unit="batch",
        ncols=100, ascii=True, mininterval=1.0,
    ) as progress:
        for step, batch in enumerate(progress, start=1):
            sparse, building, uv, _ = prepare_localization_inputs(
                stage1, model.rand_sample, batch, device, sampling_epoch=sampling_epoch,
            )
            target = batch["antenna_xy"].to(device, non_blocking=True)
            tx_xy = batch["tx_xy"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            output = model(sparse, building, REM=uv, label=target, pre_sampled=True)
            parts = criterion(output, target, return_components=True)
            loss_values = dict(zip(
                total_losses,
                torch.stack([parts[key].detach() for key in total_losses]).cpu().tolist(),
            ))
            if not all(math.isfinite(value) for value in loss_values.values()):
                raise FloatingPointError(f"Non-finite coordinate loss for cases {batch['name']}.")
            if training:
                parts["objective_loss"].backward()
                if grad_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=grad_clip,
                    ).item()
                else:
                    grad_norm = math.sqrt(
                        sum(
                            p.grad.detach().norm(2).item() ** 2
                            for p in model.parameters()
                            if p.grad is not None
                        )
                    )
                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite gradient norm for cases {batch['name']}.")
                total_grad_norm += grad_norm
                grad_steps += 1
                optimizer.step()

            scale = target.new_tensor([sparse.shape[-1] - 1, sparse.shape[-2] - 1])
            pred_xy = output.pred_jts.detach().squeeze(1) * scale
            errors = (pred_xy - tx_xy).norm(dim=-1).cpu()
            error_batches.append(errors)
            total_error += errors.sum().item()
            for key, value in loss_values.items():
                total_losses[key] += value * len(target)
            count += len(target)
            if step == 1 or step % log_every == 0 or step == len(dataloader):
                postfix = {
                    "obj": f"{total_losses['objective_loss'] / count:.4f}",
                    "rle": f"{total_losses['rle_loss'] / count:.4f}",
                    "dist": f"{total_losses['distance_loss_px'] / count:.2f}",
                    "mean": f"{total_error / count:.2f}",
                }
                if training and grad_steps:
                    postfix["grad"] = f"{total_grad_norm / grad_steps:.2f}"
                progress.set_postfix(**postfix, refresh=False)

    errors = torch.cat(error_batches).numpy()
    return {
        "loss": total_losses["rle_loss"] / count,
        "grad_norm": total_grad_norm / grad_steps if grad_steps else 0.0,
        **{key: value / count for key, value in total_losses.items()},
        **distance_metrics(errors),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-checkpoint", type=Path, default=DEFAULT_STAGE1_CHECKPOINT,
        help="冻结的一阶段 TraceNet（S1-v3）检查点路径",
    )
    parser.add_argument("--split-path", type=Path, help="可选的城市划分 JSON 路径")
    parser.add_argument("--data", "--data-root", type=Path, help="数据集根目录")
    parser.add_argument("--building-dir", type=Path, help="建筑图目录")
    parser.add_argument("--antenna-dir", type=Path, help="发射源坐标 JSON 目录")
    parser.add_argument("--building-polarity", choices=("bright", "dark"))
    parser.add_argument("--building-threshold", type=float)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--num-workers", type=int, default=DEFAULT_CONFIG["num_workers"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    parser.add_argument("--min-lr", type=float, default=DEFAULT_CONFIG["min_lr"])
    parser.add_argument("--warmup-epochs", type=int, default=DEFAULT_CONFIG["warmup_epochs"])
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_CONFIG["grad_clip"])
    parser.add_argument("--distance-weight", type=float, default=DEFAULT_CONFIG["distance_weight"])
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    parser.add_argument("--out-dir", type=Path, help="训练结果保存目录")
    parser.add_argument("--log-every", type=int, default=100, help="进度条每隔多少批更新一次")
    return parser.parse_args()


def main():
    args = parse_args()
    config = DEFAULT_CONFIG.copy()
    config.update(
        head_type=MODEL_TYPE,
        direction_mode=DIRECTION_MODE,
        scheduler="cosine",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        grad_clip=args.grad_clip,
        distance_weight=args.distance_weight,
        loss_name="RLEDistanceLoss",
        best_metric="val_mean_px",
    )
    set_seed(config["seed"])
    device = resolve_device(args.device)

    checkpoint_path = args.stage1_checkpoint.resolve()
    print(f"Loading stage-one checkpoint: {checkpoint_path}", flush=True)
    stage1 = Frozen.from_direction_checkpoint(checkpoint_path).to(device).eval()
    for key in ("map_count", "split_seed", "sample_seed", "sample_num"):
        config[key] = stage1.config[key]

    saved_root = Path(stage1.config["data_root"]) if stage1.config.get("data_root") else None
    data_root = args.data
    if data_root is None:
        data_root = saved_root if saved_root is not None and saved_root.is_dir() else config["data"]
    data_root = Path(data_root).resolve()

    building_dir = args.building_dir
    saved_building = stage1.config.get("building_dir")
    if building_dir is None and saved_building:
        if saved_root is not None and data_root == saved_root.resolve() and Path(saved_building).is_dir():
            building_dir = Path(saved_building)
        else:
            relocated = data_root / PureWindowsPath(saved_building).name
            if relocated.is_dir():
                building_dir = relocated

    polarity = args.building_polarity or stage1.config.get("building_polarity", "bright")
    threshold = args.building_threshold
    if threshold is None:
        threshold = stage1.config.get("building_threshold", 0)

    dataset_args = {
        "data_root": data_root,
        "building_dir": building_dir,
        "antenna_dir": args.antenna_dir,
        "numTx": config["numTx"],
        "map_count": config["map_count"],
        "split_seed": config["split_seed"],
        "split_path": args.split_path,
        "building_polarity": polarity,
        "building_threshold": threshold,
    }
    print(f"Indexing samples under {data_root}", flush=True)
    datasets = {phase: LocalizationDataset(phase=phase, **dataset_args) for phase in ("train", "val")}
    train_dataset = datasets["train"]

    model = GeoLocNet(
        inputs=4,
        image_size=config["image_size"],
        sample_num=config["sample_num"],
    ).to(device)
    dataloaders = {
        phase: DataLoader(
            dataset,
            batch_size=config["batch_size"],
            shuffle=phase == "train",
            num_workers=config["num_workers"],
            pin_memory=device.type == "cuda",
            persistent_workers=config["num_workers"] > 0,
            generator=torch.Generator().manual_seed(
                config["seed"] if phase == "train" else config["sample_seed"]
            ),
        )
        for phase, dataset in datasets.items()
    }
    criterion = RLEDistanceLoss(distance_weight=config["distance_weight"], image_size=config["image_size"])
    optimizer = Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = build_scheduler(optimizer, config)

    sample_count = config["map_count"] * config["numTx"]
    weight_tag = format(config["distance_weight"], ".12g").replace(".", "p")
    lr_tag = f"{config['lr']:.0e}".replace("e-0", "e-")
    name = (
        f"GeoLocNet_DPM_{config['sample_num']}_{sample_count}_"
        f"{DIRECTION_MODE}_{MODEL_TYPE}_lr{lr_tag}_w{weight_tag}"
    )
    save_dir = args.out_dir or (PROJECT_DIR / "results" / name)
    if args.out_dir is None and save_dir.exists():
        save_dir = save_dir.with_name(f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    save_dir = save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=False)

    config.update(
        save_dir=str(save_dir),
        data=str(train_dataset.data_root),
        building_dir=str(train_dataset.building_dir.resolve()),
        antenna_dir=str(train_dataset.antenna_dir.resolve()),
        building_polarity=polarity,
        building_threshold=threshold,
        splits_file=f"splits_{config['map_count']}.json",
        split_source=str(args.split_path.resolve()) if args.split_path is not None else "stage-one checkpoint",
        experiment=EXPERIMENT,
        precision="FP32",
        amp=False,
        geo_prior_config=model.geo_prior.prior_config(),
        stage1_checkpoint=str(checkpoint_path),
        stage1_checkpoint_sha256=checkpoint_sha256(checkpoint_path),
        stage1_epoch=stage1.epoch,
        stage1_model_mode=stage1.config["model_mode"],
        stage1_model_arch=stage1.model_arch,
        stage1_model_variant=stage1.model_variant,
        mask_threshold=stage1.mask_threshold,
    )
    split_maps = train_dataset.city_splits
    write_json(save_dir / config["splits_file"], split_maps)
    run_info = {
        **config,
        "device": str(device),
        "pytorch_version": str(torch.__version__),
        "train_size": len(datasets["train"]),
        "val_size": len(datasets["val"]),
        "test_size": len(split_maps["test"]) * config["numTx"],
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "input_channels": ["sparse_signal", "building", "predicted_u", "predicted_v"],
        "direction_format": "predicted U/V weighted by outdoor mask and sigmoid probability p",
    }
    write_json(save_dir / "run_info.json", run_info)

    best_mean, best_epoch, best_summary = float("inf"), 0, None

    def save_state(epoch, val):
        numpy_state = np.random.get_state()
        checkpoint = {
            "epoch": epoch,
            "global_epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_epoch": best_epoch,
            "best_mean_px": best_mean,
            "best_summary": best_summary,
            "val_metrics": val,
            "config": config,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "train_loader_rng_state": dataloaders["train"].generator.get_state(),
            "val_loader_rng_state": dataloaders["val"].generator.get_state(),
        }
        save_torch(save_dir / "Last_Checkpoint.pt", checkpoint)
        if epoch == best_epoch:
            save_torch(save_dir / "Best_Checkpoint.pt", checkpoint)
            save_torch(save_dir / "Best_Model.pt", model.state_dict())
            write_json(save_dir / "best_summary.json", best_summary)

    print(
        f"Device={device}, model={MODEL_TYPE} ({DIRECTION_MODE}), "
        f"train={len(datasets['train'])}, val={len(datasets['val'])}"
    )
    print(
        f"Stage one: {stage1.model_arch}/{stage1.model_variant}, "
        f"epoch={stage1.epoch}, RSS points={config['sample_num']}"
    )
    print(
        f"Schedule: cosine (lr={config['lr']:.2e}, min_lr={config['min_lr']:.2e}, "
        f"warmup={config['warmup_epochs']}, grad_clip={config['grad_clip']:g})"
    )
    print(f"Saving to {save_dir}")

    fields = [
        "epoch", "global_epoch", "lr", "train_grad_norm", "train_loss", "train_mean_px",
        "val_loss", "best_updated",
        *[f"{phase}_{key}" for phase in ("train", "val") for key in LOSS_LOG_KEYS],
        *[f"val_{key}" for key in METRIC_KEYS],
    ]
    with (save_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, config["epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]
            epoch_label = f"Epoch {epoch:02d}/{config['epochs']}"
            print(f"{epoch_label}, lr={lr:.2e}", flush=True)
            train_res = run_epoch(
                model, stage1, dataloaders["train"], criterion, device,
                description=f"{epoch_label} train", log_every=args.log_every,
                sampling_epoch=epoch, optimizer=optimizer, grad_clip=config["grad_clip"],
            )
            val_res = run_epoch(
                model, stage1, dataloaders["val"], criterion, device,
                description=f"{epoch_label} val", log_every=args.log_every,
            )
            updated = val_res["mean_px"] < best_mean
            if updated:
                best_mean, best_epoch = val_res["mean_px"], epoch
                best_summary = {
                    "epoch": epoch,
                    "global_epoch": epoch,
                    **val_res,
                    **{key: config[key] for key in ("head_type", "direction_mode", "lr", "grad_clip", "distance_weight")},
                }

            writer.writerow({
                "epoch": epoch,
                "global_epoch": epoch,
                "lr": lr,
                "train_grad_norm": train_res["grad_norm"],
                "train_loss": train_res["loss"],
                "train_mean_px": train_res["mean_px"],
                "val_loss": val_res["loss"],
                "best_updated": int(updated),
                **{
                    f"{phase}_{key}": result[key]
                    for phase, result in (("train", train_res), ("val", val_res))
                    for key in LOSS_LOG_KEYS
                },
                **{f"val_{key}": val_res[key] for key in METRIC_KEYS},
            })
            file.flush()
            scheduler.step()
            save_state(epoch, val_res)

            for phase, result in (("Train", train_res), ("Val", val_res)):
                extra = f", grad_norm={result['grad_norm']:.3f}" if phase == "Train" else ""
                print(
                    f"{phase}: objective={result['objective_loss']:.4f}, "
                    f"RLE={result['loss']:.4f}, "
                    f"distance={result['distance_loss_px']:.3f}px, "
                    f"weighted distance={result['weighted_distance_loss']:.4f}{extra}"
                )
            print_metrics("Val direction regression", val_res)

    save_torch(save_dir / "Last_Model.pt", model.state_dict())
    print(f"Best epoch={best_epoch}, Mean={best_mean:.3f}px")
    print(f"Saved to {save_dir}")


if __name__ == "__main__":
    main()