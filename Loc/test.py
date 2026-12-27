"""二阶段 Tx 定位测试入口（GeoLocNet S2-v8 + 软门控衔接，FP32）。"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.loader import LocalizationDataset
from core.utils import (
    DIRECTION_MODE,
    dataset_directory,
    distance_metrics,
    load_regressor,
    load_stage1,
    prepare_localization_inputs,
    print_metrics,
    read_run_info,
    resolve_device,
    set_seed,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="包含 run_info.json 与最佳权重的训练目录")
    parser.add_argument("--model-path", type=Path, help="二阶段权重路径（默认读取 Best_Checkpoint.pt）")
    parser.add_argument("--stage1-checkpoint", type=Path, help="覆盖一阶段冻结权重路径")
    parser.add_argument("--data", "--data-root", type=Path, help="覆盖数据集根目录")
    parser.add_argument("--building-dir", type=Path, help="覆盖建筑图目录")
    parser.add_argument("--antenna-dir", type=Path, help="覆盖发射源坐标 JSON 目录")
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    parser.add_argument("--batch-size", type=int, help="测试批大小（默认沿用训练配置）")
    parser.add_argument("--num-workers", type=int, help="DataLoader 进程数（默认沿用训练配置）")
    parser.add_argument("--out-dir", type=Path, help="测试结果输出目录（默认与权重同目录）")
    args = parser.parse_args()
    if args.run_dir is None and args.model_path is None:
        parser.error("Provide --run-dir or --model-path.")
    return args


@torch.inference_mode()
def evaluate(model, stage1, dataloader, device):
    error_batches = []
    rows = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    with tqdm(
        dataloader, desc="test", unit="batch",
        ncols=100, ascii=True, mininterval=1.0,
    ) as progress:
        for batch in progress:
            sparse, building, uv, indices = prepare_localization_inputs(
                stage1, model.rand_sample, batch, device,
            )
            output = model(sparse, building, REM=uv, pre_sampled=True)

            tx_xy = batch["tx_xy"].to(device, non_blocking=True)
            scale = tx_xy.new_tensor([building.shape[-1] - 1, building.shape[-2] - 1])
            pred_xy = output.pred_jts.squeeze(1) * scale
            errors = (pred_xy - tx_xy).norm(dim=-1).cpu().numpy()
            if not np.isfinite(errors).all():
                raise FloatingPointError(f"Non-finite test errors in cases {batch['name']}.")
            error_batches.append(errors)
            for name, tx, pred, err, sample_indices in zip(
                batch["name"], batch["tx_xy"].tolist(), pred_xy.cpu().tolist(),
                errors, indices.cpu().tolist(),
            ):
                rows.append([Path(name).stem, *tx, *pred, float(err), json.dumps(sample_indices)])

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return np.concatenate(error_batches), rows, time.perf_counter() - start


def main():
    args = parse_args()
    run_dir = (args.run_dir or args.model_path.parent).expanduser().resolve()
    default_model_path = run_dir / "Best_Checkpoint.pt"
    if not default_model_path.is_file():
        default_model_path = run_dir / "Best_Model.pt"
    model_path = (args.model_path or default_model_path).expanduser().resolve()

    run_info = read_run_info(run_dir)
    sample_seed = run_info["sample_seed"]
    set_seed(sample_seed)
    device = resolve_device(args.device)

    data = (args.data or Path(run_info["data"])).expanduser().resolve()
    split_path = run_dir / run_info["splits_file"]
    model, checkpoint_epoch = load_regressor(model_path, run_info, device)
    stage1 = load_stage1(args.stage1_checkpoint, run_info, device)

    print(f"Indexing test samples under {data}", flush=True)
    dataset = LocalizationDataset(
        phase="test",
        data_root=data,
        split_path=split_path,
        building_dir=dataset_directory(args.building_dir, run_info["building_dir"], run_info["data"], data),
        antenna_dir=dataset_directory(args.antenna_dir, run_info["antenna_dir"], run_info["data"], data),
        numTx=run_info["numTx"],
        map_count=run_info["map_count"],
        split_seed=run_info["split_seed"],
        building_polarity=run_info["building_polarity"],
        building_threshold=run_info["building_threshold"],
    )
    print(
        f"Stage one: {stage1.model_arch}/{stage1.model_variant}, "
        f"epoch={stage1.epoch}, RSS points={run_info['sample_num']}, mode={DIRECTION_MODE}",
        flush=True,
    )

    batch_size = args.batch_size if args.batch_size is not None else run_info.get("batch_size", 16)
    num_workers = args.num_workers if args.num_workers is not None else run_info.get("num_workers", 3)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(sample_seed),
    )

    errors, rows, runtime = evaluate(model, stage1, dataloader, device)
    metrics = distance_metrics(errors)
    tx0_errors = errors[np.array([row[0].endswith("_0") for row in rows], dtype=bool)]
    tx0_subset = {"tx_id": 0, "samples": int(tx0_errors.size)}
    if tx0_errors.size:
        tx0_subset.update(distance_metrics(tx0_errors))

    print(f"Model={model_path}, epoch={checkpoint_epoch}")
    print(f"Device={device}, precision={run_info['precision']}, samples={errors.size}, runtime={runtime:.2f}s")
    print_metrics("Test direction regression", metrics)
    if tx0_errors.size:
        print_metrics(f"Test direction regression (_0, n={tx0_errors.size})", tx0_subset)

    out_dir = (args.out_dir or model_path.parent).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_path.stem}_test_seed{sample_seed}"
    if any((out_dir / f"{stem}_{suffix}").exists() for suffix in ("predictions.csv", "summary.json")):
        stem += f"_{datetime.now():%Y%m%d_%H%M%S_%f}"
    predictions_path = out_dir / f"{stem}_predictions.csv"
    summary_path = out_dir / f"{stem}_summary.json"

    with predictions_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "case_id", "tx_x_px", "tx_y_px", "pred_x_px", "pred_y_px", "error_px", "sample_indices",
        ])
        writer.writerows(rows)

    write_json(summary_path, {
        "model_path": str(model_path),
        "checkpoint_epoch": checkpoint_epoch,
        "run_dir": str(run_dir),
        "splits_file": str(split_path),
        "phase": "test",
        "data": str(data),
        "data_type": run_info["data_type"],
        "numTx": run_info["numTx"],
        "image_size": run_info["image_size"],
        "sample_num": run_info["sample_num"],
        "test_seed": sample_seed,
        "sampling_epoch": 0,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "precision": run_info["precision"],
        "amp": run_info["amp"],
        "device": str(device),
        "samples": int(errors.size),
        "distance_unit": "pixel",
        "runtime_sec": runtime,
        "experiment": run_info["experiment"],
        "head_type": run_info["head_type"],
        "direction_mode": DIRECTION_MODE,
        "predictions_csv": predictions_path.name,
        "tx0_subset": tx0_subset,
        "building_dir": str(dataset.building_dir.resolve()),
        "antenna_dir": str(dataset.antenna_dir.resolve()),
        "building_polarity": dataset.building_polarity,
        "building_threshold": dataset.building_threshold,
        "map_count": run_info["map_count"],
        "split_seed": run_info["split_seed"],
        "stage1_checkpoint": str(stage1.checkpoint_path),
        "stage1_checkpoint_sha256": run_info["stage1_checkpoint_sha256"],
        "stage1_epoch": stage1.epoch,
        "stage1_model_mode": stage1.config["model_mode"],
        "stage1_model_arch": stage1.model_arch,
        "stage1_model_variant": stage1.model_variant,
        "input_channels": ["sparse_signal", "building", "predicted_u", "predicted_v"],
        **metrics,
    })
    print(f"Saved to {summary_path}")
    print(f"Saved to {predictions_path}")


if __name__ == "__main__":
    main()