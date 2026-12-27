"""一阶段方向场与有效区域掩膜测试入口（TraceNet S1-v3，含软门控幅值抑制统计）。"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from core.loader import RandomMaskingGenerator
from core.loss_metrics import (
    DEFAULT_DIRECTION_COS_WEIGHT,
    DEFAULT_DIRECTION_WEIGHT,
    DEFAULT_MASK_DICE_WEIGHT,
    MaskThresholdAccumulator,
    summarize_joint_metrics,
)
from core.utils import (
    apply_direction_mask,
    build_model,
    direction_mask_scores,
    forward_direction_batch,
    load_checkpoint,
    make_loader,
    resolve_device,
    set_seed,
    show_metrics,
    split_direction_output,
)


def _short_metric(value):
    return f"{value:.4f}" if value is not None else "n/a"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="train.py 保存的 best_model.pt")
    parser.add_argument("--phase", choices=("test", "val"), default="test")
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    parser.add_argument("--data-root", help="覆盖训练时的数据根目录")
    parser.add_argument("--building-dir")
    parser.add_argument("--direction-dir")
    parser.add_argument("--los-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--out-dir", type=Path, help="结果输出目录，默认在检查点旁创建")
    parser.add_argument("--visualize", type=int, default=3, help="保存 N 个样本的预测可视化，0 表示只输出指标")
    parser.add_argument("--case", action="append", metavar="A_B", help="指定要保存的样本，可重复")
    parser.add_argument("--log-every", type=int, default=100, help="每隔多少批更新进度条，0 表示只显示批次进度")
    return parser.parse_args()


def select_cases(dataset, requested, limit, phase):
    available = [f"{map_id}_{tx_id}" for map_id, tx_id, _ in dataset.samples]
    if requested:
        selected = list(dict.fromkeys(requested))
    else:
        first_by_city = {}
        for map_id, tx_id, _ in dataset.samples:
            first_by_city.setdefault(map_id, f"{map_id}_{tx_id}")
        first_cases = set(first_by_city.values())
        selected = list(first_by_city.values())[:limit]
        if len(selected) < limit:
            remaining = [name for name in available if name not in first_cases]
            selected.extend(remaining[:limit - len(selected)])
    missing = set(selected).difference(available)
    if missing:
        raise ValueError(f"Cases not found in the {phase} split: {', '.join(sorted(missing))}")
    return set(selected)


def evaluate(model, sampler, loader, device, *, phase, fixed_seed, use_amp,
             selected_cases, log_every, mask_threshold, pos_weight,
             mask_dice_weight=DEFAULT_MASK_DICE_WEIGHT,
             direction_weight=DEFAULT_DIRECTION_WEIGHT,
             direction_cos_weight=DEFAULT_DIRECTION_COS_WEIGHT):
    totals = {}
    cases = {}
    mask_accumulator = MaskThresholdAccumulator([mask_threshold])
    soft_stats = {
        "m1_raw_norm_sum": 0.0, "m1_soft_norm_sum": 0.0, "m1_score_sum": 0.0, "m1_pixels": 0,
        "m0_raw_norm_sum": 0.0, "m0_soft_norm_sum": 0.0, "m0_score_sum": 0.0, "m0_pixels": 0,
    }
    loss_keys = (
        "loss_sum", "direction_cos_loss_sum", "direction_cos_weighted_loss_sum",
        "direction_weighted_loss_sum", "valid_images",
        "mask_loss_sum", "mask_weight_sum",
        "mask_dice_loss_sum", "mask_dice_images", "mask_dice_weighted_loss_sum",
    )
    model.eval()
    with torch.inference_mode(), tqdm(
        loader, desc=phase, unit="batch",
        ncols=100, ascii=True, mininterval=1.0,
    ) as progress:
        for step, batch in enumerate(progress, 1):
            prediction, _, batch_totals = forward_direction_batch(
                model, sampler, batch, device,
                fixed_seed=fixed_seed,
                pos_weight=pos_weight,
                compute_angles=True,
                use_amp=use_amp,
                mask_accumulator=mask_accumulator,
                mask_dice_weight=mask_dice_weight,
                direction_weight=direction_weight,
                direction_cos_weight=direction_cos_weight,
            )
            for key, value in batch_totals.items():
                totals[key] = totals.get(key, 0) + value.detach()

            # 统计软门控前后有效区 (m=1) 与无效区 (m=0) 的方向模长及无效区占比 rho_0
            pred_uv, mask_logits = split_direction_output(prediction)
            scores = direction_mask_scores(mask_logits).clamp(0.0, 1.0)
            outdoor = batch["outdoor_mask"].to(device, non_blocking=True)
            m_valid = batch["m"].to(device, non_blocking=True) & outdoor
            m_invalid = outdoor & ~m_valid
            raw_norm = torch.hypot(pred_uv[:, 0].float(), pred_uv[:, 1].float())
            soft_norm = raw_norm * scores

            soft_stats["m1_raw_norm_sum"] += raw_norm[m_valid].sum().item()
            soft_stats["m1_soft_norm_sum"] += soft_norm[m_valid].sum().item()
            soft_stats["m1_score_sum"] += scores[m_valid].sum().item()
            soft_stats["m1_pixels"] += int(m_valid.sum().item())
            soft_stats["m0_raw_norm_sum"] += raw_norm[m_invalid].sum().item()
            soft_stats["m0_soft_norm_sum"] += soft_norm[m_invalid].sum().item()
            soft_stats["m0_score_sum"] += scores[m_invalid].sum().item()
            soft_stats["m0_pixels"] += int(m_invalid.sum().item())

            for index, name in enumerate(batch["name"]):
                if name not in selected_cases:
                    continue
                case = {
                    key: batch[key][index].numpy().copy()
                    for key in ("building", "outdoor_mask", "m", "los_mask")
                }
                case["uv_target"] = batch["uv"][index].numpy().copy()
                uv_i = pred_uv[index:index + 1]
                scores_i = scores[index:index + 1]
                outdoor_i = outdoor[index:index + 1]
                filtered, hard_mask = apply_direction_mask(uv_i, scores_i, outdoor_i, threshold=mask_threshold)
                case.update({
                    "uv_pred": uv_i[0].float().cpu().numpy().copy(),
                    "mask_scores": scores_i[0].cpu().numpy().copy(),
                    "hard_mask": hard_mask[0].cpu().numpy().copy(),
                    "uv_filtered": filtered[0].float().cpu().numpy().copy(),
                })
                cases[name] = case

            if log_every and (step == 1 or step % log_every == 0 or step == len(loader)):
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
    rows = mask_accumulator.summarize()
    metrics.update(rows[0])

    raw_total = soft_stats["m1_raw_norm_sum"] + soft_stats["m0_raw_norm_sum"]
    soft_total = soft_stats["m1_soft_norm_sum"] + soft_stats["m0_soft_norm_sum"]
    m1_n, m0_n = soft_stats["m1_pixels"], soft_stats["m0_pixels"]
    metrics["soft_gating"] = {
        "raw_m0_norm_ratio": soft_stats["m0_raw_norm_sum"] / raw_total if raw_total > 0 else None,
        "soft_m0_norm_ratio": soft_stats["m0_soft_norm_sum"] / soft_total if soft_total > 0 else None,
        "raw_m1_norm_mean": soft_stats["m1_raw_norm_sum"] / m1_n if m1_n > 0 else None,
        "soft_m1_norm_mean": soft_stats["m1_soft_norm_sum"] / m1_n if m1_n > 0 else None,
        "soft_m1_score_mean": soft_stats["m1_score_sum"] / m1_n if m1_n > 0 else None,
        "raw_m0_norm_mean": soft_stats["m0_raw_norm_sum"] / m0_n if m0_n > 0 else None,
        "soft_m0_norm_mean": soft_stats["m0_soft_norm_sum"] / m0_n if m0_n > 0 else None,
        "soft_m0_score_mean": soft_stats["m0_score_sum"] / m0_n if m0_n > 0 else None,
    }
    return metrics, cases


def draw_arrows(axis, uv, mask, *, color, step=10):
    yy, xx = np.mgrid[:mask.shape[0]:step, :mask.shape[1]:step]
    u, v = uv[:, yy, xx]
    keep = mask[yy, xx] & np.isfinite(u) & np.isfinite(v)
    if keep.any():
        axis.quiver(
            xx[keep], yy[keep], u[keep], v[keep],
            color=color, angles="xy", scale_units="xy", scale=0.125, width=0.004, pivot="mid",
        )


def save_mask_figure(plt, path, name, case, threshold):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    building = case["building"][0]
    outside = case["outdoor_mask"]
    m = case["m"]
    hard_mask = case["hard_mask"]
    figure, axes = plt.subplots(2, 3, figsize=(13, 8.5), constrained_layout=True)
    try:
        target_axis, raw_axis, score_axis, mask_axis, filtered_axis, error_axis = axes.flat
        for axis in (target_axis, raw_axis, filtered_axis):
            axis.imshow(building, cmap="gray", vmin=0, vmax=1)
        draw_arrows(target_axis, case["uv_target"], m, color="cyan")
        draw_arrows(raw_axis, case["uv_pred"], outside, color="cyan")
        draw_arrows(filtered_axis, case["uv_filtered"], hard_mask, color="cyan")
        if m.any() and not m.all():
            raw_axis.contour(m, levels=[0.5], colors="orange", linewidths=0.5)
            filtered_axis.contour(m, levels=[0.5], colors="orange", linewidths=0.5)

        score_image = score_axis.imshow(
            np.ma.masked_where(~outside, case["mask_scores"]), cmap="viridis", vmin=0, vmax=1,
        )
        figure.colorbar(score_image, ax=score_axis, shrink=0.8, label="Mask score")
        mask_axis.imshow(hard_mask, cmap="gray", vmin=0, vmax=1)

        errors = np.zeros(m.shape, dtype=np.uint8)
        errors[outside & m & ~hard_mask] = 1
        errors[outside & ~m & hard_mask] = 2
        errors[~outside] = 3
        colors = ("#18252c", "#fb6759", "#f1c453", "#c9d1d5")
        error_axis.imshow(errors, cmap=ListedColormap(colors), vmin=0, vmax=3)
        error_axis.legend(
            handles=[
                Patch(color=colors[1], label="False negative"),
                Patch(color=colors[2], label="False positive"),
                Patch(color=colors[3], label="Building"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8,
            ncol=3, frameon=False,
        )
        titles = (
            "Target directions (m=1)", "Raw prediction (orange: m boundary)", "Mask score",
            f"Hard mask (threshold={threshold:.3f})", "Filtered directions", "Mask errors",
        )
        for axis, title in zip(axes.flat, titles):
            axis.set_title(title, fontsize=10)
            axis.set_xlim(-0.5, m.shape[1] - 0.5)
            axis.set_ylim(m.shape[0] - 0.5, -0.5)
            axis.set_axis_off()
        figure.suptitle(name)
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)


def summarize_case_mask(case):
    outside = case["outdoor_mask"]
    valid = outside & case["m"]
    kept = case["hard_mask"]
    los = valid & case["los_mask"]
    diff = valid & ~case["los_mask"]
    m0 = outside & ~valid

    def fraction(count, total):
        return count / total if total else None

    los_pixels, diff_pixels, m0_pixels = int(los.sum()), int(diff.sum()), int(m0.sum())
    los_kept, diff_kept, m0_kept = int((los & kept).sum()), int((diff & kept).sum()), int((m0 & kept).sum())
    return {
        "los_valid_pixels": los_pixels,
        "diff_valid_pixels": diff_pixels,
        "mask_fn": los_pixels + diff_pixels - los_kept - diff_kept,
        "mask_fp": m0_kept,
        "los_retention_rate": fraction(los_kept, los_pixels),
        "diff_retention_rate": fraction(diff_kept, diff_pixels),
        "outdoor_m0_residual_rate": fraction(m0_kept, m0_pixels),
    }


def save_results(output, report, cases):
    output.mkdir(parents=True, exist_ok=False)
    report["cases"] = {}
    if cases:
        plt = None
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("Matplotlib unavailable. The raw prediction arrays will still be saved.", flush=True)

        sample_dir = output / "samples"
        sample_dir.mkdir()
        for name, case in cases.items():
            array_path = sample_dir / f"{name}.npz"
            np.savez_compressed(array_path, **case)
            u, v = case["uv_pred"]
            magnitude = np.hypot(u.astype(np.float64), v.astype(np.float64))
            m0 = case["outdoor_mask"] & ~case["m"]
            values = magnitude[m0 & np.isfinite(magnitude)]
            stats = {
                "prediction": str(array_path.relative_to(output)),
                "outdoor_m0_pixels": int(m0.sum()),
                "outdoor_m0_nonfinite_pixels": int(m0.sum()) - int(values.size),
                "outdoor_m0_norm_mean": float(values.mean()) if values.size else None,
                "outdoor_m0_norm_p90": float(np.quantile(values, 0.9)) if values.size else None,
                **summarize_case_mask(case),
            }
            if plt is not None:
                figure_path = sample_dir / f"{name}.png"
                save_mask_figure(plt, figure_path, name, case, report["mask_threshold"])
                stats["figure"] = str(figure_path.relative_to(output))
            report["cases"][name] = stats

    path = output / "metrics.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    return path


def main():
    args = parse_args()
    checkpoint_path, checkpoint, config = load_checkpoint(args)
    device = resolve_device(args.device)
    set_seed(config.train_seed)
    use_amp = bool(getattr(config, "amp", False)) and device.type == "cuda"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.out_dir or checkpoint_path.parent / f"{args.phase}_direction_{stamp}").expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    print(f"Checkpoint={checkpoint_path}, epoch={checkpoint['epoch']}, device={device}", flush=True)
    model = build_model(checkpoint, config).to(device)
    sampler = RandomMaskingGenerator(input_size=256, sample_number=config.sample_num)
    loader = make_loader(config, args.phase, device)
    selected_cases = select_cases(loader.dataset, args.case, args.visualize, args.phase)

    mask_threshold = float(checkpoint["mask_threshold"])
    pos_weight = float(config.mask_pos_weight)
    print(f"Model: {config.model_arch}/{config.model_variant}, threshold={mask_threshold:.6f}", flush=True)
    print(
        f"{args.phase} samples={len(loader.dataset)}, sample_num={config.sample_num}, "
        f"fixed_seed={config.sample_seed}, precision={'AMP' if use_amp else 'FP32'}",
        flush=True,
    )

    metrics, cases = evaluate(
        model, sampler, loader, device,
        phase=args.phase,
        fixed_seed=config.sample_seed,
        use_amp=use_amp,
        selected_cases=selected_cases,
        log_every=args.log_every,
        mask_threshold=mask_threshold,
        pos_weight=pos_weight,
        mask_dice_weight=config.mask_dice_weight,
        direction_weight=config.direction_weight,
        direction_cos_weight=config.direction_cos_weight,
    )
    show_metrics(args.phase, metrics)
    sg = metrics["soft_gating"]
    print(
        f"Soft gating: m0_ratio {sg['raw_m0_norm_ratio']:.4f} -> {sg['soft_m0_norm_ratio']:.4f} | "
        f"m1_norm {sg['raw_m1_norm_mean']:.4f} -> {sg['soft_m1_norm_mean']:.4f} (p={sg['soft_m1_score_mean']:.4f}) | "
        f"m0_norm {sg['raw_m0_norm_mean']:.4f} -> {sg['soft_m0_norm_mean']:.4f} (p={sg['soft_m0_score_mean']:.4f})",
        flush=True,
    )

    report = {
        "phase": args.phase,
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint["epoch"],
        "model_mode": config.model_mode,
        "model_arch": config.model_arch,
        "model_variant": config.model_variant,
        "evaluated_samples": len(loader.dataset),
        "sample_num": config.sample_num,
        "sample_seed": config.sample_seed,
        "map_count": config.map_count,
        "split_seed": config.split_seed,
        "device": str(device),
        "amp": use_amp,
        "precision": "AMP" if use_amp else "FP32",
        "mask_threshold": mask_threshold,
        "mask_pos_weight": pos_weight,
        "direction_weight": config.direction_weight,
        "direction_cos_weight": config.direction_cos_weight,
        "mask_loss_type": config.mask_loss_type,
        "mask_dice_weight": config.mask_dice_weight,
        "mask_dice_smooth": config.mask_dice_smooth,
        "checkpoint_selection": checkpoint.get("selection"),
        "metrics": metrics,
    }
    path = save_results(output, report, cases)
    print(f"Saved evaluation results to {path}", flush=True)


if __name__ == "__main__":
    main()