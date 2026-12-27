"""一阶段方向损失（MSE + 余弦角度）、室外 BCE / Soft Dice、角度统计及阈值评估模块。"""

import math

import torch
import torch.nn.functional as F


__all__ = [
    "REGIONS",
    "ANGLE_NORM_EPS",
    "DEFAULT_DIRECTION_WEIGHT",
    "DEFAULT_DIRECTION_COS_WEIGHT",
    "DEFAULT_MASK_DICE_WEIGHT",
    "MASK_DICE_SMOOTH",
    "DEFAULT_MASK_THRESHOLDS",
    "direction_loss",
    "outdoor_mask_loss",
    "outdoor_soft_dice_loss",
    "joint_direction_loss",
    "summarize_direction_metrics",
    "direction_angle_totals",
    "summarize_joint_metrics",
    "MaskThresholdAccumulator",
    "select_mask_threshold",
]

REGIONS = ("los", "diff")
ANGLE_NORM_EPS = 1e-6
DEFAULT_DIRECTION_WEIGHT = 5.0
DEFAULT_DIRECTION_COS_WEIGHT = 0.2
DEFAULT_MASK_DICE_WEIGHT = 0.5
MASK_DICE_SMOOTH = 1e-6
DEFAULT_MASK_THRESHOLDS = tuple(index / 100 for index in range(101))
ANGLE_BINS_PER_DEGREE = 10
ANGLE_BIN_COUNT = 180 * ANGLE_BINS_PER_DEGREE + 1


def direction_loss(pred_uv, target_uv, m, los_mask, *, compute_angles=False, cos_weight=0.0):
    """在 LoS 与 Diff 有效区域上等权求平均 MSE 与余弦角度损失，返回 (loss, totals)。"""
    cos_weight = float(cos_weight)
    masks = torch.stack((m & los_mask, m & ~los_mask), dim=1)
    pixel_counts = masks.sum(dim=(-2, -1))
    has_region = pixel_counts > 0
    regions_per_image = has_region.sum(dim=1)
    valid_images = (regions_per_image > 0).sum()

    prediction = pred_uv.float()
    target = target_uv.float()
    residual = torch.where(m.unsqueeze(1), prediction - target, 0.0)
    pixel_mse = residual.square().mean(dim=1)
    region_mse = torch.where(masks, pixel_mse.unsqueeze(1), 0.0).sum(dim=(-2, -1)) / pixel_counts.clamp_min(1)
    loss_sum = (region_mse.sum(dim=1) / regions_per_image.clamp_min(1)).sum()
    mse_loss = loss_sum / valid_images if valid_images.item() > 0 else None

    # 平滑模长归一化，避免零向量处反传产生 NaN 梯度。
    eps_sq = ANGLE_NORM_EPS ** 2
    pred_norm = torch.sqrt(prediction.square().sum(dim=1) + eps_sq)
    target_norm = torch.sqrt(target.square().sum(dim=1) + eps_sq)
    cos_sim = ((prediction * target).sum(dim=1) / (pred_norm * target_norm)).clamp(-1.0, 1.0)
    pixel_cos_loss = torch.where(m, 1.0 - cos_sim, 0.0)
    region_cos = torch.where(masks, pixel_cos_loss.unsqueeze(1), 0.0).sum(dim=(-2, -1)) / pixel_counts.clamp_min(1)
    cos_loss_sum = (region_cos.sum(dim=1) / regions_per_image.clamp_min(1)).sum()
    cos_loss = cos_loss_sum / valid_images if valid_images.item() > 0 else None

    if mse_loss is None:
        loss = None
    elif cos_weight > 0.0 and cos_loss is not None:
        loss = mse_loss + cos_weight * cos_loss
    else:
        loss = mse_loss

    totals = {
        "loss_sum": loss_sum.detach(),
        "direction_cos_loss_sum": cos_loss_sum.detach(),
        "direction_cos_weighted_loss_sum": (cos_weight * cos_loss_sum).detach(),
        "valid_images": valid_images,
    }
    with torch.no_grad():
        for index, name in enumerate(REGIONS):
            totals[f"{name}_mse_sum"] = region_mse[:, index].sum()
            totals[f"{name}_images"] = has_region[:, index].sum()
            totals[f"{name}_pixels"] = pixel_counts[:, index].sum()

        if compute_angles:
            pred_norm_sq = prediction.square().sum(dim=1)
            target_norm_sq = target.square().sum(dim=1)
            finite_pred = torch.isfinite(pred_norm_sq)
            near_zero = finite_pred & (pred_norm_sq <= eps_sq)
            dot = (prediction * target).sum(dim=1)
            cross = prediction[:, 0] * target[:, 1] - prediction[:, 1] * target[:, 0]
            angle_deg = torch.rad2deg(torch.atan2(cross.abs(), dot))
            defined = (
                finite_pred & (pred_norm_sq > eps_sq)
                & torch.isfinite(target_norm_sq) & (target_norm_sq > eps_sq)
                & torch.isfinite(angle_deg)
            )
            for index, name in enumerate(REGIONS):
                region = masks[:, index]
                measured = region & defined
                totals[f"{name}_angle_sum_deg"] = torch.where(measured, angle_deg, 0.0).sum()
                totals[f"{name}_angle_pixels"] = measured.sum()
                totals[f"{name}_near_zero_pred_pixels"] = (region & near_zero).sum()

    return loss, totals


def outdoor_mask_loss(mask_logits, m, outdoor_mask, *, pos_weight):
    """计算室外有效区域预测的归一化加权 BCE。"""
    building_mask = ~outdoor_mask
    logits = mask_logits.float().masked_fill(building_mask, 0.0)
    weights = torch.ones_like(logits)
    weights.masked_fill_(m, float(pos_weight))
    weights.masked_fill_(building_mask, 0.0)
    loss_sum = F.binary_cross_entropy_with_logits(logits, m.float(), weight=weights, reduction="sum")
    weight_sum = weights.sum()
    loss = loss_sum / weight_sum if weight_sum.item() > 0 else None
    return loss, {"mask_loss_sum": loss_sum.detach(), "mask_weight_sum": weight_sum}


def outdoor_soft_dice_loss(mask_logits, m, outdoor_mask, *, smooth=MASK_DICE_SMOOTH):
    """计算逐图室外 Soft Dice 均值及跨批次累计统计量。"""
    smooth = float(smooth)
    building_mask = ~outdoor_mask
    logits = mask_logits.float().masked_fill(building_mask, 0.0)
    scores = torch.sigmoid(logits).masked_fill(building_mask, 0.0)
    target = (m & outdoor_mask).float()
    intersection = (scores * target).sum(dim=(-2, -1))
    target_sum = target.sum(dim=(-2, -1))
    denominator = scores.sum(dim=(-2, -1)) + target_sum
    image_losses = 1.0 - (2.0 * intersection + smooth) / (denominator + smooth)

    has_positive = target_sum > 0
    image_count = has_positive.sum()
    loss_sum = torch.where(has_positive, image_losses, 0.0).sum()
    loss = loss_sum / image_count if image_count.item() > 0 else None
    return loss, {"mask_dice_loss_sum": loss_sum.detach(), "mask_dice_images": image_count}


def joint_direction_loss(pred_uv, target_uv, m, los_mask, mask_logits, outdoor_mask,
                         *, pos_weight, mask_dice_weight=DEFAULT_MASK_DICE_WEIGHT,
                         direction_weight=DEFAULT_DIRECTION_WEIGHT,
                         direction_cos_weight=DEFAULT_DIRECTION_COS_WEIGHT,
                         compute_angles=False):
    """返回 direction_weight * (MSE + direction_cos_weight * Cos) + BCE + mask_dice_weight * Soft Dice。"""
    mask_dice_weight = float(mask_dice_weight)
    direction_weight = float(direction_weight)
    direction_cos_weight = float(direction_cos_weight)

    dir_loss, dir_totals = direction_loss(
        pred_uv, target_uv, m, los_mask,
        compute_angles=compute_angles, cos_weight=direction_cos_weight,
    )
    dir_totals["direction_weighted_loss_sum"] = direction_weight * (
        dir_totals["loss_sum"] + dir_totals["direction_cos_weighted_loss_sum"]
    )

    mask_loss, mask_totals = outdoor_mask_loss(mask_logits, m, outdoor_mask, pos_weight=pos_weight)
    dice_loss, dice_totals = outdoor_soft_dice_loss(mask_logits, m, outdoor_mask)
    dice_totals["mask_dice_weighted_loss_sum"] = mask_dice_weight * dice_totals["mask_dice_loss_sum"]

    weighted_dir = direction_weight * dir_loss if dir_loss is not None else None
    if weighted_dir is None:
        loss = mask_loss
    elif mask_loss is None:
        loss = weighted_dir
    else:
        loss = weighted_dir + mask_loss
    if dice_loss is not None and mask_dice_weight > 0.0:
        weighted_dice = mask_dice_weight * dice_loss
        loss = weighted_dice if loss is None else loss + weighted_dice
    return loss, {**dir_totals, **mask_totals, **dice_totals}


def summarize_direction_metrics(totals):
    """把一轮方向累计量转为均值与计数。"""
    values = {key: value.item() if torch.is_tensor(value) else value for key, value in totals.items()}

    def mean(sum_key, count_key):
        count = values.get(count_key, 0)
        return float(values[sum_key] / count) if count > 0 else None

    metrics = {
        "loss": mean("loss_sum", "valid_images"),
        "valid_images": int(values.get("valid_images", 0)),
    }
    if "direction_cos_loss_sum" in values:
        metrics["direction_cos_loss"] = mean("direction_cos_loss_sum", "valid_images")
    if "direction_weighted_loss_sum" in values:
        metrics["direction_weighted_loss"] = mean("direction_weighted_loss_sum", "valid_images")
    for name in REGIONS:
        metrics[f"{name}_mse"] = mean(f"{name}_mse_sum", f"{name}_images")
        metrics[f"{name}_images"] = int(values.get(f"{name}_images", 0))
        metrics[f"{name}_pixels"] = int(values.get(f"{name}_pixels", 0))
        if f"{name}_angle_pixels" in values:
            angle_count = int(values[f"{name}_angle_pixels"])
            metrics[f"{name}_angle_deg"] = mean(f"{name}_angle_sum_deg", f"{name}_angle_pixels")
            metrics[f"{name}_angle_pixels"] = angle_count
            metrics[f"{name}_undefined_angle_pixels"] = metrics[f"{name}_pixels"] - angle_count
            metrics[f"{name}_near_zero_pred_pixels"] = int(values[f"{name}_near_zero_pred_pixels"])
    return metrics


@torch.no_grad()
def direction_angle_totals(pred_uv, target_uv, m, los_mask):
    """返回可跨批次累加的角度统计和 0.1° 直方图（用于计算 P90）。"""
    prediction = pred_uv.float()
    target = target_uv.float()
    pred_norm_sq = prediction.square().sum(dim=1)
    target_norm_sq = target.square().sum(dim=1)
    eps_sq = ANGLE_NORM_EPS ** 2
    finite_pred = torch.isfinite(pred_norm_sq)
    near_zero = finite_pred & (pred_norm_sq <= eps_sq)

    dot = (prediction * target).sum(dim=1)
    cross = prediction[:, 0] * target[:, 1] - prediction[:, 1] * target[:, 0]
    angle_deg = torch.rad2deg(torch.atan2(cross.abs(), dot))
    defined = (
        finite_pred & (pred_norm_sq > eps_sq)
        & torch.isfinite(target_norm_sq) & (target_norm_sq > eps_sq)
        & torch.isfinite(angle_deg)
    )

    totals = {}
    for name, region in zip(REGIONS, (m & los_mask, m & ~los_mask)):
        measured = region & defined
        angles = angle_deg[measured]
        bins = (angles * ANGLE_BINS_PER_DEGREE).round().long().clamp(0, ANGLE_BIN_COUNT - 1)
        totals[f"{name}_angle_sum_deg"] = angles.sum()
        totals[f"{name}_angle_pixels"] = measured.sum()
        totals[f"{name}_near_zero_pred_pixels"] = (region & near_zero).sum()
        totals[f"{name}_angle_histogram"] = torch.bincount(bins, minlength=ANGLE_BIN_COUNT)
    return totals


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _scalar(value):
    return value.item() if torch.is_tensor(value) else value


def _angle_p90(histogram):
    counts = histogram.cpu().tolist()
    pixel_count = sum(counts)
    if pixel_count == 0:
        return None
    rank = math.ceil(0.9 * pixel_count)
    count = 0
    for index, bin_count in enumerate(counts):
        count += bin_count
        if count >= rank:
            return index / ANGLE_BINS_PER_DEGREE


def summarize_joint_metrics(totals):
    """汇总一轮方向损失、余弦角度损失、BCE / Dice 损失与角度统计。"""
    histogram_keys = {f"{name}_angle_histogram" for name in REGIONS}
    scalar_totals = {key: value for key, value in totals.items() if key not in histogram_keys}
    direction_metrics = summarize_direction_metrics(scalar_totals)
    dir_loss = direction_metrics.pop("loss")
    dir_cos_loss = direction_metrics.pop("direction_cos_loss", None)
    dir_weighted_loss = direction_metrics.pop("direction_weighted_loss", dir_loss)

    mask_weight_sum = _scalar(totals.get("mask_weight_sum", 0.0))
    mask_loss = _ratio(_scalar(totals.get("mask_loss_sum", 0.0)), mask_weight_sum)
    losses = [loss for loss in (dir_loss, mask_loss) if loss is not None]
    total_loss = sum(losses) if losses else None

    dice_images = int(_scalar(totals.get("mask_dice_images", 0)))
    dice_loss = _ratio(_scalar(totals.get("mask_dice_loss_sum", 0.0)), dice_images)
    weighted_dice_loss = _ratio(_scalar(totals.get("mask_dice_weighted_loss_sum", 0.0)), dice_images)
    dice_increment = weighted_dice_loss if weighted_dice_loss is not None else 0.0
    mask_combined_loss = mask_loss + dice_increment if mask_loss is not None else weighted_dice_loss

    obj_parts = [loss for loss in (dir_weighted_loss, mask_combined_loss) if loss is not None]
    objective_loss = sum(obj_parts) if obj_parts else None

    metrics = {
        "total_loss": total_loss,
        "objective_loss": objective_loss,
        "direction_loss": dir_loss,
        "direction_cos_loss": dir_cos_loss,
        "direction_weighted_loss": dir_weighted_loss,
        "mask_loss": mask_loss,
        "mask_bce_loss": mask_loss,
        "mask_dice_loss": dice_loss,
        "mask_dice_weighted_loss": weighted_dice_loss,
        "mask_combined_loss": mask_combined_loss,
        "mask_dice_images": dice_images,
        "mask_weight_sum": float(mask_weight_sum),
        **direction_metrics,
    }
    for name in REGIONS:
        histogram = totals.get(f"{name}_angle_histogram")
        if histogram is not None:
            metrics[f"{name}_angle_p90_deg"] = _angle_p90(histogram)
    return metrics


class MaskThresholdAccumulator:
    """逐批累计室外像素计数，并汇总每个候选阈值的硬掩膜指标。"""

    def __init__(self, thresholds=DEFAULT_MASK_THRESHOLDS):
        self.thresholds = tuple(sorted({float(value) for value in thresholds}))
        self._histogram = None

    @torch.no_grad()
    def update(self, mask_scores, m, los_mask, outdoor_mask):
        scores = mask_scores[outdoor_mask]
        scores = scores.masked_fill(torch.isnan(scores), -1.0)
        thresholds = scores.new_tensor(self.thresholds)
        bins = torch.searchsorted(thresholds, scores, right=True)
        groups = torch.where(m[outdoor_mask], (~los_mask[outdoor_mask]).long(), 2)
        bins_per_group = len(self.thresholds) + 1
        histogram = torch.bincount(
            groups * bins_per_group + bins, minlength=3 * bins_per_group,
        ).reshape(3, bins_per_group)
        self._histogram = histogram if self._histogram is None else self._histogram + histogram

    def summarize(self):
        if self._histogram is None:
            return []

        suffix_counts = self._histogram.flip(1).cumsum(1).flip(1).cpu().tolist()
        los_counts, diff_counts, negative_counts = suffix_counts
        los_pixels, diff_pixels, negative_pixels = los_counts[0], diff_counts[0], negative_counts[0]
        rows = []
        for index, threshold in enumerate(self.thresholds, start=1):
            los_kept = los_counts[index]
            diff_kept = diff_counts[index]
            tp = los_kept + diff_kept
            fp = negative_counts[index]
            fn = los_pixels + diff_pixels - tp
            tn = negative_pixels - fp
            rows.append({
                "threshold": threshold,
                "mask_tp": tp,
                "mask_fp": fp,
                "mask_fn": fn,
                "mask_tn": tn,
                "mask_iou": _ratio(tp, tp + fp + fn),
                "mask_precision": _ratio(tp, tp + fp),
                "los_retention_rate": _ratio(los_kept, los_pixels),
                "diff_retention_rate": _ratio(diff_kept, diff_pixels),
                "outdoor_m0_residual_rate": _ratio(fp, negative_pixels),
                "outdoor_m0_removal_rate": _ratio(tn, negative_pixels),
            })
        return rows


def select_mask_threshold(threshold_metrics, *, min_los_retention=0.95, min_diff_retention=0.95):
    """选出满足 LoS 与绕射保留率要求且室外 m=0 残留最少的阈值。"""
    eligible = (
        row for row in threshold_metrics
        if row["los_retention_rate"] is not None
        and row["diff_retention_rate"] is not None
        and row["outdoor_m0_residual_rate"] is not None
        and row["los_retention_rate"] >= min_los_retention
        and row["diff_retention_rate"] >= min_diff_retention
    )
    return min(
        eligible,
        key=lambda row: (row["outdoor_m0_residual_rate"], row["threshold"]),
        default=None,
    )