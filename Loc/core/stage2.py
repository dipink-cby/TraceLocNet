"""二阶段 Tx 坐标回归网络（GeoLocNet + 两步几何汇聚先验 + RealNVP）及复合 RLE 损失。"""

import math

import torch
import torch.distributions as distributions
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict

from .loader import RandomMaskingGenerator


__all__ = [
    "MODEL_TYPE",
    "RealNVP",
    "GlobalPoolMLPHead",
    "DirectionConvergencePrior",
    "GeoSpatialSoftmaxHead",
    "GeoLocNet",
    "pixel_distance_loss",
    "RLELoss",
    "RLEDistanceLoss",
]

MODEL_TYPE = "geo_light_twohop"


def _image_shape(image_size):
    if isinstance(image_size, int):
        return (image_size, image_size)
    return (int(image_size[0]), int(image_size[1]))


def _convrelu(in_channels, out_channels, kernel, padding, pool):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=padding),
        nn.LeakyReLU(0.2, inplace=True),
        nn.AvgPool2d(pool, stride=pool),
    )


def _nets():
    return nn.Sequential(
        nn.Linear(2, 256), nn.LeakyReLU(),
        nn.Linear(256, 256), nn.LeakyReLU(),
        nn.Linear(256, 2), nn.Tanh(),
    )


def _nett():
    return nn.Sequential(
        nn.Linear(2, 256), nn.LeakyReLU(),
        nn.Linear(256, 256), nn.LeakyReLU(),
        nn.Linear(256, 2),
    )


class RealNVP(nn.Module):
    """固定高斯先验的仿射耦合归一化流（仅训练期用于 RLE 残差似然估计）。"""

    def __init__(self, nets, nett, mask, prior):
        super().__init__()
        self.register_buffer("mask", mask)
        self.register_buffer("prior_loc", prior.loc.detach().clone(), persistent=False)
        self.register_buffer(
            "prior_scale_tril", prior.scale_tril.detach().clone(), persistent=False
        )
        self.t = nn.ModuleList([nett() for _ in range(len(mask))])
        self.s = nn.ModuleList([nets() for _ in range(len(mask))])

    @property
    def prior(self):
        return distributions.MultivariateNormal(
            self.prior_loc, scale_tril=self.prior_scale_tril, validate_args=False
        )

    def backward_p(self, x):
        log_det_J, z = x.new_zeros(x.shape[:-1]), x
        for i in reversed(range(len(self.t))):
            z_ = self.mask[i] * z
            s = self.s[i](z_) * (1 - self.mask[i])
            t = self.t[i](z_) * (1 - self.mask[i])
            z = (1 - self.mask[i]) * (z - t) * torch.exp(-s) + z_
            log_det_J -= s.sum(dim=-1)
        return z, log_det_J

    def log_prob(self, x):
        z, logp = self.backward_p(x)
        return self.prior.log_prob(z) + logp

    def forward(self, x):
        return self.log_prob(x)


class GlobalPoolMLPHead(nn.Module):
    """轻量化全局池化尺度回归头，预测可学习残差尺度 sigma。"""

    def __init__(self, input_channels, hidden_channels=128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(input_channels, hidden_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_channels, 2),
        )

    def forward(self, x):
        return self.mlp(self.pool(x).flatten(1)).unsqueeze(1)  # [B, 1, 2]


class DirectionConvergencePrior(nn.Module):
    """无可学习参数的可微两步几何汇聚先验模块。

    所有候选节点坐标严格对齐至 16x16 池化块中心（c_k = 16k + 7.5），
    输出双通道汇聚评分图 [H_1, H_2]（[B, 2, 16, 16]）：
    - 通道 1（H_1）：粗栅格近似可见性门控下的一步方向一致性汇聚（含支持度阻尼）；
    - 通道 2（H_2）：基于局部建筑占据率的边界候选区域激活 -> 屏蔽自环 ->
      沿近似可见且方向较一致的候选连边做带弱激活阻尼的二步反投汇聚。
    """

    def __init__(self, image_size=256, grid_size=16, src_size=32, vis_size=64,
                 ray_samples=14, support_damping=0.05, twohop_base=0.25,
                 twohop_damping=0.5, eps=1e-6):
        super().__init__()
        height, width = _image_shape(image_size)
        grid_h, grid_w = _image_shape(grid_size)
        src_h, src_w = _image_shape(src_size)
        vis_h, vis_w = _image_shape(vis_size)

        self.image_height, self.image_width = height, width
        self.grid_height, self.grid_width = grid_h, grid_w
        self.src_height, self.src_width = src_h, src_w
        self.vis_height, self.vis_width = vis_h, vis_w
        self.ray_samples = int(ray_samples)
        self.stride_h, self.stride_w = height // src_h, width // src_w
        self.vis_stride_h, self.vis_stride_w = height // vis_h, width // vis_w
        self.cell_stride_h, self.cell_stride_w = height // grid_h, width // grid_w
        self.support_damping = float(support_damping)
        self.twohop_base = float(twohop_base)
        self.twohop_damping = float(twohop_damping)
        self.eps = float(eps)

        # 源网格中心坐标 [1, M] 与候选池化块中心坐标 [K, 1]（严格对齐池化单元中心）
        src_x = (torch.arange(src_w, dtype=torch.float32) + 0.5) * self.stride_w - 0.5
        src_y = (torch.arange(src_h, dtype=torch.float32) + 0.5) * self.stride_h - 0.5
        sy, sx = torch.meshgrid(src_y, src_x, indexing="ij")
        sx, sy = sx.reshape(1, -1), sy.reshape(1, -1)

        cand_x = (torch.arange(grid_w, dtype=torch.float32) + 0.5) * self.cell_stride_w - 0.5
        cand_y = (torch.arange(grid_h, dtype=torch.float32) + 0.5) * self.cell_stride_h - 0.5
        qy, qx = torch.meshgrid(cand_y, cand_x, indexing="ij")
        qx, qy = qx.reshape(-1, 1), qy.reshape(-1, 1)

        # 一跳预计算：源格 s_m -> 候选块中心 q_k 的单位方向与内部射线采样索引
        dx, dy = qx - sx, qy - sy
        dist = torch.hypot(dx, dy)
        valid = dist >= 1e-3
        safe_dist = dist.clamp_min(1e-6)
        self.register_buffer("ex", torch.where(valid, dx / safe_dist, torch.zeros_like(dx)), persistent=False)
        self.register_buffer("ey", torch.where(valid, dy / safe_dist, torch.zeros_like(dy)), persistent=False)

        t = torch.linspace(0.08, 0.92, self.ray_samples, dtype=torch.float32).reshape(1, 1, -1)
        px = sx.unsqueeze(-1) + t * dx.unsqueeze(-1)
        py = sy.unsqueeze(-1) + t * dy.unsqueeze(-1)
        ix = (px * (vis_w / float(width))).long().clamp(0, vis_w - 1)
        iy = (py * (vis_h / float(height))).long().clamp(0, vis_h - 1)
        self.register_buffer("ray_idx", (iy * vis_w + ix).to(torch.int32), persistent=False)

        # 二跳预计算：候选边界块中心 c_j -> 候选发射源块中心 q_i 的单位方向、射线索引与非自环掩膜
        cx, cy = qx.reshape(1, -1), qy.reshape(1, -1)
        cc_dx, cc_dy = qx - cx, qy - cy
        cc_dist = torch.hypot(cc_dx, cc_dy)
        cc_valid = cc_dist >= 1e-3
        cc_safe = cc_dist.clamp_min(1e-6)
        self.register_buffer("cc_ex", torch.where(cc_valid, cc_dx / cc_safe, torch.zeros_like(cc_dx)), persistent=False)
        self.register_buffer("cc_ey", torch.where(cc_valid, cc_dy / cc_safe, torch.zeros_like(cc_dy)), persistent=False)

        cpx = cx.unsqueeze(-1) + t * cc_dx.unsqueeze(-1)
        cpy = cy.unsqueeze(-1) + t * cc_dy.unsqueeze(-1)
        cix = (cpx * (vis_w / float(width))).long().clamp(0, vis_w - 1)
        ciy = (cpy * (vis_h / float(height))).long().clamp(0, vis_h - 1)
        self.register_buffer("cc_ray_idx", (ciy * vis_w + cix).to(torch.int32), persistent=False)

        num_cells = grid_h * grid_w
        self.register_buffer(
            "cc_non_self", ~torch.eye(num_cells, dtype=torch.bool).unsqueeze(0), persistent=False
        )

    def prior_config(self):
        """返回用于 run_info.json 归档的几何先验超参数配置。"""
        return {
            "coord_alignment": "pool_cell_center",
            "grid_size": [self.grid_height, self.grid_width],
            "src_size": [self.src_height, self.src_width],
            "vis_size": [self.vis_height, self.vis_width],
            "ray_samples": self.ray_samples,
            "ray_t_range": [0.08, 0.92],
            "support_damping": self.support_damping,
            "twohop_base": self.twohop_base,
            "twohop_damping": self.twohop_damping,
            "twohop_exclude_self": True,
            "corner_local_occ_range": [0.04, 0.36],
        }

    def forward(self, uv, building):
        uv_s = F.avg_pool2d(uv, kernel_size=(self.stride_h, self.stride_w))
        u_flat, v_flat = uv_s[:, 0].flatten(1), uv_s[:, 1].flatten(1)
        ex = self.ex.to(device=uv.device, dtype=uv.dtype)
        ey = self.ey.to(device=uv.device, dtype=uv.dtype)

        # 1) 64x64 粗栅格建筑占据图与一步近似可见性判定
        occ_map = (
            F.avg_pool2d(building, kernel_size=(self.vis_stride_h, self.vis_stride_w)) > 0.5
        ).flatten(1)
        vis = (~occ_map[:, self.ray_idx.long()].any(dim=-1)).to(dtype=uv.dtype)

        # 2) 一步方向一致性汇聚 H_1
        mag = torch.hypot(u_flat, v_flat)
        total_mag = mag.sum(dim=1, keepdim=True).clamp_min(self.eps)
        dot = vis * (u_flat.unsqueeze(1) * ex.unsqueeze(0) + v_flat.unsqueeze(1) * ey.unsqueeze(0))
        vis_mag = (vis * mag.unsqueeze(1)).sum(dim=-1)
        score_los = dot.sum(dim=-1) / (vis_mag + self.support_damping * total_mag + self.eps)

        full_building = (
            F.avg_pool2d(building, kernel_size=(self.cell_stride_h, self.cell_stride_w)) > 0.99
        ).flatten(1)
        score_los = score_los.masked_fill(full_building, 0.0)

        # 3) 二步边界候选区域反投汇聚 H_2（屏蔽自连接并加入弱激活阻尼）
        outdoor_256 = building <= 0.5
        adj_building = F.max_pool2d(building, kernel_size=3, stride=1, padding=1) > 0.5
        local_occ = F.avg_pool2d(building, kernel_size=5, stride=1, padding=2)
        convex_256 = (outdoor_256 & adj_building & (local_occ >= 0.04) & (local_occ <= 0.36)).to(dtype=uv.dtype)
        corner_cell = (
            F.max_pool2d(convex_256, kernel_size=(self.cell_stride_h, self.cell_stride_w)) > 0.5
        ).flatten(1).to(dtype=uv.dtype)
        corner_act = F.relu(score_los) * corner_cell

        cc_vis = (
            (~occ_map[:, self.cc_ray_idx.long()].any(dim=-1)) & self.cc_non_self
        ).to(dtype=uv.dtype)
        uv_c = F.avg_pool2d(uv, kernel_size=(self.cell_stride_h, self.cell_stride_w))
        uc, vc = uv_c[:, 0].flatten(1), uv_c[:, 1].flatten(1)
        c_norm = torch.hypot(uc, vc).clamp_min(self.eps)
        uc_hat, vc_hat = uc / c_norm, vc / c_norm

        cc_ex = self.cc_ex.to(device=uv.device, dtype=uv.dtype)
        cc_ey = self.cc_ey.to(device=uv.device, dtype=uv.dtype)
        align_cc = F.relu(uc_hat.unsqueeze(1) * cc_ex.unsqueeze(0) + vc_hat.unsqueeze(1) * cc_ey.unsqueeze(0))
        relay_kernel = cc_vis * (self.twohop_base + (1.0 - self.twohop_base) * align_cc)

        act_sum = corner_act.sum(dim=1, keepdim=True) + self.twohop_damping + self.eps
        score_twohop = torch.bmm(relay_kernel, corner_act.unsqueeze(-1)).squeeze(-1) / act_sum
        score_twohop = score_twohop.masked_fill(full_building, 0.0)

        return torch.stack((score_los, score_twohop), dim=1).reshape(
            uv.size(0), 2, self.grid_height, self.grid_width
        )


class GeoSpatialSoftmaxHead(nn.Module):
    """双通道几何先验 + 深度残差修正空间 Softmax 坐标头（网格坐标对齐池化块中心）。"""

    def __init__(self, global_channels, grid_height, grid_width, image_size=256,
                 hidden_channels=128, init_geo_scales=(5.0, 1.0)):
        super().__init__()
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        geo_channels = len(init_geo_scales)

        self.global_proj = nn.Sequential(
            nn.Conv2d(global_channels, hidden_channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_channels + geo_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )
        self.geo_scale = nn.Parameter(torch.tensor(init_geo_scales, dtype=torch.float32))

        height, width = _image_shape(image_size)
        cell_h = height / float(self.grid_height)
        cell_w = width / float(self.grid_width)
        xs = ((torch.arange(self.grid_width, dtype=torch.float32) + 0.5) * cell_w - 0.5) / float(width - 1)
        ys = ((torch.arange(self.grid_height, dtype=torch.float32) + 0.5) * cell_h - 0.5) / float(height - 1)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(1, -1), persistent=False)
        self.register_buffer("grid_y", grid_y.reshape(1, -1), persistent=False)

    def forward(self, global_feat, geo_prior):
        global_h = F.interpolate(
            self.global_proj(global_feat),
            size=(self.grid_height, self.grid_width),
            mode="bilinear",
            align_corners=False,
        )
        logits_cnn = self.fuse(torch.cat((global_h, geo_prior), dim=1))
        geo_logit = (geo_prior * self.geo_scale.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
        probs = torch.softmax((logits_cnn + geo_logit).flatten(1), dim=-1)
        pred_x = (probs * self.grid_x.to(probs)).sum(dim=-1)
        pred_y = (probs * self.grid_y.to(probs)).sum(dim=-1)
        return torch.stack((pred_x, pred_y), dim=-1).unsqueeze(1)  # [B, 1, 2]


class GeoLocNet(nn.Module):
    """二阶段轻量化 Tx 定位网络（11 层串行主干 + 两步几何汇聚先验 + 空间 Softmax 期望头 + RealNVP）。"""

    def __init__(self, inputs=4, image_size=256, sample_num=10):
        super().__init__()
        self.inputs = inputs
        self.head_type = MODEL_TYPE
        self.rand_sample = RandomMaskingGenerator(input_size=image_size, sample_number=sample_num)

        self.layer00 = _convrelu(inputs, 20, 3, 1, 1)
        self.layer0 = _convrelu(20, 50, 5, 2, 2)
        self.layer1 = _convrelu(50, 60, 5, 2, 2)
        self.layer10 = _convrelu(60, 70, 5, 2, 1)
        self.layer11 = _convrelu(70, 90, 5, 2, 2)
        self.layer110 = _convrelu(90, 100, 5, 2, 1)
        self.layer2 = _convrelu(100, 120, 5, 2, 2)
        self.layer20 = _convrelu(120, 120, 3, 1, 1)
        self.layer3 = _convrelu(120, 135, 5, 2, 1)
        self.layer31 = _convrelu(135, 150, 5, 2, 2)
        self.layer4 = _convrelu(150, 225, 5, 2, 1)

        height, width = self.rand_sample.height, self.rand_sample.width
        self.geo_prior = DirectionConvergencePrior(
            image_size=(height, width),
            grid_size=(height // 16, width // 16),
            src_size=(height // 8, width // 8),
        )
        self.token_to_coor = GeoSpatialSoftmaxHead(
            225, height // 16, width // 16, image_size=(height, width),
        )
        self.token_to_sigma = GlobalPoolMLPHead(225)

        prior = distributions.MultivariateNormal(torch.zeros(2), torch.eye(2))
        masks = torch.tensor([[0, 1], [1, 0]] * 3, dtype=torch.float32)
        self.flow = RealNVP(_nets, _nett, masks, prior)

    def forward(self, RSS, building, REM, label=None, *, pre_sampled=True):
        building = building.to(RSS)
        rem = REM.to(RSS)
        sparse = RSS if pre_sampled else self.rand_sample.sparse_rss(RSS, building)[0]
        x = torch.cat((sparse, building, rem), dim=1)

        x = self.layer00(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer10(x)
        x = self.layer11(x)
        x = self.layer110(x)
        x = self.layer2(x)
        x = self.layer20(x)
        x = self.layer3(x)
        x = self.layer31(x)
        layer4 = self.layer4(x)

        geo_map = self.geo_prior(rem, building)
        pred_jts = self.token_to_coor(layer4, geo_map)
        sigma = self.token_to_sigma(layer4).sigmoid().clamp_min(1e-6)

        nf_loss = None
        if label is not None:
            gt_uv = label.to(pred_jts).reshape_as(pred_jts)
            error = (pred_jts - gt_uv) / sigma
            log_phi = self.flow.log_prob(error.reshape(-1, 2)).reshape(RSS.shape[0], 1, 1)
            nf_loss = sigma.log() - log_phi / 2

        return EasyDict(pred_jts=pred_jts, sigma=sigma, nf_loss=nf_loss)


def pixel_distance_loss(pred_jts, target, image_size=256):
    """返回批量平均的二维欧氏距离（单位：像素）。"""
    prediction = pred_jts[:, 0] if pred_jts.ndim == 3 else pred_jts
    height, width = _image_shape(image_size)
    scale_xy = prediction.new_tensor([width - 1, height - 1])
    residual_px = (prediction - target.reshape(prediction.shape[0], 2)) * scale_xy
    return torch.linalg.vector_norm(residual_px, ord=2, dim=-1).mean()


class RLELoss(nn.Module):
    """流似然项 + 拉普拉斯辅助项（b = sqrt(2) * sigma）组成的 RLE 回归损失。"""

    def forward(self, output, target):
        target = target.reshape_as(output.pred_jts)
        scale = math.sqrt(2) * output.sigma
        loss_q = torch.log(2 * scale) + (target - output.pred_jts).abs() / scale
        return (output.nf_loss + loss_q).sum() / target.shape[0]


class RLEDistanceLoss(nn.Module):
    """复合目标损失：RLE 损失加批量平均像素欧氏距离损失（默认权重 0.1）。"""

    def __init__(self, distance_weight=0.1, image_size=256):
        super().__init__()
        self.distance_weight = float(distance_weight)
        self.image_size = _image_shape(image_size)
        self.rle = RLELoss()

    def components(self, output, target):
        distance = pixel_distance_loss(output.pred_jts, target, self.image_size)
        rle = self.rle(output, target)
        weighted_distance = self.distance_weight * distance
        objective = rle if self.distance_weight == 0 else rle + weighted_distance
        return {
            "rle_loss": rle,
            "distance_loss_px": distance,
            "weighted_distance_loss": weighted_distance,
            "objective_loss": objective,
        }

    def forward(self, output, target, *, return_components=False):
        parts = self.components(output, target)
        return parts if return_components else parts["objective_loss"]

    def extra_repr(self):
        return f"distance_weight={self.distance_weight:g}, image_size={self.image_size}"