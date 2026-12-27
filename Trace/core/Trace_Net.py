"""一阶段方向场与有效区域预测模型（TraceNet：全局自注意力瓶颈 + 双头解耦 CoordConv）。"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "convrelu",
    "convreluT",
    "my_layer_norm",
    "AOTBlock",
    "ResidualFusionBlock",
    "TransformerBlock2D",
    "GlobalSpatialBottleneck",
    "TraceNet",
]


def convrelu(in_channels, out_channels, kernel, padding, pool):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=padding),
        nn.LeakyReLU(0.2, True),
        nn.AvgPool2d(pool, stride=pool, padding=0, ceil_mode=False),
    )


def convreluT(in_channels, out_channels, kernel, padding):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel, stride=2, padding=padding),
        nn.ReLU(inplace=True),
    )


def my_layer_norm(feat):
    mean = feat.mean((2, 3), keepdim=True)
    std = feat.std((2, 3), keepdim=True) + 1e-9
    return 5 * (2 * (feat - mean) / std - 1)


class AOTBlock(nn.Module):
    """多膨胀率空洞卷积门控残差块。"""

    def __init__(self, dim, rates):
        super().__init__()
        self.rates = rates
        for i, rate in enumerate(rates):
            setattr(
                self,
                f"block{i:02d}",
                nn.Sequential(
                    nn.ReflectionPad2d(rate),
                    nn.Conv2d(dim, dim // 4, 3, padding=0, dilation=rate),
                    nn.ReLU(True),
                ),
            )
        self.fuse = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, padding=0, dilation=1),
        )
        self.gate = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, padding=0, dilation=1),
        )

    def forward(self, x):
        out = [getattr(self, f"block{i:02d}")(x) for i in range(len(self.rates))]
        out = self.fuse(torch.cat(out, dim=1))
        mask = torch.sigmoid(my_layer_norm(self.gate(x)))
        return x * (1 - mask) + out * mask


class ResidualFusionBlock(nn.Module):
    """融合 2C 通道空间特征，并用每张图的全局条件调节残差分支。"""

    def __init__(self, channels, global_channels=512):
        super().__init__()
        self.conv1 = nn.Conv2d(2 * channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.shortcut = nn.Conv2d(2 * channels, channels, kernel_size=1)
        self.activation = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.global_projection = nn.Linear(global_channels, channels)

        nn.init.zeros_(self.global_projection.weight)
        nn.init.zeros_(self.global_projection.bias)

    def forward(self, features, global_condition):
        condition = self.global_projection(global_condition)[:, :, None, None]
        residual = self.conv2(self.activation(self.conv1(features) + condition))
        return self.activation(residual + self.shortcut(features))


class TransformerBlock2D(nn.Module):
    """Pre-LN 多头自注意力与前馈残差块。"""

    def __init__(self, embed_dim=256, num_heads=8, mlp_ratio=2.0):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x):
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        return x + self.mlp(self.norm2(x))


class GlobalSpatialBottleneck(nn.Module):
    """在 16x16 网格上进行带 2D 位置编码的全图自注意力交互，并以零初始化残差回注。"""

    def __init__(self, channels=512, embed_dim=256, num_heads=8, depth=2, grid_size=16):
        super().__init__()
        self.grid_size = int(grid_size)
        self.down = nn.Sequential(
            nn.Conv2d(channels, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid_size * self.grid_size, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock2D(embed_dim=embed_dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.up_proj = nn.Conv2d(embed_dim, channels, kernel_size=1)

        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def _get_pos_embed(self, height, width, dtype, device):
        pos = self.pos_embed.to(device=device, dtype=dtype)
        if height == self.grid_size and width == self.grid_size:
            return pos
        side = int(math.isqrt(pos.size(1)))
        pos_2d = pos.transpose(1, 2).reshape(1, -1, side, side)
        pos_2d = F.interpolate(pos_2d, size=(height, width), mode="bilinear", align_corners=False)
        return pos_2d.flatten(2).transpose(1, 2)

    def forward(self, x):
        low = self.down(x)
        batch_size, embed_dim, height, width = low.shape
        tokens = low.flatten(2).transpose(1, 2)
        tokens = tokens + self._get_pos_embed(height, width, tokens.dtype, tokens.device)
        for block in self.blocks:
            tokens = block(tokens)
        feat = self.norm(tokens).transpose(1, 2).reshape(batch_size, embed_dim, height, width)
        delta = self.up_proj(
            F.interpolate(feat, size=x.shape[-2:], mode="bilinear", align_corners=False)
        )
        return x + delta


class TraceNet(nn.Module):
    """一阶段方向场与有效区域预测网络（AOT 编码器 + 全局自注意力瓶颈 + 双头解耦 CoordConv）。

    输入 RSS 与 building 形状均为 [B, 1, H, W]，输出 [B, 3, H, W]（依次为 u、v、mask_logits）。
    """

    def __init__(self, sample_num=10, image_size=256, *, mode="direction_mask"):
        super().__init__()
        self.mode = mode
        self.sample_num = sample_num
        self.image_size = image_size

        self.conv0 = convrelu(2, 64, 3, 1, 1)
        self.conv1 = convrelu(64, 128, 5, 2, 2)
        self.conv2 = convrelu(128, 256, 5, 2, 2)
        self.conv3 = convrelu(256, 512, 5, 2, 2)

        self.AOT0 = nn.Sequential(AOTBlock(64, [1, 2, 4, 8]))
        self.AOT1 = nn.Sequential(AOTBlock(128, [1, 2, 4, 8]))
        self.AOT2 = nn.Sequential(AOTBlock(256, [1, 2, 4, 8]))
        self.AOT3 = nn.Sequential(AOTBlock(512, [1, 2, 4, 8]))

        self.global_bottleneck = GlobalSpatialBottleneck(
            channels=512, embed_dim=256, num_heads=8, depth=2, grid_size=image_size // 16,
        )

        self.up_conv0 = convreluT(512, 256, 4, 1)
        self.fuse0 = ResidualFusionBlock(256, global_channels=512)
        self.up_conv1 = convreluT(256, 128, 4, 1)
        self.fuse1 = ResidualFusionBlock(128, global_channels=512)
        self.up_conv2 = convreluT(128, 64, 4, 1)
        self.fuse2 = ResidualFusionBlock(64, global_channels=512)

        # 方向头拼入归一化 2D 网格坐标 [coord_x, coord_y] ∈ [-1, 1]（64 + 2 = 66 通道）。
        self.dir_head = nn.Sequential(
            nn.Conv2d(66, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 2, kernel_size=3, padding=1),
        )
        self.mask_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )
        ys = torch.linspace(-1.0, 1.0, image_size)
        xs = torch.linspace(-1.0, 1.0, image_size)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coord_grid = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)
        self.register_buffer("coord_grid", coord_grid, persistent=False)

    def _get_coord_grid(self, batch_size, height, width, dtype, device):
        if tuple(self.coord_grid.shape[-2:]) == (height, width):
            grid = self.coord_grid.to(device=device, dtype=dtype)
        else:
            ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, RSS, building, return_intermediate=False):
        x = torch.cat((RSS, building), dim=1)
        layer0 = self.AOT0(self.conv0(x))
        layer1 = self.AOT1(self.conv1(layer0))
        layer2 = self.AOT2(self.conv2(layer1))
        layer3 = self.global_bottleneck(self.AOT3(self.conv3(layer2)))

        global_condition = layer3.mean(dim=(-2, -1))
        decoded0 = self.fuse0(torch.cat((self.up_conv0(layer3), layer2), dim=1), global_condition)
        decoded1 = self.fuse1(torch.cat((self.up_conv1(decoded0), layer1), dim=1), global_condition)
        decoded2 = self.fuse2(torch.cat((self.up_conv2(decoded1), layer0), dim=1), global_condition)

        coords = self._get_coord_grid(
            decoded2.size(0), decoded2.size(-2), decoded2.size(-1),
            decoded2.dtype, decoded2.device,
        )
        uv = self.dir_head(torch.cat((decoded2, coords), dim=1))
        mask_logits = self.mask_head(decoded2)
        prediction = torch.cat((uv, mask_logits), dim=1)

        if return_intermediate:
            return {"uv": uv, "mask_logits": mask_logits.squeeze(1)}
        return prediction