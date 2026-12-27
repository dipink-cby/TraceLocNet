"""二阶段定位数据集与室外稀疏 RSS 采样模块。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


__all__ = [
    "LocalizationDataset",
    "RandomMaskingGenerator",
    "fixed_sample_seeds",
]


def fixed_sample_seeds(map_ids, tx_ids, seed=42):
    """为每个 (map_id, tx_id) 生成独立的固定采样种子。"""
    seeds = []
    for map_id, tx_id in zip(map_ids, tx_ids):
        key = f"{int(seed)}:{int(map_id)}:{int(tx_id)}".encode("ascii")
        digest = hashlib.blake2b(key, digest_size=8).digest()
        seeds.append(int.from_bytes(digest, "little"))
    return seeds


def _fixed_sample_offsets(candidate_count, sample_count, seed):
    """在 CPU 上从有序室外候选点列表无放回选取位置，避免依赖 GPU 随机状态。"""
    return np.random.default_rng(seed).choice(candidate_count, size=sample_count, replace=False)


class RandomMaskingGenerator:
    """在建筑图室外区域进行无放回采样，并生成稀疏 RSS 图。"""

    def __init__(self, input_size, sample_number, eps=1e-6):
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.height, self.width = input_size
        self.num_patches = self.height * self.width
        self.num_sample = sample_number
        self.eps = eps

    def __repr__(self):
        return f"Mask: total patches {self.num_patches}, mask patches {self.num_sample}"

    @torch.no_grad()
    def sample_indices(self, building, *, seeds=None):
        """在每张建筑图的室外区域无放回采样，返回 [B, N] 扁平像素索引。"""
        if building.ndim == 4 and building.size(1) == 1:
            building = building[:, 0]
        batch_size, height, width = building.shape
        device = building.device
        road_mask = building.reshape(batch_size, height * width) <= self.eps

        selected = []
        for i in range(batch_size):
            road_indices = torch.nonzero(road_mask[i], as_tuple=False).squeeze(1)
            num_road = road_indices.numel()
            if seeds is None:
                offsets = torch.randperm(num_road, device=device)[:self.num_sample]
            else:
                offsets = torch.as_tensor(
                    _fixed_sample_offsets(num_road, self.num_sample, seeds[i]),
                    dtype=torch.long, device=device,
                )
            selected.append(road_indices[offsets])
        return torch.stack(selected, dim=0)

    def sparse_rss(self, rss, building, *, seeds=None):
        """由完整 RSS 生成同尺寸稀疏图，同时返回选中的像素索引 [B, N]。"""
        indices = self.sample_indices(building, seeds=seeds)
        gather_index = indices.unsqueeze(1)
        flat_rss = rss.flatten(2)
        sampled_values = flat_rss.gather(2, gather_index)
        sparse = torch.zeros_like(flat_rss).scatter_(2, gather_index, sampled_values)
        return sparse.reshape_as(rss), indices


class LocalizationDataset(Dataset):
    """读取二阶段定位样本，沿用一阶段的城市划分。

    tx_xy 为左上角原点的图像坐标，antenna_xy 为对应的归一化坐标；
    building 中 1 表示建筑、0 表示室外，outdoor_mask 为布尔室外掩膜。
    """

    def __init__(self, phase="train", data_root="dataset", *, building_dir=None,
                 antenna_dir=None, map_count=700, split_seed=2026, numTx=80,
                 split_path=None, building_polarity="bright", building_threshold=0):
        super().__init__()
        self.phase = phase
        self.numTx = int(numTx)
        self.data_root = Path(data_root)
        self.signal_dir = self.data_root / "DPM"
        if building_dir is None:
            buildings = self.data_root / "buildings"
            building_dir = buildings if buildings.is_dir() else self.data_root / "build"
        self.building_dir = Path(building_dir)
        self.antenna_dir = Path(antenna_dir) if antenna_dir is not None else self.data_root / "antenna"
        self.building_polarity = building_polarity
        self.building_threshold = building_threshold

        # 与一阶段保持完全一致的城市排列与 5:1:1 划分边界。
        cities = np.random.default_rng(split_seed).permutation(map_count).tolist()
        train_end = map_count * 5 // 7
        val_end = map_count * 6 // 7
        self.city_splits = {
            "train": cities[:train_end],
            "val": cities[train_end:val_end],
            "test": cities[val_end:],
        }
        if split_path is not None:
            with Path(split_path).open(encoding="utf-8") as file:
                saved_splits = json.load(file)
            for split, expected in self.city_splits.items():
                if set(saved_splits.get(split, [])) != set(expected):
                    raise ValueError(f"{split_path}: the {split} cities do not match the stage-one split.")

        selected_cities = sorted(self.city_splits[phase])
        self.tx_positions = {}
        for map_id in selected_cities:
            with (self.antenna_dir / f"{map_id}.json").open(encoding="utf-8") as file:
                positions = json.load(file)
            self.tx_positions[map_id] = np.asarray(positions[:self.numTx], dtype=np.float64)

        self.samples = [(map_id, tx_id) for map_id in selected_cities for tx_id in range(self.numTx)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        map_id, tx_id = self.samples[index]
        name = f"{map_id}_{tx_id}"

        with Image.open(self.signal_dir / f"{name}.png") as image:
            signal = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        with Image.open(self.building_dir / f"{map_id}.png") as image:
            gray = np.asarray(image.convert("L"))

        if self.building_polarity == "bright":
            occupied = gray > self.building_threshold
        else:
            occupied = gray <= self.building_threshold

        x, y_json = self.tx_positions[map_id][tx_id]
        height, width = signal.shape
        y = height - 1 - y_json

        return {
            "signal": torch.from_numpy(signal[None]),
            "building": torch.from_numpy(occupied[None].astype(np.float32)),
            "outdoor_mask": torch.from_numpy(~occupied),
            "antenna_xy": torch.tensor([x / (width - 1), y / (height - 1)], dtype=torch.float32),
            "tx_xy": torch.tensor([x, y], dtype=torch.float32),
            "map_id": map_id,
            "tx_id": tx_id,
            "name": name,
        }