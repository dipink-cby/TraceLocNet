"""一阶段方向场与有效区域掩膜数据集及室外稀疏 RSS 采样模块。"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


__all__ = [
    "DirectionDataset",
    "RandomMaskingGenerator",
    "fixed_sample_seeds",
]


def fixed_sample_seeds(map_ids, tx_ids, seed=42):
    """为验证或测试中的每个 (map_id, tx_id) 生成独立的固定采样种子。"""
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
    """在建筑图室外区域无放回采样，并生成稀疏 RSS 图。"""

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


class DirectionDataset(Dataset):
    """读取第一阶段 DPM、建筑图、方向标签和逐像素 LoS 缓存。"""

    def __init__(self, phase="train", data_root="data", *, building_dir=None,
                 direction_dir=None, los_dir=None, map_count=700, split_seed=2026):
        super().__init__()
        root = Path(data_root)
        self.signal_dir = root / "DPM"
        if building_dir is None:
            trace_building_dir = root / "buildings"
            building_dir = trace_building_dir if trace_building_dir.is_dir() else root / "build"
        self.building_dir = Path(building_dir)
        self.direction_dir = Path(direction_dir) if direction_dir is not None else root / "direction"
        if los_dir is None:
            los_dir = Path("outputs/los_masks")
            if not los_dir.is_dir() and (root / "los_masks").is_dir():
                los_dir = root / "los_masks"
        self.los_dir = Path(los_dir)

        # 保持 700 城市排列和 500/100/100 划分（split_seed=2026）。
        cities = np.random.default_rng(split_seed).permutation(map_count)
        train_end = map_count * 5 // 7
        val_end = map_count * 6 // 7
        splits = {
            "train": cities[:train_end],
            "val": cities[train_end:val_end],
            "test": cities[val_end:],
        }
        selected_cities = set(splits[phase])

        labels = {}
        for path in self.direction_dir.glob("*.npz"):
            match = re.fullmatch(r"([0-9]+)_([0-9]+)\.npz", path.name)
            if match is None:
                continue
            map_id, tx_id = map(int, match.groups())
            if map_id in selected_cities:
                labels[(map_id, tx_id)] = path
        self.samples = [(map_id, tx_id, labels[map_id, tx_id]) for map_id, tx_id in sorted(labels)]

    def _sample_paths(self, map_id, tx_id):
        name = f"{map_id}_{tx_id}"
        return (
            self.signal_dir / f"{name}.png",
            self.building_dir / f"{map_id}.png",
            self.los_dir / f"{name}.npz",
        )

    def __len__(self):
        return len(self.samples)

    def _load_spatial_labels(self, map_id, tx_id, direction_path, *, mask_only=False):
        """读取建筑掩膜、方向标签与逐像素 LoS 掩码。"""
        _, building_path, los_path = self._sample_paths(map_id, tx_id)
        with Image.open(building_path) as image:
            gray = np.asarray(image.convert("L"))
        with np.load(direction_path, allow_pickle=False) as label:
            uv = None if mask_only else np.asarray(label["uv"], dtype=np.float32)
            m = label["m"]
        with np.load(los_path, allow_pickle=False) as cache:
            los = None if mask_only else cache["los_mask"]
            metadata = json.loads(cache["metadata_json"].item()) if "metadata_json" in cache.files else {}

        polarity = metadata.get("building_polarity", "bright")
        threshold = metadata.get("building_threshold", 0)
        occupied = gray > threshold if polarity == "bright" else gray <= threshold
        return occupied, uv, m, los

    def count_mask_classes(self, *, on_sample_counted=None):
        """汇总室外 m=1 与 m=0 像素数。"""
        positive_pixels = 0
        negative_pixels = 0
        for map_id, tx_id, direction_path in self.samples:
            occupied, _, m, _ = self._load_spatial_labels(
                map_id, tx_id, direction_path, mask_only=True,
            )
            sample_positive = int(np.count_nonzero(m))
            sample_outdoor = m.size - int(np.count_nonzero(occupied))
            positive_pixels += sample_positive
            negative_pixels += sample_outdoor - sample_positive
            if on_sample_counted is not None:
                on_sample_counted()
        return {"positive_pixels": positive_pixels, "negative_pixels": negative_pixels}

    def __getitem__(self, index):
        map_id, tx_id, direction_path = self.samples[index]
        name = f"{map_id}_{tx_id}"
        signal_path, _, _ = self._sample_paths(map_id, tx_id)
        with Image.open(signal_path) as image:
            signal = np.asarray(image.convert("L"), dtype=np.float32) / 255.0

        occupied, uv, m, los = self._load_spatial_labels(map_id, tx_id, direction_path)
        return {
            "signal": signal[None],
            "building": occupied[None].astype(np.float32),
            "outdoor_mask": ~occupied,
            "uv": uv,
            "m": m,
            "los_mask": los,
            "map_id": map_id,
            "tx_id": tx_id,
            "name": name,
        }