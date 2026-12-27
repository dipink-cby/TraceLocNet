# TraceNet + GeoLocNet

基于稀疏 RSS 采样的两阶段无线发射源（Tx）定位代码：
- **`Trace_fin`（一阶段 / TraceNet）**：根据建筑图与稀疏 RSS 预测方向场和有效区域掩膜。
- **`Loc_fin`（二阶段 / GeoLocNet）**：加载冻结的一阶段权重，预测发射源像素坐标。

仓库已附带 **10 点采样** 的预训练权重（`Loc_fin/pretrained/Trace_10_Best.pt` 与 `Loc_fin/results/loc_dpm_10/`）。

## 环境安装

实测环境：Ubuntu 22.04 / Python 3.11 / PyTorch 2.5.1 (CUDA 12.4) / RTX 4090。

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 数据集目录

两阶段共用 700 城市划分（`split_seed=2026`，train/val/test = 500/100/100）。[请补充数据集来源说明]

- **一阶段（`Trace_fin/data/`）**：需包含 `DPM/`、`buildings/`（或 `build/`）、`direction/`、`los_masks/`。
- **二阶段（`Loc_fin/dataset/`）**：需包含 `DPM/`、`buildings/`（或 `build/`）、`antenna/`。

## 测试（使用 10 点预训练权重）

```bash
# 一阶段测试（加 --visualize 0 可跳过绘图，无需安装 matplotlib）
cd Trace_fin
python test.py --checkpoint ../Loc_fin/pretrained/Trace_10_Best.pt --data-root ./data --visualize 0

# 二阶段测试
cd ../Loc_fin
python test.py --run-dir results/loc_dpm_10 --stage1-checkpoint pretrained/Trace_10_Best.pt --data ./dataset
```

## 训练

```bash
# 一阶段训练
cd Trace_fin
python train.py --config configs/default.json --sample-num 10

# 二阶段训练（先将一阶段最佳权重放至 Loc_fin/pretrained/Trace_10_Best.pt）
cd ../Loc_fin
python train.py --stage1-checkpoint pretrained/Trace_10_Best.pt --data ./dataset
```

## 引用与协议

```bibtex
@article{[key2026],
  title   = {[论文标题]},
  author  = {[作者]},
  journal = {[期刊或会议]},
  year    = {2026}
}
```

本项目采用 [MIT License](https://www.google.com/search?q=LICENSE) 开源。
