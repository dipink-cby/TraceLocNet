# TraceLocNet (TraceNet + GeoLocNet)

基于稀疏 RSS 采样的两阶段无线发射源（Tx）定位代码：
- **`Trace`（一阶段 / TraceNet）**：根据建筑图与稀疏 RSS 预测方向场和有效区域掩膜。
- **`Loc`（二阶段 / GeoLocNet）**：加载冻结的一阶段权重，预测发射源像素坐标。

## 环境安装

实测环境：Ubuntu 22.04 / Python 3.11 / PyTorch 2.5.1 (CUDA 12.4) / RTX 4090。

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 预训练权重（10 点采样）

请从 [Releases v1.0](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fdipink-cby%2FTraceLocNet%2Freleases%2Ftag%2Fv1.0) 下载预训练权重，并按以下路径放置：
- 将 `Trace_10_Best.pt` 放入 `Loc/pretrained/Trace_10_Best.pt`
- 将 `loc_dpm_10.zip` 解压至 `Loc/results/loc_dpm_10/`

## 数据集

本项目使用公开数据集 **RadioMapSeer**（2D DPM 路径损耗仿真，256×256 像素，分辨率 1 m/pixel，每张城市地图含 80 个发射源），来自论文 *Dataset of Pathloss and ToA Radio Maps With Localization Application*（Çağkan Yapar et al., arXiv:2212.11777），原始数据可从 [IEEE Dataport](https://www.google.com/search?q=https%3A%2F%2Fieee-dataport.org%2Fdocuments%2Fdataset-pathloss-and-toa-radio-maps-localization-application)（DOI: `10.21227/0gtx-6v30`）获取。

两阶段共用前 700 张城市地图划分（`split_seed=2026`，train/val/test = 500/100/100）：
- **一阶段（`Trace/data/`）**：需包含 `DPM/`、`buildings/`、`direction/`、`los_masks/`。
- **二阶段（`Loc/dataset/`）**：需包含 `DPM/`、`buildings/`、`antenna/`。

## 测试（使用 10 点预训练权重）

```bash
# 一阶段测试
cd Trace
python test.py --checkpoint ../Loc/pretrained/Trace_10_Best.pt --data-root ./data --visualize 0

# 二阶段测试
cd ../Loc
python test.py --run-dir results/loc_dpm_10 --stage1-checkpoint pretrained/Trace_10_Best.pt --data ./dataset
```

## 训练

```bash
# 一阶段训练
cd Trace
python train.py --config configs/default.json --sample-num 10

# 二阶段训练
cd ../Loc
python train.py --stage1-checkpoint pretrained/Trace_10_Best.pt --data ./dataset
```

本项目采用 [MIT License](https://www.google.com/search?q=LICENSE) 开源。
