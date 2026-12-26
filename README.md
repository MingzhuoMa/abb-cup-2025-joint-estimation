# ABB GoFa CRB 15000 视觉关节状态估计 (2025 ABB Cup)

面向 **ABB GoFa™ CRB 15000-5/0.95** 协作机械臂的实时单目视觉 6-DoF 关节角度估计框架。融合**无泄露时钟漂移校准**、**DINOv2-S + 2D Spatial Softmax**、**CRB 15000 可微正运动学（FK）约束**、**严格因果 Temporal Transformer** 与 **SO(2) 在线 One-Euro 滤波**，在保持 **230.6 FPS（4.34 ms/帧）** 端到端流式推理速度的同时，将双视角同步验证集加权 MAE 从 **`3.66°` 降至 `0.13°`（加滤波 `0.16°`）**，跳变帧率从 **`5.83%` 降至 `0.00%`**。

> Real-time monocular 6-DoF joint state estimation for the **ABB GoFa™ CRB 15000-5/0.95** cobot. Combines leak-free camera-encoder clock-drift calibration, DINOv2-Small + differentiable 2D Spatial Softmax, CRB 15000 differentiable forward kinematics loss, a strictly causal Temporal Transformer, and a wrap-safe SO(2) One-Euro filter.

---

## 核心指标 / Headline Results

| 指标 | V0_raw (未同步 ResNet18) | V4 (因果 Transformer) | V4+Filter (最终流式方案) | 提升 |
| :--- | :---: | :---: | :---: | :---: |
| **Weighted MAE** (`0.7×1ax + 0.3×Multi`) | 3.66° | **0.13°** | 0.16° | **-96.4% / -95.6%** |
| **FK 末端 3D 误差** | 66.7 mm | **2.6 mm** | 3.4 mm | **-96.1% / -94.9%** |
| **FK 末端姿态误差** | 6.42° | **0.30°** | **0.30°** | **-95.3%** |
| **抖动 Jitter** `mean(\|Δ²q\|)` | 0.03260 rad | 0.00293 rad | **0.00198 rad** | **-93.9%** |
| **跳变帧率** (`max\|Δq\| > 0.2 rad`) | 5.83% | **0.00%** | **0.00%** | **完全消除** |
| **端到端流式延迟** (RTX 4060 Laptop, B=1, BF16) | — | — | **4.34 ms (230.6 FPS)** | P95: 5.38 ms |

---

## 系统架构 / Pipeline Architecture

```mermaid
flowchart LR
    A["30 Hz RGB Frame"] --> B["ROI Crop (40:1520 -> 308x224)"]
    B --> C["DINOv2-S/14 Backbone"]
    C --> D["2D Spatial Softmax (64 Keypoints) + CLS"]
    D --> E["SO(2) Unit-Circle Head (sin q, cos q)"]
    D --> F["32-Frame Causal Ring Buffer"]
    E --> F
    F --> G["Causal Temporal Transformer"]
    G --> H["URDF Velocity Clamp + SO(2) One-Euro Filter"]
    H --> I["6-DoF Joint Angles (rad)"]
```

---

## 方法亮点 / Methodology

1. **相机-编码器时钟漂移校准 (`sync_labels.py`)**
   - 仅在 **TRAIN_SEGMENTS** 内部窗口上通过 ROI 帧差能量与关节角速度互相关估计滞后，并用 Huber-like (`soft_l1`) 稳健线性拟合 `k(t) = a + b·t`。
   - 对 `(sin q, cos q)` 做圆周安全的亚帧线性重采样，并用末端黄色 `GP 3.8` 负载块纵坐标与 `sin(J5)` / `cos(J6)` 做独立物理验证：
     - `Train1 (Angle1)`：`+6.98` 帧线性漂移至 **`+16.09` 帧**（拟合 RMSE `0.42` 帧）；`P6_J6` 相关性从 `0.400` 升至 **`0.937`**（残余滞后 `+0` 帧）。
     - `Train2 (Angle2)`：`-1.04` 帧线性漂移至 **`+4.68` 帧**（拟合 RMSE `0.44` 帧）；`P6_J6` 残余滞后 `+0` 帧。
2. **零泄露周期级切分 (`splits.py`)**
   - 对 `Train1 (70,328 帧)` 和 `Train2 (59,723 帧)` 的每个单轴与多轴阶段保留末尾 ~20% 完整周期作为验证集，训练与验证间强制留出 **≥60 帧安全隔离带**。
3. **视觉几何骨干 (`models.py`)**
   - 采用 `vit_small_patch14_dinov2.lvd142m` (2023) 配合 2D Spatial Softmax 提取 64 个动态可微关键点坐标，输出单位圆 SO(2) 连续表示 `(sin q, cos q)`，从根源消除 `±π` 跳变梯度奇异。
4. **CRB 15000 可微正运动学约束 (`kinematics.py`)**
   - 基于 ROS-Industrial `abb_crb15000_support` 官方 URDF 参数，含末端黄色 `GP 3.8` 非对称负载偏置 `(0.10, 0.0, -0.06) m`，联合监督肘部、腕部、法兰、负载偏置点 3D 位置与 SO(3) 法兰旋转矩阵。
5. **因果时序精修与在线滤波 (`train_temporal.py`, `filters.py`)**
   - 3 层严格因果 Transformer（通过未来-过去泄露 `< 1e-6` 断言验证）在 32 帧环形缓冲上精修残差，配合 SO(2) 速度/加速度一致性损失；末端接入基于 CRB 15000 官方 URDF 关节速度上限的限幅器与 SO(2) One-Euro 滤波器。

> **技术时间线合规**：所有预训练骨干与方法均基于 2025 年 8 月前成熟开源技术（`DINOv2` [2023]、`Spatial Softmax` [2016]、`One-Euro Filter` [2012]）。

---

## 实验结果 / Experimental Results

完整自动生成报告见 [outputs/experiment_report.md](outputs/experiment_report.md)，汇总 JSON 见 [outputs/metrics.json](outputs/metrics.json) 与 [outputs/clock_sync_report.json](outputs/clock_sync_report.json)。

### 1. 递进消融实验（双视角零泄露同步验证集）

| 版本 | Weighted MAE (°) | 单轴 MAE (°) | 多轴 MAE (°) | 腕部 J4-J6 (°) | FK 末端 3D 误差 (mm) | FK 姿态误差 (°) | 抖动 Jitter (rad) | max \|Δq\| (rad) | 跳变帧率 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V0_raw (未同步原版 ResNet18) | 3.66 | 2.71 | 5.87 | 4.50 | 66.7 | 6.42 | 0.03260 | 2.293 | 5.83 |
| V0_sync (时钟同步 ResNet18) | 0.75 | 0.73 | 0.80 | 0.85 | 13.0 | 2.04 | 0.00717 | 0.266 | 0.20 |
| V1 (+ROI/DR +SO(2)) | 0.32 | 0.31 | 0.34 | 0.36 | 5.7 | 0.78 | 0.00367 | 0.243 | 0.09 |
| V2 (DINOv2-S + Spatial Softmax) | 0.41 | 0.38 | 0.47 | 0.46 | 7.4 | 1.01 | 0.00614 | 0.415 | 0.66 |
| V3 (+CRB15000 可微 FK Loss) | 0.38 | 0.35 | 0.46 | 0.45 | 6.6 | 0.98 | 0.00591 | 0.413 | 0.64 |
| V4 (+因果 Temporal Transformer) | 0.13 | 0.10 | 0.20 | 0.15 | 2.6 | 0.30 | 0.00293 | 0.173 | 0.00 |
| **V4+Filter (+限速 & One-Euro)** | **0.16** | **0.11** | **0.27** | **0.18** | **3.4** | **0.30** | **0.00198** | **0.129** | **0.00** |

### 2. 各关节 MAE (°) 对比

| 模型 | J1 | J2 | J3 | J4 | J5 | J6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| V0_raw | 3.90 | 3.17 | 3.40 | 2.77 | 6.06 | 4.66 |
| V0_sync | 0.68 | 0.44 | 0.89 | 0.64 | 0.95 | 0.95 |
| V3 (DINOv2+SSM+FK) | 0.38 | 0.28 | 0.34 | 0.26 | 0.58 | 0.50 |
| **V4+Filter (Ours)** | **0.17** | **0.16** | **0.19** | **0.06** | **0.29** | **0.18** |

### 3. 跨视角零样本泛化（仅用 Angle1 训练 → 未见 Angle2 验证集）

| 模型 | Angle1 (同视角) wMAE (°) | Angle2 (跨视角) wMAE (°) | Angle2 腕部 J4-J6 (°) | Angle2 FK 3D (mm) |
| :--- | :---: | :---: | :---: | :---: |
| V0_Angle1Only (ResNet18) | 0.78 | 17.86 | 16.61 | 381.1 |
| **V3_Angle1Only (DINOv2+SSM+DR+FK)** | **0.49** | **6.86** | **7.04** | **148.2** |

### 4. 初赛测试视频 `Pre_Angle1` (14,233 帧) 前后对比

| 版本 | 抖动 Jitter (rad) | max \|Δq\| (rad) | 跳变帧率 (>0.2 rad) |
| :--- | :---: | :---: | :---: |
| 原版提交 (ResNet18) | 0.02229 | 2.234 | 3.52% |
| V3 (DINOv2+SSM+FK) | 0.00681 | 0.309 | 0.40% |
| V4 (Causal Trans.) | 0.00502 | 0.167 | 0.00% |
| **V4+Filter (Ours)** | **0.00335** | **0.129** | **0.00%** |

### 5. 端到端流式推理延迟（RTX 4060 Laptop GPU, Batch=1, BF16）

- **平均延迟**：`4.34 ms/frame`（**`230.6 FPS`**）
- **P95 延迟**：`5.38 ms/frame`（**`186.0 FPS`**）
- **P99 延迟**：`5.90 ms/frame`
- 统计范围包含完整 `DINOv2-S + Spatial Softmax + 32 帧因果 Transformer 环形缓冲 + 在线 One-Euro 滤波`。

---

## 可视化结果 / Visualizations

| 消融实验对比 | 相机-编码器时钟漂移校准 |
| :---: | :---: |
| ![Ablation Comparison](outputs/figures/ablation_comparison.png) | ![Clock Drift Calibration](outputs/figures/clock_drift_calibration.png) |

| Learned Spatial Softmax 关键点 | 验证集轨迹细节 |
| :---: | :---: |
| ![Spatial Softmax Keypoints](outputs/figures/spatial_softmax_keypoints.png) | ![Validation Trajectory Detail](outputs/figures/val_trajectory_detail.png) |

| `Pre_Angle1` 测试视频前后对比 |
| :---: |
| ![Pre_Angle1 Before vs After](outputs/figures/pre_before_after.png) |

---

## 仓库结构 / Repository Layout

```text
abb-cup-2025-joint-estimation/
├── pyproject.toml
├── requirements.txt
├── LICENSE
├── README.md
├── src/abb_joint_estimation/
│   ├── __init__.py
│   ├── config.py              # 环境变量/相对路径配置与物理常量
│   ├── data_prep.py           # 并行抽帧与标签解析（Excel 优先，CSV 兜底）
│   ├── sync_labels.py         # 无泄露线性时钟漂移校准与物理验证
│   ├── splits.py              # 周期级零泄露训练/验证切分
│   ├── kinematics.py          # ABB CRB 15000 可微正运动学与 FKLoss
│   ├── models.py              # ResNet18 / DINOv2-S+SSM / Causal Temporal Transformer
│   ├── filters.py             # 速度限幅 + SO(2) 在线 One-Euro 滤波
│   ├── metrics.py             # 圆周误差、FK 3D/姿态误差与平滑度指标
│   ├── train_stage1.py        # Stage-1 消融训练与全 30Hz 验证
│   ├── extract_features.py    # 抽取全量 30Hz 特征与 V3 预测
│   ├── train_temporal.py      # Stage-2 因果时序训练与延迟基准
│   ├── evaluate_and_plot.py   # 导出预测表、消融图表与实验报告
│   └── infer.py               # 端到端实时流式推理 API 与 CLI
├── tests/
│   └── test_core.py           # 零数据集核心单元测试
└── outputs/
    ├── experiment_report.md
    ├── metrics.json
    ├── clock_sync_report.json
    ├── latency.json
    ├── metrics_*.json
    └── figures/*.png
```

> 说明：受体积与赛题版权限制，本仓库**不包含** 2025 ABB Cup 原始视频/Excel 数据集、特征缓存及训练好的 `.pt` 模型权重。

---

## 快速开始 / Quick Start

### 1. 安装环境

```bash
git clone https://github.com/MingzhuoMa/abb-cup-2025-joint-estimation.git
cd abb-cup-2025-joint-estimation

python3 -m venv .venv
source .venv/bin/activate

# 建议先按本机 CUDA 版本安装 PyTorch，例如 CUDA 12.4：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

### 2. 运行零数据集单元测试

```bash
python -m unittest discover -s tests -v
```

### 3. 准备数据并复现完整训练流程

将 2025 ABB Cup 赛题目录放在 `./data/` 下（或通过 `ABB_DATA_DIR` 指定路径），目录结构如下：

```text
data/
├── Excel/
│   ├── ABB2025CUP_Train_20250319_30Cycle_Angle1.xlsx
│   ├── ABB2025CUP_Train_20250320_40Cycle_Angle2.xlsx
│   └── ABB2025CUP_Pre_20250319_5Cycle_Angle1_Template.xlsx
└── Videos/
    ├── ABB2025CUP_Train_20250319_30Cycle_Angle1_noaudio.MOV
    ├── ABB2025CUP_Train_20250320_40Cycle_Angle2_noaudio.MOV
    └── ABB2025CUP_Pre_20250319_5Cycle_Angle1_noaudio.MOV
```

按顺序执行：

```bash
export ABB_DATA_DIR=/path/to/2025_ABB_Cup_dataset   # 若已放入 ./data 则可省略

# 1. 并行提取 ROI/Full 图像帧与标签
abb-prep

# 2. 无泄露时钟漂移校准
abb-sync

# 3. 训练 Stage-1 模型（可按需跑全部消融版本 v0_raw / v0 / v0_a1 / v1 / v2 / v3 / v3_a1）
abb-train-stage1 --exp v3 --batch_size 32

# 4. 抽取全量 30Hz V3 特征并训练 Stage-2 因果 Temporal Transformer (V4)
abb-extract-features
abb-train-temporal

# 5. 生成完整图表、汇总 JSON 与实验报告（需已跑完所有消融实验）
abb-eval
```

*(也可直接通过 `python -m abb_joint_estimation.<module>` 运行各模块。若使用预先导出的 CSV 标签，可额外设置 `ABB_CSV_DIR`；如需与历史提交 Excel 对比，可设置 `ABB_ORIG_PRE_EXCEL`。)*

### 4. 流式推理 / Streaming Inference

使用自行训练或本地保存的 `v3_best.pt` 与 `v4_best.pt` 进行推理：

```bash
# CLI：输出 CSV 或填充官方 Excel 模板
abb-infer \
  --video /path/to/video.MOV \
  --v3-ckpt checkpoints/v3_best.pt \
  --v4-ckpt checkpoints/v4_best.pt \
  --output-csv outputs/pred.csv \
  --template-xlsx data/Excel/ABB2025CUP_Pre_20250319_5Cycle_Angle1_Template.xlsx \
  --output-xlsx outputs/pred.xlsx
```

Python API：

```python
import cv2
from abb_joint_estimation import StreamingJointEstimator

estimator = StreamingJointEstimator(
    v3_ckpt="checkpoints/v3_best.pt",
    v4_ckpt="checkpoints/v4_best.pt",
)
cap = cv2.VideoCapture("video.MOV")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    joints_rad = estimator.predict_frame(frame)  # shape: (6,), float32
cap.release()
```

---

## License

本项目采用 [MIT License](LICENSE) 开源。
