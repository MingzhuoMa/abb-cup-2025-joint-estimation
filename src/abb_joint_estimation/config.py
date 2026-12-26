"""Central configuration for the upgraded ABB GoFa CRB 15000 project."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = (
    Path(os.environ["ABB_PROJECT_DIR"]).expanduser().resolve()
    if os.environ.get("ABB_PROJECT_DIR")
    else Path(__file__).resolve().parents[2]
)

if os.environ.get("ABB_DATA_DIR"):
    DATA_DIR = Path(os.environ["ABB_DATA_DIR"]).expanduser().resolve()
elif (PROJECT_DIR / "data").exists():
    DATA_DIR = PROJECT_DIR / "data"
elif (PROJECT_DIR.parent / "2025 ABB Cup 赛题资料").exists():
    DATA_DIR = PROJECT_DIR.parent / "2025 ABB Cup 赛题资料"
else:
    DATA_DIR = PROJECT_DIR / "data"

CACHE_DIR = PROJECT_DIR / "cache"
FRAMES_ROI_DIR = CACHE_DIR / "frames_roi"
FRAMES_FULL224_DIR = CACHE_DIR / "frames_full224"
LABELS_DIR = CACHE_DIR / "labels"
FEATURES_V3_DIR = CACHE_DIR / "features_v3"

CKPT_DIR = PROJECT_DIR / "checkpoints"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

VIDEOS = {
    "train1": DATA_DIR / "Videos" / "ABB2025CUP_Train_20250319_30Cycle_Angle1_noaudio.MOV",
    "train2": DATA_DIR / "Videos" / "ABB2025CUP_Train_20250320_40Cycle_Angle2_noaudio.MOV",
    "pre": DATA_DIR / "Videos" / "ABB2025CUP_Pre_20250319_5Cycle_Angle1_noaudio.MOV",
}

EXCELS = {
    "train1": DATA_DIR / "Excel" / "ABB2025CUP_Train_20250319_30Cycle_Angle1.xlsx",
    "train2": DATA_DIR / "Excel" / "ABB2025CUP_Train_20250320_40Cycle_Angle2.xlsx",
}

_csv_dir_env = os.environ.get("ABB_CSV_DIR")
if _csv_dir_env:
    _csv_dir = Path(_csv_dir_env).expanduser().resolve()
    CSVS: dict[str, Path] = {
        "train1": _csv_dir / "train1_data_list.csv",
        "train2": _csv_dir / "train2_data_list.csv",
    }
elif (PROJECT_DIR.parent / "abb_cup_project" / "frames_Train").exists():
    _csv_dir = PROJECT_DIR.parent / "abb_cup_project" / "frames_Train"
    CSVS = {
        "train1": _csv_dir / "train1_data_list.csv",
        "train2": _csv_dir / "train2_data_list.csv",
    }
else:
    CSVS = {}

PRE_BLANK_TEMPLATE = DATA_DIR / "Excel" / "ABB2025CUP_Pre_20250319_5Cycle_Angle1_Template.xlsx"

if os.environ.get("ABB_ORIG_PRE_EXCEL"):
    PRE_ORIG_SUBMISSION: Path | None = Path(os.environ["ABB_ORIG_PRE_EXCEL"]).expanduser().resolve()
else:
    _default_orig = (
        PROJECT_DIR.parent
        / "abb_cup_project"
        / "Excel"
        / "ABB2025CUP_Pre_20250319_5Cycle_Angle1_Template.xlsx"
    )
    PRE_ORIG_SUBMISSION = _default_orig if _default_orig.exists() else None

PRE_UPGRADED_OUTPUT = OUTPUT_DIR / "ABB2025CUP_Pre_20250319_5Cycle_Angle1_Upgraded.xlsx"

FRAME_COUNTS = {
    "train1": 70328,
    "train2": 59723,
    "pre": 14233,
}

VIEW_NAMES = {
    "train1": "Angle1",
    "train2": "Angle2",
    "pre": "Pre_Angle1",
}

FPS = 30.0
DT = 1.0 / FPS

# Universal aspect-preserving ROI crop (never clips yellow GP 3.8 payload)
ROI_X1 = 40
ROI_X2 = 1520
ROI_W = 308  # 22 patches * 14
ROI_H = 224  # 16 patches * 14
FULL_SIZE = 224

# Official ABB CRB 15000-5/0.95 URDF joint velocity limits (rad/s)
CRB15000_VEL_LIMITS_RAD_S = [
    2.181661564992912,
    2.181661564992912,
    2.443460952792061,
    3.490658503988659,
    3.490658503988659,
    3.490658503988659,
]
VEL_CLAMP_FACTOR = 1.15
VEL_CLAMP_PER_FRAME = [v * DT * VEL_CLAMP_FACTOR for v in CRB15000_VEL_LIMITS_RAD_S]

SPIKE_THRESHOLD_RAD = 0.20

SEED = 42
TRAIN_STRIDE = 4

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Strict pre-August-2025 pretrained vision foundation model (Meta AI, April 2023)
DINO_MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
TEMPORAL_WINDOW = 32
TEMPORAL_STRIDE = 2
