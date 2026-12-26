"""Extract full-30Hz DINOv2-S + Spatial Softmax features + V3 predictions for all 144,284 frames."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from abb_joint_estimation.config import (
    CKPT_DIR,
    FEATURES_V3_DIR,
    FRAME_COUNTS,
    FRAMES_ROI_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from abb_joint_estimation.models import DINOv2SpatialSoftmaxNet


class SequentialROIDataset(Dataset):
    def __init__(self, tag: str, transform: transforms.Compose) -> None:
        self.root = FRAMES_ROI_DIR / tag
        self.n = FRAME_COUNTS[tag]
        self.transform = transform

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.root / f"f_{idx:06d}.jpg") as im:
            img = im.convert("RGB")
        return self.transform(img)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = CKPT_DIR / "v3_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = DINOv2SpatialSoftmaxNet(pretrained=False, unfreeze_last_n=4).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded {ckpt_path} (best epoch {ckpt['epoch']})", flush=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    FEATURES_V3_DIR.mkdir(parents=True, exist_ok=True)
    for tag in ("train1", "train2", "pre"):
        out_path = FEATURES_V3_DIR / f"{tag}.npz"
        n = FRAME_COUNTS[tag]
        ds = SequentialROIDataset(tag, transform)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=12, pin_memory=True, prefetch_factor=4)

        coords_arr = np.empty((n, 128), dtype=np.float16)
        cls_arr = np.empty((n, 128), dtype=np.float16)
        sc_arr = np.empty((n, 6, 2), dtype=np.float16)

        t0 = time.time()
        pos = 0
        with torch.no_grad():
            for x in tqdm(loader, desc=f"Extract {tag}"):
                b = x.shape[0]
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    sc, feats = model(x, return_features=True)
                coords_arr[pos : pos + b] = feats["coords"].float().cpu().numpy().astype(np.float16)
                cls_arr[pos : pos + b] = feats["cls_feat"].float().cpu().numpy().astype(np.float16)
                sc_arr[pos : pos + b] = sc.float().cpu().numpy().astype(np.float16)
                pos += b

        assert pos == n, f"Extracted {pos} != {n}"
        np.savez(out_path, coords=coords_arr, cls_feat=cls_arr, sincos=sc_arr)
        dt = time.time() - t0
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[{tag}] saved {out_path} ({size_mb:.1f} MB) in {dt:.1f}s ({n/dt:.1f} fps)", flush=True)


if __name__ == "__main__":
    main()
