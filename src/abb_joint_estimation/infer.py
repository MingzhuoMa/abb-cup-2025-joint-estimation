"""Real-time streaming inference pipeline and CLI for ABB GoFa CRB 15000."""
from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from openpyxl import load_workbook

from abb_joint_estimation.config import (
    FPS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ROI_H,
    ROI_W,
    ROI_X1,
    ROI_X2,
    TEMPORAL_WINDOW,
)
from abb_joint_estimation.filters import WrapSafeOnlineFilter
from abb_joint_estimation.models import CausalTemporalKinematicsNet, DINOv2SpatialSoftmaxNet


def _load_state_dict(ckpt_path: str | Path, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt


class StreamingJointEstimator:
    """Strictly causal frame-by-frame 6-DoF joint angle estimator.

    Composes Stage-1 DINOv2-S + Spatial Softmax (V3), optional Stage-2 Causal Temporal
    Transformer (V4) with a 32-frame ring buffer, and optional wrap-safe SO(2) One-Euro filter.
    """

    def __init__(
        self,
        v3_ckpt: str | Path | None = None,
        v4_ckpt: str | Path | None = None,
        device: str | torch.device | None = None,
        use_roi_crop: bool = True,
        use_filter: bool = True,
        min_cutoff: float = 3.0,
        beta: float = 30.0,
        d_cutoff: float = 3.0,
        pretrained_backbone: bool = False,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.use_roi_crop = use_roi_crop
        self.use_filter = use_filter

        self.v3 = DINOv2SpatialSoftmaxNet(
            pretrained=pretrained_backbone,
            unfreeze_last_n=4,
        ).to(self.device)
        if v3_ckpt is not None:
            self.v3.load_state_dict(_load_state_dict(v3_ckpt, self.device))
        self.v3.eval()

        self.v4: CausalTemporalKinematicsNet | None = None
        if v4_ckpt is not None:
            self.v4 = CausalTemporalKinematicsNet(max_len=TEMPORAL_WINDOW).to(self.device)
            self.v4.load_state_dict(_load_state_dict(v4_ckpt, self.device))
            self.v4.eval()

        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.filter = WrapSafeOnlineFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._ring_coords: torch.Tensor | None = None
        self._ring_cls: torch.Tensor | None = None
        self._ring_sc: torch.Tensor | None = None
        self.reset()

    def reset(self) -> None:
        """Reset temporal ring buffer and online filter state."""
        self.filter.reset()
        self._ring_coords = None
        self._ring_cls = None
        self._ring_sc = None

    def preprocess_bgr(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Crop ROI (when enabled and frame is wide enough), resize to 308x224, normalize."""
        img = frame_bgr
        if self.use_roi_crop and img.shape[1] >= ROI_X2:
            img = img[:, ROI_X1:ROI_X2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != ROI_W or rgb.shape[0] != ROI_H:
            rgb = cv2.resize(rgb, (ROI_W, ROI_H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
        return (x - self._mean) / self._std

    @torch.no_grad()
    def predict_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Run strictly causal inference on a single BGR frame, returning (6,) radians."""
        x = self.preprocess_bgr(frame_bgr)
        use_amp = self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            s1_sc, feats = self.v3(x, return_features=True)
            if self.v4 is not None:
                c_vec = feats["coords"].float()
                l_vec = feats["cls_feat"].float()
                s_vec = s1_sc.float()
                if self._ring_coords is None:
                    # Repeat first frame across buffer to match left-padded segment inference
                    self._ring_coords = c_vec.unsqueeze(1).repeat(1, TEMPORAL_WINDOW, 1)
                    self._ring_cls = l_vec.unsqueeze(1).repeat(1, TEMPORAL_WINDOW, 1)
                    self._ring_sc = s_vec.unsqueeze(1).repeat(1, TEMPORAL_WINDOW, 1, 1)
                else:
                    self._ring_coords = torch.roll(self._ring_coords, -1, dims=1)
                    self._ring_cls = torch.roll(self._ring_cls, -1, dims=1)
                    self._ring_sc = torch.roll(self._ring_sc, -1, dims=1)
                    self._ring_coords[:, -1] = c_vec
                    self._ring_cls[:, -1] = l_vec
                    self._ring_sc[:, -1] = s_vec
                out_sc = self.v4(self._ring_coords, self._ring_cls, self._ring_sc)[0, -1]
            else:
                out_sc = s1_sc[0]

        q_raw = torch.atan2(out_sc[:, 0].float(), out_sc[:, 1].float()).cpu().numpy().astype(np.float32)
        if self.use_filter:
            return self.filter.step(q_raw)
        return q_raw

    def predict_video(
        self,
        video_path: str | Path,
        output_csv: str | Path | None = None,
        template_xlsx: str | Path | None = None,
        output_xlsx: str | Path | None = None,
        max_frames: int | None = None,
    ) -> np.ndarray:
        """Stream a video file and optionally write CSV and/or Excel predictions."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        self.reset()
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        preds: list[np.ndarray] = []
        t0 = time.perf_counter()
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                preds.append(self.predict_frame(frame))
                idx += 1
        finally:
            cap.release()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        arr = np.asarray(preds, dtype=np.float32)
        print(f"Processed {idx} frames in {elapsed:.2f}s ({idx / elapsed:.1f} FPS) on {self.device}")

        if output_csv is not None:
            out_csv = Path(output_csv)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            header = ["Time(s)"] + [f"position(rad)_axis_{j}" for j in range(1, 7)]
            with open(out_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                for i, row in enumerate(arr):
                    writer.writerow([f"{i / fps:.5f}"] + [f"{float(v):.6f}" for v in row])
            print(f"Saved CSV predictions to {out_csv}")

        if output_xlsx is not None:
            if template_xlsx is None:
                raise ValueError("--template-xlsx is required when --output-xlsx is specified")
            out_xlsx = Path(output_xlsx)
            out_xlsx.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(template_xlsx, out_xlsx)
            wb = load_workbook(out_xlsx)
            ws = wb.active
            for i in range(arr.shape[0]):
                for j in range(6):
                    ws.cell(row=i + 2, column=j + 2, value=float(arr[i, j]))
            wb.save(out_xlsx)
            print(f"Saved Excel predictions to {out_xlsx}")

        return arr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run real-time monocular 6-DoF joint estimation on a robot video."
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--v3-ckpt", required=True, help="Path to Stage-1 checkpoint (e.g. checkpoints/v3_best.pt).")
    parser.add_argument("--v4-ckpt", default=None, help="Optional path to Stage-2 checkpoint (e.g. checkpoints/v4_best.pt).")
    parser.add_argument("--output-csv", default=None, help="Optional output CSV path.")
    parser.add_argument("--template-xlsx", default=None, help="Blank Excel template path (required with --output-xlsx).")
    parser.add_argument("--output-xlsx", default=None, help="Optional output Excel path filled from template.")
    parser.add_argument("--device", default=None, help="Compute device ('cuda' or 'cpu'). Auto-detected if omitted.")
    parser.add_argument("--no-roi-crop", action="store_true", help="Disable horizontal ROI crop [40:1520].")
    parser.add_argument("--no-filter", action="store_true", help="Disable online velocity clamp + SO(2) One-Euro filter.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on number of frames to process.")
    args = parser.parse_args()

    estimator = StreamingJointEstimator(
        v3_ckpt=args.v3_ckpt,
        v4_ckpt=args.v4_ckpt,
        device=args.device,
        use_roi_crop=not args.no_roi_crop,
        use_filter=not args.no_filter,
    )
    estimator.predict_video(
        video_path=args.video,
        output_csv=args.output_csv,
        template_xlsx=args.template_xlsx,
        output_xlsx=args.output_xlsx,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
