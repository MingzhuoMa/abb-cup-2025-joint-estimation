"""Parallel video-to-frame extraction for ROI (308x224) and original full-224x224 baseline cache."""
from __future__ import annotations

import csv
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from abb_joint_estimation.config import (
    CSVS,
    EXCELS,
    FRAME_COUNTS,
    FRAMES_FULL224_DIR,
    FRAMES_ROI_DIR,
    FULL_SIZE,
    LABELS_DIR,
    ROI_H,
    ROI_W,
    ROI_X1,
    ROI_X2,
    TRAIN_STRIDE,
    VIDEOS,
)
from abb_joint_estimation.splits import get_train_indices, get_val_indices


def load_csv_labels(tag: str) -> np.ndarray:
    rows = []
    with open(CSVS[tag], "r", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            rows.append([float(x) for x in row[1:7]])
    arr = np.asarray(rows, dtype=np.float32)
    assert arr.shape == (FRAME_COUNTS[tag], 6), f"Unexpected shape {arr.shape} for {tag}"
    return arr


def load_labels(tag: str) -> np.ndarray:
    """Load joint-angle labels from official Excel workbook, falling back to CSV if present."""
    excel_path = EXCELS.get(tag)
    if excel_path is not None and excel_path.exists():
        df = pd.read_excel(excel_path)
        arr = df.iloc[:, 1:7].to_numpy(dtype=np.float32)
        assert arr.shape == (FRAME_COUNTS[tag], 6), f"Unexpected shape {arr.shape} for {tag} from {excel_path}"
        return arr

    csv_path = CSVS.get(tag)
    if csv_path is not None and csv_path.exists():
        return load_csv_labels(tag)

    raise FileNotFoundError(
        f"Labels for '{tag}' not found. Expected Excel at '{excel_path}'. "
        "Place the dataset under './data/' or set the ABB_DATA_DIR environment variable "
        "(or set ABB_CSV_DIR for pre-extracted CSV label files)."
    )


def extract_one_video(tag: str) -> dict:
    t0 = time.time()
    vid_path = VIDEOS[tag]
    roi_dir = FRAMES_ROI_DIR / tag
    roi_dir.mkdir(parents=True, exist_ok=True)

    full_needed: set[int] = set()
    full_dir: Path | None = None
    if tag in ("train1", "train2"):
        full_dir = FRAMES_FULL224_DIR / tag
        full_dir.mkdir(parents=True, exist_ok=True)
        full_needed = set(get_train_indices(tag, TRAIN_STRIDE).tolist()) | set(
            get_val_indices(tag, 1).tolist()
        )
        # Save labels array
        LABELS_DIR.mkdir(parents=True, exist_ok=True)
        labels = load_labels(tag)
        np.save(LABELS_DIR / f"{tag}_joints.npy", labels)

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {vid_path}")

    expected_n = FRAME_COUNTS[tag]
    jpg_params = [int(cv2.IMWRITE_JPEG_QUALITY), 92]

    idx = 0
    full_saved = 0
    roi_saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        roi_path = roi_dir / f"f_{idx:06d}.jpg"
        if not roi_path.exists():
            crop = frame[:, ROI_X1:ROI_X2]
            roi_img = cv2.resize(crop, (ROI_W, ROI_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(roi_path), roi_img, jpg_params)
            roi_saved += 1

        if full_dir is not None and idx in full_needed:
            full_path = full_dir / f"f_{idx:06d}.jpg"
            if not full_path.exists():
                full_img = cv2.resize(frame, (FULL_SIZE, FULL_SIZE), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(full_path), full_img, jpg_params)
                full_saved += 1

        idx += 1
        if idx % 10000 == 0:
            elapsed = time.time() - t0
            print(f"[{tag}] decoded {idx}/{expected_n} ({idx/elapsed:.1f} fps)", flush=True)

    cap.release()
    assert idx == expected_n, f"[{tag}] frame count mismatch: got {idx}, expected {expected_n}"
    elapsed = time.time() - t0
    msg = {
        "tag": tag,
        "frames": idx,
        "roi_saved": roi_saved,
        "full_saved": full_saved,
        "elapsed_s": round(elapsed, 1),
    }
    print(f"[{tag}] DONE: {msg}", flush=True)
    return msg


def main() -> None:
    t0 = time.time()
    tags = ["train1", "train2", "pre"]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=3) as pool:
        results = pool.map(extract_one_video, tags)
    print(f"All videos extracted in {time.time() - t0:.1f}s: {results}")


if __name__ == "__main__":
    main()
