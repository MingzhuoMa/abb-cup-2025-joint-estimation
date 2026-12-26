"""Stage-1 training and full-30Hz validation for V0, V0_a1, V1, V2, V3, V3_a1."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from abb_joint_estimation.config import (
    CKPT_DIR,
    FRAMES_FULL224_DIR,
    FRAMES_ROI_DIR,
    FRAME_COUNTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LABELS_DIR,
    OUTPUT_DIR,
    SEED,
    TRAIN_STRIDE,
)
from abb_joint_estimation.kinematics import FKLoss, angles_to_sincos_np, sincos_to_angles_np
from abb_joint_estimation.metrics import evaluate_predictions, format_metrics_line
from abb_joint_estimation.models import DINOv2SpatialSoftmaxNet, ResNet18Baseline, ResNet18SO2
from abb_joint_estimation.splits import VAL_SEGMENTS, get_train_indices, get_val_indices


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FrameJointDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[str, int]],
        img_root: Path,
        labels_by_tag: dict[str, np.ndarray],
        transform: transforms.Compose,
        return_sincos: bool = True,
    ) -> None:
        self.samples = samples
        self.img_root = img_root
        self.labels_by_tag = labels_by_tag
        self.transform = transform
        self.return_sincos = return_sincos

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        tag, frame_idx = self.samples[idx]
        img_path = self.img_root / tag / f"f_{frame_idx:06d}.jpg"
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        x = self.transform(img)
        q = self.labels_by_tag[tag][frame_idx]
        if self.return_sincos:
            y = torch.from_numpy(angles_to_sincos_np(q))
        else:
            y = torch.from_numpy(q.astype(np.float32))
        return x, y, tag, frame_idx


def build_transforms(is_train: bool, use_dr: bool) -> transforms.Compose:
    if is_train and use_dr:
        return transforms.Compose(
            [
                transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.05),
                transforms.RandomAffine(degrees=3.0, translate=(0.04, 0.04), scale=(0.94, 1.06)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                transforms.RandomErasing(p=0.10, scale=(0.02, 0.06)),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_samples(tags: tuple[str, ...], split: str, stride: int) -> list[tuple[str, int]]:
    out = []
    for tag in tags:
        idxs = get_train_indices(tag, stride) if split == "train" else get_val_indices(tag, stride)
        out.extend((tag, int(i)) for i in idxs)
    return out


def predict_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    is_sincos: bool,
    use_bf16: bool = True,
) -> dict[str, np.ndarray]:
    model.eval()
    preds = {tag: np.full((FRAME_COUNTS[tag], 6), np.nan, dtype=np.float32) for tag in ("train1", "train2")}
    with torch.no_grad():
        for x, _y, tags, fidxs in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                out = model(x)
            out_np = out.float().cpu().numpy()
            if is_sincos:
                q_np = sincos_to_angles_np(out_np)
            else:
                q_np = out_np
            for i, (t, fi) in enumerate(zip(tags, fidxs.tolist())):
                preds[t][fi] = q_np[i]
    return preds


def eval_fast_mae(
    model: nn.Module,
    loader: DataLoader,
    labels_by_tag: dict[str, np.ndarray],
    device: torch.device,
    is_sincos: bool,
    tags: tuple[str, ...],
) -> tuple[float, float, float]:
    """Compute strided val single-axis, multi-axis, and weighted MAE (deg) quickly."""
    model.eval()
    single_errs = []
    multi_errs = []
    seg_lookup: dict[tuple[str, int], bool] = {}
    for tag in tags:
        for seg in VAL_SEGMENTS[tag]:
            for idx in range(seg.start, seg.end):
                seg_lookup[(tag, idx)] = seg.is_single_axis
    with torch.no_grad():
        for x, _y, b_tags, fidxs in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x)
            out_np = out.float().cpu().numpy()
            q_pred = sincos_to_angles_np(out_np) if is_sincos else out_np
            for i, (t, fi) in enumerate(zip(b_tags, fidxs.tolist())):
                gt = labels_by_tag[t][fi]
                diff = np.abs(np.degrees(np.arctan2(np.sin(q_pred[i] - gt), np.cos(q_pred[i] - gt))))
                if seg_lookup[(t, fi)]:
                    single_errs.append(diff)
                else:
                    multi_errs.append(diff)
    s_mae = float(np.mean(single_errs))
    m_mae = float(np.mean(multi_errs))
    w_mae = 0.7 * s_mae + 0.3 * m_mae
    return s_mae, m_mae, w_mae


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, choices=["v0", "v0_raw", "v0_a1", "v1", "v2", "v3", "v3_a1"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=12)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone_lr", type=float, default=None)
    parser.add_argument("--labels_suffix", type=str, default="_synced")
    parser.add_argument("--eval_only_ckpt", type=str, default=None)
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp = args.exp

    cfg = {
        "v0_raw": dict(img_root=FRAMES_FULL224_DIR, train_tags=("train1", "train2"), val_sel_tags=("train1", "train2"), dr=False, arch="r18_raw",  fk=0.0, epochs=10, lr=1e-4, backbone_lr=0.0,  opt="adam",  sched=False),
        "v0":     dict(img_root=FRAMES_FULL224_DIR, train_tags=("train1", "train2"), val_sel_tags=("train1", "train2"), dr=False, arch="r18_raw",  fk=0.0, epochs=10, lr=1e-4, backbone_lr=0.0,  opt="adam",  sched=False),
        "v0_a1":  dict(img_root=FRAMES_FULL224_DIR, train_tags=("train1",),          val_sel_tags=("train1",),           dr=False, arch="r18_raw",  fk=0.0, epochs=10, lr=1e-4, backbone_lr=0.0,  opt="adam",  sched=False),
        "v1":     dict(img_root=FRAMES_ROI_DIR,     train_tags=("train1", "train2"), val_sel_tags=("train1", "train2"), dr=True,  arch="r18_so2",  fk=0.0, epochs=12, lr=4e-4, backbone_lr=0.0,  opt="adamw", sched=True),
        "v2":     dict(img_root=FRAMES_ROI_DIR,     train_tags=("train1", "train2"), val_sel_tags=("train1", "train2"), dr=True,  arch="dino_ssm", fk=0.0, epochs=12, lr=4e-4, backbone_lr=4e-5, opt="adamw", sched=True),
        "v3":     dict(img_root=FRAMES_ROI_DIR,     train_tags=("train1", "train2"), val_sel_tags=("train1", "train2"), dr=True,  arch="dino_ssm", fk=0.5, epochs=12, lr=4e-4, backbone_lr=4e-5, opt="adamw", sched=True),
        "v3_a1":  dict(img_root=FRAMES_ROI_DIR,     train_tags=("train1",),          val_sel_tags=("train1",),           dr=True,  arch="dino_ssm", fk=0.5, epochs=10, lr=4e-4, backbone_lr=4e-5, opt="adamw", sched=True),
    }[exp]

    epochs = args.epochs if args.epochs is not None else cfg["epochs"]
    lr_head = args.lr if args.lr is not None else cfg["lr"]
    lr_bb = args.backbone_lr if args.backbone_lr is not None else cfg["backbone_lr"]
    is_sincos = cfg["arch"] != "r18_raw"

    print(f"=== Running {exp} | epochs={epochs} | batch={args.batch_size} | lr={lr_head} | bb_lr={lr_bb} | labels_suffix={args.labels_suffix} ===", flush=True)
    labels_by_tag = {t: np.load(LABELS_DIR / f"{t}_joints{args.labels_suffix}.npy") for t in ("train1", "train2")}

    val_full_samples = build_samples(("train1", "train2"), "val", 1)
    val_full_ds = FrameJointDataset(val_full_samples, cfg["img_root"], labels_by_tag, build_transforms(False, False), is_sincos)
    val_full_loader = DataLoader(val_full_ds, batch_size=128, shuffle=False, num_workers=args.num_workers, pin_memory=True, prefetch_factor=4)

    if cfg["arch"] == "r18_raw":
        model = ResNet18Baseline(pretrained=True).to(device)
    elif cfg["arch"] == "r18_so2":
        model = ResNet18SO2(pretrained=True).to(device)
    else:
        model = DINOv2SpatialSoftmaxNet(pretrained=True, unfreeze_last_n=4).to(device)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.eval_only_ckpt is not None:
        ckpt = torch.load(args.eval_only_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        preds_full = predict_on_loader(model, val_full_loader, device, is_sincos=is_sincos, use_bf16=True)
        metrics = evaluate_predictions(preds_full, labels_by_tag, tags=("train1", "train2"))
        metrics["exp"] = exp
        metrics["best_epoch"] = int(ckpt["epoch"])
        metrics["eval_only_ckpt"] = args.eval_only_ckpt
        metrics["labels_suffix"] = args.labels_suffix
        print(format_metrics_line(f"{exp} (ALL)", metrics), flush=True)
        for vname, vm in metrics["by_view"].items():
            print("  " + format_metrics_line(f"{exp} [{vname}]", vm), flush=True)
        np.savez_compressed(OUTPUT_DIR / f"preds_{exp}.npz", train1=preds_full["train1"], train2=preds_full["train2"])
        with open(OUTPUT_DIR / f"metrics_{exp}.json", "w") as f:
            json.dump(metrics, f, indent=2)
        return

    train_samples = build_samples(cfg["train_tags"], "train", TRAIN_STRIDE)
    val_fast_samples = build_samples(cfg["val_sel_tags"], "val", 4)

    train_ds = FrameJointDataset(train_samples, cfg["img_root"], labels_by_tag, build_transforms(True, cfg["dr"]), is_sincos)
    val_fast_ds = FrameJointDataset(val_fast_samples, cfg["img_root"], labels_by_tag, build_transforms(False, False), is_sincos)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)
    val_fast_loader = DataLoader(val_fast_ds, batch_size=128, shuffle=False, num_workers=args.num_workers, pin_memory=True, prefetch_factor=4)

    print(f"Dataset sizes: train={len(train_ds)}, val_fast={len(val_fast_ds)}, val_full={len(val_full_ds)}", flush=True)

    if cfg["arch"] == "r18_raw":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_head)
    elif cfg["arch"] == "r18_so2":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(model.get_param_groups(backbone_lr=lr_bb, head_lr=lr_head, weight_decay=1e-4))

    total_steps = epochs * len(train_loader)
    if cfg["sched"]:
        warmup_steps = len(train_loader) if cfg["arch"] == "dino_ssm" else 0
        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None

    mse_loss = nn.MSELoss()
    so2_loss = nn.SmoothL1Loss(beta=0.05)
    fk_loss_fn = FKLoss().to(device) if cfg["fk"] > 0 else None

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CKPT_DIR / f"{exp}_best.pt"
    best_wmae = 1e9
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_fk = 0.0
        pbar = tqdm(train_loader, desc=f"{exp} E{epoch:02d}/{epochs}", leave=False)
        for x, y, _t, _fi in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(x)
                if not is_sincos:
                    loss = mse_loss(pred.float(), y.float())
                    fk_val = 0.0
                else:
                    l_so2 = so2_loss(pred.float(), y.float())
                    if fk_loss_fn is not None:
                        l_fk = fk_loss_fn(pred.float(), y.float())
                        loss = l_so2 + cfg["fk"] * l_fk
                        fk_val = float(l_fk.item())
                    else:
                        loss = l_so2
                        fk_val = 0.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            running_loss += float(loss.item())
            running_fk += fk_val
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / len(train_loader)
        avg_fk = running_fk / len(train_loader)
        s_mae, m_mae, w_mae = eval_fast_mae(model, val_fast_loader, labels_by_tag, device, is_sincos, cfg["val_sel_tags"])
        rec = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "train_fk": avg_fk,
            "val_fast_single_deg": s_mae,
            "val_fast_multi_deg": m_mae,
            "val_fast_weighted_deg": w_mae,
            "elapsed_s": round(time.time() - t_start, 1),
        }
        history.append(rec)
        marker = ""
        if w_mae < best_wmae:
            best_wmae = w_mae
            torch.save({"model": model.state_dict(), "epoch": epoch, "exp": exp, "cfg": cfg}, best_ckpt)
            marker = " *"
        print(
            f"[{exp}] E{epoch:02d}/{epochs} loss={avg_loss:.5f} fk={avg_fk:.5f} "
            f"| fast_val wMAE={w_mae:.3f}° (1ax={s_mae:.3f}°, m={m_mae:.3f}°) [{rec['elapsed_s']:.0f}s]{marker}",
            flush=True,
        )

    # Full 30Hz validation using best checkpoint
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    preds_full = predict_on_loader(model, val_full_loader, device, is_sincos=is_sincos, use_bf16=True)
    metrics = evaluate_predictions(preds_full, labels_by_tag, tags=("train1", "train2"))
    metrics["exp"] = exp
    metrics["best_epoch"] = int(ckpt["epoch"])
    metrics["train_time_s"] = round(time.time() - t_start, 1)
    metrics["history"] = history

    print(format_metrics_line(f"{exp} (ALL)", metrics), flush=True)
    for vname, vm in metrics["by_view"].items():
        print("  " + format_metrics_line(f"{exp} [{vname}]", vm), flush=True)

    np.savez_compressed(OUTPUT_DIR / f"preds_{exp}.npz", train1=preds_full["train1"], train2=preds_full["train2"])
    with open(OUTPUT_DIR / f"metrics_{exp}.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
