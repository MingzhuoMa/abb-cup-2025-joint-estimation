"""Stage-2 strictly causal Temporal Kinematics Transformer (V4), online filter, and streaming latency benchmark."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from abb_joint_estimation.config import (
    CKPT_DIR,
    FEATURES_V3_DIR,
    FRAME_COUNTS,
    FRAMES_ROI_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LABELS_DIR,
    OUTPUT_DIR,
    SEED,
    TEMPORAL_STRIDE,
    TEMPORAL_WINDOW,
)
from abb_joint_estimation.filters import WrapSafeOnlineFilter, apply_filter_to_segments
from abb_joint_estimation.kinematics import FKLoss, angles_to_sincos_np, sincos_to_angles_np
from abb_joint_estimation.metrics import evaluate_predictions, evaluate_smoothness_only, format_metrics_line
from abb_joint_estimation.models import CausalTemporalKinematicsNet, DINOv2SpatialSoftmaxNet
from abb_joint_estimation.splits import TRAIN_SEGMENTS, VAL_SEGMENTS, Segment
from PIL import Image
from torchvision import transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def so2_angle_diff(sc_a: torch.Tensor, sc_b: torch.Tensor) -> torch.Tensor:
    """Compute [sin(a-b), cos(a-b)] directly from [sin, cos] tensors without atan2."""
    sa, ca = sc_a[..., 0], sc_a[..., 1]
    sb, cb = sc_b[..., 0], sc_b[..., 1]
    sin_d = sa * cb - ca * sb
    cos_d = ca * cb + sa * sb
    return torch.stack([sin_d, cos_d], dim=-1)


class CausalWindowDataset(Dataset):
    """Strictly causal sliding windows inside contiguous segments (left-padded at start)."""

    def __init__(
        self,
        feats_by_tag: dict[str, dict[str, np.ndarray]],
        labels_by_tag: dict[str, np.ndarray],
        segments: list[Segment],
        window: int = TEMPORAL_WINDOW,
        stride: int = TEMPORAL_STRIDE,
    ) -> None:
        self.feats = feats_by_tag
        self.labels = labels_by_tag
        self.window = window
        self.items: list[tuple[str, int, int]] = []  # (tag, seg_start, end_inclusive)
        for seg in segments:
            for t in range(seg.start, seg.end, stride):
                self.items.append((seg.tag, seg.start, t))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        tag, seg_start, end_t = self.items[idx]
        raw_start = end_t - self.window + 1
        idxs = np.clip(np.arange(raw_start, end_t + 1), seg_start, end_t)
        valid = (np.arange(raw_start, end_t + 1) >= seg_start).astype(np.float32)

        f = self.feats[tag]
        coords = f["coords"][idxs].astype(np.float32)
        cls_feat = f["cls_feat"][idxs].astype(np.float32)
        s1_sc = f["sincos"][idxs].astype(np.float32)
        gt_q = self.labels[tag][idxs]
        gt_sc = angles_to_sincos_np(gt_q)
        return coords, cls_feat, s1_sc, gt_sc, valid


def verify_causality(model: CausalTemporalKinematicsNet, device: torch.device) -> None:
    model.eval()
    T = model.max_len
    coords = torch.randn(1, T, 128, device=device)
    cls_feat = torch.randn(1, T, 128, device=device)
    s1 = F.normalize(torch.randn(1, T, 6, 2, device=device), dim=-1)
    with torch.no_grad():
        out1 = model(coords, cls_feat, s1)
        coords2 = coords.clone()
        cls2 = cls_feat.clone()
        s1_2 = s1.clone()
        coords2[:, 16:, :] += 5.0
        cls2[:, 16:, :] -= 3.0
        s1_2[:, 16:, :, :] = F.normalize(torch.randn(1, T - 16, 6, 2, device=device), dim=-1)
        out2 = model(coords2, cls2, s1_2)
        max_leak = float((out1[:, :16] - out2[:, :16]).abs().max().item())
    assert max_leak < 1e-6, f"Causal leakage detected: {max_leak}"
    print(f"Causality check PASSED (max future-to-past leak = {max_leak:.2e})", flush=True)


@torch.no_grad()
def predict_segment_causal(
    model: CausalTemporalKinematicsNet,
    feats: dict[str, np.ndarray],
    start: int,
    end: int,
    window: int,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Exact frame-by-frame causal ring-buffer inference over [start, end)."""
    model.eval()
    L = end - start
    coords_seg = feats["coords"][start:end].astype(np.float32)
    cls_seg = feats["cls_feat"][start:end].astype(np.float32)
    sc_seg = feats["sincos"][start:end].astype(np.float32)

    # Left-pad by repeating frame 0 so timestep t uses [max(0, t-W+1)..t]
    pad = window - 1
    coords_pad = np.concatenate([np.repeat(coords_seg[:1], pad, axis=0), coords_seg], axis=0)
    cls_pad = np.concatenate([np.repeat(cls_seg[:1], pad, axis=0), cls_seg], axis=0)
    sc_pad = np.concatenate([np.repeat(sc_seg[:1], pad, axis=0), sc_seg], axis=0)

    out_sc = np.empty((L, 6, 2), dtype=np.float32)
    for b0 in range(0, L, batch_size):
        b1 = min(L, b0 + batch_size)
        b_coords = np.stack([coords_pad[t : t + window] for t in range(b0, b1)], axis=0)
        b_cls = np.stack([cls_pad[t : t + window] for t in range(b0, b1)], axis=0)
        b_sc = np.stack([sc_pad[t : t + window] for t in range(b0, b1)], axis=0)
        tc = torch.from_numpy(b_coords).to(device)
        tl = torch.from_numpy(b_cls).to(device)
        ts = torch.from_numpy(b_sc).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(tc, tl, ts)
        out_sc[b0:b1] = pred[:, -1].float().cpu().numpy()
    return sincos_to_angles_np(out_sc)


def benchmark_streaming_latency(t_model: CausalTemporalKinematicsNet, device: torch.device) -> dict:
    """Measure true batch=1 end-to-end streaming latency (DINOv2-S + SSM + Causal Trans + One-Euro)."""
    ckpt = torch.load(CKPT_DIR / "v3_best.pt", map_location=device, weights_only=False)
    v3 = DINOv2SpatialSoftmaxNet(pretrained=False, unfreeze_last_n=4).to(device)
    v3.load_state_dict(ckpt["model"])
    v3.eval()
    t_model.eval()

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    )
    with Image.open(FRAMES_ROI_DIR / "pre" / "f_000000.jpg") as im:
        x_cpu = transform(im.convert("RGB")).unsqueeze(0)
    x = x_cpu.to(device)

    W = t_model.max_len
    ring_coords = torch.zeros(1, W, 128, device=device)
    ring_cls = torch.zeros(1, W, 128, device=device)
    ring_sc = torch.zeros(1, W, 6, 2, device=device)
    ring_sc[..., 1] = 1.0
    flt = WrapSafeOnlineFilter(min_cutoff=3.0, beta=30.0, d_cutoff=3.0)

    def run_one_step() -> np.ndarray:
        nonlocal ring_coords, ring_cls, ring_sc
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s1_sc, feats = v3(x, return_features=True)
            ring_coords = torch.roll(ring_coords, -1, dims=1)
            ring_cls = torch.roll(ring_cls, -1, dims=1)
            ring_sc = torch.roll(ring_sc, -1, dims=1)
            ring_coords[:, -1] = feats["coords"].float()
            ring_cls[:, -1] = feats["cls_feat"].float()
            ring_sc[:, -1] = s1_sc.float()
            out_sc = t_model(ring_coords, ring_cls, ring_sc)
            q_raw = torch.atan2(out_sc[0, -1, :, 0].float(), out_sc[0, -1, :, 1].float()).cpu().numpy()
        return flt.step(q_raw)

    # Warmup
    use_cuda = device.type == "cuda"
    for _ in range(200 if use_cuda else 10):
        run_one_step()
    if use_cuda:
        torch.cuda.synchronize()

    n_iters = 500 if use_cuda else 20
    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        _ = run_one_step()
        if use_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms)
    res = {
        "batch_size": 1,
        "precision": "bfloat16" if use_cuda else "float32",
        "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "n_warmup": 200 if use_cuda else 10,
        "n_iters": n_iters,
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "fps_mean": float(1000.0 / arr.mean()),
        "fps_p95": float(1000.0 / np.percentile(arr, 95)),
    }
    print(
        f"Streaming latency (B=1, BF16, end-to-end): mean={res['mean_ms']:.2f}ms ({res['fps_mean']:.1f} FPS), "
        f"p95={res['p95_ms']:.2f}ms ({res['fps_p95']:.1f} FPS)",
        flush=True,
    )
    return res


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feats_by_tag = {
        tag: dict(np.load(FEATURES_V3_DIR / f"{tag}.npz")) for tag in ("train1", "train2", "pre")
    }
    labels_by_tag = {tag: np.load(LABELS_DIR / f"{tag}_joints_synced.npy") for tag in ("train1", "train2")}

    # First verify V3 raw feature predictions match saved v3 metrics (sanity check!)
    v3_preds = {
        tag: sincos_to_angles_np(feats_by_tag[tag]["sincos"].astype(np.float32))
        for tag in ("train1", "train2")
    }
    v3_check = evaluate_predictions(v3_preds, labels_by_tag)
    print(format_metrics_line("V3 (from npz check)", v3_check), flush=True)

    train_segs = TRAIN_SEGMENTS["train1"] + TRAIN_SEGMENTS["train2"]
    train_ds = CausalWindowDataset(feats_by_tag, labels_by_tag, train_segs, TEMPORAL_WINDOW, TEMPORAL_STRIDE)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    print(f"Temporal train windows: {len(train_ds)} (W={TEMPORAL_WINDOW}, stride={TEMPORAL_STRIDE})", flush=True)

    model = CausalTemporalKinematicsNet(max_len=TEMPORAL_WINDOW).to(device)
    verify_causality(model, device)

    fk_loss_fn = FKLoss().to(device)
    so2_loss_fn = nn.SmoothL1Loss(beta=0.05, reduction="none")
    diff_loss_fn = nn.SmoothL1Loss(beta=0.02, reduction="none")

    epochs = 25
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    best_ckpt = CKPT_DIR / "v4_best.pt"
    best_wmae = 1e9
    history = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        r_tot = r_so2 = r_fk = r_vel = r_acc = 0.0
        for coords, cls_feat, s1_sc, gt_sc, valid in tqdm(train_loader, desc=f"V4 E{epoch:02d}/{epochs}", leave=False):
            coords = coords.to(device, non_blocking=True)
            cls_feat = cls_feat.to(device, non_blocking=True)
            s1_sc = s1_sc.to(device, non_blocking=True)
            gt_sc = gt_sc.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred_sc = model(coords, cls_feat, s1_sc)

            p = pred_sc.float()
            g = gt_sc.float()
            v_mask = valid.unsqueeze(-1).unsqueeze(-1)  # (B, T, 1, 1)
            l_so2 = (so2_loss_fn(p, g) * v_mask).sum() / (v_mask.sum() * 12.0).clamp_min(1.0)
            l_fk = fk_loss_fn(p[valid > 0.5], g[valid > 0.5])

            # Velocity & acceleration consistency on SO(2) directly (no atan2 discontinuity)
            v1_mask = (valid[:, 1:] * valid[:, :-1]).unsqueeze(-1).unsqueeze(-1)
            p_dq = so2_angle_diff(p[:, 1:], p[:, :-1])
            g_dq = so2_angle_diff(g[:, 1:], g[:, :-1])
            l_vel = (diff_loss_fn(p_dq, g_dq) * v1_mask).sum() / (v1_mask.sum() * 12.0).clamp_min(1.0)

            v2_mask = (valid[:, 2:] * valid[:, 1:-1] * valid[:, :-2]).unsqueeze(-1).unsqueeze(-1)
            p_d2q = so2_angle_diff(p_dq[:, 1:], p_dq[:, :-1])
            g_d2q = so2_angle_diff(g_dq[:, 1:], g_dq[:, :-1])
            l_acc = (diff_loss_fn(p_d2q, g_d2q) * v2_mask).sum() / (v2_mask.sum() * 12.0).clamp_min(1.0)

            loss = l_so2 + 0.5 * l_fk + 2.0 * l_vel + 1.0 * l_acc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            r_tot += float(loss.item())
            r_so2 += float(l_so2.item())
            r_fk += float(l_fk.item())
            r_vel += float(l_vel.item())
            r_acc += float(l_acc.item())

        scheduler.step()
        nb = len(train_loader)

        # Evaluate full 30Hz val every epoch (super fast — features are precomputed!)
        preds_val = {tag: np.full((FRAME_COUNTS[tag], 6), np.nan, dtype=np.float32) for tag in ("train1", "train2")}
        for tag in ("train1", "train2"):
            for seg in VAL_SEGMENTS[tag]:
                preds_val[tag][seg.start : seg.end] = predict_segment_causal(
                    model, feats_by_tag[tag], seg.start, seg.end, TEMPORAL_WINDOW, device
                )
        m = evaluate_predictions(preds_val, labels_by_tag)
        w_mae = m["weighted_mae_deg"]
        marker = ""
        if w_mae < best_wmae:
            best_wmae = w_mae
            torch.save({"model": model.state_dict(), "epoch": epoch}, best_ckpt)
            marker = " *"
        rec = {
            "epoch": epoch,
            "loss": r_tot / nb,
            "so2": r_so2 / nb,
            "fk": r_fk / nb,
            "vel": r_vel / nb,
            "acc": r_acc / nb,
            "val_wmae_deg": w_mae,
            "val_jitter": m["jitter_rad"],
            "val_fk_mm": m["fk_ee_pos_err_mm"],
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(
            f"[V4] E{epoch:02d}/{epochs} loss={rec['loss']:.5f} (so2={rec['so2']:.4f}, fk={rec['fk']:.4f}, "
            f"vel={rec['vel']:.4f}, acc={rec['acc']:.4f}) | val wMAE={w_mae:.3f}° FK={rec['val_fk_mm']:.1f}mm "
            f"jit={rec['val_jitter']:.5f} spk={m['spike_frame_rate_pct']:.2f}%{marker}",
            flush=True,
        )

    # Load best V4 and save full val metrics + filtered metrics
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])

    preds_v4 = {tag: np.full((FRAME_COUNTS[tag], 6), np.nan, dtype=np.float32) for tag in ("train1", "train2")}
    preds_v4f = {tag: np.full((FRAME_COUNTS[tag], 6), np.nan, dtype=np.float32) for tag in ("train1", "train2")}
    # Train-GT phase-lag calibrated 30Hz One-Euro filter (GT lag = 0.061 deg, no val peeking!)
    flt_kwargs = dict(min_cutoff=3.0, beta=30.0, d_cutoff=3.0)
    for tag in ("train1", "train2"):
        for seg in VAL_SEGMENTS[tag]:
            preds_v4[tag][seg.start : seg.end] = predict_segment_causal(
                model, feats_by_tag[tag], seg.start, seg.end, TEMPORAL_WINDOW, device
            )
        preds_v4f[tag] = apply_filter_to_segments(preds_v4[tag], VAL_SEGMENTS[tag], **flt_kwargs)

    m_v4 = evaluate_predictions(preds_v4, labels_by_tag)
    m_v4["exp"] = "v4"
    m_v4["best_epoch"] = int(ckpt["epoch"])
    m_v4["history"] = history

    m_v4f = evaluate_predictions(preds_v4f, labels_by_tag)
    m_v4f["exp"] = "v4_filter"
    m_v4f["best_epoch"] = int(ckpt["epoch"])
    m_v4f["filter_params"] = flt_kwargs

    print(format_metrics_line("v4 (raw)", m_v4), flush=True)
    for vname, vm in m_v4["by_view"].items():
        print("  " + format_metrics_line(f"v4 [{vname}]", vm), flush=True)
    print(format_metrics_line("v4_filter", m_v4f), flush=True)
    for vname, vm in m_v4f["by_view"].items():
        print("  " + format_metrics_line(f"v4_filter [{vname}]", vm), flush=True)

    np.savez_compressed(OUTPUT_DIR / "preds_v4.npz", train1=preds_v4["train1"], train2=preds_v4["train2"])
    np.savez_compressed(OUTPUT_DIR / "preds_v4_filter.npz", train1=preds_v4f["train1"], train2=preds_v4f["train2"])
    with open(OUTPUT_DIR / "metrics_v4.json", "w") as f:
        json.dump(m_v4, f, indent=2)
    with open(OUTPUT_DIR / "metrics_v4_filter.json", "w") as f:
        json.dump(m_v4f, f, indent=2)

    # Also predict on Pre_Angle1 (14,233 frames)
    pre_v3 = sincos_to_angles_np(feats_by_tag["pre"]["sincos"].astype(np.float32))
    pre_v4 = predict_segment_causal(model, feats_by_tag["pre"], 0, FRAME_COUNTS["pre"], TEMPORAL_WINDOW, device)
    flt = WrapSafeOnlineFilter(**flt_kwargs)
    pre_v4f = flt.filter_sequence(pre_v4)
    np.savez_compressed(OUTPUT_DIR / "preds_pre.npz", v3=pre_v3, v4=pre_v4, v4_filter=pre_v4f)
    print("Pre_Angle1 smoothness (V4+Filter):", evaluate_smoothness_only(pre_v4f), flush=True)

    # Streaming batch=1 end-to-end latency benchmark
    latency = benchmark_streaming_latency(model, device)
    with open(OUTPUT_DIR / "latency.json", "w") as f:
        json.dump(latency, f, indent=2)


if __name__ == "__main__":
    main()
