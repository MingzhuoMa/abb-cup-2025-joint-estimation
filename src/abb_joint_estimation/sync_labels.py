"""Leak-free linear camera-encoder clock-drift calibration for ABB Train1 & Train2.

Fits k(t) = a + b * t strictly on windows inside TRAIN_SEGMENTS (zero val-set peeking),
resamples (sin(q), cos(q)) circularly at t_src = t + k(t), and verifies residual lag
against independent physical yellow-payload tracking on P5_J5 and P6_J6.
"""
from __future__ import annotations

import json
import cv2
import numpy as np
from scipy.optimize import least_squares

from abb_joint_estimation.config import FRAMES_ROI_DIR, LABELS_DIR, OUTPUT_DIR
from abb_joint_estimation.metrics import wrap_diff
from abb_joint_estimation.splits import TRAIN_SEGMENTS


def pick_train_windows(tag: str, win_len: int = 300) -> list[tuple[str, int, int]]:
    """Select 12 evenly distributed 300-frame windows strictly inside TRAIN_SEGMENTS."""
    segs = {s.name: s for s in TRAIN_SEGMENTS[tag]}
    specs = [
        ("P1_J1", 2),
        ("P2_J2J5", 1),
        ("P3_J3J5", 2),
        ("P4_J4", 1),
        ("P5_J5", 1),
        ("P6_J6", 1),
        ("P7_Multi", 4),
    ]
    windows = []
    for sname, count in specs:
        seg = segs[sname]
        max_start = seg.end - win_len
        assert max_start >= seg.start, f"Segment {sname} too short"
        if count == 1:
            starts = [(seg.start + max_start) // 2]
        else:
            starts = np.linspace(seg.start + 60, max_start - 60, count, dtype=int).tolist()
        for st in starts:
            assert seg.start <= st and st + win_len <= seg.end
            windows.append((sname, int(st), int(st + win_len)))
    return windows


def estimate_window_lag(tag: str, q_raw: np.ndarray, s: int, e: int, k_min: int = -15, k_max: int = 30) -> tuple[int, float, float]:
    """Cross-correlate ROI pixel-diff energy with GT |dq| sum inside [s, e)."""
    n = len(q_raw)
    prev = cv2.imread(str(FRAMES_ROI_DIR / tag / f"f_{s:06d}.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    pdiff = []
    for i in range(s + 1, e):
        cur = cv2.imread(str(FRAMES_ROI_DIR / tag / f"f_{i:06d}.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        pdiff.append(float(np.abs(cur - prev).mean()))
        prev = cur
    pdiff = np.asarray(pdiff, dtype=np.float64)
    pdiff = (pdiff - pdiff.mean()) / (pdiff.std() + 1e-8)

    best_k, best_r, r0 = 0, -2.0, 0.0
    for k in range(k_min, k_max + 1):
        g0, g1 = s + k, e + k
        if g0 < 0 or g1 > n:
            continue
        g = np.abs(wrap_diff(q_raw[g0 + 1 : g1], q_raw[g0 : g1 - 1])).sum(axis=1).astype(np.float64)
        if g.std() < 1e-8:
            continue
        g = (g - g.mean()) / (g.std() + 1e-8)
        r = float(np.dot(pdiff, g) / len(pdiff))
        if k == 0:
            r0 = r
        if r > best_r:
            best_r = r
            best_k = k
    return best_k, best_r, r0


def fit_robust_linear(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float, float]:
    """Fit k(t) = a + b * (t / 10000) via soft_l1 Huber-like robust least squares."""
    t_scaled = xs / 10000.0
    p0 = np.polyfit(t_scaled, ys, 1)  # [slope, intercept]

    def resid(p):
        return (p[0] + p[1] * t_scaled) - ys

    res = least_squares(resid, x0=[p0[1], p0[0]], loss="soft_l1", f_scale=0.5)
    a, b_10k = float(res.x[0]), float(res.x[1])
    preds = a + b_10k * t_scaled
    err = ys - preds
    rmse = float(np.sqrt(np.mean(err ** 2)))
    max_abs = float(np.max(np.abs(err)))
    return a, b_10k / 10000.0, rmse, max_abs


def resample_circular_linear(q_raw: np.ndarray, a: float, b: float) -> np.ndarray:
    """Sub-frame circular-safe linear interpolation at t_src = clip(t + a + b*t, 0, N-1)."""
    n = q_raw.shape[0]
    t = np.arange(n, dtype=np.float64)
    t_src = np.clip(t + a + b * t, 0.0, float(n - 1))
    s_raw = np.sin(q_raw.astype(np.float64))
    c_raw = np.cos(q_raw.astype(np.float64))
    q_sync = np.empty_like(q_raw, dtype=np.float32)
    for j in range(6):
        si = np.interp(t_src, t, s_raw[:, j])
        ci = np.interp(t_src, t, c_raw[:, j])
        q_sync[:, j] = np.arctan2(si, ci).astype(np.float32)
    return q_sync


def track_yellow_y(tag: str, s: int, e: int) -> np.ndarray:
    """Track vertical centroid (px) of the yellow GP 3.8 L-block in ROI frames."""
    if tag == "train1":
        r_thr, b_thr, d_thr = 130, 80, 60
    else:
        r_thr, b_thr, d_thr = 80, 50, 40
    ys_vis = []
    for fidx in range(s, e):
        img = cv2.imread(str(FRAMES_ROI_DIR / tag / f"f_{fidx:06d}.jpg"))
        b, g, r = img[:, :, 0].astype(np.float32), img[:, :, 1].astype(np.float32), img[:, :, 2].astype(np.float32)
        ymask = (r > r_thr) & (g > r_thr) & (b < b_thr) & ((r + g) * 0.5 - b > d_thr)
        ys, _ = np.where(ymask)
        ys_vis.append(float(ys.mean()) if len(ys) > 10 else np.nan)
    return np.asarray(ys_vis, dtype=np.float64)


def verify_visual_trig_corr(ys_vis: np.ndarray, q_arr: np.ndarray, s: int, e: int, joint_idx: int, trig: str) -> dict:
    ok = np.isfinite(ys_vis)
    v = (ys_vis[ok] - ys_vis[ok].mean()) / (ys_vis[ok].std() + 1e-8)
    n = len(q_arr)
    best_k, best_r, r0 = 0, -2.0, 0.0
    for k in range(-25, 30):
        if s + k < 0 or e + k > n:
            continue
        ang = q_arr[s + k : e + k, joint_idx]
        g_full = np.cos(ang) if trig == "cos" else np.sin(ang)
        g = g_full[ok]
        g = (g - g.mean()) / (g.std() + 1e-8)
        r = float(np.dot(v, g) / len(v))
        if k == 0:
            r0 = r
        if r > best_r:
            best_r = r
            best_k = k
    return {"corr_at_0": round(r0, 4), "best_lag": int(best_k), "best_corr": round(best_r, 4)}


def main() -> None:
    report: dict = {"views": {}}
    verify_windows = {
        "train1": {"P5_J5": (25900, 26700, 4, "sin"), "P6_J6": (30800, 31600, 5, "cos")},
        "train2": {"P5_J5": (32500, 33300, 4, "sin"), "P6_J6": (39000, 39800, 5, "cos")},
    }

    for tag in ("train1", "train2"):
        q_raw = np.load(LABELS_DIR / f"{tag}_joints.npy")
        windows = pick_train_windows(tag, win_len=300)
        print(f"=== {tag} (N={len(q_raw)}): estimating lag on {len(windows)} TRAIN-only windows ===", flush=True)
        win_records = []
        fit_xs, fit_ys = [], []
        for sname, s, e in windows:
            k, r, r0 = estimate_window_lag(tag, q_raw, s, e)
            center = 0.5 * (s + e)
            kept = r > 0.45
            win_records.append(
                {
                    "segment": sname,
                    "start": s,
                    "end": e,
                    "center": center,
                    "raw_lag": k,
                    "raw_corr": round(r, 4),
                    "corr_at_0": round(r0, 4),
                    "kept_for_fit": kept,
                }
            )
            if kept:
                fit_xs.append(center)
                fit_ys.append(float(k))
            print(f"  {sname:8s} [{s:6d},{e:6d}) | lag={k:+3d} | corr={r:.3f} (k=0:{r0:.3f}) | {'KEEP' if kept else 'DROP'}", flush=True)

        assert len(fit_xs) >= 5, f"Too few reliable windows for {tag}: {len(fit_xs)}"
        a, b, rmse, max_abs = fit_robust_linear(np.asarray(fit_xs), np.asarray(fit_ys))
        print(f"  Robust linear fit: k(t) = {a:+.4f} + {b*10000:+.4f}*(t/10000) | rmse={rmse:.3f}, max|resid|={max_abs:.3f}", flush=True)

        q_sync = resample_circular_linear(q_raw, a, b)
        out_path = LABELS_DIR / f"{tag}_joints_synced.npy"
        np.save(out_path, q_sync)

        # Verify on independent physical yellow-payload tracking (P5_J5 & P6_J6)
        vis_checks = {}
        curves_sample = {}
        for cname, (vs, ve, jidx, trig) in verify_windows[tag].items():
            ys_vis = track_yellow_y(tag, vs, ve)
            before = verify_visual_trig_corr(ys_vis, q_raw, vs, ve, jidx, trig)
            after = verify_visual_trig_corr(ys_vis, q_sync, vs, ve, jidx, trig)
            vis_checks[cname] = {"window": [vs, ve], "joint": f"J{jidx+1}", "trig": trig, "before": before, "after": after}
            print(f"  VIS CHECK {cname}: BEFORE {before}  -->  AFTER {after}", flush=True)
            assert abs(after["best_lag"]) <= 1, f"{tag} {cname} residual lag {after['best_lag']} outside [-1, 1]!"
            if tag == "train1" and cname == "P6_J6":
                assert after["corr_at_0"] > 0.90, f"train1 P6_J6 post-sync corr too low: {after['corr_at_0']}"
                # Save curve snippet for plotting Figure 5
                ok_vis = np.where(np.isfinite(ys_vis), ys_vis, np.nan).tolist()
                curves_sample = {
                    "frames": list(range(vs, ve)),
                    "yellow_y_px": [None if np.isnan(v) else round(v, 2) for v in ok_vis],
                    "cos_j6_raw": [round(float(np.cos(q_raw[i, 5])), 4) for i in range(vs, ve)],
                    "cos_j6_sync": [round(float(np.cos(q_sync[i, 5])), 4) for i in range(vs, ve)],
                }

        report["views"][tag] = {
            "n_frames": int(len(q_raw)),
            "fit_intercept_frames": a,
            "fit_slope_per_10k_frames": b * 10000.0,
            "fit_lag_start": a,
            "fit_lag_end": a + b * (len(q_raw) - 1),
            "fit_rmse_frames": rmse,
            "fit_max_resid_frames": max_abs,
            "windows": win_records,
            "visual_checks": vis_checks,
        }
        if curves_sample:
            report["train1_p6_sample"] = curves_sample

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "clock_sync_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Clock-drift calibration PASSED & saved to outputs/clock_sync_report.json!")


if __name__ == "__main__":
    main()
