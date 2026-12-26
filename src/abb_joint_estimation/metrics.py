"""Circular angular, kinematic, temporal jitter, and smoothness metrics."""
from __future__ import annotations

import numpy as np

from abb_joint_estimation.config import SPIKE_THRESHOLD_RAD, VIEW_NAMES
from abb_joint_estimation.kinematics import fk_errors_np
from abb_joint_estimation.splits import VAL_SEGMENTS, Segment


def wrap_angle(a: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a), np.cos(a))


def wrap_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest signed angular difference a - b in [-pi, pi]."""
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def compute_temporal_stats(
    pred_segs: list[np.ndarray],
    spike_thresh: float = SPIKE_THRESHOLD_RAD,
) -> dict:
    """Compute velocity, jitter, and spike metrics strictly inside contiguous segments."""
    dqs = []
    d2qs = []
    for arr in pred_segs:
        if arr.shape[0] < 3:
            continue
        dq = wrap_diff(arr[1:], arr[:-1])
        d2q = wrap_diff(dq[1:], dq[:-1])
        dqs.append(np.abs(dq))
        d2qs.append(np.abs(d2q))
    dq_all = np.concatenate(dqs, axis=0)
    d2q_all = np.concatenate(d2qs, axis=0)
    return {
        "jitter_rad": float(d2q_all.mean()),
        "jitter_per_joint_rad": [float(x) for x in d2q_all.mean(axis=0)],
        "max_dq_rad": float(dq_all.max()),
        "max_dq_per_joint_rad": [float(x) for x in dq_all.max(axis=0)],
        "mean_abs_dq_rad": float(dq_all.mean()),
        "spike_rate_pct": float((dq_all > spike_thresh).mean() * 100.0),
        "spike_frame_rate_pct": float((dq_all.max(axis=1) > spike_thresh).mean() * 100.0),
    }


def _summarize_subset(
    preds: list[np.ndarray],
    gts: list[np.ndarray],
    is_single: list[bool],
) -> dict:
    p_all = np.concatenate(preds, axis=0)
    g_all = np.concatenate(gts, axis=0)
    diff_rad = wrap_diff(p_all, g_all)
    abs_deg = np.abs(np.degrees(diff_rad))

    single_preds = [p for p, s in zip(preds, is_single) if s]
    single_gts = [g for g, s in zip(gts, is_single) if s]
    multi_preds = [p for p, s in zip(preds, is_single) if not s]
    multi_gts = [g for g, s in zip(gts, is_single) if not s]

    out = {
        "n_frames": int(p_all.shape[0]),
        "overall_mae_deg": float(abs_deg.mean()),
        "overall_rmse_deg": float(np.sqrt(np.mean(np.degrees(diff_rad) ** 2))),
        "per_joint_mae_deg": [float(x) for x in abs_deg.mean(axis=0)],
        "wrist_j456_mae_deg": float(abs_deg[:, 3:6].mean()),
        "base_j123_mae_deg": float(abs_deg[:, 0:3].mean()),
    }

    if single_preds:
        ps, gs = np.concatenate(single_preds, axis=0), np.concatenate(single_gts, axis=0)
        ds = np.abs(np.degrees(wrap_diff(ps, gs)))
        out["single_axis_mae_deg"] = float(ds.mean())
        out["single_axis_wrist_mae_deg"] = float(ds[:, 3:6].mean())
    if multi_preds:
        pm, gm = np.concatenate(multi_preds, axis=0), np.concatenate(multi_gts, axis=0)
        dm = np.abs(np.degrees(wrap_diff(pm, gm)))
        out["multi_axis_mae_deg"] = float(dm.mean())
        out["multi_axis_wrist_mae_deg"] = float(dm[:, 3:6].mean())
    if single_preds and multi_preds:
        out["weighted_mae_deg"] = float(0.7 * out["single_axis_mae_deg"] + 0.3 * out["multi_axis_mae_deg"])

    out.update(fk_errors_np(p_all, g_all))
    out.update(compute_temporal_stats(preds))
    return out


def evaluate_predictions(
    preds_by_tag: dict[str, np.ndarray],
    gts_by_tag: dict[str, np.ndarray],
    tags: tuple[str, ...] = ("train1", "train2"),
    segments_override: dict[str, list[Segment]] | None = None,
) -> dict:
    """Evaluate full-length predictions on held-out contiguous validation segments."""
    seg_map = segments_override if segments_override is not None else VAL_SEGMENTS
    all_preds, all_gts, all_single = [], [], []
    by_view: dict[str, dict] = {}

    for tag in tags:
        if tag not in preds_by_tag:
            continue
        vp, vg, vs = [], [], []
        for seg in seg_map[tag]:
            p = preds_by_tag[tag][seg.start : seg.end]
            g = gts_by_tag[tag][seg.start : seg.end]
            assert np.isfinite(p).all(), f"Non-finite prediction in {tag}:{seg.name}"
            vp.append(p)
            vg.append(g)
            vs.append(seg.is_single_axis)
        by_view[VIEW_NAMES[tag]] = _summarize_subset(vp, vg, vs)
        all_preds.extend(vp)
        all_gts.extend(vg)
        all_single.extend(vs)

    result = _summarize_subset(all_preds, all_gts, all_single)
    result["by_view"] = by_view
    return result


def evaluate_smoothness_only(q: np.ndarray) -> dict:
    """Compute trajectory smoothness stats when no GT is available (e.g., Pre_Angle1)."""
    return compute_temporal_stats([q])


def format_metrics_line(name: str, m: dict) -> str:
    w_mae = m.get("weighted_mae_deg", m["overall_mae_deg"])
    s_mae = m.get("single_axis_mae_deg", float("nan"))
    mu_mae = m.get("multi_axis_mae_deg", float("nan"))
    return (
        f"{name:22s} | wMAE={w_mae:5.2f}° (1ax={s_mae:5.2f}°, m={mu_mae:5.2f}°) "
        f"| J456={m['wrist_j456_mae_deg']:5.2f}° | FK={m['fk_ee_pos_err_mm']:5.1f}mm/{m['fk_ee_rot_err_deg']:4.2f}° "
        f"| jit={m['jitter_rad']:.5f} | maxdq={m['max_dq_rad']:.3f} | spk={m['spike_frame_rate_pct']:.2f}%"
    )
