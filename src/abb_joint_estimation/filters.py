"""Causal online post-processing filters: physical velocity clamp & wrap-safe One-Euro filter."""
from __future__ import annotations

import math
import numpy as np

from abb_joint_estimation.config import DT, VEL_CLAMP_PER_FRAME


def _wrap_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def _wrap(a: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a), np.cos(a))


def _smoothing_factor(dt: float, cutoff_hz: np.ndarray | float) -> np.ndarray | float:
    r = 2.0 * math.pi * cutoff_hz * dt
    return r / (r + 1.0)


class WrapSafeOnlineFilter:
    """Strictly causal physical velocity clamp + SO(2) One-Euro filter.

    Filtering (sin, cos) components independently avoids +/-pi wrap artifacts.
    """

    def __init__(
        self,
        dt: float = DT,
        min_cutoff: float = 1.2,
        beta: float = 0.8,
        d_cutoff: float = 1.0,
        vel_clamp: list[float] | np.ndarray | None = None,
    ) -> None:
        self.dt = float(dt)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.vel_clamp = (
            np.asarray(VEL_CLAMP_PER_FRAME if vel_clamp is None else vel_clamp, dtype=np.float64)
        )
        self.reset()

    def reset(self) -> None:
        self._prev_q: np.ndarray | None = None
        self._prev_sc: np.ndarray | None = None
        self._prev_dsc: np.ndarray | None = None

    def step(self, q_raw: np.ndarray) -> np.ndarray:
        """Process a single 6-DoF joint frame causally."""
        q = np.asarray(q_raw, dtype=np.float64)
        if self._prev_q is None:
            self._prev_q = _wrap(q)
            self._prev_sc = np.stack([np.sin(self._prev_q), np.cos(self._prev_q)], axis=-1)
            self._prev_dsc = np.zeros_like(self._prev_sc)
            return self._prev_q.astype(np.float32)

        # 1. Physical angular velocity clamp (CRB 15000-5/0.95 URDF limits * 1.15)
        dq = _wrap_diff(q, self._prev_q)
        dq_clamped = np.clip(dq, -self.vel_clamp, self.vel_clamp)
        q_clamped = _wrap(self._prev_q + dq_clamped)

        # 2. Wrap-safe One-Euro filter on (sin, cos)
        sc = np.stack([np.sin(q_clamped), np.cos(q_clamped)], axis=-1)
        a_d = _smoothing_factor(self.dt, self.d_cutoff)
        dsc = (sc - self._prev_sc) / self.dt
        dsc_hat = a_d * dsc + (1.0 - a_d) * self._prev_dsc

        # Speed magnitude per joint in SO(2) == |angular velocity| (rad/s)
        speed = np.linalg.norm(dsc_hat, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        a = _smoothing_factor(self.dt, cutoff)
        sc_hat = a * sc + (1.0 - a) * self._prev_sc

        norm = np.maximum(np.linalg.norm(sc_hat, axis=-1, keepdims=True), 1e-8)
        sc_hat = sc_hat / norm

        self._prev_sc = sc_hat
        self._prev_dsc = dsc_hat
        q_out = np.arctan2(sc_hat[:, 0], sc_hat[:, 1])
        self._prev_q = q_out
        return q_out.astype(np.float32)

    def filter_sequence(self, q_seq: np.ndarray) -> np.ndarray:
        """Apply filter causally across a contiguous sequence (T, 6)."""
        self.reset()
        out = np.empty_like(q_seq, dtype=np.float32)
        for t in range(q_seq.shape[0]):
            out[t] = self.step(q_seq[t])
        return out


def apply_filter_to_segments(
    q_full: np.ndarray,
    segments: list,
    min_cutoff: float = 1.2,
    beta: float = 0.8,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    """Apply filter independently to each contiguous segment (reset at boundaries)."""
    out = np.zeros_like(q_full, dtype=np.float32)
    flt = WrapSafeOnlineFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    for seg in segments:
        out[seg.start : seg.end] = flt.filter_sequence(q_full[seg.start : seg.end])
    return out
