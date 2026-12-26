"""Differentiable forward kinematics for ABB GoFa CRB 15000-5/0.95 (ROS-Industrial URDF).

Operates directly on (sin(q), cos(q)) pairs so gradients remain smooth across +/-pi.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def angles_to_sincos_np(q: np.ndarray) -> np.ndarray:
    """Convert radians (..., 6) to (..., 6, 2) with [sin, cos]."""
    return np.stack([np.sin(q), np.cos(q)], axis=-1).astype(np.float32)


def sincos_to_angles_np(sc: np.ndarray) -> np.ndarray:
    """Convert (..., 6, 2) [sin, cos] to radians (..., 6) in [-pi, pi]."""
    return np.arctan2(sc[..., 0], sc[..., 1])


def angles_to_sincos(q: torch.Tensor) -> torch.Tensor:
    """Convert radians (..., 6) to (..., 6, 2) with [sin, cos]."""
    return torch.stack([torch.sin(q), torch.cos(q)], dim=-1)


def sincos_to_angles(sc: torch.Tensor) -> torch.Tensor:
    """Convert (..., 6, 2) [sin, cos] to radians (..., 6) in [-pi, pi]."""
    return torch.atan2(sc[..., 0], sc[..., 1])


def normalize_sincos(sc: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project (..., 6, 2) vectors onto the unit circle SO(2) safely."""
    norm = torch.linalg.vector_norm(sc, dim=-1, keepdim=True).clamp_min(eps)
    return sc / norm


def _rot_x(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(s)
    o = torch.ones_like(s)
    return torch.stack(
        [
            torch.stack([o, z, z], dim=-1),
            torch.stack([z, c, -s], dim=-1),
            torch.stack([z, s, c], dim=-1),
        ],
        dim=-2,
    )


def _rot_y(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(s)
    o = torch.ones_like(s)
    return torch.stack(
        [
            torch.stack([c, z, s], dim=-1),
            torch.stack([z, o, z], dim=-1),
            torch.stack([-s, z, c], dim=-1),
        ],
        dim=-2,
    )


def _rot_z(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(s)
    o = torch.ones_like(s)
    return torch.stack(
        [
            torch.stack([c, -s, z], dim=-1),
            torch.stack([s, c, z], dim=-1),
            torch.stack([z, z, o], dim=-1),
        ],
        dim=-2,
    )


class CRB15000ForwardKinematics(nn.Module):
    """ABB GoFa CRB 15000-5/0.95 differentiable forward kinematics.

    URDF offsets from abb_crb15000_support/urdf/crb15000_5_95_macro.xacro:
      J1: (0.000, 0, 0.265), axis Z
      J2: (0.000, 0, 0.000), axis Y
      J3: (0.000, 0, 0.444), axis Y
      J4: (0.000, 0, 0.110), axis X
      J5: (0.470, 0, 0.000), axis Y
      J6: (0.101, 0, 0.080), axis X
      EE tip (virtual off-axis payload point for GP 3.8 L-block): (0.100, 0.0, -0.060)
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("t1", torch.tensor([0.0, 0.0, 0.265], dtype=torch.float32))
        self.register_buffer("t2", torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("t3", torch.tensor([0.0, 0.0, 0.444], dtype=torch.float32))
        self.register_buffer("t4", torch.tensor([0.0, 0.0, 0.110], dtype=torch.float32))
        self.register_buffer("t5", torch.tensor([0.470, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("t6", torch.tensor([0.101, 0.0, 0.080], dtype=torch.float32))
        self.register_buffer("t_tip", torch.tensor([0.100, 0.0, -0.060], dtype=torch.float32))

    def forward(self, sincos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute keypoint 3D positions and end-effector rotation matrix.

        Args:
            sincos: Tensor of shape (..., 6, 2) containing [sin(q), cos(q)].

        Returns:
            keypoints_3d: Tensor of shape (..., 4, 3): [p_elbow, p_wrist, p_flange, p_ee_tip].
            R_ee: Tensor of shape (..., 3, 3) flange orientation matrix in base frame.
        """
        orig_dtype = sincos.dtype
        sc = normalize_sincos(sincos.float())
        s = sc[..., 0]
        c = sc[..., 1]

        # J1
        p = self.t1.expand(*s.shape[:-1], 3)
        R = _rot_z(s[..., 0], c[..., 0])

        # J2
        p = p + torch.einsum("...ij,j->...i", R, self.t2)
        R = torch.matmul(R, _rot_y(s[..., 1], c[..., 1]))

        # J3 (elbow)
        p3 = p + torch.einsum("...ij,j->...i", R, self.t3)
        R = torch.matmul(R, _rot_y(s[..., 2], c[..., 2]))

        # J4
        p4 = p3 + torch.einsum("...ij,j->...i", R, self.t4)
        R = torch.matmul(R, _rot_x(s[..., 3], c[..., 3]))

        # J5 (wrist)
        p5 = p4 + torch.einsum("...ij,j->...i", R, self.t5)
        R = torch.matmul(R, _rot_y(s[..., 4], c[..., 4]))

        # J6 (flange)
        p6 = p5 + torch.einsum("...ij,j->...i", R, self.t6)
        R = torch.matmul(R, _rot_x(s[..., 5], c[..., 5]))

        # Off-axis virtual payload tip on link_6 so J6 rotation couples directly to 3D position
        p_tip = p6 + torch.einsum("...ij,j->...i", R, self.t_tip)

        keypoints = torch.stack([p3, p5, p6, p_tip], dim=-2)
        return keypoints.to(orig_dtype), R.to(orig_dtype)


class FKLoss(nn.Module):
    """SmoothL1 keypoint 3D loss + SO(3) flange rotation MSE loss."""

    def __init__(self, rot_weight: float = 0.2, beta: float = 0.01) -> None:
        super().__init__()
        self.fk = CRB15000ForwardKinematics()
        self.rot_weight = rot_weight
        self.beta = beta
        # Higher weights on distal flange & payload tip
        self.register_buffer("kp_weights", torch.tensor([0.5, 0.8, 1.0, 1.2], dtype=torch.float32))

    def forward(self, pred_sincos: torch.Tensor, gt_sincos: torch.Tensor) -> torch.Tensor:
        pred_kp, pred_R = self.fk(pred_sincos.float())
        with torch.no_grad():
            gt_kp, gt_R = self.fk(gt_sincos.float())

        kp_loss_per_pt = F.smooth_l1_loss(pred_kp, gt_kp, beta=self.beta, reduction="none").mean(dim=-1)
        w = self.kp_weights / self.kp_weights.mean()
        pos_loss = (kp_loss_per_pt * w).mean()
        rot_loss = F.mse_loss(pred_R, gt_R)
        return pos_loss + self.rot_weight * rot_loss


def fk_errors_np(pred_q: np.ndarray, gt_q: np.ndarray) -> dict[str, float]:
    """Compute FK 3D Euclidean errors (mm) and SO(3) geodesic error (deg) in numpy."""
    fk = CRB15000ForwardKinematics()
    with torch.no_grad():
        p_sc = angles_to_sincos(torch.from_numpy(pred_q.astype(np.float32)))
        g_sc = angles_to_sincos(torch.from_numpy(gt_q.astype(np.float32)))
        # Process in chunks to keep memory tiny
        n = p_sc.shape[0]
        flange_errs = []
        tip_errs = []
        rot_errs = []
        for s in range(0, n, 8192):
            pkp, pR = fk(p_sc[s : s + 8192])
            gkp, gR = fk(g_sc[s : s + 8192])
            d_flange = torch.linalg.vector_norm(pkp[:, 2] - gkp[:, 2], dim=-1) * 1000.0
            d_tip = torch.linalg.vector_norm(pkp[:, 3] - gkp[:, 3], dim=-1) * 1000.0
            R_rel = torch.matmul(pR, gR.transpose(-1, -2))
            trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
            cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
            ang = torch.acos(cos_theta) * (180.0 / math.pi)
            flange_errs.append(d_flange.numpy())
            tip_errs.append(d_tip.numpy())
            rot_errs.append(ang.numpy())
        flange_errs = np.concatenate(flange_errs)
        tip_errs = np.concatenate(tip_errs)
        rot_errs = np.concatenate(rot_errs)
    return {
        "fk_flange_err_mm": float(np.mean(flange_errs)),
        "fk_tip_err_mm": float(np.mean(tip_errs)),
        "fk_ee_pos_err_mm": float(0.5 * (np.mean(flange_errs) + np.mean(tip_errs))),
        "fk_ee_rot_err_deg": float(np.mean(rot_errs)),
    }


if __name__ == "__main__":
    fk = CRB15000ForwardKinematics()
    q0 = torch.zeros(1, 6)
    kp0, R0 = fk(angles_to_sincos(q0))
    assert torch.allclose(kp0[0, 0], torch.tensor([0.0, 0.0, 0.709]), atol=1e-6), kp0[0, 0]
    assert torch.allclose(kp0[0, 1], torch.tensor([0.470, 0.0, 0.819]), atol=1e-6), kp0[0, 1]
    assert torch.allclose(kp0[0, 2], torch.tensor([0.571, 0.0, 0.899]), atol=1e-6), kp0[0, 2]
    assert torch.allclose(kp0[0, 3], torch.tensor([0.671, 0.0, 0.839]), atol=1e-6), kp0[0, 3]
    assert torch.allclose(R0[0], torch.eye(3), atol=1e-6), R0[0]

    q6 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, math.pi]])
    kp6, _ = fk(angles_to_sincos(q6))
    assert torch.allclose(kp6[0, 3], torch.tensor([0.671, 0.0, 0.959]), atol=1e-5), kp6[0, 3]

    # Gradient check at +/-pi wrap-around boundary
    q_edge = torch.tensor([[0.0, 0.0, 0.0, math.pi, 0.0, -math.pi]])
    pred_sc = angles_to_sincos(q_edge + 0.05).clone().detach().requires_grad_(True)
    gt_sc = angles_to_sincos(q_edge)
    loss_fn = FKLoss()
    loss = loss_fn(pred_sc, gt_sc)
    loss.backward()
    assert torch.isfinite(pred_sc.grad).all(), "Non-finite gradients!"
    grad_norms = pred_sc.grad[0].norm(dim=-1)
    assert (grad_norms > 1e-6).all(), f"Zero gradient on some joint: {grad_norms}"
    print("CRB15000ForwardKinematics self-test PASSED!")
    print(f"  q=0 keypoints:\n{kp0[0].detach().numpy()}")
    print(f"  q6=pi ee_tip: {kp6[0, 3].detach().numpy()}")
    print(f"  Edge grad norms (J1..J6): {grad_norms.detach().numpy().round(5)}")
