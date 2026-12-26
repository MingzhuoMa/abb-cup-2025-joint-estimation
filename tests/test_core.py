"""Zero-dataset unit tests for core kinematics, models, splits, filter, metrics, and streaming estimator."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from abb_joint_estimation.config import ROI_H, ROI_W, TEMPORAL_WINDOW, VEL_CLAMP_PER_FRAME
from abb_joint_estimation.filters import WrapSafeOnlineFilter
from abb_joint_estimation.infer import StreamingJointEstimator
from abb_joint_estimation.kinematics import CRB15000ForwardKinematics, FKLoss, angles_to_sincos
from abb_joint_estimation.metrics import evaluate_smoothness_only, wrap_diff
from abb_joint_estimation.models import CausalTemporalKinematicsNet, SpatialSoftmax2D
from abb_joint_estimation.splits import verify_splits


class TestCoreComponents(unittest.TestCase):
    def test_crb15000_forward_kinematics_and_gradients(self) -> None:
        fk = CRB15000ForwardKinematics()
        q0 = torch.zeros(1, 6)
        kp0, R0 = fk(angles_to_sincos(q0))
        self.assertTrue(torch.allclose(kp0[0, 0], torch.tensor([0.0, 0.0, 0.709]), atol=1e-6))
        self.assertTrue(torch.allclose(kp0[0, 1], torch.tensor([0.470, 0.0, 0.819]), atol=1e-6))
        self.assertTrue(torch.allclose(kp0[0, 2], torch.tensor([0.571, 0.0, 0.899]), atol=1e-6))
        self.assertTrue(torch.allclose(kp0[0, 3], torch.tensor([0.671, 0.0, 0.839]), atol=1e-6))
        self.assertTrue(torch.allclose(R0[0], torch.eye(3), atol=1e-6))

        q6 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, math.pi]])
        kp6, _ = fk(angles_to_sincos(q6))
        self.assertTrue(torch.allclose(kp6[0, 3], torch.tensor([0.671, 0.0, 0.959]), atol=1e-5))

        q_edge = torch.tensor([[0.0, 0.0, 0.0, math.pi, 0.0, -math.pi]])
        pred_sc = angles_to_sincos(q_edge + 0.05).clone().detach().requires_grad_(True)
        gt_sc = angles_to_sincos(q_edge)
        loss = FKLoss()(pred_sc, gt_sc)
        loss.backward()
        self.assertTrue(torch.isfinite(pred_sc.grad).all())
        self.assertTrue((pred_sc.grad[0].norm(dim=-1) > 1e-6).all())

    def test_splits_zero_leakage(self) -> None:
        verify_splits(60)

    def test_spatial_softmax_2d(self) -> None:
        B, K, H, W = 2, 16, 16, 22
        ssm = SpatialSoftmax2D(num_keypoints=K, height=H, width=W, learnable_temp=True)
        feat = torch.randn(B, K, H, W)
        coords, attn = ssm(feat)
        self.assertEqual(tuple(coords.shape), (B, 2 * K))
        self.assertEqual(tuple(attn.shape), (B, K, H, W))
        self.assertTrue((coords >= -1.0 - 1e-6).all() and (coords <= 1.0 + 1e-6).all())
        self.assertTrue(torch.allclose(attn.sum(dim=(-2, -1)), torch.ones(B, K), atol=1e-5))

    def test_causal_temporal_transformer_no_future_leak(self) -> None:
        torch.manual_seed(0)
        model = CausalTemporalKinematicsNet(max_len=TEMPORAL_WINDOW)
        model.eval()
        coords = torch.randn(1, TEMPORAL_WINDOW, 128)
        cls_feat = torch.randn(1, TEMPORAL_WINDOW, 128)
        s1 = F.normalize(torch.randn(1, TEMPORAL_WINDOW, 6, 2), dim=-1)
        with torch.no_grad():
            out1 = model(coords, cls_feat, s1)
            coords2 = coords.clone()
            cls2 = cls_feat.clone()
            s1_2 = s1.clone()
            coords2[:, 16:, :] += 5.0
            cls2[:, 16:, :] -= 3.0
            s1_2[:, 16:, :, :] = F.normalize(torch.randn(1, TEMPORAL_WINDOW - 16, 6, 2), dim=-1)
            out2 = model(coords2, cls2, s1_2)
            max_leak = float((out1[:, :16] - out2[:, :16]).abs().max().item())
        self.assertLess(max_leak, 1e-6)

    def test_online_filter_velocity_clamp_and_wrap_continuity(self) -> None:
        flt = WrapSafeOnlineFilter(min_cutoff=3.0, beta=30.0, d_cutoff=3.0)
        q0 = np.zeros(6, dtype=np.float32)
        out0 = flt.step(q0)
        self.assertTrue(np.allclose(out0, q0, atol=1e-6))

        # Artificial large spike must be clamped below VEL_CLAMP_PER_FRAME
        spike = np.full(6, 2.0, dtype=np.float32)
        out1 = flt.step(spike)
        dq = np.abs(wrap_diff(out1, out0))
        self.assertTrue(np.all(dq <= np.asarray(VEL_CLAMP_PER_FRAME) + 1e-5))

        # Wrap-around continuity across +pi -> -pi
        flt.reset()
        seq = np.zeros((10, 6), dtype=np.float32)
        seq[:, 3] = np.linspace(math.pi - 0.1, math.pi + 0.1, 10)
        seq_wrapped = np.arctan2(np.sin(seq), np.cos(seq))
        out_seq = flt.filter_sequence(seq_wrapped)
        step_diffs = np.abs(wrap_diff(out_seq[1:, 3], out_seq[:-1, 3]))
        self.assertLess(float(step_diffs.max()), 0.1)

    def test_metrics_helpers(self) -> None:
        a = np.array([[math.pi - 0.05, 0.0]], dtype=np.float32)
        b = np.array([[-math.pi + 0.05, 0.0]], dtype=np.float32)
        d = wrap_diff(a, b)
        self.assertAlmostEqual(float(d[0, 0]), -0.10, places=4)
        self.assertAlmostEqual(float(d[0, 1]), 0.0, places=6)

        traj = np.linspace(-0.5, 0.5, 30, dtype=np.float32)[:, None].repeat(6, axis=1)
        stats = evaluate_smoothness_only(traj)
        for key in (
            "jitter_rad",
            "max_dq_rad",
            "mean_abs_dq_rad",
            "spike_rate_pct",
            "spike_frame_rate_pct",
        ):
            self.assertIn(key, stats)
            self.assertTrue(math.isfinite(stats[key]))

    def test_streaming_estimator_cpu_synthetic(self) -> None:
        est = StreamingJointEstimator(
            v3_ckpt=None,
            v4_ckpt=None,
            device="cpu",
            use_roi_crop=True,
            use_filter=True,
            pretrained_backbone=False,
        )
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        x = est.preprocess_bgr(frame)
        self.assertEqual(tuple(x.shape), (1, 3, ROI_H, ROI_W))
        for _ in range(3):
            q = est.predict_frame(frame)
            self.assertEqual(q.shape, (6,))
            self.assertTrue(np.isfinite(q).all())
            self.assertTrue(np.all(np.abs(q) <= math.pi + 1e-4))


if __name__ == "__main__":
    unittest.main()
