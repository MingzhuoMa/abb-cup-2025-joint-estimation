"""Stage-1 vision models (V0..V3) and Stage-2 causal temporal kinematics model (V4)."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from abb_joint_estimation.config import DINO_MODEL_NAME
from abb_joint_estimation.kinematics import normalize_sincos


class ResNet18Baseline(nn.Module):
    """Exact replica of original abb_cup_project/train.py architecture (V0)."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ResNet18SO2(nn.Module):
    """ResNet18 predicting normalized (sin, cos) per joint (V1)."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.backbone(x).view(-1, 6, 2)
        return normalize_sincos(raw)


class SpatialSoftmax2D(nn.Module):
    """Differentiable 2D Spatial Softmax (Levine / Finn et al., 2016).

    Maps feature maps (B, K, H, W) to expected 2D keypoint coordinates (B, 2*K) in [-1, 1].
    """

    def __init__(self, num_keypoints: int, height: int, width: int, learnable_temp: bool = True) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.height = height
        self.width = width

        ys = torch.linspace(-1.0, 1.0, height)
        xs = torch.linspace(-1.0, 1.0, width)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("pos_x", grid_x.reshape(-1))
        self.register_buffer("pos_y", grid_y.reshape(-1))

        if learnable_temp:
            self.log_temp = nn.Parameter(torch.zeros(1, num_keypoints, 1))
        else:
            self.register_buffer("log_temp", torch.zeros(1, num_keypoints, 1))

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, H, W = feat.shape
        assert H == self.height and W == self.width, f"Expected {(self.height, self.width)}, got {(H, W)}"
        # Always compute softmax in float32 for numerical stability under BF16 AMP
        flat = feat.float().reshape(B, K, H * W)
        temp = torch.exp(self.log_temp.float().clamp(-3.0, 4.0))
        attn = F.softmax(flat * temp, dim=-1)
        exp_x = torch.sum(attn * self.pos_x.float(), dim=-1)
        exp_y = torch.sum(attn * self.pos_y.float(), dim=-1)
        coords = torch.cat([exp_x, exp_y], dim=-1).to(feat.dtype)
        return coords, attn.reshape(B, K, H, W).to(feat.dtype)


class DINOv2SpatialSoftmaxNet(nn.Module):
    """DINOv2-Small (2023) + Spatial Softmax + SO(2) continuous angle head (V2 / V3)."""

    def __init__(
        self,
        model_name: str = DINO_MODEL_NAME,
        pretrained: bool = True,
        unfreeze_last_n: int = 4,
        num_keypoints: int = 64,
        patch_h: int = 16,
        patch_w: int = 22,
        cls_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.num_keypoints = num_keypoints
        self.cls_dim = cls_dim

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            dynamic_img_size=True,
            num_classes=0,
        )
        embed_dim = self.backbone.embed_dim  # 384 for ViT-S/14

        # Freeze entire backbone, then unfreeze last N blocks + final norm
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_last_n > 0:
            for block in self.backbone.blocks[-unfreeze_last_n:]:
                for p in block.parameters():
                    p.requires_grad = True
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

        self.spatial_conv = nn.Sequential(
            nn.Conv2d(embed_dim, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, num_keypoints, kernel_size=1),
        )
        self.spatial_softmax = SpatialSoftmax2D(num_keypoints, patch_h, patch_w, learnable_temp=True)

        self.cls_proj = nn.Sequential(
            nn.Linear(embed_dim, cls_dim),
            nn.LayerNorm(cls_dim),
            nn.GELU(),
        )

        in_dim = num_keypoints * 2 + cls_dim
        self.regressor = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 12),
        )

    def get_param_groups(self, backbone_lr: float, head_lr: float, weight_decay: float = 1e-4) -> list[dict]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_modules = [self.spatial_conv, self.spatial_softmax, self.cls_proj, self.regressor]
        head_params = [p for m in head_modules for p in m.parameters() if p.requires_grad]
        return [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        tokens = self.backbone.forward_features(x)
        n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        cls_tok = tokens[:, 0, :]
        patch_toks = tokens[:, n_prefix:, :]  # (B, H_p * W_p, C)

        B, N, C = patch_toks.shape
        assert N == self.patch_h * self.patch_w, f"Expected {self.patch_h*self.patch_w} patches, got {N}"
        fmap = patch_toks.transpose(1, 2).reshape(B, C, self.patch_h, self.patch_w)

        s_feat = self.spatial_conv(fmap)
        coords, attn = self.spatial_softmax(s_feat)
        cls_feat = self.cls_proj(cls_tok)

        z = torch.cat([coords, cls_feat], dim=-1)
        raw = self.regressor(z).view(B, 6, 2)
        sincos = normalize_sincos(raw)

        if return_features:
            return sincos, {
                "coords": coords,
                "cls_feat": cls_feat,
                "attn": attn,
            }
        return sincos


class CausalTemporalKinematicsNet(nn.Module):
    """Strictly causal Transformer refining Stage-1 features + SO(2) predictions (V4)."""

    def __init__(
        self,
        in_dim: int = 268,  # 128 coords + 128 cls_feat + 12 stage1 sincos
        d_model: int = 192,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 384,
        max_len: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.delta_head = nn.Linear(d_model, 12)
        # Zero-init residual head so training starts exactly at Stage-1 V3 performance
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, coords: torch.Tensor, cls_feat: torch.Tensor, s1_sincos: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: (B, T, 128)
            cls_feat: (B, T, 128)
            s1_sincos: (B, T, 6, 2)
        Returns:
            pred_sincos: (B, T, 6, 2) strictly causal prediction at every timestep.
        """
        B, T, _, _ = s1_sincos.shape
        assert T <= self.max_len, f"Window length {T} > max_len {self.max_len}"
        s1_flat = s1_sincos.reshape(B, T, 12)
        x = torch.cat([coords, cls_feat, s1_flat], dim=-1)
        h = self.in_proj(x) + self.pos_emb[:, :T, :]

        # Strict causal mask: position t only attends to [0..t]
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device, dtype=h.dtype), diagonal=1)
        h = self.encoder(h, mask=causal_mask)
        delta = self.delta_head(self.out_norm(h)).view(B, T, 6, 2)
        return normalize_sincos(s1_sincos + delta)
