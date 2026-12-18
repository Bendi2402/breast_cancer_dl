"""
Step 4b: Dual-Branch Vision + Nuclear Models (V2 Teacher & Edge Student)
------------------------------------------------------------------------
Both Teacher and Student share:
  - Dual Spatial Pooling (GAP + GMP) for multi-scale Nottingham features
  - 288-D Fused Bottleneck (256-D visual || 32-D nuclear+zoom)
  - Two-Stage Hierarchical 8-Class Head (2 + 4 + 4), static ONNX/TensorRT ready!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class HierarchicalFactoredHead(nn.Module):
    """
    Two-stage hierarchical classification head (2 + 4 + 4):
      P(C_k) = P(ben) * P(C_k | ben)  for k in {0,1,2,3}
      P(C_k) = P(mal) * P(C_k | mal)  for k in {4,5,6,7}
    Pure static tensor ops -> 100% ONNX & TensorRT compatible!
    """
    def __init__(self, in_dim: int = 288, dropout: float = 0.3):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.bin_head = nn.Linear(in_dim, 2)
        self.ben_head = nn.Linear(in_dim, 4)
        self.mal_head = nn.Linear(in_dim, 4)

    def forward(self, z_fused: torch.Tensor):
        h = self.drop(z_fused)
        bin_logits = self.bin_head(h)
        ben_logits = self.ben_head(h)
        mal_logits = self.mal_head(h)

        p_bin = F.softmax(bin_logits, dim=1)
        p_ben = p_bin[:, 0:1] * F.softmax(ben_logits, dim=1)
        p_mal = p_bin[:, 1:2] * F.softmax(mal_logits, dim=1)
        probs_8 = torch.cat([p_ben, p_mal], dim=1)
        return bin_logits, ben_logits, mal_logits, probs_8


class DualBranchPathologyNet(nn.Module):
    """
    Unified Dual-Branch Architecture supporting both:
      - V2 Teacher : convnext_tiny.fb_in22k_ft_in1k (~28.6M params)
      - V2 Student : mobilenetv3_large_100 / edgenext_xx_small (~2.0M params)
    """
    def __init__(self, backbone_name: str, tab_dim: int = 10, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0, global_pool=""
        )
        # Dynamically infer true output channels (handles MobileNetV3 conv_head=1280 vs num_features=960)
        with torch.no_grad():
            feat_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[1]

        # Dual Spatial Pooling (GAP || GMP) -> 256-D visual bottleneck
        self.vis_proj = nn.Sequential(
            nn.Linear(feat_dim * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        # 10-D (6 nuclear biomarkers + 4 magnification one-hot) -> 32-D
        self.nuc_proj = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.head = HierarchicalFactoredHead(in_dim=288, dropout=dropout)

    def forward(self, img: torch.Tensor, tab: torch.Tensor):
        fmap = self.backbone(img)               # (B, C, H, W)
        gap = fmap.mean(dim=(2, 3))             # Global Average Pooling (overall tubules)
        gmp = fmap.amax(dim=(2, 3))             # Global Max Pooling (focal atypia)
        z_vis = self.vis_proj(torch.cat([gap, gmp], dim=1))   # (B, 256)
        z_nuc = self.nuc_proj(tab)                            # (B, 32)
        z_fused = torch.cat([z_vis, z_nuc], dim=1)            # (B, 288)
        bin_logits, ben_logits, mal_logits, probs_8 = self.head(z_fused)
        return bin_logits, ben_logits, mal_logits, probs_8, z_fused


def count_params(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6
