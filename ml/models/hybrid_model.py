"""Proposed AIML-FIS Hybrid Multi-Task Architecture.

Architecture flow:
  RGB Image
    ├─► Multi-Scale CNN Backbone (EfficientNet-B4 / ConvNeXt / ResNet50 / ResNet18)
    │     extracts semantic & structural texture pyramid [c1, c2, c3, c4]
    └─► Differentiable Forensic Signal Stem (SRM 5x5 + Bayar constrained conv +
          2D FFT radial high-pass + Sobel gradients + local noise variance)
          extracts artifact pyramid [f1, f2, f3]
    ▼
  Cross-Stream Multi-Scale Feature Fusion (CS-MFF) with gated residual injection
    ▼
  Global Transformer Context Encoder (2D sinusoidal pos-enc + Multi-Head Self-Attention)
    captures long-range illumination, shadow, and semantic inconsistencies
    ▼
  CBAM-Weighted FPN + Attention-Gated U-Net Decoder
    ▼
  Multi-Task Prediction Heads:
    1. Pixel-Level Manipulation Localization Mask (+ Auxiliary Boundary Head)
    2. Image Authenticity Classification (Authentic vs Manipulated; calibrated Uncertain at inference)
    3. Manipulation Type Classification (Splicing, Copy-Move, Removal/Inpainting,
       Background Manipulation, AI-Generated, Retouching, Other/Unknown)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.forensics.features import ForensicSignalStem
from ml.models.backbones import CBAM, SpatialTransformerEncoder, build_backbone
from ml.models.segmentation import AttentionGate, ConvBNAct, DoubleConv


MANIPULATION_CLASSES: List[str] = [
    "authentic",
    "splicing",
    "copy_move",
    "inpainting",
    "object_removal",
    "ai_generated",
    "retouching",
    "background_manipulation",
    "unknown_other",
]

AUTHENTICITY_CLASSES: List[str] = [
    "authentic",
    "manipulated",
]


class GatedCrossStreamFusion(nn.Module):
    """Adaptive gated fusion between RGB semantic CNN features and forensic residual features."""

    def __init__(self, cnn_ch: int, forensic_ch: int, out_ch: int):
        super().__init__()
        self.cnn_proj = ConvBNAct(cnn_ch, out_ch, kernel_size=1)
        self.for_proj = ConvBNAct(forensic_ch, out_ch, kernel_size=1)
        # Learnable gate deciding per-pixel / per-channel balance between semantic & forensic cues
        self.gate = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            ConvBNAct(out_ch * 2, out_ch, kernel_size=3),
            CBAM(out_ch),
        )

    def forward(self, c_feat: torch.Tensor, f_feat: torch.Tensor) -> torch.Tensor:
        if f_feat.shape[-2:] != c_feat.shape[-2:]:
            f_feat = F.interpolate(f_feat, size=c_feat.shape[-2:], mode="bilinear", align_corners=False)
        c = self.cnn_proj(c_feat)
        f = self.for_proj(f_feat)
        cat = torch.cat([c, f], dim=1)
        g = self.gate(cat)
        blended = g * f + (1.0 - g) * c
        return self.refine(torch.cat([blended, c], dim=1))


class AIMLFISHybridNet(nn.Module):
    """Hybrid CNN + Forensic Signal + Transformer Multi-Task Localization Network."""

    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = True,
        img_size: int = 256,
        use_forensic_stream: bool = True,
        use_transformer: bool = True,
        use_attention_gates: bool = True,
        num_type_classes: int = len(MANIPULATION_CLASSES),
        dropout: float = 0.15,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_forensic_stream = use_forensic_stream
        self.use_transformer = use_transformer
        self.use_attention_gates = use_attention_gates
        self.num_type_classes = num_type_classes

        self.backbone, ch = build_backbone(backbone_name, pretrained=pretrained, img_size=img_size)
        c1, c2, c3, c4 = ch

        # Unified decoder widths
        d1, d2, d3, d4 = 64, 128, 192, 256

        if use_forensic_stream:
            self.forensic_stem = ForensicSignalStem(out_channels=(48, 96, 160))
            self.fuse1 = GatedCrossStreamFusion(c1, 48, d1)
            self.fuse2 = GatedCrossStreamFusion(c2, 96, d2)
            self.fuse3 = GatedCrossStreamFusion(c3, 160, d3)
        else:
            self.forensic_stem = None
            self.fuse1 = nn.Sequential(ConvBNAct(c1, d1, 1), CBAM(d1))
            self.fuse2 = nn.Sequential(ConvBNAct(c2, d2, 1), CBAM(d2))
            self.fuse3 = nn.Sequential(ConvBNAct(c3, d3, 1), CBAM(d3))

        self.proj4 = nn.Sequential(ConvBNAct(c4, d4, 1), CBAM(d4))

        if use_transformer:
            self.transformer = SpatialTransformerEncoder(dim=d4, num_heads=4, num_layers=2, dropout=dropout)
            self.mid_transformer = SpatialTransformerEncoder(dim=d3, num_heads=4, num_layers=1, dropout=dropout)
        else:
            self.transformer = None
            self.mid_transformer = None

        # Attention-gated top-down decoder
        if use_attention_gates:
            self.ag3 = AttentionGate(d4, d3, 96)
            self.ag2 = AttentionGate(d3, d2, 64)
            self.ag1 = AttentionGate(d2, d1, 32)
        else:
            self.ag3 = self.ag2 = self.ag1 = None

        self.dec3 = DoubleConv(d4 + d3, d3)
        self.dec2 = DoubleConv(d3 + d2, d2)
        self.dec1 = DoubleConv(d2 + d1, d1)

        # FPN-style multi-scale readout fusing d3, d2, d1 into final segmentation tensor
        self.fpn_out = nn.Sequential(
            ConvBNAct(d3 + d2 + d1, 96),
            nn.Dropout2d(dropout),
            ConvBNAct(96, 48),
        )
        self.mask_head = nn.Conv2d(48, 1, kernel_size=1)
        self.boundary_head = nn.Sequential(
            ConvBNAct(48, 24),
            nn.Conv2d(24, 1, kernel_size=1),
        )

        # Multi-Task Classification Heads (global + mask-pooled forensic summary)
        cls_in = d4 * 2 + 48 * 2  # avg+max global context + avg+max decoder summary
        self.shared_cls = nn.Sequential(
            nn.Linear(cls_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.auth_head = nn.Linear(256, 2)
        self.type_head = nn.Linear(256, num_type_classes)

    def forward(self, x: torch.Tensor, capture_attn: bool = False) -> Dict[str, torch.Tensor]:
        c1, c2, c3, c4 = self.backbone(x)

        if self.use_forensic_stream and self.forensic_stem is not None:
            f1, f2, f3 = self.forensic_stem(x)
            s1 = self.fuse1(c1, f1)
            s2 = self.fuse2(c2, f2)
            s3 = self.fuse3(c3, f3)
        else:
            s1 = self.fuse1(c1)
            s2 = self.fuse2(c2)
            s3 = self.fuse3(c3)

        s4 = self.proj4(c4)

        if self.use_transformer and self.transformer is not None:
            s4 = self.transformer(s4, capture_attn=capture_attn)
            s3 = self.mid_transformer(s3, capture_attn=False)

        # Decode top-down with optional attention gates
        g3 = self.ag3(s4, s3) if self.ag3 is not None else s3
        d3 = self.dec3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False), g3], dim=1))

        g2 = self.ag2(d3, s2) if self.ag2 is not None else s2
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), g2], dim=1))

        g1 = self.ag1(d2, s1) if self.ag1 is not None else s1
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), g1], dim=1))

        # Multi-scale FPN aggregation
        ref = d1.shape[-2:]
        fpn_cat = torch.cat(
            [
                F.interpolate(d3, size=ref, mode="bilinear", align_corners=False),
                F.interpolate(d2, size=ref, mode="bilinear", align_corners=False),
                d1,
            ],
            dim=1,
        )
        dec_feat = self.fpn_out(fpn_cat)

        mask_logits = F.interpolate(self.mask_head(dec_feat), size=x.shape[-2:], mode="bilinear", align_corners=False)
        boundary_logits = F.interpolate(self.boundary_head(dec_feat), size=x.shape[-2:], mode="bilinear", align_corners=False)

        # Shared multi-task feature embedding
        emb = torch.cat(
            [
                s4.mean(dim=(2, 3)),
                s4.amax(dim=(2, 3)),
                dec_feat.mean(dim=(2, 3)),
                dec_feat.amax(dim=(2, 3)),
            ],
            dim=1,
        )
        cls_feat = self.shared_cls(emb)
        auth_logits = self.auth_head(cls_feat)
        type_logits = self.type_head(cls_feat)

        out: Dict[str, torch.Tensor] = {
            "mask_logits": mask_logits,
            "boundary_logits": boundary_logits,
            "auth_logits": auth_logits,
            "type_logits": type_logits,
            "embedding": cls_feat,
        }
        if capture_attn and self.transformer is not None and self.transformer.last_attn is not None:
            out["attn_weights"] = self.transformer.last_attn
        return out


def create_model(
    arch: str,
    backbone_name: Optional[str] = None,
    pretrained: bool = True,
    img_size: int = 256,
    **kwargs,
) -> nn.Module:
    """Factory creating any benchmark or hybrid AIML-FIS architecture."""
    from ml.models.segmentation import (
        AttentionUNet,
        DeepLabV3Plus,
        FPNSegmenter,
        TransformerSegmenter,
        UNetBaseline,
        UNetPlusPlus,
    )

    arch_l = arch.lower()
    if arch_l == "unet":
        return UNetBaseline(backbone_name or "resnet18", pretrained=pretrained, img_size=img_size)
    if arch_l == "unetpp":
        return UNetPlusPlus(backbone_name or "resnet18", pretrained=pretrained, img_size=img_size)
    if arch_l == "attention_unet":
        return AttentionUNet(backbone_name or "resnet18", pretrained=pretrained, img_size=img_size)
    if arch_l == "deeplabv3plus":
        return DeepLabV3Plus(backbone_name or "resnet18", pretrained=pretrained, img_size=img_size)
    if arch_l == "fpn":
        return FPNSegmenter(backbone_name or "resnet18", pretrained=pretrained, img_size=img_size)
    if arch_l == "transformer_seg":
        return TransformerSegmenter(backbone_name or "swin_tiny", pretrained=pretrained, img_size=img_size)
    if arch_l in ("aimlfis_hybrid", "hybrid"):
        return AIMLFISHybridNet(
            backbone_name=backbone_name or "resnet34",
            pretrained=pretrained,
            img_size=img_size,
            **kwargs,
        )
    if arch_l == "hybrid_no_forensic":
        return AIMLFISHybridNet(
            backbone_name=backbone_name or "resnet34",
            pretrained=pretrained,
            img_size=img_size,
            use_forensic_stream=False,
            use_transformer=True,
        )
    if arch_l == "hybrid_no_transformer":
        return AIMLFISHybridNet(
            backbone_name=backbone_name or "resnet34",
            pretrained=pretrained,
            img_size=img_size,
            use_forensic_stream=True,
            use_transformer=False,
        )
    raise ValueError(f"Unknown architecture: {arch}")
