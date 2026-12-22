"""CNN & Vision Transformer Feature Extraction Backbones for AIML-FIS.

Supports:
  - ResNet50 / ResNet18 / ResNet34
  - EfficientNet-B4 / EfficientNet-B0
  - ConvNeXt-Small / ConvNeXt-Tiny / ConvNeXt-Nano
  - Swin Transformer (hierarchical shifted-window self-attention)
  - Vision Transformer (ViT) with multi-scale spatial token projection

All CNN backbones return a 4-stage multi-scale feature pyramid [c1, c2, c3, c4]
at strides [/4, /8, /16, /32].
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


BACKBONE_REGISTRY = {
    "resnet18": "resnet18",
    "resnet34": "resnet34",
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "efficientnet_b4": "efficientnet_b4",
    "convnext_nano": "convnext_nano",
    "convnext_tiny": "convnext_tiny",
    "convnext_small": "convnext_small",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "swin_small": "swin_small_patch4_window7_224",
    "vit_tiny": "vit_tiny_patch16_224",
    "vit_small": "vit_small_patch16_224",
}


class MultiScaleCNNBackbone(nn.Module):
    """Unified wrapper over timm CNN feature extractors returning 4 spatial scales."""

    def __init__(self, name: str = "resnet34", pretrained: bool = True):
        super().__init__()
        self.name = name
        timm_name = BACKBONE_REGISTRY.get(name, name)
        out_indices = (1, 2, 3, 4) if "resnet" in timm_name or "efficientnet" in timm_name else (0, 1, 2, 3)

        try:
            self.encoder = timm.create_model(
                timm_name,
                pretrained=pretrained,
                features_only=True,
                out_indices=out_indices,
            )
        except Exception as exc:  # pragma: no cover - offline fallback
            logger.warning("Pretrained load failed for %s (%s); initializing random weights.", timm_name, exc)
            self.encoder = timm.create_model(
                timm_name,
                pretrained=False,
                features_only=True,
                out_indices=out_indices,
            )

        self.out_channels: List[int] = list(self.encoder.feature_info.channels())
        self.reductions: List[int] = list(self.encoder.feature_info.reduction())

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return self.encoder(x)


class HierarchicalSwinBackbone(nn.Module):
    """Swin Transformer hierarchical feature extractor returning NHWC->NCHW pyramids."""

    def __init__(self, name: str = "swin_tiny", pretrained: bool = True, img_size: int = 256):
        super().__init__()
        self.name = name
        timm_name = BACKBONE_REGISTRY.get(name, name)
        kwargs = dict(pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        try:
            self.encoder = timm.create_model(timm_name, img_size=img_size, **kwargs)
        except TypeError:
            self.encoder = timm.create_model(timm_name, **kwargs)
        except Exception as exc:  # pragma: no cover - offline fallback
            logger.warning("Pretrained load failed for %s (%s); random init.", timm_name, exc)
            kwargs["pretrained"] = False
            try:
                self.encoder = timm.create_model(timm_name, img_size=img_size, **kwargs)
            except TypeError:
                self.encoder = timm.create_model(timm_name, **kwargs)

        self.out_channels: List[int] = list(self.encoder.feature_info.channels())

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = self.encoder(x)
        # timm Swin features_only returns NHWC; permute to NCHW when needed
        out: List[torch.Tensor] = []
        for f, ch in zip(feats, self.out_channels):
            if f.ndim == 4 and f.shape[-1] == ch and f.shape[1] != ch:
                f = f.permute(0, 3, 1, 2).contiguous()
            out.append(f)
        return out


class ViTPyramidBackbone(nn.Module):
    """Vision Transformer encoder adapted with FPN-like spatial scale projections.

    Turns flat patch tokens into a 4-stage pyramid (/4, /8, /16, /32) suitable
    for pixel-level manipulation segmentation decoders.
    """

    def __init__(self, name: str = "vit_tiny", pretrained: bool = True, img_size: int = 256):
        super().__init__()
        timm_name = BACKBONE_REGISTRY.get(name, name)
        try:
            self.vit = timm.create_model(timm_name, pretrained=pretrained, num_classes=0, img_size=img_size)
        except Exception as exc:  # pragma: no cover - offline fallback
            logger.warning("Pretrained load failed for %s (%s); random init.", timm_name, exc)
            self.vit = timm.create_model(timm_name, pretrained=False, num_classes=0, img_size=img_size)

        embed_dim = self.vit.embed_dim
        self.out_channels = [64, 128, embed_dim, embed_dim]
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.same = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.down2 = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        b, _, h, w = x.shape
        tokens = self.vit.forward_features(x)
        # Drop CLS (and distillation if present) prefix tokens
        n_prefix = getattr(self.vit, "num_prefix_tokens", 1)
        patch_tokens = tokens[:, n_prefix:, :]
        gh = max(1, h // self.vit.patch_embed.patch_size[0])
        gw = max(1, w // self.vit.patch_embed.patch_size[1])
        if patch_tokens.shape[1] != gh * gw:
            side = int(round(patch_tokens.shape[1] ** 0.5))
            gh, gw = side, side
        feat_16 = patch_tokens.transpose(1, 2).reshape(b, -1, gh, gw).contiguous()
        c1 = self.up4(feat_16)
        c2 = self.up2(feat_16)
        c3 = self.same(feat_16)
        c4 = self.down2(feat_16)
        return [c1, c2, c3, c4]


def build_backbone(name: str, pretrained: bool = True, img_size: int = 256) -> Tuple[nn.Module, List[int]]:
    if name.startswith("swin"):
        m = HierarchicalSwinBackbone(name=name, pretrained=pretrained, img_size=img_size)
        return m, m.out_channels
    if name.startswith("vit"):
        m = ViTPyramidBackbone(name=name, pretrained=pretrained, img_size=img_size)
        return m, m.out_channels
    m = MultiScaleCNNBackbone(name=name, pretrained=pretrained)
    return m, m.out_channels


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial attention)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg_p = x.mean(dim=(2, 3))
        max_p = x.amax(dim=(2, 3))
        ca = torch.sigmoid(self.mlp(avg_p) + self.mlp(max_p)).view(b, c, 1, 1)
        x = x * ca
        avg_s = x.mean(dim=1, keepdim=True)
        max_s = x.amax(dim=1, keepdim=True)
        sa = self.spatial(torch.cat([avg_s, max_s], dim=1))
        return x * sa


class SpatialTransformerEncoder(nn.Module):
    """Global multi-head self-attention bottleneck with 2D sinusoidal position encoding.

    Also caches the latest self-attention weights (optional) for Explainable AI
    attention-rollout visualizations.
    """

    def __init__(self, dim: int, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.layers = nn.ModuleList([_AttnBlock(dim, num_heads, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)
        self.last_attn: Optional[torch.Tensor] = None

    @staticmethod
    def _build_2d_sincos(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
        if dim % 4 != 0:
            return torch.zeros(1, h * w, dim, device=device)
        d = dim // 4
        omega = torch.arange(d, device=device, dtype=torch.float32) / d
        omega = 1.0 / (10000.0 ** omega)
        yy = torch.arange(h, device=device, dtype=torch.float32)
        xx = torch.arange(w, device=device, dtype=torch.float32)
        out_y = torch.einsum("m,d->md", yy, omega)
        out_x = torch.einsum("m,d->md", xx, omega)
        pe_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=1).unsqueeze(1).expand(h, w, -1)
        pe_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=1).unsqueeze(0).expand(h, w, -1)
        pe = torch.cat([pe_y, pe_x], dim=-1).reshape(1, h * w, dim)
        return pe

    def forward(self, x: torch.Tensor, capture_attn: bool = False) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, HW, C)
        pos = self._build_2d_sincos(h, w, c, x.device).to(tokens.dtype)
        tokens = tokens + pos
        attn_maps = []
        for layer in self.layers:
            tokens, attn = layer(tokens, capture_attn=capture_attn)
            if capture_attn and attn is not None:
                attn_maps.append(attn)
        tokens = self.norm(tokens)
        if capture_attn and attn_maps:
            self.last_attn = torch.stack(attn_maps, dim=0).mean(dim=0)  # (B, HW, HW)
        return tokens.transpose(1, 2).reshape(b, c, h, w).contiguous()


class _AttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, capture_attn: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.norm1(x)
        attn_out, attn_w = self.attn(h, h, h, need_weights=capture_attn, average_attn_weights=True)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_w
