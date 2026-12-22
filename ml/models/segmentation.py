"""Segmentation Architectures for Benchmark Comparison & Ablations.

Implements every segmentation architecture specified in Section 2 & 16:
  1. UNetBaseline      — classic encoder-decoder U-Net
  2. UNetPlusPlus      — nested dense skip-pathway U-Net++
  3. AttentionUNet     — U-Net with additive Attention Gates on skips
  4. DeepLabV3Plus     — ASPP multi-dilation context + low-level decoder
  5. FPNSegmenter      — Feature Pyramid Network top-down fusion decoder
  6. TransformerSegmenter — Swin/ViT hierarchical encoder + MLP-FPN decoder

All models return a unified dict: {"mask_logits": (B, 1, H, W), ...} so training,
evaluation, and benchmarking share one clean interface.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.models.backbones import build_backbone


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(ConvBNAct(in_ch, out_ch), ConvBNAct(out_ch, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionGate(nn.Module):
    """Additive Attention Gate (Oktay et al., 2018) suppressing irrelevant skip regions."""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.w_x = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1, bias=True), nn.Sigmoid())
        self.act = nn.GELU()

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        alpha = self.psi(self.act(self.w_g(g) + self.w_x(x)))
        return x * alpha


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, use_attn: bool = False):
        super().__init__()
        self.use_attn = use_attn
        if use_attn:
            self.gate = AttentionGate(in_ch, skip_ch, max(16, skip_ch // 2))
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if self.use_attn:
            skip = self.gate(x, skip)
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNetBaseline(nn.Module):
    """Encoder-decoder U-Net baseline backed by any timm CNN/ViT pyramid."""

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True, img_size: int = 256):
        super().__init__()
        self.backbone, ch = build_backbone(backbone_name, pretrained=pretrained, img_size=img_size)
        c1, c2, c3, c4 = ch
        self.up3 = _UpBlock(c4, c3, 192, use_attn=False)
        self.up2 = _UpBlock(192, c2, 128, use_attn=False)
        self.up1 = _UpBlock(128, c1, 64, use_attn=False)
        self.head = nn.Sequential(
            ConvBNAct(64, 32),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c1, c2, c3, c4 = self.backbone(x)
        d3 = self.up3(c4, c3)
        d2 = self.up2(d3, c2)
        d1 = self.up1(d2, c1)
        out = F.interpolate(self.head(d1), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"mask_logits": out}


class AttentionUNet(nn.Module):
    """Attention U-Net adding spatial attention gates across all skip pathways."""

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True, img_size: int = 256):
        super().__init__()
        self.backbone, ch = build_backbone(backbone_name, pretrained=pretrained, img_size=img_size)
        c1, c2, c3, c4 = ch
        self.up3 = _UpBlock(c4, c3, 192, use_attn=True)
        self.up2 = _UpBlock(192, c2, 128, use_attn=True)
        self.up1 = _UpBlock(128, c1, 64, use_attn=True)
        self.head = nn.Sequential(ConvBNAct(64, 32), nn.Conv2d(32, 1, kernel_size=1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c1, c2, c3, c4 = self.backbone(x)
        d3 = self.up3(c4, c3)
        d2 = self.up2(d3, c2)
        d1 = self.up1(d2, c1)
        out = F.interpolate(self.head(d1), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"mask_logits": out}


class UNetPlusPlus(nn.Module):
    """Nested U-Net++ with dense intermediate skip connections."""

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True, img_size: int = 256):
        super().__init__()
        self.backbone, ch = build_backbone(backbone_name, pretrained=pretrained, img_size=img_size)
        c1, c2, c3, c4 = ch
        d1, d2, d3, d4 = 64, 96, 128, 192
        self.p1 = nn.Conv2d(c1, d1, 1)
        self.p2 = nn.Conv2d(c2, d2, 1)
        self.p3 = nn.Conv2d(c3, d3, 1)
        self.p4 = nn.Conv2d(c4, d4, 1)

        self.x01 = DoubleConv(d1 + d2, d1)
        self.x11 = DoubleConv(d2 + d3, d2)
        self.x21 = DoubleConv(d3 + d4, d3)

        self.x02 = DoubleConv(d1 * 2 + d2, d1)
        self.x12 = DoubleConv(d2 * 2 + d3, d2)

        self.x03 = DoubleConv(d1 * 3 + d2, d1)
        self.head = nn.Sequential(ConvBNAct(d1, 32), nn.Conv2d(32, 1, 1))

    @staticmethod
    def _up(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c1, c2, c3, c4 = self.backbone(x)
        x00, x10, x20, x30 = self.p1(c1), self.p2(c2), self.p3(c3), self.p4(c4)

        x01 = self.x01(torch.cat([x00, self._up(x10, x00)], dim=1))
        x11 = self.x11(torch.cat([x10, self._up(x20, x10)], dim=1))
        x21 = self.x21(torch.cat([x20, self._up(x30, x20)], dim=1))

        x02 = self.x02(torch.cat([x00, x01, self._up(x11, x00)], dim=1))
        x12 = self.x12(torch.cat([x10, x11, self._up(x21, x10)], dim=1))

        x03 = self.x03(torch.cat([x00, x01, x02, self._up(x12, x00)], dim=1))
        out = F.interpolate(self.head(x03), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"mask_logits": out}


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling for DeepLabV3+."""

    def __init__(self, in_ch: int, out_ch: int = 192, rates: tuple[int, ...] = (1, 6, 12, 18)):
        super().__init__()
        branches = [ConvBNAct(in_ch, out_ch, kernel_size=1)]
        for r in rates[1:]:
            branches.append(ConvBNAct(in_ch, out_ch, kernel_size=3, dilation=r))
        self.branches = nn.ModuleList(branches)
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.proj = ConvBNAct(out_ch * (len(branches) + 1), out_ch, kernel_size=1, dropout=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [b(x) for b in self.branches]
        p = F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        outs.append(p)
        return self.proj(torch.cat(outs, dim=1))


class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ with ASPP context module & low-level edge skip refinement."""

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True, img_size: int = 256):
        super().__init__()
        self.backbone, ch = build_backbone(backbone_name, pretrained=pretrained, img_size=img_size)
        c1, _, _, c4 = ch
        self.aspp = ASPP(c4, out_ch=192)
        self.low_proj = ConvBNAct(c1, 48, kernel_size=1)
        self.decoder = nn.Sequential(
            ConvBNAct(192 + 48, 128),
            ConvBNAct(128, 64),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c1, _, _, c4 = self.backbone(x)
        high = self.aspp(c4)
        high = F.interpolate(high, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        low = self.low_proj(c1)
        out = self.decoder(torch.cat([high, low], dim=1))
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"mask_logits": out}


class FPNSegmenter(nn.Module):
    """Feature Pyramid Network decoder aggregating all 4 scales uniformly."""

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True, img_size: int = 256, fpn_dim: int = 128):
        super().__init__()
        self.backbone, ch = build_backbone(backbone_name, pretrained=pretrained, img_size=img_size)
        self.lat = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1) for c in ch])
        self.smooth = nn.ModuleList([ConvBNAct(fpn_dim, fpn_dim) for _ in ch])
        self.head = nn.Sequential(
            ConvBNAct(fpn_dim * 4, fpn_dim),
            ConvBNAct(fpn_dim, 64),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        p = [lat(f) for lat, f in zip(self.lat, feats)]
        for i in range(len(p) - 2, -1, -1):
            p[i] = p[i] + F.interpolate(p[i + 1], size=p[i].shape[-2:], mode="bilinear", align_corners=False)
        p = [sm(pi) for sm, pi in zip(self.smooth, p)]
        ref_size = p[0].shape[-2:]
        fused = torch.cat([F.interpolate(pi, size=ref_size, mode="bilinear", align_corners=False) for pi in p], dim=1)
        out = F.interpolate(self.head(fused), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"mask_logits": out}


class TransformerSegmenter(nn.Module):
    """Hierarchical Transformer (Swin/ViT) encoder + SegFormer-style All-MLP FPN decoder."""

    def __init__(self, backbone_name: str = "swin_tiny", pretrained: bool = True, img_size: int = 256, embed_dim: int = 128):
        super().__init__()
        self.backbone, ch = build_backbone(backbone_name, pretrained=pretrained, img_size=img_size)
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, embed_dim, 1, bias=False), nn.BatchNorm2d(embed_dim), nn.GELU()) for c in ch])
        self.fuse = nn.Sequential(
            ConvBNAct(embed_dim * len(ch), embed_dim),
            ConvBNAct(embed_dim, 64),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats: List[torch.Tensor] = self.backbone(x)
        ref = feats[0].shape[-2:]
        proj_feats = [F.interpolate(p(f), size=ref, mode="bilinear", align_corners=False) for p, f in zip(self.proj, feats)]
        out = self.fuse(torch.cat(proj_feats, dim=1))
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"mask_logits": out}
