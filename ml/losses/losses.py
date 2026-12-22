"""Advanced Combined & Multi-Task Loss Functions for AIML-FIS.

Implements:
  - Binary Cross-Entropy Loss (with optional positive class weighting)
  - Soft Dice Loss
  - Focal Loss (handles severe foreground/background class imbalance)
  - Tversky Loss (configurable alpha/beta to emphasize small manipulated regions)
  - Boundary-Aware Loss (Sobel gradient & morphological boundary band weighting)
  - CombinedSegmentationLoss: L = λ1*BCE + λ2*Dice + λ3*Focal + λ4*Boundary (+ λ5*Tversky)
  - MultiTaskForensicLoss: Jointly trains pixel localization, image authenticity,
    and manipulation-type classification (with label smoothing and masked loss).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs = probs.reshape(probs.size(0), -1)
        targets = targets.reshape(targets.size(0), -1).float()
        inter = (probs * targets).sum(dim=1)
        denom = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return focal.mean()


class TverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).reshape(logits.size(0), -1)
        targets = targets.reshape(targets.size(0), -1).float()
        tp = (probs * targets).sum(dim=1)
        fp = (probs * (1.0 - targets)).sum(dim=1)
        fn = ((1.0 - probs) * targets).sum(dim=1)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return (1.0 - tversky).mean()


def extract_boundary_band(mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """Morphological boundary band via max-pool dilation minus min-pool erosion."""
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask.float(), kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask.float(), kernel_size=kernel_size, stride=1, padding=pad)
    return (dilated - eroded).clamp(0.0, 1.0)


class BoundaryAwareLoss(nn.Module):
    """Emphasizes accurate localization along irregular manipulation boundaries."""

    def __init__(self, band_kernel: int = 5, edge_weight: float = 4.0):
        super().__init__()
        self.band_kernel = band_kernel
        self.edge_weight = edge_weight
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 4.0
        self.register_buffer("sobel_x", sx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sx.t().view(1, 1, 3, 3))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        boundary = extract_boundary_band(targets_f, kernel_size=self.band_kernel)
        weights = 1.0 + self.edge_weight * boundary
        bce_map = F.binary_cross_entropy_with_logits(logits, targets_f, reduction="none")
        weighted_bce = (bce_map * weights).mean()

        # Gradient alignment between predicted probability edges and GT mask edges
        probs = torch.sigmoid(logits)
        pgx = F.conv2d(probs, self.sobel_x, padding=1)
        pgy = F.conv2d(probs, self.sobel_y, padding=1)
        tgx = F.conv2d(targets_f, self.sobel_x, padding=1)
        tgy = F.conv2d(targets_f, self.sobel_y, padding=1)
        p_edge = torch.sqrt(pgx * pgx + pgy * pgy + 1e-6)
        t_edge = torch.sqrt(tgx * tgx + tgy * tgy + 1e-6)
        edge_l1 = F.l1_loss(p_edge, t_edge)
        return weighted_bce + 0.5 * edge_l1


@dataclass
class LossWeights:
    bce: float = 1.0
    dice: float = 1.0
    focal: float = 0.5
    boundary: float = 0.5
    tversky: float = 0.0
    pos_weight: float = 2.0


class CombinedSegmentationLoss(nn.Module):
    """L_total = λ1*L_BCE + λ2*L_Dice + λ3*L_Focal + λ4*L_Boundary + λ5*L_Tversky."""

    def __init__(self, weights: Optional[LossWeights] = None):
        super().__init__()
        self.w = weights or LossWeights()
        self.register_buffer("pos_weight", torch.tensor([self.w.pos_weight], dtype=torch.float32))
        self.dice = DiceLoss()
        self.focal = FocalLoss(alpha=0.75, gamma=2.0)
        self.boundary = BoundaryAwareLoss(band_kernel=5, edge_weight=4.0)
        self.tversky = TverskyLoss(alpha=0.35, beta=0.65)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, Dict[str, float]]:
        targets_f = targets.float()
        total = logits.new_tensor(0.0)
        parts: Dict[str, float] = {}

        if self.w.bce > 0:
            l_bce = F.binary_cross_entropy_with_logits(
                logits, targets_f, pos_weight=self.pos_weight.to(logits.device, logits.dtype)
            )
            total = total + self.w.bce * l_bce
            parts["bce"] = float(l_bce.detach().item())
        if self.w.dice > 0:
            l_dice = self.dice(logits, targets_f)
            total = total + self.w.dice * l_dice
            parts["dice"] = float(l_dice.detach().item())
        if self.w.focal > 0:
            l_focal = self.focal(logits, targets_f)
            total = total + self.w.focal * l_focal
            parts["focal"] = float(l_focal.detach().item())
        if self.w.boundary > 0:
            l_bnd = self.boundary(logits, targets_f)
            total = total + self.w.boundary * l_bnd
            parts["boundary"] = float(l_bnd.detach().item())
        if self.w.tversky > 0:
            l_tv = self.tversky(logits, targets_f)
            total = total + self.w.tversky * l_tv
            parts["tversky"] = float(l_tv.detach().item())

        parts["seg_total"] = float(total.detach().item())
        return total, parts


class MultiTaskForensicLoss(nn.Module):
    """Joint multi-task objective for localization + authenticity + manipulation type."""

    def __init__(
        self,
        seg_weights: Optional[LossWeights] = None,
        lambda_auth: float = 0.35,
        lambda_type: float = 0.25,
        lambda_boundary_aux: float = 0.20,
    ):
        super().__init__()
        self.seg_loss = CombinedSegmentationLoss(seg_weights)
        self.lambda_auth = lambda_auth
        self.lambda_type = lambda_type
        self.lambda_boundary_aux = lambda_boundary_aux

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        mask_targets: torch.Tensor,
        auth_targets: Optional[torch.Tensor] = None,
        type_targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        total, parts = self.seg_loss(outputs["mask_logits"], mask_targets)

        # Auxiliary boundary supervision if model exposes boundary_logits
        if "boundary_logits" in outputs and self.lambda_boundary_aux > 0:
            gt_bnd = extract_boundary_band(mask_targets.float(), kernel_size=5)
            l_baux = F.binary_cross_entropy_with_logits(outputs["boundary_logits"], gt_bnd)
            total = total + self.lambda_boundary_aux * l_baux
            parts["boundary_aux"] = float(l_baux.detach().item())

        if auth_targets is not None and "auth_logits" in outputs and self.lambda_auth > 0:
            l_auth = F.cross_entropy(outputs["auth_logits"], auth_targets.long(), label_smoothing=0.05)
            total = total + self.lambda_auth * l_auth
            parts["auth_ce"] = float(l_auth.detach().item())

        if type_targets is not None and "type_logits" in outputs and self.lambda_type > 0:
            valid = type_targets >= 0
            if valid.any():
                l_type = F.cross_entropy(
                    outputs["type_logits"][valid], type_targets[valid].long(), label_smoothing=0.05
                )
                total = total + self.lambda_type * l_type
                parts["type_ce"] = float(l_type.detach().item())

        parts["total"] = float(total.detach().item())
        return total, parts
