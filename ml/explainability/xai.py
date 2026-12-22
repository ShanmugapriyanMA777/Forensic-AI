"""Explainable AI (XAI) Module for AIML-FIS.

IMPORTANT SCIENTIFIC NOTE:
  Explainability maps (Grad-CAM, Grad-CAM++, Attention Rollout, Feature Maps)
  visualize *which input regions influenced the model's decision* and are
  explicitly distinct from the predicted pixel-level manipulation segmentation mask.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm01(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


def find_target_conv_layer(model: nn.Module) -> Optional[nn.Module]:
    """Select the deepest semantic decoder/fusion conv layer for Grad-CAM."""
    preferred_attrs = ["fpn_out", "dec1", "decoder", "fuse", "head"]
    for attr in preferred_attrs:
        mod = getattr(model, attr, None)
        if mod is not None:
            last_conv = None
            for m in mod.modules():
                if isinstance(m, nn.Conv2d) and m.out_channels > 1:
                    last_conv = m
            if last_conv is not None:
                return last_conv
    # Fallback: last Conv2d with >1 output channel
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.out_channels > 1:
            last_conv = m
    return last_conv


def compute_gradcam_pp(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_size: Tuple[int, int],
    target_head: str = "auto",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute both Grad-CAM and Grad-CAM++ attribution maps cleanly.

    Returns (gradcam_map, gradcam_pp_map), each float32 in [0, 1] at target_size (H, W).
    """
    target_layer = find_target_conv_layer(model)
    if target_layer is None:
        zeros = np.zeros(target_size, dtype=np.float32)
        return zeros, zeros

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        if grad_out and grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad(set_to_none=True)
    x = input_tensor.detach().clone().requires_grad_(True)
    try:
        with torch.enable_grad():
            outputs = model(x)
            if isinstance(outputs, dict):
                if target_head == "auth" and "auth_logits" in outputs:
                    score = outputs["auth_logits"][:, 1].sum()
                elif "auth_logits" in outputs and target_head == "auto":
                    # Blend global manipulation score + top-k mask logits for balanced attribution
                    mask_flat = outputs["mask_logits"].flatten(1)
                    k = max(1, mask_flat.shape[1] // 10)
                    score = outputs["auth_logits"][:, 1].sum() + torch.topk(mask_flat, k, dim=1).values.mean()
                else:
                    mask_flat = outputs["mask_logits"].flatten(1)
                    k = max(1, mask_flat.shape[1] // 10)
                    score = torch.topk(mask_flat, k, dim=1).values.mean()
            else:
                score = outputs.mean()
            score.backward()
    finally:
        h_f.remove()
        h_b.remove()

    if not activations or not gradients:
        zeros = np.zeros(target_size, dtype=np.float32)
        return zeros, zeros

    act = activations[0][0]   # (C, h, w)
    grad = gradients[0][0]    # (C, h, w)

    # Standard Grad-CAM
    w_gc = grad.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((w_gc * act).sum(dim=0)).cpu().numpy()

    # Grad-CAM++ (Chattopadhay et al., 2018)
    grad2 = grad * grad
    grad3 = grad2 * grad
    denom = 2.0 * grad2 + (act * grad3).sum(dim=(1, 2), keepdim=True)
    denom = torch.where(denom.abs() > 1e-8, denom, torch.ones_like(denom))
    alpha = grad2 / denom
    w_pp = (alpha * F.relu(grad)).sum(dim=(1, 2), keepdim=True)
    cam_pp = F.relu((w_pp * act).sum(dim=0)).cpu().numpy()

    h_out, w_out = target_size
    cam_up = cv2.resize(_norm01(cam), (w_out, h_out), interpolation=cv2.INTER_CUBIC)
    pp_up = cv2.resize(_norm01(cam_pp), (w_out, h_out), interpolation=cv2.INTER_CUBIC)
    return _norm01(cam_up), _norm01(pp_up)


def extract_attention_map(
    outputs: Dict[str, torch.Tensor],
    target_size: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Convert transformer self-attention matrix (B, HW, HW) into spatial saliency map."""
    attn = outputs.get("attn_weights")
    if attn is None:
        return None
    a = attn[0].detach().float().cpu().numpy()  # (HW, HW)
    n_tok = a.shape[0]
    side = int(round(n_tok ** 0.5))
    if side * side != n_tok:
        return None
    # Mean incoming attention weight per token approximates global context saliency
    sal = a.mean(axis=0).reshape(side, side)
    h_out, w_out = target_size
    sal_up = cv2.resize(_norm01(sal), (w_out, h_out), interpolation=cv2.INTER_CUBIC)
    return _norm01(sal_up)


def render_xai_overlay(rgb: np.ndarray, cam_map: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Render distinct XAI colormap (VIRIDIS) so users visually separate it from segmentation mask."""
    u8 = np.clip(cam_map * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)
    cm_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    base = rgb.astype(np.float32)
    blended = base * (1.0 - alpha) + cm_rgb * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)
