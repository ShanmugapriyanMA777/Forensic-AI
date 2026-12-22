"""Confidence-Aware Segmentation Post-Processing & Region Extraction.

Converts raw pixel probability maps into:
  - Tri-map pixel classification: authentic (0), uncertain (1), manipulated (2)
  - Refined binary mask (morphological ops, min-area filter, boundary smoothing)
  - Connected-component bounding boxes & per-region forensic statistics
  - Colorized heatmap, overlay, and confidence visualizations
  - Anti-whole-image sanity guard (avoids naive full-frame alerts)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class RegionBox:
    id: int
    x: int
    y: int
    width: int
    height: int
    area_pixels: int
    area_percent: float
    mean_confidence: float
    max_confidence: float
    centroid: Tuple[float, float]

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "area_pixels": self.area_pixels,
            "area_percent": round(self.area_percent, 3),
            "mean_confidence": round(self.mean_confidence, 4),
            "max_confidence": round(self.max_confidence, 4),
            "centroid": [round(self.centroid[0], 1), round(self.centroid[1], 1)],
        }


def refine_probability_map(prob_map: np.ndarray, rgb_guide: np.ndarray | None = None) -> np.ndarray:
    """Edge-aware boundary refinement keeping manipulation contours crisp."""
    p = np.clip(prob_map.astype(np.float32), 0.0, 1.0)
    # Bilateral smoothing reduces speckle while preserving strong boundaries
    smoothed = cv2.bilateralFilter(p, d=7, sigmaColor=0.18, sigmaSpace=5.0)
    if rgb_guide is not None and rgb_guide.shape[:2] == p.shape[:2]:
        # Mildly attenuate noise spikes across completely flat authentic regions via edge blending
        gray = cv2.cvtColor(rgb_guide, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_strength = np.clip(np.sqrt(gx * gx + gy * gy) * 2.0, 0.0, 1.0)
        return np.clip(0.75 * smoothed + 0.25 * p * (0.6 + 0.4 * edge_strength), 0.0, 1.0)
    return np.clip(smoothed, 0.0, 1.0)


def build_trimap_and_mask(
    prob_map: np.ndarray,
    threshold: float = 0.5,
    uncertain_margin: float = 0.12,
    min_region_area_ratio: float = 0.001,
) -> Tuple[np.ndarray, np.ndarray, List[RegionBox]]:
    """Produce binary mask, tri-map (0=auth, 1=uncertain, 2=manip), and region boxes."""
    h, w = prob_map.shape[:2]
    total_px = float(h * w)
    p = np.clip(prob_map.astype(np.float32), 0.0, 1.0)

    low_t = max(0.05, threshold - uncertain_margin)
    high_t = min(0.95, threshold + uncertain_margin)

    # Raw binary mask
    raw_bin = (p >= threshold).astype(np.uint8)

    # Morphological opening (remove isolated speckles) + closing (fill tiny pinholes)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    clean = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, k_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)

    # Connected component filtering & bounding-box extraction
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
    min_area = max(16, int(total_px * min_region_area_ratio))

    final_mask = np.zeros((h, w), dtype=np.uint8)
    regions: List[RegionBox] = []
    region_id = 1
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp_mask = labels == lbl
        final_mask[comp_mask] = 1
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_probs = p[comp_mask]
        regions.append(
            RegionBox(
                id=region_id,
                x=x,
                y=y,
                width=bw,
                height=bh,
                area_pixels=area,
                area_percent=100.0 * area / total_px,
                mean_confidence=float(comp_probs.mean()),
                max_confidence=float(comp_probs.max()),
                centroid=(float(centroids[lbl][0]), float(centroids[lbl][1])),
            )
        )
        region_id += 1

    # Sort descending by area
    regions.sort(key=lambda r: r.area_pixels, reverse=True)
    for idx, r in enumerate(regions, start=1):
        r.id = idx

    # Tri-map: 0=authentic, 1=uncertain band, 2=manipulated
    trimap = np.zeros((h, w), dtype=np.uint8)
    trimap[(p >= low_t) & (p < high_t)] = 1
    trimap[final_mask == 1] = 2

    return final_mask, trimap, regions


def compute_confidence_map(prob_map: np.ndarray) -> np.ndarray:
    """Pixel-level prediction confidence: 2 * |p - 0.5| mapped to [0, 1].

    Values near 0 indicate maximum uncertainty (p ~ 0.5); near 1 indicate high
    confidence in either authentic or manipulated classification.
    """
    return np.clip(2.0 * np.abs(prob_map.astype(np.float32) - 0.5), 0.0, 1.0)


def render_heatmap_rgb(prob_map: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Render float probability map [0,1] into an RGB heatmap array."""
    u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, colormap)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_overlay_rgb(
    rgb: np.ndarray,
    prob_map: np.ndarray,
    binary_mask: np.ndarray,
    regions: List[RegionBox],
    alpha: float = 0.5,
) -> np.ndarray:
    """Compose manipulated-region overlay with contour edges and bounding boxes."""
    base = rgb.astype(np.float32)
    heat = render_heatmap_rgb(prob_map, colormap=cv2.COLORMAP_INFERNO).astype(np.float32)

    # Blend strongly on suspected regions, softly on uncertain halo
    weight = np.clip(prob_map, 0.0, 1.0)[:, :, None] * alpha
    overlay = base * (1.0 - weight) + heat * weight
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # Draw crisp cyan/amber contour around refined binary mask
    contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 88, 66), 2)

    for reg in regions[:12]:
        cv2.rectangle(
            overlay,
            (reg.x, reg.y),
            (reg.x + reg.width, reg.y + reg.height),
            (255, 196, 54),
            2,
        )
        label = f"R{reg.id} {reg.mean_confidence * 100:.0f}%"
        ty = max(16, reg.y - 6)
        cv2.putText(overlay, label, (reg.x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 196, 54), 1, cv2.LINE_AA)

    return overlay


def render_trimap_rgb(trimap: np.ndarray) -> np.ndarray:
    """Render 3-class tri-map: dark slate (authentic), amber (uncertain), crimson (manipulated)."""
    rgb = np.zeros((*trimap.shape, 3), dtype=np.uint8)
    rgb[trimap == 0] = (18, 22, 26)
    rgb[trimap == 1] = (214, 158, 46)
    rgb[trimap == 2] = (229, 72, 77)
    return rgb


def assess_whole_image_warning(mask_ratio: float, mean_prob: float, p95_prob: float) -> bool:
    """Flag potential over-segmentation (treating whole frame as manipulated without sharp contrast)."""
    return mask_ratio > 0.72 and (p95_prob - mean_prob) < 0.25
