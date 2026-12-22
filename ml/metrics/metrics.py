"""Comprehensive Forensic Segmentation & Classification Metrics.

Computes:
  - Dice Coefficient / F1 Score
  - Intersection over Union (IoU / Jaccard)
  - Precision, Recall, Pixel Accuracy
  - Boundary F1 Score (BF1) with pixel tolerance radius
  - Pixel-level AUROC (when both authentic and manipulated pixels exist)
  - Image-level Authenticity Accuracy, F1, AUROC
  - Expected Calibration Error (ECE)
  - Per-manipulation-category metric aggregation
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np


def _accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def _f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC computed in pure NumPy (zero sklearn DLL dependency)."""
    y = (np.asarray(y_true) > 0).astype(np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Only one class present in y_true.")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties (1-indexed)
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = ranks[y_sorted == 1].sum()
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _boundary_mask(binary: np.ndarray) -> np.ndarray:
    b = (binary > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    eroded = cv2.erode(b, kernel, iterations=1)
    return (b - eroded).astype(bool)


def compute_boundary_f1(pred_bin: np.ndarray, gt_bin: np.ndarray, tolerance: int = 2) -> float:
    """Compute Boundary F1 (BF1) score between binary prediction and GT mask."""
    p_b = _boundary_mask(pred_bin)
    g_b = _boundary_mask(gt_bin)
    if not p_b.any() and not g_b.any():
        return 1.0
    if not p_b.any() or not g_b.any():
        return 0.0

    # Dilate tolerance bands
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1))
    g_dil = cv2.dilate(g_b.astype(np.uint8), k).astype(bool)
    p_dil = cv2.dilate(p_b.astype(np.uint8), k).astype(bool)

    precision = float(np.logical_and(p_b, g_dil).sum()) / float(p_b.sum())
    recall = float(np.logical_and(g_b, p_dil).sum()) / float(g_b.sum())
    if precision + recall < 1e-8:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def compute_single_image_metrics(
    prob_map: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
    bf1_tolerance: int = 2,
) -> Dict[str, Optional[float]]:
    """Compute all pixel-level metrics for one image."""
    prob = np.clip(prob_map.astype(np.float32), 0.0, 1.0)
    pred = (prob >= threshold).astype(np.uint8)
    gt = (gt_mask > 0.5).astype(np.uint8)

    tp = float(np.logical_and(pred == 1, gt == 1).sum())
    fp = float(np.logical_and(pred == 1, gt == 0).sum())
    fn = float(np.logical_and(pred == 0, gt == 1).sum())
    tn = float(np.logical_and(pred == 0, gt == 0).sum())
    total = tp + fp + fn + tn

    pixel_acc = (tp + tn) / max(total, 1.0)
    is_gt_empty = gt.sum() == 0
    is_pred_empty = pred.sum() == 0

    if is_gt_empty and is_pred_empty:
        dice = 1.0
        iou = 1.0
        precision = 1.0
        recall = 1.0
    elif is_gt_empty and not is_pred_empty:
        dice = 0.0
        iou = 0.0
        precision = 0.0
        recall = 1.0
    else:
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)

    bf1 = compute_boundary_f1(pred, gt, tolerance=bf1_tolerance)

    px_auroc: Optional[float] = None
    if 0 < gt.sum() < gt.size:
        try:
            # Subsample evenly if huge for speed
            flat_gt = gt.reshape(-1)
            flat_p = prob.reshape(-1)
            if flat_gt.size > 65536:
                stride = flat_gt.size // 32768
                flat_gt = flat_gt[::stride]
                flat_p = flat_p[::stride]
            if len(np.unique(flat_gt)) == 2:
                px_auroc = float(_roc_auc_score(flat_gt, flat_p))
        except ValueError:
            px_auroc = None

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(dice),
        "pixel_acc": float(pixel_acc),
        "boundary_f1": float(bf1),
        "pixel_auroc": px_auroc,
        "gt_tampered": float(not is_gt_empty),
        "pred_ratio": float(pred.mean()),
        "gt_ratio": float(gt.mean()),
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error for binary image-level probabilities."""
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            idx = (probs >= lo) & (probs <= hi)
        else:
            idx = (probs >= lo) & (probs < hi)
        if not np.any(idx):
            continue
        conf = float(probs[idx].mean())
        acc = float((labels[idx] == (probs[idx] >= 0.5).astype(int)).mean())
        ece += (float(idx.sum()) / len(probs)) * abs(acc - conf)
    return float(ece)


def aggregate_metrics(
    per_image: Sequence[Dict[str, Optional[float]]],
    categories: Optional[Sequence[str]] = None,
    img_probs: Optional[Sequence[float]] = None,
    img_labels: Optional[Sequence[int]] = None,
) -> Dict:
    """Aggregate overall, forged-only, authentic-specificity, and per-category metrics."""
    if not per_image:
        return {}

    def _mean(vals: List[float]) -> Optional[float]:
        return round(float(np.mean(vals)), 4) if vals else None

    keys = ["dice", "iou", "precision", "recall", "f1", "pixel_acc", "boundary_f1"]
    overall = {k: _mean([float(m[k]) for m in per_image if m[k] is not None]) for k in keys}
    aurocs = [float(m["pixel_auroc"]) for m in per_image if m.get("pixel_auroc") is not None]
    overall["pixel_auroc"] = _mean(aurocs)
    overall["n_samples"] = len(per_image)

    # Forged-only localization accuracy (critical: avoids inflating Dice via empty-empty real pairs!)
    forged = [m for m in per_image if m["gt_tampered"] == 1.0]
    authentic = [m for m in per_image if m["gt_tampered"] == 0.0]
    forged_metrics = {k: _mean([float(m[k]) for m in forged if m[k] is not None]) for k in keys}
    forged_metrics["pixel_auroc"] = _mean(
        [float(m["pixel_auroc"]) for m in forged if m.get("pixel_auroc") is not None]
    )
    forged_metrics["n_samples"] = len(forged)

    # False positive rate on authentic images (pixel-level!)
    auth_fpr = _mean([float(m["pred_ratio"]) for m in authentic]) if authentic else None

    # Per-category breakdown
    per_category: Dict[str, Dict] = {}
    if categories is not None and len(categories) == len(per_image):
        buckets: Dict[str, List[Dict]] = defaultdict(list)
        for m, cat in zip(per_image, categories):
            buckets[cat].append(m)
        for cat, items in sorted(buckets.items()):
            entry = {k: _mean([float(x[k]) for x in items if x[k] is not None]) for k in keys}
            cat_auroc = [float(x["pixel_auroc"]) for x in items if x.get("pixel_auroc") is not None]
            entry["pixel_auroc"] = _mean(cat_auroc)
            entry["n_samples"] = len(items)
            per_category[cat] = entry

    image_level: Dict[str, Optional[float]] = {}
    if img_probs is not None and img_labels is not None and len(img_probs) > 0:
        p = np.asarray(img_probs, dtype=np.float32)
        y = np.asarray(img_labels, dtype=np.int64)
        preds = (p >= 0.5).astype(np.int64)
        image_level["accuracy"] = round(float(_accuracy_score(y, preds)), 4)
        image_level["f1"] = round(float(_f1_score(y, preds)), 4)
        image_level["ece"] = round(compute_ece(p, y), 4)
        if len(np.unique(y)) == 2:
            image_level["auroc"] = round(float(_roc_auc_score(y, p)), 4)
        else:
            image_level["auroc"] = None

    return {
        "overall": overall,
        "forged_only": forged_metrics,
        "authentic_pixel_fpr": auth_fpr,
        "authentic_n": len(authentic),
        "per_category": per_category,
        "image_level": image_level,
    }


def find_optimal_threshold(
    prob_maps: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    candidates: Optional[Sequence[float]] = None,
) -> tuple[float, Dict[float, float]]:
    """Sweep probability thresholds on validation split to maximize forged+overall F1."""
    if candidates is None:
        candidates = [round(x, 2) for x in np.linspace(0.20, 0.80, 13)]
    curve: Dict[float, float] = {}
    best_t = 0.5
    best_score = -1.0
    for t in candidates:
        scores = []
        for prob, gt in zip(prob_maps, gt_masks):
            m = compute_single_image_metrics(prob, gt, threshold=float(t))
            scores.append(float(m["dice"]))
        mean_dice = float(np.mean(scores)) if scores else 0.0
        curve[float(t)] = round(mean_dice, 4)
        if mean_dice > best_score:
            best_score = mean_dice
            best_t = float(t)
    return best_t, curve
