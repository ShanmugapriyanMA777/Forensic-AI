"""Unified PyTorch Image Forensics Dataset with Manipulation-Aware Augmentation.

Converts all heterogeneous dataset labels into:
  - RGB float tensor normalized by ImageNet stats
  - Binary manipulation mask tensor (1, H, W) with values strictly in {0.0, 1.0}
  - Authenticity class index (0 = authentic, 1 = manipulated)
  - Manipulation category index aligned with MANIPULATION_CLASSES

Includes mask-aligned manipulation-aware augmentations:
  - Geometric: flip, 90°/small-angle rotation, random resized crop (mask uses NEAREST)
  - Photometric: color jitter, brightness/contrast
  - Forensic degradation: random JPEG compression, Gaussian noise, blur, rescale
  - Synthetic manipulation generation (training only, optional):
      * Controlled copy-move forgery (clones & optionally rotates/transforms region + aligned mask)
      * Controlled image splicing (transplants random region from donor image + aligned mask)
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from ml.models.hybrid_model import MANIPULATION_CLASSES

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CATEGORY_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(MANIPULATION_CLASSES)}


def map_method_to_category(dataset_name: str, method_name: str, label: int) -> str:
    """Map heterogeneous benchmark metadata onto unified AIML-FIS manipulation taxonomy."""
    if label == 0:
        return "authentic"
    ds = (dataset_name or "").lower()
    m = (method_name or "").lower()
    if "copymove" in m or "copy_move" in m or "coverage" in ds or "comofod" in ds:
        return "copy_move"
    if "splic" in m or "columbia" in ds or "casia" in ds:
        return "splicing"
    if "removal" in m:
        return "object_removal"
    if "inpaint" in m or "coco_inpaint" in ds:
        return "inpainting"
    if any(k in m for k in ("sd1", "sdxl", "flux", "glide", "brushnet", "stgan", "fashifter")) or "opensdid" in ds or "cocoglide" in ds or "tgif" in ds:
        return "ai_generated"
    if "reallife" in m or "reallife" in ds or "imd2020" in ds:
        return "retouching"
    return "unknown_other"


def _apply_jpeg_compression(rgb: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def _synthetic_copy_move(rgb: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a controlled copy-move forgery with exact aligned binary mask."""
    h, w = rgb.shape[:2]
    if h < 64 or w < 64:
        return rgb, mask
    out = rgb.copy()
    new_mask = mask.copy()

    pw = random.randint(max(24, w // 10), max(32, w // 4))
    ph = random.randint(max(24, h // 10), max(32, h // 4))
    sx = random.randint(0, w - pw)
    sy = random.randint(0, h - ph)
    dx = random.randint(0, w - pw)
    dy = random.randint(0, h - ph)
    if abs(dx - sx) < pw // 2 and abs(dy - sy) < ph // 2:
        dx = (sx + w // 3) % max(1, w - pw)

    patch = out[sy : sy + ph, sx : sx + pw].copy()
    if random.random() < 0.5:
        patch = np.fliplr(patch)

    # Elliptical/irregular alpha mask for realistic blending
    alpha = np.zeros((ph, pw), dtype=np.float32)
    cv2.ellipse(alpha, (pw // 2, ph // 2), (max(6, pw // 2 - 2), max(6, ph // 2 - 2)), random.randint(0, 180), 0, 360, 1.0, -1)
    if random.random() < 0.5:
        alpha_blur = cv2.GaussianBlur(alpha, (5, 5), 0)
    else:
        alpha_blur = alpha
    a3 = alpha_blur[:, :, None]
    out[dy : dy + ph, dx : dx + pw] = np.clip(
        out[dy : dy + ph, dx : dx + pw].astype(np.float32) * (1.0 - a3) + patch.astype(np.float32) * a3,
        0,
        255,
    ).astype(np.uint8)
    new_mask[dy : dy + ph, dx : dx + pw] = np.maximum(
        new_mask[dy : dy + ph, dx : dx + pw], (alpha > 0.5).astype(np.uint8)
    )
    return out, new_mask


def _synthetic_splice(rgb: np.ndarray, mask: np.ndarray, donor_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a controlled image splicing forgery from a donor image with exact aligned mask."""
    h, w = rgb.shape[:2]
    donor = cv2.resize(donor_rgb, (w, h), interpolation=cv2.INTER_AREA)
    out = rgb.copy()
    new_mask = mask.copy()

    pw = random.randint(max(24, w // 8), max(36, w // 3))
    ph = random.randint(max(24, h // 8), max(36, h // 3))
    sx = random.randint(0, w - pw)
    sy = random.randint(0, h - ph)
    dx = random.randint(0, w - pw)
    dy = random.randint(0, h - ph)
    patch = donor[sy : sy + ph, sx : sx + pw].copy()

    # Create random polygon for irregular splicing boundary
    pts = []
    n_pts = random.randint(5, 8)
    for i in range(n_pts):
        ang = 2.0 * np.pi * i / n_pts
        rx = (pw * 0.48) * random.uniform(0.65, 1.0)
        ry = (ph * 0.48) * random.uniform(0.65, 1.0)
        pts.append([int(pw / 2 + rx * np.cos(ang)), int(ph / 2 + ry * np.sin(ang))])
    poly_mask = np.zeros((ph, pw), dtype=np.float32)
    cv2.fillPoly(poly_mask, [np.array(pts, dtype=np.int32)], 1.0)
    a3 = cv2.GaussianBlur(poly_mask, (3, 3), 0)[:, :, None]

    out[dy : dy + ph, dx : dx + pw] = np.clip(
        out[dy : dy + ph, dx : dx + pw].astype(np.float32) * (1.0 - a3) + patch.astype(np.float32) * a3,
        0,
        255,
    ).astype(np.uint8)
    new_mask[dy : dy + ph, dx : dx + pw] = np.maximum(
        new_mask[dy : dy + ph, dx : dx + pw], (poly_mask > 0.5).astype(np.uint8)
    )
    return out, new_mask


def apply_degradation(rgb: np.ndarray, mode: str, param: float) -> np.ndarray:
    """Apply deterministic degradation for robustness evaluation."""
    if mode == "clean":
        return rgb
    if mode == "jpeg":
        return _apply_jpeg_compression(rgb, int(param))
    if mode == "double_jpeg":
        tmp = _apply_jpeg_compression(rgb, int(param))
        return _apply_jpeg_compression(tmp, max(30, int(param) - 15))
    if mode == "noise":
        noisy = rgb.astype(np.float32) + np.random.RandomState(42).normal(0, param, rgb.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if mode == "blur":
        k = int(param)
        if k % 2 == 0:
            k += 1
        return cv2.GaussianBlur(rgb, (k, k), 0)
    if mode == "resize":
        h, w = rgb.shape[:2]
        sh, sw = max(16, int(h * param)), max(16, int(w * param))
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if mode == "social_media":
        h, w = rgb.shape[:2]
        sh, sw = max(32, int(h * 0.75)), max(32, int(w * 0.75))
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        recomp = _apply_jpeg_compression(small, 65)
        up = cv2.resize(recomp, (w, h), interpolation=cv2.INTER_CUBIC)
        return cv2.addWeighted(up, 1.15, cv2.GaussianBlur(up, (3, 3), 0), -0.15, 0)
    if mode == "screenshot":
        # Downscale slight + subtle color banding + PNG->JPEG Q78
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (max(32, int(w * 0.85)), max(32, int(h * 0.85))), interpolation=cv2.INTER_AREA)
        quant = (small // 4) * 4
        up = cv2.resize(quant, (w, h), interpolation=cv2.INTER_LINEAR)
        return _apply_jpeg_compression(up, 78)
    return rgb


def preprocess_image_tensor(rgb: np.ndarray, img_size: int = 256) -> torch.Tensor:
    """Resize RGB uint8 image and normalize to float32 CHW tensor."""
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


class ForensicsDataset(Dataset):
    """Unified dataset loader reading processed CSV manifest with mask-aligned augs."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        root_dir: str | Path,
        img_size: int = 256,
        augment: bool = False,
        synthetic_aug_prob: float = 0.0,
        degradation: Optional[Tuple[str, float]] = None,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.augment = augment
        self.synthetic_aug_prob = synthetic_aug_prob
        self.degradation = degradation
        self._auth_indices = self.df.index[self.df["label"] == 0].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def _load_pair(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        row = self.df.iloc[idx]
        img_path = self.root_dir / str(row["image_path"])
        mask_path = self.root_dir / str(row["mask_path"])
        rgb = np.array(Image.open(img_path).convert("RGB"))
        mask_raw = np.array(Image.open(mask_path).convert("L"))
        if mask_raw.shape[:2] != rgb.shape[:2]:
            mask_raw = cv2.resize(mask_raw, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = (mask_raw > 127).astype(np.uint8)
        return rgb, mask

    def _augment_pair(self, rgb: np.ndarray, mask: np.ndarray, label: int, cat_idx: int) -> Tuple[np.ndarray, np.ndarray, int, int]:
        # Optional synthetic copy-move or splicing applied to authentic images during training
        if self.synthetic_aug_prob > 0 and label == 0 and random.random() < self.synthetic_aug_prob:
            if random.random() < 0.5 or not self._auth_indices:
                rgb, mask = _synthetic_copy_move(rgb, mask)
                if mask.sum() > 0:
                    label = 1
                    cat_idx = CATEGORY_TO_IDX["copy_move"]
            else:
                donor_idx = random.choice(self._auth_indices)
                donor_rgb, _ = self._load_pair(donor_idx)
                rgb, mask = _synthetic_splice(rgb, mask, donor_rgb)
                if mask.sum() > 0:
                    label = 1
                    cat_idx = CATEGORY_TO_IDX["splicing"]

        # Geometric transforms (strictly aligned!)
        if random.random() < 0.5:
            rgb = np.fliplr(rgb).copy()
            mask = np.fliplr(mask).copy()
        if random.random() < 0.25:
            rgb = np.flipud(rgb).copy()
            mask = np.flipud(mask).copy()
        if random.random() < 0.35:
            k = random.choice([1, 2, 3])
            rgb = np.rot90(rgb, k).copy()
            mask = np.rot90(mask, k).copy()

        # Random crop (keeps aspect, preserves mask alignment)
        if random.random() < 0.35:
            h, w = rgb.shape[:2]
            frac = random.uniform(0.75, 0.95)
            ch, cw = max(32, int(h * frac)), max(32, int(w * frac))
            y0 = random.randint(0, h - ch)
            x0 = random.randint(0, w - cw)
            rgb = rgb[y0 : y0 + ch, x0 : x0 + cw]
            mask = mask[y0 : y0 + ch, x0 : x0 + cw]
            if mask.sum() == 0 and label == 1:
                # Re-sync label if tampered patch cropped out completely
                label = 0
                cat_idx = CATEGORY_TO_IDX["authentic"]

        # Photometric / forensic-aware degradations
        if random.random() < 0.45:
            rgb = _apply_jpeg_compression(rgb, random.randint(55, 95))
        if random.random() < 0.25:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12, 12)
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if random.random() < 0.20:
            sigma = random.uniform(2.0, 9.0)
            rgb = np.clip(rgb.astype(np.float32) + np.random.normal(0, sigma, rgb.shape), 0, 255).astype(np.uint8)
        if random.random() < 0.15:
            rgb = cv2.GaussianBlur(rgb, (3, 3), 0)

        return rgb, mask, label, cat_idx

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        rgb, mask = self._load_pair(idx)
        label = int(row["label"])
        category = str(row["category"])
        cat_idx = CATEGORY_TO_IDX.get(category, CATEGORY_TO_IDX["unknown_other"])

        if self.augment:
            rgb, mask, label, cat_idx = self._augment_pair(rgb, mask, label, cat_idx)

        if self.degradation is not None:
            mode, param = self.degradation
            rgb = apply_degradation(rgb, mode, param)

        img_t = preprocess_image_tensor(rgb, img_size=self.img_size)
        mask_rs = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        mask_t = torch.from_numpy((mask_rs > 0).astype(np.float32)).unsqueeze(0)

        return {
            "image": img_t,
            "mask": mask_t,
            "auth_label": torch.tensor(label, dtype=torch.long),
            "type_label": torch.tensor(cat_idx, dtype=torch.long),
            "category": MANIPULATION_CLASSES[cat_idx],
            "dataset": str(row["dataset"]),
            "sample_id": str(row["sample_id"]),
        }
