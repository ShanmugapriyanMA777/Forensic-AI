"""Dataset Auditing, Deduplication & Leak-Free Split Validation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Set

import cv2
import numpy as np
import pandas as pd


def compute_dhash(img_path: Path, hash_size: int = 8) -> str:
    """Compute 64-bit perceptual difference hash (dHash) for near-duplicate detection."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return ""
    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_manifest(manifest_df: pd.DataFrame) -> Dict:
    """Run leak detection, class balance check, and mask validity audit on a manifest CSV."""
    report: Dict = {
        "total_samples": int(len(manifest_df)),
        "splits": {},
        "categories": {},
        "datasets": {},
        "leakage_checks": {},
    }
    if manifest_df.empty:
        return report

    report["splits"] = {str(k): int(v) for k, v in manifest_df["split"].value_counts().items()}
    report["categories"] = {str(k): int(v) for k, v in manifest_df["category"].value_counts().items()}
    report["datasets"] = {str(k): int(v) for k, v in manifest_df["dataset"].value_counts().items()}
    report["label_balance"] = {
        "authentic": int((manifest_df["label"] == 0).sum()),
        "manipulated": int((manifest_df["label"] == 1).sum()),
    }

    # Check source_group, sha256, and dhash overlap across splits
    splits = [s for s in ["train", "val", "test", "cross_test"] if s in set(manifest_df["split"])]
    for key in ["sha256", "dhash", "source_group"]:
        if key not in manifest_df.columns:
            continue
        overlaps: Dict[str, int] = {}
        sets: Dict[str, Set[str]] = {
            s: set(manifest_df.loc[manifest_df["split"] == s, key].dropna().astype(str)) - {""}
            for s in splits
        }
        for i, s1 in enumerate(splits):
            for s2 in splits[i + 1 :]:
                inter = len(sets[s1] & sets[s2])
                if inter > 0:
                    overlaps[f"{s1}<->{s2}"] = inter
        report["leakage_checks"][key] = {
            "passed": len(overlaps) == 0,
            "overlaps": overlaps,
        }

    # Mask ratio statistics for tampered samples
    tampered = manifest_df[manifest_df["label"] == 1]
    if not tampered.empty and "mask_ratio" in tampered.columns:
        mr = tampered["mask_ratio"].astype(float)
        report["mask_ratio_stats"] = {
            "min": round(float(mr.min()), 4),
            "median": round(float(mr.median()), 4),
            "mean": round(float(mr.mean()), 4),
            "max": round(float(mr.max()), 4),
        }

    return report
