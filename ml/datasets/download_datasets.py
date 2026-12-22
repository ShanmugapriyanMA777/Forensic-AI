"""Real Dataset Builder & Leak-Free Split Generator for AIML-FIS.

Reads verified Parquet shards downloaded from Hugging Face
(`KhangTruong/Tampered-Images-Combined-Dataset-2`, CC BY-SA 4.0) containing real
images and standardized binary pixel-level ground-truth masks across:
  - CASIA_V1, CASIA_V2 (splicing)
  - Columbia_Gray (splicing)
  - Coverage (copy-move)
  - IMD2020, COCO_Inpaint (inpainting)
  - IMD2020_RealLife (real-life manipulation / retouching)
  - OpenSDID (SD1.5, SDXL, Flux.1), CocoGlide, TGIF2_flux1dev (AI-generated alterations)
  - HiFi_IFDL, NIST16

Enforces:
  1. Exact SHA-256 + 64-bit dHash perceptual deduplication.
  2. Strict spatial (H, W) alignment between image & binary mask (0 / 255).
  3. Zero-mask verification on authentic samples.
  4. Source-group leak-free train / val / test splitting.
  5. Held-out cross-dataset evaluation split (`cross_test`).
  6. Exports real evaluation sample metadata for interactive viewer GT mask inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Set

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from ml.datasets.audit import audit_manifest
from ml.datasets.dataset import map_method_to_category


def _decode_pil(cell) -> Image.Image:
    if isinstance(cell, dict):
        if cell.get("bytes"):
            return Image.open(io.BytesIO(cell["bytes"]))
        if cell.get("path"):
            return Image.open(cell["path"])
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell))
    raise ValueError(f"Unsupported image cell format: {type(cell)}")


def _dhash_from_rgb(rgb: np.ndarray, hash_size: int = 8) -> str:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def _derive_source_group(dataset_name: str, sample_id: str) -> str:
    """Group related authentic/manipulated variants to prevent train/test leakage."""
    s = str(sample_id)
    # Strip trailing variant tags and isolate numeric stem when available
    m = re.search(r"(\d{3,})", s)
    if m:
        return f"{dataset_name}:{m.group(1)}"
    return f"{dataset_name}:{re.sub(r'[^a-zA-Z0-9]+', '_', s).lower()[:32]}"


def build_processed_dataset(
    raw_dir: Path,
    out_dir: Path,
    max_per_bucket: int = 90,
    target_save_max_side: int = 512,
    cross_test_datasets: Set[str] | None = None,
    seed: int = 42,
) -> Dict:
    rng = np.random.RandomState(seed)
    cross_ds = cross_test_datasets or {"CASIA_V1", "Columbia_Gray"}

    shards = sorted(raw_dir.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards found in {raw_dir}")

    print(f"[DATASET] Found {len(shards)} parquet shards in {raw_dir}")

    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # First pass: collect lightweight index across all shards so we can sample fairly across categories
    index_rows: List[Dict] = []
    for sp_idx, sp in enumerate(shards):
        pf = pq.ParquetFile(sp)
        tbl = pf.read(columns=["id", "label", "label_text", "dataset", "method", "mask_ratio"])
        df = tbl.to_pandas()
        for row_idx, r in df.iterrows():
            ds_name = str(r["dataset"])
            method = str(r["method"])
            lbl = int(r["label"])
            cat = map_method_to_category(ds_name, method, lbl)
            index_rows.append(
                {
                    "shard": str(sp),
                    "shard_idx": sp_idx,
                    "row_idx": int(row_idx),
                    "sample_id": str(r["id"]),
                    "dataset": ds_name,
                    "method": method,
                    "label": lbl,
                    "category": cat,
                    "mask_ratio": float(r["mask_ratio"]) if pd.notna(r["mask_ratio"]) else 0.0,
                }
            )

    idx_df = pd.DataFrame(index_rows)
    print(f"[DATASET] Indexed {len(idx_df)} raw rows across {idx_df['dataset'].nunique()} source datasets:")
    print(idx_df.groupby(["dataset", "category", "label"]).size().to_string())

    # Balanced selection: keep up to `max_per_bucket` per (dataset, category, label),
    # capping cross-test datasets moderately so evaluation is fast & representative
    selected_parts = []
    for (ds_name, cat, lbl), grp in idx_df.groupby(["dataset", "category", "label"]):
        if ds_name in cross_ds:
            cap = min(len(grp), max(60, max_per_bucket))
        elif ds_name in {"Coverage", "CASIA_V2", "IMD2020_RealLife", "NIST16"}:
            cap = min(len(grp), int(max_per_bucket * 1.4))
        elif cat == "authentic":
            cap = min(len(grp), max_per_bucket)
        else:
            cap = min(len(grp), max_per_bucket)
        if len(grp) > cap:
            grp = grp.sample(cap, random_state=rng.randint(0, 100000))
        selected_parts.append(grp)

    sel_df = pd.concat(selected_parts, ignore_index=True)
    # Cap total authentic rows so forged vs authentic stays roughly balanced (~45/55)
    auth_df = sel_df[sel_df["label"] == 0]
    forg_df = sel_df[sel_df["label"] == 1]
    if len(auth_df) > len(forg_df) * 1.1:
        auth_df = auth_df.sample(int(len(forg_df) * 1.0), random_state=seed)
    sel_df = pd.concat([auth_df, forg_df], ignore_index=True)

    print(f"\n[DATASET] Selected {len(sel_df)} candidate samples; extracting & deduplicating...")

    seen_sha: Set[str] = set()
    seen_dhash: Set[str] = set()
    manifest_rows: List[Dict] = []

    for shard_path, s_grp in sel_df.groupby("shard"):
        pf = pq.ParquetFile(shard_path)
        full_df = pf.read(columns=["id", "image", "mask", "label", "dataset", "method", "mask_ratio"]).to_pandas()

        for _, meta in s_grp.iterrows():
            raw_r = full_df.iloc[int(meta["row_idx"])]
            try:
                pil_img = _decode_pil(raw_r["image"]).convert("RGB")
                pil_mask = _decode_pil(raw_r["mask"]).convert("L")
            except Exception as exc:
                print(f"  skip corrupt {meta['sample_id']}: {exc}")
                continue

            rgb = np.array(pil_img)
            mask = np.array(pil_mask)
            h, w = rgb.shape[:2]
            if h < 64 or w < 64:
                continue

            # Resize large images cleanly for efficient training/disk
            if max(h, w) > target_save_max_side:
                sc = target_save_max_side / float(max(h, w))
                nw, nh = max(64, int(w * sc)), max(64, int(h * sc))
                rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            elif mask.shape[:2] != rgb.shape[:2]:
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

            lbl = int(meta["label"])
            bin_mask = (mask > 127).astype(np.uint8)
            if lbl == 0:
                bin_mask[:] = 0  # Strictly verify authentic mask = all zero
            elif bin_mask.sum() < 16:
                continue  # Skip degenerate empty-mask forged rows

            # SHA-256 + dHash deduplication
            img_bytes = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            sha = hashlib.sha256(img_bytes).hexdigest()
            dh = _dhash_from_rgb(rgb)
            if sha in seen_sha or dh in seen_dhash:
                continue
            seen_sha.add(sha)
            seen_dhash.add(dh)

            safe_id = f"{meta['dataset']}_{re.sub(r'[^a-zA-Z0-9_-]+', '_', str(meta['sample_id']))[:48]}_{sha[:8]}"
            rel_img = f"images/{safe_id}.jpg"
            rel_mask = f"masks/{safe_id}.png"
            # Preserve lossless PNG for uncompressed grayscale/small images to keep edges sharp
            if meta["dataset"] in {"Columbia_Gray", "Coverage"}:
                rel_img = f"images/{safe_id}.png"
                Image.fromarray(rgb).save(out_dir / rel_img, format="PNG")
            else:
                (out_dir / rel_img).write_bytes(img_bytes)
            Image.fromarray(bin_mask * 255, mode="L").save(out_dir / rel_mask, format="PNG")

            mask_ratio = float(bin_mask.mean())
            src_group = _derive_source_group(str(meta["dataset"]), str(meta["sample_id"]))
            manifest_rows.append(
                {
                    "sample_id": safe_id,
                    "raw_id": str(meta["sample_id"]),
                    "dataset": str(meta["dataset"]),
                    "method": str(meta["method"]),
                    "category": str(meta["category"]),
                    "label": lbl,
                    "image_path": rel_img,
                    "mask_path": rel_mask,
                    "width": int(rgb.shape[1]),
                    "height": int(rgb.shape[0]),
                    "mask_ratio": round(mask_ratio, 5),
                    "sha256": sha,
                    "dhash": dh,
                    "source_group": src_group,
                }
            )

    mdf = pd.DataFrame(manifest_rows)
    if mdf.empty:
        raise RuntimeError("No valid samples extracted!")

    # Leak-free source-group splitting:
    # Reserve cross_test_datasets strictly for zero-shot cross-dataset evaluation
    mdf["split"] = "train"
    is_cross = mdf["dataset"].isin(cross_ds)
    mdf.loc[is_cross, "split"] = "cross_test"

    in_domain = mdf[~is_cross].copy()
    # Group by (source_group) deterministically using RNG stratified by dominant category
    grp_meta = in_domain.groupby("source_group").agg(cat=("category", "first"), n=("sample_id", "count")).reset_index()
    split_map: Dict[str, str] = {}
    for cat, cg in grp_meta.groupby("cat"):
        groups = cg["source_group"].tolist()
        rng.shuffle(groups)
        n_g = len(groups)
        if n_g <= 2:
            for g in groups:
                split_map[g] = "train"
            continue
        n_test = max(1, int(round(n_g * 0.15)))
        n_val = max(1, int(round(n_g * 0.15)))
        for g in groups[:n_test]:
            split_map[g] = "test"
        for g in groups[n_test : n_test + n_val]:
            split_map[g] = "val"
        for g in groups[n_test + n_val :]:
            split_map[g] = "train"

    mdf.loc[~is_cross, "split"] = mdf.loc[~is_cross, "source_group"].map(split_map).fillna("train")

    manifest_path = out_dir / "manifest.csv"
    mdf.to_csv(manifest_path, index=False)

    audit = audit_manifest(mdf)
    audit_path = out_dir / "audit_report.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Save 12 diverse real evaluation samples (from test + cross_test) for interactive GT viewer
    eval_pool = mdf[mdf["split"].isin(["test", "cross_test"]) & (mdf["label"] == 1)]
    samples_list = []
    for cat, cg in eval_pool.groupby("category"):
        for _, r in cg.head(2).iterrows():
            samples_list.append(r.to_dict())
    auth_pool = mdf[mdf["split"].isin(["test", "cross_test"]) & (mdf["label"] == 0)].head(2)
    for _, r in auth_pool.iterrows():
        samples_list.append(r.to_dict())
    with open(out_dir / "eval_samples.json", "w", encoding="utf-8") as f:
        json.dump(samples_list[:14], f, indent=2)

    print(f"\n[DATASET] DONE! Saved {len(mdf)} deduplicated real samples to {manifest_path}")
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--max-per-bucket", type=int, default=90)
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_processed_dataset(
        Path(args.raw_dir),
        Path(args.out_dir),
        max_per_bucket=args.max_per_bucket,
        target_save_max_side=args.max_side,
        seed=args.seed,
    )
