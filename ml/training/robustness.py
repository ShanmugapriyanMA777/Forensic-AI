"""Real Model Robustness & Degradation Evaluation Suite.

Evaluates a trained checkpoint across realistic degradations:
  - Clean baseline
  - JPEG compression (Q90, Q70, Q50, Q30)
  - Double JPEG compression
  - Gaussian noise (sigma = 5, 10, 18)
  - Gaussian blur (kernel = 3, 5)
  - Image rescaling (0.75x, 0.5x)
  - Social-media pipeline (resize + Q65 + sharpen)
  - Screenshot re-quantization
Outputs honest measured degradation curves to `experiments/robustness.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from ml.datasets.dataset import ForensicsDataset
from ml.models.hybrid_model import create_model
from ml.training.train import evaluate_loader


CONDITIONS: List[Tuple[str, str, float]] = [
    ("Clean Baseline", "clean", 0.0),
    ("JPEG Q90", "jpeg", 90.0),
    ("JPEG Q70", "jpeg", 70.0),
    ("JPEG Q50", "jpeg", 50.0),
    ("JPEG Q30", "jpeg", 30.0),
    ("Double JPEG Q85->70", "double_jpeg", 85.0),
    ("Gaussian Noise s=6", "noise", 6.0),
    ("Gaussian Noise s=12", "noise", 12.0),
    ("Gaussian Blur k=3", "blur", 3.0),
    ("Gaussian Blur k=5", "blur", 5.0),
    ("Resize 0.75x", "resize", 0.75),
    ("Resize 0.50x", "resize", 0.50),
    ("Social Media Sim", "social_media", 0.0),
    ("Screenshot Re-quant", "screenshot", 0.0),
]


def run_robustness_eval(
    checkpoint_path: Path,
    manifest_csv: Path,
    data_root: Path,
    out_file: Path,
    max_samples: int = 80,
    batch_size: int = 8,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = create_model(ckpt["arch"], backbone_name=ckpt["backbone"], pretrained=False, img_size=ckpt["img_size"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    thresh = float(ckpt.get("optimal_threshold", 0.5))
    img_size = int(ckpt.get("img_size", 224))

    df = pd.read_csv(manifest_csv)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    if len(test_df) > max_samples:
        test_df = test_df.sample(max_samples, random_state=42).reset_index(drop=True)

    results = []
    baseline_dice = None
    print(f"[ROBUSTNESS] Evaluating {ckpt['arch']} on {len(test_df)} test images across {len(CONDITIONS)} conditions...")
    for label, mode, param in CONDITIONS:
        ds = ForensicsDataset(test_df, data_root, img_size=img_size, augment=False, degradation=(mode, param))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        m = evaluate_loader(model, loader, device, threshold=thresh)
        overall_dice = float(m["overall"]["dice"] or 0.0)
        forged_dice = float(m["forged_only"]["dice"] or 0.0)
        if baseline_dice is None:
            baseline_dice = overall_dice
        drop = round(overall_dice - baseline_dice, 4)
        rec = {
            "condition": label,
            "mode": mode,
            "param": param,
            "dice": round(overall_dice, 4),
            "forged_dice": round(forged_dice, 4),
            "iou": m["overall"]["iou"],
            "boundary_f1": m["overall"]["boundary_f1"],
            "pixel_auroc": m["overall"]["pixel_auroc"],
            "delta_dice_vs_clean": drop,
        }
        results.append(rec)
        print(f"  {label:<22} | dice={overall_dice:.4f} (d={drop:+.4f}) | forged={forged_dice:.4f} | iou={rec['iou']}")

    payload = {
        "model": f"{ckpt['arch']}-{ckpt['backbone']}",
        "threshold": thresh,
        "n_test_samples": len(test_df),
        "conditions": results,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/aimlfis_hybrid_best.pt")
    p.add_argument("--manifest", default="data/processed/manifest.csv")
    p.add_argument("--data-root", default="data/processed")
    p.add_argument("--out", default="experiments/robustness.json")
    p.add_argument("--max-samples", type=int, default=80)
    args = p.parse_args()
    run_robustness_eval(Path(args.checkpoint), Path(args.manifest), Path(args.data_root), Path(args.out), args.max_samples)
