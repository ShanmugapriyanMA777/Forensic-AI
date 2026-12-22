"""Experimental Loss-Weight Tuning Sweep for AIML-FIS (Section 6).

Compares candidate (lambda_bce, lambda_dice, lambda_focal, lambda_boundary, lambda_tversky)
combinations empirically on the validation split and records measured results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.training.train import TrainConfig, train_model


CANDIDATES = [
    ("bce_only", dict(bce_weight=1.0, dice_weight=0.0, focal_weight=0.0, boundary_weight=0.0, tversky_weight=0.0)),
    ("bce_dice", dict(bce_weight=1.0, dice_weight=1.0, focal_weight=0.0, boundary_weight=0.0, tversky_weight=0.0)),
    ("bce_dice_focal_bnd", dict(bce_weight=1.0, dice_weight=1.0, focal_weight=0.5, boundary_weight=0.5, tversky_weight=0.0)),
    ("balanced_with_tversky", dict(bce_weight=1.0, dice_weight=1.0, focal_weight=0.5, boundary_weight=0.5, tversky_weight=0.25)),
    ("small_region_tversky_heavy", dict(bce_weight=0.7, dice_weight=0.8, focal_weight=0.6, boundary_weight=0.6, tversky_weight=0.6)),
]


def run_sweep(manifest: str, data_root: str, epochs: int = 3, max_train: int = 160, out_file: Path = Path("experiments/loss_tuning.json")) -> None:
    rows = []
    for name, kw in CANDIDATES:
        cfg = TrainConfig(
            arch="unet",
            backbone="resnet18",
            img_size=224,
            batch_size=8,
            epochs=epochs,
            manifest_csv=manifest,
            data_root=data_root,
            max_train_samples=max_train,
            max_val_samples=64,
            output_dir=f"experiments/loss_sweep/{name}",
            checkpoint_dir="experiments/loss_sweep_ckpts",
            **kw,
        )
        res = train_model(cfg)
        rows.append(
            {
                "config_name": name,
                "weights": kw,
                "val_dice": res["val_metrics"]["overall"]["dice"],
                "val_forged_dice": res["val_metrics"]["forged_only"]["dice"],
                "val_iou": res["val_metrics"]["overall"]["iou"],
                "val_bf1": res["val_metrics"]["overall"]["boundary_f1"],
                "optimal_threshold": res["optimal_threshold"],
            }
        )
    rows.sort(key=lambda r: (r["val_forged_dice"] or 0.0), reverse=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"results": rows, "best": rows[0]}, indent=2), encoding="utf-8")
    print(f"[LOSS SWEEP] Best configuration: {rows[0]['config_name']} -> forged_dice={rows[0]['val_forged_dice']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/processed/manifest.csv")
    p.add_argument("--data-root", default="data/processed")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-train", type=int, default=160)
    args = p.parse_args()
    run_sweep(args.manifest, args.data_root, epochs=args.epochs, max_train=args.max_train)
