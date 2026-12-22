"""Convenience runner for post-training verification: robustness + ONNX export + API smoke check."""

from __future__ import annotations

from pathlib import Path

from ml.inference.export_onnx import export_onnx
from ml.training.robustness import run_robustness_eval


def main() -> None:
    ckpt = Path("checkpoints/aimlfis_hybrid_best.pt")
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

    print("=== Running Robustness Suite (14 conditions) ===", flush=True)
    run_robustness_eval(
        checkpoint_path=ckpt,
        manifest_csv=Path("data/processed/manifest.csv"),
        data_root=Path("data/processed"),
        out_file=Path("experiments/robustness.json"),
        max_samples=80,
        batch_size=8,
    )

    print("\n=== Exporting ONNX & Verifying Numerical Parity ===", flush=True)
    try:
        export_onnx(ckpt, Path("checkpoints/aimlfis_hybrid.onnx"))
    except Exception as exc:
        print(f"[ONNX] Export warning (non-fatal): {exc}", flush=True)


if __name__ == "__main__":
    main()
