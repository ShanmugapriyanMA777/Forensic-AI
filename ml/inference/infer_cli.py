"""Standalone CLI for running AIML-FIS forensic localization on local images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from ml.inference.infer import ForensicInferenceEngine


def main() -> None:
    p = argparse.ArgumentParser(description="Run AIML-FIS pixel-level manipulation localization")
    p.add_argument("image", help="Path to input image")
    p.add_argument("--checkpoint", default="checkpoints/aimlfis_hybrid_best.pt")
    p.add_argument("--out-dir", default="outputs/cli_analysis")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--no-tta", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = ForensicInferenceEngine(args.checkpoint)
    img = Image.open(args.image)
    res = engine.analyze(img, threshold=args.threshold, use_tta=not args.no_tta)

    Image.fromarray(res.original_rgb).save(out_dir / "original.png")
    Image.fromarray(res.binary_mask).save(out_dir / "mask.png")
    Image.fromarray(res.heatmap_rgb).save(out_dir / "heatmap.png")
    Image.fromarray(res.overlay_rgb).save(out_dir / "overlay.png")
    Image.fromarray(res.trimap_rgb).save(out_dir / "trimap.png")
    Image.fromarray(res.ela_rgb).save(out_dir / "ela.png")
    Image.fromarray(res.fft_rgb).save(out_dir / "fft.png")
    Image.fromarray(res.srm_rgb).save(out_dir / "srm.png")
    Image.fromarray(res.gradcam_overlay_rgb).save(out_dir / "gradcam_xai.png")

    summary = {
        "model_version": res.model_version,
        "authenticity_label": res.authenticity_label,
        "authenticity_confidence": res.authenticity_confidence,
        "manipulation_type": res.manipulation_type,
        "type_confidence": res.type_confidence,
        "manipulated_percent": res.manipulated_percent,
        "uncertain_percent": res.uncertain_percent,
        "threshold_used": res.threshold_used,
        "ood_flag": res.ood_flag,
        "regions": res.regions,
        "forensic_stats": res.forensic_stats,
        "inference_ms": res.inference_ms,
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
