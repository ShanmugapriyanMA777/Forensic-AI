"""Forensic Analysis Service wrapping the real PyTorch Inference Engine."""

from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.models import AnalysisRecord, AuditLog
from ml.inference.infer import ForensicInferenceEngine, compute_sha256_bytes

logger = logging.getLogger("aiml_fis.analyzer")


class ModelManager:
    """Thread-safe singleton managing active PyTorch checkpoint."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.engine: Optional[ForensicInferenceEngine] = None
        self.active_path: Optional[Path] = None
        self.load_error: Optional[str] = None

    def ensure_loaded(self) -> ForensicInferenceEngine:
        with self._lock:
            if self.engine is not None:
                return self.engine
            candidate = self._resolve_default_checkpoint()
            if candidate is None:
                self.load_error = (
                    f"No trained checkpoint found in {settings.CHECKPOINT_DIR}. "
                    "Train the model via `python -m ml.training.experiments`."
                )
                raise RuntimeError(self.load_error)
            return self._load_locked(candidate)

    def _resolve_default_checkpoint(self) -> Optional[Path]:
        if settings.ACTIVE_MODEL_PATH.exists():
            return settings.ACTIVE_MODEL_PATH
        if settings.CHECKPOINT_DIR.exists():
            # Prefer hybrid best checkpoint
            hyb = settings.CHECKPOINT_DIR / "aimlfis_hybrid_best.pt"
            if hyb.exists():
                return hyb
            pts = sorted(settings.CHECKPOINT_DIR.glob("*_best.pt"))
            if pts:
                return pts[0]
        return None

    def _load_locked(self, ckpt_path: Path) -> ForensicInferenceEngine:
        logger.info("Loading AIML-FIS checkpoint: %s", ckpt_path)
        eng = ForensicInferenceEngine(ckpt_path)
        self.engine = eng
        self.active_path = ckpt_path
        self.load_error = None
        return eng

    def switch_checkpoint(self, ckpt_path: Path) -> Dict:
        with self._lock:
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            eng = self._load_locked(ckpt_path)
            return {
                "arch": eng.arch,
                "backbone": eng.backbone,
                "version": eng.version,
                "device": str(eng.device),
                "path": str(ckpt_path),
                "optimal_threshold": eng.optimal_threshold,
            }

    def list_checkpoints(self) -> List[Dict]:
        items: List[Dict] = []
        if not settings.CHECKPOINT_DIR.exists():
            return items
        for p in sorted(settings.CHECKPOINT_DIR.glob("*.pt")):
            stat = p.stat()
            items.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "size_mb": round(stat.st_size / 1e6, 2),
                    "active": self.active_path is not None and p.resolve() == self.active_path.resolve(),
                }
            )
        return items

    def get_status(self) -> Dict:
        if self.engine is None:
            return {
                "loaded": False,
                "error": self.load_error,
                "active_path": str(settings.ACTIVE_MODEL_PATH),
            }
        return {
            "loaded": True,
            "arch": self.engine.arch,
            "backbone": self.engine.backbone,
            "version": self.engine.version,
            "device": str(self.engine.device),
            "img_size": self.engine.img_size,
            "optimal_threshold": round(self.engine.optimal_threshold, 3),
            "ckpt_sha256": self.engine.ckpt_sha256,
            "active_path": str(self.active_path),
        }


model_manager = ModelManager()


def _save_rgb_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path, format="PNG")


def _save_gray_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format="PNG")


def run_and_persist_analysis(
    db: Session,
    pil_img: Image.Image,
    raw_bytes: bytes,
    filename: str,
    image_format: str,
    user_id: Optional[int] = None,
    batch_id: Optional[str] = None,
    threshold: Optional[float] = None,
    use_tta: bool = True,
    gt_mask_path: Optional[Path] = None,
    eval_dataset: Optional[str] = None,
    eval_gt_category: Optional[str] = None,
    actor_email: Optional[str] = None,
) -> AnalysisRecord:
    """Execute full forensic inference pipeline and persist artifacts + DB record."""
    engine = model_manager.ensure_loaded()
    result = engine.analyze(pil_img, threshold=threshold, use_tta=use_tta, compute_xai=True)

    analysis_id = uuid.uuid4().hex[:16]
    rel_dir = f"analyses/{analysis_id}"
    abs_dir = settings.STORAGE_DIR / rel_dir
    abs_dir.mkdir(parents=True, exist_ok=True)

    _save_rgb_png(result.original_rgb, abs_dir / "original.png")
    _save_gray_png(result.binary_mask, abs_dir / "mask.png")
    # Lossless 8-bit grayscale probability map enables exact live threshold & pixel readout in viewer
    prob_u8 = np.clip(np.round(result.prob_map * 255.0), 0, 255).astype(np.uint8)
    _save_gray_png(prob_u8, abs_dir / "prob.png")
    conf_u8 = np.clip(np.round(result.confidence_map * 255.0), 0, 255).astype(np.uint8)
    _save_gray_png(conf_u8, abs_dir / "confidence.png")

    _save_rgb_png(result.heatmap_rgb, abs_dir / "heatmap.png")
    _save_rgb_png(result.overlay_rgb, abs_dir / "overlay.png")
    _save_rgb_png(result.trimap_rgb, abs_dir / "trimap.png")
    _save_rgb_png(result.ela_rgb, abs_dir / "ela.png")
    _save_rgb_png(result.fft_rgb, abs_dir / "fft.png")
    _save_rgb_png(result.srm_rgb, abs_dir / "srm.png")
    _save_rgb_png(result.noise_rgb, abs_dir / "noise.png")
    _save_rgb_png(result.dct_rgb, abs_dir / "dct.png")
    _save_rgb_png(result.cfa_rgb, abs_dir / "cfa.png")
    _save_rgb_png(result.gradcam_overlay_rgb, abs_dir / "gradcam.png")

    if result.attention_map is not None:
        att_u8 = np.clip(result.attention_map * 255.0, 0, 255).astype(np.uint8)
        att_rgb = cv2.cvtColor(cv2.applyColorMap(att_u8, cv2.COLORMAP_CIVIDIS), cv2.COLOR_BGR2RGB)
        _save_rgb_png(att_rgb, abs_dir / "attention.png")

    has_gt = False
    if gt_mask_path is not None and gt_mask_path.exists():
        gt = np.array(Image.open(gt_mask_path).convert("L"))
        wh, ww = result.original_rgb.shape[:2]
        if gt.shape[:2] != (wh, ww):
            gt = cv2.resize(gt, (ww, wh), interpolation=cv2.INTER_NEAREST)
        _save_gray_png((gt > 127).astype(np.uint8) * 255, abs_dir / "ground_truth.png")
        has_gt = True

    rec = AnalysisRecord(
        id=analysis_id,
        user_id=user_id,
        batch_id=batch_id,
        filename=Path(filename).name[:255],
        file_sha256=compute_sha256_bytes(raw_bytes),
        file_size_bytes=len(raw_bytes),
        image_format=image_format,
        original_width=result.metadata["original_width"],
        original_height=result.metadata["original_height"],
        analysis_width=result.metadata["analysis_width"],
        analysis_height=result.metadata["analysis_height"],
        model_arch=result.model_arch,
        model_backbone=result.model_backbone,
        model_version=result.model_version,
        device=result.device,
        inference_ms=result.inference_ms,
        authenticity_label=result.authenticity_label,
        authenticity_confidence=result.authenticity_confidence,
        manipulation_type=result.manipulation_type,
        type_confidence=result.type_confidence,
        type_probabilities=result.type_probabilities,
        manipulated_percent=result.manipulated_percent,
        uncertain_percent=result.uncertain_percent,
        authentic_percent=result.authentic_percent,
        threshold_used=result.threshold_used,
        ood_flag=result.ood_flag,
        ood_energy_score=result.ood_energy_score,
        whole_image_warning=result.whole_image_warning,
        regions=result.regions,
        forensic_stats=result.forensic_stats,
        metadata_json=result.metadata,
        exif_summary=result.exif_summary,
        is_eval_sample=has_gt,
        eval_dataset=eval_dataset,
        eval_ground_truth_category=eval_gt_category,
        has_gt_mask=has_gt,
        storage_rel_dir=rel_dir,
    )
    db.add(rec)
    db.add(
        AuditLog(
            actor_email=actor_email or "anonymous",
            action="analysis.created",
            resource=analysis_id,
            detail=f"{rec.filename} -> {rec.authenticity_label} ({rec.manipulated_percent:.2f}% manip) via {rec.model_version}",
        )
    )
    db.commit()
    db.refresh(rec)
    return rec


def serialize_analysis(rec: AnalysisRecord) -> Dict:
    base = f"/api/analysis/{rec.id}/mask"
    layers = {
        "original": f"{base}?layer=original",
        "mask": f"{base}?layer=mask",
        "prob": f"{base}?layer=prob",
        "heatmap": f"{base}?layer=heatmap",
        "overlay": f"{base}?layer=overlay",
        "trimap": f"{base}?layer=trimap",
        "confidence": f"{base}?layer=confidence",
        "ela": f"{base}?layer=ela",
        "fft": f"{base}?layer=fft",
        "srm": f"{base}?layer=srm",
        "noise": f"{base}?layer=noise",
        "dct": f"{base}?layer=dct",
        "cfa": f"{base}?layer=cfa",
        "gradcam": f"{base}?layer=gradcam",
    }
    att_file = settings.STORAGE_DIR / rec.storage_rel_dir / "attention.png"
    if att_file.exists():
        layers["attention"] = f"{base}?layer=attention"
    if rec.has_gt_mask:
        layers["ground_truth"] = f"{base}?layer=ground_truth"

    return {
        "id": rec.id,
        "batch_id": rec.batch_id,
        "filename": rec.filename,
        "file_sha256": rec.file_sha256,
        "file_size_bytes": rec.file_size_bytes,
        "image_format": rec.image_format,
        "dimensions": {
            "original_width": rec.original_width,
            "original_height": rec.original_height,
            "analysis_width": rec.analysis_width,
            "analysis_height": rec.analysis_height,
        },
        "model": {
            "arch": rec.model_arch,
            "backbone": rec.model_backbone,
            "version": rec.model_version,
            "device": rec.device,
            "inference_ms": rec.inference_ms,
        },
        "prediction": {
            "authenticity_label": rec.authenticity_label,
            "authenticity_confidence": rec.authenticity_confidence,
            "manipulation_type": rec.manipulation_type,
            "type_confidence": rec.type_confidence,
            "type_probabilities": rec.type_probabilities or {},
            "manipulated_percent": rec.manipulated_percent,
            "uncertain_percent": rec.uncertain_percent,
            "authentic_percent": rec.authentic_percent,
            "threshold_used": rec.threshold_used,
            "ood_flag": rec.ood_flag,
            "ood_energy_score": rec.ood_energy_score,
            "whole_image_warning": rec.whole_image_warning,
        },
        "regions": rec.regions or [],
        "forensic_stats": rec.forensic_stats or {},
        "metadata": rec.metadata_json or {},
        "exif_summary": rec.exif_summary or {},
        "is_eval_sample": rec.is_eval_sample,
        "eval_dataset": rec.eval_dataset,
        "eval_ground_truth_category": rec.eval_ground_truth_category,
        "has_gt_mask": rec.has_gt_mask,
        "layers": layers,
        "report_url": f"/api/analysis/{rec.id}/report",
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
    }
