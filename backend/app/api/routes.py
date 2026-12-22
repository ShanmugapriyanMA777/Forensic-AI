"""FastAPI REST Routes for AIML-FIS."""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.security import (
    create_access_token,
    get_optional_user,
    hash_password,
    rate_limiter,
    require_admin,
    require_user,
    validate_and_load_image,
    verify_password,
)
from backend.app.db.models import AnalysisRecord, AuditLog, BatchJob, User
from backend.app.db.session import SessionLocal, get_db
from backend.app.services.analyzer import model_manager, run_and_persist_analysis, serialize_analysis
from backend.app.services.report_pdf import generate_forensic_pdf

router = APIRouter(prefix="/api")

VALID_LAYERS = {
    "original": "original.png",
    "mask": "mask.png",
    "prob": "prob.png",
    "heatmap": "heatmap.png",
    "overlay": "overlay.png",
    "trimap": "trimap.png",
    "confidence": "confidence.png",
    "ela": "ela.png",
    "fft": "fft.png",
    "srm": "srm.png",
    "noise": "noise.png",
    "dct": "dct.png",
    "cfa": "cfa.png",
    "gradcam": "gradcam.png",
    "attention": "attention.png",
    "ground_truth": "ground_truth.png",
}


# ---------------------------------------------------------------------------
# Health & Model Info
# ---------------------------------------------------------------------------

@router.get("/health")
def health(db: Session = Depends(get_db)):
    db_ok = True
    try:
        db.query(AnalysisRecord).limit(1).all()
    except Exception:
        db_ok = False
    model_status = model_manager.get_status()
    return {
        "status": "ok" if db_ok else "degraded",
        "version": settings.VERSION,
        "database_connected": db_ok,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "model": model_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/model/version")
def model_version():
    status = model_manager.get_status()
    if not status.get("loaded"):
        try:
            model_manager.ensure_loaded()
            status = model_manager.get_status()
        except Exception as exc:
            return {"loaded": False, "error": str(exc)}
    return status


@router.get("/model/metrics")
def model_metrics():
    """Serve strictly REAL measured experiment outputs from disk (never fabricated)."""
    bench_path = settings.EXPERIMENTS_DIR / "benchmark_summary.json"
    robust_path = settings.EXPERIMENTS_DIR / "robustness.json"
    payload: Dict = {
        "available": bench_path.exists(),
        "benchmark": None,
        "robustness": None,
    }
    if bench_path.exists():
        payload["benchmark"] = json.loads(bench_path.read_text(encoding="utf-8"))
    if robust_path.exists():
        payload["robustness"] = json.loads(robust_path.read_text(encoding="utf-8"))
    return payload


@router.get("/qualitative/{filename}")
def qualitative_image(filename: str):
    safe = Path(filename).name
    p = settings.EXPERIMENTS_DIR / "qualitative" / safe
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="Qualitative panel not found.")
    return FileResponse(str(p), media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Forensic Analysis Endpoints
# ---------------------------------------------------------------------------

@router.post("/analyze")
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(default=None),
    use_tta: bool = Form(default=True),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    rate_limiter.check(request)
    if threshold is not None and not (0.05 <= threshold <= 0.95):
        raise HTTPException(status_code=400, detail="threshold must be between 0.05 and 0.95.")

    raw = await file.read()
    pil_img, fmt = validate_and_load_image(file.filename or "upload.png", raw)

    try:
        rec = run_and_persist_analysis(
            db=db,
            pil_img=pil_img,
            raw_bytes=raw,
            filename=file.filename or "upload.png",
            image_format=fmt,
            user_id=user.id if user else None,
            threshold=threshold,
            use_tta=use_tta,
            actor_email=user.email if user else None,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return serialize_analysis(rec)


def _process_batch_worker(batch_id: str, items: List[tuple[str, bytes, str]], user_id: Optional[int], actor_email: Optional[str], threshold: Optional[float]) -> None:
    db = SessionLocal()
    try:
        job = db.query(BatchJob).filter(BatchJob.id == batch_id).first()
        if not job:
            return
        job.status = "processing"
        db.commit()
        ids: List[str] = []
        errs: List[Dict] = []
        for fname, raw, fmt in items:
            try:
                pil_img, valid_fmt = validate_and_load_image(fname, raw)
                rec = run_and_persist_analysis(
                    db=db,
                    pil_img=pil_img,
                    raw_bytes=raw,
                    filename=fname,
                    image_format=valid_fmt or fmt,
                    user_id=user_id,
                    batch_id=batch_id,
                    threshold=threshold,
                    use_tta=False,
                    actor_email=actor_email,
                )
                ids.append(rec.id)
                job.completed_files += 1
            except Exception as exc:
                job.failed_files += 1
                errs.append({"filename": fname, "error": str(exc)})
            job.analysis_ids = ids
            job.errors = errs
            db.commit()
        job.status = "completed"
        job.finished_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()


@router.post("/analyze/batch")
async def analyze_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    threshold: Optional[float] = Form(default=None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    rate_limiter.check(request)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > 12:
        raise HTTPException(status_code=400, detail="Batch limit is 12 images per request.")

    items: List[tuple[str, bytes, str]] = []
    for f in files:
        raw = await f.read()
        items.append((f.filename or "upload.png", raw, ""))

    batch_id = uuid.uuid4().hex[:14]
    job = BatchJob(
        id=batch_id,
        user_id=user.id if user else None,
        status="queued",
        total_files=len(items),
        completed_files=0,
        failed_files=0,
        analysis_ids=[],
        errors=[],
    )
    db.add(job)
    db.commit()

    t = threading.Thread(
        target=_process_batch_worker,
        args=(batch_id, items, user.id if user else None, user.email if user else None, threshold),
        daemon=True,
    )
    t.start()

    return {"batch_id": batch_id, "status": "queued", "total_files": len(items)}


@router.get("/batch/{batch_id}")
def get_batch_status(batch_id: str, db: Session = Depends(get_db)):
    job = db.query(BatchJob).filter(BatchJob.id == batch_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    return {
        "batch_id": job.id,
        "status": job.status,
        "total_files": job.total_files,
        "completed_files": job.completed_files,
        "failed_files": job.failed_files,
        "analysis_ids": job.analysis_ids or [],
        "errors": job.errors or [],
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


@router.get("/analyses")
def list_analyses(
    search: Optional[str] = Query(default=None),
    authenticity: Optional[str] = Query(default=None),
    manipulation_type: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    q = db.query(AnalysisRecord)
    if search:
        q = q.filter(AnalysisRecord.filename.ilike(f"%{search}%"))
    if authenticity and authenticity != "all":
        q = q.filter(AnalysisRecord.authenticity_label == authenticity)
    if manipulation_type and manipulation_type != "all":
        q = q.filter(AnalysisRecord.manipulation_type == manipulation_type)
    total = q.count()
    rows = q.order_by(AnalysisRecord.created_at.desc()).offset(offset).limit(limit).all()
    return {"total": total, "items": [serialize_analysis(r) for r in rows]}


@router.get("/analysis/{analysis_id}")
def get_analysis(analysis_id: str, db: Session = Depends(get_db)):
    rec = db.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return serialize_analysis(rec)


@router.get("/analysis/{analysis_id}/mask")
def get_analysis_layer(
    analysis_id: str,
    layer: str = Query(default="mask"),
    db: Session = Depends(get_db),
):
    rec = db.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    fname = VALID_LAYERS.get(layer)
    if not fname:
        raise HTTPException(status_code=400, detail=f"Invalid layer '{layer}'. Valid: {sorted(VALID_LAYERS)}")
    fpath = settings.STORAGE_DIR / rec.storage_rel_dir / fname
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Layer '{layer}' unavailable for this analysis.")
    return FileResponse(str(fpath), media_type="image/png")


@router.get("/analysis/{analysis_id}/report")
def get_analysis_report(analysis_id: str, db: Session = Depends(get_db)):
    rec = db.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    pdf_bytes = generate_forensic_pdf(rec)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="AIML-FIS-Report-{rec.id}.pdf"'},
    )


@router.delete("/analysis/{analysis_id}")
def delete_analysis(analysis_id: str, db: Session = Depends(get_db), user: Optional[User] = Depends(get_optional_user)):
    rec = db.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    abs_dir = settings.STORAGE_DIR / rec.storage_rel_dir
    if abs_dir.exists():
        shutil.rmtree(abs_dir, ignore_errors=True)
    db.delete(rec)
    db.add(AuditLog(actor_email=user.email if user else "anonymous", action="analysis.deleted", resource=analysis_id))
    db.commit()
    return {"deleted": True, "id": analysis_id}


# ---------------------------------------------------------------------------
# Held-Out Evaluation Samples (with real Ground-Truth masks) & Dataset Info
# ---------------------------------------------------------------------------

@router.get("/samples")
def list_eval_samples():
    p = settings.DATA_PROCESSED_DIR / "eval_samples.json"
    if not p.exists():
        return {"items": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    for row in data:
        row["image_url"] = f"/api/samples/{row['sample_id']}/image"
        row["gt_mask_url"] = f"/api/samples/{row['sample_id']}/mask"
    return {"items": data}


def _find_sample(sample_id: str) -> Dict:
    p = settings.DATA_PROCESSED_DIR / "eval_samples.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="No evaluation samples indexed.")
    for row in json.loads(p.read_text(encoding="utf-8")):
        if row["sample_id"] == sample_id:
            return row
    raise HTTPException(status_code=404, detail="Sample not found.")


@router.get("/samples/{sample_id}/image")
def get_sample_image(sample_id: str):
    row = _find_sample(sample_id)
    fpath = settings.DATA_PROCESSED_DIR / row["image_path"]
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Sample image missing.")
    return FileResponse(str(fpath))


@router.get("/samples/{sample_id}/mask")
def get_sample_mask(sample_id: str):
    row = _find_sample(sample_id)
    fpath = settings.DATA_PROCESSED_DIR / row["mask_path"]
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Sample mask missing.")
    return FileResponse(str(fpath), media_type="image/png")


@router.post("/samples/{sample_id}/analyze")
def analyze_eval_sample(
    sample_id: str,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    """Run REAL live PyTorch inference on a held-out evaluation image (preserving its real GT mask for evaluation!)."""
    row = _find_sample(sample_id)
    img_path = settings.DATA_PROCESSED_DIR / row["image_path"]
    gt_path = settings.DATA_PROCESSED_DIR / row["mask_path"]
    raw = img_path.read_bytes()
    pil_img, fmt = validate_and_load_image(img_path.name, raw)
    rec = run_and_persist_analysis(
        db=db,
        pil_img=pil_img,
        raw_bytes=raw,
        filename=img_path.name,
        image_format=fmt,
        user_id=user.id if user else None,
        use_tta=True,
        gt_mask_path=gt_path,
        eval_dataset=row.get("dataset"),
        eval_gt_category=row.get("category"),
        actor_email=user.email if user else None,
    )
    return serialize_analysis(rec)


@router.get("/datasets/info")
def datasets_info():
    audit_path = settings.DATA_PROCESSED_DIR / "audit_report.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    catalog = [
        {"name": "CASIA v1.0", "source": "github.com/namtpham/casia1groundtruth", "availability": "Community mirror", "license": "Academic non-commercial", "masks": "Yes (mirror binary)", "categories": "Splicing, copy-move", "limitations": "Original server offline; JPEG-heavy; small (920 forged)"},
        {"name": "CASIA v2.0", "source": "github.com/namtpham/casia2groundtruth", "availability": "Mirror / Kaggle / HF", "license": "Academic non-commercial", "masks": "Yes (mirror binary)", "categories": "Splicing, copy-move", "limitations": "Occasional filename mismatch; compression cue bias"},
        {"name": "Columbia Uncompressed", "source": "ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/", "availability": "Official portal (browser/form)", "license": "Academic w/ DVMM citation", "masks": "Yes (binary)", "categories": "Splicing", "limitations": "Small (183 auth / 180 spliced); uncompressed only"},
        {"name": "Columbia Gray", "source": "ee.columbia.edu/ln/dvmm/downloads/AuthSplicedDataSet/", "availability": "Form-gated / HF bundle", "license": "Academic w/ DVMM citation", "masks": "Yes (binary)", "categories": "Block splicing", "limitations": "128x128 grayscale patches; lacks CFA/color cues"},
        {"name": "COVERAGE", "source": "github.com/wenbihan/coverage", "availability": "Public GitHub + OneDrive", "license": "Academic w/ citation", "masks": "Yes (MAT/TIFF)", "categories": "Copy-move (with SGOs)", "limitations": "100 image pairs; best reserved for hard evaluation"},
        {"name": "CoMoFoD", "source": "vcl.fer.hr/comofod/", "availability": "Official agreement portal", "license": "Academic research", "masks": "Yes (binary)", "categories": "Copy-move + post-processing", "limitations": "Copy-move only; split by base set to prevent leakage"},
        {"name": "NIST Nimble / MFC", "source": "data.nist.gov & mfc.nist.gov", "availability": "Registration + DTA required", "license": "US Gov / NIST terms", "masks": "Yes (probe masks)", "categories": "Splicing, copy-move, removal, CG", "limitations": "Gated registration; large multi-GB archives"},
        {"name": "DEFACTO", "source": "defactodataset.github.io", "availability": "Portal / Kaggle subsets", "license": "DEFACTO + MS-COCO terms", "masks": "Yes (binary + JSON)", "categories": "Splicing, copy-move, inpainting, morph", "limitations": "Derived from MS-COCO; very large (>200k)"},
        {"name": "IMD2020 (Real-Life & Inpaint)", "source": "staff.utia.cas.cz/novozada/db/ & HF", "availability": "Public (HF Parquet ready)", "license": "Research / CC BY 4.0 paper", "masks": "Yes (binary/soft)", "categories": "Real-life manipulation, inpainting", "limitations": "Soft anti-aliased masks require binarization"},
        {"name": "OpenSDID / CocoGlide / TGIF2", "source": "HF KhangTruong/Tampered-Images-Combined-Dataset-2", "availability": "Direct HF Hub stream", "license": "CC BY-SA 4.0", "masks": "Yes (binary)", "categories": "SD1.5, SDXL, Flux.1, GLIDE edits", "limitations": "Generative edit signatures differ from classic retouch"},
    ]
    return {"catalog": catalog, "local_audit": audit}


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

class RegisterReq(BaseModel):
    email: str = Field(min_length=4, max_length=255)
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=6, max_length=128)


class LoginReq(BaseModel):
    email: str
    password: str


@router.post("/auth/register")
def register(req: RegisterReq, db: Session = Depends(get_db)):
    email = req.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    user = User(email=email, full_name=req.full_name.strip(), hashed_password=hash_password(req.password), role="analyst")
    db.add(user)
    db.add(AuditLog(actor_email=email, action="auth.register", resource=email))
    db.commit()
    db.refresh(user)
    token = create_access_token(user.id, user.email, user.role)
    return {"access_token": token, "token_type": "bearer", "user": {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role}}


@router.post("/auth/login")
def login(req: LoginReq, db: Session = Depends(get_db)):
    email = req.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(req.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_access_token(user.id, user.email, user.role)
    db.add(AuditLog(actor_email=email, action="auth.login", resource=email))
    db.commit()
    return {"access_token": token, "token_type": "bearer", "user": {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role}}


@router.get("/auth/me")
def me(user: User = Depends(require_user)):
    return {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role}


# ---------------------------------------------------------------------------
# System Administration
# ---------------------------------------------------------------------------

class ActivateModelReq(BaseModel):
    checkpoint_name: str


@router.get("/admin/overview")
def admin_overview(db: Session = Depends(get_db)):
    total_analyses = db.query(AnalysisRecord).count()
    manip_cnt = db.query(AnalysisRecord).filter(AnalysisRecord.authenticity_label == "manipulated").count()
    auth_cnt = db.query(AnalysisRecord).filter(AnalysisRecord.authenticity_label == "authentic").count()
    uncert_cnt = db.query(AnalysisRecord).filter(AnalysisRecord.authenticity_label == "uncertain").count()
    total_users = db.query(User).count()

    storage_bytes = 0
    if settings.STORAGE_DIR.exists():
        storage_bytes = sum(f.stat().st_size for f in settings.STORAGE_DIR.rglob("*") if f.is_file())

    cat_rows = db.query(AnalysisRecord.manipulation_type).all()
    cat_counts: Dict[str, int] = {}
    for (c,) in cat_rows:
        cat_counts[c] = cat_counts.get(c, 0) + 1

    return {
        "total_analyses": total_analyses,
        "authenticity_breakdown": {"manipulated": manip_cnt, "authentic": auth_cnt, "uncertain": uncert_cnt},
        "category_breakdown": cat_counts,
        "total_users": total_users,
        "storage_mb": round(storage_bytes / 1e6, 2),
        "limits": {
            "max_upload_mb": settings.MAX_UPLOAD_SIZE_MB,
            "max_pixels": settings.MAX_IMAGE_PIXELS,
            "rate_limit_per_min": settings.RATE_LIMIT_PER_MINUTE,
        },
        "hardware": {"cuda_available": torch.cuda.is_available(), "device": "cuda" if torch.cuda.is_available() else "cpu"},
        "active_model": model_manager.get_status(),
        "checkpoints": model_manager.list_checkpoints(),
    }


@router.post("/admin/models/activate")
def activate_model(req: ActivateModelReq, db: Session = Depends(get_db), user: Optional[User] = Depends(get_optional_user)):
    safe_name = Path(req.checkpoint_name).name
    target = settings.CHECKPOINT_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint '{safe_name}' not found.")
    info = model_manager.switch_checkpoint(target)
    db.add(AuditLog(actor_email=user.email if user else "system", action="model.activated", resource=safe_name, detail=info["version"]))
    db.commit()
    return info


@router.get("/admin/logs")
def admin_logs(limit: int = Query(default=40, ge=1, le=200), db: Session = Depends(get_db)):
    rows = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).all()
    return {
        "items": [
            {
                "id": r.id,
                "actor_email": r.actor_email,
                "action": r.action,
                "resource": r.resource,
                "detail": r.detail,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }
