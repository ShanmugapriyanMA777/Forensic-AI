"""AIML-FIS Production FastAPI Application."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from backend.app.api.routes import router as api_router
from backend.app.core.config import settings
from backend.app.core.security import hash_password
from backend.app.db.models import User
from backend.app.db.session import SessionLocal, init_db
from backend.app.services.analyzer import model_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("aiml_fis.api")


def _seed_default_accounts() -> None:
    db = SessionLocal()
    try:
        if not db.query(User).filter(User.email == "admin@aiml-fis.local").first():
            db.add(
                User(
                    email="admin@aiml-fis.local",
                    full_name="Forensic Lab Administrator",
                    hashed_password=hash_password("aimlfis-admin-2026"),
                    role="admin",
                )
            )
        if not db.query(User).filter(User.email == "analyst@aiml-fis.local").first():
            db.add(
                User(
                    email="analyst@aiml-fis.local",
                    full_name="Lead Image Analyst",
                    hashed_password=hash_password("aimlfis-analyst-2026"),
                    role="analyst",
                )
            )
        db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    _seed_default_accounts()
    try:
        model_manager.ensure_loaded()
        logger.info("Model ready: %s", model_manager.get_status().get("version"))
    except Exception as exc:
        logger.warning("Model not yet loaded at startup: %s", exc)
    yield


app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.VERSION,
    description=(
        "Research-grade AI Image Manipulation Localization & Forensic Intelligence System API. "
        "Provides pixel-level segmentation masks, spatial/frequency-domain forensic signals, "
        "Explainable AI attributions (Grad-CAM++ / attention), and ReportLab PDF forensic reports."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return resp


@app.exception_handler(Exception)
async def unhandled_exception(_request: Request, exc: Exception):
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal forensic processing error."})


app.include_router(api_router)

_SPA_DIST = Path(__file__).resolve().parents[2] / "frontend_dist"
if _SPA_DIST.exists() and (_SPA_DIST / "index.html").exists():
    _assets = _SPA_DIST / "assets"
    if _assets.exists():
        app.mount("/assets", StaticFiles(directory=str(_assets)), name="spa_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        candidate = _SPA_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_SPA_DIST / "index.html"))
else:
    @app.get("/")
    def root():
        return {
            "service": settings.APP_NAME,
            "title": settings.APP_TITLE,
            "version": settings.VERSION,
            "docs": "/docs",
            "health": "/api/health",
        }
