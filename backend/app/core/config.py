"""AIML-FIS Backend Configuration (Pydantic / Env-driven)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List


BASE_DIR = Path(__file__).resolve().parents[3]  # aiml-fis root


class Settings:
    APP_NAME: str = "AIML-FIS"
    APP_TITLE: str = "AI Image Manipulation Localization & Forensic Intelligence System"
    VERSION: str = "1.0.0"
    ENV: str = os.getenv("AIML_ENV", "development")

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(BASE_DIR / 'data' / 'aiml_fis.db').as_posix()}",
    )

    JWT_SECRET_KEY: str = os.getenv(
        "JWT_SECRET_KEY",
        "aiml-fis-dev-secret-key-rotate-in-production-7f9e2c1a4b6d8e0f",
    )
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = int(os.getenv("JWT_EXPIRE_MINUTES", "720"))

    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    MAX_IMAGE_PIXELS: int = int(os.getenv("MAX_IMAGE_PIXELS", "40000000"))
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "90"))

    STORAGE_DIR: Path = Path(os.getenv("STORAGE_DIR", str(BASE_DIR / "data" / "storage")))
    DATA_PROCESSED_DIR: Path = Path(os.getenv("DATA_PROCESSED_DIR", str(BASE_DIR / "data" / "processed")))
    CHECKPOINT_DIR: Path = Path(os.getenv("CHECKPOINT_DIR", str(BASE_DIR / "checkpoints")))
    EXPERIMENTS_DIR: Path = Path(os.getenv("EXPERIMENTS_DIR", str(BASE_DIR / "experiments")))

    ACTIVE_MODEL_NAME: str = os.getenv("ACTIVE_MODEL_NAME", "aimlfis_hybrid")
    ACTIVE_MODEL_PATH: Path = Path(
        os.getenv("ACTIVE_MODEL_PATH", str(BASE_DIR / "checkpoints" / "aimlfis_hybrid_best.pt"))
    )

    CORS_ORIGINS: List[str] = [
        o.strip()
        for o in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if o.strip()
    ]

    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "MPO"}


settings = Settings()
settings.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data").mkdir(parents=True, exist_ok=True)
