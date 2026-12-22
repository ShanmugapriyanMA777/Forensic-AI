"""SQLAlchemy 2.0 ORM Schema (PostgreSQL/Supabase & SQLite compatible)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(160), nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(32), nullable=False, default="analyst")  # analyst | admin
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    analyses = relationship("AnalysisRecord", back_populates="owner")


class AnalysisRecord(Base):
    __tablename__ = "analyses"

    id = Column(String(64), primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    batch_id = Column(String(64), nullable=True, index=True)
    filename = Column(String(255), nullable=False)
    file_sha256 = Column(String(64), nullable=False, index=True)
    file_size_bytes = Column(Integer, nullable=False)
    image_format = Column(String(32), nullable=False)
    original_width = Column(Integer, nullable=False)
    original_height = Column(Integer, nullable=False)
    analysis_width = Column(Integer, nullable=False)
    analysis_height = Column(Integer, nullable=False)

    model_arch = Column(String(80), nullable=False)
    model_backbone = Column(String(80), nullable=False)
    model_version = Column(String(120), nullable=False)
    device = Column(String(32), nullable=False)
    inference_ms = Column(Float, nullable=False)

    authenticity_label = Column(String(32), nullable=False, index=True)  # authentic | manipulated | uncertain
    authenticity_confidence = Column(Float, nullable=False)
    manipulation_type = Column(String(64), nullable=False, index=True)
    type_confidence = Column(Float, nullable=False)
    type_probabilities = Column(JSON, nullable=False, default=dict)

    manipulated_percent = Column(Float, nullable=False)
    uncertain_percent = Column(Float, nullable=False)
    authentic_percent = Column(Float, nullable=False)
    threshold_used = Column(Float, nullable=False)
    ood_flag = Column(Boolean, default=False, nullable=False)
    ood_energy_score = Column(Float, nullable=False, default=0.0)
    whole_image_warning = Column(Boolean, default=False, nullable=False)

    regions = Column(JSON, nullable=False, default=list)
    forensic_stats = Column(JSON, nullable=False, default=dict)
    metadata_json = Column(JSON, nullable=False, default=dict)
    exif_summary = Column(JSON, nullable=False, default=dict)

    # Evaluation-sample flag (only true for labeled benchmark items with real GT mask!)
    is_eval_sample = Column(Boolean, default=False, nullable=False)
    eval_dataset = Column(String(80), nullable=True)
    eval_ground_truth_category = Column(String(64), nullable=True)
    has_gt_mask = Column(Boolean, default=False, nullable=False)

    storage_rel_dir = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)

    owner = relationship("User", back_populates="analyses")


class BatchJob(Base):
    __tablename__ = "batch_jobs"

    id = Column(String(64), primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    status = Column(String(32), nullable=False, default="queued")  # queued | processing | completed | failed
    total_files = Column(Integer, nullable=False, default=0)
    completed_files = Column(Integer, nullable=False, default=0)
    failed_files = Column(Integer, nullable=False, default=0)
    analysis_ids = Column(JSON, nullable=False, default=list)
    errors = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    finished_at = Column(DateTime(timezone=True), nullable=True)


class AuditLog(Base):
    __tablename__ = "system_audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    actor_email = Column(String(255), nullable=True)
    action = Column(String(120), nullable=False, index=True)
    resource = Column(String(255), nullable=True)
    detail = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
