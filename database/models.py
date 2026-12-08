"""SQLAlchemy ORM models for AgentEval."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for all AgentEval database models."""


class DatasetRecord(Base):
    """Uploaded dataset batch metadata and validation report."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False)
    file_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    valid_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    invalid_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_details: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    evaluation_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="hybrid")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)

    evaluations: Mapped[list["EvaluationRecord"]] = relationship(
        back_populates="dataset",
        passive_deletes=True,
    )


class EvaluationRecord(Base):
    """Primary evaluation record storing inputs, mode, overall outcome, and audit summary."""

    __tablename__ = "evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evaluation_uid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    agent_name: Mapped[str] = mapped_column(String(128), nullable=False, default="Default Agent", index=True)
    category: Mapped[str] = mapped_column(String(128), nullable=False, default="General", index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    reference_answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    agent_response: Mapped[str] = mapped_column(Text, nullable=False, default="")
    instructions: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reported_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    evaluation_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="rule_based")
    model_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)

    overall_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hallucination_risk: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    evaluation_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed", index=True)
    has_missing_evidence: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    missing_evidence_warnings: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    explanation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    detected_weaknesses: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    improvement_suggestions: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    audit_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")

    dataset_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True, index=True
    )
    test_case_key: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)

    dataset: Mapped[Optional[DatasetRecord]] = relationship(back_populates="evaluations")
    scores: Mapped[list["EvaluationScoreRecord"]] = relationship(
        back_populates="evaluation",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    findings: Mapped[list["EvaluationFindingRecord"]] = relationship(
        back_populates="evaluation",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class EvaluationScoreRecord(Base):
    """Per-criterion score breakdown for an evaluation."""

    __tablename__ = "evaluation_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evaluation_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("evaluations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    criterion: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_applicable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    weighted_contribution: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    method: Mapped[str] = mapped_column(String(64), nullable=False, default="deterministic")
    explanation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    calculation_detail: Mapped[str] = mapped_column(Text, nullable=False, default="")

    evaluation: Mapped[EvaluationRecord] = relationship(back_populates="scores")


class EvaluationFindingRecord(Base):
    """Granular audit findings (hallucinations, contradictions, awareness gaps, weaknesses)."""

    __tablename__ = "evaluation_findings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evaluation_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("evaluations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    finding_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(32), nullable=False, default="medium")
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    claim_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reasoning: Mapped[str] = mapped_column(Text, nullable=False, default="")

    evaluation: Mapped[EvaluationRecord] = relationship(back_populates="findings")


class AuditReportRecord(Base):
    """Generated multi-section audit reports and export file paths."""

    __tablename__ = "audit_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_uid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    scope: Mapped[str] = mapped_column(String(128), nullable=False)
    agent_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    evaluation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    average_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hallucination_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sections_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    markdown_content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    pdf_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    csv_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class AgentProfileRecord(Base):
    """Registered evaluated agent metadata for comparison and tracking."""

    __tablename__ = "agent_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model_identifier: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    system_instructions: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class ConsistencyRunRecord(Base):
    """Multi-run consistency test records grouped by group_uid."""

    __tablename__ = "consistency_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    group_uid: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    agent_name: Mapped[str] = mapped_column(String(128), nullable=False, default="Default Agent")
    question: Mapped[str] = mapped_column(Text, nullable=False)
    reference_answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    run_index: Mapped[int] = mapped_column(Integer, nullable=False)
    agent_response: Mapped[str] = mapped_column(Text, nullable=False)
    evaluation_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="rule_based")
    evaluation_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("evaluations.id", ondelete="SET NULL"), nullable=True
    )
    overall_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    similarity_to_baseline: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    contradiction_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    factual_claim_drift: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    stability_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class ApplicationSettingRecord(Base):
    """Persistent application configuration key-value store."""

    __tablename__ = "application_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)
