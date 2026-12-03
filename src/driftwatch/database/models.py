"""ORM models (spec section 11).

The database stores metadata and results. Submitted datasets are kept as CSV
files in the storage directory and referenced by path and checksum, so large
raw data is not duplicated into the database.

Additions to the specification's field lists, each needed by a documented
requirement:

* ``models.schema_definition`` and ``models.model_metadata``: the schema and
  training record of the registered artifact (decisions, baseline metrics);
* ``datasets.storage_path``, ``sha256``, ``row_count`` and ``dataset_metadata``:
  provenance and integrity of stored data, and simulation metadata (§8.2);
* ``monitoring_runs.statuses``, ``report`` and ``error``: the per-dimension
  statuses (§9.2), the full evidence report, and failure details;
* ``feature_drift.p_value_adjusted``, ``effect_size`` and ``status``;
* ``alerts``: model and version, affected features, evidence and suggested
  action (all listed as alert contents in §9.3).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


class RegisteredModel(Base):
    __tablename__ = "models"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_name_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    version: Mapped[str] = mapped_column(String(50))
    algorithm: Mapped[str] = mapped_column(String(100))
    artifact_location: Mapped[str] = mapped_column(String(500))
    schema_version: Mapped[str] = mapped_column(String(50))
    schema_definition: Mapped[dict[str, Any]] = mapped_column(JSON)
    model_metadata: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    datasets: Mapped[list[Dataset]] = relationship(back_populates="model")


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (CheckConstraint("dataset_type IN ('reference', 'production')", name="ck_dataset_type"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    dataset_type: Mapped[str] = mapped_column(String(20))
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"), index=True)
    schema_version: Mapped[str] = mapped_column(String(50))
    source: Mapped[str] = mapped_column(String(200))
    storage_path: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64))
    row_count: Mapped[int] = mapped_column(Integer, CheckConstraint("row_count >= 0"))
    dataset_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    model: Mapped[RegisteredModel] = relationship(back_populates="datasets")


class MonitoringRun(Base):
    __tablename__ = "monitoring_runs"
    __table_args__ = (
        CheckConstraint("execution_status IN ('running', 'completed', 'failed')", name="ck_execution_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"), index=True)
    reference_dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    production_dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    monitoring_window: Mapped[str | None] = mapped_column(String(100), nullable=True)
    execution_status: Mapped[str] = mapped_column(String(20))
    overall_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    statuses: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    report: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    feature_results: Mapped[list[FeatureDrift]] = relationship(cascade="all, delete-orphan")
    performance: Mapped[list[PerformanceMetric]] = relationship(cascade="all, delete-orphan")
    alerts: Mapped[list[Alert]] = relationship(cascade="all, delete-orphan")


class FeatureDrift(Base):
    __tablename__ = "feature_drift"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    monitoring_run_id: Mapped[str] = mapped_column(ForeignKey("monitoring_runs.id"), index=True)
    feature_name: Mapped[str] = mapped_column(String(200))
    feature_type: Mapped[str] = mapped_column(String(20))
    detection_method: Mapped[str] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(30))
    statistic: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_value_adjusted: Mapped[float | None] = mapped_column(Float, nullable=True)
    effect_size: Mapped[float | None] = mapped_column(Float, nullable=True)
    drift_score: Mapped[float | None] = mapped_column(Float, nullable=True)  # PSI
    drift_detected: Mapped[bool] = mapped_column(Boolean)


class PerformanceMetric(Base):
    __tablename__ = "performance_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"), index=True)
    monitoring_run_id: Mapped[str] = mapped_column(ForeignKey("monitoring_runs.id"), index=True)
    metric_name: Mapped[str] = mapped_column(String(50))
    metric_value: Mapped[float] = mapped_column(Float)
    sample_count: Mapped[int] = mapped_column(Integer)
    evaluation_window: Mapped[str | None] = mapped_column(String(100), nullable=True)


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("model_id", "prediction_id", name="uq_prediction_per_model"),
        CheckConstraint("predicted_probability >= 0 AND predicted_probability <= 1", name="ck_probability_range"),
        CheckConstraint("predicted_class IN (0, 1)", name="ck_predicted_class"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"), index=True)
    prediction_id: Mapped[str] = mapped_column(String(100))
    predicted_class: Mapped[int] = mapped_column(Integer)
    predicted_probability: Mapped[float] = mapped_column(Float)
    prediction_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    label: Mapped[ActualLabel | None] = relationship(back_populates="prediction", uselist=False)


class ActualLabel(Base):
    __tablename__ = "actual_labels"
    __table_args__ = (CheckConstraint("actual_value IN (0, 1)", name="ck_actual_value"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_pk: Mapped[int] = mapped_column(ForeignKey("predictions.id"), unique=True)
    actual_value: Mapped[int] = mapped_column(Integer)
    label_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    prediction: Mapped[Prediction] = relationship(back_populates="label")


class Alert(Base):
    __tablename__ = "alerts"
    __table_args__ = (
        CheckConstraint("severity IN ('warning', 'critical')", name="ck_alert_severity"),
        CheckConstraint("status IN ('open', 'acknowledged', 'resolved')", name="ck_alert_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    monitoring_run_id: Mapped[str] = mapped_column(ForeignKey("monitoring_runs.id"), index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"), index=True)
    model_version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    alert_type: Mapped[str] = mapped_column(String(50))
    severity: Mapped[str] = mapped_column(String(20))
    description: Mapped[str] = mapped_column(Text)
    affected_features: Mapped[list[Any]] = mapped_column(JSON, default=list)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    suggested_action: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
