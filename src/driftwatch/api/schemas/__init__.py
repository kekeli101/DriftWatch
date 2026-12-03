"""Pydantic request and response schemas for the v1 API."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Scalar = float | int | str | bool | None
Record = dict[str, Scalar]


def _now() -> datetime:
    return datetime.now(UTC)


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ErrorResponse(BaseModel):
    error: dict[str, Any]


# --- health -------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    database: Literal["ok", "unavailable"]


# --- models -------------------------------------------------------------------

class ModelCreate(BaseModel):
    artifact_location: str = Field(
        description="Artifact directory relative to the models directory, "
        "e.g. versions/credit_default_logistic_regression-1.0.0",
        min_length=1, max_length=500,
    )


class ModelOut(ORMModel):
    id: int
    name: str
    version: str
    algorithm: str
    artifact_location: str
    schema_version: str
    created_at: datetime
    decision_threshold: float | None = None
    excluded_features: list[str] = []
    baseline_metrics: dict[str, Any] = {}

    @classmethod
    def from_model(cls, m) -> ModelOut:
        meta = m.model_metadata or {}
        return cls(
            id=m.id, name=m.name, version=m.version, algorithm=m.algorithm,
            artifact_location=m.artifact_location, schema_version=m.schema_version,
            created_at=m.created_at, decision_threshold=meta.get("decision_threshold"),
            excluded_features=meta.get("excluded_features", []),
            baseline_metrics={k: v for k, v in meta.get("metrics", {}).get("test", {}).items()
                              if k in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss")},
        )


class ModelDetail(ModelOut):
    schema_definition: dict[str, Any]


# --- datasets -------------------------------------------------------------------

class DatasetCreate(BaseModel):
    model_id: int
    name: str = Field(min_length=1, max_length=200)
    records: list[Record] = Field(min_length=1)
    source: str = Field(default="api", max_length=200)
    metadata: dict[str, Any] = Field(default_factory=dict, description="Free-form provenance, e.g. simulation metadata")


class DatasetOut(ORMModel):
    id: int
    name: str
    dataset_type: str
    model_id: int
    schema_version: str
    source: str
    sha256: str
    row_count: int
    simulated: bool
    created_at: datetime

    @classmethod
    def from_dataset(cls, d) -> DatasetOut:
        return cls(id=d.id, name=d.name, dataset_type=d.dataset_type, model_id=d.model_id,
                   schema_version=d.schema_version, source=d.source, sha256=d.sha256,
                   row_count=d.row_count, simulated=bool(d.dataset_metadata.get("simulated", False)),
                   created_at=d.created_at)


# --- monitoring ---------------------------------------------------------------

class MonitoringRunRequest(BaseModel):
    model_id: int
    reference_dataset_id: int
    production_dataset_id: int
    monitoring_window: str | None = Field(default=None, max_length=100)


class MonitoringRunSummary(ORMModel):
    id: str
    model_id: int
    reference_dataset_id: int
    production_dataset_id: int
    monitoring_window: str | None
    execution_status: str
    overall_status: str | None
    statuses: dict[str, str] | None
    n_alerts: int
    started_at: datetime
    completed_at: datetime | None
    error: str | None = None

    @classmethod
    def from_run(cls, r) -> MonitoringRunSummary:
        return cls(id=r.id, model_id=r.model_id, reference_dataset_id=r.reference_dataset_id,
                   production_dataset_id=r.production_dataset_id, monitoring_window=r.monitoring_window,
                   execution_status=r.execution_status, overall_status=r.overall_status, statuses=r.statuses,
                   n_alerts=len(r.alerts), started_at=r.started_at, completed_at=r.completed_at, error=r.error)


class MonitoringRunList(BaseModel):
    total: int
    items: list[MonitoringRunSummary]


class MonitoringReport(MonitoringRunSummary):
    report: dict[str, Any] | None


# --- predictions and labels -----------------------------------------------------

class PredictionIn(BaseModel):
    prediction_id: str = Field(min_length=1, max_length=100)
    predicted_class: Literal[0, 1]
    predicted_probability: float = Field(ge=0, le=1)
    prediction_timestamp: datetime = Field(default_factory=_now)


class PredictionBatch(BaseModel):
    model_id: int
    predictions: list[PredictionIn] = Field(min_length=1)


class LabelIn(BaseModel):
    prediction_id: str = Field(min_length=1, max_length=100)
    actual_value: Literal[0, 1]
    label_timestamp: datetime = Field(default_factory=_now)


class LabelBatch(BaseModel):
    model_id: int
    labels: list[LabelIn] = Field(min_length=1)


class IngestResponse(BaseModel):
    model_id: int
    accepted: int


# --- alerts -------------------------------------------------------------------

class AlertOut(ORMModel):
    id: str
    monitoring_run_id: str
    model_id: int
    model_version: str | None
    alert_type: str
    severity: str
    description: str
    affected_features: list[str]
    evidence: dict[str, Any]
    suggested_action: str
    status: str
    created_at: datetime
    resolved_at: datetime | None


class AlertList(BaseModel):
    total: int
    items: list[AlertOut]


class AlertUpdate(BaseModel):
    status: Literal["open", "acknowledged", "resolved"]


class PerformancePoint(BaseModel):
    monitoring_run_id: str
    started_at: datetime
    monitoring_window: str | None
    metric: str
    value: float
    sample_count: int


class ScenarioOut(BaseModel):
    scenario_id: str
    description: str
    category: str
    magnitude_label: str
    magnitudes: list[float]


class SimulationRequest(BaseModel):
    model_id: int
    reference_dataset_id: int
    scenario_id: str
    magnitude: float = Field(ge=0, le=10)
    n: int = Field(default=1000, ge=50, le=20000)
    seed: int = Field(default=0, ge=0)
    with_labels: bool = False
