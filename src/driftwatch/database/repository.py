"""Data-access functions. The only module that builds queries."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from driftwatch.database.models import (
    ActualLabel,
    Alert,
    Dataset,
    FeatureDrift,
    MonitoringRun,
    PerformanceMetric,
    Prediction,
    RegisteredModel,
    utcnow,
)

# --- models ---------------------------------------------------------------------


def get_model(s: Session, model_id: int) -> RegisteredModel | None:
    return s.get(RegisteredModel, model_id)


def find_model(s: Session, name: str, version: str) -> RegisteredModel | None:
    return s.scalar(select(RegisteredModel).where(RegisteredModel.name == name, RegisteredModel.version == version))


def list_models(s: Session) -> Sequence[RegisteredModel]:
    return s.scalars(select(RegisteredModel).order_by(RegisteredModel.id)).all()


def add(s: Session, obj: Any) -> Any:
    s.add(obj)
    s.flush()
    return obj


# --- datasets -------------------------------------------------------------------


def get_dataset(s: Session, dataset_id: int) -> Dataset | None:
    return s.get(Dataset, dataset_id)


def list_datasets(s: Session, model_id: int | None = None, dataset_type: str | None = None) -> Sequence[Dataset]:
    q = select(Dataset).order_by(Dataset.id.desc())
    if model_id is not None:
        q = q.where(Dataset.model_id == model_id)
    if dataset_type is not None:
        q = q.where(Dataset.dataset_type == dataset_type)
    return s.scalars(q).all()


# --- monitoring runs ---------------------------------------------------------------


def get_run(s: Session, run_id: str) -> MonitoringRun | None:
    return s.get(MonitoringRun, run_id)


def list_runs(s: Session, model_id: int | None, limit: int, offset: int) -> tuple[Sequence[MonitoringRun], int]:
    q = select(MonitoringRun)
    count_q = select(func.count()).select_from(MonitoringRun)
    if model_id is not None:
        q = q.where(MonitoringRun.model_id == model_id)
        count_q = count_q.where(MonitoringRun.model_id == model_id)
    rows = s.scalars(q.order_by(MonitoringRun.started_at.desc(), MonitoringRun.id).limit(limit).offset(offset)).all()
    return rows, int(s.scalar(count_q) or 0)


def save_run_results(s: Session, run: MonitoringRun, report: dict[str, Any]) -> None:
    """Store a completed report: run summary, feature rows, metrics and alerts."""
    run.execution_status = "completed"
    run.overall_status = report["overall_status"]
    run.statuses = report["statuses"]
    run.report = report
    run.completed_at = utcnow()
    for f in (report.get("data_drift") or {}).get("features", []):
        run.feature_results.append(FeatureDrift(
            feature_name=f["feature"], feature_type=f["kind"], detection_method=f["method"],
            status=f["status"], statistic=f["statistic"], p_value=f["p_value"],
            p_value_adjusted=f["p_value_adjusted"], effect_size=f["effect_size"],
            drift_score=f["psi"], drift_detected=f["drift_detected"],
        ))
    perf = report.get("performance") or {}
    if perf.get("available"):
        for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
            value = perf["metrics"].get(name)
            if value is not None:
                run.performance.append(PerformanceMetric(
                    model_id=run.model_id, metric_name=name, metric_value=value,
                    sample_count=perf["n_labels"], evaluation_window=run.monitoring_window,
                ))
    for a in report.get("alerts", []):
        run.alerts.append(Alert(
            id=a["alert_id"], model_id=run.model_id, model_version=a["model_version"],
            alert_type=a["category"], severity=a["severity"], description=a["description"],
            affected_features=a["affected_features"], evidence=a["evidence"],
            suggested_action=a["suggested_action"], status=a["status"],
        ))
    s.flush()


# --- predictions and labels ----------------------------------------------------------


def existing_prediction_ids(s: Session, model_id: int, prediction_ids: Iterable[str]) -> dict[str, Prediction]:
    ids = list(prediction_ids)
    found: dict[str, Prediction] = {}
    for start in range(0, len(ids), 900):  # stay under SQLite's bound-parameter limit
        chunk = ids[start:start + 900]
        rows = s.scalars(select(Prediction).where(Prediction.model_id == model_id, Prediction.prediction_id.in_(chunk))).all()
        found.update({p.prediction_id: p for p in rows})
    return found


def labels_for(s: Session, model_id: int, prediction_ids: Sequence[str]) -> dict[str, int]:
    """Map prediction_id → actual label, for those that have one."""
    out: dict[str, int] = {}
    ids = list(prediction_ids)
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        rows = s.execute(
            select(Prediction.prediction_id, ActualLabel.actual_value)
            .join(ActualLabel, ActualLabel.prediction_pk == Prediction.id)
            .where(Prediction.model_id == model_id, Prediction.prediction_id.in_(chunk))
        ).all()
        out.update({pid: int(v) for pid, v in rows})
    return out


# --- alerts --------------------------------------------------------------------


def list_alerts(s: Session, model_id: int | None, status: str | None, severity: str | None,
                limit: int, offset: int) -> tuple[Sequence[Alert], int]:
    q = select(Alert)
    count_q = select(func.count()).select_from(Alert)
    for col, value in ((Alert.model_id, model_id), (Alert.status, status), (Alert.severity, severity)):
        if value is not None:
            q = q.where(col == value)
            count_q = count_q.where(col == value)
    rows = s.scalars(q.order_by(Alert.created_at.desc(), Alert.id).limit(limit).offset(offset)).all()
    return rows, int(s.scalar(count_q) or 0)


def get_alert(s: Session, alert_id: str) -> Alert | None:
    return s.get(Alert, alert_id)


def set_alert_status(alert: Alert, status: str, when: datetime) -> Alert:
    alert.status = status
    alert.resolved_at = when if status == "resolved" else None
    return alert


def performance_series(s: Session, model_id: int, limit: int = 500) -> list[dict[str, Any]]:
    """Performance metrics per completed run, oldest first."""
    rows = s.execute(
        select(MonitoringRun.id, MonitoringRun.started_at, MonitoringRun.monitoring_window,
               PerformanceMetric.metric_name, PerformanceMetric.metric_value, PerformanceMetric.sample_count)
        .join(PerformanceMetric, PerformanceMetric.monitoring_run_id == MonitoringRun.id)
        .where(MonitoringRun.model_id == model_id)
        .order_by(MonitoringRun.started_at.desc())
        .limit(limit * 6)
    ).all()
    return [
        {"monitoring_run_id": r[0], "started_at": r[1], "monitoring_window": r[2],
         "metric": r[3], "value": r[4], "sample_count": r[5]}
        for r in reversed(rows)
    ]
