"""Monitoring runs, prediction and label ingestion, and alert updates."""

from __future__ import annotations

import logging
import threading
import uuid
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from driftwatch.config import DEFAULT_MONITORING_CONFIG, ApiSettings, MonitoringConfig
from driftwatch.database import repository as repo
from driftwatch.database.models import ActualLabel, Alert, MonitoringRun, Prediction
from driftwatch.ingestion.loader import enforce_schema_columns
from driftwatch.modeling.artifacts import load_model_artifact
from driftwatch.monitoring.monitor import Monitor
from driftwatch.services.errors import (
    ConflictError,
    InvalidRequestError,
    MonitoringRunFailed,
    NotFoundError,
)
from driftwatch.services.registry import (
    get_dataset_or_404,
    get_model_or_404,
    load_dataset_frame,
    resolve_artifact_dir,
    schema_for,
)

log = logging.getLogger("driftwatch.monitoring")

PREDICTION_ID_COLUMN = "prediction_id"


class MonitorCache:
    """Fitted monitors keyed by (model, reference dataset).

    Both are immutable once registered, so a cached monitor never goes stale.
    """

    def __init__(self, max_size: int = 4) -> None:
        self.max_size = max_size
        self._items: OrderedDict[tuple[int, int], Monitor] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[int, int]) -> Monitor | None:
        with self._lock:
            monitor = self._items.get(key)
            if monitor is not None:
                self._items.move_to_end(key)
            return monitor

    def put(self, key: tuple[int, int], monitor: Monitor) -> None:
        with self._lock:
            self._items[key] = monitor
            self._items.move_to_end(key)
            while len(self._items) > self.max_size:
                self._items.popitem(last=False)


def _build_monitor(s: Session, settings: ApiSettings, model_id: int, reference_id: int,
                   config: MonitoringConfig) -> Monitor:
    model = get_model_or_404(s, model_id)
    reference = get_dataset_or_404(s, reference_id)
    schema = schema_for(model)
    pipeline, meta = load_model_artifact(resolve_artifact_dir(settings, model.artifact_location))
    ref_df = enforce_schema_columns(load_dataset_frame(settings, reference)[schema.column_names], schema)
    return Monitor(schema, ref_df, config, pipeline, meta, reference_id=str(reference.id))


def run_monitoring(
    s: Session,
    settings: ApiSettings,
    cache: MonitorCache,
    model_id: int,
    reference_dataset_id: int,
    production_dataset_id: int,
    monitoring_window: str | None = None,
    config: MonitoringConfig = DEFAULT_MONITORING_CONFIG,
) -> MonitoringRun:
    model = get_model_or_404(s, model_id)
    reference = get_dataset_or_404(s, reference_dataset_id)
    production = get_dataset_or_404(s, production_dataset_id)
    if reference.dataset_type != "reference":
        raise InvalidRequestError(f"dataset {reference.id} is not a reference dataset")
    if production.dataset_type != "production":
        raise InvalidRequestError(f"dataset {production.id} is not a production dataset")
    if reference.model_id != model.id or production.model_id != model.id:
        raise InvalidRequestError("both datasets must belong to the model")

    run = repo.add(s, MonitoringRun(
        id=str(uuid.uuid4()), model_id=model.id, reference_dataset_id=reference.id,
        production_dataset_id=production.id, monitoring_window=monitoring_window,
        execution_status="running",
    ))
    try:
        key = (model.id, reference.id)
        monitor = cache.get(key) if config == DEFAULT_MONITORING_CONFIG else None
        if monitor is None:
            monitor = _build_monitor(s, settings, model.id, reference.id, config)
            if config == DEFAULT_MONITORING_CONFIG:
                cache.put(key, monitor)

        batch = load_dataset_frame(settings, production)
        labels = None
        if PREDICTION_ID_COLUMN in batch.columns:
            ids = batch[PREDICTION_ID_COLUMN].astype(str).tolist()
            known = repo.labels_for(s, model.id, ids)
            if known:
                labels = np.array([known.get(i, np.nan) for i in ids], dtype=float)
        report = monitor.run(batch, labels=labels, monitoring_run_id=run.id)
        report["production_dataset_id"] = production.id
        report["monitoring_window"] = monitoring_window
        report["simulated"] = bool(production.dataset_metadata.get("simulated", False))
        repo.save_run_results(s, run, report)
        log.info("monitoring run %s completed: overall=%s alerts=%d", run.id, run.overall_status, len(report["alerts"]))
    except Exception as exc:  # recorded, then re-raised for the API to report
        run.execution_status = "failed"
        run.error = f"{type(exc).__name__}: {exc}"
        run.completed_at = datetime.now(UTC)
        s.commit()  # keep the failure record even though the request fails
        log.exception("monitoring run %s failed", run.id)
        raise MonitoringRunFailed({"message": run.error, "monitoring_run_id": run.id}) from exc
    return run


def get_run_or_404(s: Session, run_id: str) -> MonitoringRun:
    run = repo.get_run(s, run_id)
    if run is None:
        raise NotFoundError(f"monitoring run {run_id} not found")
    return run


# --- predictions and labels ----------------------------------------------------------


def add_predictions(s: Session, settings: ApiSettings, model_id: int, items: list[dict[str, Any]]) -> int:
    get_model_or_404(s, model_id)
    if len(items) > settings.max_rows_per_request:
        raise InvalidRequestError(f"at most {settings.max_rows_per_request} predictions per request")
    ids = [i["prediction_id"] for i in items]
    duplicates_in_request = sorted({i for i in ids if ids.count(i) > 1}) if len(ids) != len(set(ids)) else []
    if duplicates_in_request:
        raise InvalidRequestError(f"duplicate prediction_id in request: {duplicates_in_request[:20]}")
    existing = repo.existing_prediction_ids(s, model_id, ids)
    if existing:
        raise ConflictError(f"prediction_id already recorded for this model: {sorted(existing)[:20]}")
    for i in items:
        s.add(Prediction(model_id=model_id, prediction_id=i["prediction_id"], predicted_class=i["predicted_class"],
                         predicted_probability=i["predicted_probability"], prediction_timestamp=i["prediction_timestamp"]))
    s.flush()
    return len(items)


def add_labels(s: Session, settings: ApiSettings, model_id: int, items: list[dict[str, Any]]) -> int:
    get_model_or_404(s, model_id)
    if len(items) > settings.max_rows_per_request:
        raise InvalidRequestError(f"at most {settings.max_rows_per_request} labels per request")
    ids = [i["prediction_id"] for i in items]
    if len(ids) != len(set(ids)):
        raise InvalidRequestError("duplicate prediction_id in request")
    predictions = repo.existing_prediction_ids(s, model_id, ids)
    unknown = sorted(set(ids) - set(predictions))
    if unknown:
        raise InvalidRequestError(f"no recorded prediction for prediction_id: {unknown[:20]}")
    already = sorted(pid for pid, p in predictions.items() if p.label is not None)
    if already:
        raise ConflictError(f"label already recorded for prediction_id: {already[:20]}")
    for i in items:
        s.add(ActualLabel(prediction_pk=predictions[i["prediction_id"]].id, actual_value=i["actual_value"],
                          label_timestamp=i["label_timestamp"]))
    s.flush()
    return len(items)


# --- alerts --------------------------------------------------------------------


def update_alert_status(s: Session, alert_id: str, status: str) -> Alert:
    alert = repo.get_alert(s, alert_id)
    if alert is None:
        raise NotFoundError(f"alert {alert_id} not found")
    return repo.set_alert_status(alert, status, datetime.now(UTC))
