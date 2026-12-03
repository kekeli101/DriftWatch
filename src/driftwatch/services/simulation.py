"""Simulation laboratory: generate a drifted batch and monitor it.

The batch is drawn from the production holdout, which was never used in
training. It is stored as a production dataset flagged ``simulated`` with its
full simulation metadata (spec §8.2). Predictions and, optionally, labels are
recorded so the run exercises the same path as real traffic. Simulated data
is therefore always distinguishable from real production data.
"""

from __future__ import annotations

import uuid
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from driftwatch.config import ApiSettings
from driftwatch.database.models import MonitoringRun
from driftwatch.ingestion.loader import load_processed
from driftwatch.modeling.artifacts import load_model_artifact
from driftwatch.modeling.train import predict_proba_positive
from driftwatch.services import monitoring as mon_svc
from driftwatch.services.errors import InvalidRequestError
from driftwatch.services.registry import get_model_or_404, register_dataset, resolve_artifact_dir, schema_for
from driftwatch.simulation.drift_generator import DriftGenerator
from driftwatch.simulation.scenarios import SCENARIOS


def list_scenarios() -> list[dict[str, Any]]:
    return [
        {"scenario_id": s.scenario_id, "description": s.description, "category": s.category,
         "magnitude_label": s.magnitude_label, "magnitudes": list(s.magnitudes)}
        for s in SCENARIOS.values()
    ]


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
            for row in df.to_dict(orient="records")]


def run_simulation(
    s: Session,
    settings: ApiSettings,
    cache: mon_svc.MonitorCache,
    model_id: int,
    reference_dataset_id: int,
    scenario_id: str,
    magnitude: float,
    n: int,
    seed: int,
    with_labels: bool,
) -> MonitoringRun:
    scenario = SCENARIOS.get(scenario_id)
    if scenario is None:
        raise InvalidRequestError(f"unknown scenario {scenario_id!r}; choose from {sorted(SCENARIOS)}")
    if settings.simulation_source is None or not settings.simulation_source.exists():
        raise InvalidRequestError("simulation source data is not available on the server")
    if n > settings.max_rows_per_request:
        raise InvalidRequestError(f"n must be at most {settings.max_rows_per_request}")

    model = get_model_or_404(s, model_id)
    schema = schema_for(model)
    pipeline, _ = load_model_artifact(resolve_artifact_dir(settings, model.artifact_location))
    source = load_processed(settings.simulation_source, schema)
    gen = DriftGenerator(source, schema, f"dataset-{reference_dataset_id}",
                         score_fn=lambda df: predict_proba_positive(pipeline, df))
    try:
        batch = scenario.build(gen, n, seed, magnitude)
    except (ValueError, KeyError) as exc:
        raise InvalidRequestError(f"cannot build scenario: {exc}") from exc

    data = batch.data.copy()
    tag = uuid.uuid4().hex[:10]
    data["prediction_id"] = [f"sim-{tag}-{i}" for i in range(len(data))]
    target = schema.target
    labels = data.pop(target)

    if not batch.metadata["scenario"].startswith("quality_"):
        scoreable = data.drop(columns="prediction_id").assign(**{target: 0})
        proba = predict_proba_positive(pipeline, scoreable[schema.column_names])
        threshold = float(model.model_metadata.get("decision_threshold", 0.5))
        mon_svc.add_predictions(s, settings, model.id, [
            {"prediction_id": pid, "predicted_class": int(p >= threshold), "predicted_probability": float(p),
             "prediction_timestamp": pd.Timestamp.now(tz="UTC").to_pydatetime()}
            for pid, p in zip(data["prediction_id"], proba)])
        if with_labels:
            mon_svc.add_labels(s, settings, model.id, [
                {"prediction_id": pid, "actual_value": int(y), "label_timestamp": pd.Timestamp.now(tz="UTC").to_pydatetime()}
                for pid, y in zip(data["prediction_id"], labels)])

    metadata = {**batch.metadata, "with_labels": with_labels}
    dataset = register_dataset(s, settings, model.id, "production",
                               f"simulation: {scenario_id} ({magnitude})", _records(data),
                               source=f"simulation:{scenario_id}", metadata=metadata)
    return mon_svc.run_monitoring(s, settings, cache, model.id, reference_dataset_id, dataset.id,
                                  monitoring_window=f"simulation-{tag}")
