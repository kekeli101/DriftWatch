"""Monitoring orchestrator.

``Monitor`` is built once per (model, reference dataset) pair. Building it
fits every detector on the reference data and, if a model is given, records
the model's reference prediction distribution and calibration gaps.
``Monitor.run`` then checks a production batch:

1. validate schema and quality; a rejected batch stops here;
2. univariate drift per feature: KS + PSI for numerical features,
   chi-square + PSI for categorical/ordinal ones, with Benjamini–Hochberg
   correction across features;
3. prediction drift, if a model is available;
4. performance and concept-drift indicators, if labels are available;
5. severity classification and alerts (``alerts.alert_manager.decide``).

The result is a JSON-serialisable report that keeps "not detected" separate
from "not available".
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from driftwatch.alerts.alert_manager import decide
from driftwatch.config import MonitoringConfig
from driftwatch.detection.base import BaseDetector, DetectionResult, _json_safe
from driftwatch.detection.chi_square import ChiSquareDetector
from driftwatch.detection.concept_drift import ConceptDriftDetector
from driftwatch.detection.ks_detector import KSDetector
from driftwatch.detection.multiple_testing import benjamini_hochberg
from driftwatch.detection.prediction_drift import PredictionDriftDetector
from driftwatch.detection.psi_detector import PSIDetector
from driftwatch.ingestion.schema import DatasetSchema, FeatureKind, FeatureRole
from driftwatch.monitoring.performance import evaluate_performance
from driftwatch.monitoring.quality import validate_batch

DEFAULT_SEGMENT_FEATURES = ("pay_1", "limit_bal", "age", "education")


def psi_level(psi: float | None, cfg: MonitoringConfig) -> str | None:
    if psi is None:
        return None
    if psi >= cfg.drift.psi_high:
        return "high"
    if psi >= cfg.drift.psi_moderate:
        return "moderate"
    return "low"


class Monitor:
    def __init__(
        self,
        schema: DatasetSchema,
        reference: pd.DataFrame,
        config: MonitoringConfig,
        model: Pipeline | None = None,
        model_metadata: dict[str, Any] | None = None,
        segment_features: Iterable[str] = DEFAULT_SEGMENT_FEATURES,
        reference_id: str | None = None,
    ) -> None:
        self.schema = schema
        self.config = config
        self.model = model
        self.model_metadata = model_metadata or {}
        self.reference_id = reference_id
        self.decision_threshold = float(self.model_metadata.get("decision_threshold", 0.5))
        self.features = schema.names_by_role(FeatureRole.FEATURE)
        d = config.drift

        self.detectors: dict[str, tuple[BaseDetector, PSIDetector]] = {}
        for name in self.features:
            spec = schema.get(name)
            if spec.kind is FeatureKind.NUMERICAL:
                primary: BaseDetector = KSDetector(min_samples=d.min_samples)
                psi = PSIDetector("numerical", d.psi_bins, d.psi_epsilon, d.min_samples)
            else:
                primary = ChiSquareDetector(d.chi2_min_expected, d.min_samples)
                psi = PSIDetector("categorical", d.psi_bins, d.psi_epsilon, d.min_samples)
            self.detectors[name] = (primary.fit(reference[name]), psi.fit(reference[name]))

        self.prediction_detector: PredictionDriftDetector | None = None
        self.concept_detector: ConceptDriftDetector | None = None
        self.baseline_metrics: dict[str, float] = {}
        if model is not None:
            ref_proba = self.predict(reference)
            self.prediction_detector = PredictionDriftDetector(
                self.decision_threshold, d.psi_bins, d.psi_epsilon, d.min_samples
            ).fit(ref_proba)
            target = schema.target
            if target in reference.columns:
                categorical = [f.name for f in schema.features if f.kind is not FeatureKind.NUMERICAL]
                self.concept_detector = ConceptDriftDetector(
                    [f for f in segment_features if f in reference.columns], categorical, config.concept
                ).fit(reference, reference[target].to_numpy(), ref_proba)
            test_metrics = self.model_metadata.get("metrics", {}).get("test", {})
            self.baseline_metrics = {
                m: test_metrics[m] for m, _, _ in config.performance.rules if test_metrics.get(m) is not None
            }

    # -- scoring -------------------------------------------------------------

    def _model_input(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Rows the model can score (complete features), in schema dtypes."""
        frame = df.copy()
        for spec in self.schema.features:
            if spec.name not in frame.columns:
                frame[spec.name] = 0  # optional columns (id, target) are not model inputs
        complete = frame[self.features].notna().all(axis=1).to_numpy()
        frame = frame.loc[complete, self.schema.column_names].astype(self.schema.dtypes)
        return frame, complete

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Positive-class probabilities for complete rows (incomplete rows are skipped)."""
        if self.model is None:
            raise RuntimeError("no model attached to this monitor")
        frame, _ = self._model_input(df)
        classes = list(self.model.classes_)
        return self.model.predict_proba(frame)[:, classes.index(1)]

    # -- run ---------------------------------------------------------------------

    def _feature_drift(self, data: pd.DataFrame) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for name, (primary, psi_det) in self.detectors.items():
            if name not in data.columns:
                continue
            p_res: DetectionResult = primary.detect(data[name])
            s_res: DetectionResult = psi_det.detect(data[name])
            psi = s_res.drift_score if s_res.ok else None
            rows.append({
                "feature": name,
                "kind": self.schema.get(name).kind.value,
                "method": p_res.method,
                "status": p_res.status.value,
                "reason": p_res.reason,
                "statistic": p_res.statistic,
                "p_value": p_res.p_value,
                "effect_size": p_res.drift_score,
                "psi": psi,
                "psi_level": psi_level(psi, self.config),
                "n_reference": p_res.n_reference,
                "n_current": p_res.n_current,
                "details": {"test": p_res.details, "psi": s_res.details},
            })
        tested = [r for r in rows if r["status"] == "ok"]
        adjusted = benjamini_hochberg([r["p_value"] for r in tested])
        for row, q in zip(tested, adjusted):
            row["p_value_adjusted"] = float(q)
            row["drift_detected"] = bool(q <= self.config.drift.alpha)
        for row in rows:
            row.setdefault("p_value_adjusted", None)
            row.setdefault("drift_detected", False)
        return {
            "correction": "benjamini_hochberg",
            "alpha": self.config.drift.alpha,
            "n_tested": len(tested),
            "n_skipped": len(rows) - len(tested),
            "drifted_features": [r["feature"] for r in rows if r["drift_detected"]],
            "features": rows,
        }

    def run(
        self,
        batch: pd.DataFrame,
        labels: np.ndarray | None = None,
        allowed_extra: Iterable[str] = ("prediction_id",),
        monitoring_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Monitor one production batch and return the report as a dict.

        ``labels`` must align row-for-row with ``batch``; missing labels may be
        NaN. If omitted and the batch contains the target column, that column is
        used.
        """
        started = time.perf_counter()
        report: dict[str, Any] = {
            "monitoring_run_id": monitoring_run_id or str(uuid.uuid4()),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": {
                "name": self.model_metadata.get("model_name"),
                "version": self.model_metadata.get("model_version"),
            },
            "reference_id": self.reference_id,
            "config": self.config.to_dict(),
        }
        validation = validate_batch(batch, self.schema, self.config.quality, allowed_extra)
        report["data_quality"] = validation.to_dict()

        if validation.rejected:
            reason = "batch rejected by validation"
            report["data_drift"] = None
            report["prediction_drift"] = {"status": "not_available", "reason": reason}
            report["performance"] = {"available": False, "reason": reason}
            report["concept_drift"] = {"available": False, "reason": reason}
        else:
            data = validation.data
            report["data_drift"] = self._feature_drift(data)

            proba = None
            complete = None
            if self.model is not None and self.prediction_detector is not None:
                frame, complete = self._model_input(data)
                if len(frame):
                    classes = list(self.model.classes_)
                    proba = self.model.predict_proba(frame)[:, classes.index(1)]
                    pred = self.prediction_detector.detect(proba).to_dict()
                else:
                    pred = {"status": "insufficient_data", "reason": "no complete rows to score"}
                pred["n_unscored_rows"] = int((~complete).sum())
                report["prediction_drift"] = pred
            else:
                report["prediction_drift"] = {"status": "not_available", "reason": "no model attached"}

            target = self.schema.target
            if labels is None and target in batch.columns:
                labels = batch[target].to_numpy(dtype=float)
            if labels is not None and proba is not None:
                y = np.asarray(labels, dtype=float)[complete]
                has_label = ~np.isnan(y)
                y_l, p_l = y[has_label].astype(int), proba[has_label]
                feats_l = data.loc[complete].loc[has_label]
                report["performance"] = evaluate_performance(
                    y_l, p_l, self.baseline_metrics, self.config.performance, self.decision_threshold
                ).to_dict()
                if self.concept_detector is not None:
                    report["concept_drift"] = self.concept_detector.detect(feats_l, y_l, p_l).to_dict()
                else:
                    report["concept_drift"] = {"available": False, "reason": "reference has no labels"}
            else:
                reason = "no model attached" if proba is None else "no ground-truth labels received"
                report["performance"] = {"available": False, "reason": reason}
                report["concept_drift"] = {"available": False, "reason": reason}

        decision = decide(report, self.config)
        report["statuses"] = {k: v.value for k, v in decision.statuses.items()}
        report["overall_status"] = report["statuses"]["overall"]
        report["alerts"] = [a.to_dict() for a in decision.alerts]
        report["execution_seconds"] = round(time.perf_counter() - started, 4)
        return _json_safe(report)
