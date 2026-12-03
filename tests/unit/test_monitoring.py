"""Prediction drift, performance, concept drift, validation, decisions and the monitor."""

import json

import numpy as np
import pandas as pd
import pytest

from driftwatch import config
from driftwatch.alerts.alert_manager import Severity, decide, worst
from driftwatch.config import ConceptDriftThresholds, MonitoringConfig, PerformanceThresholds, QualityThresholds
from driftwatch.detection.concept_drift import ConceptDriftDetector
from driftwatch.detection.prediction_drift import PredictionDriftDetector
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA as SCHEMA
from driftwatch.monitoring.monitor import Monitor
from driftwatch.monitoring.performance import evaluate_performance
from driftwatch.monitoring.quality import validate_batch
from driftwatch.modeling.train import build_model_pipeline
from tests.conftest import make_canonical_frame

rng = np.random.default_rng(1)
CFG = config.DEFAULT_MONITORING_CONFIG


# --- prediction drift -----------------------------------------------------------

def test_prediction_drift_detects_higher_risk():
    det = PredictionDriftDetector(threshold=0.5).fit(rng.beta(2, 6, 5000))
    same = det.detect(rng.beta(2, 6, 1000))
    higher = det.detect(rng.beta(4, 4, 1000))
    assert same.positive_rate_p_value > 0.01
    assert higher.positive_rate_change > 0.2 and higher.positive_rate_p_value < 1e-10
    assert higher.psi.drift_score > 0.25 and higher.ks.p_value < 1e-10


def test_prediction_drift_validates_probabilities():
    with pytest.raises(ValueError):
        PredictionDriftDetector().fit(np.array([0.2, 1.4]))


# --- performance --------------------------------------------------------------

def test_performance_not_available_without_enough_labels():
    t = PerformanceThresholds(min_labels=100, min_positive_labels=10)
    assert not evaluate_performance(None, None, {}, t).available
    few = evaluate_performance(np.ones(50), np.full(50, 0.6), {}, t)
    assert not few.available and "100" in few.reason
    one_class = evaluate_performance(np.zeros(500), rng.uniform(size=500), {}, t)
    assert not one_class.available and "one class" in one_class.reason


def test_performance_changes_relative_to_baseline():
    y = rng.integers(0, 2, 1000)
    p = np.clip(y * 0.6 + rng.uniform(0, 0.4, 1000), 0, 1)
    res = evaluate_performance(y, p, {"roc_auc": 0.9}, PerformanceThresholds())
    assert res.available
    assert res.changes["roc_auc"] == pytest.approx(res.metrics["roc_auc"] - 0.9)


# --- concept drift ------------------------------------------------------------

def _concept_data(n, flip_rate=0.0, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"seg": r.choice([0, 1], n), "num": r.normal(size=n)})
    p = np.where(df["seg"] == 1, 0.6, 0.2)
    y = (r.random(n) < p).astype(int)
    flip = (df["seg"] == 0).to_numpy() & (y == 0) & (r.random(n) < flip_rate)
    y[flip] = 1
    return df, y, p


def test_concept_drift_flags_changed_segment_only():
    t = ConceptDriftThresholds()
    det = ConceptDriftDetector(["seg", "num"], ["seg"], t).fit(*_concept_data(20000))
    stable = det.detect(*_concept_data(3000, seed=1))
    assert stable.available and stable.flagged == []
    drifted = det.detect(*_concept_data(3000, flip_rate=0.3, seed=2))
    assert "seg=0" in drifted.flagged and "seg=1" not in drifted.flagged


def test_concept_drift_unavailable_without_labels():
    det = ConceptDriftDetector(["seg"], ["seg"], ConceptDriftThresholds()).fit(*_concept_data(1000))
    assert not det.detect(None, None, None).available


# --- validation ---------------------------------------------------------------

Q = QualityThresholds()


def test_clean_batch_is_valid(canonical_frame):
    clean = canonical_frame.assign(education=1, marriage=1)
    assert validate_batch(clean, SCHEMA, Q).outcome.value == "valid"


def test_missing_required_column_rejects(canonical_frame):
    res = validate_batch(canonical_frame.drop(columns="age"), SCHEMA, Q)
    assert res.rejected and any(i.code == "missing_column" for i in res.issues)


def test_optional_columns_may_be_absent(canonical_frame):
    res = validate_batch(canonical_frame.drop(columns=["id", "default_next_month"]), SCHEMA, Q)
    assert not res.rejected


def test_empty_batch_rejected(canonical_frame):
    assert validate_batch(canonical_frame.iloc[:0], SCHEMA, Q).rejected


@pytest.mark.parametrize(
    "mutate,code,rejected",
    [
        (lambda d: d.astype({"age": float}).assign(age=lambda x: x["age"].mask(x.index < 10)), "missing_values", False),
        (lambda d: d.astype({"age": float}).assign(age=lambda x: x["age"].mask(x.index < 150)), "missing_values", True),
        (lambda d: d.assign(age=lambda x: x["age"].mask(x.index < 5, 150)), "out_of_range", False),
        (lambda d: d.assign(age=lambda x: x["age"].mask(x.index < 100, 150)), "invalid_values", True),
        (lambda d: d.astype({"limit_bal": object}).assign(limit_bal=lambda x: x["limit_bal"].mask(x.index < 3, "abc")), "invalid_type", False),
        (lambda d: d.assign(sex=lambda x: x["sex"].mask(x.index < 1, 3)), "unknown_category", True),
        (lambda d: d.assign(education=lambda x: x["education"].mask(x.index < 4, 9)), "unknown_category", False),
        (lambda d: d.assign(education=lambda x: x["education"].mask(x.index < 100, 9)), "unknown_category", True),
        (lambda d: pd.concat([d, d.iloc[:40]], ignore_index=True), "duplicate_rows", False),
        (lambda d: d.assign(extra=1), "unexpected_column", False),
    ],
)
def test_quality_issues_detected(canonical_frame, mutate, code, rejected):
    res = validate_batch(mutate(canonical_frame), SCHEMA, Q)
    assert any(i.code == code for i in res.issues), [i.code for i in res.issues]
    assert res.rejected is rejected


# --- decision engine ----------------------------------------------------------

def test_worst_ignores_unknown():
    assert worst([Severity.UNKNOWN, Severity.HEALTHY]) is Severity.HEALTHY
    assert worst([Severity.WARNING, Severity.CRITICAL, Severity.UNKNOWN]) is Severity.CRITICAL
    assert worst([Severity.UNKNOWN]) is Severity.UNKNOWN


def _report(**overrides):
    base = {
        "data_quality": {"status": "valid", "issues": []},
        "data_drift": {"n_tested": 2, "features": [
            {"feature": "a", "drift_detected": False, "psi": 0.01},
            {"feature": "b", "drift_detected": False, "psi": 0.02},
        ]},
        "prediction_drift": {"status": "not_available"},
        "performance": {"available": False},
        "concept_drift": {"available": False},
    }
    base.update(overrides)
    return base


def test_healthy_report_has_no_alerts_and_unknown_dimensions():
    d = decide(_report(), CFG)
    assert d.statuses["overall"] is Severity.HEALTHY
    assert d.statuses["performance"] is Severity.UNKNOWN
    assert d.alerts == []


def test_moderate_and_high_drift_severity():
    warn = decide(_report(data_drift={"n_tested": 2, "features": [
        {"feature": "a", "drift_detected": True, "psi": 0.12, "method": "ks"},
        {"feature": "b", "drift_detected": False, "psi": 0.01},
    ]}), CFG)
    assert warn.statuses["data_drift"] is Severity.WARNING
    assert warn.alerts[0].affected_features == ["a"]
    crit = decide(_report(data_drift={"n_tested": 1, "features": [
        {"feature": "a", "drift_detected": True, "psi": 0.4, "method": "ks"},
    ]}), CFG)
    assert crit.statuses["data_drift"] is Severity.CRITICAL


def test_performance_drop_thresholds():
    perf = {"available": True, "n_labels": 500, "baseline": {"roc_auc": 0.75, "f1": 0.43, "recall": 0.33},
            "metrics": {"roc_auc": 0.70, "f1": 0.42, "recall": 0.32},
            "changes": {"roc_auc": -0.05, "f1": -0.01, "recall": -0.01}}
    d = decide(_report(performance=perf), CFG)
    assert d.statuses["performance"] is Severity.WARNING
    assert "roc_auc" in d.alerts[0].evidence["breaches"]


def test_rejected_batch_is_critical_quality_and_unknown_drift():
    d = decide(_report(data_quality={"status": "rejected", "issues": [{"code": "missing_column", "column": "age"}]}, data_drift=None), CFG)
    assert d.statuses["data_quality"] is Severity.CRITICAL
    assert d.statuses["data_drift"] is Severity.UNKNOWN
    assert d.statuses["overall"] is Severity.CRITICAL


def test_config_round_trip():
    cfg = MonitoringConfig.from_dict(json.loads(json.dumps(CFG.to_dict())))
    assert cfg == CFG


# --- monitor end to end on synthetic data -----------------------------------------

@pytest.fixture(scope="module")
def monitor():
    ref = make_canonical_frame(4000, seed=10)
    model = build_model_pipeline("logistic_regression", SCHEMA, ("sex",), config.CATEGORY_MERGES, 0)
    model.fit(ref, ref["default_next_month"])
    meta = {"model_name": "m", "model_version": "1", "decision_threshold": 0.5,
            "metrics": {"test": {"roc_auc": 0.6, "f1": 0.3, "recall": 0.3}}}
    return Monitor(SCHEMA, ref, CFG, model, meta, reference_id="ref-1")


def test_monitor_stable_batch_is_healthy(monitor):
    report = monitor.run(make_canonical_frame(1500, seed=11).drop(columns="default_next_month"))
    assert report["data_quality"]["status"] == "valid" or report["statuses"]["data_quality"] == "warning"
    assert report["statuses"]["data_drift"] == "healthy"
    assert report["performance"]["available"] is False
    assert report["statuses"]["performance"] == "unknown"
    json.dumps(report)  # serialisable


def test_monitor_detects_numeric_shift_and_reports_evidence(monitor):
    batch = make_canonical_frame(1500, seed=12)
    batch["age"] = batch["age"] + 15
    report = monitor.run(batch)
    assert "age" in report["data_drift"]["drifted_features"]
    age = next(f for f in report["data_drift"]["features"] if f["feature"] == "age")
    assert age["method"] == "ks" and age["p_value_adjusted"] <= 0.05 and age["psi"] > 0.25
    assert any(a["category"] == "data_drift" and "age" in a["affected_features"] for a in report["alerts"])
    assert report["performance"]["available"] is True


def test_monitor_rejected_batch_produces_no_drift_report(monitor):
    batch = make_canonical_frame(500, seed=13).drop(columns="pay_3")
    report = monitor.run(batch)
    assert report["data_quality"]["status"] == "rejected"
    assert report["data_drift"] is None
    assert report["overall_status"] == "critical"


def test_monitor_scores_only_complete_rows(monitor):
    batch = make_canonical_frame(600, seed=14).astype({"age": float})
    batch.loc[batch.index[:20], "age"] = np.nan
    report = monitor.run(batch)
    assert report["prediction_drift"]["n_unscored_rows"] == 20
    assert report["prediction_drift"]["n_current"] == 580


def _pred(psi, rate_change, p=1e-6):
    return {"status": "ok", "ks": {"p_value": p}, "positive_rate_p_value": p, "psi": {"drift_score": psi},
            "positive_rate_change": rate_change, "reference_positive_rate": 0.12,
            "current_positive_rate": 0.12 + rate_change, "reference_mean_probability": 0.22,
            "current_mean_probability": 0.23}


def test_prediction_drift_needs_significance_and_magnitude():
    tiny = decide(_report(prediction_drift=_pred(0.015, 0.005)), CFG)
    assert tiny.statuses["prediction_drift"] is Severity.HEALTHY  # significant but immaterial
    moderate = decide(_report(prediction_drift=_pred(0.12, 0.02)), CFG)
    assert moderate.statuses["prediction_drift"] is Severity.WARNING
    big_rate = decide(_report(prediction_drift=_pred(0.05, 0.11)), CFG)
    assert big_rate.statuses["prediction_drift"] is Severity.CRITICAL
    not_significant = decide(_report(prediction_drift=_pred(0.3, 0.2, p=0.4)), CFG)
    assert not_significant.statuses["prediction_drift"] is Severity.HEALTHY
