"""Decision engine: severity classification and alert generation.

Consumes the structured results of a monitoring run (never raw data) and
produces:

* an independent status for each dimension: data quality, data drift,
  prediction drift, performance and concept drift;
* an overall status, the worst of the dimensions that could be assessed;
* alerts for every dimension in WARNING or CRITICAL.

UNKNOWN means "could not be assessed" (no labels, too little data, rejected
batch). It is never treated as healthy, but it does not make the overall
status unknown when other dimensions were assessed.

Suggested actions are investigation steps. Nothing here triggers retraining:
that stays a separate engineering decision (spec section 9.3).
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from driftwatch.config import MonitoringConfig
from driftwatch.detection.base import _json_safe
from driftwatch.detection.multiple_testing import benjamini_hochberg


class Severity(StrEnum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


_RANK = {Severity.HEALTHY: 0, Severity.WARNING: 1, Severity.CRITICAL: 2}


def worst(statuses: list[Severity]) -> Severity:
    known = [s for s in statuses if s is not Severity.UNKNOWN]
    return max(known, key=_RANK.__getitem__) if known else Severity.UNKNOWN


class AlertCategory(StrEnum):
    DATA_QUALITY = "data_quality"
    DATA_DRIFT = "data_drift"
    PREDICTION_DRIFT = "prediction_drift"
    PERFORMANCE = "performance"
    CONCEPT_DRIFT = "concept_drift"


SUGGESTED_ACTIONS = {
    AlertCategory.DATA_QUALITY: (
        "Check the upstream data pipeline and collection process for the listed "
        "columns before interpreting any drift results for this batch."
    ),
    AlertCategory.DATA_DRIFT: (
        "Compare reference and production distributions of the affected features; "
        "determine whether the shift reflects a real population change, a "
        "seasonal effect, or a processing change. Check model performance once "
        "labels arrive before deciding on retraining."
    ),
    AlertCategory.PREDICTION_DRIFT: (
        "Check whether the change in predicted risk is explained by the input "
        "drift reported for this run. A change in predictions alone does not mean "
        "the model is less accurate; confirm with labelled performance."
    ),
    AlertCategory.PERFORMANCE: (
        "Investigate which segments drive the drop (see concept-drift segments), "
        "verify label quality and latency, and evaluate whether recalibration or "
        "retraining is justified. Retraining requires a separate decision."
    ),
    AlertCategory.CONCEPT_DRIFT: (
        "Outcomes in the flagged segments no longer follow the model's "
        "expectations. Review recent changes in economic conditions, policy or "
        "labelling for these segments; confirm with more labelled data."
    ),
}


@dataclass
class Alert:
    category: AlertCategory
    severity: Severity
    description: str
    affected_features: list[str]
    evidence: dict[str, Any]
    suggested_action: str
    model_name: str | None = None
    model_version: str | None = None
    monitoring_run_id: str | None = None
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    detected_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    status: str = "open"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["category"] = self.category.value
        data["severity"] = self.severity.value
        return _json_safe(data)


@dataclass
class Decision:
    statuses: dict[str, Severity]
    alerts: list[Alert]

    def to_dict(self) -> dict[str, Any]:
        return {
            "statuses": {k: v.value for k, v in self.statuses.items()},
            "alerts": [a.to_dict() for a in self.alerts],
        }


# --- per-dimension rules ------------------------------------------------------------

def _quality(report: dict) -> tuple[Severity, Alert | None]:
    q = report["data_quality"]
    status = {"valid": Severity.HEALTHY, "warning": Severity.WARNING, "rejected": Severity.CRITICAL}[q["status"]]
    if status is Severity.HEALTHY:
        return status, None
    cols = sorted({i["column"] for i in q["issues"] if i.get("column")})
    codes = sorted({i["code"] for i in q["issues"]})
    desc = ("Batch rejected: " if status is Severity.CRITICAL else "Data quality concerns: ") + ", ".join(codes)
    return status, Alert(AlertCategory.DATA_QUALITY, status, desc, cols, {"issues": q["issues"]}, SUGGESTED_ACTIONS[AlertCategory.DATA_QUALITY])


def _data_drift(report: dict, cfg: MonitoringConfig) -> tuple[Severity, Alert | None]:
    drift = report.get("data_drift")
    if not drift or drift.get("n_tested", 0) == 0:
        return Severity.UNKNOWN, None
    drifted = [f for f in drift["features"] if f["drift_detected"]]
    if not drifted:
        return Severity.HEALTHY, None
    high = [f["feature"] for f in drifted if (f.get("psi") or 0) >= cfg.drift.psi_high]
    critical = bool(high) or len(drifted) >= cfg.drift.critical_feature_count
    status = Severity.CRITICAL if critical else Severity.WARNING
    names = [f["feature"] for f in drifted]
    evidence = {
        f["feature"]: {k: f.get(k) for k in ("method", "statistic", "p_value", "p_value_adjusted", "psi", "psi_level")}
        for f in drifted
    }
    desc = f"Distribution drift in {len(names)} feature(s): {', '.join(names)}"
    if high:
        desc += f"; high PSI in {', '.join(high)}"
    return status, Alert(AlertCategory.DATA_DRIFT, status, desc, names, evidence, SUGGESTED_ACTIONS[AlertCategory.DATA_DRIFT])


def _prediction_drift(report: dict, cfg: MonitoringConfig) -> tuple[Severity, Alert | None]:
    pd_ = report.get("prediction_drift")
    if not pd_ or pd_["status"] != "ok":
        return Severity.UNKNOWN, None
    t = cfg.prediction
    p_values = [p for p in (pd_["ks"]["p_value"] if pd_["ks"] else None, pd_["positive_rate_p_value"]) if p is not None]
    q = benjamini_hochberg(p_values) if p_values else []
    detected = bool(len(q) and min(q) <= t.alpha)
    pd_["detected"] = detected
    psi = (pd_["psi"] or {}).get("drift_score") or 0.0
    rate_change = abs(pd_["positive_rate_change"] or 0.0)
    # Significance alone is not enough: with large batches, shifts too small to
    # matter become significant. Alert only if the change also has magnitude.
    material = psi >= t.psi_moderate or rate_change >= t.positive_rate_change_warning
    pd_["material"] = material
    if not (detected and material):
        return Severity.HEALTHY, None
    critical = psi >= t.psi_high or rate_change >= t.positive_rate_change_critical
    status = Severity.CRITICAL if critical else Severity.WARNING
    desc = (
        f"Predicted positive rate {pd_['reference_positive_rate']:.1%} → {pd_['current_positive_rate']:.1%}; "
        f"mean probability {pd_['reference_mean_probability']:.3f} → {pd_['current_mean_probability']:.3f}; PSI {psi:.3f}"
    )
    evidence = {
        "ks_p_value": pd_["ks"]["p_value"] if pd_["ks"] else None,
        "positive_rate_p_value": pd_["positive_rate_p_value"],
        "psi": psi,
        "positive_rate_change": pd_["positive_rate_change"],
    }
    return status, Alert(AlertCategory.PREDICTION_DRIFT, status, desc, [], evidence, SUGGESTED_ACTIONS[AlertCategory.PREDICTION_DRIFT])


def _performance(report: dict, cfg: MonitoringConfig) -> tuple[Severity, Alert | None]:
    perf = report.get("performance")
    if not perf or not perf["available"]:
        return Severity.UNKNOWN, None
    status = Severity.HEALTHY
    breaches = {}
    for metric, warn, crit in cfg.performance.rules:
        change = perf["changes"].get(metric)
        if change is None:
            continue
        drop = -change
        if drop >= crit:
            level = Severity.CRITICAL
        elif drop >= warn:
            level = Severity.WARNING
        else:
            continue
        breaches[metric] = {
            "baseline": perf["baseline"][metric], "current": perf["metrics"][metric],
            "drop": drop, "warning_drop": warn, "critical_drop": crit, "severity": level.value,
        }
        status = worst([status, level])
    if status is Severity.HEALTHY:
        return status, None
    desc = "Performance below baseline: " + ", ".join(
        f"{m} {b['baseline']:.3f} → {b['current']:.3f}" for m, b in breaches.items()
    )
    evidence = {"n_labels": perf["n_labels"], "breaches": breaches}
    return status, Alert(AlertCategory.PERFORMANCE, status, desc, [], evidence, SUGGESTED_ACTIONS[AlertCategory.PERFORMANCE])


def _concept(report: dict, cfg: MonitoringConfig) -> tuple[Severity, Alert | None]:
    cd = report.get("concept_drift")
    if not cd or not cd["available"]:
        return Severity.UNKNOWN, None
    flagged = cd["flagged"]
    if not flagged:
        return Severity.HEALTHY, None
    status = Severity.CRITICAL if len(flagged) >= cfg.drift.critical_feature_count else Severity.WARNING
    features = sorted({s.split("=")[0].split(":")[0] for s in flagged if s != "__all__"})
    evidence = {s["segment"]: {k: s[k] for k in ("reference_gap", "current_gap", "gap_change", "p_value_adjusted")} for s in cd["segments"] if s["flagged"]}
    desc = f"Outcomes deviate from model expectations in {len(flagged)} segment(s): {', '.join(flagged[:6])}"
    return status, Alert(AlertCategory.CONCEPT_DRIFT, status, desc, features, evidence, SUGGESTED_ACTIONS[AlertCategory.CONCEPT_DRIFT])


def decide(report: dict[str, Any], cfg: MonitoringConfig) -> Decision:
    """Classify each monitoring dimension and generate alerts.

    ``report`` is the dictionary form of a monitoring report (see
    ``monitoring.monitor``). Prediction-drift results gain a ``detected`` key.
    """
    results = {
        "data_quality": _quality(report),
        "data_drift": _data_drift(report, cfg),
        "prediction_drift": _prediction_drift(report, cfg),
        "performance": _performance(report, cfg),
        "concept_drift": _concept(report, cfg),
    }
    statuses = {k: v[0] for k, v in results.items()}
    statuses["overall"] = worst(list(statuses.values()))
    alerts = [a for _, a in results.values() if a is not None]
    meta = report.get("model", {})
    for alert in alerts:
        alert.model_name = meta.get("name")
        alert.model_version = meta.get("version")
        alert.monitoring_run_id = report.get("monitoring_run_id")
    return Decision(statuses, alerts)
