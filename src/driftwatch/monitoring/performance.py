"""Model performance monitoring against delayed ground-truth labels.

Uses the same metric code as model evaluation, so production metrics are
directly comparable with the baseline recorded at training time. A window
with too few labels, or too few positive labels, is reported as
``not_available`` with a reason, never scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from driftwatch.config import PerformanceThresholds
from driftwatch.detection.base import _json_safe
from driftwatch.modeling.evaluation import classification_metrics


@dataclass
class PerformanceResult:
    available: bool
    n_labels: int
    n_positive: int
    metrics: dict[str, Any] = field(default_factory=dict)
    baseline: dict[str, float] = field(default_factory=dict)
    changes: dict[str, float] = field(default_factory=dict)  # current − baseline
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(self.__dict__.copy())


def evaluate_performance(
    y_true: np.ndarray | None,
    y_proba: np.ndarray | None,
    baseline: dict[str, float],
    thresholds: PerformanceThresholds,
    decision_threshold: float = 0.5,
) -> PerformanceResult:
    """Score a window of labelled predictions and compare with the baseline."""
    if y_true is None or y_proba is None or len(y_true) == 0:
        return PerformanceResult(False, 0, 0, reason="no ground-truth labels received")
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    n, n_pos = int(y_true.size), int(y_true.sum())
    if n < thresholds.min_labels:
        return PerformanceResult(
            False, n, n_pos,
            reason=f"{n} labels received; at least {thresholds.min_labels} required",
        )
    if n_pos < thresholds.min_positive_labels or n - n_pos < thresholds.min_positive_labels:
        return PerformanceResult(
            False, n, n_pos,
            reason=(
                f"too few labels of one class ({n_pos} positive, {n - n_pos} negative); "
                f"at least {thresholds.min_positive_labels} of each required"
            ),
        )
    metrics = classification_metrics(y_true, y_proba, decision_threshold)
    changes = {
        name: metrics[name] - baseline[name]
        for name in baseline
        if metrics.get(name) is not None and baseline.get(name) is not None
    }
    return PerformanceResult(True, n, n_pos, metrics=metrics, baseline=dict(baseline), changes=changes)
