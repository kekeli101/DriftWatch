"""Label-based concept-drift indicators.

Concept drift is a change in P(Y | X). It cannot be seen in unlabelled
features, so this module needs ground-truth labels.

Method: segment calibration-gap comparison
------------------------------------------
For a segment s (one category of a categorical feature, or one reference
quartile of a numerical feature), let

    gap(s) = observed default rate − mean predicted probability

over the rows in s. The model's predictions already account for the features,
so a shift in *who* lands in a segment (covariate shift) moves both terms
together and leaves the gap roughly unchanged. A change in how outcomes
follow from features moves the gap.

For each segment the current gap is compared with the reference gap:

    z = (gap_current − gap_reference) / sqrt(v_current + v_reference)

where v = Σ p_i (1 − p_i) / n² is the variance of the observed rate implied
by the predictions. Two-sided p-values are adjusted across segments with
Benjamini–Hochberg. A segment is flagged when its adjusted p-value is ≤ α
and the gap moved by at least ``min_rate_change`` (an absolute rate change).

Limitations: the variance assumes the model's probabilities are roughly
right on the reference; within-segment covariate shift that the model
handles badly can still move the gap; the reference gap is measured
in-sample on the training data. Results are indicators to investigate, not
proof of concept drift.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from driftwatch.config import ConceptDriftThresholds
from driftwatch.detection.base import _json_safe
from driftwatch.detection.multiple_testing import benjamini_hochberg
from driftwatch.detection.psi_detector import quantile_edges

ALL = "__all__"


@dataclass
class SegmentStats:
    n: int
    observed_rate: float
    predicted_rate: float
    variance: float

    @property
    def gap(self) -> float:
        return self.observed_rate - self.predicted_rate


def _segment_stats(y: np.ndarray, p: np.ndarray) -> SegmentStats:
    n = y.size
    return SegmentStats(n, float(y.mean()), float(p.mean()), float((p * (1 - p)).sum() / n**2))


@dataclass
class ConceptDriftResult:
    available: bool
    segments: list[dict[str, Any]] = field(default_factory=list)
    flagged: list[str] = field(default_factory=list)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(self.__dict__.copy())


class ConceptDriftDetector:
    def __init__(self, segment_features: Iterable[str], categorical: Iterable[str], thresholds: ConceptDriftThresholds) -> None:
        self.segment_features = list(segment_features)
        self.categorical = set(categorical)
        self.thresholds = thresholds
        self._edges: dict[str, np.ndarray] = {}
        self._reference: dict[str, SegmentStats] = {}

    def _segment_labels(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        labels: dict[str, pd.Series] = {}
        for feat in self.segment_features:
            if feat in self.categorical:
                labels[feat] = feat + "=" + df[feat].astype(str)
            else:
                idx = np.searchsorted(self._edges[feat], df[feat].to_numpy(dtype=float), side="left")
                labels[feat] = pd.Series([f"{feat}:q{i + 1}" for i in idx], index=df.index)
        return labels

    def _all_segments(self, df: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict[str, SegmentStats]:
        out = {ALL: _segment_stats(y, p)}
        for series in self._segment_labels(df).values():
            for name, idx in series.groupby(series).groups.items():
                mask = df.index.get_indexer(idx)
                out[str(name)] = _segment_stats(y[mask], p[mask])
        return out

    def fit(self, features: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> ConceptDriftDetector:
        features = features.reset_index(drop=True)
        for feat in self.segment_features:
            if feat not in self.categorical:
                self._edges[feat] = quantile_edges(features[feat].to_numpy(dtype=float), 4)
        self._reference = self._all_segments(features, np.asarray(y, int), np.asarray(p, float))
        return self

    def detect(self, features: pd.DataFrame | None, y: np.ndarray | None, p: np.ndarray | None) -> ConceptDriftResult:
        if features is None or y is None or p is None or len(y) == 0:
            return ConceptDriftResult(False, reason="no ground-truth labels received")
        t = self.thresholds
        features = features.reset_index(drop=True)
        current = self._all_segments(features, np.asarray(y, int), np.asarray(p, float))

        rows = []
        for name, cur in current.items():
            ref = self._reference.get(name)
            if ref is None or cur.n < t.min_segment_labels or ref.n < t.min_segment_labels:
                continue
            se = np.sqrt(cur.variance + ref.variance)
            diff = cur.gap - ref.gap
            z = diff / se if se > 0 else 0.0
            rows.append({
                "segment": name,
                "n_reference": ref.n,
                "n_current": cur.n,
                "reference_observed_rate": ref.observed_rate,
                "current_observed_rate": cur.observed_rate,
                "reference_gap": ref.gap,
                "current_gap": cur.gap,
                "gap_change": diff,
                "z": z,
                "p_value": float(2 * stats.norm.sf(abs(z))),
            })
        if not rows:
            return ConceptDriftResult(
                False, reason=f"no segment has at least {t.min_segment_labels} labels"
            )
        q = benjamini_hochberg([r["p_value"] for r in rows])
        flagged = []
        for row, qv in zip(rows, q):
            row["p_value_adjusted"] = float(qv)
            row["flagged"] = bool(qv <= t.alpha and abs(row["gap_change"]) >= t.min_rate_change)
            if row["flagged"]:
                flagged.append(row["segment"])
        return ConceptDriftResult(True, segments=rows, flagged=flagged)
