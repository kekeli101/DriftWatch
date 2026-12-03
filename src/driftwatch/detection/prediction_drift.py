"""Prediction drift: changes in the distribution of model outputs.

Compares current predicted probabilities with those the model produced on
the reference data:

* KS test and PSI on the probability distribution;
* change in the positive-prediction rate at the decision threshold, tested
  with a 2 × 2 chi-square test;
* change in mean predicted probability.

Prediction drift says the model is *behaving* differently. It does not say
the model is *wrong*: a real rise in risky applicants should raise predicted
risk. Performance can only be judged with labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from driftwatch.detection.base import DetectionResult, DetectionStatus, _json_safe
from driftwatch.detection.ks_detector import KSDetector
from driftwatch.detection.psi_detector import PSIDetector


@dataclass
class PredictionDriftResult:
    status: DetectionStatus
    threshold: float
    n_reference: int
    n_current: int
    reference_positive_rate: float | None = None
    current_positive_rate: float | None = None
    positive_rate_change: float | None = None
    positive_rate_p_value: float | None = None
    reference_mean_probability: float | None = None
    current_mean_probability: float | None = None
    ks: DetectionResult | None = None
    psi: DetectionResult | None = None
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "status": self.status.value,
                "threshold": self.threshold,
                "n_reference": self.n_reference,
                "n_current": self.n_current,
                "reference_positive_rate": self.reference_positive_rate,
                "current_positive_rate": self.current_positive_rate,
                "positive_rate_change": self.positive_rate_change,
                "positive_rate_p_value": self.positive_rate_p_value,
                "reference_mean_probability": self.reference_mean_probability,
                "current_mean_probability": self.current_mean_probability,
                "ks": self.ks.to_dict() if self.ks else None,
                "psi": self.psi.to_dict() if self.psi else None,
                "reason": self.reason,
                "details": self.details,
            }
        )


class PredictionDriftDetector:
    def __init__(self, threshold: float = 0.5, n_bins: int = 10, epsilon: float = 1e-4, min_samples: int = 50) -> None:
        self.threshold = threshold
        self.min_samples = min_samples
        self._ks = KSDetector(min_samples=min_samples)
        self._psi = PSIDetector("numerical", n_bins=n_bins, epsilon=epsilon, min_samples=min_samples)
        self._reference: np.ndarray | None = None

    def fit(self, reference_probabilities: np.ndarray) -> PredictionDriftDetector:
        ref = pd.Series(np.asarray(reference_probabilities, dtype=float), name="predicted_probability")
        if ((ref < 0) | (ref > 1)).any():
            raise ValueError("probabilities must lie in [0, 1]")
        self._ks.fit(ref)
        self._psi.fit(ref)
        self._reference = ref.dropna().to_numpy()
        return self

    def detect(self, current_probabilities: np.ndarray) -> PredictionDriftResult:
        if self._reference is None:
            raise RuntimeError("PredictionDriftDetector must be fitted before detect()")
        cur = pd.Series(np.asarray(current_probabilities, dtype=float), name="predicted_probability").dropna()
        if ((cur < 0) | (cur > 1)).any():
            raise ValueError("probabilities must lie in [0, 1]")
        n_ref, n_cur = int(self._reference.size), int(cur.size)
        if n_cur < self.min_samples:
            return PredictionDriftResult(
                DetectionStatus.INSUFFICIENT_DATA, self.threshold, n_ref, n_cur,
                reason=f"needs at least {self.min_samples} predictions",
            )

        ref_pos = int((self._reference >= self.threshold).sum())
        cur_pos = int((cur.to_numpy() >= self.threshold).sum())
        observed = np.array([[ref_pos, n_ref - ref_pos], [cur_pos, n_cur - cur_pos]])
        if (observed.sum(axis=0) == 0).any():
            p_rate = 1.0  # one class never predicted on either side: no evidence of change
        else:
            p_rate = float(stats.chi2_contingency(observed, correction=False).pvalue)

        return PredictionDriftResult(
            DetectionStatus.OK, self.threshold, n_ref, n_cur,
            reference_positive_rate=ref_pos / n_ref,
            current_positive_rate=cur_pos / n_cur,
            positive_rate_change=cur_pos / n_cur - ref_pos / n_ref,
            positive_rate_p_value=p_rate,
            reference_mean_probability=float(self._reference.mean()),
            current_mean_probability=float(cur.mean()),
            ks=self._ks.detect(cur),
            psi=self._psi.detect(cur),
        )
