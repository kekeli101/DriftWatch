"""Two-sample Kolmogorov–Smirnov test for numerical features.

D = sup_x |F_reference(x) − F_current(x)|, computed with SciPy's ``ks_2samp``
(as the specification directs).

Interpretation notes:

* The test assumes independent observations and continuous distributions.
  Many features here are discrete (``limit_bal`` takes 81 values). With ties,
  the asymptotic p-value is conservative: it overstates p, so it will miss
  some drift rather than invent it.
* With large samples, tiny and operationally irrelevant differences become
  significant. D itself is reported as ``drift_score`` so magnitude can be
  judged separately from significance; PSI gives a second magnitude view.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from driftwatch.detection.base import BaseDetector, DetectionResult, DetectionStatus


class KSDetector(BaseDetector):
    method = "ks"

    def __init__(self, min_samples: int = 50) -> None:
        super().__init__()
        self.min_samples = min_samples
        self._reference: np.ndarray | None = None

    def _fit(self, reference: pd.Series) -> None:
        self._reference = np.sort(reference.to_numpy(dtype=float))

    def _detect(self, current: pd.Series) -> DetectionResult:
        cur = current.to_numpy(dtype=float)
        if cur.size < self.min_samples or self.n_reference < self.min_samples:
            return self._result(
                DetectionStatus.INSUFFICIENT_DATA,
                int(cur.size),
                reason=f"KS needs at least {self.min_samples} observations per sample",
            )
        res = stats.ks_2samp(self._reference, cur, alternative="two-sided", method="auto")
        n_unique = int(np.unique(self._reference).size)
        return self._result(
            DetectionStatus.OK,
            int(cur.size),
            statistic=float(res.statistic),
            p_value=float(res.pvalue),
            drift_score=float(res.statistic),
            details={
                "reference_mean": float(self._reference.mean()),
                "current_mean": float(cur.mean()),
                "reference_std": float(self._reference.std(ddof=1)),
                "current_std": float(cur.std(ddof=1)) if cur.size > 1 else None,
                "reference_unique_values": n_unique,
                "discrete_warning": n_unique < 100,
            },
        )
