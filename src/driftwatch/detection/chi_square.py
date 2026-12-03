"""Chi-square test of homogeneity for categorical and ordinal features.

Builds a 2 × K contingency table (reference counts and current counts per
category) and tests it with SciPy's ``chi2_contingency``, without Yates
correction.

Validity
--------
The chi-square approximation needs adequate expected frequencies. This
module applies Cochran's rule: every expected count ≥ 1, and at least 80 %
of expected counts ≥ ``min_expected`` (default 5). When the table fails,
the rarest categories (by pooled count) are merged into one ``__other__``
column, one at a time, until it passes. If fewer than two columns remain,
the result is ``not_applicable`` rather than an invalid p-value. Merged
categories are listed in ``details`` so the aggregation is visible.

Categories present only in the current sample (new) or only in the
reference (vanished) stay in the table and are also reported explicitly.
A new category is often a data-quality signal as much as a drift signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from driftwatch.detection.base import BaseDetector, DetectionResult, DetectionStatus

OTHER = "__other__"


def cochran_ok(expected: np.ndarray, min_expected: float) -> bool:
    return bool((expected >= 1).all() and (expected >= min_expected).mean() >= 0.8)


class ChiSquareDetector(BaseDetector):
    method = "chi_square"

    def __init__(self, min_expected: float = 5.0, min_samples: int = 50) -> None:
        super().__init__()
        self.min_expected = min_expected
        self.min_samples = min_samples
        self.reference_counts: pd.Series | None = None

    def _fit(self, reference: pd.Series) -> None:
        self.reference_counts = reference.value_counts()

    def _detect(self, current: pd.Series) -> DetectionResult:
        n = int(current.size)
        if n < self.min_samples or self.n_reference < self.min_samples:
            return self._result(
                DetectionStatus.INSUFFICIENT_DATA, n,
                reason=f"chi-square needs at least {self.min_samples} observations per sample",
            )
        cur_counts = current.value_counts()
        ref_cats, cur_cats = set(self.reference_counts.index), set(cur_counts.index)
        new = sorted(cur_cats - ref_cats, key=str)
        vanished = sorted(ref_cats - cur_cats, key=str)

        table = pd.DataFrame({"reference": self.reference_counts, "current": cur_counts}).fillna(0)
        table.index = table.index.astype(object)  # allows the string __other__ label
        merged: list = []
        while True:
            if len(table) < 2:
                return self._result(
                    DetectionStatus.NOT_APPLICABLE, n,
                    reason="fewer than two categories remain after merging sparse ones",
                    details={"merged_categories": merged, "new_categories": new, "vanished_categories": vanished},
                )
            observed = table[["reference", "current"]].to_numpy().T
            expected = stats.contingency.expected_freq(observed)
            if cochran_ok(expected, self.min_expected):
                break
            # Merge the rarest non-"other" category into __other__.
            candidates = table.drop(index=OTHER, errors="ignore")
            rarest = candidates.sum(axis=1).idxmin()
            merged.append(rarest)
            other = table.loc[[rarest]].sum()
            if OTHER in table.index:
                other = other + table.loc[OTHER]
            table = table.drop(index=[c for c in (rarest, OTHER) if c in table.index])
            table.loc[OTHER] = other

        res = stats.chi2_contingency(observed, correction=False)
        n_total = observed.sum()
        cramers_v = float(np.sqrt(res.statistic / (n_total * (min(observed.shape) - 1))))
        return self._result(
            DetectionStatus.OK, n,
            statistic=float(res.statistic),
            p_value=float(res.pvalue),
            drift_score=cramers_v,
            details={
                "degrees_of_freedom": int(res.dof),
                "effect_size": "cramers_v",
                "categories": [str(c) for c in table.index],
                "reference_counts": table["reference"].astype(int).tolist(),
                "current_counts": table["current"].astype(int).tolist(),
                "merged_categories": [str(c) for c in merged],
                "new_categories": [str(c) for c in new],
                "vanished_categories": [str(c) for c in vanished],
            },
        )
