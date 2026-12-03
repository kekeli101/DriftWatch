"""Population Stability Index, implemented directly.

PSI = Σ_i (a_i − e_i) · ln(a_i / e_i)

where e_i is the reference proportion and a_i the current proportion in bin i.

Binning strategy
----------------
Numerical: bin edges are the reference quantiles at 1/k, 2/k, …, (k−1)/k,
with duplicate edges removed. The outer bins are open, (−∞, e_1] and
(e_last, ∞), so current values outside the reference range are still counted.
Bins are right-closed: x falls in bin i when e_{i−1} < x ≤ e_i. For
discrete or zero-inflated features, deduplication leaves fewer than k bins.
The number actually used is reported.

Categorical: one bin per reference category, plus one bin for categories
never seen in the reference.

Zero-count smoothing
--------------------
A bin with zero proportion on either side makes ln(a/e) infinite. Each
proportion is floored at ``epsilon`` (default 1e-4) and the vector is then
renormalised to sum to 1. This keeps PSI finite, but the value then depends
on ε. A bin with reference share e that is empty in production contributes
about e · ln(e / ε): roughly 0.69 for an empty decile with ε = 1e-4. That is
large, as it should be, since a whole decile vanishing is major drift. A
category new in production behaves the same way in reverse.

PSI is a magnitude measure without a p-value. The 0.10 / 0.25 thresholds are
industry conventions, not significance levels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from driftwatch.detection.base import BaseDetector, DetectionResult, DetectionStatus

UNSEEN = "__unseen__"


def psi_from_proportions(expected: np.ndarray, actual: np.ndarray, epsilon: float) -> tuple[float, np.ndarray]:
    """PSI and per-bin contributions after flooring and renormalising."""
    e = np.maximum(np.asarray(expected, dtype=float), epsilon)
    a = np.maximum(np.asarray(actual, dtype=float), epsilon)
    e /= e.sum()
    a /= a.sum()
    contributions = (a - e) * np.log(a / e)
    return float(contributions.sum()), contributions


def quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Interior bin edges from reference quantiles, deduplicated."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    return np.unique(np.quantile(values, qs, method="linear"))


class PSIDetector(BaseDetector):
    """PSI for numerical (``kind="numerical"``) or categorical features."""

    method = "psi"

    def __init__(
        self,
        kind: str = "numerical",
        n_bins: int = 10,
        epsilon: float = 1e-4,
        min_samples: int = 50,
    ) -> None:
        super().__init__()
        if kind not in ("numerical", "categorical"):
            raise ValueError("kind must be 'numerical' or 'categorical'")
        self.kind = kind
        self.n_bins = n_bins
        self.epsilon = epsilon
        self.min_samples = min_samples
        self.edges: np.ndarray | None = None
        self.categories: list | None = None
        self.reference_proportions: np.ndarray | None = None

    # -- binning ---------------------------------------------------------------

    def _bin_counts(self, values: pd.Series) -> np.ndarray:
        if self.kind == "numerical":
            idx = np.searchsorted(self.edges, values.to_numpy(dtype=float), side="left")
            return np.bincount(idx, minlength=len(self.edges) + 1).astype(float)
        counts = values.value_counts()
        known = [float(counts.get(c, 0)) for c in self.categories]
        unseen = float(counts[~counts.index.isin(self.categories)].sum())
        return np.array(known + [unseen])

    def bin_labels(self) -> list[str]:
        if self.kind == "categorical":
            return [str(c) for c in self.categories] + [UNSEEN]
        bounds = [-np.inf, *self.edges, np.inf]
        return [f"({lo:g}, {hi:g}]" for lo, hi in zip(bounds[:-1], bounds[1:])]

    # -- detector interface --------------------------------------------------------

    def _fit(self, reference: pd.Series) -> None:
        if self.kind == "numerical":
            self.edges = quantile_edges(reference.to_numpy(dtype=float), self.n_bins) if reference.size else np.array([])
        else:
            self.categories = sorted(reference.unique().tolist())
        counts = self._bin_counts(reference)
        total = counts.sum()
        self.reference_proportions = counts / total if total else counts

    def _detect(self, current: pd.Series) -> DetectionResult:
        n = int(current.size)
        if n < self.min_samples or self.n_reference < self.min_samples:
            return self._result(
                DetectionStatus.INSUFFICIENT_DATA, n,
                reason=f"PSI needs at least {self.min_samples} observations per sample",
            )
        n_bins = len(self.reference_proportions)
        populated_reference_bins = int((self.reference_proportions > 0).sum())
        if populated_reference_bins < 2:
            return self._result(
                DetectionStatus.NOT_APPLICABLE, n,
                reason="reference sample is constant; PSI is undefined",
            )
        current_props = self._bin_counts(current) / n
        psi, contributions = psi_from_proportions(self.reference_proportions, current_props, self.epsilon)
        return self._result(
            DetectionStatus.OK, n,
            statistic=psi,
            drift_score=psi,
            details={
                "binning": "reference quantiles" if self.kind == "numerical" else "categories",
                "n_bins": n_bins,
                "bins": self.bin_labels(),
                "reference_proportions": self.reference_proportions.round(6).tolist(),
                "current_proportions": current_props.round(6).tolist(),
                "contributions": contributions.round(6).tolist(),
                "epsilon": self.epsilon,
            },
        )
