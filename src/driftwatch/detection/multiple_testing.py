"""Multiple-testing correction.

When 23 features are tested at α = 0.05 under no drift, the chance of at
least one false positive is about 1 − 0.95²³ ≈ 69 %. The Benjamini–Hochberg
procedure controls the false discovery rate instead: the expected share of
flagged features that did not really drift. It is valid under independence
and under positive dependence (PRDS), and approximate under other
dependence. Features in this dataset are correlated (the six monthly bill
amounts especially), which section 19 of the specification acknowledges.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Return BH-adjusted p-values (q-values), in the input order.

    q_(i) = min_{j ≥ i} ( m · p_(j) / j ), capped at 1, where p_(1) ≤ … ≤ p_(m).
    A hypothesis is rejected at FDR level α when its adjusted value is ≤ α.
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    if p.size == 0:
        return p.copy()
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("p-values must lie in [0, 1]")
    m = p.size
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted
