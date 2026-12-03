"""Generate production batches with controlled, recorded drift.

Every batch is drawn from a *source* dataset that was never used for
training: the production-holdout partition. The reference and holdout are
random partitions of the same data, so an unmodified sample is a genuine
no-drift batch.

Two ways of creating drift
--------------------------
* **Transformation** (numerical drift, quality failures): values are changed
  directly. Only the targeted columns change, so any other flagged feature is
  a false positive.
* **Selection** (categorical and prediction drift): rows are re-sampled with
  unequal weights. This changes a feature's distribution while keeping each
  row internally consistent. Correlated features shift too, as they would in
  a real population change, so flags on them are not errors.

Concept drift changes labels only: features are sampled unchanged, and
outcomes in a segment are regenerated to follow a different P(Y | X).

Every batch carries metadata (spec section 8.2): scenario, seed, affected
features, magnitude, size, reference and production versions, and the
expected condition. The production version is the SHA-256 of the batch
contents, so any batch can be identified and regenerated exactly.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from driftwatch.ingestion.schema import DatasetSchema


@dataclass
class SimulatedBatch:
    data: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


def batch_fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 of the batch's CSV representation."""
    return hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


class DriftGenerator:
    """Draws batches from ``source`` with recorded, reproducible changes.

    ``score_fn`` (optional) maps a canonical DataFrame to positive-class
    probabilities. It is needed only for the prediction-drift scenario.
    """

    def __init__(
        self,
        source: pd.DataFrame,
        schema: DatasetSchema,
        reference_version: str = "unknown",
        score_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    ) -> None:
        self.source = source.reset_index(drop=True)
        self.schema = schema
        self.reference_version = reference_version
        self.score_fn = score_fn
        self.target = schema.target

    # -- helpers ---------------------------------------------------------------

    def _sample(self, n: int, rng: np.random.Generator, weights: np.ndarray | None = None) -> pd.DataFrame:
        replace = weights is not None or n > len(self.source)
        p = None if weights is None else weights / weights.sum()
        idx = rng.choice(len(self.source), size=n, replace=replace, p=p)
        return self.source.iloc[idx].reset_index(drop=True)

    def _finish(self, data: pd.DataFrame, scenario: str, seed: int, n: int, features: Sequence[str],
                magnitude: Any, expected: dict[str, Any], **extra: Any) -> SimulatedBatch:
        meta = {
            "scenario": scenario,
            "simulated": True,
            "seed": seed,
            "n": n,
            "affected_features": list(features),
            "magnitude": magnitude,
            "reference_version": self.reference_version,
            "production_version": batch_fingerprint(data),
            "expected": expected,
            **extra,
        }
        return SimulatedBatch(data, meta)

    def _check_features(self, features: Sequence[str]) -> None:
        unknown = [f for f in features if f not in self.source.columns]
        if unknown:
            raise KeyError(f"features not in source data: {unknown}")

    # -- scenarios ---------------------------------------------------------------

    def no_drift(self, n: int, seed: int) -> SimulatedBatch:
        """Scenario A: a plain random sample of the source."""
        rng = np.random.default_rng(seed)
        return self._finish(self._sample(n, rng), "no_drift", seed, n, [], 0.0,
                            {"data_drift": False, "prediction_drift": False, "concept_drift": False, "quality_issue": False})

    def numerical_shift(self, n: int, seed: int, features: Sequence[str], magnitude: float,
                        mode: str = "scale") -> SimulatedBatch:
        """Scenario B: transform numerical features.

        ``mode="scale"`` multiplies values by (1 + magnitude): a relative change
        in location and spread, e.g. 0.2 means "20 % higher".
        ``mode="variance"`` stretches values around the reference mean by
        (1 + magnitude), leaving the mean roughly unchanged.
        Values are rounded back to integers to keep the schema's dtype.
        """
        self._check_features(features)
        if mode not in ("scale", "variance"):
            raise ValueError("mode must be 'scale' or 'variance'")
        rng = np.random.default_rng(seed)
        data = self._sample(n, rng)
        for f in features:
            x = data[f].astype(float)
            if mode == "scale":
                x = x * (1 + magnitude)
            else:
                mu = self.source[f].mean()
                x = mu + (x - mu) * (1 + magnitude)
            data[f] = np.round(x).astype(data[f].dtype)
        return self._finish(data, f"numerical_{mode}", seed, n, features, magnitude,
                            {"data_drift": True, "concept_drift": False, "quality_issue": False})

    def categorical_shift(self, n: int, seed: int, feature: str, category: Any, target_share: float) -> SimulatedBatch:
        """Scenario C: re-sample so ``category`` makes up ``target_share`` of ``feature``.

        Rows are drawn from the source by selection, so their other values stay
        consistent. Features correlated with ``feature`` shift as well.
        """
        self._check_features([feature])
        if not 0 < target_share < 1:
            raise ValueError("target_share must be strictly between 0 and 1")
        in_cat = (self.source[feature] == category).to_numpy()
        if not in_cat.any():
            raise ValueError(f"category {category!r} does not occur in {feature!r}")
        rng = np.random.default_rng(seed)
        weights = np.where(in_cat, target_share / in_cat.sum(), (1 - target_share) / (~in_cat).sum())
        data = self._sample(n, rng, weights)
        return self._finish(data, "categorical_shift", seed, n, [feature],
                            {"category": category, "target_share": target_share,
                             "source_share": float(in_cat.mean())},
                            {"data_drift": True, "concept_drift": False, "quality_issue": False})

    def prediction_shift(self, n: int, seed: int, strength: float) -> SimulatedBatch:
        """Scenario F: over-sample applicants the model scores as risky.

        Weights are proportional to p^strength, where p is the model's
        probability, so strength 0 is no drift. Prediction drift is caused here,
        as in practice, by a shift in the input population.
        """
        if self.score_fn is None:
            raise RuntimeError("prediction_shift needs a score_fn")
        rng = np.random.default_rng(seed)
        p = np.clip(self.score_fn(self.source), 1e-6, 1)
        data = self._sample(n, rng, p**strength)
        return self._finish(data, "prediction_shift", seed, n, [], strength,
                            {"prediction_drift": strength > 0, "data_drift": strength > 0,
                             "concept_drift": False, "quality_issue": False})

    def concept_shift(self, n: int, seed: int, magnitude: float,
                      segment: Callable[[pd.DataFrame], pd.Series] | None = None,
                      segment_name: str = "pay_1 <= 0") -> SimulatedBatch:
        """Scenario G: change P(Y | X) in a segment while leaving X untouched.

        In the segment (default: applicants not currently in payment delay),
        each non-defaulter becomes a defaulter with probability ``magnitude``.
        Default rates in the segment rise, but the features look the same.
        """
        rng = np.random.default_rng(seed)
        data = self._sample(n, rng)
        mask = (segment(data) if segment else data["pay_1"] <= 0).to_numpy()
        flip = mask & (data[self.target].to_numpy() == 0) & (rng.random(n) < magnitude)
        data.loc[flip, self.target] = 1
        return self._finish(data, "concept_shift", seed, n, [self.target], magnitude,
                            {"concept_drift": magnitude > 0, "data_drift": False, "quality_issue": False},
                            segment=segment_name, labels_changed=int(flip.sum()))

    def quality_failure(self, n: int, seed: int, kind: str, rate: float = 0.1,
                        column: str = "age") -> SimulatedBatch:
        """Scenario H: inject a data-quality failure.

        kinds: ``missing``, ``duplicates``, ``invalid_type``, ``out_of_range``,
        ``unexpected_category``, ``missing_column``.
        """
        rng = np.random.default_rng(seed)
        data = self._sample(n, rng)
        k = max(1, int(round(rate * n)))
        rows = rng.choice(n, size=k, replace=False)
        if kind == "missing":
            data[column] = data[column].astype(float)
            data.loc[rows, column] = np.nan
        elif kind == "duplicates":
            keep = data.iloc[: n - k]
            data = pd.concat([keep, keep.iloc[rng.choice(n - k, size=k)]], ignore_index=True)
        elif kind == "invalid_type":
            data[column] = data[column].astype(object)
            data.loc[rows, column] = "unknown"
        elif kind == "out_of_range":
            spec = self.schema.get(column)
            bad = (spec.max_value + 50) if spec.max_value is not None else (spec.min_value - 1000)
            data.loc[rows, column] = bad
        elif kind == "unexpected_category":
            data.loc[rows, column] = 99
        elif kind == "missing_column":
            data = data.drop(columns=column)
        else:
            raise ValueError(f"unknown quality failure kind {kind!r}")
        return self._finish(data, f"quality_{kind}", seed, n, [column], rate,
                            {"quality_issue": True})

    # -- sequences -----------------------------------------------------------------

    def sudden(self, windows: int, change_at: int, n: int, seed: int,
               make_drifted: Callable[[int, int], SimulatedBatch]) -> list[SimulatedBatch]:
        """Scenario D: no drift before window ``change_at``, full drift from it on.

        ``make_drifted(n, seed)`` produces one drifted batch.
        """
        out = []
        for w in range(windows):
            s = seed + w
            b = make_drifted(n, s) if w >= change_at else self.no_drift(n, s)
            b.metadata.update(window=w, sequence="sudden", change_at=change_at)
            out.append(b)
        return out

    def gradual(self, windows: int, n: int, seed: int, max_magnitude: float,
                make_drifted: Callable[[int, int, float], SimulatedBatch]) -> list[SimulatedBatch]:
        """Scenario E: magnitude rises linearly from 0 to ``max_magnitude``.

        ``make_drifted(n, seed, magnitude)`` produces one batch.
        """
        out = []
        for w in range(windows):
            magnitude = max_magnitude * w / max(windows - 1, 1)
            b = make_drifted(n, seed + w, magnitude) if magnitude > 0 else self.no_drift(n, seed + w)
            b.metadata.update(window=w, sequence="gradual", window_magnitude=magnitude)
            out.append(b)
        return out
