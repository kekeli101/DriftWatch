"""Common interface and result type for univariate drift detectors.

A detector is fitted once on a reference sample (``fit``), which lets it
precompute reference statistics such as PSI bin edges or category counts.
It is then applied to any number of current samples (``detect``).

Detectors only measure. They report a statistic, a p-value where the method
has one, and a magnitude score. Whether a measurement counts as drift after
multiple-testing correction, and how severe it is, is decided later, from
the results of all features together.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd


class DetectionStatus(StrEnum):
    OK = "ok"
    INSUFFICIENT_DATA = "insufficient_data"  # too few observations for the method
    NOT_APPLICABLE = "not_applicable"  # test assumptions cannot be met


@dataclass
class DetectionResult:
    """Outcome of one detector applied to one feature."""

    feature: str
    method: str
    status: DetectionStatus
    statistic: float | None = None
    p_value: float | None = None
    drift_score: float | None = None  # magnitude, e.g. PSI or KS distance
    n_reference: int = 0
    n_current: int = 0
    details: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is DetectionStatus.OK

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return _json_safe(data)


def _json_safe(value: Any) -> Any:
    """Convert numpy scalars and containers to plain Python for JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None if np.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


class NotFittedError(RuntimeError):
    pass


class BaseDetector(ABC):
    """Base class. Subclasses implement ``_fit`` and ``_detect``."""

    method: str = "base"

    def __init__(self) -> None:
        self._fitted = False
        self.feature: str | None = None
        self.n_reference = 0

    def fit(self, reference: pd.Series) -> BaseDetector:
        """Learn reference statistics. Missing values are ignored."""
        values = reference.dropna()
        self.feature = str(reference.name)
        self.n_reference = int(values.size)
        self._fit(values)
        self._fitted = True
        return self

    def detect(self, current: pd.Series) -> DetectionResult:
        """Compare a current sample with the fitted reference."""
        if not self._fitted:
            raise NotFittedError(f"{type(self).__name__} must be fitted before detect()")
        values = current.dropna()
        result = self._detect(values)
        result.details.setdefault("n_missing_current", int(current.size - values.size))
        return result

    def _result(self, status: DetectionStatus, n_current: int, **kwargs: Any) -> DetectionResult:
        return DetectionResult(
            feature=self.feature or "",
            method=self.method,
            status=status,
            n_reference=self.n_reference,
            n_current=n_current,
            **kwargs,
        )

    @abstractmethod
    def _fit(self, reference: pd.Series) -> None: ...

    @abstractmethod
    def _detect(self, current: pd.Series) -> DetectionResult: ...
