"""Schema validation for incoming batches.

Checks structure and types against a ``DatasetSchema``:

* missing required columns  → error (the batch cannot be monitored);
* unexpected columns         → warning (ignored, not monitored);
* values that cannot be read as numbers → counted per column and converted to
  missing; the quality layer decides whether the rate is acceptable.

Model input features are required. Identifier and target columns are
optional: production batches usually arrive before outcomes are known.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import pandas as pd

from driftwatch.ingestion.schema import DatasetSchema, FeatureRole


class IssueSeverity(StrEnum):
    WARNING = "warning"
    ERROR = "error"


class ValidationOutcome(StrEnum):
    VALID = "valid"
    WARNING = "warning"
    REJECTED = "rejected"


@dataclass
class ValidationIssue:
    code: str
    severity: IssueSeverity
    message: str
    column: str | None = None
    count: int | None = None
    rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass
class SchemaCheck:
    issues: list[ValidationIssue] = field(default_factory=list)
    data: pd.DataFrame | None = None  # schema columns present, coerced to numeric
    invalid_type_counts: dict[str, int] = field(default_factory=dict)


def required_columns(schema: DatasetSchema) -> list[str]:
    return [f.name for f in schema.features if f.role is FeatureRole.FEATURE and f.required]


def check_schema(
    df: pd.DataFrame, schema: DatasetSchema, allowed_extra: Iterable[str] = ()
) -> SchemaCheck:
    """Check columns and coerce values to numbers.

    Returns the issues found and a copy of the schema columns that are
    present, as floats, with unreadable values set to missing.
    """
    result = SchemaCheck()
    allowed = set(schema.column_names) | set(allowed_extra)

    missing = [c for c in required_columns(schema) if c not in df.columns]
    for col in missing:
        result.issues.append(
            ValidationIssue("missing_column", IssueSeverity.ERROR, f"required column {col!r} is missing", col)
        )
    for col in df.columns:
        if col not in allowed:
            result.issues.append(
                ValidationIssue("unexpected_column", IssueSeverity.WARNING, f"column {col!r} is not in the schema and is ignored", str(col))
            )

    present = [c for c in schema.column_names if c in df.columns]
    coerced = pd.DataFrame(index=df.index)
    for col in present:
        raw = df[col]
        numeric = pd.to_numeric(raw, errors="coerce")
        bad = int((numeric.isna() & raw.notna()).sum())
        if bad:
            result.invalid_type_counts[col] = bad
            result.issues.append(
                ValidationIssue(
                    "invalid_type", IssueSeverity.WARNING,
                    f"{bad} value(s) in {col!r} are not numeric", col, bad, bad / max(len(df), 1),
                )
            )
        coerced[col] = numeric.astype(float)
    result.data = coerced
    return result
