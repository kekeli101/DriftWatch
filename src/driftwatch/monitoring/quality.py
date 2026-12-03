"""Batch validation: schema checks plus data-quality checks.

``validate_batch`` is the gate in front of the detection engine. Its outcome:

* VALID: no issues;
* WARNING: usable, but with quality concerns reported as issues;
* REJECTED: the batch must not go through drift detection, because its
  results would mostly reflect broken data rather than a changed population.

Quality checks (limits from ``QualityThresholds``):

=====================  =====================================================
empty batch            rejected below ``min_rows``
missing values         warn above ``missing_rate_warning``, reject above
                       ``missing_rate_reject`` (per column)
invalid values         wrong type or outside the schema range; warn if any,
                       reject above ``invalid_rate_reject`` (per column)
unknown categories     REJECT-policy columns: any → rejected; WARN-policy:
                       warn, reject above ``unknown_category_rate_reject``
duplicate rows         on feature columns; warn above ``duplicate_rate_warning``
duplicate identifiers  warn
=====================  =====================================================
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from driftwatch.config import QualityThresholds
from driftwatch.ingestion.schema import CategoryPolicy, DatasetSchema, FeatureRole
from driftwatch.ingestion.validator import (
    IssueSeverity,
    ValidationIssue,
    ValidationOutcome,
    check_schema,
)


@dataclass
class BatchValidation:
    outcome: ValidationOutcome
    issues: list[ValidationIssue] = field(default_factory=list)
    data: pd.DataFrame | None = None
    n_rows: int = 0
    missing_rates: dict[str, float] = field(default_factory=dict)

    @property
    def rejected(self) -> bool:
        return self.outcome is ValidationOutcome.REJECTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.outcome.value,
            "n_rows": self.n_rows,
            "issues": [i.to_dict() for i in self.issues],
            "missing_rates": {k: round(v, 6) for k, v in self.missing_rates.items() if v > 0},
        }


def _outcome(issues: list[ValidationIssue]) -> ValidationOutcome:
    if any(i.severity is IssueSeverity.ERROR for i in issues):
        return ValidationOutcome.REJECTED
    if issues:
        return ValidationOutcome.WARNING
    return ValidationOutcome.VALID


def validate_batch(
    df: pd.DataFrame,
    schema: DatasetSchema,
    thresholds: QualityThresholds,
    allowed_extra: Iterable[str] = (),
) -> BatchValidation:
    n = int(len(df))
    if n < thresholds.min_rows:
        issue = ValidationIssue("empty_batch", IssueSeverity.ERROR, f"batch has {n} rows; at least {thresholds.min_rows} required", count=n)
        return BatchValidation(ValidationOutcome.REJECTED, [issue], None, n)

    check = check_schema(df, schema, allowed_extra)
    issues = list(check.issues)
    data = check.data
    missing_rates: dict[str, float] = {}

    for spec in schema.features:
        if spec.name not in data.columns:
            continue
        col = data[spec.name]
        raw_missing = int(df[spec.name].isna().sum())
        rate = raw_missing / n
        missing_rates[spec.name] = rate
        if spec.role is FeatureRole.FEATURE and rate > thresholds.missing_rate_warning:
            severity = IssueSeverity.ERROR if rate > thresholds.missing_rate_reject else IssueSeverity.WARNING
            issues.append(ValidationIssue("missing_values", severity, f"{rate:.1%} of {spec.name!r} is missing", spec.name, raw_missing, rate))

        values = col.dropna()
        invalid_type = check.invalid_type_counts.get(spec.name, 0)
        out_of_range = 0
        if spec.min_value is not None:
            out_of_range += int((values < spec.min_value).sum())
        if spec.max_value is not None:
            out_of_range += int((values > spec.max_value).sum())
        if out_of_range:
            issues.append(ValidationIssue("out_of_range", IssueSeverity.WARNING, f"{out_of_range} value(s) in {spec.name!r} are outside the allowed range", spec.name, out_of_range, out_of_range / n))
        invalid_rate = (out_of_range + invalid_type) / n
        if invalid_rate > thresholds.invalid_rate_reject:
            issues.append(ValidationIssue("invalid_values", IssueSeverity.ERROR, f"{invalid_rate:.1%} of {spec.name!r} is invalid (wrong type or out of range)", spec.name, out_of_range + invalid_type, invalid_rate))

        if spec.allowed_values is not None:
            unknown_mask = ~values.isin([float(v) for v in spec.allowed_values])
            unknown = int(unknown_mask.sum())
            if unknown:
                unknown_rate = unknown / n
                codes = sorted(values[unknown_mask].unique().tolist())[:10]
                reject = spec.category_policy is CategoryPolicy.REJECT or unknown_rate > thresholds.unknown_category_rate_reject
                issues.append(ValidationIssue(
                    "unknown_category", IssueSeverity.ERROR if reject else IssueSeverity.WARNING,
                    f"{unknown} value(s) in {spec.name!r} are not allowed categories: {codes}",
                    spec.name, unknown, unknown_rate,
                ))

    feature_cols = [c for c in schema.names_by_role(FeatureRole.FEATURE) if c in data.columns]
    if feature_cols:
        dup = int(data[feature_cols].duplicated().sum())
        if dup / n > thresholds.duplicate_rate_warning:
            issues.append(ValidationIssue("duplicate_rows", IssueSeverity.WARNING, f"{dup} row(s) ({dup / n:.1%}) duplicate another row's features", count=dup, rate=dup / n))
    for id_col in schema.names_by_role(FeatureRole.IDENTIFIER):
        if id_col in data.columns:
            dup_ids = int(data[id_col].dropna().duplicated().sum())
            if dup_ids:
                issues.append(ValidationIssue("duplicate_identifiers", IssueSeverity.WARNING, f"{dup_ids} duplicate value(s) in {id_col!r}", id_col, dup_ids, dup_ids / n))

    return BatchValidation(_outcome(issues), issues, data, n, missing_rates)
