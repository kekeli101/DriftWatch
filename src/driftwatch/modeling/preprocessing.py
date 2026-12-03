"""Model preprocessing, built as scikit-learn transformers.

The full pipeline takes a DataFrame in canonical raw form (the columns of the
dataset schema) and does every transformation the model needs:

1. fold undocumented category codes into documented ones (``merge_categories``);
2. keep only model input features (no identifier, target or excluded columns);
3. scale numerical features and one-hot encode categorical and ordinal ones.

All of it lives inside the saved model artifact, so a production batch in
canonical form is scored exactly as the training data was. Code outside the
artifact never has to repeat a preprocessing step.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from driftwatch.ingestion.schema import DatasetSchema, FeatureKind, FeatureRole


def merge_categories(df: pd.DataFrame, merges: Mapping[str, Mapping[int, int]]) -> pd.DataFrame:
    """Return a copy of ``df`` with category codes remapped per column.

    Codes not listed in ``merges`` are left unchanged. Columns named in
    ``merges`` but absent from ``df`` raise ``KeyError``, because a silently
    skipped remap would score data differently from training.
    """
    out = df.copy()
    for column, mapping in merges.items():
        if column not in out.columns:
            raise KeyError(f"cannot merge categories: column {column!r} missing")
        out[column] = out[column].replace(dict(mapping))
    return out


def model_feature_groups(
    schema: DatasetSchema, excluded: Iterable[str] = ()
) -> dict[str, list[str]]:
    """Model input columns grouped by how they are encoded.

    Returns ``{"numerical": [...], "categorical": [...]}``. Ordinal features
    are one-hot encoded with the categorical ones: the repayment-status codes
    −2, −1 and 0 do not have a monotonic relationship with default, so a
    single linear coefficient would misrepresent them.
    """
    excluded = set(excluded)
    unknown = excluded - set(schema.column_names)
    if unknown:
        raise KeyError(f"excluded features not in schema: {sorted(unknown)}")

    def pick(*kinds: FeatureKind) -> list[str]:
        return [
            f.name
            for f in schema.features
            if f.role is FeatureRole.FEATURE and f.kind in kinds and f.name not in excluded
        ]

    return {
        "numerical": pick(FeatureKind.NUMERICAL),
        "categorical": pick(FeatureKind.CATEGORICAL, FeatureKind.ORDINAL),
    }


def build_preprocessor(
    schema: DatasetSchema,
    excluded: Iterable[str],
    category_merges: Mapping[str, Mapping[int, int]],
) -> Pipeline:
    """Build the unfitted preprocessing pipeline for raw canonical input."""
    groups = model_feature_groups(schema, excluded)
    encoder = ColumnTransformer(
        transformers=[
            ("numerical", StandardScaler(), groups["numerical"]),
            (
                "categorical",
                # Codes unseen in training (e.g. repayment status 9) encode as
                # all zeros instead of failing; the validator reports them.
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                groups["categorical"],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    merger = FunctionTransformer(
        merge_categories,
        kw_args={"merges": {k: dict(v) for k, v in category_merges.items()}},
        validate=False,
        feature_names_out="one-to-one",
    )
    return Pipeline([("merge_categories", merger), ("encode", encoder)])
