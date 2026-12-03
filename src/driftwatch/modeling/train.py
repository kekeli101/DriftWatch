"""Model definitions, cross-validation and fitting."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from driftwatch.ingestion.schema import DatasetSchema
from driftwatch.modeling.preprocessing import build_preprocessor

MODEL_ALGORITHMS = ("logistic_regression", "random_forest")

CV_SCORING = {
    "roc_auc": "roc_auc",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "log_loss": "neg_log_loss",
}


def make_estimator(algorithm: str, seed: int) -> ClassifierMixin:
    """Return an unfitted classifier with the project's fixed hyperparameters.

    No hyperparameter search is done for the baseline. These are reasonable
    defaults, recorded in model metadata through ``get_params``.
    """
    if algorithm == "logistic_regression":
        return LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    if algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"unknown algorithm {algorithm!r}; expected one of {MODEL_ALGORITHMS}")


def build_model_pipeline(
    algorithm: str,
    schema: DatasetSchema,
    excluded: Iterable[str],
    category_merges: Mapping[str, Mapping[int, int]],
    seed: int,
) -> Pipeline:
    """Preprocessing plus classifier, accepting raw canonical rows."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor(schema, excluded, category_merges)),
            ("classifier", make_estimator(algorithm, seed)),
        ]
    )


def cross_validate_pipeline(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, seed: int, folds: int = 5
) -> dict[str, dict[str, float]]:
    """Stratified k-fold CV on the training data only.

    Returns the mean and standard deviation of each metric across folds.
    Log loss is reported as a positive number (lower is better).
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=CV_SCORING)
    summary: dict[str, dict[str, float]] = {}
    for name in CV_SCORING:
        values = np.asarray(scores[f"test_{name}"], dtype=float)
        if name == "log_loss":
            values = -values
        summary[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    return summary


def predict_proba_positive(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Probability of the positive class (default = 1)."""
    classes = list(pipeline.classes_)
    return pipeline.predict_proba(X)[:, classes.index(1)]


def estimator_params(pipeline: Pipeline) -> dict[str, Any]:
    """JSON-safe hyperparameters of the classifier step."""
    params = pipeline.named_steps["classifier"].get_params()
    return {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, type(None)))}
