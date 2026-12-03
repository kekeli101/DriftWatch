"""Classification metrics for a binary model.

Kept independent of training so the monitoring layer can reuse it to score
predictions against delayed labels. A metric that cannot be computed from
the inputs is returned as ``None`` with a reason, never as a misleading number.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Compute binary classification metrics from positive-class probabilities.

    Returns accuracy, precision, recall, F1 (all for the positive class),
    ROC-AUC, log loss, the confusion matrix, counts, and the threshold used.
    ``unavailable`` maps each metric that could not be computed to the reason.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_true.shape != y_proba.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_proba must be 1-D arrays of equal length")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1")
    if y_true.size and not np.isin(y_true, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if y_proba.size and ((y_proba < 0) | (y_proba > 1)).any():
        raise ValueError("y_proba must lie in [0, 1]")

    result: dict[str, Any] = {
        "threshold": threshold,
        "n_samples": int(y_true.size),
        "n_positive": int(y_true.sum()),
        "unavailable": {},
    }
    if y_true.size == 0:
        for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
            result[name] = None
            result["unavailable"][name] = "no samples"
        result["confusion_matrix"] = None
        return result

    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    result["accuracy"] = float(accuracy_score(y_true, y_pred))

    if tp + fp == 0:
        result["precision"] = None
        result["unavailable"]["precision"] = "no positive predictions"
    else:
        result["precision"] = float(precision_score(y_true, y_pred, zero_division=0))

    if tp + fn == 0:
        result["recall"] = None
        result["unavailable"]["recall"] = "no positive labels"
    else:
        result["recall"] = float(recall_score(y_true, y_pred, zero_division=0))

    if result["precision"] is None or result["recall"] is None:
        result["f1"] = None
        result["unavailable"]["f1"] = "precision or recall unavailable"
    else:
        result["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    if len(np.unique(y_true)) < 2:
        result["roc_auc"] = None
        result["unavailable"]["roc_auc"] = "labels contain a single class"
    else:
        result["roc_auc"] = float(roc_auc_score(y_true, y_proba))

    result["log_loss"] = float(log_loss(y_true, y_proba, labels=[0, 1]))
    return result
