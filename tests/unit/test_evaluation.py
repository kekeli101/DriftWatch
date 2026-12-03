import numpy as np
import pytest

from driftwatch.modeling.evaluation import classification_metrics


def test_known_values():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.4, 0.2, 0.6, 0.8, 0.1])
    m = classification_metrics(y, p, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["roc_auc"] == pytest.approx(8 / 9)
    assert m["n_samples"] == 6 and m["n_positive"] == 3
    assert m["unavailable"] == {}


def test_threshold_changes_class_metrics_not_auc():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.3, 0.2, 0.6])
    low, high = classification_metrics(y, p, 0.25), classification_metrics(y, p, 0.75)
    assert low["recall"] == 1.0 and high["recall"] == 0.5
    assert low["roc_auc"] == high["roc_auc"]


def test_single_class_labels_make_auc_unavailable():
    m = classification_metrics(np.zeros(4), np.array([0.1, 0.7, 0.2, 0.3]))
    assert m["roc_auc"] is None and "single class" in m["unavailable"]["roc_auc"]
    assert m["recall"] is None
    assert m["log_loss"] is not None


def test_no_positive_predictions_make_precision_unavailable():
    m = classification_metrics(np.array([1, 0, 1]), np.array([0.1, 0.2, 0.3]))
    assert m["precision"] is None and m["f1"] is None
    assert m["recall"] == 0.0


def test_empty_input_reports_everything_unavailable():
    m = classification_metrics(np.array([]), np.array([]))
    assert m["n_samples"] == 0
    assert m["roc_auc"] is None and m["accuracy"] is None
    assert set(m["unavailable"]) == {"accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"}


@pytest.mark.parametrize(
    "y,p,t",
    [
        ([0, 1], [0.1], 0.5),
        ([0, 2], [0.1, 0.9], 0.5),
        ([0, 1], [0.1, 1.5], 0.5),
        ([0, 1], [0.1, 0.9], 1.0),
    ],
)
def test_invalid_inputs_rejected(y, p, t):
    with pytest.raises(ValueError):
        classification_metrics(np.array(y), np.array(p), t)
