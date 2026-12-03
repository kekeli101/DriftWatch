"""Checks against the artifacts produced by ``scripts/train_model.py``.

Skipped unless the script has been run.
"""

import json

import pytest

from driftwatch import config
from driftwatch.ingestion.loader import load_processed, sha256_file
from driftwatch.modeling.artifacts import artifact_dir, load_model_artifact
from driftwatch.modeling.evaluation import classification_metrics
from driftwatch.modeling.train import MODEL_ALGORITHMS, predict_proba_positive

VERSION = "1.0.0"
REFERENCE_META = config.REFERENCE_DATA_DIR / "credit_default_reference_v1.metadata.json"

pytestmark = [
    pytest.mark.requires_data,
    pytest.mark.skipif(
        not (REFERENCE_META.exists() and artifact_dir(config.MODELS_DIR, "credit_default_logistic_regression", VERSION).exists()),
        reason="models not trained",
    ),
]


@pytest.fixture(scope="module")
def reference_meta():
    return json.loads(REFERENCE_META.read_text())


def test_partitions_match_recorded_checksums(reference_meta):
    for rec in reference_meta["partitions"].values():
        assert sha256_file(config.DATA_DIR / rec["path"]) == rec["sha256"]


def test_partitions_are_disjoint_and_complete(reference_meta):
    ids = []
    for rec in reference_meta["partitions"].values():
        ids.extend(load_processed(config.DATA_DIR / rec["path"])["id"])
    assert len(ids) == len(set(ids)) == 30000


@pytest.mark.parametrize("algorithm", MODEL_ALGORITHMS)
def test_saved_model_reproduces_recorded_test_metrics(reference_meta, algorithm):
    model, meta = load_model_artifact(
        artifact_dir(config.MODELS_DIR, f"credit_default_{algorithm}", VERSION)
    )
    assert meta["reference_dataset"]["sha256"] == reference_meta["partitions"]["train"]["sha256"]
    assert meta["excluded_features"] == ["sex"]
    test = load_processed(config.DATA_DIR / reference_meta["partitions"]["test"]["path"])
    metrics = classification_metrics(
        test["default_next_month"].to_numpy(),
        predict_proba_positive(model, test),
        meta["decision_threshold"],
    )
    recorded = meta["metrics"]["test"]
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
        assert metrics[name] == pytest.approx(recorded[name], abs=1e-9), name
