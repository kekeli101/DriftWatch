import json

import numpy as np
import pytest

from driftwatch import config
from driftwatch.ingestion.loader import DatasetIntegrityError
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA
from driftwatch.modeling.artifacts import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    artifact_dir,
    load_model_artifact,
    save_model_artifact,
)
from driftwatch.modeling.train import (
    MODEL_ALGORITHMS,
    build_model_pipeline,
    make_estimator,
    predict_proba_positive,
)


@pytest.fixture
def fitted(canonical_frame):
    pipe = build_model_pipeline(
        "logistic_regression", CREDIT_DEFAULT_SCHEMA, ("sex",), config.CATEGORY_MERGES, seed=0
    )
    return pipe.fit(canonical_frame, canonical_frame["default_next_month"])


def test_round_trip_preserves_predictions(tmp_path, fitted, canonical_frame):
    directory = artifact_dir(tmp_path, "m", "1.0.0")
    save_model_artifact(fitted, {"model_name": "m"}, directory)
    loaded, meta = load_model_artifact(directory)
    np.testing.assert_array_equal(
        predict_proba_positive(loaded, canonical_frame), predict_proba_positive(fitted, canonical_frame)
    )
    assert meta["model_name"] == "m"
    assert len(meta["artifact"]["sha256"]) == 64
    assert "scikit-learn" in meta["library_versions"]


def test_tampered_model_is_rejected(tmp_path, fitted):
    directory = save_model_artifact(fitted, {}, tmp_path / "m")
    with (directory / MODEL_FILENAME).open("ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(DatasetIntegrityError, match="checksum"):
        load_model_artifact(directory)


def test_existing_artifact_not_overwritten_by_default(tmp_path, fitted):
    directory = save_model_artifact(fitted, {"v": 1}, tmp_path / "m")
    with pytest.raises(FileExistsError):
        save_model_artifact(fitted, {"v": 2}, directory)
    save_model_artifact(fitted, {"v": 2}, directory, overwrite=True)
    assert json.loads((directory / METADATA_FILENAME).read_text())["v"] == 2


@pytest.mark.parametrize("algorithm", MODEL_ALGORITHMS)
def test_training_is_deterministic(canonical_frame, algorithm):
    def train():
        pipe = build_model_pipeline(
            algorithm, CREDIT_DEFAULT_SCHEMA, ("sex",), config.CATEGORY_MERGES, seed=3
        )
        pipe.fit(canonical_frame, canonical_frame["default_next_month"])
        return predict_proba_positive(pipe, canonical_frame)

    # Random forest averages trees across threads (n_jobs=-1), so summation
    # order varies and probabilities differ at machine-epsilon level (~1e-16).
    # Anything above 1e-12 would be a genuine reproducibility failure.
    np.testing.assert_allclose(train(), train(), rtol=0, atol=1e-12)


def test_unknown_algorithm_rejected():
    with pytest.raises(ValueError, match="unknown algorithm"):
        make_estimator("xgboost", seed=0)
