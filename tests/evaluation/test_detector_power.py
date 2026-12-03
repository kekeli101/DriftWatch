"""Small statistical checks of the real monitor on real data.

These are smoke tests of statistical behaviour with few trials, kept fast for
CI. The full evaluation with confidence intervals is
``scripts/evaluate_detectors.py`` (results in docs/evaluation.md).
"""

import pytest

from driftwatch import config
from driftwatch.ingestion.loader import load_processed
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA
from driftwatch.modeling.artifacts import artifact_dir, load_model_artifact
from driftwatch.monitoring.monitor import Monitor
from driftwatch.simulation.drift_generator import DriftGenerator

REF = config.REFERENCE_DATA_DIR / "credit_default_reference_v1.csv"
HOLDOUT = config.PROCESSED_DATA_DIR / "splits" / "production_holdout_v1.csv"
MODEL_DIR = artifact_dir(config.MODELS_DIR, "credit_default_logistic_regression", "1.0.0")

pytestmark = [
    pytest.mark.requires_data,
    pytest.mark.skipif(not (REF.exists() and HOLDOUT.exists() and MODEL_DIR.exists()), reason="models not trained"),
]


@pytest.fixture(scope="module")
def setup():
    model, meta = load_model_artifact(MODEL_DIR)
    mon = Monitor(CREDIT_DEFAULT_SCHEMA, load_processed(REF), config.DEFAULT_MONITORING_CONFIG, model, meta)
    gen = DriftGenerator(load_processed(HOLDOUT), CREDIT_DEFAULT_SCHEMA, "v1", score_fn=mon.predict)
    return mon, gen


def test_stable_batches_rarely_flag_features(setup):
    mon, gen = setup
    flagged = sum(mon.run(gen.no_drift(1000, s).data)["statuses"]["data_drift"] != "healthy" for s in range(20))
    assert flagged <= 3  # P(>3 | true rate 5 %) ≈ 1.6 %


def test_strong_numerical_drift_always_detected(setup):
    mon, gen = setup
    for s in range(10):
        report = mon.run(gen.numerical_shift(1000, s, ["limit_bal"], 0.2).data)
        assert "limit_bal" in report["data_drift"]["drifted_features"]


def test_concept_drift_flagged_without_feature_drift(setup):
    mon, gen = setup
    report = mon.run(gen.concept_shift(2000, 0, 0.2).data)
    assert report["statuses"]["concept_drift"] != "healthy"
    assert report["statuses"]["data_drift"] == "healthy"


def test_schema_violation_rejected(setup):
    mon, gen = setup
    report = mon.run(gen.quality_failure(500, 0, "missing_column", 1.0, "pay_3").data)
    assert report["data_quality"]["status"] == "rejected"
