import numpy as np
import pandas as pd
import pytest

from driftwatch import config
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA as SCHEMA
from driftwatch.monitoring.quality import validate_batch
from driftwatch.simulation.drift_generator import DriftGenerator, batch_fingerprint
from driftwatch.simulation.evaluation import wilson_interval
from driftwatch.simulation.scenarios import QUALITY_FAILURES, SCENARIOS
from tests.conftest import make_canonical_frame

REQUIRED_META = {"scenario", "simulated", "seed", "n", "affected_features", "magnitude",
                 "reference_version", "production_version", "expected"}


@pytest.fixture(scope="module")
def gen():
    source = make_canonical_frame(3000, seed=5)
    return DriftGenerator(source, SCHEMA, "ref-test", score_fn=lambda df: np.clip(0.1 + 0.2 * (df["pay_1"] >= 1), 0, 1).to_numpy())


def test_metadata_is_complete_and_batches_reproducible(gen):
    a, b, c = gen.no_drift(200, 1), gen.no_drift(200, 1), gen.no_drift(200, 2)
    assert REQUIRED_META <= set(a.metadata)
    assert a.metadata["simulated"] is True
    pd.testing.assert_frame_equal(a.data, b.data)
    assert a.metadata["production_version"] == b.metadata["production_version"] == batch_fingerprint(a.data)
    assert a.metadata["production_version"] != c.metadata["production_version"]


def test_numerical_scale_changes_only_target_feature(gen):
    base = gen.no_drift(300, 3).data
    shifted = gen.numerical_shift(300, 3, ["limit_bal"], 0.2).data
    np.testing.assert_allclose(shifted["limit_bal"], np.round(base["limit_bal"] * 1.2))
    pd.testing.assert_frame_equal(shifted.drop(columns="limit_bal"), base.drop(columns="limit_bal"))
    assert shifted["limit_bal"].dtype == base["limit_bal"].dtype


def test_variance_mode_keeps_mean_and_widens_spread(gen):
    base = gen.no_drift(2000, 4).data["bill_amt_1"]
    wide = gen.numerical_shift(2000, 4, ["bill_amt_1"], 0.5, mode="variance").data["bill_amt_1"]
    assert wide.std() == pytest.approx(base.std() * 1.5, rel=0.01)
    assert abs(wide.mean() - base.mean()) < 0.1 * base.std()


def test_categorical_shift_hits_target_share(gen):
    b = gen.categorical_shift(4000, 5, "education", 1, 0.6)
    assert (b.data["education"] == 1).mean() == pytest.approx(0.6, abs=0.03)
    assert b.metadata["magnitude"]["target_share"] == 0.6


def test_categorical_shift_rejects_absent_category(gen):
    with pytest.raises(ValueError):
        gen.categorical_shift(100, 1, "education", 42, 0.5)


def test_prediction_shift_raises_predicted_risk(gen):
    base = gen.score_fn(gen.no_drift(3000, 6).data).mean()
    risky = gen.score_fn(gen.prediction_shift(3000, 6, 2.0).data).mean()
    assert risky > base + 0.02


def test_concept_shift_changes_labels_not_features(gen):
    base = gen.no_drift(1000, 7).data
    shifted = gen.concept_shift(1000, 7, 0.5)
    target = SCHEMA.target
    pd.testing.assert_frame_equal(shifted.data.drop(columns=target), base.drop(columns=target))
    changed = shifted.data[target] != base[target]
    assert changed.sum() == shifted.metadata["labels_changed"] > 0
    assert (base.loc[changed, target] == 0).all()
    assert (base.loc[changed, "pay_1"] <= 0).all()


@pytest.mark.parametrize("kind,column,rate", QUALITY_FAILURES)
def test_every_quality_failure_is_detected_by_validation(gen, kind, column, rate):
    b = gen.quality_failure(500, 8, kind, rate, column)
    res = validate_batch(b.data, SCHEMA, config.QualityThresholds())
    assert res.issues, f"{kind} on {column} produced no issue"


def test_duplicates_injection_creates_exact_duplicates(gen):
    b = gen.quality_failure(500, 9, "duplicates", 0.1)
    assert len(b.data) == 500
    assert b.data.duplicated().sum() >= 45


def test_sudden_and_gradual_sequences(gen):
    seq = gen.sudden(6, 3, 100, 10, lambda n, s: gen.numerical_shift(n, s, ["age"], 0.5))
    assert [b.metadata["scenario"] for b in seq] == ["no_drift"] * 3 + ["numerical_scale"] * 3
    grad = gen.gradual(5, 100, 10, 0.4, lambda n, s, m: gen.numerical_shift(n, s, ["age"], m))
    assert [round(b.metadata["window_magnitude"], 2) for b in grad] == [0.0, 0.1, 0.2, 0.3, 0.4]


def test_scenario_catalogue_builds(gen):
    for sc in SCENARIOS.values():
        b = sc.build(gen, 200, 11, sc.magnitudes[-1])
        assert REQUIRED_META <= set(b.metadata)
        assert len(b.data) == 200


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = wilson_interval(0, 20)
    assert lo == 0 and 0.15 < hi < 0.17
