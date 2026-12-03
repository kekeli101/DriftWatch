import numpy as np
import pandas as pd
import pytest
from scipy import stats

from driftwatch.detection.base import DetectionStatus, NotFittedError
from driftwatch.detection.chi_square import OTHER, ChiSquareDetector, cochran_ok
from driftwatch.detection.ks_detector import KSDetector
from driftwatch.detection.multiple_testing import benjamini_hochberg
from driftwatch.detection.psi_detector import PSIDetector, psi_from_proportions, quantile_edges

rng = np.random.default_rng(0)


def s(values, name="x"):
    return pd.Series(values, name=name)


# --- KS -------------------------------------------------------------------------

def test_ks_matches_scipy_and_detects_shift():
    ref, cur = rng.normal(0, 1, 2000), rng.normal(0.3, 1, 1000)
    res = KSDetector().fit(s(ref)).detect(s(cur))
    expected = stats.ks_2samp(ref, cur)
    assert res.ok and res.method == "ks"
    assert res.statistic == pytest.approx(expected.statistic)
    assert res.p_value == pytest.approx(expected.pvalue)
    assert res.p_value < 1e-6
    assert res.n_reference == 2000 and res.n_current == 1000


def test_ks_same_distribution_not_significant():
    res = KSDetector().fit(s(rng.normal(size=3000))).detect(s(rng.normal(size=1000)))
    assert res.p_value > 0.01


def test_ks_insufficient_data_and_missing_values():
    det = KSDetector(min_samples=50).fit(s(rng.normal(size=500)))
    small = det.detect(s(rng.normal(size=10)))
    assert small.status is DetectionStatus.INSUFFICIENT_DATA and small.p_value is None
    with_nan = det.detect(s(np.r_[rng.normal(size=100), [np.nan] * 5]))
    assert with_nan.n_current == 100 and with_nan.details["n_missing_current"] == 5


def test_detect_before_fit_raises():
    with pytest.raises(NotFittedError):
        KSDetector().detect(s([1.0] * 100))


# --- PSI ------------------------------------------------------------------------

def test_psi_formula_by_hand():
    e, a = np.array([0.5, 0.5]), np.array([0.25, 0.75])
    psi, _ = psi_from_proportions(e, a, epsilon=1e-12)
    expected = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)
    assert psi == pytest.approx(expected)


def test_psi_zero_for_identical_proportions_and_finite_with_empty_bins():
    assert psi_from_proportions(np.array([0.2, 0.8]), np.array([0.2, 0.8]), 1e-4)[0] == pytest.approx(0)
    psi, contrib = psi_from_proportions(np.array([0.1, 0.9]), np.array([0.0, 1.0]), 1e-4)
    assert np.isfinite(psi) and psi > 0
    assert contrib[0] == pytest.approx(0.1 * np.log(0.1 / 1e-4), rel=0.02)


def test_quantile_edges_dedupe_for_discrete_data():
    edges = quantile_edges(np.array([0] * 60 + list(range(1, 41))), 10)
    assert len(edges) == len(set(edges)) < 9


def test_numerical_psi_uses_reference_bins_and_counts_out_of_range():
    ref = s(rng.uniform(0, 100, 5000))
    det = PSIDetector("numerical", n_bins=10).fit(ref)
    assert np.allclose(det.reference_proportions, 0.1, atol=0.01)
    same = det.detect(s(rng.uniform(0, 100, 2000)))
    assert same.drift_score < 0.02
    beyond = det.detect(s(rng.uniform(200, 300, 2000)))  # all in the open top bin
    assert beyond.details["current_proportions"][-1] == 1.0
    assert beyond.drift_score > 0.25


def test_psi_grows_with_shift():
    ref = s(rng.normal(0, 1, 5000))
    det = PSIDetector().fit(ref)
    scores = [det.detect(s(rng.normal(mu, 1, 3000))).drift_score for mu in (0, 0.25, 0.5, 1.0)]
    assert scores == sorted(scores)
    assert scores[0] < 0.1 < scores[3]


def test_categorical_psi_tracks_unseen_categories():
    det = PSIDetector("categorical").fit(s([1] * 500 + [2] * 500))
    res = det.detect(s([1] * 400 + [2] * 400 + [9] * 200))
    assert res.details["bins"] == ["1", "2", "__unseen__"]
    assert res.details["current_proportions"][-1] == pytest.approx(0.2)
    assert res.drift_score > 0.25


def test_psi_constant_reference_not_applicable():
    det = PSIDetector().fit(s([5.0] * 200))
    assert det.detect(s([5.0] * 100)).status is DetectionStatus.NOT_APPLICABLE


# --- chi-square ---------------------------------------------------------------

def test_chi_square_matches_scipy_contingency():
    ref = s(["a"] * 600 + ["b"] * 300 + ["c"] * 100)
    cur = s(["a"] * 250 + ["b"] * 200 + ["c"] * 50)
    res = ChiSquareDetector().fit(ref).detect(cur)
    table = np.array([[600, 300, 100], [250, 200, 50]])
    expected = stats.chi2_contingency(table, correction=False)
    assert res.statistic == pytest.approx(expected.statistic)
    assert res.p_value == pytest.approx(expected.pvalue)
    assert res.details["degrees_of_freedom"] == 2
    assert 0 < res.drift_score < 1  # Cramér's V


def test_chi_square_reports_new_and_vanished_categories():
    ref = s([1] * 500 + [2] * 400 + [3] * 100)
    cur = s([1] * 300 + [2] * 150 + [7] * 50)
    res = ChiSquareDetector().fit(ref).detect(cur)
    assert res.details["new_categories"] == ["7"]
    assert res.details["vanished_categories"] == ["3"]
    assert res.p_value < 1e-6


def test_chi_square_merges_sparse_categories_until_valid():
    ref = s([1] * 900 + [2] * 95 + [3] * 3 + [4] * 2)
    cur = s([1] * 180 + [2] * 18 + [3] * 1 + [4] * 1)
    res = ChiSquareDetector().fit(ref).detect(cur)
    assert res.ok
    assert set(res.details["merged_categories"]) >= {"3", "4"}
    assert OTHER in res.details["categories"]
    observed = np.array([res.details["reference_counts"], res.details["current_counts"]])
    assert cochran_ok(stats.contingency.expected_freq(observed), 5.0)


def test_chi_square_not_applicable_when_nothing_left_to_compare():
    res = ChiSquareDetector().fit(s([1] * 200)).detect(s([1] * 100))
    assert res.status is DetectionStatus.NOT_APPLICABLE


# --- Benjamini-Hochberg -------------------------------------------------------

def test_bh_matches_scipy_and_textbook_example():
    p = np.array([0.01, 0.04, 0.03, 0.005, 0.5, 0.2])
    np.testing.assert_allclose(benjamini_hochberg(p), stats.false_discovery_control(p))
    # Sorted p: .005 .01 .03 .04 .2 .5 → m*p/rank: .03 .03 .06 .06 .24 .5
    np.testing.assert_allclose(benjamini_hochberg(p), [0.03, 0.06, 0.06, 0.03, 0.5, 0.24])


@pytest.mark.parametrize("p", [[0.1, np.nan], [1.2], [-0.1]])
def test_bh_rejects_invalid(p):
    with pytest.raises(ValueError):
        benjamini_hochberg(p)


def test_bh_empty_and_monotone():
    assert benjamini_hochberg([]).size == 0
    p = rng.uniform(size=50)
    q = benjamini_hochberg(p)
    assert (q >= p).all() and (q <= 1).all()
    order = np.argsort(p)
    assert (np.diff(q[order]) >= -1e-12).all()
