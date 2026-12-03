import pandas as pd
import pytest

from driftwatch.modeling.split import check_disjoint, stratified_split

FRACTIONS = {"train": 0.6, "test": 0.2, "production_holdout": 0.2}


def test_partitions_cover_all_rows_without_overlap(canonical_frame):
    parts = stratified_split(canonical_frame, "default_next_month", FRACTIONS, seed=1)
    assert list(parts) == list(FRACTIONS)
    assert sum(len(p) for p in parts.values()) == len(canonical_frame)
    check_disjoint(parts, "id")
    assert sorted(pd.concat(parts.values())["id"]) == sorted(canonical_frame["id"])


def test_partition_sizes_follow_fractions(canonical_frame):
    parts = stratified_split(canonical_frame, "default_next_month", FRACTIONS, seed=1)
    n = len(canonical_frame)
    for name, frac in FRACTIONS.items():
        assert abs(len(parts[name]) - frac * n) <= 1


def test_split_is_stratified(canonical_frame):
    overall = canonical_frame["default_next_month"].mean()
    parts = stratified_split(canonical_frame, "default_next_month", FRACTIONS, seed=1)
    for part in parts.values():
        assert abs(part["default_next_month"].mean() - overall) < 0.02


def test_split_is_deterministic_for_a_seed(canonical_frame):
    a = stratified_split(canonical_frame, "default_next_month", FRACTIONS, seed=7)
    b = stratified_split(canonical_frame, "default_next_month", FRACTIONS, seed=7)
    c = stratified_split(canonical_frame, "default_next_month", FRACTIONS, seed=8)
    assert all(a[k]["id"].tolist() == b[k]["id"].tolist() for k in FRACTIONS)
    assert a["train"]["id"].tolist() != c["train"]["id"].tolist()


@pytest.mark.parametrize(
    "fractions",
    [{}, {"a": 0.5, "b": 0.4}, {"a": 1.2, "b": -0.2}],
)
def test_invalid_fractions_rejected(canonical_frame, fractions):
    with pytest.raises(ValueError):
        stratified_split(canonical_frame, "default_next_month", fractions, seed=1)


def test_check_disjoint_detects_overlap(canonical_frame):
    with pytest.raises(ValueError, match="both"):
        check_disjoint({"a": canonical_frame.iloc[:10], "b": canonical_frame.iloc[5:15]}, "id")
