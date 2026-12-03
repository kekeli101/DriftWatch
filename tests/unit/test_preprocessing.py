import numpy as np
import pytest

from driftwatch import config
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA
from driftwatch.modeling.preprocessing import (
    build_preprocessor,
    merge_categories,
    model_feature_groups,
)

MERGES = config.CATEGORY_MERGES


def _fitted(df):
    return build_preprocessor(CREDIT_DEFAULT_SCHEMA, ("sex",), MERGES).fit(df)


def test_merge_categories_remaps_only_listed_codes(canonical_frame):
    out = merge_categories(canonical_frame, MERGES)
    assert set(out["education"]) <= {1, 2, 3, 4}
    assert set(out["marriage"]) <= {1, 2, 3}
    untouched = canonical_frame["education"].isin([1, 2, 3, 4])
    assert (out.loc[untouched, "education"] == canonical_frame.loc[untouched, "education"]).all()
    assert canonical_frame["education"].isin([0, 5, 6]).any()  # input not mutated


def test_merge_categories_missing_column_raises(canonical_frame):
    with pytest.raises(KeyError, match="education"):
        merge_categories(canonical_frame.drop(columns="education"), MERGES)


def test_feature_groups_exclude_non_inputs():
    groups = model_feature_groups(CREDIT_DEFAULT_SCHEMA, ("sex",))
    used = groups["numerical"] + groups["categorical"]
    assert not {"id", "sex", "default_next_month"} & set(used)
    assert len(used) == 22
    assert groups["categorical"] == ["education", "marriage"] + [f"pay_{i}" for i in range(1, 7)]


def test_feature_groups_reject_unknown_exclusion():
    with pytest.raises(KeyError):
        model_feature_groups(CREDIT_DEFAULT_SCHEMA, ("annual_income",))


def test_output_ignores_excluded_identifier_and_target(canonical_frame):
    pre = _fitted(canonical_frame)
    altered = canonical_frame.assign(
        sex=3 - canonical_frame["sex"],
        id=canonical_frame["id"] + 10_000,
        default_next_month=1 - canonical_frame["default_next_month"],
    )
    np.testing.assert_array_equal(pre.transform(canonical_frame), pre.transform(altered))


def test_merged_codes_encode_like_their_target_code(canonical_frame):
    pre = _fitted(canonical_frame)
    row = canonical_frame.iloc[[0]]
    np.testing.assert_array_equal(
        pre.transform(row.assign(education=5)), pre.transform(row.assign(education=4))
    )


def test_unseen_code_does_not_fail(canonical_frame):
    pre = _fitted(canonical_frame)
    out = pre.transform(canonical_frame.iloc[[0]].assign(pay_1=9))
    names = list(pre.get_feature_names_out())
    pay_1_cols = [i for i, n in enumerate(names) if n.startswith("categorical__pay_1_")]
    assert out[0, pay_1_cols].sum() == 0
