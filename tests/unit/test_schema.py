import json

import pytest

from driftwatch.ingestion.loader import UCI_CREDIT_DEFAULT_COLUMNS
from driftwatch.ingestion.schema import (
    CREDIT_DEFAULT_SCHEMA,
    CategoryPolicy,
    DatasetSchema,
    FeatureKind,
    FeatureRole,
    FeatureSpec,
)


def _num(name: str, role: FeatureRole = FeatureRole.FEATURE) -> FeatureSpec:
    return FeatureSpec(name, "float64", role, FeatureKind.NUMERICAL, "test")


def test_feature_spec_rejects_inverted_range():
    with pytest.raises(ValueError, match="min_value exceeds max_value"):
        FeatureSpec("x", "int64", FeatureRole.FEATURE, FeatureKind.NUMERICAL, "", min_value=5, max_value=1)


def test_numerical_feature_cannot_have_allowed_values():
    with pytest.raises(ValueError, match="ranges"):
        FeatureSpec(
            "x", "int64", FeatureRole.FEATURE, FeatureKind.NUMERICAL, "",
            allowed_values=(1, 2), category_policy=CategoryPolicy.WARN,
        )


def test_allowed_values_require_policy():
    with pytest.raises(ValueError, match="category_policy"):
        FeatureSpec("c", "int64", FeatureRole.FEATURE, FeatureKind.CATEGORICAL, "", allowed_values=(1, 2))


def test_schema_rejects_duplicate_names():
    with pytest.raises(ValueError, match="duplicate"):
        DatasetSchema("s", "1", (_num("a"), _num("a")))


def test_schema_rejects_two_targets():
    with pytest.raises(ValueError, match="at most one target"):
        DatasetSchema("s", "1", (_num("y1", FeatureRole.TARGET), _num("y2", FeatureRole.TARGET)))


def test_schema_dict_round_trip_is_lossless_and_json_safe():
    data = CREDIT_DEFAULT_SCHEMA.to_dict()
    restored = DatasetSchema.from_dict(json.loads(json.dumps(data)))
    assert restored == CREDIT_DEFAULT_SCHEMA


def test_credit_schema_columns_match_loader_mapping():
    assert CREDIT_DEFAULT_SCHEMA.column_names == list(UCI_CREDIT_DEFAULT_COLUMNS.values())


def test_credit_schema_roles_and_kinds():
    schema = CREDIT_DEFAULT_SCHEMA
    assert schema.target == "default_next_month"
    assert schema.names_by_role(FeatureRole.IDENTIFIER) == ["id"]
    assert len(schema.names_by_role(FeatureRole.FEATURE)) == 23
    assert schema.names_by_kind(FeatureKind.CATEGORICAL) == ["sex", "education", "marriage"]
    assert schema.names_by_kind(FeatureKind.ORDINAL) == [f"pay_{i}" for i in range(1, 7)]
    assert len(schema.names_by_kind(FeatureKind.NUMERICAL)) == 14


def test_get_unknown_feature_raises_key_error():
    with pytest.raises(KeyError):
        CREDIT_DEFAULT_SCHEMA.get("annual_income")
