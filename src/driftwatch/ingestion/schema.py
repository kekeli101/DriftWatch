"""Feature schema definitions.

A schema describes the columns a model expects: name, storage type, role,
statistical kind, and the values considered valid. Later components use it:
the validator checks incoming batches against it (spec section 7), and the
detection engine reads ``kind`` to choose a test (KS/PSI for numerical,
chi-square for categorical/ordinal).

The schema is plain data so it can be serialised and stored with a model
registration (the ``schema_definition`` column in the spec's database design).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class FeatureRole(StrEnum):
    IDENTIFIER = "identifier"
    FEATURE = "feature"
    TARGET = "target"


class FeatureKind(StrEnum):
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"


class CategoryPolicy(StrEnum):
    """What to do when a categorical value is outside ``allowed_values``."""

    REJECT = "reject"  # unknown value is a data-quality error
    WARN = "warn"  # unknown value is a data-quality warning


@dataclass(frozen=True)
class FeatureSpec:
    """Expected properties of one column."""

    name: str
    dtype: str  # pandas dtype name for storage, e.g. "int64", "float64"
    role: FeatureRole
    kind: FeatureKind
    description: str
    required: bool = True
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: tuple[int | str, ...] | None = None
    category_policy: CategoryPolicy | None = None

    def __post_init__(self) -> None:
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(f"{self.name}: min_value exceeds max_value")
        if self.kind is FeatureKind.NUMERICAL and self.allowed_values is not None:
            raise ValueError(f"{self.name}: numerical features take ranges, not allowed_values")
        if self.allowed_values is not None and self.category_policy is None:
            raise ValueError(f"{self.name}: allowed_values requires a category_policy")


@dataclass(frozen=True)
class DatasetSchema:
    """An ordered collection of feature specifications."""

    name: str
    version: str
    features: tuple[FeatureSpec, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        names = [f.name for f in self.features]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate feature names: {duplicates}")
        if sum(f.role is FeatureRole.TARGET for f in self.features) > 1:
            raise ValueError("a schema may define at most one target")

    @property
    def column_names(self) -> list[str]:
        return [f.name for f in self.features]

    def get(self, name: str) -> FeatureSpec:
        for spec in self.features:
            if spec.name == name:
                return spec
        raise KeyError(name)

    def names_by_role(self, role: FeatureRole) -> list[str]:
        return [f.name for f in self.features if f.role is role]

    def names_by_kind(self, kind: FeatureKind, role: FeatureRole = FeatureRole.FEATURE) -> list[str]:
        return [f.name for f in self.features if f.kind is kind and f.role is role]

    @property
    def target(self) -> str | None:
        targets = self.names_by_role(FeatureRole.TARGET)
        return targets[0] if targets else None

    @property
    def dtypes(self) -> dict[str, str]:
        return {f.name: f.dtype for f in self.features}

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        data = asdict(self)
        for feature in data["features"]:
            if feature["allowed_values"] is not None:
                feature["allowed_values"] = list(feature["allowed_values"])
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetSchema:
        features = []
        for raw in data["features"]:
            raw = dict(raw)
            raw["role"] = FeatureRole(raw["role"])
            raw["kind"] = FeatureKind(raw["kind"])
            if raw.get("category_policy") is not None:
                raw["category_policy"] = CategoryPolicy(raw["category_policy"])
            if raw.get("allowed_values") is not None:
                raw["allowed_values"] = tuple(raw["allowed_values"])
            features.append(FeatureSpec(**raw))
        return cls(name=data["name"], version=data["version"], features=tuple(features))


# ---------------------------------------------------------------------------
# UCI Default of Credit Card Clients
# ---------------------------------------------------------------------------
# Index 1 of the monthly series is September 2005 and index 6 is April 2005.
# Allowed categorical values are those observed in the reference file, which
# includes codes the dataset documentation does not define (see
# docs/dataset.md). Whether to merge those codes is a preprocessing decision
# for the model pipeline, not something the schema should hide.

_MONTHS = {1: "September", 2: "August", 3: "July", 4: "June", 5: "May", 6: "April"}

_REPAYMENT_STATUS_CODES = (-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9)


def _credit_default_features() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = [
        FeatureSpec(
            "id", "int64", FeatureRole.IDENTIFIER, FeatureKind.NUMERICAL,
            "Row identifier from the source file; not a model input.",
            min_value=1,
        ),
        FeatureSpec(
            "limit_bal", "int64", FeatureRole.FEATURE, FeatureKind.NUMERICAL,
            "Credit limit in NT dollars (individual and family/supplementary).",
            min_value=0,
        ),
        FeatureSpec(
            "sex", "int64", FeatureRole.FEATURE, FeatureKind.CATEGORICAL,
            "1 = male, 2 = female. Protected attribute: see docs/dataset.md.",
            allowed_values=(1, 2), category_policy=CategoryPolicy.REJECT,
        ),
        FeatureSpec(
            "education", "int64", FeatureRole.FEATURE, FeatureKind.CATEGORICAL,
            "1 = graduate school, 2 = university, 3 = high school, 4 = others; "
            "0, 5, 6 occur but are undocumented.",
            allowed_values=(0, 1, 2, 3, 4, 5, 6), category_policy=CategoryPolicy.WARN,
        ),
        FeatureSpec(
            "marriage", "int64", FeatureRole.FEATURE, FeatureKind.CATEGORICAL,
            "1 = married, 2 = single, 3 = others; 0 occurs but is undocumented.",
            allowed_values=(0, 1, 2, 3), category_policy=CategoryPolicy.WARN,
        ),
        FeatureSpec(
            "age", "int64", FeatureRole.FEATURE, FeatureKind.NUMERICAL,
            "Age in years.",
            min_value=18, max_value=100,
        ),
    ]
    for i, month in _MONTHS.items():
        specs.append(
            FeatureSpec(
                f"pay_{i}", "int64", FeatureRole.FEATURE, FeatureKind.ORDINAL,
                f"Repayment status in {month} 2005: -1 = paid duly, 1..9 = months "
                "of delay; -2 and 0 occur but are not defined by the documentation.",
                allowed_values=_REPAYMENT_STATUS_CODES, category_policy=CategoryPolicy.WARN,
            )
        )
    for i, month in _MONTHS.items():
        specs.append(
            FeatureSpec(
                f"bill_amt_{i}", "int64", FeatureRole.FEATURE, FeatureKind.NUMERICAL,
                f"Bill statement amount in {month} 2005 (NT dollars); negative "
                "values (credit balances) are valid.",
            )
        )
    for i, month in _MONTHS.items():
        specs.append(
            FeatureSpec(
                f"pay_amt_{i}", "int64", FeatureRole.FEATURE, FeatureKind.NUMERICAL,
                f"Amount paid in {month} 2005 (NT dollars).",
                min_value=0,
            )
        )
    specs.append(
        FeatureSpec(
            "default_next_month", "int64", FeatureRole.TARGET, FeatureKind.CATEGORICAL,
            "Default payment in the following month: 1 = yes, 0 = no.",
            allowed_values=(0, 1), category_policy=CategoryPolicy.REJECT,
        )
    )
    return tuple(specs)


CREDIT_DEFAULT_SCHEMA = DatasetSchema(
    name="credit_default",
    version="1.0",
    features=_credit_default_features(),
)

# Schemas a model artifact may declare, by name.
SCHEMAS: dict[str, DatasetSchema] = {CREDIT_DEFAULT_SCHEMA.name: CREDIT_DEFAULT_SCHEMA}
