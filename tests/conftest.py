import numpy as np
import pandas as pd
import pytest

from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA


def make_canonical_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthetic rows in canonical credit-default form, with learnable signal."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "limit_bal": rng.integers(1, 50, n) * 10_000,
            "sex": rng.choice([1, 2], n),
            "education": rng.choice([0, 1, 2, 3, 4, 5, 6], n, p=[0.02, 0.3, 0.4, 0.18, 0.04, 0.04, 0.02]),
            "marriage": rng.choice([0, 1, 2, 3], n, p=[0.02, 0.45, 0.5, 0.03]),
            "age": rng.integers(21, 70, n),
        }
    )
    for i in range(1, 7):
        df[f"pay_{i}"] = rng.choice([-2, -1, 0, 1, 2, 3], n)
    for i in range(1, 7):
        df[f"bill_amt_{i}"] = rng.integers(-1_000, 100_000, n)
    for i in range(1, 7):
        df[f"pay_amt_{i}"] = rng.integers(0, 20_000, n)
    logit = -1.5 + 0.9 * (df["pay_1"] >= 1) - 2e-6 * df["limit_bal"]
    df["default_next_month"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df[CREDIT_DEFAULT_SCHEMA.column_names].astype(CREDIT_DEFAULT_SCHEMA.dtypes)


@pytest.fixture
def canonical_frame() -> pd.DataFrame:
    return make_canonical_frame()
