"""Partition a dataset into train / test / production-holdout sets.

The split is stratified on the target, so each partition keeps the dataset's
default rate, and it is deterministic for a given seed. Partitions are
disjoint by construction; ``check_disjoint`` verifies that on the identifier
column.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split(
    df: pd.DataFrame,
    target: str,
    fractions: Mapping[str, float],
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Split ``df`` into named partitions whose sizes follow ``fractions``.

    ``fractions`` must sum to 1. Partitions are carved off in the order given;
    the last one takes the remainder, so no row is lost to rounding.
    """
    if not fractions:
        raise ValueError("at least one partition is required")
    if any(f <= 0 for f in fractions.values()):
        raise ValueError("fractions must be positive")
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {sum(fractions.values())}")

    names = list(fractions)
    partitions: dict[str, pd.DataFrame] = {}
    remaining = df
    remaining_share = 1.0
    for name in names[:-1]:
        share = fractions[name] / remaining_share
        part, remaining = train_test_split(
            remaining,
            train_size=share,
            stratify=remaining[target],
            random_state=seed,
        )
        partitions[name] = part.sort_index()
        remaining_share -= fractions[name]
    partitions[names[-1]] = remaining.sort_index()
    return partitions


def check_disjoint(partitions: Mapping[str, pd.DataFrame], id_column: str) -> None:
    """Raise ``ValueError`` if any identifier appears in more than one partition."""
    seen: dict[object, str] = {}
    for name, part in partitions.items():
        for value in part[id_column]:
            if value in seen:
                raise ValueError(f"{id_column}={value} is in both {seen[value]!r} and {name!r}")
            seen[value] = name
