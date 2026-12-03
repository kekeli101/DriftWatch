"""Checks against the real downloaded dataset.

Skipped unless ``scripts/download_data.py`` has been run. These tests confirm
that the schema describes the reference file accurately; they are not a
substitute for the batch validator.
"""

import json

import pytest

from driftwatch import config
from driftwatch.ingestion.loader import load_processed, load_uci_credit_default, sha256_file
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA

ARCHIVE = config.RAW_DATA_DIR / config.UCI_CREDIT_DEFAULT.archive_filename
PROCESSED = config.PROCESSED_DATA_DIR / config.PROCESSED_DATASET_FILENAME
METADATA = config.PROCESSED_DATA_DIR / config.PROCESSED_METADATA_FILENAME

pytestmark = [
    pytest.mark.requires_data,
    pytest.mark.skipif(not ARCHIVE.exists(), reason="dataset not downloaded"),
]


@pytest.fixture(scope="module")
def df():
    return load_uci_credit_default(ARCHIVE)


def test_archive_checksum():
    assert sha256_file(ARCHIVE) == config.UCI_CREDIT_DEFAULT.sha256


def test_shape_and_no_missing_values(df):
    assert df.shape == (30000, 25)
    assert not df.isna().any().any()
    assert df["id"].is_unique


def test_values_conform_to_schema(df):
    for spec in CREDIT_DEFAULT_SCHEMA.features:
        col = df[spec.name]
        if spec.allowed_values is not None:
            unexpected = set(col.unique()) - set(spec.allowed_values)
            assert not unexpected, f"{spec.name}: {unexpected}"
        if spec.min_value is not None:
            assert col.min() >= spec.min_value, spec.name
        if spec.max_value is not None:
            assert col.max() <= spec.max_value, spec.name


def test_processed_file_matches_source(df):
    if not PROCESSED.exists():
        pytest.skip("processed file not generated")
    assert load_processed(PROCESSED).equals(df)
    metadata = json.loads(METADATA.read_text())
    assert metadata["processed_sha256"] == sha256_file(PROCESSED)
    assert metadata["rows"] == len(df)
