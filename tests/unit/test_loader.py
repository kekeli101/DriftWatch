import hashlib
import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from driftwatch.ingestion.loader import (
    UCI_CREDIT_DEFAULT_COLUMNS,
    DatasetIntegrityError,
    DatasetStructureError,
    download_file,
    enforce_schema_columns,
    load_processed,
    sha256_file,
    standardise_credit_default,
    write_processed,
    _read_single_spreadsheet,
)
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA


def _raw_frame(rows: int = 3) -> pd.DataFrame:
    """A frame shaped like the UCI spreadsheet's second header row."""
    data = {col: list(range(1, rows + 1)) for col in UCI_CREDIT_DEFAULT_COLUMNS}
    data["default payment next month"] = [0, 1, 0][:rows]
    return pd.DataFrame(data)


# --- checksums and download -------------------------------------------------

def test_sha256_file(tmp_path: Path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"driftwatch")
    assert sha256_file(f) == hashlib.sha256(b"driftwatch").hexdigest()


@pytest.fixture
def source_file(tmp_path: Path) -> tuple[str, str]:
    src = tmp_path / "remote" / "data.zip"
    src.parent.mkdir()
    src.write_bytes(b"payload")
    return src.as_uri(), hashlib.sha256(b"payload").hexdigest()


def test_download_verifies_and_writes(tmp_path: Path, source_file):
    url, digest = source_file
    dest = tmp_path / "raw" / "data.zip"
    assert download_file(url, dest, digest) == dest
    assert dest.read_bytes() == b"payload"


def test_download_checksum_mismatch_leaves_no_file(tmp_path: Path, source_file):
    url, _ = source_file
    dest = tmp_path / "raw" / "data.zip"
    with pytest.raises(DatasetIntegrityError, match="checksum mismatch"):
        download_file(url, dest, "0" * 64)
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []  # temporary file cleaned up


def test_download_reuses_existing_valid_file(tmp_path: Path):
    dest = tmp_path / "data.zip"
    dest.write_bytes(b"payload")
    # URL is unreachable: proves no network access is attempted.
    result = download_file("file:///nonexistent", dest, hashlib.sha256(b"payload").hexdigest())
    assert result == dest


def test_download_refuses_existing_corrupt_file(tmp_path: Path):
    dest = tmp_path / "data.zip"
    dest.write_bytes(b"corrupted")
    with pytest.raises(DatasetIntegrityError, match="exists"):
        download_file("file:///nonexistent", dest, hashlib.sha256(b"payload").hexdigest())


def test_download_failure_cleans_up(tmp_path: Path):
    dest = tmp_path / "raw" / "data.zip"
    with pytest.raises(OSError):
        download_file((tmp_path / "missing.zip").as_uri(), dest, "0" * 64)
    assert list(dest.parent.iterdir()) == []


# --- archive handling ----------------------------------------------------------

def _zip_with(tmp_path: Path, names: list[str]) -> Path:
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for n in names:
            zf.writestr(n, b"x")
    return path


def test_archive_must_contain_exactly_one_spreadsheet(tmp_path: Path):
    with pytest.raises(DatasetStructureError, match="exactly one"):
        _read_single_spreadsheet(_zip_with(tmp_path, ["readme.txt"]))
    with pytest.raises(DatasetStructureError, match="exactly one"):
        _read_single_spreadsheet(_zip_with(tmp_path, ["a.xls", "b.xls"]))
    assert _read_single_spreadsheet(_zip_with(tmp_path, ["data.xls", "notes.txt"])) == b"x"


# --- standardisation -----------------------------------------------------------

def test_standardise_renames_and_orders_columns():
    df = standardise_credit_default(_raw_frame().iloc[:, ::-1])  # reversed order in
    assert list(df.columns) == CREDIT_DEFAULT_SCHEMA.column_names
    assert "pay_1" in df.columns and "PAY_0" not in df.columns
    assert df["default_next_month"].tolist() == [0, 1, 0]
    assert all(str(t) == "int64" for t in df.dtypes)


def test_standardise_reports_missing_and_unexpected_columns():
    raw = _raw_frame().drop(columns=["AGE"]).assign(EXTRA=1)
    with pytest.raises(DatasetStructureError) as exc:
        standardise_credit_default(raw)
    assert "AGE" in str(exc.value) and "EXTRA" in str(exc.value)


def test_enforce_schema_rejects_uncastable_values():
    df = standardise_credit_default(_raw_frame())
    df["age"] = df["age"].astype(object)
    df.loc[0, "age"] = "unknown"
    with pytest.raises(DatasetStructureError, match="cast"):
        enforce_schema_columns(df, CREDIT_DEFAULT_SCHEMA)


def test_processed_round_trip(tmp_path: Path):
    df = standardise_credit_default(_raw_frame())
    path = write_processed(df, tmp_path / "out" / "credit.csv")
    pd.testing.assert_frame_equal(load_processed(path), df)


def test_load_processed_rejects_wrong_columns(tmp_path: Path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(path, index=False)
    with pytest.raises(DatasetStructureError, match="schema"):
        load_processed(path)
