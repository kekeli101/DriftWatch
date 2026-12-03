"""Dataset acquisition and loading.

Responsibilities:

* download a public dataset archive and verify its SHA-256 checksum;
* parse the raw UCI spreadsheet into a DataFrame with canonical column names
  and the storage dtypes declared in the schema;
* read and write the processed CSV used by the rest of the project.

Validation of values against the schema (ranges, categories, missingness)
belongs to the validator, not here. This module only refuses files whose
structure is wrong: missing or unexpected columns, or a failed checksum.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA, DatasetSchema


class DatasetIntegrityError(RuntimeError):
    """A downloaded or stored file does not match what was expected."""


class DatasetStructureError(ValueError):
    """A dataset's columns do not match its schema."""


# Source column headers (second header row of the .xls) -> canonical names.
# The source names its first repayment-status column PAY_0 but its first
# bill/payment columns BILL_AMT1/PAY_AMT1; canonical names index all six
# monthly series from 1 (September 2005) to 6 (April 2005).
UCI_CREDIT_DEFAULT_COLUMNS: dict[str, str] = {
    "ID": "id",
    "LIMIT_BAL": "limit_bal",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "pay_1",
    **{f"PAY_{i}": f"pay_{i}" for i in range(2, 7)},
    **{f"BILL_AMT{i}": f"bill_amt_{i}" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"pay_amt_{i}" for i in range(1, 7)},
    "default payment next month": "default_next_month",
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, expected_sha256: str, timeout: float = 60.0) -> Path:
    """Download ``url`` to ``destination`` and verify its checksum.

    The file is written to a temporary path first and only moved into place
    once the checksum matches, so a failed or tampered download never leaves a
    file that looks valid. If ``destination`` already exists with the right
    checksum, nothing is downloaded.
    """
    destination = Path(destination)
    if destination.exists():
        if sha256_file(destination) == expected_sha256:
            return destination
        raise DatasetIntegrityError(
            f"{destination} exists but its checksum does not match; "
            "delete it to download a fresh copy"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                shutil.copyfileobj(response, tmp)
        except BaseException:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise

    actual = sha256_file(tmp_path)
    if actual != expected_sha256:
        tmp_path.unlink(missing_ok=True)
        raise DatasetIntegrityError(
            f"checksum mismatch for {url}: expected {expected_sha256}, got {actual}"
        )
    tmp_path.replace(destination)
    return destination


def _read_single_spreadsheet(archive_path: Path) -> bytes:
    with zipfile.ZipFile(archive_path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith((".xls", ".xlsx"))]
        if len(members) != 1:
            raise DatasetStructureError(
                f"expected exactly one spreadsheet in {archive_path}, found {members}"
            )
        return archive.read(members[0])


def standardise_credit_default(raw: pd.DataFrame, schema: DatasetSchema = CREDIT_DEFAULT_SCHEMA) -> pd.DataFrame:
    """Rename source columns to canonical names and apply schema dtypes.

    Raises ``DatasetStructureError`` if any expected source column is missing
    or any unexpected column is present.
    """
    missing = [c for c in UCI_CREDIT_DEFAULT_COLUMNS if c not in raw.columns]
    unexpected = [c for c in raw.columns if c not in UCI_CREDIT_DEFAULT_COLUMNS]
    if missing or unexpected:
        raise DatasetStructureError(
            f"source columns do not match: missing={missing}, unexpected={unexpected}"
        )
    df = raw.rename(columns=UCI_CREDIT_DEFAULT_COLUMNS)
    return enforce_schema_columns(df, schema)


def enforce_schema_columns(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    """Return ``df`` with exactly the schema's columns, in order, cast to its dtypes."""
    missing = [c for c in schema.column_names if c not in df.columns]
    unexpected = [c for c in df.columns if c not in schema.column_names]
    if missing or unexpected:
        raise DatasetStructureError(
            f"columns do not match schema {schema.name!r}: "
            f"missing={missing}, unexpected={unexpected}"
        )
    try:
        return df[schema.column_names].astype(schema.dtypes)
    except (TypeError, ValueError) as exc:
        raise DatasetStructureError(f"cannot cast columns to schema dtypes: {exc}") from exc


def load_uci_credit_default(archive_path: Path) -> pd.DataFrame:
    """Load the UCI credit-default archive into a canonical DataFrame.

    The spreadsheet has two header rows: generic ``X1..X23, Y`` labels and
    the descriptive names. The second row is used.
    """
    content = _read_single_spreadsheet(Path(archive_path))
    raw = pd.read_excel(io.BytesIO(content), header=1, engine="calamine")
    return standardise_credit_default(raw)


def write_processed(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def load_processed(path: Path, schema: DatasetSchema = CREDIT_DEFAULT_SCHEMA) -> pd.DataFrame:
    """Read a processed CSV and check it against the schema's columns and dtypes."""
    df = pd.read_csv(path)
    return enforce_schema_columns(df, schema)
