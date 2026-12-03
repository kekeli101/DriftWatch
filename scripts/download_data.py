"""Download, verify and convert the UCI Default of Credit Card Clients dataset.

Outputs:
    data/raw/default_of_credit_card_clients.zip      (checksum-verified source)
    data/processed/credit_default.csv                (canonical columns)
    data/processed/credit_default.metadata.json      (provenance record)

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

from driftwatch import config
from driftwatch.ingestion.loader import (
    download_file,
    load_uci_credit_default,
    sha256_file,
    write_processed,
)
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA


def main() -> int:
    source = config.UCI_CREDIT_DEFAULT
    archive = config.RAW_DATA_DIR / source.archive_filename
    processed = config.PROCESSED_DATA_DIR / config.PROCESSED_DATASET_FILENAME
    metadata_path = config.PROCESSED_DATA_DIR / config.PROCESSED_METADATA_FILENAME

    print(f"Fetching {source.url}")
    download_file(source.url, archive, source.sha256)
    print(f"Verified {archive} (sha256 {source.sha256[:12]}...)")

    df = load_uci_credit_default(archive)
    write_processed(df, processed)
    target = CREDIT_DEFAULT_SCHEMA.target

    metadata = {
        "dataset": source.name,
        "source_version": source.version,
        "source_url": source.url,
        "landing_page": source.landing_page,
        "licence": source.licence,
        "citation": source.citation,
        "raw_sha256": source.sha256,
        "processed_file": processed.name,
        "processed_sha256": sha256_file(processed),
        "schema": {"name": CREDIT_DEFAULT_SCHEMA.name, "version": CREDIT_DEFAULT_SCHEMA.version},
        "rows": int(len(df)),
        "columns": list(df.columns),
        "target_positive_rate": round(float(df[target].mean()), 6),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Wrote {processed} ({len(df)} rows, {df.shape[1]} columns)")
    print(f"Wrote {metadata_path}")
    print(f"Positive class rate ({target}): {metadata['target_positive_rate']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
