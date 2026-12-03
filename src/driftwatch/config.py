"""Central configuration: filesystem locations and dataset provenance.

Monitoring thresholds will also live here (or in a file this module loads)
once the detection engine exists, so that no threshold is hardcoded in
detector or API code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("DRIFTWATCH_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REFERENCE_DATA_DIR = DATA_DIR / "reference"
SIMULATED_DATA_DIR = DATA_DIR / "simulated"


@dataclass(frozen=True)
class DatasetSource:
    """Where a public dataset comes from and how to verify the download."""

    name: str
    version: str
    url: str
    archive_filename: str
    sha256: str
    licence: str
    citation: str
    landing_page: str


UCI_CREDIT_DEFAULT = DatasetSource(
    name="uci_default_of_credit_card_clients",
    # Identified by the archive's checksum; the .xls inside is dated 2023-05-22.
    version="uci-350-2023-05-22",
    url=(
        "https://archive.ics.uci.edu/static/public/350/"
        "default+of+credit+card+clients.zip"
    ),
    archive_filename="default_of_credit_card_clients.zip",
    sha256="56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
    licence="CC BY 4.0",
    citation=(
        "Yeh, I. (2009). Default of Credit Card Clients [Dataset]. "
        "UCI Machine Learning Repository. Introductory paper: Yeh, I. & "
        "Lien, C. (2009), Expert Systems with Applications 36(2), "
        "doi:10.1016/j.eswa.2007.12.020"
    ),
    landing_page="https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
)

PROCESSED_DATASET_FILENAME = "credit_default.csv"
PROCESSED_METADATA_FILENAME = "credit_default.metadata.json"

MODELS_DIR = Path(os.environ.get("DRIFTWATCH_MODELS_DIR", PROJECT_ROOT / "models"))


# ---------------------------------------------------------------------------
# Modelling decisions (Phase 2). Recorded in every model's metadata.
# ---------------------------------------------------------------------------

RANDOM_SEED = 42

# Fractions of the full dataset. Stratified on the target.
SPLIT_FRACTIONS = {"train": 0.60, "test": 0.20, "production_holdout": 0.20}

# Protected attribute excluded from model inputs. It is still monitored.
MODEL_EXCLUDED_FEATURES: tuple[str, ...] = ("sex",)

# Undocumented category codes folded into the documented "others" code.
# Applied inside the model pipeline so production data is treated identically.
CATEGORY_MERGES: dict[str, dict[int, int]] = {
    "education": {0: 4, 5: 4, 6: 4},
    "marriage": {0: 3},
}

DECISION_THRESHOLD = 0.5
