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


# ---------------------------------------------------------------------------
# Monitoring thresholds (Phase 3). Every detector and rule reads its limits
# from a MonitoringConfig instance; nothing is hardcoded in detector code.
# The defaults are starting points to be calibrated by the Phase 4
# evaluation, not universal constants.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftThresholds:
    alpha: float = 0.05  # false discovery rate across features (Benjamini-Hochberg)
    psi_moderate: float = 0.10
    psi_high: float = 0.25
    psi_bins: int = 10
    psi_epsilon: float = 1e-4  # floor for empty-bin proportions
    min_samples: int = 50  # per side, below which a test is not run
    chi2_min_expected: float = 5.0  # Cochran's rule
    # WARNING if at least one feature drifts; CRITICAL if a feature has high
    # PSI or at least this many features drift.
    critical_feature_count: int = 3


@dataclass(frozen=True)
class PredictionDriftThresholds:
    alpha: float = 0.05
    psi_moderate: float = 0.10
    psi_high: float = 0.25
    positive_rate_change_warning: float = 0.05  # absolute change in share predicted positive
    positive_rate_change_critical: float = 0.10


@dataclass(frozen=True)
class PerformanceThresholds:
    min_labels: int = 200
    min_positive_labels: int = 20
    # Absolute drop relative to the model's baseline (recorded test metrics).
    rules: tuple[tuple[str, float, float], ...] = (
        # (metric, warning drop, critical drop)
        ("roc_auc", 0.03, 0.07),
        ("f1", 0.05, 0.10),
        ("recall", 0.05, 0.10),
    )


@dataclass(frozen=True)
class QualityThresholds:
    missing_rate_warning: float = 0.0  # any missing value in a required column warns
    missing_rate_reject: float = 0.20
    invalid_rate_reject: float = 0.05  # out-of-range or wrong-type values, per column
    unknown_category_rate_reject: float = 0.05  # for WARN-policy columns
    duplicate_rate_warning: float = 0.01
    min_rows: int = 1


@dataclass(frozen=True)
class ConceptDriftThresholds:
    alpha: float = 0.05
    min_segment_labels: int = 50
    min_rate_change: float = 0.05  # absolute change in outcome rate within a segment


@dataclass(frozen=True)
class MonitoringConfig:
    drift: DriftThresholds = DriftThresholds()
    prediction: PredictionDriftThresholds = PredictionDriftThresholds()
    performance: PerformanceThresholds = PerformanceThresholds()
    quality: QualityThresholds = QualityThresholds()
    concept: ConceptDriftThresholds = ConceptDriftThresholds()

    def to_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "MonitoringConfig":
        perf = dict(data.get("performance", {}))
        if "rules" in perf:
            perf["rules"] = tuple(tuple(r) for r in perf["rules"])
        return cls(
            drift=DriftThresholds(**data.get("drift", {})),
            prediction=PredictionDriftThresholds(**data.get("prediction", {})),
            performance=PerformanceThresholds(**perf),
            quality=QualityThresholds(**data.get("quality", {})),
            concept=ConceptDriftThresholds(**data.get("concept", {})),
        )


DEFAULT_MONITORING_CONFIG = MonitoringConfig()


# ---------------------------------------------------------------------------
# API and persistence (Phase 5). Read from the environment; secrets are never
# hardcoded.
# ---------------------------------------------------------------------------


def normalise_database_url(url: str) -> str:
    """Use the psycopg 3 driver for PostgreSQL URLs given without one.

    Hosting platforms (Render, Heroku) hand out ``postgres://`` or
    ``postgresql://`` URLs; SQLAlchemy would pick psycopg2 for the latter
    and rejects the former.
    """
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


@dataclass(frozen=True)
class ApiSettings:
    database_url: str
    storage_dir: Path  # where submitted datasets are stored as CSV
    models_dir: Path  # model artifacts may only be registered from here
    api_key: str | None  # if set, every endpoint except /health requires X-API-Key
    max_rows_per_request: int
    simulation_source: Path | None = None  # untouched holdout used by the simulation lab

    @classmethod
    def from_env(cls) -> "ApiSettings":
        storage = Path(os.environ.get("DRIFTWATCH_STORAGE_DIR", DATA_DIR / "store"))
        return cls(
            database_url=normalise_database_url(
                os.environ.get("DATABASE_URL", f"sqlite:///{DATA_DIR / 'driftwatch.db'}")),
            storage_dir=storage,
            models_dir=MODELS_DIR,
            api_key=os.environ.get("DRIFTWATCH_API_KEY") or None,
            max_rows_per_request=int(os.environ.get("DRIFTWATCH_MAX_ROWS", "50000")),
            simulation_source=Path(os.environ.get(
                "DRIFTWATCH_SIMULATION_SOURCE",
                PROCESSED_DATA_DIR / "splits" / "production_holdout_v1.csv",
            )),
        )
