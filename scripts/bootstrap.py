"""Prepare a DriftWatch deployment: data, models, registrations and optional demo runs.

Idempotent. Each step is skipped when its output already exists:

    1. download and verify the UCI dataset        (scripts/download_data.py)
    2. split, train and save the model artifacts  (scripts/train_model.py)
    3. register the baseline model and reference dataset v1 in the database
    4. with --demo, run a few simulation-lab scenarios so the dashboard has
       history to show. Every demo run is stored as a simulated dataset and the
       dashboard marks it as simulated.

The database comes from DATABASE_URL (SQLite by default, PostgreSQL in Docker).

Usage:
    python scripts/bootstrap.py [--demo]
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from dataclasses import replace

from driftwatch import config
from driftwatch.config import ApiSettings
from driftwatch.database import repository as repo
from driftwatch.database.session import init_db, make_engine, session_factory
from driftwatch.ingestion.loader import load_processed
from driftwatch.logging_setup import configure_logging
from driftwatch.services import registry
from driftwatch.services.monitoring import MonitorCache
from driftwatch.services.simulation import run_simulation

log = logging.getLogger("driftwatch.bootstrap")

MODEL = ("credit_default_logistic_regression", "1.0.0")
REFERENCE_NAME = "credit_default_reference_v1"
REFERENCE_PATH = config.REFERENCE_DATA_DIR / f"{REFERENCE_NAME}.csv"

# (scenario, magnitude, seed): one quiet window, then drift of each kind.
DEMO_RUNS = [
    ("no_drift", 0.0, 1),
    ("no_drift", 0.0, 2),
    ("limit_bal_increase", 0.10, 3),
    ("riskier_applicants", 1.0, 4),
    ("downturn_concept", 0.2, 5),
]


def run_script(name: str) -> None:
    log.info("running scripts/%s", name)
    subprocess.run([sys.executable, str(config.PROJECT_ROOT / "scripts" / name)], check=True)


def ensure_artifacts() -> None:
    if not (config.PROCESSED_DATA_DIR / "credit_default.csv").exists():
        run_script("download_data.py")
    model_dir = config.MODELS_DIR / "versions" / f"{MODEL[0]}-{MODEL[1]}"
    if not model_dir.exists() or not REFERENCE_PATH.exists():
        run_script("train_model.py")


def ensure_registered(settings: ApiSettings, demo: bool) -> None:
    engine = make_engine(settings.database_url)
    init_db(engine)
    factory = session_factory(engine)
    # The reference has 18,000 rows; this trusted local load is not an API request.
    settings = replace(settings, max_rows_per_request=max(settings.max_rows_per_request, 100_000))
    with factory.begin() as s:
        model = repo.find_model(s, *MODEL)
        if model is None:
            model = registry.register_model(s, settings, f"versions/{MODEL[0]}-{MODEL[1]}")
            log.info("registered model %s %s (id %s)", model.name, model.version, model.id)
        refs = [d for d in repo.list_datasets(s, model.id, "reference") if d.name == REFERENCE_NAME]
        if refs:
            reference = refs[0]
        else:
            df = load_processed(REFERENCE_PATH, registry.schema_for(model))
            records = [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
                       for row in df.to_dict(orient="records")]
            reference = registry.register_dataset(s, settings, model.id, "reference", REFERENCE_NAME, records,
                                                  source=str(REFERENCE_PATH.relative_to(config.PROJECT_ROOT)))
            log.info("registered reference dataset %s (id %s, %d rows)", reference.name, reference.id, reference.row_count)
        model_id, reference_id = model.id, reference.id
        has_runs = repo.list_runs(s, model_id, 1, 0)[1] > 0

    if demo and not has_runs:
        cache = MonitorCache()
        for scenario, magnitude, seed in DEMO_RUNS:
            with factory.begin() as s:
                run = run_simulation(s, settings, cache, model_id, reference_id, scenario, magnitude,
                                     n=1000, seed=seed, with_labels=True)
                log.info("demo run %-20s magnitude %-5s -> %s", scenario, magnitude, run.overall_status)
    elif demo:
        log.info("monitoring history exists; demo runs skipped")
    engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="seed simulated monitoring runs")
    args = parser.parse_args()
    configure_logging()
    ensure_artifacts()
    ensure_registered(ApiSettings.from_env(), args.demo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
