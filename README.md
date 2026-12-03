# DriftWatch

Statistical monitoring for deployed machine-learning models: detects drift in
input features and predictions, tracks performance once labels arrive, and
flags data-quality problems.

The first use case is a credit-default classifier trained on the
[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
dataset.

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 | Environment, dataset acquisition, feature schema | **Done** |
| 2 | Baseline model (logistic regression, random forest) | **Done** |
| 3 | Statistical detection engine (KS, PSI, chi-square, …) | **Done** |
| 4 | Drift simulation and detector evaluation | **Done** |
| 5 | FastAPI backend and persistence | **Done** |
| 6 | Streamlit dashboard | Not started |
| 7 | Docker, CI, deployment | Not started |
| 8 | Documentation and write-up | Not started |

Implemented so far:

- **Data and model:** a checksum-verified dataset pipeline and feature
  schema; a stratified split with a versioned reference dataset; a
  logistic-regression baseline (test ROC-AUC 0.754) and a random-forest
  comparison, saved as checksummed artifacts. See [docs/model.md](docs/model.md).
- **Detection engine:** KS, PSI (implemented directly) and chi-square tests,
  with Benjamini–Hochberg correction; prediction drift; performance tracking
  against delayed labels; label-based concept-drift indicators; schema and
  data-quality validation; a decision engine that gives each dimension its
  own status and raises alerts with evidence. See
  [docs/methodology.md](docs/methodology.md).
- **Simulation and evaluation:** reproducible drift scenarios (none,
  numerical, categorical, sudden, gradual, prediction, concept, data quality)
  and a measured evaluation with confidence intervals. See
  [docs/evaluation.md](docs/evaluation.md).
- **API:** FastAPI with SQLAlchemy persistence (SQLite locally; PostgreSQL
  through `DATABASE_URL`) and an optional API key. See [docs/api.md](docs/api.md)
  and [docs/architecture.md](docs/architecture.md).

The dashboard, Docker, CI and deployment are not implemented yet.

## Setup

Requires Python 3.12 or later. Pinned versions were tested on 3.12.13.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

## Getting the data

```bash
python scripts/download_data.py
```

This downloads the archive into `data/raw/`, verifies its SHA-256, and writes
`data/processed/credit_default.csv` plus a provenance record. Data files are
git-ignored. See [docs/dataset.md](docs/dataset.md) for provenance, licence,
schema and data findings.

## Training the baseline model

```bash
python scripts/train_model.py
```

Splits the data, saves the reference dataset, cross-validates and trains both
models, and saves them under `models/versions/`. See
[docs/model.md](docs/model.md) for the decisions, results and limitations.

## Running the API

```bash
uvicorn driftwatch.api.main:app --port 8000
```

Then open http://127.0.0.1:8000/docs. To feed it simulated traffic:

```bash
python scripts/simulate_production.py --scenario limit_bal_increase --windows 3
```

## Evaluating the detectors

```bash
python scripts/evaluate_detectors.py
```

Takes about 8 minutes, and regenerates `docs/evaluation.md`.

## Tests

```bash
pytest
```

Tests marked `requires_data` run against the real dataset and the trained
models. They are skipped if those have not been produced. The API tests use
a temporary database and a small synthetic model, so they always run.

## Layout

```
src/driftwatch/
  config.py            paths, decisions, monitoring thresholds, API settings
  ingestion/           loader, schema, schema validator
  modeling/            split, preprocessing, training, evaluation, artifacts
  detection/           KS, PSI, chi-square, BH correction, prediction and concept drift
  monitoring/          data quality gate, performance, Monitor orchestrator
  alerts/              decision engine and alerts
  simulation/          drift generator, scenario catalogue, evaluation harness
  database/            SQLAlchemy models, session, repository
  services/            registry and monitoring services used by the API
  api/                 FastAPI app, routes, Pydantic schemas
scripts/               download_data, train_model, evaluate_detectors, simulate_production
tests/unit/            no network or data needed
tests/integration/     real dataset, trained models, API end to end
tests/evaluation/      statistical smoke tests on real data
docs/                  dataset, model, methodology, evaluation, api, architecture
```

The code lives in a `driftwatch` package under `src/` (the "src layout") so
that subpackages such as `api`, `database` and `config` cannot clash with
installed libraries. Inside it, the layout follows the project specification,
and directories are added as their functionality is implemented.

## Data licence

The dataset is licensed CC BY 4.0 by its creators and is not redistributed
here. This project has not chosen a code licence yet.
