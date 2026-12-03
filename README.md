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
| 2 | Baseline model (logistic regression, random forest) | Not started |
| 3 | Statistical detection engine (KS, PSI, chi-square, …) | Not started |
| 4 | Drift simulation and detector evaluation | Not started |
| 5 | FastAPI backend and persistence | Not started |
| 6 | Streamlit dashboard | Not started |
| 7 | Docker, CI, deployment | Not started |
| 8 | Documentation and write-up | Not started |

So far the repository contains a checksum-verified download pipeline, a
canonical loader for the dataset, and a typed feature schema that later
phases (validator, detectors) will consume. Nothing else is implemented yet.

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

## Tests

```bash
pytest
```

Tests marked `requires_data` run against the real dataset and are skipped if
it has not been downloaded.

## Layout

```
src/driftwatch/
  config.py            paths and dataset provenance
  ingestion/
    loader.py          download + checksum, parsing, canonical columns
    schema.py          FeatureSpec / DatasetSchema, credit-default schema
scripts/download_data.py
tests/unit/            no network or data needed
tests/integration/     run against the downloaded dataset
docs/dataset.md
```

The code lives in a `driftwatch` package under `src/` (the "src layout") so
that subpackages such as `api`, `database` and `config` cannot clash with
installed libraries. Inside it, the layout follows the project specification,
and directories are added as their functionality is implemented.

## Data licence

The dataset is licensed CC BY 4.0 by its creators and is not redistributed
here. This project has not chosen a code licence yet.
