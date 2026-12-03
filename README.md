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
| 3 | Statistical detection engine (KS, PSI, chi-square, …) | Not started |
| 4 | Drift simulation and detector evaluation | Not started |
| 5 | FastAPI backend and persistence | Not started |
| 6 | Streamlit dashboard | Not started |
| 7 | Docker, CI, deployment | Not started |
| 8 | Documentation and write-up | Not started |

Implemented so far:

- a checksum-verified download pipeline, a loader for the dataset, and a
  typed feature schema;
- a stratified train/test/production-holdout split, with the training
  partition saved as the versioned reference dataset;
- a logistic-regression baseline and a random-forest comparison model,
  saved as checksummed, versioned artifacts.

Test ROC-AUC is 0.754 for logistic regression and 0.773 for the random
forest. Recall for defaults is only about 33 % at the default 0.5 threshold.
See [docs/model.md](docs/model.md).

The detection engine, API and dashboard are not implemented yet.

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

## Tests

```bash
pytest
```

Tests marked `requires_data` run against the real dataset and the trained
models. They are skipped if those have not been produced.

## Layout

```
src/driftwatch/
  config.py            paths and dataset provenance
  ingestion/
    loader.py          download + checksum, parsing, canonical columns
    schema.py          FeatureSpec / DatasetSchema, credit-default schema
  modeling/
    split.py           stratified, deterministic partitioning
    preprocessing.py   category merges + encoding as a sklearn pipeline
    train.py           model definitions, cross-validation
    evaluation.py      binary classification metrics (reused for monitoring)
    artifacts.py       versioned, checksummed model save/load
scripts/
  download_data.py
  train_model.py
tests/unit/            no network or data needed
tests/integration/     run against the downloaded dataset
docs/dataset.md, docs/model.md
```

The code lives in a `driftwatch` package under `src/` (the "src layout") so
that subpackages such as `api`, `database` and `config` cannot clash with
installed libraries. Inside it, the layout follows the project specification,
and directories are added as their functionality is implemented.

## Data licence

The dataset is licensed CC BY 4.0 by its creators and is not redistributed
here. This project has not chosen a code licence yet.
