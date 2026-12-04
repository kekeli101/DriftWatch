# DriftWatch

Statistical monitoring for deployed machine-learning models. DriftWatch compares production batches
with a versioned reference dataset and reports, as separate dimensions:

- **data quality**: schema, missing values, invalid types, out-of-range values, unknown categories,
  duplicates. A rejected batch never reaches drift detection;
- **data drift**: per-feature KS tests (numerical) and chi-square tests (categorical) with
  Benjamini–Hochberg correction, plus PSI as an effect size;
- **prediction drift**: shifts in the model's probabilities and positive rate;
- **performance**: metrics against delayed labels, compared with the test-set baseline;
- **concept-drift indicators**: segment-level changes in the gap between observed and predicted
  default rates.

Each dimension gets its own status (healthy, warning, critical or not assessed), and alerts carry
the evidence and a suggested action. Nothing is retrained automatically.

The use case is a credit-default classifier trained on the
[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
dataset (30,000 clients, CC BY 4.0).

![Overview page](docs/images/overview.png)

## Quick start

With Docker (PostgreSQL, API and dashboard):

```bash
docker compose up --build
```

The first start downloads and verifies the dataset, trains the models, registers them and adds five
**simulated** monitoring runs so the dashboard has history. Then open the dashboard at
http://localhost:8501 and the API docs at http://localhost:8000/docs. See
[docs/deployment.md](docs/deployment.md).

Without Docker (Python 3.12; pinned versions tested on 3.12.13):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements-dev.txt && pip install --no-deps -e .
```

```bash
python scripts/bootstrap.py --demo
```

```bash
uvicorn driftwatch.api.main:app --port 8000
```

```bash
streamlit run dashboard/app.py
```

`bootstrap.py` runs `scripts/download_data.py` and `scripts/train_model.py` when their outputs are
missing, then registers the model and reference dataset in the database (SQLite in `data/` unless
`DATABASE_URL` is set).

## Results

All numbers are measured on simulated drift injected into the untouched 6,000-row production
holdout. The full tables, with Wilson 95 % intervals, are in [docs/evaluation.md](docs/evaluation.md);
regenerate them with `python scripts/evaluate_detectors.py` (about 9 minutes).

**Baseline model.** Logistic regression, test ROC-AUC 0.754, recall 0.33 at threshold 0.5. Random
forest reaches ROC-AUC 0.773 and was kept as the comparison. See [docs/model.md](docs/model.md).

**False alarms under no drift** (200 batches per size):

| | n = 500 | n = 2,000 |
|---|---|---|
| Data drift | 1.5 % | 1.0 % |
| Prediction drift | 0.0 % | 0.0 % |
| Performance | 5.0 % | 0.0 % |
| Concept drift | 4.0 % | 4.0 % |
| **Any dimension** | **10.5 %** | **5.0 %** |

Each dimension stays at or below 5 %, but they add up: at 500 labelled rows, one batch in ten raises
some warning although nothing changed. The thresholds were set before the evaluation and were
not tuned to it. For small labelled batches, expect to review warnings before acting on them.

**Detection** (50 batches per cell):

- Strong drift is detected in every batch for every scenario: credit limits +10 % (n = 2,000),
  bill-amount spread +5 %, ages +5 % (n = 2,000), graduate share 0.35 → 0.50, risky-applicant
  over-sampling at strength 0.5, and the concept-drift scenario at flip probability 0.1
  (n = 2,000).
- Weak drift is missed: ages +1 % (0 %), ages +3 % at n = 500 (14 %), graduate share 0.38 (4–10 %),
  concept drift at flip probability 0.02 (8–12 %).
- Credit limits are flagged even at +2 % with 500 rows. `limit_bal` takes only 77 distinct values
  (multiples of 10,000), and scaling moves every value off that grid, which the KS test notices.
  Real limit changes would probably stay on the grid, so this sensitivity is partly an artefact of
  the simulation.
- When one feature drifts, other untouched features are sometimes flagged too. The mean false
  discovery proportion over the 24 transformation cells is about 3.5 % (Benjamini–Hochberg
  targets 5 %), but single cells at n = 500 reach 6–10 %. The bill and payment amounts are
  correlated, so they tend to deviate together, and 50 trials per cell is a noisy estimate.
- **Delay:** a sudden 10 % change in credit limits was caught in the first drifted window in all
  25 sequences, with no false alarms before the change. A gradual drift was first caught at a
  median magnitude of 2.2 %.
- **Data quality:** all 10 injected failure configurations (six kinds) were detected in every
  batch, and batches were rejected exactly where the thresholds and per-column policies say. For
  example, any unknown value in `sex` rejects a batch, while unknown `education` codes are tolerated
  up to 5 %.
- **Cost:** about 150 ms per monitoring run (p95 180 ms), with 4 MB of peak Python memory for a
  2,000-row batch.

## Dashboard

| | |
|---|---|
| ![Feature drift](docs/images/feature_drift.png) | ![Predictions and performance](docs/images/performance.png) |
| ![Simulation lab](docs/images/simulation_lab.png) | ![Alerts and reports](docs/images/alerts.png) |

Five pages: overview, data quality and drift, predictions and performance, simulation lab, and
alerts and reports. Statuses always come with an icon and a label, not colour alone. Every
simulated batch carries a banner saying so. Reports download as Markdown or JSON. The dashboard
only calls the REST API and computes no statistics.

## Architecture

```
dashboard (Streamlit) ──HTTP──▶ API (FastAPI) ──▶ services ──▶ Monitor ──▶ detection, quality, performance
                                                     │                         │
                                                     ▼                         ▼
                                     database (SQLAlchemy: SQLite / PostgreSQL)  decision engine → alerts
```

Layers and the rules that keep them apart (the API holds no mathematics, the detection engine knows
no web framework, the decision engine sees only report dictionaries) are described in
[docs/architecture.md](docs/architecture.md). The statistics are in
[docs/methodology.md](docs/methodology.md); the endpoints in [docs/api.md](docs/api.md).

## Tests

```bash
pytest
```

163 tests without the dataset: unit tests, API end-to-end tests on a temporary database, and
dashboard tests with Streamlit's AppTest against the in-process API. With the dataset downloaded and
models trained, 12 more tests run on the real data (marked `requires_data`). The API and dashboard
tests also run on PostgreSQL when `DRIFTWATCH_TEST_DATABASE_URL` is set. GitHub Actions runs all of
this, plus a Docker build, on every push.

## Definition of done

| Item | State |
|---|---|
| Real dataset, checksummed, with provenance | Done ([dataset.md](docs/dataset.md)) |
| Baseline model and comparison, versioned artifacts | Done ([model.md](docs/model.md)) |
| KS, chi-square, PSI (own implementation), multiple-testing correction | Done |
| Data, prediction and concept drift kept distinct | Done: separate statuses, alerts and pages |
| Data-quality gate before drift detection | Done |
| Drift simulation and measured evaluation with intervals | Done ([evaluation.md](docs/evaluation.md)) |
| REST API with persistence and history | Done |
| Dashboard | Done |
| Alerts with evidence; no automatic retraining | Done |
| Docker, docker-compose with PostgreSQL | Done, verified locally |
| CI | Done, passing on GitHub Actions |
| Public deployment | **Not done.** `render.yaml` and `Dockerfile.render` are ready and were tested locally under free-tier-like limits, but not yet run on Render ([deployment.md](docs/deployment.md#render)) |
| Comparison with an existing tool (e.g. Evidently) | **Not done** |
| Demo video | **Not done** |

## Limitations

- **All drift in the evaluation is simulated.** The dataset is one snapshot from Taiwan in 2005, so
  no real production drift was observed. The scenarios are plausible but chosen by hand.
- **Selection-based scenarios resample with replacement.** Scenarios that change the mix of
  applicants (risky applicants, graduate share) can repeat rows, so the duplicate-row check raises
  a data-quality warning on those batches. That warning is real for the batch, but it comes from
  the simulation, not from the drift being simulated.
- **The overall false-alarm rate at small batch sizes is 10.5 %.** See above.
- **Concept-drift indicators are not proof.** They need labels and flag changed calibration
  within segments; other causes can produce the same signal.
- **The model's recall is low (0.33)** and the decision threshold was not optimised, because that
  needs a business cost of a missed default. Calibration was not checked.
- **No schema migrations** (tables come from `create_all`), **no user accounts or rate limiting**:
  a single optional API key protects the API.
- **Monitoring runs are synchronous.** A 2,000-row run takes well under a second, but very large
  batches would need a job queue.

## Layout

```
src/driftwatch/
  config.py            paths, decisions, monitoring thresholds, API settings
  ingestion/           loader, schema, schema validator
  modeling/            split, preprocessing, training, evaluation, artifacts
  detection/           KS, PSI, chi-square, BH correction, prediction and concept drift
  monitoring/          data-quality gate, performance, Monitor orchestrator
  alerts/              decision engine and alerts
  simulation/          drift generator, scenario catalogue, evaluation harness
  database/            SQLAlchemy models, session, repository
  services/            registry, monitoring and simulation services used by the API
  api/                 FastAPI app, routes, Pydantic schemas
  reporting.py         Markdown export of a monitoring report
dashboard/             Streamlit app, API client, pages in views/
scripts/               download_data, train_model, bootstrap, evaluate_detectors, simulate_production
docker/, Dockerfile, docker-compose.yml, render.yaml, .github/workflows/ci.yml
tests/                 unit/, integration/ (real data, API, dashboard), evaluation/
docs/                  dataset, model, methodology, evaluation, api, architecture, deployment
```

## Licence

The dataset is licensed CC BY 4.0 by its creators and is not redistributed here. No licence has
been chosen for the code yet.
