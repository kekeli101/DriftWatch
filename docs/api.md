# DriftWatch API (v1)

FastAPI service exposing model registration, data ingestion, monitoring runs,
history and alerts. While the server runs, interactive OpenAPI documentation
is served at `/docs` and the schema at `/openapi.json`.

## Running

```bash
uvicorn driftwatch.api.main:app --host 127.0.0.1 --port 8000
```

| Environment variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///data/driftwatch.db` | SQLAlchemy URL; PostgreSQL in deployment |
| `DRIFTWATCH_STORAGE_DIR` | `data/store` | Where submitted datasets are stored as CSV |
| `DRIFTWATCH_MODELS_DIR` | `models` | The only directory model artifacts can be registered from |
| `DRIFTWATCH_API_KEY` | unset | When set, every endpoint except `/health` requires header `X-API-Key` |
| `DRIFTWATCH_MAX_ROWS` | `50000` | Maximum records per request |

Tables are created on start-up. Migrations (Alembic) are planned for the
deployment phase.

## End-to-end example

`scripts/simulate_production.py` does this whole flow against a running
server:

```bash
python scripts/simulate_production.py --scenario limit_bal_increase --magnitude 0.1 --windows 3
python scripts/simulate_production.py --scenario downturn_concept --magnitude 0.2 --labels
```

Step by step:

1. `POST /api/v1/models` with `{"artifact_location": "versions/credit_default_logistic_regression-1.0.0"}`
2. `POST /api/v1/datasets/reference` with `{"model_id": 1, "name": "reference v1", "records": [...]}`
3. `POST /api/v1/predictions`, recording served predictions with `prediction_id`s
4. `POST /api/v1/datasets/production`, the batch with a `prediction_id` column
5. `POST /api/v1/labels`, outcomes for those predictions, whenever they arrive
6. `POST /api/v1/monitoring/run` with `{"model_id": 1, "reference_dataset_id": 1, "production_dataset_id": 2}`
7. `GET /api/v1/alerts?status=open`, then `PATCH /api/v1/alerts/{id}` to acknowledge or resolve

## Endpoints

| Method | Path | Description | Success |
|---|---|---|---|
| GET | `/api/v1/health` | Liveness and database connectivity (no key needed) | 200 |
| POST | `/api/v1/models` | Register a model artifact | 201 |
| GET | `/api/v1/models` | List models | 200 |
| GET | `/api/v1/models/{id}` | Model with schema, threshold, baseline metrics | 200 |
| POST | `/api/v1/datasets/reference` | Register a reference dataset | 201 |
| POST | `/api/v1/datasets/production` | Submit a production batch | 201 |
| GET | `/api/v1/datasets` | List datasets (`model_id`, `dataset_type` filters) * | 200 |
| GET | `/api/v1/datasets/{id}` | Dataset metadata * | 200 |
| POST | `/api/v1/monitoring/run` | Run monitoring synchronously; returns the full report | 201 |
| GET | `/api/v1/monitoring/results` | History, newest first (`model_id`, `limit`, `offset`) | 200 |
| GET | `/api/v1/monitoring/results/{id}` | Full report with all evidence | 200 |
| POST | `/api/v1/predictions` | Record predictions | 201 |
| POST | `/api/v1/labels` | Record outcomes for recorded predictions | 201 |
| GET | `/api/v1/alerts` | Alerts (`model_id`, `status`, `severity`, paging) | 200 |
| PATCH | `/api/v1/alerts/{id}` | Set status: `open`, `acknowledged` or `resolved` * | 200 |
| GET | `/api/v1/monitoring/results/{id}/export` | Report as a download, `format=markdown` or `json` * | 200 |
| GET | `/api/v1/monitoring/performance` | Performance metrics per labelled run (`model_id`) * | 200 |
| GET | `/api/v1/simulations/scenarios` | Simulation scenario catalogue * | 200 |
| POST | `/api/v1/simulations` | Generate a simulated batch from the holdout and monitor it * | 201 |

\* Not in the specification's proposed list. Added because the dashboard and
the simulation script need them, because alerts have a resolution status
that must be changeable, and because the dashboard's simulation lab and report
downloads need server-side endpoints. A simulated batch is stored as a
production dataset with source `simulation:<scenario>` and `simulated: true`
in its metadata and report.

## Request rules

**Model registration.**
- `artifact_location` is resolved inside `DRIFTWATCH_MODELS_DIR`. Paths that
  escape it (`../`, absolute paths) are refused.
- The artifact's checksum is verified before it is loaded, because joblib
  files are pickles and can run code when loaded.
- Name, version, algorithm and schema come from the artifact's metadata.
- Registering the same name and version twice returns 409.

**Reference datasets.**
- They must pass batch validation (not REJECTED).
- They must include the target column, which the concept-drift indicators
  need.

**Production batches.**
- They are stored as received and validated in each monitoring run. A broken
  batch still gets a complete report, with `data_quality.status = "rejected"`
  and no drift results.
- A `prediction_id` column links rows to recorded predictions and labels.
  Rows without a label are left out of performance metrics.
- Optional `metadata` records provenance. Simulated batches carry
  `"simulated": true` and the simulation metadata (spec §8.2), and reports
  for them carry `"simulated": true`.

**Predictions and labels.**
- `prediction_id` is unique per model.
- A request is all-or-nothing. It is refused (409) if any ID is already
  recorded or already labelled, and (422) if any label refers to an unknown
  prediction or an ID is duplicated within the request.
- Probabilities must be in [0, 1]; classes and labels must be 0 or 1.

**Size limit.** At most `DRIFTWATCH_MAX_ROWS` records per request.

## Monitoring report

`POST /monitoring/run` and `GET /monitoring/results/{id}` return a run
summary plus `report`. The report has:

| Key | Contents |
|---|---|
| `data_quality` | `status` (valid / warning / rejected), `issues[]`, missing-value rates |
| `data_drift` | Per-feature method, statistic, p-value, BH-adjusted p-value, PSI and level, decision, binning details; `null` if the batch was rejected |
| `prediction_drift` | KS, PSI, positive-rate change and test, mean probability, `detected`, `material` |
| `performance` | Metrics and changes against the model's recorded test metrics, or `available: false` with a reason |
| `concept_drift` | Segment calibration-gap comparisons and flagged segments, or `available: false` with a reason |
| `statuses` | Independent status per dimension plus `overall` (`healthy` / `warning` / `critical` / `unknown`) |
| `alerts` | Alerts raised, with evidence and suggested investigation steps |
| `config` | The thresholds used, so every result can be reproduced |

The report keeps "not detected" (`healthy`) distinct from "not assessable"
(`unknown` / `available: false`), as spec §10.4 requires.

## Errors

Service errors use one envelope:

```json
{"error": {"code": "not_found", "message": "model 9 not found"}}
```

| Status | Code | When |
|---|---|---|
| 401 | – | Missing or wrong API key, when one is configured |
| 404 | `not_found` | Unknown model, dataset, run or alert |
| 409 | `conflict` | Duplicate model version, prediction or label |
| 422 | `invalid_request` | Domain validation failed (bad artifact path, invalid reference data, size limit) |
| 422 | (FastAPI format) | Request body fails schema validation |
| 500 | `monitoring_failed` | A run raised; the failure is stored and `monitoring_run_id` is returned |
| 500 | `integrity_error` | A stored file failed its checksum |
| 500 | `internal_error` | Anything else. Details are logged, not returned, so records are not exposed |

## Storage

The database holds metadata and results. Its tables follow spec §11, with
additions documented in `src/driftwatch/database/models.py`. Submitted
datasets are CSV files under `DRIFTWATCH_STORAGE_DIR`, named by SHA-256 and
checked on every read. Identical submissions share one file.

## Security notes

- No authentication by default, suitable for local use only. Set
  `DRIFTWATCH_API_KEY` before exposing the API (spec §18).
- No uploaded content is executed. Model artifacts load only from the
  configured directory, after checksum verification.
- Unhandled errors return a generic message; the details go to the server
  log.
