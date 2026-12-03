# Architecture

DriftWatch follows the layered design of spec section 5. Each layer depends
only on the layers below it.

```
 Presentation    dashboard/ (Streamlit)                scripts/simulate_production.py
                          │ HTTP                                  │ HTTP
 API             api/  routes → deps → schemas (Pydantic)
                          │ calls
 Services        services/  registry · monitoring (runs, predictions, labels, alerts) · simulation
                 reporting.py (Markdown export of a stored report)
                     │                         │
 Persistence     database/  models · session · repository        CSV storage (data/store)
                     │
 Decision        alerts/alert_manager.py   per-dimension statuses, alerts
                     ▲ consumes the report (a dict), never raw data
 Detection       monitoring/monitor.py orchestrates:
                   detection/  ks · psi · chi_square · multiple_testing ·
                               prediction_drift · concept_drift
                   monitoring/ quality (validation gate) · performance
                     │
 Ingestion       ingestion/  loader · schema · validator
 Modelling       modeling/   split · preprocessing · train · evaluation · artifacts
 Simulation      simulation/ drift_generator · scenarios · evaluation
```

## Separation rules (spec section 5.3)

| Rule | How it is kept |
|---|---|
| The dashboard does no statistics | `dashboard/` imports only Streamlit, Altair, pandas and httpx, and calls the REST API through `dashboard/client.py`. It only lays out numbers from stored reports. |
| The API holds no mathematics | Routes validate requests and call `services/`. Services call `Monitor`. |
| The detection engine does not depend on web frameworks | `detection/` and `monitoring/` import only numpy, pandas, SciPy and scikit-learn |
| The alert engine consumes structured results | `decide(report, config)` takes the report dict. It never sees a DataFrame. |

## Key flows

**Monitoring run** (`POST /monitoring/run`):

1. The service checks that the model and datasets belong together.
2. It loads the fitted `Monitor` from the cache, or builds one: it loads the
   artifact with a checksum check, loads the reference CSV with a checksum
   check, and fits the detectors.
3. It loads the batch and joins labels through `prediction_id`.
4. `Monitor.run` validates the batch, runs drift detection with BH
   correction, prediction drift, and performance and concept drift where
   labels exist, then calls `decide`.
5. `repository.save_run_results` stores the run, the feature rows, the
   metrics and the alerts in one transaction.

**Reproducibility.** Every artefact is identified by content:
- the raw archive, the processed CSV, the partitions and the model files have
  SHA-256 checksums;
- simulated batches carry their seed and a fingerprint;
- reports embed the full threshold configuration.

## Where things live

| Concern | Location |
|---|---|
| Paths, decisions, thresholds, API settings | `src/driftwatch/config.py` |
| Dataset schema | `src/driftwatch/ingestion/schema.py` |
| Statistical methods | `src/driftwatch/detection/`, documented in [methodology.md](methodology.md) |
| Measured detector behaviour | [evaluation.md](evaluation.md) |
| HTTP interface | [api.md](api.md) |
| Dashboard | `dashboard/app.py`, pages in `dashboard/views/` |
| Containers, CI, hosting | [deployment.md](deployment.md) |
| Model and data decisions | [model.md](model.md), [dataset.md](dataset.md) |
