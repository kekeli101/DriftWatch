# Deployment

## Docker Compose (local)

```bash
docker compose up --build
```

Starts three containers:

| Service | Port | What it does |
|---|---|---|
| `db` | – | PostgreSQL 16 with a named volume `pgdata` |
| `api` | 8000 | runs `scripts/bootstrap.py`, then uvicorn. Swagger UI at `/docs` |
| `dashboard` | 8501 | Streamlit dashboard, talking to `http://api:8000` |

On first start the API container downloads the UCI dataset, checks its SHA-256 checksum, trains both
models and registers the baseline model and reference dataset v1. Training is seeded, so the
container reproduces the test metrics in [model.md](model.md) exactly (verified: logistic regression
ROC-AUC 0.7538). The `data` and `models` volumes keep these files, so later starts skip straight to
registration checks. With `DRIFTWATCH_DEMO=1` (the compose default) five simulated monitoring runs
are added when the database has no history, so the dashboard has something to show. They are
stored as simulated data and labelled as such everywhere.

Verified in development: build, first start (about 45 s in the development container), the five demo runs,
every dashboard page, and a restart that keeps the history and skips the demo seed.

### Configuration

| Variable | Default | Used by |
|---|---|---|
| `DATABASE_URL` | SQLite in `data/` | API. `postgres://` and `postgresql://` URLs are switched to the psycopg 3 driver |
| `DRIFTWATCH_API_KEY` | unset | API and dashboard. When set, every endpoint except `/health` requires `X-API-Key` |
| `DRIFTWATCH_DEMO` | `0` (`1` in compose) | API start-up: seed simulated runs |
| `DRIFTWATCH_MAX_ROWS` | 50000 | API: rows per request |
| `DRIFTWATCH_LOG_LEVEL` | `INFO` | API and scripts |
| `DRIFTWATCH_API_URL` | `http://127.0.0.1:8000` | dashboard. A bare host name gets `https://` |
| `POSTGRES_PASSWORD` | `driftwatch` | compose only. Change it for anything shared |

## Render

`render.yaml` is a Render blueprint: a free PostgreSQL database, the API (built from
`Dockerfile.render`, which downloads the data and trains the models at build time) and the dashboard
(plain `Dockerfile`). Render generates the API key and shares it with the dashboard.

To deploy:

1. In Render, choose **New > Blueprint** and connect the GitHub repository (Render asks for access
   to it the first time).
2. Pick branch `claude/clever-albattani-wv4db7`, or `main` once the branch is merged; in that case,
   change `branch:` in `render.yaml` too.
3. When asked for `DRIFTWATCH_API_URL`, enter the API's public URL. It is
   `https://driftwatch-api.onrender.com` unless Render adds a suffix because the name is taken. If
   you don't know it yet, enter anything, then correct it under the dashboard service's
   **Environment** once the API is live. The dashboard redeploys when the value changes.
4. The API key is under the API service's **Environment**. Every endpoint except `/api/v1/health`
   needs it in an `X-API-Key` header.

What has been checked: both images were built and run locally under limits close to Render's free
tier (0.1 CPU, 512 MB, a `postgres://` URL, `PORT` set by the platform). The API was ready in about
2 minutes, including the five demo runs, using 171 MB; the dashboard used 136 MB and every page
rendered. What has not been checked: the blueprint has not been run on Render itself, because this
development environment has no Render account or network access to Render. If Render rejects a
field, its error names the field.

Free-plan constraints, as generally documented by Render (check the current terms): services spin
down when idle and take a while to wake; free databases expire after a fixed period.

## CI

`.github/workflows/ci.yml` runs on every push:

1. unit, API and dashboard tests on SQLite;
2. the API and dashboard tests again on a PostgreSQL 16 service container;
3. dataset download, training and the tests that need the real data;
4. a Docker image build and import check.

The workflow passed on GitHub Actions on 2026-12-03, all steps included (download, training,
real-data tests, image build).

## Not included

- Database migrations. Tables are created with `create_all`; a schema change needs Alembic or a
  manual migration.
- TLS, rate limiting and user accounts. Put the API behind a reverse proxy for anything public.
