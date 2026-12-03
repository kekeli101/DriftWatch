#!/bin/sh
# Prepare data, models and registrations (idempotent), then serve the API.
set -e
if [ "${DRIFTWATCH_DEMO:-0}" = "1" ]; then
    python scripts/bootstrap.py --demo
else
    python scripts/bootstrap.py
fi
exec uvicorn driftwatch.api.main:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers
