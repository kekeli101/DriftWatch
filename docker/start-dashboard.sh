#!/bin/sh
set -e
exec streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port "${PORT:-8501}" \
    --server.headless true --browser.gatherUsageStats false
