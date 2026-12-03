"""FastAPI application factory.

Run locally:
    uvicorn driftwatch.api.main:app --reload

Configuration comes from the environment (``ApiSettings.from_env``):
DATABASE_URL, DRIFTWATCH_STORAGE_DIR, DRIFTWATCH_MODELS_DIR,
DRIFTWATCH_API_KEY, DRIFTWATCH_MAX_ROWS, DRIFTWATCH_SIMULATION_SOURCE,
DRIFTWATCH_LOG_LEVEL.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from driftwatch import __version__
from driftwatch.api.deps import require_api_key
from driftwatch.api.routes import alerts, datasets, health, models, monitoring, records, simulations
from driftwatch.config import ApiSettings
from driftwatch.database.session import init_db, make_engine, session_factory
from driftwatch.ingestion.loader import DatasetIntegrityError
from driftwatch.logging_setup import configure_logging
from driftwatch.services.errors import ServiceError
from driftwatch.services.monitoring import MonitorCache

API_PREFIX = "/api/v1"
log = logging.getLogger("driftwatch.api")


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    configure_logging()
    settings = settings or ApiSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db(app.state.engine)
        yield
        app.state.engine.dispose()

    app = FastAPI(
        title="DriftWatch",
        version=__version__,
        description="Statistical drift, data-quality and performance monitoring for deployed ML models.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = make_engine(settings.database_url)
    app.state.session_factory = session_factory(app.state.engine)
    app.state.monitor_cache = MonitorCache()

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, exc: ServiceError) -> JSONResponse:
        detail = exc.args[0] if exc.args else exc.code
        body = detail if isinstance(detail, dict) else {"message": str(detail)}
        return JSONResponse(status_code=exc.http_status, content={"error": {"code": exc.code, **body}})

    @app.exception_handler(DatasetIntegrityError)
    async def integrity_error(_: Request, exc: DatasetIntegrityError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"error": {"code": "integrity_error", "message": str(exc)}})

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        # Details go to the log, not the client, so records and paths are not exposed.
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": "internal server error"}})

    app.include_router(health.router, prefix=API_PREFIX)
    protected = [Depends(require_api_key)]
    for module in (models, datasets, monitoring, records, alerts, simulations):
        app.include_router(module.router, prefix=API_PREFIX, dependencies=protected)
    return app


app = create_app()
