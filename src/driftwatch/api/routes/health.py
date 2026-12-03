from fastapi import APIRouter, Request
from sqlalchemy import text

from driftwatch import __version__
from driftwatch.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Liveness and database connectivity. Never requires an API key."""
    try:
        with request.app.state.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db = "ok"
    except Exception:
        db = "unavailable"
    return HealthResponse(status="ok" if db == "ok" else "degraded", version=__version__, database=db)
