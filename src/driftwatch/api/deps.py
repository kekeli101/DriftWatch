"""Request dependencies: settings, database session, monitor cache, API key."""

from __future__ import annotations

import secrets
from collections.abc import Iterator

from fastapi import Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from driftwatch.config import ApiSettings
from driftwatch.database.session import session_scope
from driftwatch.services.monitoring import MonitorCache


def get_settings(request: Request) -> ApiSettings:
    return request.app.state.settings


def get_cache(request: Request) -> MonitorCache:
    return request.app.state.monitor_cache


def get_session(request: Request) -> Iterator[Session]:
    yield from session_scope(request.app.state.session_factory)


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    """Enforce ``X-API-Key`` when ``DRIFTWATCH_API_KEY`` is configured."""
    expected = request.app.state.settings.api_key
    if expected is None:
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="missing or invalid API key")
