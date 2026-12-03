"""Logging configuration for the API, scripts and containers.

Logs go to stderr as single lines, so ``docker logs`` and hosting platforms
collect them. The level comes from DRIFTWATCH_LOG_LEVEL (default INFO).
Records and model inputs are never logged; only identifiers, statuses and
timings.
"""

from __future__ import annotations

import logging
import os

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: str | None = None) -> None:
    level = (level or os.environ.get("DRIFTWATCH_LOG_LEVEL", "INFO")).upper()
    logger = logging.getLogger("driftwatch")
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
