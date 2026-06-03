"""Lightweight performance logging utilities."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from time import perf_counter
from typing import Iterator

PERFORMANCE_ENV_VAR = "CALCIUM_FLIM_IMAGER_PERFORMANCE"
LOGGER_NAME = "calcium_flim_imager.performance"

_performance_enabled = os.environ.get(PERFORMANCE_ENV_VAR, "").lower() in {"1", "true", "yes", "on"}


def performance_enabled() -> bool:
    """Return whether performance timing logs are enabled."""
    return _performance_enabled


def set_performance_logging(enabled: bool) -> None:
    """Enable or disable timing logs for this process."""
    global _performance_enabled
    _performance_enabled = bool(enabled)
    _configure_logger()


@contextmanager
def time_block(label: str) -> Iterator[None]:
    """Log elapsed time for a code block when performance logging is enabled."""
    if not performance_enabled():
        yield
        return

    logger = _configure_logger()
    start = perf_counter()
    try:
        yield
    finally:
        elapsed_s = perf_counter() - start
        logger.info("%s: %.3f s", label, elapsed_s)


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[Calcium FLIM Imager performance] %(message)s"))
        logger.addHandler(handler)

    return logger
