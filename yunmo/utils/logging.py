"""Structured logging setup for YunMo."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    logger_name: str = "yunmo",
) -> logging.Logger:
    """Configure and return the YunMo logger.

    Args:
        level: Logging level name (e.g. 'DEBUG', 'INFO', 'WARNING').
        log_file: Optional file path to also write logs to.
        logger_name: Root logger name for the package.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level!r}")

    logger = logging.getLogger(logger_name)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Clear existing handlers so repeated calls in tests or scripts do not duplicate output.
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(stream=sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``yunmo`` namespace."""
    if name.startswith("yunmo"):
        return logging.getLogger(name)
    return logging.getLogger(f"yunmo.{name}")

