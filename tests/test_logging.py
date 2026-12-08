"""Tests for yunmo.utils.logging."""

from __future__ import annotations

from pathlib import Path

import pytest

from yunmo.utils.logging import get_logger, setup_logging


def test_setup_logging_writes_file(tmp_path: Path) -> None:
    """Verify setup_logging writes formatted messages to a log file."""
    log_file = tmp_path / "logs" / "test.log"
    logger = setup_logging(level="DEBUG", log_file=log_file, logger_name="yunmo_test")
    logger.info("hello yunmo")

    for handler in logger.handlers:
        handler.flush()
        handler.close()
    logger.handlers.clear()

    content = log_file.read_text(encoding="utf-8")
    assert "hello yunmo" in content
    assert "INFO" in content


def test_setup_logging_invalid_level() -> None:
    """Verify invalid log level raises ValueError."""
    with pytest.raises(ValueError, match="Invalid logging level"):
        setup_logging(level="NOT_A_LEVEL")


def test_get_logger_namespace() -> None:
    """Verify get_logger prefixes child loggers under yunmo."""
    child = get_logger("data.scene_split")
    assert child.name == "yunmo.data.scene_split"

