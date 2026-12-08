"""Tests for scripts.smoke_test."""

from __future__ import annotations

import pytest

from scripts.smoke_test import check_ffmpeg, check_imports, resolve_device


def test_check_ffmpeg_missing_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify check_ffmpeg raises a clear Windows install error when missing."""
    monkeypatch.setattr("scripts.smoke_test.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="winget install Gyan.FFmpeg"):
        check_ffmpeg()


def test_check_imports_missing_raises() -> None:
    """Verify check_imports raises RuntimeError for missing modules."""
    with pytest.raises(RuntimeError, match="Missing required packages"):
        check_imports(("nonexistent_yunmo_pkg_xyz",))


def test_resolve_device_cpu() -> None:
    """Verify resolve_device('cpu') returns a CPU torch.device."""
    device = resolve_device("cpu")
    assert device.type == "cpu"

