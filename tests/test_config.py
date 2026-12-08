"""Tests for yunmo.utils.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from yunmo.utils.config import ConfigError, get_project_root, load_config, resolve_path


def test_load_tiny_config() -> None:
    """Verify configs/tiny.yaml loads and passes validation."""
    cfg_path = get_project_root() / "configs" / "tiny.yaml"
    cfg = load_config(cfg_path)
    assert cfg["experiment"]["name"] == "yunmo-tiny"
    assert cfg["hardware"]["device"] == "cpu"
    assert cfg["hardware"]["precision"] == "fp32"
    assert cfg["data"]["height"] == 64
    assert cfg["data"]["width"] == 64


def test_load_missing_config_raises(tmp_path: Path) -> None:
    """Verify missing config file raises ConfigError."""
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_load_invalid_device_raises(tmp_path: Path) -> None:
    """Verify invalid hardware.device raises ConfigError."""
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        "experiment: {name: x}\nhardware: {device: tpu}\ndata: {}\nmodel: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Unsupported hardware.device"):
        load_config(bad_cfg)


def test_resolve_path_relative_and_absolute(tmp_path: Path) -> None:
    """Verify resolve_path handles both relative and absolute paths."""
    rel = resolve_path("configs/tiny.yaml", base_dir=tmp_path)
    assert rel == (tmp_path / "configs" / "tiny.yaml").resolve()

    abs_target = tmp_path / "abs.txt"
    assert resolve_path(abs_target, base_dir=tmp_path) == abs_target

