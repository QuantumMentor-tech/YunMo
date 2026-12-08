"""YAML configuration loading and validation utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class ConfigError(ValueError):
    """Raised when a YAML configuration file is missing or invalid."""


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to ``base_dir`` (defaults to project root)."""
    target = Path(path)
    if target.is_absolute():
        return target
    root = base_dir if base_dir is not None else get_project_root()
    return (root / target).resolve()


def load_config(
    config_path: str | Path,
    required_sections: tuple[str, ...] = ("experiment", "hardware", "data", "model"),
) -> dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML file.
        required_sections: Top-level keys that must exist in the loaded mapping.

    Returns:
        Parsed configuration dictionary.

    Raises:
        ConfigError: If the file does not exist, cannot be parsed, or is missing sections.
    """
    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    if not path.is_file():
        raise ConfigError(f"Configuration path is not a file: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Configuration in {path} must be a YAML mapping, got {type(data).__name__}.")

    missing = [key for key in required_sections if key not in data]
    if missing:
        raise ConfigError(f"Configuration {path} is missing required sections: {', '.join(missing)}")

    validate_hardware_config(data.get("hardware", {}))
    return data


def validate_hardware_config(hardware: dict[str, Any]) -> None:
    """Validate hardware settings and emit warnings for risky configurations."""
    if not isinstance(hardware, dict):
        raise ConfigError("Section 'hardware' must be a mapping.")

    device = hardware.get("device", "cpu")
    if device not in ("cpu", "cuda", "auto"):
        raise ConfigError(f"Unsupported hardware.device '{device}'. Expected 'cpu', 'cuda', or 'auto'.")

    precision = hardware.get("precision", "fp32")
    if precision not in ("fp32", "fp16"):
        raise ConfigError(
            f"Unsupported hardware.precision '{precision}'. Expected 'fp32' or 'fp16' (bf16 is not supported)."
        )

    num_workers = hardware.get("num_workers", 0)
    if not isinstance(num_workers, int) or num_workers < 0:
        raise ConfigError(f"hardware.num_workers must be a non-negative integer, got {num_workers!r}.")

    max_ram_gb = hardware.get("max_ram_gb", 12.0)
    if not isinstance(max_ram_gb, (int, float)) or max_ram_gb <= 0:
        raise ConfigError(f"hardware.max_ram_gb must be a positive number, got {max_ram_gb!r}.")
    if max_ram_gb > 12.0:
        logger.warning(
            "hardware.max_ram_gb is set to %.1f GB; keep peak RAM under ~12 GB on 16 GB hosts to avoid OOM.",
            max_ram_gb,
        )

