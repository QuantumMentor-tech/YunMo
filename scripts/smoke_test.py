"""Phase 0 environment smoke test for YunMo (云墨).

Checks Python version, PyTorch, configured device, ffmpeg availability,
system RAM, and core package imports.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import sys
from pathlib import Path

import psutil
import torch

from yunmo.utils.config import ConfigError, load_config
from yunmo.utils.logging import setup_logging
from yunmo.utils.seed import seed_everything

REQUIRED_MODULES: tuple[str, ...] = (
    "yaml",
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "accelerate",
    "einops",
    "scenedetect",
    "av",
    "cv2",
    "imagehash",
    "PIL",
    "tensorboard",
    "gradio",
)


def check_ffmpeg() -> str:
    """Return the path to the ffmpeg executable or raise RuntimeError with install help."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install it on Windows via:\n"
            "  winget install Gyan.FFmpeg\n"
            "Then restart your PowerShell terminal so PATH updates take effect."
        )
    return ffmpeg_path


def check_imports(modules: tuple[str, ...] = REQUIRED_MODULES) -> dict[str, str]:
    """Import required packages and return a mapping of module name to version."""
    versions: dict[str, str] = {}
    missing: list[str] = []
    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "installed")
        except ImportError as exc:
            missing.append(f"{mod_name} ({exc})")

    if missing:
        raise RuntimeError("Missing required packages:\n  - " + "\n  - ".join(missing))
    return versions


def resolve_device(requested_device: str) -> torch.device:
    """Resolve and validate the PyTorch device from config."""
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Config requests hardware.device='cuda', but CUDA is not available. "
            "Use hardware.device='cpu' on CPU-only machines."
        )
    return torch.device(requested_device)


def run_smoke_test(config_path: Path) -> int:
    """Execute all Phase 0 smoke checks and return an exit code."""
    logger = setup_logging(level="INFO")
    logger.info("Starting YunMo Phase 0 smoke test...")
    logger.info("Python: %s (%s)", platform.python_version(), sys.executable)
    logger.info("OS: %s %s", platform.system(), platform.release())

    try:
        config = load_config(config_path)
    except ConfigError as exc:
        logger.error("Config check failed: %s", exc)
        return 1

    seed = int(config["experiment"]["seed"])
    seed_everything(seed)
    logger.info("Seeded RNGs with seed=%d", seed)

    try:
        device = resolve_device(config["hardware"]["device"])
        x = torch.randn(2, 4, device=device)
        y = (x @ x.T).sum().item()
        logger.info(
            "PyTorch %s | device=%s | cuda_available=%s | test_op=%.4f",
            torch.__version__,
            device,
            torch.cuda.is_available(),
            y,
        )
    except Exception as exc:
        logger.error("PyTorch / device check failed: %s", exc)
        return 1

    mem = psutil.virtual_memory()
    total_gb = mem.total / (1024**3)
    avail_gb = mem.available / (1024**3)
    max_ram_gb = float(config["hardware"]["max_ram_gb"])
    logger.info(
        "System RAM: %.2f GB total, %.2f GB available (configured budget: %.2f GB)",
        total_gb,
        avail_gb,
        max_ram_gb,
    )
    if avail_gb < 2.0:
        logger.warning("Low available RAM (%.2f GB). Close unused apps before running pipelines.", avail_gb)

    try:
        versions = check_imports()
        logger.info("All %d core packages imported successfully.", len(versions))
    except RuntimeError as exc:
        logger.error("Dependency check failed: %s", exc)
        return 1

    try:
        ffmpeg_path = check_ffmpeg()
        logger.info("ffmpeg found at: %s", ffmpeg_path)
    except RuntimeError as exc:
        logger.error("ffmpeg check failed: %s", exc)
        return 1

    logger.info("Smoke test PASSED.")
    return 0


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the smoke test."""
    parser = argparse.ArgumentParser(description="YunMo Phase 0 environment smoke test.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tiny.yaml"),
        help="Path to YAML config file (default: configs/tiny.yaml).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(run_smoke_test(args.config))

