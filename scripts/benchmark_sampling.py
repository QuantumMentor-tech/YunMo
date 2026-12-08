"""Benchmark sampling latency (seconds/step) for tiny, small, and base configs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from yunmo.models.dit import YunMoDiT
from yunmo.sample.sampler import sample_latents
from yunmo.utils.config import load_config
from yunmo.utils.logging import setup_logging


def benchmark_configs(config_paths: list[Path], steps: int = 3, cfg_scale: float = 5.0) -> str:
    """Measure per-step sampling latency on CPU (or CUDA if available) for each config."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lines = [
        f"Device: {device} | Steps measured: {steps} | CFG scale: {cfg_scale}",
        "",
        "| Config | Params | Latent Shape | Sec / Step | Est. 30-Step Time |",
        "|---|---:|---|---:|---:|",
    ]
    for path in config_paths:
        cfg = load_config(path)
        model = YunMoDiT.from_config(cfg).to(device).eval()
        params = sum(p.numel() for p in model.parameters())

        d_cfg = cfg["data"]
        v_cfg = cfg["vae"]
        n_frames = int(d_cfg["num_frames"])
        t_lat = (n_frames - 1) // int(v_cfg.get("temporal_compression", 4)) + 1
        h_lat = int(d_cfg["height"]) // int(v_cfg.get("spatial_compression", 8))
        w_lat = int(d_cfg["width"]) // int(v_cfg.get("spatial_compression", 8))
        c_lat = int(v_cfg.get("latent_channels", 16))
        shape = (1, c_lat, t_lat, h_lat, w_lat)

        text_dim = int(cfg["model"].get("text_dim", 512))
        max_len = int(cfg["text_encoder"].get("max_length", 77))
        cond = torch.randn(1, max_len, text_dim, device=device)
        uncond = torch.zeros(1, max_len, text_dim, device=device)
        mask = torch.ones(1, max_len, dtype=torch.long, device=device)

        # Warmup 1 step
        sample_latents(model, shape, cond, mask, uncond, mask, steps=1, cfg_scale=cfg_scale, device=device)
        _, timing = sample_latents(
            model, shape, cond, mask, uncond, mask, steps=steps, cfg_scale=cfg_scale, device=device
        )
        sec_per_step = timing["sec_per_step"]
        lines.append(
            f"| `{cfg['model']['size']}` | {params/1e6:.2f}M | `{shape}` | {sec_per_step:.3f}s | {sec_per_step * 30:.1f}s |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Benchmark YunMo sampling speed.")
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=[Path("configs/tiny.yaml"), Path("configs/small.yaml"), Path("configs/base.yaml")],
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--cfg", type=float, default=5.0)
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    print(benchmark_configs(args.configs, steps=args.steps, cfg_scale=args.cfg))

