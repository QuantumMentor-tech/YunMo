"""Parameter, FLOP, and training VRAM profiler for YunMo DiT configurations."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yunmo.models.dit import YunMoDiT
from yunmo.utils.config import load_config
from yunmo.utils.logging import get_logger, setup_logging

logger = get_logger("models.profile")

VRAM_WARNING_THRESHOLD_GB = 5.5


@dataclass(frozen=True)
class ModelProfile:
    """Estimated compute and memory profile for a YunMoDiT configuration."""

    name: str
    param_count: int
    trainable_param_count: int
    estimated_gflops: float
    weights_mb: float
    gradients_mb: float
    optimizer_states_mb: float
    activations_no_ckpt_mb: float
    activations_with_ckpt_mb: float
    total_vram_no_ckpt_gb: float
    total_vram_with_ckpt_gb: float
    exceeds_6gb_warning: bool


def estimate_forward_flops(
    cfg: dict[str, Any],
    batch_size: int,
    latent_shape: tuple[int, int, int, int],
    text_len: int = 77,
) -> float:
    """Estimate analytical forward-pass FLOPs for YunMoDiT.

    Args:
        cfg: Parsed model YAML config.
        batch_size: Micro-batch size.
        latent_shape: ``(C_lat, T_lat, H_lat, W_lat)``.
        text_len: Sequence length of text tokens.
    """
    m_cfg = cfg["model"]
    c_lat, t_lat, h_lat, w_lat = latent_shape
    pt, ph, pw = m_cfg.get("patch_size", [1, 2, 2])
    t_p, h_p, w_p = t_lat // int(pt), h_lat // int(ph), w_lat // int(pw)
    n_tokens = t_p * h_p * w_p
    d = int(m_cfg["hidden_size"])
    depth = int(m_cfg["depth"])
    mlp_dim = int(d * float(m_cfg.get("mlp_ratio", 4.0)))
    attn_mode = str(m_cfg.get("attention_mode", "factorized"))

    # Patch embed + final linear
    patch_flops = 2.0 * n_tokens * (c_lat * int(pt) * int(ph) * int(pw)) * d
    final_flops = 2.0 * n_tokens * d * (c_lat * int(pt) * int(ph) * int(pw))

    # Per-block linear projections + attention dot products
    if attn_mode == "factorized":
        # Spatial: (T' blocks of H'*W' tokens) + Temporal: (H'*W' blocks of T' tokens)
        self_proj = 2.0 * 2.0 * n_tokens * (4 * d * d)
        spatial_attn = 4.0 * t_p * (h_p * w_p) ** 2 * d
        temporal_attn = 4.0 * (h_p * w_p) * (t_p ** 2) * d
        self_flops = self_proj + spatial_attn + temporal_attn
    else:
        self_proj = 2.0 * n_tokens * (4 * d * d)
        self_attn = 4.0 * (n_tokens ** 2) * d
        self_flops = self_proj + self_attn

    cross_flops = 2.0 * (n_tokens * d * d + 2 * text_len * d * d + n_tokens * d * d) + 4.0 * n_tokens * text_len * d
    mlp_flops = 2.0 * n_tokens * (2 * d * mlp_dim)
    ada_flops = 2.0 * (d * 6 * d)

    per_sample = patch_flops + depth * (self_flops + cross_flops + mlp_flops + ada_flops) + final_flops
    return float(batch_size * per_sample)


def profile_model(
    cfg: dict[str, Any],
    batch_size: int = 1,
    latent_shape: tuple[int, int, int, int] = (16, 5, 16, 16),
    precision: str | None = None,
) -> ModelProfile:
    """Compute parameter counts, FLOPs, and training VRAM estimates for a config."""
    model = YunMoDiT.from_config(cfg)
    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    prec = precision or str(cfg.get("hardware", {}).get("precision", "fp16"))
    weight_bytes = 2 if prec == "fp16" else 4

    # Mixed precision AdamW: fp16 weights (2B) + fp16 grads (2B) + fp32 master+m+v (12B) = 16B
    # Pure fp32 AdamW: fp32 weights (4B) + fp32 grads (4B) + fp32 m+v (8B) = 16B
    weights_mb = (param_count * weight_bytes) / (1024**2)
    gradients_mb = (trainable_count * weight_bytes) / (1024**2)
    opt_bytes = 12 if prec == "fp16" else 8
    optimizer_mb = (trainable_count * opt_bytes) / (1024**2)

    m_cfg = cfg["model"]
    pt, ph, pw = m_cfg.get("patch_size", [1, 2, 2])
    n_tokens = (latent_shape[1] // int(pt)) * (latent_shape[2] // int(ph)) * (latent_shape[3] // int(pw))
    d = int(m_cfg["hidden_size"])
    depth = int(m_cfg["depth"])
    act_bytes = 2 if prec == "fp16" else 4

    # Rough activation footprint per block: ~16 tensors of (B, N, D)
    per_block_act_mb = (batch_size * n_tokens * d * 16 * act_bytes) / (1024**2)
    act_no_ckpt_mb = depth * per_block_act_mb
    # With gradient checkpointing, only ~1 block + saved input checkpoints are live at once
    act_with_ckpt_mb = per_block_act_mb + (depth * batch_size * n_tokens * d * act_bytes) / (1024**2)

    total_no_ckpt_gb = (weights_mb + gradients_mb + optimizer_mb + act_no_ckpt_mb) / 1024.0
    total_with_ckpt_gb = (weights_mb + gradients_mb + optimizer_mb + act_with_ckpt_mb) / 1024.0

    flops = estimate_forward_flops(cfg, batch_size=batch_size, latent_shape=latent_shape)
    use_ckpt = bool(cfg.get("hardware", {}).get("gradient_checkpointing", False))
    active_vram_gb = total_with_ckpt_gb if use_ckpt else total_no_ckpt_gb
    exceeds = active_vram_gb > VRAM_WARNING_THRESHOLD_GB
    name = str(cfg.get("model", {}).get("size", cfg["experiment"]["name"]))

    if exceeds:
        logger.warning(
            "Model '%s' estimated VRAM (%.2f GB, checkpointing=%s) exceeds %.1f GB safe budget for a 6 GB GTX 1660!",
            name,
            active_vram_gb,
            use_ckpt,
            VRAM_WARNING_THRESHOLD_GB,
        )

    return ModelProfile(
        name=name,
        param_count=param_count,
        trainable_param_count=trainable_count,
        estimated_gflops=flops / 1e9,
        weights_mb=weights_mb,
        gradients_mb=gradients_mb,
        optimizer_states_mb=optimizer_mb,
        activations_no_ckpt_mb=act_no_ckpt_mb,
        activations_with_ckpt_mb=act_with_ckpt_mb,
        total_vram_no_ckpt_gb=total_no_ckpt_gb,
        total_vram_with_ckpt_gb=total_with_ckpt_gb,
        exceeds_6gb_warning=exceeds,
    )


def format_profile_table(profiles: list[ModelProfile]) -> str:
    """Format a Markdown table comparing model profiles."""
    lines = [
        "| Config | Params | GFLOPs (fwd) | Weights | Grads | Optim | Act (no ckpt) | Act (ckpt) | Total (no ckpt) | Total (ckpt) | 6GB Card |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in profiles:
        status = "WARN >5.5GB" if p.exceeds_6gb_warning else "OK"
        lines.append(
            f"| `{p.name}` | {p.param_count/1e6:.2f}M | {p.estimated_gflops:.2f} | "
            f"{p.weights_mb:.0f} MB | {p.gradients_mb:.0f} MB | {p.optimizer_states_mb:.0f} MB | "
            f"{p.activations_no_ckpt_mb:.1f} MB | {p.activations_with_ckpt_mb:.1f} MB | "
            f"{p.total_vram_no_ckpt_gb:.2f} GB | {p.total_vram_with_ckpt_gb:.2f} GB | {status} |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Profile YunMoDiT configs for params, FLOPs, and VRAM.")
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=[Path("configs/tiny.yaml"), Path("configs/small.yaml"), Path("configs/base.yaml")],
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--latent-shape", nargs=4, type=int, default=[16, 5, 16, 16], metavar=("C", "T", "H", "W"))
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    latent_shape = tuple(int(v) for v in args.latent_shape)
    profiles = [
        profile_model(load_config(path), batch_size=args.batch_size, latent_shape=latent_shape)  # type: ignore[arg-type]
        for path in args.configs
    ]
    print(format_profile_table(profiles))

