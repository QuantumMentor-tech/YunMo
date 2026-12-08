"""Rectified flow / flow-matching objective and minimal Euler solver for YunMo.

Convention:
- ``t in [0, 1]`` where ``t = 0`` is clean data ``x0`` and ``t = 1`` is Gaussian noise.
- Linear interpolation: ``x_t = (1 - t) * x0 + t * noise``.
- Target velocity: ``v = noise - x0``.
- Training objective: ``MSE(v_pred, v)``.
- Sampling integrates backward from ``t = 1`` (noise) to ``t = 0`` (data):
  ``x_{t - dt} = x_t - dt * v_pred(x_t, t)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_logit_normal_timesteps(
    batch_size: int,
    mean: float = 0.0,
    std: float = 1.0,
    shift: float = 1.0,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample timesteps ``t in (0, 1)`` from a logit-normal distribution with optional shift."""
    u = torch.randn((batch_size,), device=device, dtype=torch.float32, generator=generator)
    u = u * std + mean
    t = torch.sigmoid(u)
    if shift != 1.0:
        t = (shift * t) / (1.0 + (shift - 1.0) * t)
    return t.clamp(1e-5, 1.0 - 1e-5)


def flow_matching_loss(
    model: nn.Module,
    x0: torch.Tensor,
    text_emb: torch.Tensor,
    text_mask: torch.Tensor | None = None,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    shift: float = 1.0,
    noise: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute rectified flow MSE loss between predicted and target velocity."""
    b = x0.shape[0]
    if noise is None:
        noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    if t is None:
        t = sample_logit_normal_timesteps(
            b, mean=logit_mean, std=logit_std, shift=shift, device=x0.device, generator=generator
        )

    t_view = t.view(b, 1, 1, 1, 1).to(dtype=x0.dtype)
    x_t = (1.0 - t_view) * x0 + t_view * noise
    target_v = noise - x0
    pred_v = model(x_t, t, text_emb, text_mask)
    loss = F.mse_loss(pred_v.float(), target_v.float())
    return loss, {"t_mean": float(t.mean().item())}


@torch.no_grad()
def euler_solve_minimal(
    model: nn.Module,
    shape: tuple[int, ...],
    text_emb: torch.Tensor,
    text_mask: torch.Tensor | None = None,
    steps: int = 25,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Minimal Euler ODE solver from ``t=1.0`` (noise) to ``t=0.0`` (clean latent)."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    x = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    dt = 1.0 / float(steps)
    b = shape[0]
    for i in range(steps):
        t_val = 1.0 - (i * dt)
        t = torch.full((b,), t_val, device=device, dtype=torch.float32)
        v = model(x, t, text_emb, text_mask)
        x = x - dt * v
    return x

