"""Phase 6 flow-matching ODE sampler (Euler & Heun) with Classifier-Free Guidance."""

from __future__ import annotations

import time
from typing import Callable

import torch
import torch.nn as nn

from yunmo.utils.logging import get_logger

logger = get_logger("sample.sampler")


def build_timestep_schedule(steps: int, shift: float = 1.0, device: torch.device | str = "cpu") -> torch.Tensor:
    """Build a decreasing timestep schedule from ``t=1.0`` (noise) to ``t=0.0`` (data).

    Returns a 1D tensor of length ``steps + 1`` with optional resolution-dependent shift.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    t = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    if shift != 1.0:
        t = (shift * t) / (1.0 + (shift - 1.0) * t)
        t[0] = 1.0
        t[-1] = 0.0
    return t


def _predict_velocity(
    model: nn.Module,
    x: torch.Tensor,
    t_scalar: float,
    cond_emb: torch.Tensor,
    cond_mask: torch.Tensor | None,
    uncond_emb: torch.Tensor | None,
    uncond_mask: torch.Tensor | None,
    cfg_scale: float,
    guidance_interval: tuple[float, float],
    batched_cfg: bool,
) -> torch.Tensor:
    b = x.shape[0]
    t = torch.full((b,), t_scalar, device=x.device, dtype=torch.float32)

    low_t, high_t = guidance_interval
    use_cfg = (
        uncond_emb is not None
        and abs(cfg_scale - 1.0) > 1e-6
        and (low_t <= t_scalar <= high_t)
    )
    if not use_cfg:
        return model(x, t, cond_emb, cond_mask)

    if batched_cfg:
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t, t], dim=0)
        emb_in = torch.cat([uncond_emb, cond_emb], dim=0)
        mask_in = (
            torch.cat([uncond_mask, cond_mask], dim=0)
            if (uncond_mask is not None and cond_mask is not None)
            else None
        )
        v_all = model(x_in, t_in, emb_in, mask_in)
        v_uncond, v_cond = v_all.chunk(2, dim=0)
    else:
        v_cond = model(x, t, cond_emb, cond_mask)
        v_uncond = model(x, t, uncond_emb, uncond_mask)

    return v_uncond + cfg_scale * (v_cond - v_uncond)


@torch.no_grad()
def sample_latents(
    model: nn.Module,
    shape: tuple[int, ...],
    cond_emb: torch.Tensor,
    cond_mask: torch.Tensor | None = None,
    uncond_emb: torch.Tensor | None = None,
    uncond_mask: torch.Tensor | None = None,
    steps: int = 30,
    cfg_scale: float = 5.0,
    solver: str = "euler",
    shift: float = 1.0,
    guidance_interval: tuple[float, float] = (0.0, 1.0),
    batched_cfg: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Integrate the rectified flow ODE from ``t=1.0`` to ``t=0.0`` using Euler or Heun."""
    solver_name = solver.lower()
    if solver_name not in ("euler", "heun"):
        raise ValueError(f"Unsupported solver '{solver}'. Expected 'euler' or 'heun'.")

    schedule = build_timestep_schedule(steps=steps, shift=shift, device=device)
    x = torch.randn(shape, device=device, dtype=dtype, generator=generator)

    t_start = time.perf_counter()
    for i in range(steps):
        step_t0 = time.perf_counter()
        t_cur = float(schedule[i].item())
        t_next = float(schedule[i + 1].item())
        dt = t_cur - t_next  # positive step size since t decreases from 1 -> 0

        v1 = _predict_velocity(
            model, x, t_cur, cond_emb, cond_mask, uncond_emb, uncond_mask, cfg_scale, guidance_interval, batched_cfg
        )
        if solver_name == "heun" and i < steps - 1:
            x_euler = x - dt * v1
            v2 = _predict_velocity(
                model, x_euler, t_next, cond_emb, cond_mask, uncond_emb, uncond_mask, cfg_scale, guidance_interval, batched_cfg
            )
            x = x - dt * 0.5 * (v1 + v2)
        else:
            x = x - dt * v1

        step_dt = time.perf_counter() - step_t0
        if progress_callback is not None:
            progress_callback(i + 1, steps, step_dt)

    total_time = time.perf_counter() - t_start
    timing = {
        "total_sec": total_time,
        "sec_per_step": total_time / float(steps),
    }
    return x, timing

