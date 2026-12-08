"""Exponential Moving Average (EMA) weights wrapper."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class EMAModel:
    """Maintains an exponential moving average of trainable model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self._backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow weights using ``shadow = decay * shadow + (1 - decay) * param``."""
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            p_fp32 = param.detach().float()
            self.shadow[name].mul_(self.decay).add_(p_fp32, alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        """Copy EMA weights into ``model`` while backing up current weights."""
        self._backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        """Restore original weights backed up by ``apply_to``."""
        for name, param in model.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name])
        self._backup = {}

    def state_dict(self) -> dict[str, Any]:
        """Return serializable EMA state dictionary."""
        return {"decay": self.decay, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load EMA state dictionary."""
        self.decay = float(state["decay"])
        for k, v in state["shadow"].items():
            if k in self.shadow:
                self.shadow[k] = v.detach().clone().to(device=self.shadow[k].device, dtype=torch.float32)
            else:
                self.shadow[k] = v.detach().clone().float()

