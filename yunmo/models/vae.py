"""Frozen video VAE wrapper with tiling, slicing, chunking, and 4k+1 handling."""

from __future__ import annotations

from typing import Any

import torch
from diffusers.models import AutoencoderKLCogVideoX

from yunmo.utils.logging import get_logger

logger = get_logger("models.vae")


class VideoVAEWrapper:
    """Wrapper around a frozen diffusers 3D video VAE (CogVideoX by default)."""

    def __init__(
        self,
        vae: Any,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        tiling: bool = True,
        slicing: bool = True,
        pad_temporal_to_4k_plus_1: bool = True,
    ) -> None:
        self.vae = vae.to(device=device, dtype=dtype).eval()
        for param in self.vae.parameters():
            param.requires_grad_(False)

        self.device = torch.device(device)
        self.dtype = dtype
        self.pad_temporal_to_4k_plus_1 = pad_temporal_to_4k_plus_1

        if tiling and hasattr(self.vae, "enable_tiling"):
            self.vae.enable_tiling()
        if slicing and hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()

        cfg = getattr(self.vae, "config", None)
        self.scaling_factor = float(getattr(cfg, "scaling_factor", 1.0) or 1.0)
        shift_raw = getattr(cfg, "shift_factor", None)
        self.shift_factor = float(shift_raw) if shift_raw is not None else 0.0
        self.latent_channels = int(getattr(cfg, "latent_channels", 16))

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model: str = "THUDM/CogVideoX-2b",
        subfolder: str = "vae",
        device: str = "cpu",
        precision: str = "fp32",
        tiling: bool = True,
        slicing: bool = True,
        pad_temporal_to_4k_plus_1: bool = True,
    ) -> VideoVAEWrapper:
        """Load pretrained AutoencoderKLCogVideoX from Hugging Face Hub or local path."""
        dtype = torch.float32 if device == "cpu" or precision == "fp32" else torch.float16
        logger.info("Loading video VAE '%s' (subfolder=%s, device=%s, dtype=%s)...", pretrained_model, subfolder, device, dtype)
        vae = AutoencoderKLCogVideoX.from_pretrained(pretrained_model, subfolder=subfolder, torch_dtype=dtype)
        return cls(
            vae=vae,
            device=device,
            dtype=dtype,
            tiling=tiling,
            slicing=slicing,
            pad_temporal_to_4k_plus_1=pad_temporal_to_4k_plus_1,
        )

    @staticmethod
    def _pad_to_4k_plus_1(video: torch.Tensor) -> torch.Tensor:
        t = video.shape[2]
        rem = (t - 1) % 4
        if rem == 0:
            return video
        pad_len = 4 - rem
        last_frame = video[:, :, -1:, :, :].expand(-1, -1, pad_len, -1, -1)
        return torch.cat([video, last_frame], dim=2)

    @torch.no_grad()
    def encode(self, video: torch.Tensor, chunk_size: int = 1, deterministic: bool = True) -> torch.Tensor:
        """Encode video tensor ``(B, C, T, H, W)`` in ``[-1, 1]`` into normalized latents."""
        if video.ndim != 5:
            raise ValueError(f"Expected 5D video tensor (B, C, T, H, W), got shape {tuple(video.shape)}")

        if self.pad_temporal_to_4k_plus_1 and (video.shape[2] - 1) % 4 != 0:
            video = self._pad_to_4k_plus_1(video)

        latents_chunks: list[torch.Tensor] = []
        for start in range(0, video.shape[0], max(1, chunk_size)):
            chunk = video[start : start + chunk_size].to(device=self.device, dtype=self.dtype)
            posterior = self.vae.encode(chunk).latent_dist
            z = posterior.mode() if deterministic else posterior.sample()
            z = (z - self.shift_factor) * self.scaling_factor
            latents_chunks.append(z)

        return torch.cat(latents_chunks, dim=0)

    @torch.no_grad()
    def decode(
        self,
        latent: torch.Tensor,
        chunk_size: int = 1,
        target_frames: int | None = None,
    ) -> torch.Tensor:
        """Decode normalized latent ``(B, C_lat, T_lat, H_lat, W_lat)`` back to ``[-1, 1]`` video."""
        if latent.ndim != 5:
            raise ValueError(f"Expected 5D latent tensor (B, C, T, H, W), got shape {tuple(latent.shape)}")

        video_chunks: list[torch.Tensor] = []
        for start in range(0, latent.shape[0], max(1, chunk_size)):
            chunk = latent[start : start + chunk_size].to(device=self.device, dtype=self.dtype)
            z = (chunk / self.scaling_factor) + self.shift_factor
            rec = self.vae.decode(z).sample
            video_chunks.append(rec)

        video = torch.cat(video_chunks, dim=0)
        if target_frames is not None and video.shape[2] > target_frames:
            video = video[:, :, :target_frames, :, :]
        return video.clamp(-1.0, 1.0)

