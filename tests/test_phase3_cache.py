"""Tests for Phase 3 VAE wrapper, text encoder wrapper, latent caching, and VAE check."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import yaml

from scripts.vae_check import run_vae_check
from yunmo.data.build_dataset import encode_mp4, save_metadata
from yunmo.data.cache_latents import cache_dataset
from yunmo.models.text_encoder import TextEncoderWrapper
from yunmo.models.vae import VideoVAEWrapper


class _StubPosterior:
    def __init__(self, z: torch.Tensor) -> None:
        self._z = z

    def mode(self) -> torch.Tensor:
        return self._z

    def sample(self) -> torch.Tensor:
        return self._z


class _StubVideoVAE(nn.Module):
    def __init__(self, scaling_factor: float = 1.25, shift_factor: float = 0.1) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(
            scaling_factor=scaling_factor,
            shift_factor=shift_factor,
            latent_channels=16,
        )
        self.tiling_enabled = False
        self.slicing_enabled = False

    def enable_tiling(self) -> None:
        self.tiling_enabled = True

    def enable_slicing(self) -> None:
        self.slicing_enabled = True

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        # Downsample spatially by 8 and temporally by 4 (4k+1 -> k+1)
        b, _, t, h, w = x.shape
        t_lat = (t - 1) // 4 + 1
        # Store spatial/channel projection so decode can reconstruct cleanly
        pooled = torch.nn.functional.avg_pool3d(x, kernel_size=(1, 8, 8))
        pooled = pooled[:, :, ::4, :, :]
        z = pooled.repeat(1, 6, 1, 1, 1)[:, :16, :t_lat, : h // 8, : w // 8]
        return SimpleNamespace(latent_dist=_StubPosterior(z))

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        b, _, t_lat, h_lat, w_lat = z.shape
        t_out = (t_lat - 1) * 4 + 1
        rgb = z[:, :3, :, :, :]
        up = torch.nn.functional.interpolate(rgb, size=(t_out, h_lat * 8, w_lat * 8), mode="trilinear", align_corners=False)
        return SimpleNamespace(sample=up)


class _StubTokenizer:
    def __call__(self, texts: list[str], padding: str, truncation: bool, max_length: int, return_tensors: str) -> dict[str, torch.Tensor]:
        b = len(texts)
        ids = torch.ones((b, max_length), dtype=torch.long)
        mask = torch.zeros((b, max_length), dtype=torch.long)
        for i, t in enumerate(texts):
            n = max(1, min(max_length, len(t.split()) + 1))
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _StubTextModel(nn.Module):
    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(1, hidden_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        emb = self.proj(input_ids.unsqueeze(-1).float())
        return SimpleNamespace(last_hidden_state=emb)


def test_vae_wrapper_shapes_and_normalization() -> None:
    """Verify 4k+1 padding, decode trimming, tiling/slicing flags, and scale/shift math."""
    stub = _StubVideoVAE(scaling_factor=2.0, shift_factor=0.5)
    wrapper = VideoVAEWrapper(stub, device="cpu", dtype=torch.float32, tiling=True, slicing=True)
    assert stub.tiling_enabled and stub.slicing_enabled

    video = torch.zeros((2, 3, 8, 64, 64), dtype=torch.float32)  # 8 frames -> padded to 9
    latent = wrapper.encode(video, chunk_size=1, deterministic=True)
    assert latent.shape == (2, 16, 3, 8, 8)
    # Since stub.encode(0) == 0, normalized latent == (0 - 0.5) * 2.0 == -1.0
    assert torch.allclose(latent, torch.full_like(latent, -1.0))

    rec = wrapper.decode(latent, chunk_size=1, target_frames=8)
    assert rec.shape == (2, 3, 8, 64, 64)
    assert torch.allclose(rec, torch.zeros_like(rec), atol=1e-5)


def test_text_encoder_and_null_embedding() -> None:
    """Verify text encoder wrapper returns embeddings + mask and valid null embedding."""
    enc = TextEncoderWrapper(_StubTextModel(hidden_dim=32), _StubTokenizer(), max_length=16, device="cpu")
    emb, mask = enc.encode(["anime girl with sword", "月光下的竹林"])
    assert emb.shape == (2, 16, 32)
    assert mask.shape == (2, 16)

    null_emb, null_mask = enc.encode_null(batch_size=1)
    assert null_emb.shape == (1, 16, 32)
    assert null_mask.shape == (1, 16)


def test_cache_latents_resume_and_vae_check(tmp_path: Path) -> None:
    """Verify fp16 caching, index.json, resume skipping, and VAE check decision gate."""
    clips_dir = tmp_path / "clips"
    latents_dir = tmp_path / "cache" / "latents"
    reports_dir = tmp_path / "reports"
    meta_path = tmp_path / "metadata" / "metadata.jsonl"
    index_path = tmp_path / "cache" / "index.json"

    # Create 2 kept captioned clips
    records = []
    for i in range(2):
        cid = f"clip_{i}"
        frames = np.full((8, 64, 64, 3), 120 + i * 30, dtype=np.uint8)
        encode_mp4(frames, clips_dir / f"{cid}.mp4", fps=8)
        records.append(
            {
                "id": cid,
                "status": "kept",
                "caption_status": "ok",
                "caption_en": "An anime character in flat colors.",
                "caption_zh": "平涂风格的动漫角色。",
                "tags": ["1girl", "anime"],
            }
        )
    save_metadata(records, meta_path)

    data_cfg = {
        "paths": {
            "raw_videos_dir": str(tmp_path / "raw"),
            "clips_dir": str(clips_dir),
            "metadata_path": str(meta_path),
            "latents_dir": str(latents_dir),
            "cache_index_path": str(index_path),
            "reports_dir": str(reports_dir),
        },
        "video": {"target_fps": 8, "clip_frames": 8, "stride_frames": 8, "width": 64, "height": 64},
        "vae_check": {"num_clips": 2, "min_psnr": 20.0, "min_ssim": 0.7, "min_edge_retention": 0.5, "max_lab_shift": 10.0},
    }
    data_cfg_path = tmp_path / "data.yaml"
    data_cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")

    model_cfg = yaml.safe_load(Path("configs/tiny.yaml").read_text(encoding="utf-8"))
    model_cfg["data"]["data_config"] = str(data_cfg_path)
    model_cfg_path = tmp_path / "tiny.yaml"
    model_cfg_path.write_text(yaml.safe_dump(model_cfg), encoding="utf-8")

    vae_w = VideoVAEWrapper(_StubVideoVAE(), device="cpu")
    txt_w = TextEncoderWrapper(_StubTextModel(hidden_dim=32), _StubTokenizer(), max_length=16, device="cpu")

    idx1 = cache_dataset(model_cfg_path, vae_override=vae_w, text_encoder_override=txt_w)
    assert idx1["count"] == 2
    assert Path(idx1["null_embedding"]).exists()
    assert index_path.exists()

    cached_item = torch.load(latents_dir / "clip_0.pt", map_location="cpu", weights_only=True)
    assert cached_item["latent"].dtype == torch.float16
    assert set(cached_item["variants"].keys()) == {"en", "zh", "tags"}

    # Resume run should succeed cleanly using existing .pt files
    idx2 = cache_dataset(model_cfg_path, vae_override=vae_w, text_encoder_override=txt_w)
    assert idx2["count"] == 2

    # VAE check PASS on constant-color clip
    passed, report_path = run_vae_check(model_cfg_path, num_clips=2, vae_override=vae_w)
    assert passed is True
    assert report_path.exists()
    assert (reports_dir / "vae_samples" / "clip_0_compare.mp4").exists()

    # Decision gate FAIL when threshold is impossible
    data_cfg["vae_check"]["min_psnr"] = 120.0
    data_cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    passed_fail, report_fail_path = run_vae_check(model_cfg_path, num_clips=1, vae_override=vae_w)
    assert passed_fail is False
    assert "Decision Gate Triggered" in report_fail_path.read_text(encoding="utf-8")

