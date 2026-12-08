"""Tests for Phase 6 ODE sampler, CFG equivalence, safety rails, and sidecar reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pytest
import torch
import yaml

from scripts.overfit_test import _create_synthetic_overfit_cache
from tests.test_phase3_cache import _StubTextModel, _StubTokenizer, _StubVideoVAE
from yunmo.data.dataset import CachedLatentDataset
from yunmo.models.dit import YunMoDiT
from yunmo.models.ema import EMAModel
from yunmo.models.text_encoder import TextEncoderWrapper
from yunmo.models.vae import VideoVAEWrapper
from yunmo.sample.generate import generate_videos, validate_video_params
from yunmo.sample.sampler import sample_latents
from yunmo.train.train import train


def _tiny_stub_model() -> YunMoDiT:
    m = YunMoDiT(hidden_size=64, depth=2, num_heads=4, text_dim=32)
    with torch.no_grad():
        m.final_layer.linear.weight.normal_(0.0, 0.05)
    return m.eval()


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_sampler_determinism_and_cfg_equivalence(solver: str) -> None:
    """Verify fixed-seed determinism, cfg=1.0 == cond-only, and batched == sequential CFG."""
    m = _tiny_stub_model()
    shape = (1, 16, 2, 8, 8)
    cond = torch.randn(1, 8, 32)
    uncond = torch.randn(1, 8, 32)
    mask = torch.ones(1, 8, dtype=torch.long)

    z1, _ = sample_latents(m, shape, cond, mask, uncond, mask, steps=4, cfg_scale=5.0, solver=solver, generator=torch.Generator().manual_seed(11))
    z2, _ = sample_latents(m, shape, cond, mask, uncond, mask, steps=4, cfg_scale=5.0, solver=solver, generator=torch.Generator().manual_seed(11))
    assert torch.allclose(z1, z2, atol=1e-6)

    # cfg_scale == 1.0 must match conditional-only (uncond=None)
    z_cfg1, _ = sample_latents(m, shape, cond, mask, uncond, mask, steps=4, cfg_scale=1.0, solver=solver, generator=torch.Generator().manual_seed(11))
    z_cond, _ = sample_latents(m, shape, cond, mask, None, None, steps=4, cfg_scale=5.0, solver=solver, generator=torch.Generator().manual_seed(11))
    assert torch.allclose(z_cfg1, z_cond, atol=1e-6)

    # Batched CFG vs sequential CFG
    z_seq, _ = sample_latents(m, shape, cond, mask, uncond, mask, steps=4, cfg_scale=5.0, solver=solver, batched_cfg=False, generator=torch.Generator().manual_seed(11))
    assert torch.allclose(z1, z_seq, atol=1e-5)


def test_validate_video_params_safety_rails() -> None:
    """Verify valid 4k+1/divisible dims pass and invalid settings raise helpful errors."""
    assert validate_video_params(9, 64, 64) == (3, 8, 8)
    with pytest.raises(ValueError, match="4k\\+1"):
        validate_video_params(8, 64, 64)
    with pytest.raises(ValueError, match="divisible"):
        validate_video_params(9, 70, 64)


def test_generate_cli_sidecar_roundtrip_and_overfit_convergence(tmp_path: Path) -> None:
    """Verify overfit checkpoint generation, frame counts, and sidecar JSON exact round-trip."""
    # 1. Quick overfit on 1 synthetic clip
    index_path = _create_synthetic_overfit_cache(tmp_path / "cache", num_clips=1)
    cfg = yaml.safe_load(Path("configs/tiny.yaml").read_text(encoding="utf-8"))
    cfg["experiment"]["output_dir"] = str(tmp_path / "out")
    cfg["experiment"]["log_dir"] = str(tmp_path / "logs")
    cfg["experiment"]["checkpoint_dir"] = str(tmp_path / "ckpts")
    cfg["data"]["num_frames"] = 9
    cfg["data"]["height"] = 64
    cfg["data"]["width"] = 64
    cfg["training"]["steps"] = 20
    cfg["training"]["save_every"] = 20
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    ds = CachedLatentDataset(index_path, caption_dropout=0.0, seed=42)
    train_res = train(cfg_path, dataset_override=ds)
    ckpt_path = Path(train_res["last_checkpoint"])

    vae_w = VideoVAEWrapper(_StubVideoVAE(), device="cpu")
    txt_w = TextEncoderWrapper(_StubTextModel(hidden_dim=512), _StubTokenizer(), max_length=16, device="cpu")

    out_a = tmp_path / "gen_a"
    paths_a = generate_videos(
        config_path=cfg_path,
        prompt="anime girl under moonlight",
        checkpoint=ckpt_path,
        steps=5,
        cfg_scale=3.0,
        seed=77,
        frames=9,
        height=64,
        width=64,
        out_dir=out_a,
        save_gif=True,
        vae_override=vae_w,
        text_encoder_override=txt_w,
    )
    assert len(paths_a) == 1
    mp4_a = paths_a[0]
    sidecar_path = mp4_a.with_suffix(".json")
    assert mp4_a.exists() and mp4_a.with_suffix(".gif").exists() and sidecar_path.exists()

    with av.open(str(mp4_a)) as container:
        decoded_frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert len(decoded_frames) == 9
    assert decoded_frames[0].shape == (64, 64, 3)

    # Round-trip reproduction from sidecar JSON
    sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
    out_b = tmp_path / "gen_b"
    paths_b = generate_videos(
        config_path=Path(sc["config_path"]),
        prompt=sc["prompt"],
        negative=sc["negative"],
        checkpoint=Path(sc["checkpoint_path"]),
        use_ema=sc["use_ema"],
        steps=sc["steps"],
        cfg_scale=sc["cfg"],
        solver=sc["solver"],
        seed=sc["seed"],
        frames=sc["frames"],
        height=sc["height"],
        width=sc["width"],
        fps=sc["fps"],
        out_dir=out_b,
        vae_override=vae_w,
        text_encoder_override=txt_w,
    )
    with av.open(str(paths_b[0])) as container:
        decoded_b = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert np.array_equal(np.stack(decoded_frames), np.stack(decoded_b))

