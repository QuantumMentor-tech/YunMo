"""Tests for Phase 5 flow matching, EMA, dataset, checkpoint/resume, NaN guard, and overfit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from scripts.overfit_test import _create_synthetic_overfit_cache
from yunmo.data.dataset import CachedLatentDataset
from yunmo.models.ema import EMAModel
from yunmo.models.flow import flow_matching_loss, sample_logit_normal_timesteps
from yunmo.train.train import train


class _ZeroModel(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor, text_emb: torch.Tensor, text_mask: torch.Tensor | None = None) -> torch.Tensor:
        return torch.zeros_like(x)


def test_flow_matching_loss_known_tensor() -> None:
    """Verify exact rectified flow target v = noise - x0 and MSE loss on a known tensor."""
    x0 = torch.ones((1, 2, 1, 2, 2))
    noise = torch.full_like(x0, 3.0)
    t = torch.tensor([0.5])
    emb = torch.zeros((1, 4, 8))
    loss, _ = flow_matching_loss(_ZeroModel(), x0, emb, noise=noise, t=t)
    # v_target = 3 - 1 = 2; pred_v = 0 => MSE = 4.0
    assert torch.isclose(loss, torch.tensor(4.0), atol=1e-6)


def test_logit_normal_timestep_distribution_and_shift() -> None:
    """Verify logit-normal samples stay in (0, 1) and shift > 1 pushes mean higher."""
    gen = torch.Generator().manual_seed(42)
    t_base = sample_logit_normal_timesteps(5000, mean=0.0, std=1.0, shift=1.0, generator=gen)
    t_shift = sample_logit_normal_timesteps(5000, mean=0.0, std=1.0, shift=3.0, generator=gen)
    assert (t_base > 0.0).all() and (t_base < 1.0).all()
    assert abs(float(t_base.mean()) - 0.5) < 0.03
    assert float(t_shift.mean()) > float(t_base.mean()) + 0.1


def test_ema_update_math_and_apply_restore() -> None:
    """Verify exact EMA shadow update math and apply_to/restore round-trip."""
    m = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema = EMAModel(m, decay=0.9)
    with torch.no_grad():
        m.weight.fill_(2.0)
    ema.update(m)
    # shadow = 0.9 * 1.0 + 0.1 * 2.0 = 1.1
    assert torch.allclose(ema.shadow["weight"], torch.full_like(m.weight, 1.1), atol=1e-6)

    ema.apply_to(m)
    assert torch.allclose(m.weight, torch.full_like(m.weight, 1.1), atol=1e-6)
    ema.restore(m)
    assert torch.allclose(m.weight, torch.full_like(m.weight, 2.0), atol=1e-6)


def test_dataset_cfg_dropout_and_determinism(tmp_path: Path) -> None:
    """Verify dataset determinism with fixed seed and ~10% CFG null-embedding dropout."""
    index_path = _create_synthetic_overfit_cache(tmp_path / "cache", num_clips=2)
    ds1 = CachedLatentDataset(index_path, caption_dropout=0.1, seed=123)
    ds2 = CachedLatentDataset(index_path, caption_dropout=0.1, seed=123)

    draws_1 = [ds1[i % 2]["variant"] for i in range(20)]
    draws_2 = [ds2[i % 2]["variant"] for i in range(20)]
    assert draws_1 == draws_2

    ds_drop = CachedLatentDataset(index_path, caption_dropout=0.1, seed=7)
    null_count = sum(1 for i in range(300) if ds_drop[i % 2]["variant"] == "null")
    assert 0.04 <= (null_count / 300.0) <= 0.18


def _make_tiny_train_cfg(tmp_path: Path, index_path: Path, steps: int = 4, save_every: int = 2) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path("configs/tiny.yaml").read_text(encoding="utf-8"))
    cfg["experiment"]["output_dir"] = str(tmp_path / "out")
    cfg["experiment"]["log_dir"] = str(tmp_path / "logs")
    cfg["experiment"]["checkpoint_dir"] = str(tmp_path / "ckpts")
    cfg["model"]["hidden_size"] = 64
    cfg["model"]["depth"] = 2
    cfg["model"]["num_heads"] = 4
    cfg["training"]["steps"] = steps
    cfg["training"]["save_every"] = save_every
    cfg["training"]["log_every"] = 1
    cfg["training"]["warmup_steps"] = 1
    cfg["training"]["lr_schedule"] = "constant"
    cfg_path = tmp_path / "tiny_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_checkpoint_resume_equivalence(tmp_path: Path) -> None:
    """Verify training 2 steps + resuming to 4 matches uninterrupted 4-step run."""
    index_path = _create_synthetic_overfit_cache(tmp_path / "cache", num_clips=2)

    cfg_full = _make_tiny_train_cfg(tmp_path / "full", index_path, steps=4, save_every=4)
    ds_full = CachedLatentDataset(index_path, caption_dropout=0.1, seed=42)
    res_full = train(cfg_full, dataset_override=ds_full)

    cfg_res = _make_tiny_train_cfg(tmp_path / "res", index_path, steps=2, save_every=2)
    ds_res1 = CachedLatentDataset(index_path, caption_dropout=0.1, seed=42)
    res_part1 = train(cfg_res, dataset_override=ds_res1)

    ds_res2 = CachedLatentDataset(index_path, caption_dropout=0.1, seed=42)
    res_part2 = train(cfg_res, resume="latest", max_steps_override=4, dataset_override=ds_res2)

    assert res_part2["final_step"] == 4
    assert abs(res_full["final_loss"] - res_part2["final_loss"]) < 1e-5

    ckpt_a = torch.load(res_full["last_checkpoint"], map_location="cpu", weights_only=False)
    ckpt_b = torch.load(res_part2["last_checkpoint"], map_location="cpu", weights_only=False)
    for k in ckpt_a["model"]:
        assert torch.allclose(ckpt_a["model"][k], ckpt_b["model"][k], atol=1e-5)


def test_nan_guard_halts_training(tmp_path: Path) -> None:
    """Verify NaN/Inf in input latents triggers NaN guard and halts after max_consecutive_nan."""
    index_path = _create_synthetic_overfit_cache(tmp_path / "cache_nan", num_clips=1)
    idx_data = json.loads(index_path.read_text(encoding="utf-8"))
    pt_path = Path(idx_data["items"][0]["path"])
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    obj["latent"].fill_(float("nan"))
    torch.save(obj, pt_path)

    cfg_path = _make_tiny_train_cfg(tmp_path / "nan", index_path, steps=5, save_every=5)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["max_consecutive_nan"] = 2
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    ds = CachedLatentDataset(index_path, caption_dropout=0.0, seed=42)
    with pytest.raises(RuntimeError, match="consecutive NaN/Inf"):
        train(cfg_path, dataset_override=ds)

