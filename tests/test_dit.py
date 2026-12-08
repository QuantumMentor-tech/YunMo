"""Tests for Phase 4 YunMoDiT architecture and model profiler."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from yunmo.models.dit import YunMoDiT
from yunmo.models.profile import profile_model
from yunmo.utils.config import load_config
from yunmo.utils.seed import seed_everything


@pytest.mark.parametrize("shape", [(1, 16, 2, 8, 8), (1, 16, 5, 16, 16), (2, 16, 3, 12, 10)])
def test_dit_variable_shapes_and_zero_init(shape: tuple[int, int, int, int, int]) -> None:
    """Verify output shape matches input latent shape and output is zero at init."""
    cfg = load_config(Path("configs/tiny.yaml"))
    model = YunMoDiT.from_config(cfg)
    x = torch.randn(shape)
    t = torch.rand(shape[0])
    text_emb = torch.randn(shape[0], 16, 512)
    text_mask = torch.ones(shape[0], 16, dtype=torch.long)

    out = model(x, t, text_emb, text_mask)
    assert out.shape == shape
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


@pytest.mark.parametrize("attn_mode,pos_mode", [("factorized", "rope_3d"), ("full", "rope_3d"), ("factorized", "learned")])
def test_dit_modes_and_determinism(attn_mode: str, pos_mode: str) -> None:
    """Verify factorized/full attention, rope_3d/learned pos embed, and fixed-seed determinism."""
    seed_everything(42)
    m1 = YunMoDiT(hidden_size=64, depth=2, num_heads=4, text_dim=32, attention_mode=attn_mode, pos_embed=pos_mode)
    seed_everything(42)
    m2 = YunMoDiT(hidden_size=64, depth=2, num_heads=4, text_dim=32, attention_mode=attn_mode, pos_embed=pos_mode)

    x = torch.randn(1, 16, 3, 8, 8)
    t = torch.tensor([0.5])
    txt = torch.randn(1, 10, 32)
    mask = torch.ones(1, 10, dtype=torch.long)

    # Perturb zero-init final layer slightly to verify non-trivial deterministic output
    with torch.no_grad():
        m1.final_layer.linear.weight.normal_(0.0, 0.02)
        m2.final_layer.linear.weight.copy_(m1.final_layer.linear.weight)

    out1 = m1(x, t, txt, mask)
    out2 = m2(x, t, txt, mask)
    assert out1.shape == x.shape
    assert torch.allclose(out1, out2, atol=1e-6)


def test_dit_gradient_flow_and_cross_attention_sensitivity() -> None:
    """Verify gradients are non-NaN, flow to all params after step 1, and text changes output."""
    seed_everything(7)
    cfg = load_config(Path("configs/tiny.yaml"))
    model = YunMoDiT.from_config(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randn(1, 16, 2, 8, 8)
    t = torch.tensor([0.3])
    txt_a = torch.randn(1, 12, 512)
    txt_b = torch.randn(1, 12, 512)
    mask = torch.ones(1, 12, dtype=torch.long)
    target = torch.randn_like(x)

    # Step 1 updates zero-initialized final layer and adaLN gates; step 2 checks full gradient flow.
    for _ in range(2):
        opt.zero_grad()
        out = model(x, t, txt_a, mask)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        opt.step()

    # Check non-NaN gradients on all parameters after step 2
    opt.zero_grad()
    out_a = model(x, t, txt_a, mask)
    ((out_a - target) ** 2).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert not torch.isnan(p.grad).any(), f"NaN gradient in {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient in {name}"

    with torch.no_grad():
        out_a_eval = model(x, t, txt_a, mask)
        out_b_eval = model(x, t, txt_b, mask)
        assert not torch.allclose(out_a_eval, out_b_eval, atol=1e-5)


def test_dit_gradient_checkpointing_identical_output() -> None:
    """Verify gradient checkpointing on/off produces identical forward outputs."""
    seed_everything(99)
    m_off = YunMoDiT(hidden_size=64, depth=2, num_heads=4, text_dim=32, gradient_checkpointing=False)
    seed_everything(99)
    m_on = YunMoDiT(hidden_size=64, depth=2, num_heads=4, text_dim=32, gradient_checkpointing=True)

    with torch.no_grad():
        m_off.final_layer.linear.weight.normal_(0.0, 0.05)
        m_on.final_layer.linear.weight.copy_(m_off.final_layer.linear.weight)

    x = torch.randn(1, 16, 2, 8, 8)
    t = torch.tensor([0.5])
    txt = torch.randn(1, 8, 32)
    mask = torch.ones(1, 8, dtype=torch.long)

    m_off.train()
    m_on.train()
    assert torch.allclose(m_off(x, t, txt, mask), m_on(x, t, txt, mask), atol=1e-6)


def test_config_param_ranges_and_profiler() -> None:
    """Verify tiny (10-30M), small (50-80M), base (100-150M) param counts and VRAM warning."""
    p_tiny = profile_model(load_config(Path("configs/tiny.yaml")))
    p_small = profile_model(load_config(Path("configs/small.yaml")))
    p_base = profile_model(load_config(Path("configs/base.yaml")))

    assert 10e6 <= p_tiny.param_count <= 30e6
    assert 50e6 <= p_small.param_count <= 80e6
    assert 100e6 <= p_base.param_count <= 150e6
    assert p_tiny.estimated_gflops > 0

    # Large batch + resolution should trigger 5.5 GB warning
    p_heavy = profile_model(
        load_config(Path("configs/base.yaml")),
        batch_size=32,
        latent_shape=(16, 9, 32, 32),
        precision="fp32",
    )
    assert p_heavy.exceeds_6gb_warning is True

