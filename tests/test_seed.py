"""Tests for yunmo.utils.seed."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from yunmo.utils.seed import seed_everything


def test_seed_everything_reproducible() -> None:
    """Verify repeated calls with the same seed produce identical RNG draws."""
    seed_everything(123)
    py_a = random.random()
    np_a = float(np.random.rand())
    th_a = float(torch.rand(1).item())

    seed_everything(123)
    py_b = random.random()
    np_b = float(np.random.rand())
    th_b = float(torch.rand(1).item())

    assert py_a == py_b
    assert np_a == np_b
    assert th_a == th_b


@pytest.mark.parametrize("bad_seed", [-1, True, "42", 3.14])
def test_seed_everything_rejects_invalid_seed(bad_seed: object) -> None:
    """Verify invalid seeds raise ValueError."""
    with pytest.raises(ValueError, match="non-negative integer"):
        seed_everything(bad_seed)  # type: ignore[arg-type]

