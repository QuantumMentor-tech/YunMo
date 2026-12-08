"""Tests for Phase 8 Gradio demo UI and checkpoint scanning."""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import yaml

from scripts.overfit_test import _create_synthetic_overfit_cache
from tests.test_phase3_cache import _StubTextModel, _StubTokenizer, _StubVideoVAE
from yunmo.app.demo import create_demo, load_gallery_videos, scan_checkpoints
from yunmo.data.dataset import CachedLatentDataset
from yunmo.models.text_encoder import TextEncoderWrapper
from yunmo.models.vae import VideoVAEWrapper
from yunmo.train.train import train


def test_demo_launches_and_generates_with_overfit_ckpt(tmp_path: Path) -> None:
    """Verify Gradio demo builds, scans checkpoints, generates video + sidecar JSON on CPU."""
    index_path = _create_synthetic_overfit_cache(tmp_path / "cache", num_clips=1)
    cfg = yaml.safe_load(Path("configs/tiny.yaml").read_text(encoding="utf-8"))
    cfg["experiment"]["checkpoint_dir"] = str(tmp_path / "ckpts")
    cfg["experiment"]["output_dir"] = str(tmp_path / "out")
    cfg["experiment"]["log_dir"] = str(tmp_path / "logs")
    cfg["training"]["steps"] = 10
    cfg["training"]["save_every"] = 10
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    ds = CachedLatentDataset(index_path, caption_dropout=0.0, seed=42)
    train_res = train(cfg_path, dataset_override=ds)
    ckpt_path = train_res["last_checkpoint"]
    assert ckpt_path in scan_checkpoints([tmp_path / "ckpts"])

    vae_w = VideoVAEWrapper(_StubVideoVAE(), device="cpu")
    txt_w = TextEncoderWrapper(_StubTextModel(hidden_dim=512), _StubTokenizer(), max_length=16, device="cpu")
    out_dir = tmp_path / "gallery"

    demo = create_demo(
        config_path=cfg_path,
        output_dir=out_dir,
        vae_override=vae_w,
        text_encoder_override=txt_w,
    )
    assert isinstance(demo, gr.Blocks)

    # Invoke the registered generate handler directly via Gradio's internal fn map
    gen_fn = next(
        d.fn for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "_on_generate"
    )
    mp4_str, dl_str, sidecar, gallery = gen_fn(
        "1girl, moonlight, anime",
        "blurry",
        "tags",
        4,
        3.0,
        42,
        9,
        "64x64",
        True,
        ckpt_path,
    )
    assert Path(mp4_str).exists()
    assert dl_str == mp4_str
    assert sidecar["seed"] == 42
    assert len(gallery) == 1
    assert len(load_gallery_videos(out_dir)) == 1
    assert Path(mp4_str).with_suffix(".json").exists()
    assert json.loads(Path(mp4_str).with_suffix(".json").read_text(encoding="utf-8"))["seed"] == 42
