"""Tests for Phase 7 evaluation metrics, periodic callback, and report generator."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from scripts.eval_report import generate_eval_report
from scripts.overfit_test import _create_synthetic_overfit_cache
from tests.test_phase3_cache import _StubTextModel, _StubTokenizer, _StubVideoVAE
from yunmo.data.dataset import CachedLatentDataset
from yunmo.eval.metrics import (
    compute_color_palette_drift,
    compute_line_stability,
    compute_memorization_score,
    compute_motion_profile,
    compute_temporal_consistency,
)
from yunmo.models.text_encoder import TextEncoderWrapper
from yunmo.models.vae import VideoVAEWrapper
from yunmo.train.eval import PeriodicEvalCallback
from yunmo.train.train import train
from yunmo.utils.config import load_config


def test_metrics_on_synthetic_cases() -> None:
    """Verify flicker, color drift, static clip, line stability, and memorization metrics."""
    # Static clip with thin lines
    base = np.full((64, 64, 3), 180, dtype=np.uint8)
    cv2.rectangle(base, (16, 16), (48, 48), (20, 20, 20), 2)
    static_clip = np.repeat(base[None, ...], 8, axis=0)

    tc_static = compute_temporal_consistency(static_clip)
    assert tc_static["flicker_flag"] is False
    assert compute_line_stability(static_clip) == 1.0
    assert compute_motion_profile(static_clip)["held_pose_ratio"] == 1.0

    # Flicker added
    flicker_clip = np.stack(
        [np.full((64, 64, 3), 240 if i % 2 == 0 else 15, dtype=np.uint8) for i in range(8)],
        axis=0,
    )
    tc_flicker = compute_temporal_consistency(flicker_clip, flicker_threshold=25.0)
    assert tc_flicker["flicker_score"] > 25.0
    assert tc_flicker["flicker_flag"] is True

    # Color drift added
    drift_clip = np.stack(
        [np.full((64, 64, 3), (min(255, i * 35), 120, max(0, 255 - i * 35)), dtype=np.uint8) for i in range(8)],
        axis=0,
    )
    drift = compute_color_palette_drift(drift_clip)
    drift_static = compute_color_palette_drift(static_clip)
    assert drift["lab_mean_var"] > drift_static["lab_mean_var"] + 10.0
    assert drift["lab_hist_dist"] > drift_static["lab_hist_dist"]

    # Memorization check
    train_lat = [torch.zeros((16, 3, 8, 8)), torch.ones((16, 3, 8, 8))]
    mem_copy = compute_memorization_score([torch.zeros((16, 3, 8, 8))], train_lat, mse_threshold=0.05)
    mem_far = compute_memorization_score([torch.full((16, 3, 8, 8), 5.0)], train_lat, mse_threshold=0.05)
    assert mem_copy["near_copy_fraction"] == 1.0
    assert mem_far["near_copy_fraction"] == 0.0


def test_eval_report_no_checkpoints_and_full_pipeline(tmp_path: Path) -> None:
    """Verify no-checkpoint graceful report, training eval callback, CSV merge, and determinism."""
    data_cfg = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
    data_cfg["paths"]["reports_dir"] = str(tmp_path / "reports")
    data_cfg["paths"]["cache_index_path"] = str(tmp_path / "cache" / "index.json")
    data_cfg_path = tmp_path / "data.yaml"
    data_cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")

    model_cfg = yaml.safe_load(Path("configs/tiny.yaml").read_text(encoding="utf-8"))
    model_cfg["experiment"]["checkpoint_dir"] = str(tmp_path / "ckpts")
    model_cfg["experiment"]["output_dir"] = str(tmp_path / "out")
    model_cfg["experiment"]["log_dir"] = str(tmp_path / "logs")
    model_cfg["data"]["data_config"] = str(data_cfg_path)
    model_cfg["model"]["hidden_size"] = 64
    model_cfg["model"]["depth"] = 2
    model_cfg["model"]["num_heads"] = 4
    model_cfg["training"]["steps"] = 2
    model_cfg["training"]["save_every"] = 2
    model_cfg["training"]["eval_every"] = 2
    model_cfg_path = tmp_path / "tiny.yaml"
    model_cfg_path.write_text(yaml.safe_dump(model_cfg), encoding="utf-8")

    eval_cfg = yaml.safe_load(Path("configs/eval.yaml").read_text(encoding="utf-8"))
    eval_cfg["eval_dir"] = str(tmp_path / "eval")
    eval_cfg["human_review_csv"] = str(tmp_path / "reports" / "human_review.csv")
    eval_cfg["sampling"]["steps"] = 2
    eval_cfg_path = tmp_path / "eval.yaml"
    eval_cfg_path.write_text(yaml.safe_dump(eval_cfg), encoding="utf-8")

    # 1. Report with NO checkpoints present
    rep_empty = generate_eval_report(model_cfg_path, eval_cfg_path, max_prompts=2)
    text_empty = rep_empty.read_text(encoding="utf-8")
    assert "No Checkpoints Found" in text_empty
    assert "Human visual review decides" in text_empty
    assert Path(eval_cfg["human_review_csv"]).exists()

    # 2. Train with PeriodicEvalCallback
    index_path = _create_synthetic_overfit_cache(tmp_path / "cache", num_clips=1)
    ds = CachedLatentDataset(index_path, caption_dropout=0.0, seed=42)
    vae_w = VideoVAEWrapper(_StubVideoVAE(), device="cpu")
    txt_w = TextEncoderWrapper(_StubTextModel(hidden_dim=512), _StubTokenizer(), max_length=16, device="cpu")
    cb = PeriodicEvalCallback(
        model_cfg=load_config(model_cfg_path),
        eval_cfg=eval_cfg,
        vae=vae_w,
        text_enc=txt_w,
        out_dir=tmp_path / "eval",
        device=torch.device("cpu"),
        max_prompts=2,
    )
    train(model_cfg_path, dataset_override=ds, eval_callback=cb)
    assert (tmp_path / "eval" / "step_0000002" / "contact_sheet.png").exists()

    # 3. Fill one human review score and verify report + HTML output
    with Path(eval_cfg["human_review_csv"]).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt_id", "category", "step", "character_consistency", "motion", "line_quality", "notes"])
        w.writeheader()
        w.writerow({"prompt_id": "face_01", "category": "close_up_face", "step": 2, "character_consistency": "4", "motion": "3", "line_quality": "5", "notes": "clean"})

    rep_full = generate_eval_report(
        model_cfg_path,
        eval_cfg_path,
        max_prompts=2,
        emit_html=True,
        vae_override=vae_w,
        text_encoder_override=txt_w,
    )
    assert (tmp_path / "reports" / "eval_report.html").exists()
    content = rep_full.read_text(encoding="utf-8")
    assert "Checkpoint Summary" in content
    assert "Memorization Check" in content
    assert "| `face_01` | 2 | 4 | 3 | 5 | clean |" in content

