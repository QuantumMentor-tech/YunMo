"""Tests for Phase 2 captioning, robustness, caching, resume, and review sheet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from scripts.review_captions import review_captions
from yunmo.data.build_dataset import encode_mp4, load_existing_metadata, save_metadata
from yunmo.data.caption import (
    BaseCaptioner,
    CaptionResult,
    DummyCaptioner,
    RateLimitError,
    load_prompt_config,
    postprocess_result,
    run_captioning,
)


def _valid_json_payload(has_text: bool = False) -> str:
    return json.dumps(
        {
            "caption_en": "A girl with long black hair in a white hanfu stands under moonlight in a quiet bamboo forest, static camera, clean anime line art.",
            "caption_zh": "一名留着黑色长发、身穿白色汉服的少女站在月光下的静谧竹林中，静止镜头，清晰的动漫线条画风。",
            "tags": ["1girl", "Long Black Hair", "1girl", "Hanfu", "Moonlight"],
            "camera": "static",
            "motion_level": "low",
            "num_characters": 1,
            "has_text": has_text,
            "quality": 5,
        }
    )


class _FlakyJSONCaptioner(BaseCaptioner):
    def __init__(self, prompt_cfg: dict[str, Any]) -> None:
        super().__init__(prompt_cfg, max_retries=2, retry_backoff_sec=0.01)
        self.calls = 0

    def _generate_raw(self, system_prompt: str, user_prompt: str, frames: list[Image.Image]) -> str:
        self.calls += 1
        if self.calls == 1:
            return "{not valid json"
        return _valid_json_payload(has_text=True)


class _RateLimitedCaptioner(BaseCaptioner):
    def __init__(self, prompt_cfg: dict[str, Any]) -> None:
        super().__init__(prompt_cfg, max_retries=3, retry_backoff_sec=0.01)
        self.calls = 0

    def _generate_raw(self, system_prompt: str, user_prompt: str, frames: list[Image.Image]) -> str:
        self.calls += 1
        if self.calls < 3:
            raise RateLimitError("HTTP 429 simulated")
        return _valid_json_payload(has_text=False)


class _CountingDummyCaptioner(DummyCaptioner):
    def __init__(self, prompt_cfg: dict[str, Any]) -> None:
        super().__init__(prompt_cfg)
        self.calls = 0

    def _generate_raw(self, system_prompt: str, user_prompt: str, frames: list[Image.Image]) -> str:
        self.calls += 1
        return super()._generate_raw(system_prompt, user_prompt, frames)


def _setup_caption_workspace(tmp_path: Path, n_clips: int = 2, backend: str = "dummy") -> Path:
    clips_dir = tmp_path / "clips"
    meta_path = tmp_path / "metadata" / "metadata.jsonl"
    captions_path = tmp_path / "metadata" / "captions.jsonl"
    cache_dir = tmp_path / "cache" / "captions"
    reports_dir = tmp_path / "reports"

    records = []
    for i in range(n_clips):
        clip_id = f"clip_{i:03d}"
        frames = np.full((8, 64, 64, 3), 100 + i * 20, dtype=np.uint8)
        encode_mp4(frames, clips_dir / f"{clip_id}.mp4", fps=8)
        records.append({"id": clip_id, "source_id": "src", "phash": f"abc{i:013d}", "status": "kept", "reject_reason": None})

    records.append({"id": "clip_rej", "source_id": "src", "phash": "deadbeef00000000", "status": "rejected", "reject_reason": "static_clip"})
    save_metadata(records, meta_path)

    cfg = {
        "seed": 42,
        "paths": {
            "raw_videos_dir": str(tmp_path / "raw"),
            "clips_dir": str(clips_dir),
            "metadata_path": str(meta_path),
            "reports_dir": str(reports_dir),
        },
        "captioning": {
            "backend": backend,
            "model": "gemini-2.0-flash",
            "api_key_env": "YUNMO_CAPTION_API_KEY",
            "prompt_config": str(Path("configs/caption_prompt.yaml").resolve()),
            "num_frames": 4,
            "max_image_size": 128,
            "concurrency": 1,
            "max_retries": 3,
            "retry_backoff_sec": 0.01,
            "captions_path": str(captions_path),
            "cache_dir": str(cache_dir),
            "estimated_tokens_per_request": 1000,
            "estimated_cost_per_1k_tokens_usd": 0.00015,
        },
    }
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_malformed_json_recovery_and_postprocess() -> None:
    """Verify repair retry recovers from malformed JSON and postprocess normalizes tags."""
    prompt_cfg = load_prompt_config(Path("configs/caption_prompt.yaml"))
    cap = _FlakyJSONCaptioner(prompt_cfg)
    img = Image.new("RGB", (64, 64), (120, 140, 160))
    raw_res = cap.caption([img, img])
    assert cap.calls == 2
    res = postprocess_result(raw_res)
    assert res.tags == ["1girl", "long black hair", "hanfu", "moonlight"]
    assert res.has_text is True


def test_rate_limit_backoff_recovery() -> None:
    """Verify RateLimitError triggers exponential backoff and succeeds on retry."""
    prompt_cfg = load_prompt_config(Path("configs/caption_prompt.yaml"))
    cap = _RateLimitedCaptioner(prompt_cfg)
    img = Image.new("RGB", (64, 64), (120, 140, 160))
    res = cap.caption([img])
    assert cap.calls == 3
    assert isinstance(res, CaptionResult)


def test_dummy_end_to_end_cache_resume_and_review(tmp_path: Path) -> None:
    """Verify dummy backend end-to-end, dry-run, limit, cache hit, resume, and contact sheet."""
    cfg_path = _setup_caption_workspace(tmp_path, n_clips=2, backend="dummy")
    prompt_cfg = load_prompt_config(Path("configs/caption_prompt.yaml"))

    # Dry-run writes nothing
    dry_res = run_captioning(cfg_path, dry_run=True)
    assert dry_res == []
    assert not (tmp_path / "metadata" / "captions.jsonl").exists()

    # Limit=1 captions only 1 clip
    counter_a = _CountingDummyCaptioner(prompt_cfg)
    res_1 = run_captioning(cfg_path, limit=1, captioner_override=counter_a)
    assert len(res_1) == 1
    assert counter_a.calls == 1

    # Resume finishes clip_001 while skipping clip_000 in captions.jsonl
    counter_b = _CountingDummyCaptioner(prompt_cfg)
    res_2 = run_captioning(cfg_path, captioner_override=counter_b)
    assert len(res_2) == 2
    assert counter_b.calls == 1

    # Cache hit: clear captions.jsonl and rerun; cache dir prevents any new API call
    (tmp_path / "metadata" / "captions.jsonl").unlink()
    counter_c = _CountingDummyCaptioner(prompt_cfg)
    res_3 = run_captioning(cfg_path, captioner_override=counter_c)
    assert len(res_3) == 2
    assert counter_c.calls == 0
    assert all(r["cached"] is True for r in res_3)

    # Metadata merge check (rejected clip preserved, kept clips merged)
    merged = load_existing_metadata(tmp_path / "metadata" / "metadata.jsonl")
    assert len(merged) == 3
    assert merged[0]["caption_status"] == "ok"
    assert merged[2]["status"] == "rejected"

    # Contact sheet review script
    sheet_path = review_captions(cfg_path, num_samples=2, seed=42)
    assert sheet_path.exists()


def test_third_party_requires_confirm(tmp_path: Path) -> None:
    """Verify non-dummy backend refuses to run without --confirm."""
    cfg_path = _setup_caption_workspace(tmp_path, n_clips=1, backend="gemini")
    with pytest.raises(RuntimeError, match="PRIVACY WARNING"):
        run_captioning(cfg_path, confirm=False)

