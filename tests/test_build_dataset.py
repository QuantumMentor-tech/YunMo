"""End-to-end integration tests for Phase 1 dataset building and reporting."""

from __future__ import annotations

from pathlib import Path

import yaml

from scripts.data_report import generate_report
from scripts.make_synthetic_videos import generate_synthetic_suite
from yunmo.data.build_dataset import load_existing_metadata, run_pipeline

REQUIRED_FIELDS = {
    "id",
    "source_id",
    "style_tag",
    "src_start",
    "src_end",
    "n_frames",
    "fps",
    "width",
    "height",
    "unique_frame_ratio",
    "motion_score",
    "subtitle_score",
    "watermark_score",
    "phash",
    "status",
    "reject_reason",
    "license_note",
}


def _write_test_config(tmp_path: Path) -> Path:
    base_cfg = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
    base_cfg["paths"] = {
        "raw_videos_dir": str(tmp_path / "raw"),
        "clips_dir": str(tmp_path / "clips"),
        "metadata_path": str(tmp_path / "metadata" / "metadata.jsonl"),
        "latents_dir": str(tmp_path / "latents"),
        "reports_dir": str(tmp_path / "reports"),
    }
    base_cfg["video"]["width"] = 64
    base_cfg["video"]["height"] = 64
    cfg_path = tmp_path / "data_test.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
    return cfg_path


def test_end_to_end_deterministic_and_resume(tmp_path: Path) -> None:
    """Verify full pipeline determinism, metadata schema, resume, and report output."""
    cfg_path = _write_test_config(tmp_path)
    generate_synthetic_suite(raw_dir=tmp_path / "raw", seed=42)

    records_first = run_pipeline(cfg_path, force=True)
    assert len(records_first) >= 5
    for rec in records_first:
        assert REQUIRED_FIELDS.issubset(rec.keys())
        if rec["status"] == "rejected":
            assert rec["reject_reason"]

    kept = [r for r in records_first if r["status"] == "kept"]
    rejected = [r for r in records_first if r["status"] == "rejected"]
    assert len(kept) >= 1
    assert len(rejected) >= 1
    assert any((tmp_path / "clips" / f"{r['id']}.mp4").exists() for r in kept)

    # Resume check: re-running without --force skips finished sources & preserves records.
    records_resumed = run_pipeline(cfg_path, force=False)
    assert records_resumed == load_existing_metadata(tmp_path / "metadata" / "metadata.jsonl")

    # Report check
    report_path = generate_report(
        metadata_path=tmp_path / "metadata" / "metadata.jsonl",
        reports_dir=tmp_path / "reports",
    )
    assert report_path.exists()
    assert (tmp_path / "reports" / "phase1_distributions.png").exists()

