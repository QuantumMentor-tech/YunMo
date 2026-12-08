"""Tests for yunmo.data.scene_split."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from yunmo.data.scene_split import (
    SceneSpan,
    apply_exclude_ranges,
    has_internal_cut,
    segment_scenes,
)


def test_apply_exclude_ranges_splits_and_filters() -> None:
    """Verify manual OP/ED/recap ranges split scenes and drop short fragments."""
    scenes = [SceneSpan(0.0, 10.0), SceneSpan(10.0, 20.0)]
    cleaned = apply_exclude_ranges(scenes, exclude_ranges=[[0.0, 2.0], [14.0, 16.0]], min_duration_sec=2.0)
    assert cleaned == [
        SceneSpan(2.0, 10.0),
        SceneSpan(10.0, 14.0),
        SceneSpan(16.0, 20.0),
    ]


def test_segment_scenes_fixed_length() -> None:
    """Verify segment_scenes produces fixed-length clips within scene bounds."""
    segs = segment_scenes(
        source_id="src1",
        video_path=Path("ep01.mp4"),
        scenes=[SceneSpan(0.0, 4.5)],
        clip_frames=16,
        target_fps=8,
        stride_frames=16,
    )
    assert len(segs) == 2
    assert (segs[0].src_start, segs[0].src_end) == (0.0, 2.0)
    assert (segs[1].src_start, segs[1].src_end) == (2.0, 4.0)


def test_has_internal_cut_detects_hard_cut() -> None:
    """Verify second-pass cut detector catches a hard cut inside a clip."""
    clean_clip = np.full((8, 64, 64, 3), 120, dtype=np.uint8)
    assert has_internal_cut(clean_clip, threshold=27.0) is False

    cut_clip = clean_clip.copy()
    cut_clip[4:] = np.array([10, 240, 30], dtype=np.uint8)
    assert has_internal_cut(cut_clip, threshold=27.0) is True

