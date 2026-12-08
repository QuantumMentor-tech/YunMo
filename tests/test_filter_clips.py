"""Tests for yunmo.data.filter_clips."""

from __future__ import annotations

import cv2
import numpy as np

from yunmo.data.filter_clips import (
    ClipAnalysis,
    compute_clip_phash,
    compute_motion_score,
    compute_subtitle_score,
    compute_unique_frame_ratio,
    compute_watermark_scores_for_source,
    detect_black_bars,
    detect_flash_strobe,
    evaluate_filters,
)


def _make_moving_frames(n: int = 8, h: int = 96, w: int = 96) -> np.ndarray:
    frames = []
    for i in range(n):
        f = np.full((h, w, 3), (180, 210, 235), dtype=np.uint8)
        cv2.circle(f, (15 + i * 8, 48), 12, (30, 40, 60), -1)
        frames.append(f)
    return np.stack(frames, axis=0)


def test_clean_clip_passes_filters() -> None:
    """Verify a clean moving clip passes all filters."""
    frames = _make_moving_frames()
    unique_ratio = compute_unique_frame_ratio(frames)
    motion = compute_motion_score(frames)
    flash, strobe = detect_flash_strobe(frames)
    sub = compute_subtitle_score(frames)
    phash = compute_clip_phash(frames)

    assert unique_ratio == 1.0
    assert motion > 0.5
    assert flash is False
    assert sub < 0.35

    analysis = ClipAnalysis(
        unique_frame_ratio=unique_ratio,
        motion_score=motion,
        static_flag=False,
        flash_flag=flash,
        strobe_score=strobe,
        black_bar_crop=(0, 96, 0, 96),
        subtitle_score=sub,
        watermark_score=0.0,
        phash=phash,
        has_internal_cut=False,
    )
    status, reason = evaluate_filters(analysis, {})
    assert status == "kept"
    assert reason is None


def test_filters_flag_synthetic_defects() -> None:
    """Verify static, strobe flash, black bars, subtitles, and watermark are detected."""
    # Static clip
    static_frames = np.repeat(_make_moving_frames(1), 8, axis=0)
    assert compute_unique_frame_ratio(static_frames) < 0.25
    assert compute_motion_score(static_frames) == 0.0

    # Strobe flash
    flash_frames = np.stack(
        [np.full((64, 64, 3), 245 if i % 2 == 0 else 15, dtype=np.uint8) for i in range(8)],
        axis=0,
    )
    flash_flag, _ = detect_flash_strobe(flash_frames, max_strobe_score=18.0)
    assert flash_flag is True

    # Black bars
    lb = _make_moving_frames(4, 96, 96)
    lb[:, :16, :, :] = 0
    lb[:, 80:, :, :] = 0
    top, bottom, left, right = detect_black_bars(lb)
    assert top >= 16 and bottom <= 80 and left == 0 and right == 96

    # Burned-in subtitles
    sub_frames = _make_moving_frames(8, 128, 128)
    for f in sub_frames:
        cv2.rectangle(f, (10, 96), (118, 120), (15, 15, 15), -1)
        cv2.putText(f, "SUBTITLE", (16, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    assert compute_subtitle_score(sub_frames) > 0.35

    # Corner watermark across two clips of one source
    c1 = _make_moving_frames(4, 96, 96)
    c2 = _make_moving_frames(4, 96, 96)
    for f in list(c1) + list(c2):
        cv2.rectangle(f, (64, 4), (92, 22), (255, 255, 255), -1)
        cv2.putText(f, "TV", (68, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 2)
    wm_scores = compute_watermark_scores_for_source([c1, c2])
    assert all(s > 0.45 for s in wm_scores)

