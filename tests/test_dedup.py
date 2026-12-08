"""Tests for yunmo.data.dedup."""

from __future__ import annotations

import numpy as np

from yunmo.data.dedup import deduplicate_records, hamming_distance_hex
from yunmo.data.filter_clips import compute_clip_phash


def test_deduplicate_records_marks_near_duplicate() -> None:
    """Verify identical/near-identical clips are rejected with near_duplicate."""
    frame = np.zeros((4, 64, 64, 3), dtype=np.uint8)
    frame[:, 10:50, 10:50] = (200, 100, 50)
    phash = compute_clip_phash(frame)
    assert hamming_distance_hex(phash, phash) == 0

    records = [
        {"id": "c1", "status": "kept", "reject_reason": None, "phash": phash},
        {"id": "c2", "status": "kept", "reject_reason": None, "phash": phash},
    ]
    deduplicate_records(records, phash_threshold=6)
    assert records[0]["status"] == "kept"
    assert records[1]["status"] == "rejected"
    assert records[1]["reject_reason"] == "near_duplicate"

