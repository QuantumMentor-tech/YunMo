"""Anime-specific evaluation metrics for YunMo video generation.

Every metric includes a description of what it measures and its limitations.
Automated metrics are crude proxies; human visual review is the final authority.
"""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np
import torch


def compute_temporal_consistency(
    frames_u8: np.ndarray,
    latents: torch.Tensor | None = None,
    flicker_threshold: float = 25.0,
) -> dict[str, Any]:
    """Measure frame-to-frame pixel and optional latent consistency.

    What it measures: Mean absolute frame-to-frame difference in pixel space (and
    latent space if provided), plus a ``flicker_flag`` when luma delta std is high.
    Limits: Cannot distinguish intentional fast camera pans or explosions from
    unwanted temporal flicker.
    """
    if len(frames_u8) < 2:
        return {"pixel_diff_mean": 0.0, "latent_diff_mean": 0.0, "flicker_score": 0.0, "flicker_flag": False}

    f_float = frames_u8.astype(np.float32)
    pixel_diff = float(np.mean(np.abs(f_float[1:] - f_float[:-1])))

    lumas = np.array([float(np.mean(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY))) for f in frames_u8], dtype=np.float32)
    flicker_score = float(np.std(np.diff(lumas))) if len(lumas) >= 3 else 0.0

    latent_diff = 0.0
    if latents is not None and latents.ndim == 5 and latents.shape[2] >= 2:
        lat_t = latents[0].float()  # (C, T, H, W)
        latent_diff = float(torch.mean(torch.abs(lat_t[:, 1:] - lat_t[:, :-1])).item())

    return {
        "pixel_diff_mean": round(pixel_diff, 4),
        "latent_diff_mean": round(latent_diff, 4),
        "flicker_score": round(flicker_score, 4),
        "flicker_flag": flicker_score > flicker_threshold,
    }


def compute_line_stability(frames_u8: np.ndarray) -> float:
    """Measure temporal edge IoU after small-motion alignment across consecutive frames.

    What it measures: Canny edge-map overlap between frame t and t+1 after
    evaluating small (-1..+1 px) shifts to tolerate smooth motion.
    Limits: Sensitive to Canny thresholds and heavy motion blur; low-contrast
    scenes with few edges default to 1.0.
    """
    if len(frames_u8) < 2:
        return 1.0

    edges = [cv2.Canny(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), 60, 150) > 0 for f in frames_u8]
    ious: list[float] = []
    for e1, e2 in zip(edges[:-1], edges[1:]):
        union_base = np.sum(e1 | e2)
        if union_base == 0:
            ious.append(1.0)
            continue
        best_iou = 0.0
        h, w = e1.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                shifted = np.zeros_like(e2)
                y_src = slice(max(0, -dy), min(h, h - dy))
                x_src = slice(max(0, -dx), min(w, w - dx))
                y_dst = slice(max(0, dy), min(h, h + dy))
                x_dst = slice(max(0, dx), min(w, w + dx))
                shifted[y_dst, x_dst] = e2[y_src, x_src]
                inter = float(np.sum(e1 & shifted))
                union = float(np.sum(e1 | shifted))
                if union > 0:
                    best_iou = max(best_iou, inter / union)
        ious.append(best_iou)

    return round(float(np.mean(ious)), 4)


def compute_color_palette_drift(frames_u8: np.ndarray) -> dict[str, float]:
    """Measure CIE Lab mean color variance and histogram distance across frames.

    What it measures: Variance of per-frame mean (L, a, b) channels and mean
    L1 distance between normalized Lab color histograms of consecutive frames.
    Limits: Intentional lighting changes (e.g. lightning/magic bursts) will
    register as higher drift.
    """
    if len(frames_u8) < 2:
        return {"lab_mean_var": 0.0, "lab_hist_dist": 0.0}

    lab_frames = [cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32) for f in frames_u8]
    means = np.stack([np.mean(lf, axis=(0, 1)) for lf in lab_frames], axis=0)
    lab_mean_var = float(np.mean(np.var(means, axis=0)))

    hists = []
    for lf in lab_frames:
        h_l = np.histogram(lf[:, :, 0], bins=16, range=(0, 256))[0].astype(np.float32)
        h_a = np.histogram(lf[:, :, 1], bins=16, range=(0, 256))[0].astype(np.float32)
        h_b = np.histogram(lf[:, :, 2], bins=16, range=(0, 256))[0].astype(np.float32)
        vec = np.concatenate([h_l, h_a, h_b])
        vec /= max(1.0, float(np.sum(vec)))
        hists.append(vec)

    hist_dists = [float(np.sum(np.abs(hists[i + 1] - hists[i]))) for i in range(len(hists) - 1)]
    return {
        "lab_mean_var": round(lab_mean_var, 4),
        "lab_hist_dist": round(float(np.mean(hist_dists)), 4),
    }


def compute_motion_profile(
    frames_u8: np.ndarray,
    held_pose_mad_threshold: float = 1.5,
    motion_burst_threshold: float = 8.0,
) -> dict[str, float]:
    """Measure held-pose ratio and motion magnitude distribution for limited animation.

    What it measures: Fraction of consecutive frame pairs that are near-static
    (held poses, characteristic of anime on-twos/threes) vs high-motion bursts.
    Limits: Global camera pans lower held_pose_ratio even when characters are static.
    """
    if len(frames_u8) < 2:
        return {"held_pose_ratio": 1.0, "motion_mean": 0.0, "motion_p90": 0.0, "motion_burst_ratio": 0.0}

    diffs = np.array(
        [
            float(np.mean(np.abs(frames_u8[i + 1].astype(np.float32) - frames_u8[i].astype(np.float32))))
            for i in range(len(frames_u8) - 1)
        ],
        dtype=np.float32,
    )
    return {
        "held_pose_ratio": round(float(np.mean(diffs < held_pose_mad_threshold)), 4),
        "motion_mean": round(float(np.mean(diffs)), 4),
        "motion_p90": round(float(np.percentile(diffs, 90)), 4),
        "motion_burst_ratio": round(float(np.mean(diffs > motion_burst_threshold)), 4),
    }


def compute_clip_alignment(
    frames_u8: np.ndarray,
    prompt: str,
    clip_scorer: Callable[[np.ndarray, str], float] | None = None,
) -> float | None:
    """Optional pluggable CLIP text-video alignment score (off by default)."""
    if clip_scorer is None:
        return None
    return round(float(clip_scorer(frames_u8, prompt)), 4)


def compute_memorization_score(
    gen_latents: list[torch.Tensor],
    train_latents: list[torch.Tensor],
    mse_threshold: float = 0.05,
) -> dict[str, float]:
    """Nearest-neighbor MSE search against training latents to detect memorization.

    What it measures: Minimum MSE from each generated clip to any training clip
    and the fraction below ``mse_threshold`` (near-copies).
    Limits: On tiny datasets, high copying is expected and reported honestly.
    """
    if not gen_latents or not train_latents:
        return {"min_nn_mse": 0.0, "mean_nn_mse": 0.0, "near_copy_fraction": 0.0}

    train_flat = torch.stack([t.reshape(-1).float() for t in train_latents], dim=0)  # (N_train, D)
    nn_mses: list[float] = []
    for g in gen_latents:
        g_flat = g.reshape(1, -1).float()
        if g_flat.shape[1] != train_flat.shape[1]:
            continue
        mses = torch.mean((train_flat - g_flat) ** 2, dim=1)
        nn_mses.append(float(torch.min(mses).item()))

    if not nn_mses:
        return {"min_nn_mse": 0.0, "mean_nn_mse": 0.0, "near_copy_fraction": 0.0}

    near_copies = sum(1 for m in nn_mses if m <= mse_threshold)
    return {
        "min_nn_mse": round(min(nn_mses), 5),
        "mean_nn_mse": round(sum(nn_mses) / len(nn_mses), 5),
        "near_copy_fraction": round(near_copies / float(len(nn_mses)), 4),
    }


def evaluate_video_metrics(
    frames_u8: np.ndarray,
    latents: torch.Tensor | None = None,
    prompt: str = "",
    thresholds: dict[str, Any] | None = None,
    clip_scorer: Callable[[np.ndarray, str], float] | None = None,
) -> dict[str, Any]:
    """Compute all per-clip anime evaluation metrics."""
    th = thresholds or {}
    tc = compute_temporal_consistency(
        frames_u8,
        latents=latents,
        flicker_threshold=float(th.get("flicker_delta_threshold", 25.0)),
    )
    line_stab = compute_line_stability(frames_u8)
    color = compute_color_palette_drift(frames_u8)
    motion = compute_motion_profile(
        frames_u8,
        held_pose_mad_threshold=float(th.get("held_pose_mad_threshold", 1.5)),
        motion_burst_threshold=float(th.get("motion_burst_threshold", 8.0)),
    )
    clip_score = compute_clip_alignment(frames_u8, prompt, clip_scorer=clip_scorer)

    return {
        **tc,
        "line_stability": line_stab,
        **color,
        **motion,
        "clip_alignment": clip_score,
    }

