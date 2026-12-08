"""Phase 3 VAE anime line-art & color-shift reconstruction check."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from yunmo.data.build_dataset import encode_mp4, load_existing_metadata
from yunmo.data.cache_latents import load_clip_tensor
from yunmo.models.vae import VideoVAEWrapper
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.vae_check")


def compute_psnr(orig_u8: np.ndarray, rec_u8: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between uint8 RGB arrays."""
    mse = float(np.mean((orig_u8.astype(np.float32) - rec_u8.astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10((255.0**2) / mse))


def compute_ssim_frame(orig_u8: np.ndarray, rec_u8: np.ndarray) -> float:
    """Compute grayscale SSIM for a single RGB frame."""
    g1 = cv2.cvtColor(orig_u8, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(rec_u8, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    sigma1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1 * mu1
    sigma2_sq = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2 * mu2
    sigma12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1 * mu2
    num = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def compute_edge_retention_ratio(orig_u8: np.ndarray, rec_u8: np.ndarray) -> float:
    """Compute F1 overlap of Canny edge maps between original and reconstructed clips."""
    f1_scores: list[float] = []
    for o_f, r_f in zip(orig_u8, rec_u8):
        e1 = cv2.Canny(cv2.cvtColor(o_f, cv2.COLOR_RGB2GRAY), 60, 150) > 0
        e2 = cv2.Canny(cv2.cvtColor(r_f, cv2.COLOR_RGB2GRAY), 60, 150) > 0
        # Dilate by 1px to allow sub-pixel line alignment.
        kernel = np.ones((3, 3), np.uint8)
        e1_d = cv2.dilate(e1.astype(np.uint8), kernel) > 0
        e2_d = cv2.dilate(e2.astype(np.uint8), kernel) > 0
        tp = float(np.sum(e1 & e2_d) + np.sum(e2 & e1_d))
        total = float(np.sum(e1) + np.sum(e2))
        f1_scores.append(1.0 if total == 0 else tp / total)
    return float(np.mean(f1_scores))


def compute_lab_color_shift(orig_u8: np.ndarray, rec_u8: np.ndarray) -> float:
    """Compute mean absolute difference in CIE Lab space across all frames."""
    diffs = []
    for o_f, r_f in zip(orig_u8, rec_u8):
        lab1 = cv2.cvtColor(o_f, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(r_f, cv2.COLOR_RGB2LAB).astype(np.float32)
        diffs.append(float(np.mean(np.abs(lab1 - lab2))))
    return float(np.mean(diffs))


def _tensor_to_uint8_frames(video: torch.Tensor) -> np.ndarray:
    arr = ((video[0].clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 3, 0).cpu().numpy()
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def run_vae_check(
    model_config_path: Path,
    num_clips: int | None = None,
    vae_override: VideoVAEWrapper | None = None,
) -> tuple[bool, Path]:
    """Run reconstruction metrics, save side-by-side videos, and apply the decision gate."""
    model_cfg = load_config(model_config_path)
    data_cfg = load_config(resolve_path(model_cfg["data"]["data_config"]), required_sections=("paths", "vae_check"))

    clips_dir = resolve_path(data_cfg["paths"]["clips_dir"])
    metadata_path = resolve_path(data_cfg["paths"]["metadata_path"])
    reports_dir = resolve_path(data_cfg["paths"]["reports_dir"])
    samples_dir = reports_dir / "vae_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    check_cfg = data_cfg["vae_check"]
    n_target = int(num_clips or check_cfg.get("num_clips", 3))
    min_psnr = float(check_cfg.get("min_psnr", 24.0))
    min_ssim = float(check_cfg.get("min_ssim", 0.80))
    min_edge = float(check_cfg.get("min_edge_retention", 0.65))
    max_lab = float(check_cfg.get("max_lab_shift", 8.0))

    kept = [r for r in load_existing_metadata(metadata_path) if r.get("status") == "kept"][:n_target]
    if not kept:
        raise RuntimeError(f"No kept clips found in {metadata_path}")

    vae = vae_override or VideoVAEWrapper.from_pretrained(
        pretrained_model=str(model_cfg["vae"]["pretrained_model"]),
        subfolder=str(model_cfg["vae"].get("subfolder", "vae")),
        device=str(model_cfg["hardware"]["device"]),
        precision=str(model_cfg["hardware"]["precision"]),
        tiling=bool(model_cfg["vae"].get("tiling", True)),
        slicing=bool(model_cfg["vae"].get("slicing", True)),
    )

    num_frames = int(model_cfg["data"]["num_frames"])
    height = int(model_cfg["data"]["height"])
    width = int(model_cfg["data"]["width"])
    fps = int(model_cfg["data"].get("fps", 8))

    rows: list[dict[str, Any]] = []
    for rec in kept:
        clip_id = str(rec["id"])
        video = load_clip_tensor(clips_dir / f"{clip_id}.mp4", num_frames=num_frames, height=height, width=width)
        latent = vae.encode(video, chunk_size=1, deterministic=True)
        rec_video = vae.decode(latent, chunk_size=1, target_frames=num_frames)

        orig_u8 = _tensor_to_uint8_frames(video)
        rec_u8 = _tensor_to_uint8_frames(rec_video)
        side_by_side = np.concatenate([orig_u8, rec_u8], axis=2)
        encode_mp4(side_by_side, samples_dir / f"{clip_id}_compare.mp4", fps=fps)

        psnr = compute_psnr(orig_u8, rec_u8)
        ssim = float(np.mean([compute_ssim_frame(o, r) for o, r in zip(orig_u8, rec_u8)]))
        edge = compute_edge_retention_ratio(orig_u8, rec_u8)
        lab = compute_lab_color_shift(orig_u8, rec_u8)
        passed = (psnr >= min_psnr) and (ssim >= min_ssim) and (edge >= min_edge) and (lab <= max_lab)

        rows.append(
            {
                "clip_id": clip_id,
                "psnr": psnr,
                "ssim": ssim,
                "edge_retention": edge,
                "lab_shift": lab,
                "passed": passed,
            }
        )

    overall_pass = all(r["passed"] for r in rows)
    verdict = "PASS" if overall_pass else "FAIL"

    lines = [
        "# YunMo Phase 3 VAE Line-Art & Reconstruction Report",
        "",
        f"- **VAE:** `{model_cfg['vae']['pretrained_model']}` (`scaling_factor={vae.scaling_factor:.6f}`)",
        f"- **Resolution / Frames:** `{width}x{height} x {num_frames}`",
        f"- **Thresholds:** PSNR >= {min_psnr:.1f} dB, SSIM >= {min_ssim:.2f}, Edge Retention >= {min_edge:.2f}, Lab Shift <= {max_lab:.1f}",
        f"- **Overall Verdict:** **{verdict}**",
        "",
        "| Clip ID | PSNR (dB) | SSIM | Edge Retention | Lab Shift | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['clip_id']}` | {r['psnr']:.2f} | {r['ssim']:.4f} | {r['edge_retention']:.4f} | {r['lab_shift']:.2f} | {'PASS' if r['passed'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## Throughput Estimates (128x128x17 clips)",
            "- **CPU (i7-7700K, fp32):** ~15–30 s/clip (~4–8 hours per 1,000 clips).",
            "- **GTX 1660 6 GB (fp16/fp32 tiled):** ~0.8–1.5 s/clip (~15–25 minutes per 1,000 clips).",
            "- **Cloud A100/H100 (fp16):** ~0.08–0.15 s/clip (~1.5–2.5 minutes per 1,000 clips).",
        ]
    )

    if not overall_pass:
        lines.extend(
            [
                "",
                "## Decision Gate Triggered (FAIL)",
                "Line-art retention or color shift failed configured thresholds. Options before proceeding:",
                "1. **Switch VAE** (e.g., `AutoencoderKLHunyuanVideo` or `AutoencoderKLLTXVideo`): zero training cost, re-cache latents.",
                "2. **Increase working resolution** (`128x128` -> `256x256`): ~4x slower caching/training, sharper thin lines.",
                "3. **Light VAE decoder fine-tune on anime frames**: requires GPU (Phase 9+/cloud), best line-art fidelity.",
            ]
        )
        logger.warning("VAE check FAILED decision gate! See %s", reports_dir / "vae_check_report.md")

    report_path = reports_dir / "vae_check_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved VAE check report (%s) to %s", verdict, report_path)
    return overall_pass, report_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 3 VAE reconstruction & line-art check.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--num-clips", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    passed, _ = run_vae_check(args.config, num_clips=args.num_clips)
    raise SystemExit(0 if passed else 2)

