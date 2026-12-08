"""Generate synthetic anime-like test videos for Phase 1 filter verification."""

from __future__ import annotations

import argparse
from pathlib import Path

import av
import cv2
import numpy as np

from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging
from yunmo.utils.seed import seed_everything

logger = get_logger("scripts.make_synthetic_videos")


def _write_video(frames_rgb: list[np.ndarray], out_path: Path, fps: int = 16) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames_rgb[0].shape
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "16", "preset": "ultrafast"}
        for arr in frames_rgb:
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _draw_anime_scene(
    frame_idx: int,
    width: int,
    height: int,
    palette_shift: int = 0,
    on_twos: bool = False,
) -> np.ndarray:
    """Draw a cel-shaded flat-color anime-like frame with thin line art."""
    step = (frame_idx // 2) * 2 if on_twos else frame_idx
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky gradient + flat ground
    canvas[: height // 2] = (180 - palette_shift, 215, 245)
    canvas[height // 2 :] = (90, 150 - palette_shift // 2, 110)

    # Moving cel-shaded character circle + thin black outline
    cx = int((step * 5) % (width - 40)) + 20
    cy = int(height * 0.55 + 10 * np.sin(step * 0.25))
    cv2.circle(canvas, (cx, cy), 18, (245, 210, 195), -1)
    cv2.circle(canvas, (cx, cy), 18, (20, 20, 25), 2)
    # Hair arc
    cv2.ellipse(canvas, (cx, cy - 6), (18, 14), 0, 180, 360, (35, 30, 55), -1)
    return canvas


def generate_synthetic_suite(raw_dir: Path, seed: int = 42) -> list[Path]:
    """Generate 5 synthetic anime-like videos covering every Phase 1 filter."""
    seed_everything(seed)
    fps = 16
    w, h = 192, 144
    created: list[Path] = []

    # 1. synth_clean: 1s OP (excluded via config) + 2 distinct moving scenes with a hard cut
    clean_frames: list[np.ndarray] = []
    for i in range(fps * 1):
        f = np.full((h, w, 3), (30, 20, 40), dtype=np.uint8)
        cv2.putText(f, "OP", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        clean_frames.append(f)
    for i in range(fps * 3):
        clean_frames.append(_draw_anime_scene(i, w, h, palette_shift=0, on_twos=True))
    for i in range(fps * 3):
        clean_frames.append(_draw_anime_scene(i, w, h, palette_shift=60, on_twos=False))
    p1 = raw_dir / "synth_clean" / "episode_01.mp4"
    _write_video(clean_frames, p1, fps=fps)
    created.append(p1)

    # 2. synth_subtitled: clean motion + persistent burned-in subtitle band at bottom
    sub_frames: list[np.ndarray] = []
    for i in range(fps * 3):
        f = _draw_anime_scene(i, w, h, palette_shift=20)
        cv2.rectangle(f, (16, int(h * 0.78)), (w - 16, int(h * 0.92)), (15, 15, 15), -1)
        cv2.putText(f, "SUBTITLE TEXT", (24, int(h * 0.88)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        sub_frames.append(f)
    p2 = raw_dir / "synth_subtitled" / "episode_01.mp4"
    _write_video(sub_frames, p2, fps=fps)
    created.append(p2)

    # 3. synth_letterbox: black top/bottom letterbox bars around clean motion
    lb_frames: list[np.ndarray] = []
    for i in range(fps * 3):
        f = _draw_anime_scene(i, w, h, palette_shift=40)
        f[:24, :, :] = 0
        f[h - 24 :, :, :] = 0
        lb_frames.append(f)
    p3 = raw_dir / "synth_letterbox" / "episode_01.mp4"
    _write_video(lb_frames, p3, fps=fps)
    created.append(p3)

    # 4. synth_static_flash: 2.5s fully static scene + hard cut + 2.5s strobing flash
    sf_frames: list[np.ndarray] = []
    static_frame = _draw_anime_scene(0, w, h, palette_shift=10)
    for _ in range(int(fps * 2.5)):
        sf_frames.append(static_frame.copy())
    for i in range(int(fps * 2.5)):
        val = 245 if i % 2 == 0 else 15
        sf_frames.append(np.full((h, w, 3), val, dtype=np.uint8))
    p4 = raw_dir / "synth_static_flash" / "episode_01.mp4"
    _write_video(sf_frames, p4, fps=fps)
    created.append(p4)

    # 5. synth_watermark: 5s clip producing >=2 segments with identical high-contrast corner logo
    wm_frames: list[np.ndarray] = []
    for i in range(fps * 5):
        f = _draw_anime_scene(i, w, h, palette_shift=30)
        cv2.rectangle(f, (w - 44, 6), (w - 6, 28), (255, 255, 255), -1)
        cv2.putText(f, "TV", (w - 38, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 220), 2)
        wm_frames.append(f)
    p5 = raw_dir / "synth_watermark" / "episode_01.mp4"
    _write_video(wm_frames, p5, fps=fps)
    created.append(p5)

    logger.info("Generated %d synthetic test videos in %s", len(created), raw_dir)
    return created


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate synthetic anime test videos.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    cfg = load_config(args.config, required_sections=("paths",))
    raw_dir = resolve_path(cfg["paths"]["raw_videos_dir"])
    generate_synthetic_suite(raw_dir=raw_dir, seed=int(cfg.get("seed", 42)))

