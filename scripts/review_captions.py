"""Sample captioned clips, print captions, and render a visual contact sheet."""

from __future__ import annotations

import argparse
import math
import random
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from yunmo.data.build_dataset import load_existing_metadata
from yunmo.data.caption import sample_clip_frames
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.review_captions")


def render_contact_sheet(
    samples: list[dict[str, Any]],
    clips_dir: Path,
    out_path: Path,
    thumb_size: int = 160,
    cols: int = 4,
) -> Path:
    """Render a contact sheet PNG with mid-frame thumbnails and truncated captions."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    cols = min(cols, max(1, n))
    rows = math.ceil(n / cols)
    cell_w = thumb_size + 20
    cell_h = thumb_size + 95

    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)

    for idx, rec in enumerate(samples):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w + 10
        y0 = r * cell_h + 10

        clip_path = clips_dir / f"{rec['id']}.mp4"
        if clip_path.exists():
            frames = sample_clip_frames(clip_path, num_frames=1, max_image_size=thumb_size)
            thumb = frames[0].resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        else:
            thumb = Image.new("RGB", (thumb_size, thumb_size), (60, 60, 70))

        sheet.paste(thumb, (x0, y0))
        label = f"{rec['id'][:22]}\nq={rec.get('quality')} text={rec.get('has_text')}\n"
        wrapped = textwrap.shorten(str(rec.get("caption_en", "")), width=52, placeholder="...")
        draw.text((x0, y0 + thumb_size + 6), label + textwrap.fill(wrapped, width=26), fill=(235, 235, 240))

    sheet.save(out_path)
    return out_path


def review_captions(
    config_path: Path,
    num_samples: int = 20,
    seed: int = 42,
    out_path: Path | None = None,
) -> Path:
    """Sample up to ``num_samples`` captioned clips, log details, and save a contact sheet."""
    cfg = load_config(config_path, required_sections=("paths", "captioning"))
    captions_path = resolve_path(cfg["captioning"].get("captions_path", "data/metadata/captions.jsonl"))
    clips_dir = resolve_path(cfg["paths"]["clips_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    records = [r for r in load_existing_metadata(captions_path) if r.get("caption_status") == "ok"]
    if not records:
        raise RuntimeError(f"No valid captions found in {captions_path}")

    rng = random.Random(seed)
    chosen = rng.sample(records, min(num_samples, len(records)))

    for i, rec in enumerate(chosen, start=1):
        print(f"\n[{i}/{len(chosen)}] {rec['id']} | camera={rec.get('camera')} | motion={rec.get('motion_level')} | has_text={rec.get('has_text')} | quality={rec.get('quality')}")
        print(f"  EN: {rec.get('caption_en')}")
        print(f"  ZH: {rec.get('caption_zh')}")
        print(f"  TAGS: {', '.join(rec.get('tags', []))}")

    sheet_path = out_path or (reports_dir / "caption_review_sheet.png")
    render_contact_sheet(chosen, clips_dir=clips_dir, out_path=sheet_path)
    logger.info("Saved caption review contact sheet (%d clips) to %s", len(chosen), sheet_path)
    return sheet_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Sample and visually review YunMo clip captions.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    review_captions(args.config, num_samples=args.num_samples, seed=args.seed, out_path=args.out)

