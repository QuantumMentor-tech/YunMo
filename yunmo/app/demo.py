"""Phase 8 Gradio local demo UI for YunMo (云墨) — Ink and cloud, in motion."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import gradio as gr
import torch

from yunmo.models.text_encoder import TextEncoderWrapper
from yunmo.models.vae import VideoVAEWrapper
from yunmo.sample.generate import generate_videos
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging

logger = get_logger("app.demo")


def scan_checkpoints(search_roots: list[Path]) -> list[str]:
    """Scan ``runs/`` and ``checkpoints/`` for ``*.pt`` checkpoint files (newest first)."""
    found: list[Path] = []
    for root in search_roots:
        if root.exists():
            found.extend(root.rglob("*.pt"))
    unique_sorted = sorted({p.resolve() for p in found}, key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p) for p in unique_sorted]


def load_gallery_videos(output_dir: Path, limit: int = 12) -> list[tuple[str, str]]:
    """Load previous MP4 generations from ``output_dir`` for the Gradio gallery."""
    if not output_dir.exists():
        return []
    mp4s = sorted(output_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    items: list[tuple[str, str]] = []
    for p in mp4s:
        sidecar = p.with_suffix(".json")
        caption = p.name
        if sidecar.exists():
            try:
                sc = json.loads(sidecar.read_text(encoding="utf-8"))
                caption = f"{sc.get('prompt', '')[:40]} (seed={sc.get('seed')})"
            except Exception:
                pass
        items.append((str(p), caption))
    return items


def _apply_language_hint(prompt: str, hint: str) -> str:
    prompt_clean = prompt.strip()
    if not prompt_clean or hint == "auto":
        return prompt_clean
    if hint == "tags" and "," not in prompt_clean:
        return prompt_clean.replace(" ", ", ")
    return prompt_clean


def create_demo(
    config_path: Path = Path("configs/tiny.yaml"),
    output_dir: Path | None = None,
    vae_override: VideoVAEWrapper | None = None,
    text_encoder_override: TextEncoderWrapper | None = None,
) -> gr.Blocks:
    """Build and return the Gradio ``gr.Blocks`` demo application."""
    cfg = load_config(config_path)
    out_dir = output_dir or (resolve_path(cfg["experiment"]["output_dir"]) / "samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_roots = [
        resolve_path("runs"),
        resolve_path("checkpoints"),
        resolve_path(cfg["experiment"]["checkpoint_dir"]),
    ]
    ckpts = scan_checkpoints(ckpt_roots)
    device_cfg = str(cfg["hardware"]["device"])
    is_cpu = device_cfg == "cpu" or (device_cfg == "auto" and not torch.cuda.is_available())

    with gr.Blocks(title="YunMo (云墨) — Anime Text-to-Video") as demo:
        gr.Markdown("# YunMo (云墨) — *Ink and cloud, in motion.*")
        if is_cpu:
            gr.Markdown(
                "> **CPU Mode Active:** Running without CUDA GPU. Expect **~15–45 seconds** per clip "
                "on `tiny` (64x64, 9 frames) and several minutes on larger configs."
            )

        with gr.Row():
            with gr.Column(scale=1):
                prompt_in = gr.Textbox(
                    label="Prompt",
                    placeholder="1girl, long black hair, hanfu, moonlight, anime style",
                    lines=3,
                )
                neg_in = gr.Textbox(
                    label="Negative Prompt",
                    placeholder="blurry, watermark, subtitles, static",
                    lines=2,
                )
                with gr.Row():
                    lang_in = gr.Dropdown(
                        label="Language Hint",
                        choices=["auto", "en", "zh", "tags"],
                        value="auto",
                    )
                    ckpt_in = gr.Dropdown(
                        label="Checkpoint",
                        choices=ckpts,
                        value=ckpts[0] if ckpts else None,
                        allow_custom_value=True,
                    )
                    refresh_btn = gr.Button("Refresh Ckpts", size="sm")

                with gr.Row():
                    steps_in = gr.Slider(label="Steps", minimum=5, maximum=50, step=1, value=20)
                    cfg_in = gr.Slider(label="CFG Scale", minimum=1.0, maximum=12.0, step=0.5, value=5.0)

                with gr.Row():
                    seed_in = gr.Number(label="Seed", value=42, precision=0)
                    rand_btn = gr.Button("Random Seed", size="sm")
                    ema_in = gr.Checkbox(label="Use EMA Weights", value=True)

                with gr.Row():
                    frames_in = gr.Dropdown(label="Frames (4k+1)", choices=[5, 9, 13, 17], value=9)
                    res_in = gr.Dropdown(label="Resolution", choices=["64x64", "128x128", "256x256"], value="64x64")

                with gr.Row():
                    gen_btn = gr.Button("Generate", variant="primary")
                    cancel_btn = gr.Button("Cancel", variant="stop")

            with gr.Column(scale=1):
                video_out = gr.Video(label="Generated Video")
                file_out = gr.File(label="Download MP4")
                with gr.Accordion("Sidecar Metadata JSON", open=False):
                    json_out = gr.JSON(label="Sidecar JSON")

        gallery_out = gr.Gallery(
            label="Previous Generations",
            value=load_gallery_videos(out_dir),
            columns=4,
            height="auto",
        )

        def _random_seed() -> int:
            return random.randint(0, 2**31 - 1)

        def _refresh_ckpts() -> dict[str, Any]:
            found = scan_checkpoints(ckpt_roots)
            return gr.update(choices=found, value=found[0] if found else None)

        def _on_generate(
            prompt: str,
            negative: str,
            lang_hint: str,
            steps: int,
            cfg_scale: float,
            seed: float,
            frames: int,
            resolution: str,
            use_ema: bool,
            ckpt_path_str: str | None,
            progress: gr.Progress = gr.Progress(track_tqdm=False),
        ) -> tuple[str, str, dict[str, Any], list[tuple[str, str]]]:
            if not prompt or not prompt.strip():
                raise gr.Error("Please enter a prompt.")
            if not ckpt_path_str:
                raise gr.Error("No checkpoint selected. Train or run the overfit test first.")

            progress(0.1, desc="Encoding prompt & preparing sampler...")
            w_str, h_str = resolution.lower().split("x")
            effective_prompt = _apply_language_hint(prompt, lang_hint)

            paths = generate_videos(
                config_path=config_path,
                prompt=effective_prompt,
                negative=negative or "",
                checkpoint=Path(ckpt_path_str),
                use_ema=bool(use_ema),
                steps=int(steps),
                cfg_scale=float(cfg_scale),
                seed=int(seed),
                frames=int(frames),
                height=int(h_str),
                width=int(w_str),
                num_videos=1,
                out_dir=out_dir,
                vae_override=vae_override,
                text_encoder_override=text_encoder_override,
            )
            progress(1.0, desc="Done")
            mp4_path = paths[0]
            sidecar = json.loads(mp4_path.with_suffix(".json").read_text(encoding="utf-8"))
            gallery = load_gallery_videos(out_dir)
            return str(mp4_path), str(mp4_path), sidecar, gallery

        rand_btn.click(fn=_random_seed, outputs=seed_in)
        refresh_btn.click(fn=_refresh_ckpts, outputs=ckpt_in)
        gen_event = gen_btn.click(
            fn=_on_generate,
            inputs=[prompt_in, neg_in, lang_in, steps_in, cfg_in, seed_in, frames_in, res_in, ema_in, ckpt_in],
            outputs=[video_out, file_out, json_out, gallery_out],
        )
        cancel_btn.click(fn=None, cancels=[gen_event])

    demo.queue(max_size=10)
    return demo


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for launching the Gradio demo."""
    parser = argparse.ArgumentParser(description="Launch YunMo Gradio demo UI.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Enable public Gradio share link (off by default).")
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    app = create_demo(config_path=args.config)
    app.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)

