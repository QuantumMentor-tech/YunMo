"""Phase 6 CLI prompt-to-video generator with sidecar JSON reproducibility."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from yunmo import __version__
from yunmo.data.build_dataset import encode_mp4
from yunmo.models.dit import YunMoDiT
from yunmo.models.ema import EMAModel
from yunmo.models.text_encoder import TextEncoderWrapper
from yunmo.models.vae import VideoVAEWrapper
from yunmo.sample.sampler import sample_latents
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging
from yunmo.utils.seed import seed_everything

logger = get_logger("sample.generate")


def validate_video_params(
    frames: int,
    height: int,
    width: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    spatial_compression: int = 8,
    temporal_compression: int = 4,
) -> tuple[int, int, int]:
    """Validate resolution and frame count against VAE compression + DiT patch rules.

    Returns:
        Latent spatial-temporal shape ``(t_lat, h_lat, w_lat)``.
    """
    if frames < 1:
        raise ValueError(f"frames must be >= 1, got {frames}")
    if (frames - 1) % temporal_compression != 0:
        raise ValueError(
            f"frames={frames} is incompatible with the VAE 4k+1 temporal rule "
            f"(e.g. 5, 9, 13, 17). Set --frames to a valid 4k+1 value."
        )

    pt, ph, pw = patch_size
    spatial_unit = spatial_compression * max(ph, pw)
    if height < spatial_unit or width < spatial_unit:
        raise ValueError(
            f"Resolution {width}x{height} is too small; minimum is {spatial_unit}x{spatial_unit}."
        )
    if height % (spatial_compression * ph) != 0 or width % (spatial_compression * pw) != 0:
        raise ValueError(
            f"Resolution {width}x{height} must be divisible by {spatial_compression * pw}x{spatial_compression * ph} "
            "(VAE 8x compression * DiT patch size)."
        )

    t_lat = (frames - 1) // temporal_compression + 1
    if t_lat % pt != 0:
        raise ValueError(f"Latent frames t_lat={t_lat} must be divisible by patch_t={pt}.")

    h_lat = height // spatial_compression
    w_lat = width // spatial_compression
    return (t_lat, h_lat, w_lat)


def _save_gif(frames_rgb: np.ndarray, out_path: Path, fps: int) -> None:
    pil_frames = [Image.fromarray(f) for f in frames_rgb]
    duration_ms = max(20, int(round(1000.0 / float(fps))))
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )


def _tensor_to_uint8(video: torch.Tensor) -> np.ndarray:
    arr = ((video[0].clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 3, 0).cpu().numpy()
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def generate_videos(
    config_path: Path,
    prompt: str,
    negative: str = "",
    checkpoint: Path | None = None,
    use_ema: bool = True,
    steps: int | None = None,
    cfg_scale: float | None = None,
    solver: str | None = None,
    seed: int | None = None,
    frames: int | None = None,
    height: int | None = None,
    width: int | None = None,
    fps: int | None = None,
    num_videos: int = 1,
    out_dir: Path | None = None,
    save_gif: bool = False,
    sequential_cfg: bool = False,
    vae_override: VideoVAEWrapper | None = None,
    text_encoder_override: TextEncoderWrapper | None = None,
) -> list[Path]:
    """Generate one or more MP4 videos (+ optional GIF and sidecar JSON) from a text prompt."""
    cfg = load_config(config_path)
    s_cfg = cfg.get("sampling", {})
    d_cfg = cfg["data"]
    hw_cfg = cfg["hardware"]
    v_cfg = cfg["vae"]

    req_device = str(hw_cfg["device"])
    if req_device == "auto":
        req_device = "cuda" if torch.cuda.is_available() else "cpu"
    if req_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config requests device='cuda', but CUDA is not available.")
    device = torch.device(req_device)

    n_frames = int(frames if frames is not None else d_cfg["num_frames"])
    # Ensure default tiny/small frame counts respect 4k+1 if user didn't pass --frames
    if frames is None and (n_frames - 1) % int(v_cfg.get("temporal_compression", 4)) != 0:
        n_frames = n_frames + 1

    h_px = int(height if height is not None else d_cfg["height"])
    w_px = int(width if width is not None else d_cfg["width"])
    out_fps = int(fps if fps is not None else d_cfg.get("fps", 8))
    n_steps = int(steps if steps is not None else s_cfg.get("steps", 30))
    cfg_val = float(cfg_scale if cfg_scale is not None else s_cfg.get("cfg_scale", 5.0))
    solver_name = str(solver if solver is not None else s_cfg.get("sampler", "euler"))
    shift = float(cfg.get("training", {}).get("flow_shift", 1.0))
    base_seed = int(seed if seed is not None else cfg["experiment"]["seed"])
    seed_everything(base_seed)

    patch_raw = cfg["model"].get("patch_size", [1, 2, 2])
    t_lat, h_lat, w_lat = validate_video_params(
        frames=n_frames,
        height=h_px,
        width=w_px,
        patch_size=(int(patch_raw[0]), int(patch_raw[1]), int(patch_raw[2])),
        spatial_compression=int(v_cfg.get("spatial_compression", 8)),
        temporal_compression=int(v_cfg.get("temporal_compression", 4)),
    )

    if device.type == "cpu":
        logger.warning(
            "Running sampling on CPU (%d steps, %dx%dx%d). Expect ~%.1f-%.1f seconds per video.",
            n_steps,
            w_px,
            h_px,
            n_frames,
            n_steps * 0.25,
            n_steps * 1.0,
        )

    ckpt_dir = resolve_path(cfg["experiment"]["checkpoint_dir"])
    if checkpoint is None:
        ckpts = sorted(ckpt_dir.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}. Pass --checkpoint explicitly.")
        ckpt_path = ckpts[-1]
    else:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_step = int(payload.get("step", 0))
    model = YunMoDiT.from_config(cfg).to(device)
    model.load_state_dict(payload["model"])
    if use_ema and "ema" in payload:
        ema = EMAModel(model, decay=float(cfg.get("training", {}).get("ema_decay", 0.999)))
        ema.load_state_dict(payload["ema"])
        ema.apply_to(model)
    model.eval()

    precision = str(hw_cfg.get("precision", "fp32"))
    vae = vae_override or VideoVAEWrapper.from_pretrained(
        pretrained_model=str(v_cfg["pretrained_model"]),
        subfolder=str(v_cfg.get("subfolder", "vae")),
        device=str(device),
        precision="fp32" if device.type == "cpu" else precision,
        tiling=bool(v_cfg.get("tiling", True)),
        slicing=bool(v_cfg.get("slicing", True)),
    )
    text_enc = text_encoder_override or TextEncoderWrapper.from_pretrained(
        pretrained_model=str(cfg["text_encoder"]["pretrained_model"]),
        max_length=int(cfg["text_encoder"].get("max_length", 77)),
        device=str(device),
        precision="fp32" if device.type == "cpu" else precision,
    )

    cond_emb, cond_mask = text_enc.encode(prompt)
    uncond_emb, uncond_mask = text_enc.encode(negative if negative else "")

    target_dir = out_dir or (resolve_path(cfg["experiment"]["output_dir"]) / "samples")
    target_dir.mkdir(parents=True, exist_ok=True)
    latent_channels = int(v_cfg.get("latent_channels", 16))
    latent_shape = (1, latent_channels, t_lat, h_lat, w_lat)

    outputs: list[Path] = []
    for idx in range(num_videos):
        vid_seed = base_seed + idx
        gen = torch.Generator(device=device).manual_seed(vid_seed)

        def _log_prog(step_i: int, total_s: int, sec: float) -> None:
            if step_i == 1 or step_i == total_s or step_i % max(1, total_s // 5) == 0:
                logger.info("Sampling [%d/%d] | step %d/%d (%.3fs/step)", idx + 1, num_videos, step_i, total_s, sec)

        latent, timing = sample_latents(
            model=model,
            shape=latent_shape,
            cond_emb=cond_emb,
            cond_mask=cond_mask,
            uncond_emb=uncond_emb,
            uncond_mask=uncond_mask,
            steps=n_steps,
            cfg_scale=cfg_val,
            solver=solver_name,
            shift=shift,
            batched_cfg=not sequential_cfg,
            device=device,
            generator=gen,
            progress_callback=_log_prog,
        )
        logger.info(
            "Sampled video %d/%d in %.2fs (%.3fs/step)",
            idx + 1,
            num_videos,
            timing["total_sec"],
            timing["sec_per_step"],
        )

        rec_video = vae.decode(latent, chunk_size=1, target_frames=n_frames)
        frames_u8 = _tensor_to_uint8(rec_video)

        stem = f"sample_step{ckpt_step:07d}_seed{vid_seed}_{idx:02d}"
        mp4_path = target_dir / f"{stem}.mp4"
        encode_mp4(frames_u8, mp4_path, fps=out_fps)

        if save_gif:
            _save_gif(frames_u8, target_dir / f"{stem}.gif", fps=out_fps)

        sidecar = {
            "prompt": prompt,
            "negative": negative,
            "seed": vid_seed,
            "steps": n_steps,
            "cfg": cfg_val,
            "solver": solver_name,
            "shift": shift,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_step": ckpt_step,
            "use_ema": use_ema,
            "width": w_px,
            "height": h_px,
            "frames": n_frames,
            "fps": out_fps,
            "package_version": __version__,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config_path": str(config_path),
        }
        (target_dir / f"{stem}.json").write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs.append(mp4_path)

    return outputs


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 6 video generation."""
    parser = argparse.ArgumentParser(description="Generate anime/donghua video from a text prompt.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--negative", type=str, default="")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--solver", type=str, default=None, choices=["euler", "heun"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--num-videos", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--sequential-cfg", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    generate_videos(
        config_path=args.config,
        prompt=args.prompt,
        negative=args.negative,
        checkpoint=args.checkpoint,
        use_ema=args.use_ema,
        steps=args.steps,
        cfg_scale=args.cfg,
        solver=args.solver,
        seed=args.seed,
        frames=args.frames,
        height=args.height,
        width=args.width,
        fps=args.fps,
        num_videos=args.num_videos,
        out_dir=args.out,
        save_gif=args.gif,
        sequential_cfg=args.sequential_cfg,
    )

