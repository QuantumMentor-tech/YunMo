"""Phase 7 periodic evaluation callback and checkpoint evaluator."""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from PIL import Image, ImageDraw

from yunmo.data.build_dataset import encode_mp4, load_existing_metadata
from yunmo.eval.metrics import compute_memorization_score, evaluate_video_metrics
from yunmo.models.dit import YunMoDiT
from yunmo.models.ema import EMAModel
from yunmo.models.text_encoder import TextEncoderWrapper
from yunmo.models.vae import VideoVAEWrapper
from yunmo.sample.generate import validate_video_params
from yunmo.sample.sampler import sample_latents
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger

logger = get_logger("train.eval")


def _tensor_to_uint8(video: torch.Tensor) -> np.ndarray:
    arr = ((video[0].clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 3, 0).cpu().numpy()
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def save_eval_contact_sheet(
    items: list[tuple[str, np.ndarray]],
    out_path: Path,
    cols: int = 4,
    thumb_size: int = 128,
) -> Path:
    """Render a grid of middle frames from evaluated prompts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, len(items))
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    cell_w = thumb_size + 16
    cell_h = thumb_size + 36
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (22, 22, 26))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, frames_u8) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w + 8
        y0 = r * cell_h + 8
        mid = Image.fromarray(frames_u8[len(frames_u8) // 2]).resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        sheet.paste(mid, (x0, y0))
        draw.text((x0, y0 + thumb_size + 4), textwrap.shorten(label, width=22, placeholder=".."), fill=(235, 235, 240))

    sheet.save(out_path)
    return out_path


def compute_training_baseline(
    data_cfg_path: Path,
    thresholds: dict[str, Any] | None = None,
    max_clips: int = 10,
) -> dict[str, Any] | None:
    """Compute reference metrics on kept real training clips."""
    data_cfg = load_config(data_cfg_path, required_sections=("paths",))
    clips_dir = resolve_path(data_cfg["paths"]["clips_dir"])
    meta_path = resolve_path(data_cfg["paths"]["metadata_path"])
    if not meta_path.exists():
        return None

    kept = [r for r in load_existing_metadata(meta_path) if r.get("status") == "kept"][:max_clips]
    if not kept:
        return None

    per_clip: list[dict[str, Any]] = []
    for rec in kept:
        clip_path = clips_dir / f"{rec['id']}.mp4"
        if not clip_path.exists():
            continue
        with av.open(str(clip_path)) as container:
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        if not frames:
            continue
        arr = np.stack(frames, axis=0)
        per_clip.append(evaluate_video_metrics(arr, latents=None, prompt=str(rec.get("caption_en", "")), thresholds=thresholds))

    if not per_clip:
        return None
    return _aggregate_metrics(per_clip)


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "pixel_diff_mean",
        "latent_diff_mean",
        "flicker_score",
        "line_stability",
        "lab_mean_var",
        "lab_hist_dist",
        "held_pose_ratio",
        "motion_mean",
        "motion_p90",
        "motion_burst_ratio",
    )
    agg: dict[str, Any] = {"count": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r]
        agg[k] = round(sum(vals) / len(vals), 4) if vals else 0.0
    agg["flicker_flagged_count"] = sum(1 for r in rows if r.get("flicker_flag"))
    return agg


def _load_train_latents(data_cfg_path: Path, max_items: int = 50) -> list[torch.Tensor]:
    data_cfg = load_config(data_cfg_path, required_sections=("paths",))
    index_path = resolve_path(data_cfg["paths"].get("cache_index_path", "data/cache/index.json"))
    if not index_path.exists():
        return []
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    latents: list[torch.Tensor] = []
    for item in index_data.get("items", [])[:max_items]:
        pt = Path(item["path"])
        if pt.exists():
            obj = torch.load(pt, map_location="cpu", weights_only=True)
            latents.append(obj["latent"].float())
    return latents


def evaluate_model_on_prompts(
    model: YunMoDiT,
    model_cfg: dict[str, Any],
    eval_cfg: dict[str, Any],
    out_dir: Path,
    step: int,
    vae: VideoVAEWrapper,
    text_enc: TextEncoderWrapper,
    device: torch.device,
    max_prompts: int | None = None,
) -> dict[str, Any]:
    """Generate the evaluation prompt set and compute aggregate + per-prompt metrics."""
    s_cfg = eval_cfg["sampling"]
    v_cfg = model_cfg["vae"]
    th_cfg = eval_cfg.get("thresholds", {})

    n_frames = int(s_cfg["frames"])
    h_px = int(s_cfg["height"])
    w_px = int(s_cfg["width"])
    fps = int(s_cfg.get("fps", 8))
    steps = int(s_cfg.get("steps", 20))
    cfg_scale = float(s_cfg.get("cfg_scale", 5.0))
    solver = str(s_cfg.get("solver", "euler"))
    shift = float(model_cfg.get("training", {}).get("flow_shift", 1.0))

    patch_raw = model_cfg["model"].get("patch_size", [1, 2, 2])
    t_lat, h_lat, w_lat = validate_video_params(
        frames=n_frames,
        height=h_px,
        width=w_px,
        patch_size=(int(patch_raw[0]), int(patch_raw[1]), int(patch_raw[2])),
        spatial_compression=int(v_cfg.get("spatial_compression", 8)),
        temporal_compression=int(v_cfg.get("temporal_compression", 4)),
    )
    latent_shape = (1, int(v_cfg.get("latent_channels", 16)), t_lat, h_lat, w_lat)

    step_dir = out_dir / f"step_{step:07d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    prompts = list(eval_cfg["prompts"])
    if max_prompts is not None:
        prompts = prompts[: max(1, max_prompts)]

    null_emb, null_mask = text_enc.encode_null(batch_size=1)
    per_prompt: list[dict[str, Any]] = []
    sheet_items: list[tuple[str, np.ndarray]] = []
    gen_latents: list[torch.Tensor] = []

    model.eval()
    for p_item in prompts:
        pid = str(p_item["id"])
        cat = str(p_item["category"])
        prompt_en = str(p_item["en"])
        p_seed = int(p_item["seed"])
        gen = torch.Generator(device=device).manual_seed(p_seed)

        cond_emb, cond_mask = text_enc.encode(prompt_en)
        latent, _ = sample_latents(
            model=model,
            shape=latent_shape,
            cond_emb=cond_emb,
            cond_mask=cond_mask,
            uncond_emb=null_emb,
            uncond_mask=null_mask,
            steps=steps,
            cfg_scale=cfg_scale,
            solver=solver,
            shift=shift,
            device=device,
            generator=gen,
        )
        rec = vae.decode(latent, chunk_size=1, target_frames=n_frames)
        frames_u8 = _tensor_to_uint8(rec)
        encode_mp4(frames_u8, step_dir / f"{pid}.mp4", fps=fps)

        m = evaluate_video_metrics(frames_u8, latents=latent, prompt=prompt_en, thresholds=th_cfg)
        m["id"] = pid
        m["category"] = cat
        m["seed"] = p_seed
        per_prompt.append(m)
        sheet_items.append((f"{pid} ({cat})", frames_u8))
        gen_latents.append(latent[0].cpu())

    sheet_path = save_eval_contact_sheet(sheet_items, step_dir / "contact_sheet.png")
    data_cfg_path = resolve_path(model_cfg["data"]["data_config"])
    train_latents = _load_train_latents(data_cfg_path)
    mem_metrics = compute_memorization_score(
        gen_latents,
        train_latents,
        mse_threshold=float(th_cfg.get("memorization_mse_threshold", 0.05)),
    )

    result = {
        "step": step,
        "contact_sheet": str(sheet_path),
        "aggregate": _aggregate_metrics(per_prompt),
        "memorization": mem_metrics,
        "per_prompt": per_prompt,
    }
    (step_dir / "eval_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


class PeriodicEvalCallback:
    """Training callback that evaluates EMA weights every N steps."""

    def __init__(
        self,
        model_cfg: dict[str, Any],
        eval_cfg: dict[str, Any],
        vae: VideoVAEWrapper,
        text_enc: TextEncoderWrapper,
        out_dir: Path,
        device: torch.device,
        max_prompts: int | None = None,
    ) -> None:
        self.model_cfg = model_cfg
        self.eval_cfg = eval_cfg
        self.vae = vae
        self.text_enc = text_enc
        self.out_dir = out_dir
        self.device = device
        self.max_prompts = max_prompts

    def __call__(self, step: int, model: YunMoDiT, ema: EMAModel) -> None:
        logger.info("Running periodic evaluation at step %d...", step)
        ema.apply_to(model)
        try:
            res = evaluate_model_on_prompts(
                model=model,
                model_cfg=self.model_cfg,
                eval_cfg=self.eval_cfg,
                out_dir=self.out_dir,
                step=step,
                vae=self.vae,
                text_enc=self.text_enc,
                device=self.device,
                max_prompts=self.max_prompts,
            )
            logger.info("Step %d eval summary: %s", step, res["aggregate"])
        finally:
            ema.restore(model)
            model.train()

