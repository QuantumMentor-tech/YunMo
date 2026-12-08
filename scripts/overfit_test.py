"""Phase 5 overfit verification script: tiny YunMoDiT must reproduce 1-4 clips from noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from yunmo.data.build_dataset import encode_mp4
from yunmo.data.dataset import CachedLatentDataset
from yunmo.models.dit import YunMoDiT
from yunmo.models.ema import EMAModel
from yunmo.models.flow import euler_solve_minimal
from yunmo.models.vae import VideoVAEWrapper
from yunmo.train.train import train
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging
from yunmo.utils.seed import seed_everything

logger = get_logger("scripts.overfit_test")


def _create_synthetic_overfit_cache(cache_dir: Path, num_clips: int = 2) -> Path:
    """Create tiny synthetic cached latents + embeddings for offline CPU overfit testing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    null_path = cache_dir / "null_embedding.pt"
    torch.save(
        {"text_emb": torch.zeros((16, 512), dtype=torch.float16), "text_mask": torch.ones((16,), dtype=torch.long)},
        null_path,
    )

    items: list[dict[str, Any]] = []
    for i in range(num_clips):
        cid = f"overfit_synth_{i:02d}"
        # Smooth structured latent pattern so Euler integration is clean and deterministic
        base = torch.linspace(-0.8, 0.8, steps=8, dtype=torch.float32).view(1, 1, 1, 8).expand(16, 3, 8, 8).clone()
        base = base * (1.0 if i % 2 == 0 else -1.0)
        sign = 1.0 if i % 2 == 0 else -1.0
        emb = torch.full((16, 512), 0.5 * sign, dtype=torch.float16)
        mask = torch.ones((16,), dtype=torch.long)

        pt_path = cache_dir / f"{cid}.pt"
        torch.save(
            {
                "clip_id": cid,
                "latent": base.half(),
                "variants": {
                    "en": {"text_emb": emb, "text_mask": mask},
                    "zh": {"text_emb": emb, "text_mask": mask},
                    "tags": {"text_emb": emb, "text_mask": mask},
                },
            },
            pt_path,
        )
        items.append({"clip_id": cid, "path": str(pt_path), "latent_shape": [16, 3, 8, 8]})

    index_path = cache_dir / "index.json"
    index_path.write_text(
        json.dumps({"null_embedding": str(null_path), "count": len(items), "items": items}, indent=2),
        encoding="utf-8",
    )
    return index_path


def _decode_to_uint8(video: torch.Tensor) -> np.ndarray:
    arr = ((video[0].clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 3, 0).cpu().numpy()
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def run_overfit_test(
    config_path: Path,
    steps: int = 500,
    num_clips: int = 2,
    use_synthetic_cache: bool = False,
    vae_override: VideoVAEWrapper | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Train tiny YunMoDiT on 1-4 clips, sample from noise, and verify latent MSE + loss drop."""
    cfg = load_config(config_path)
    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed)

    out_dir = resolve_path(cfg["experiment"]["output_dir"]) / "overfit_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_synthetic_cache:
        index_path = _create_synthetic_overfit_cache(out_dir / "cache", num_clips=num_clips)
    else:
        data_cfg = load_config(resolve_path(cfg["data"]["data_config"]), required_sections=("paths",))
        index_path = resolve_path(data_cfg["paths"]["cache_index_path"])
        if not index_path.exists():
            logger.warning("Cache index %s not found; falling back to synthetic overfit cache.", index_path)
            index_path = _create_synthetic_overfit_cache(out_dir / "cache", num_clips=num_clips)

    # Zero caption dropout during overfit verification so conditioning is always present
    dataset = CachedLatentDataset(index_path=index_path, caption_dropout=0.0, max_clips=num_clips, seed=seed)
    metrics = train(config_path, max_steps_override=steps, dataset_override=dataset)

    ckpt_path = Path(metrics["last_checkpoint"])
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = YunMoDiT.from_config(cfg)
    model.load_state_dict(payload["model"])
    if "ema" in payload:
        ema = EMAModel(model, decay=float(cfg["training"].get("ema_decay", 0.95)))
        ema.load_state_dict(payload["ema"])
        ema.apply_to(model)
    model.eval()

    mses: list[float] = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        target_latent = sample["latent"].unsqueeze(0)
        text_emb = sample["text_emb"].unsqueeze(0)
        text_mask = sample["text_mask"].unsqueeze(0)

        gen = torch.Generator(device="cpu").manual_seed(seed + idx)
        pred_latent = euler_solve_minimal(
            model,
            shape=tuple(target_latent.shape),
            text_emb=text_emb,
            text_mask=text_mask,
            steps=int(cfg.get("sampling", {}).get("steps", 25)),
            device="cpu",
            generator=gen,
        )
        mse = float(torch.mean((pred_latent - target_latent) ** 2).item())
        mses.append(mse)

        if vae_override is not None:
            orig_vid = _decode_to_uint8(vae_override.decode(target_latent))
            pred_vid = _decode_to_uint8(vae_override.decode(pred_latent))
            side_by_side = np.concatenate([orig_vid, pred_vid], axis=2)
            encode_mp4(side_by_side, out_dir / f"{sample['clip_id']}_overfit.mp4", fps=int(cfg["data"].get("fps", 8)))

    mean_mse = sum(mses) / len(mses)
    history = metrics["loss_history"]
    init_loss = float(sum(history[: min(10, len(history))]) / max(1, min(10, len(history))))
    final_loss = float(sum(history[-min(20, len(history)) :]) / max(1, min(20, len(history))))
    loss_drop = init_loss / max(1e-8, final_loss)

    max_mse_thresh = float(cfg["training"].get("overfit_max_latent_mse", 0.08))
    min_drop_thresh = float(cfg["training"].get("overfit_min_loss_drop", 10.0))
    passed = (mean_mse <= max_mse_thresh) and (loss_drop >= min_drop_thresh)

    summary = {
        "passed": passed,
        "num_clips": len(dataset),
        "steps": steps,
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "loss_drop_factor": loss_drop,
        "mean_latent_mse": mean_mse,
        "per_clip_mse": mses,
    }
    logger.info(
        "Overfit Test %s | initial_loss=%.5f -> final_loss=%.5f (%.1fx drop) | mean_latent_mse=%.5f (thresh<=%.3f)",
        "PASSED" if passed else "FAILED",
        init_loss,
        final_loss,
        loss_drop,
        mean_mse,
        max_mse_thresh,
    )
    return passed, summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 5 tiny-model overfit verification.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--num-clips", type=int, default=2)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic tiny cached latents.")
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    passed, _ = run_overfit_test(
        args.config,
        steps=args.steps,
        num_clips=args.num_clips,
        use_synthetic_cache=args.synthetic,
    )
    raise SystemExit(0 if passed else 1)

