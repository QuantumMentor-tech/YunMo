"""Phase 5 flow-matching training engine for YunMo DiT."""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
import torch
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter

from yunmo.data.dataset import CachedLatentDataset, create_dataloader
from yunmo.models.dit import YunMoDiT
from yunmo.models.ema import EMAModel
from yunmo.models.flow import flow_matching_loss
from yunmo.models.profile import format_profile_table, profile_model
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging
from yunmo.utils.seed import seed_everything

logger = get_logger("train.train")


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    schedule_type: str = "constant",
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear warmup + constant or cosine decay LR scheduler."""
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if schedule_type == "constant":
            return 1.0
        if schedule_type == "cosine":
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"Unsupported lr_schedule '{schedule_type}'. Expected 'constant' or 'cosine'.")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _capture_rng_states(
    dataset: Dataset[Any] | None = None,
    loader_gen: torch.Generator | None = None,
) -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    if dataset is not None and hasattr(dataset, "rng"):
        states["dataset_rng"] = dataset.rng.getstate()  # type: ignore[attr-defined]
    if loader_gen is not None:
        states["loader_gen"] = loader_gen.get_state()
    return states


def _restore_rng_states(
    states: dict[str, Any],
    dataset: Dataset[Any] | None = None,
    loader_gen: torch.Generator | None = None,
) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(states["torch"])
    if "torch_cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["torch_cuda"])
    if "dataset_rng" in states and dataset is not None and hasattr(dataset, "rng"):
        dataset.rng.setstate(states["dataset_rng"])  # type: ignore[attr-defined]
    if "loader_gen" in states and loader_gen is not None:
        loader_gen.set_state(states["loader_gen"])


def save_checkpoint(
    ckpt_dir: Path,
    step: int,
    model: YunMoDiT,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    dataset: Dataset[Any] | None,
    cfg: dict[str, Any],
    keep_last_k: int = 3,
    epoch: int = 0,
    batch_in_epoch: int = 0,
) -> Path:
    """Atomically save a full training checkpoint and prune older ones beyond ``keep_last_k``."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target = ckpt_dir / f"ckpt_step_{step:07d}.pt"
    tmp_target = ckpt_dir / f"ckpt_step_{step:07d}.pt.tmp"

    payload = {
        "step": step,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_states": _capture_rng_states(dataset),
        "config": cfg,
    }
    torch.save(payload, tmp_target)
    os.replace(tmp_target, target)

    if keep_last_k > 0:
        existing = sorted(ckpt_dir.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime)
        for old in existing[:-keep_last_k]:
            if old != target:
                old.unlink(missing_ok=True)

    return target


def load_checkpoint(
    ckpt_path: Path,
    model: YunMoDiT,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    dataset: Dataset[Any] | None,
    device: torch.device,
) -> tuple[int, int, int]:
    """Load checkpoint and restore model, EMA, optimizer, scheduler, scaler, and RNG states."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    ema.load_state_dict(payload["ema"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if "rng_states" in payload:
        _restore_rng_states(payload["rng_states"], dataset=dataset)
    return int(payload["step"]), int(payload.get("epoch", 0)), int(payload.get("batch_in_epoch", 0))


def _resolve_resume_path(resume: str | Path | None, ckpt_dir: Path) -> Path | None:
    if resume is None:
        return None
    if str(resume).lower() == "latest":
        ckpts = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir} for --resume latest")
        return ckpts[-1]
    path = Path(resume)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def train(
    config_path: Path,
    resume: str | Path | None = None,
    fp32_override: bool = False,
    max_steps_override: int | None = None,
    dataset_override: CachedLatentDataset | None = None,
    eval_callback: Callable[[int, YunMoDiT, EMAModel], None] | None = None,
) -> dict[str, Any]:
    """Run YunMo flow-matching training loop and return run metrics."""
    cfg = load_config(config_path)
    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed)

    hw_cfg = cfg["hardware"]
    req_device = str(hw_cfg["device"])
    if req_device == "auto":
        req_device = "cuda" if torch.cuda.is_available() else "cpu"
    if req_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config requests device='cuda', but CUDA is not available.")
    device = torch.device(req_device)

    precision = "fp32" if (device.type == "cpu" or fp32_override) else str(hw_cfg.get("precision", "fp32"))
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"Unsupported precision '{precision}'. Only 'fp32' and 'fp16' are supported (never bf16).")
    use_fp16 = precision == "fp16" and device.type == "cuda"

    if dataset_override is not None:
        dataset = dataset_override
    else:
        data_cfg = load_config(resolve_path(cfg["data"]["data_config"]), required_sections=("paths",))
        index_path = resolve_path(data_cfg["paths"]["cache_index_path"])
        dataset = CachedLatentDataset(
            index_path=index_path,
            caption_dropout=float(cfg["text_encoder"].get("caption_dropout", 0.1)),
            max_clips=cfg["data"].get("max_clips"),
            seed=seed,
        )

    sample_latent_shape = tuple(int(d) for d in dataset[0]["latent"].shape)
    batch_size = int(cfg["data"].get("batch_size", 1))
    profile = profile_model(cfg, batch_size=batch_size, latent_shape=sample_latent_shape, precision=precision)  # type: ignore[arg-type]
    logger.info("Pre-training resource estimate:\n%s", format_profile_table([profile]))

    loader = create_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=int(hw_cfg.get("num_workers", 0)),
        shuffle=True,
        seed=seed,
    )
    loader_gen = loader.generator

    model = YunMoDiT.from_config(cfg).to(device)
    t_cfg = cfg["training"]
    ema = EMAModel(model, decay=float(t_cfg.get("ema_decay", 0.999)))

    betas_raw = t_cfg.get("betas", [0.9, 0.999])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        betas=(float(betas_raw[0]), float(betas_raw[1])),
    )

    total_steps = int(max_steps_override or t_cfg["steps"])
    scheduler = build_lr_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=int(t_cfg.get("warmup_steps", 0)),
        schedule_type=str(t_cfg.get("lr_schedule", "constant")),
    )
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None

    ckpt_dir = resolve_path(cfg["experiment"]["checkpoint_dir"])
    log_dir = resolve_path(cfg["experiment"]["log_dir"])
    writer = SummaryWriter(log_dir=str(log_dir))

    start_step = 0
    epoch = 0
    batch_in_epoch = 0
    resume_path = _resolve_resume_path(resume, ckpt_dir)
    if resume_path is not None:
        start_step, epoch, batch_in_epoch = load_checkpoint(
            resume_path, model, ema, optimizer, scheduler, scaler, dataset, device
        )
        logger.info("Resumed training from %s at step %d", resume_path, start_step)

    grad_accum = max(1, int(cfg["data"].get("grad_accum_steps", 1)))
    max_grad_norm = float(t_cfg.get("max_grad_norm", 1.0))
    logit_mean = float(t_cfg.get("logit_normal_mean", 0.0))
    logit_std = float(t_cfg.get("logit_normal_std", 1.0))
    flow_shift = float(t_cfg.get("flow_shift", 1.0))
    max_consec_nan = int(t_cfg.get("max_consecutive_nan", 5))
    keep_last_k = int(t_cfg.get("keep_last_k", 3))
    log_every = int(t_cfg.get("log_every", 10))
    save_every = int(t_cfg.get("save_every", 100))
    eval_every = int(t_cfg.get("eval_every", 100))

    model.train()
    if loader_gen is not None:
        loader_gen.manual_seed(seed + epoch)
    data_iter = iter(loader)
    if resume_path is not None and batch_in_epoch > 0:
        # Advance data_iter to exact batch position without perturbing dataset.rng
        saved_ds_rng = dataset.rng.getstate() if hasattr(dataset, "rng") else None  # type: ignore[attr-defined]
        for _ in range(batch_in_epoch):
            try:
                next(data_iter)
            except StopIteration:
                break
        if saved_ds_rng is not None:
            dataset.rng.setstate(saved_ds_rng)  # type: ignore[attr-defined]

    consecutive_nan = 0
    loss_history: list[float] = []
    last_ckpt: Path | None = None
    step = start_step

    try:
        for step in range(start_step + 1, total_steps + 1):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            nan_detected = False

            for _ in range(grad_accum):
                try:
                    batch = next(data_iter)
                    batch_in_epoch += 1
                except StopIteration:
                    epoch += 1
                    batch_in_epoch = 1
                    if loader_gen is not None:
                        loader_gen.manual_seed(seed + epoch)
                    data_iter = iter(loader)
                    batch = next(data_iter)

                x0 = batch["latent"].to(device)
                text_emb = batch["text_emb"].to(device)
                text_mask = batch["text_mask"].to(device)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    loss, _ = flow_matching_loss(
                        model,
                        x0,
                        text_emb,
                        text_mask,
                        logit_mean=logit_mean,
                        logit_std=logit_std,
                        shift=flow_shift,
                    )
                    scaled_loss = loss / float(grad_accum)

                if not torch.isfinite(loss):
                    nan_detected = True
                    break

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accum_loss += float(loss.item()) / float(grad_accum)

            if nan_detected:
                consecutive_nan += 1
                logger.warning("NaN/Inf loss at step %d (%d/%d consecutive).", step, consecutive_nan, max_consec_nan)
                optimizer.zero_grad(set_to_none=True)
                if consecutive_nan >= max_consec_nan:
                    raise RuntimeError(f"Halting training after {consecutive_nan} consecutive NaN/Inf steps.")
                continue

            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
            if not math.isfinite(grad_norm):
                consecutive_nan += 1
                logger.warning("NaN/Inf grad_norm at step %d (%d/%d consecutive).", step, consecutive_nan, max_consec_nan)
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.update()
                if consecutive_nan >= max_consec_nan:
                    raise RuntimeError(f"Halting training after {consecutive_nan} consecutive NaN/Inf steps.")
                continue

            consecutive_nan = 0
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            ema.update(model)

            loss_history.append(accum_loss)
            dt = max(1e-6, time.perf_counter() - t0)
            lr_now = float(scheduler.get_last_lr()[0])
            rss_gb = psutil.Process().memory_info().rss / (1024**3)

            writer.add_scalar("train/loss", accum_loss, step)
            writer.add_scalar("train/lr", lr_now, step)
            writer.add_scalar("train/grad_norm", grad_norm, step)
            writer.add_scalar("train/rss_gb", rss_gb, step)

            if step % log_every == 0 or step == start_step + 1 or step == total_steps:
                logger.info(
                    "step %d/%d | loss=%.5f | lr=%.2e | grad_norm=%.3f | %.2f steps/s | rss=%.2f GB",
                    step,
                    total_steps,
                    accum_loss,
                    lr_now,
                    grad_norm,
                    1.0 / dt,
                    rss_gb,
                )

            if step % save_every == 0 or step == total_steps:
                last_ckpt = save_checkpoint(
                    ckpt_dir, step, model, ema, optimizer, scheduler, scaler, dataset, cfg, keep_last_k, epoch=epoch, batch_in_epoch=batch_in_epoch
                )
                logger.info("Saved checkpoint: %s", last_ckpt)

            if eval_callback is not None and (step % eval_every == 0 or step == total_steps):
                eval_callback(step, model, ema)
    except KeyboardInterrupt:
        logger.warning("Ctrl+C received at step %d; saving emergency checkpoint...", step)
        last_ckpt = save_checkpoint(
            ckpt_dir, step, model, ema, optimizer, scheduler, scaler, dataset, cfg, keep_last_k, epoch=epoch, batch_in_epoch=batch_in_epoch
        )
        logger.info("Saved emergency checkpoint: %s", last_ckpt)
    finally:
        writer.close()

    return {
        "final_step": step,
        "initial_loss": loss_history[0] if loss_history else None,
        "final_loss": loss_history[-1] if loss_history else None,
        "loss_history": loss_history,
        "last_checkpoint": str(last_ckpt) if last_ckpt else None,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for YunMo training."""
    parser = argparse.ArgumentParser(description="Train YunMo DiT with flow matching.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'latest'.")
    parser.add_argument("--fp32", action="store_true", help="Force fp32 even on CUDA.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override total training steps.")
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    train(
        config_path=args.config,
        resume=args.resume,
        fp32_override=args.fp32,
        max_steps_override=args.max_steps,
    )

