"""Phase 7 evaluation report generator (Markdown + optional HTML + CSV human review)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from yunmo.models.dit import YunMoDiT
from yunmo.models.ema import EMAModel
from yunmo.models.text_encoder import TextEncoderWrapper
from yunmo.models.vae import VideoVAEWrapper
from yunmo.train.eval import compute_training_baseline, evaluate_model_on_prompts
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging
from yunmo.utils.seed import seed_everything

logger = get_logger("scripts.eval_report")

HUMAN_CSV_HEADERS = [
    "prompt_id",
    "category",
    "step",
    "character_consistency",
    "motion",
    "line_quality",
    "notes",
]


def ensure_human_review_csv(csv_path: Path, prompts: list[dict[str, Any]], step: int) -> list[dict[str, str]]:
    """Create human review CSV template if missing; return any scored rows."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=HUMAN_CSV_HEADERS)
            writer.writeheader()
            for p in prompts:
                writer.writerow(
                    {
                        "prompt_id": p["id"],
                        "category": p["category"],
                        "step": step,
                        "character_consistency": "",
                        "motion": "",
                        "line_quality": "",
                        "notes": "",
                    }
                )
        return []

    scored: list[dict[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if any(str(row.get(k, "")).strip() for k in ("character_consistency", "motion", "line_quality")):
                scored.append(row)
    return scored


def detect_regressions(current: dict[str, Any], previous: dict[str, Any] | None) -> list[str]:
    """Compare current aggregate metrics against previous checkpoint and list regressions."""
    if previous is None:
        return []
    regressions: list[str] = []
    if current["line_stability"] < previous["line_stability"] - 0.03:
        regressions.append(
            f"line_stability dropped: {previous['line_stability']:.4f} -> {current['line_stability']:.4f}"
        )
    if current["flicker_score"] > previous["flicker_score"] + 2.0:
        regressions.append(
            f"flicker_score increased: {previous['flicker_score']:.4f} -> {current['flicker_score']:.4f}"
        )
    if current["lab_mean_var"] > previous["lab_mean_var"] + 2.0:
        regressions.append(
            f"lab_mean_var increased: {previous['lab_mean_var']:.4f} -> {current['lab_mean_var']:.4f}"
        )
    return regressions


def generate_eval_report(
    model_config_path: Path,
    eval_config_path: Path,
    checkpoint: Path | None = None,
    max_prompts: int | None = None,
    emit_html: bool = False,
    vae_override: VideoVAEWrapper | None = None,
    text_encoder_override: TextEncoderWrapper | None = None,
) -> Path:
    """Evaluate checkpoint (or handle missing checkpoints), compare baseline/prev, and write report."""
    model_cfg = load_config(model_config_path)
    eval_cfg = load_config(eval_config_path, required_sections=("sampling", "thresholds", "prompts"))
    seed_everything(int(eval_cfg.get("seed", 42)))

    data_cfg_path = resolve_path(model_cfg["data"]["data_config"])
    data_cfg = load_config(data_cfg_path, required_sections=("paths",))
    reports_dir = resolve_path(data_cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = resolve_path(eval_cfg.get("eval_dir", "outputs/eval"))

    baseline = compute_training_baseline(data_cfg_path, thresholds=eval_cfg.get("thresholds"))
    ckpt_dir = resolve_path(model_cfg["experiment"]["checkpoint_dir"])
    ckpts = sorted(ckpt_dir.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime) if ckpt_dir.exists() else []

    target_ckpt: Path | None = checkpoint
    prev_ckpt: Path | None = None
    if target_ckpt is None and ckpts:
        target_ckpt = ckpts[-1]
        if len(ckpts) >= 2:
            prev_ckpt = ckpts[-2]

    lines = [
        "# YunMo Phase 7 Evaluation Report",
        "",
        "> [!IMPORTANT]",
        "> **Automated metrics are crude proxies only.** Temporal pixel diff, Canny edge IoU, and Lab variance cannot judge character identity, anatomy, or artistic appeal. **Human visual review decides quality.**",
        "",
    ]

    current_res: dict[str, Any] | None = None
    prev_res: dict[str, Any] | None = None
    step_num = 0

    if target_ckpt is None or not target_ckpt.exists():
        lines.extend(
            [
                "## Status: No Checkpoints Found",
                f"- Checked directory: `{ckpt_dir}`",
                "- Train a checkpoint first (Phase 5/9) and re-run `scripts/eval_report.py`.",
                "",
            ]
        )
    else:
        device = torch.device("cpu")
        payload = torch.load(target_ckpt, map_location=device, weights_only=False)
        step_num = int(payload.get("step", 0))
        model = YunMoDiT.from_config(model_cfg).to(device)
        model.load_state_dict(payload["model"])
        if "ema" in payload:
            ema = EMAModel(model)
            ema.load_state_dict(payload["ema"])
            ema.apply_to(model)

        vae = vae_override or VideoVAEWrapper.from_pretrained(
            pretrained_model=str(model_cfg["vae"]["pretrained_model"]),
            subfolder=str(model_cfg["vae"].get("subfolder", "vae")),
            device="cpu",
        )
        text_enc = text_encoder_override or TextEncoderWrapper.from_pretrained(
            pretrained_model=str(model_cfg["text_encoder"]["pretrained_model"]),
            max_length=int(model_cfg["text_encoder"].get("max_length", 77)),
            device="cpu",
        )

        current_res = evaluate_model_on_prompts(
            model=model,
            model_cfg=model_cfg,
            eval_cfg=eval_cfg,
            out_dir=eval_dir,
            step=step_num,
            vae=vae,
            text_enc=text_enc,
            device=device,
            max_prompts=max_prompts,
        )

        # Load previous step's cached eval_metrics.json if available
        if prev_ckpt is not None:
            prev_payload = torch.load(prev_ckpt, map_location="cpu", weights_only=False)
            prev_step = int(prev_payload.get("step", 0))
            prev_json = eval_dir / f"step_{prev_step:07d}" / "eval_metrics.json"
            if prev_json.exists():
                prev_res = json.loads(prev_json.read_text(encoding="utf-8"))

        agg = current_res["aggregate"]
        mem = current_res["memorization"]
        lines.extend(
            [
                f"## Checkpoint Summary (`{target_ckpt.name}`, step `{step_num}`)",
                "",
                "| Source | Pixel Diff | Flicker Score | Line Stability | Lab Var | Held Pose Ratio | Motion Mean |",
                "|---|---:|---:|---:|---:|---:|---:|",
                f"| **Current (step {step_num})** | {agg['pixel_diff_mean']:.3f} | {agg['flicker_score']:.3f} | {agg['line_stability']:.4f} | {agg['lab_mean_var']:.3f} | {agg['held_pose_ratio']:.3f} | {agg['motion_mean']:.3f} |",
            ]
        )
        if prev_res is not None:
            pa = prev_res["aggregate"]
            lines.append(
                f"| Previous (step {prev_res['step']}) | {pa['pixel_diff_mean']:.3f} | {pa['flicker_score']:.3f} | {pa['line_stability']:.4f} | {pa['lab_mean_var']:.3f} | {pa['held_pose_ratio']:.3f} | {pa['motion_mean']:.3f} |"
            )
        if baseline is not None:
            lines.append(
                f"| Training Baseline (real) | {baseline['pixel_diff_mean']:.3f} | {baseline['flicker_score']:.3f} | {baseline['line_stability']:.4f} | {baseline['lab_mean_var']:.3f} | {baseline['held_pose_ratio']:.3f} | {baseline['motion_mean']:.3f} |"
            )

        lines.extend(
            [
                "",
                "## Memorization Check",
                f"- **Min NN Latent MSE:** `{mem['min_nn_mse']:.5f}`",
                f"- **Mean NN Latent MSE:** `{mem['mean_nn_mse']:.5f}`",
                f"- **Near-copy fraction:** `{mem['near_copy_fraction'] * 100:.1f}%`",
                "",
                "## Regressions vs Previous Checkpoint",
            ]
        )
        regs = detect_regressions(agg, prev_res["aggregate"] if prev_res else None)
        if regs:
            for r in regs:
                lines.append(f"- {r}")
        else:
            lines.append("- None detected (or no previous evaluated checkpoint).")

        lines.extend(["", "## Contact Sheet", f"![Step {step_num} Contact Sheet]({current_res['contact_sheet']})", ""])

    if current_res is None and baseline is not None:
        lines.extend(
            [
                "## Training Baseline (Real Clips)",
                f"- **Clips evaluated:** {baseline['count']}",
                f"- **Line stability:** {baseline['line_stability']:.4f}",
                f"- **Held-pose ratio:** {baseline['held_pose_ratio']:.3f}",
                f"- **Motion mean:** {baseline['motion_mean']:.3f}",
                "",
            ]
        )

    csv_path = resolve_path(eval_cfg.get("human_review_csv", "outputs/reports/human_review.csv"))
    scored_rows = ensure_human_review_csv(csv_path, eval_cfg["prompts"], step=step_num)
    lines.extend(["## Human Review Scores", f"- Review CSV template: `{csv_path}`"])
    if scored_rows:
        lines.extend(["", "| Prompt | Step | Character | Motion | Line Quality | Notes |", "|---|---:|---:|---:|---:|---|"])
        for row in scored_rows:
            lines.append(
                f"| `{row['prompt_id']}` | {row['step']} | {row['character_consistency']} | {row['motion']} | {row['line_quality']} | {row['notes']} |"
            )
    else:
        lines.append("- No human scores filled yet. Score `1-5` in the CSV and re-run to merge.")

    report_md = reports_dir / "eval_report.md"
    md_text = "\n".join(lines) + "\n"
    report_md.write_text(md_text, encoding="utf-8")
    logger.info("Saved evaluation report to %s", report_md)

    if emit_html:
        html_path = reports_dir / "eval_report.html"
        html_path.write_text(f"<html><body><pre>{md_text}</pre></body></html>", encoding="utf-8")

    return report_md


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate Phase 7 anime evaluation report.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--html", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    generate_eval_report(
        model_config_path=args.config,
        eval_config_path=args.eval_config,
        checkpoint=args.checkpoint,
        max_prompts=args.max_prompts,
        emit_html=args.html,
    )

