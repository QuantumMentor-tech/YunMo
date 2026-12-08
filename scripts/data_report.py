"""Generate Phase 1 data-quality Markdown report and PNG distribution charts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from yunmo.data.build_dataset import load_existing_metadata
from yunmo.utils.config import load_config, resolve_path
from yunmo.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.data_report")


def generate_report(metadata_path: Path, reports_dir: Path) -> Path:
    """Create Markdown summary and PNG charts from ``metadata.jsonl``."""
    records = load_existing_metadata(metadata_path)
    if not records:
        raise RuntimeError(f"No metadata records found at {metadata_path}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    total = len(records)
    kept = [r for r in records if r.get("status") == "kept"]
    rejected = [r for r in records if r.get("status") == "rejected"]
    reasons = Counter(str(r.get("reject_reason") or "unspecified") for r in rejected)

    durations = [float(r["src_end"]) - float(r["src_start"]) for r in records]
    motions = [float(r["motion_score"]) for r in records]
    unique_ratios = [float(r["unique_frame_ratio"]) for r in records]

    # Chart 1: Rejection reasons + Distributions
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("YunMo Phase 1 Data Quality Report", fontsize=14)

    # Rejection reasons bar chart
    ax = axes[0, 0]
    if reasons:
        ax.barh(list(reasons.keys()), list(reasons.values()), color="#d95f5f")
    else:
        ax.text(0.5, 0.5, "No rejected clips", ha="center", va="center")
    ax.set_title("Rejection Reasons Breakdown")
    ax.set_xlabel("Clip Count")

    # Duration histogram
    ax = axes[0, 1]
    ax.hist(durations, bins=min(15, max(5, len(durations))), color="#4c78a8", edgecolor="white")
    ax.set_title("Clip Duration Distribution (s)")
    ax.set_xlabel("Seconds")
    ax.set_ylabel("Count")

    # Motion score histogram
    ax = axes[1, 0]
    ax.hist(motions, bins=min(15, max(5, len(motions))), color="#72b7b2", edgecolor="white")
    ax.set_title("Motion Score Distribution")
    ax.set_xlabel("Motion Score")
    ax.set_ylabel("Count")

    # Unique frame ratio distribution
    ax = axes[1, 1]
    ax.hist(unique_ratios, bins=min(15, max(5, len(unique_ratios))), range=(0.0, 1.0), color="#54a24b", edgecolor="white")
    ax.set_title("Unique-Frame Ratio Distribution")
    ax.set_xlabel("Unique Frame Ratio")
    ax.set_ylabel("Count")

    plt.tight_layout()
    chart_path = reports_dir / "phase1_distributions.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    # Markdown report
    lines = [
        "# YunMo Phase 1 Data Quality Report",
        "",
        f"- **Metadata file:** `{metadata_path}`",
        f"- **Total candidate clips:** {total}",
        f"- **Kept clips:** {len(kept)} ({(len(kept) / total) * 100:.1f}%)",
        f"- **Rejected clips:** {len(rejected)} ({(len(rejected) / total) * 100:.1f}%)",
        "",
        "## Rejection Reasons",
        "",
        "| Reason | Count |",
        "|---|---:|",
    ]
    if reasons:
        for reason, count in reasons.most_common():
            lines.append(f"| `{reason}` | {count} |")
    else:
        lines.append("| *(none)* | 0 |")

    lines.extend(
        [
            "",
            "## Summary Statistics",
            "",
            f"- **Duration (s):** min={min(durations):.2f}, max={max(durations):.2f}, mean={sum(durations)/len(durations):.2f}",
            f"- **Motion score:** min={min(motions):.2f}, max={max(motions):.2f}, mean={sum(motions)/len(motions):.2f}",
            f"- **Unique-frame ratio:** min={min(unique_ratios):.2f}, max={max(unique_ratios):.2f}, mean={sum(unique_ratios)/len(unique_ratios):.2f}",
            "",
            "## Charts",
            "",
            f"![Phase 1 Distributions]({chart_path.name})",
            "",
        ]
    )

    report_path = reports_dir / "phase1_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved report to %s and chart to %s", report_path, chart_path)
    return report_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate Phase 1 data-quality report.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level="INFO")
    args = parse_args()
    cfg = load_config(args.config, required_sections=("paths",))
    generate_report(
        metadata_path=resolve_path(cfg["paths"]["metadata_path"]),
        reports_dir=resolve_path(cfg["paths"]["reports_dir"]),
    )

