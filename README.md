# YunMo (云墨) — `yunmo-video`

> *"Ink and cloud, in motion."*

A text-to-video generation model for **anime / donghua (Chinese anime)** style, written from scratch in PyTorch.

## Pipeline
`raw video -> scene split + filtering -> captions -> cached VAE latents + text embeddings -> YunMo DiT (flow matching) -> Euler sampler -> Gradio demo`

## Quick Start (Windows PowerShell, CPU)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-cpu.txt
pip install -e .
.\run.bat smoke
.\run.bat test
```

## Phase 1: Data Pipeline
Place raw episodes under `data/raw/<source_id>/` and configure per-source `style_tag`, `license_note`, `exclude_ranges` (manual OP/ED/recap timestamps in seconds), `crop_override`, and `subtitle_region` in `configs/data.yaml`.

To test end-to-end without copyrighted videos using synthetic anime-like clips:
```powershell
.\run.bat synth
.\run.bat data
.\run.bat report
```
Outputs:
- Kept H.264 clips: `data/clips/`
- Metadata records (kept + rejected with `reject_reason`): `data/metadata/metadata.jsonl`
- Quality report & charts: `outputs/reports/phase1_report.md` and `outputs/reports/phase1_distributions.png`

## Requirements
- Python 3.11
- `ffmpeg` (`winget install Gyan.FFmpeg`)

## Licensing & Dataset Privacy
Code is licensed under the MIT License (see `LICENSE`). Anime/donghua source clips are copyrighted: keep raw and processed datasets private, record sources in metadata, and do not redistribute data or publish weights trained on copyrighted material without proper rights.
