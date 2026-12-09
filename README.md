# YunMo (云墨) — `yunmo-video`

> *"Ink and cloud, in motion."*

A text-to-video generation model for **anime / donghua (Chinese anime)** style, written from scratch in PyTorch.

## Features
- **Anime-Aware Data Pipeline:** PySceneDetect shot splitting with manual OP/ED/recap exclusion, second-pass internal cut verification, duplicate-frame ratio, auto-letterbox cropping, persistent-edge subtitle & corner-watermark scoring, and pHash deduplication.
- **Bilingual + Tag Captioning:** Pluggable VLM API backends (`gemini`, `claude`, `openai`, `dummy`) producing English, Simplified Chinese, and booru-style tags with JSON repair and caching.
- **Latent & Embedding Caching:** Frozen `AutoencoderKLCogVideoX` (`THUDM/CogVideoX-2b`) with tiling/slicing and `google/mt5-small` text embeddings cached in `fp16`, plus automated anime line-art & color-shift verification.
- **YunMo DiT:** 3D patch embedding, 3D RoPE, `adaLN-Zero`, factorized spatio-temporal attention, QK-RMSNorm (`F.scaled_dot_product_attention`), cross-attention, and `tiny` (14.18M) / `small` (69.80M) / `base` (130.21M) configs.
- **Flow Matching & Sampling:** Rectified flow training with logit-normal timesteps, EMA, atomic resume, Euler/Heun ODE solvers with CFG, evaluation suite, and Gradio demo UI.

## Setup (Windows PowerShell)
```powershell
# 1. Install ffmpeg (required for smoke test and external video tooling)
winget install Gyan.FFmpeg

# 2. Create Python 3.11 virtual environment and install CPU dependencies
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-cpu.txt
pip install -e . --no-deps

# 3. Verify environment and run quality gate
.\scripts\check.ps1
```

## Quick Start & How to Run

### 1. Activate the Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Run Tests & Quality Gate
```powershell
# Run full pytest suite (51 tests)
.\run.bat test

# Or run the full quality gate (lint + pytest + smoke test)
powershell -ExecutionPolicy Bypass -File .\scripts\check.ps1
```

### 3. Data Pipeline & Captioning (Phases 1–2)
```powershell
# Generate 5 synthetic anime test clips, split/filter/dedup, and build report
.\run.bat synth
.\run.bat data
.\run.bat report

# Caption kept clips (uses DummyCaptioner offline by default)
.\run.bat caption
.\run.bat review-captions
```
*(For real anime/donghua videos, place them in `data\raw\<source_id>\`, register them in `configs\data.yaml`, and set `$env:YUNMO_CAPTION_API_KEY` before running `python -m yunmo.data.caption --config configs\data.yaml --confirm`.)*

### 4. Latent Caching & VAE Line-Art Check (Phase 3)
*(Downloads `THUDM/CogVideoX-2b` VAE and `google/mt5-small` from Hugging Face on first run.)*
```powershell
.\run.bat cache
.\run.bat vae-check
```

### 5. Training & Overfit Verification (Phase 5)
```powershell
# Run the 500-step CPU overfit test (saves checkpoints\tiny\ckpt_step_0000500.pt)
.\run.bat overfit

# Or train on your cached dataset (data\cache\index.json)
python -m yunmo.train.train --config configs\tiny.yaml

# Resume an interrupted training run
python -m yunmo.train.train --config configs\tiny.yaml --resume latest
```

### 6. Generate Videos (CLI & Gradio Web UI)
**CLI:**
```powershell
python -m yunmo.sample.generate --config configs\tiny.yaml --prompt "1girl, long black hair, hanfu, moonlight" --frames 9 --height 64 --width 64 --steps 20 --gif
```
Outputs (`.mp4`, optional `.gif`, and `.json` sidecar) are saved to `outputs\tiny\samples\`.

**Gradio Web UI (localhost only):**
```powershell
python -m yunmo.app.demo --config configs\tiny.yaml
```
Then open `http://127.0.0.1:7860` in your browser.

### 7. Evaluation Report (Phase 7)
```powershell
python scripts\eval_report.py --config configs\tiny.yaml --eval-config configs\eval.yaml --html
```
Saves `outputs\reports\eval_report.md` (and `.html`) plus `outputs\reports\human_review.csv`.

## Folder Map
```text
yunmo-video/
  configs/        YAML configs (tiny, small, base, data, caption_prompt, eval)
  yunmo/
    app/          Gradio local demo UI (demo.py)
    data/         Scene split, filtering, dedup, captioning, caching, dataset
    eval/         Anime temporal/line/color/memorization metrics
    models/       Video VAE, text encoder, YunMoDiT, flow matching, EMA, profiler
    sample/       Euler/Heun CFG sampler and CLI generator
    train/        Resumable training loop and periodic eval callback
    utils/        Config loader, logging, deterministic seeding
  scripts/        Smoke test, synthetic data, reports, overfit, benchmark, check.ps1
  tests/          Pytest unit & integration suite
  docs/           Architecture, data guide, GTX 1660 checklist, troubleshooting
```

## Documentation
- [Architecture](docs/ARCHITECTURE.md)
- [Data Pipeline & Licensing](docs/DATA.md)
- [Model & VAE Decisions](docs/DECISIONS.md)
- [Training on GTX 1660 (6 GB)](docs/TRAINING_ON_1660.md)
- [Windows Troubleshooting](docs/TROUBLESHOOTING.md)
- [Changelog](CHANGELOG.md)
