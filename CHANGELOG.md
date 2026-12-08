# Changelog

All notable changes to **YunMo (云墨)** (`yunmo-video`) are documented here.

## [0.1.0] - 2026-12-09
### Added
- **Phase 0 (Foundation):** Python 3.11 `.venv`, CPU/GPU requirements, YAML config system (`configs/tiny.yaml`, `small.yaml`, `base.yaml`, `data.yaml`), structured logging, deterministic seeding, and `scripts/smoke_test.py`.
- **Phase 1 (Data Pipeline):** PyAV probing, PySceneDetect (`ContentDetector` / `AdaptiveDetector`) with manual OP/ED `exclude_ranges` and second-pass internal cut check, anime filters (`unique_frame_ratio`, `motion_score`, `static_flag`, `flash_flag`, `black_bar_crop`, `subtitle_score`, `watermark_score`), pHash deduplication, H.264 MP4 export, `scripts/make_synthetic_videos.py`, and `scripts/data_report.py`.
- **Phase 2 (Captioning):** Pluggable VLM API captioners (`DummyCaptioner`, `GeminiCaptioner`, `ClaudeCaptioner`, `OpenAICompatibleCaptioner`), versioned `configs/caption_prompt.yaml`, JSON validation + repair retry, exponential backoff, per-clip caching, `--dry-run`, `--confirm`, and `scripts/review_captions.py`.
- **Phase 3 (Latent Caching):** Selected `AutoencoderKLCogVideoX` (`THUDM/CogVideoX-2b`), implemented `VideoVAEWrapper` (tiling/slicing/4k+1), `TextEncoderWrapper` (`google/mt5-small` + null CFG embedding), `cache_latents.py`, and `scripts/vae_check.py`.
- **Phase 4 (Model Architecture):** `YunMoDiT` (3D patch embed, 3D RoPE, `adaLN-Zero`, factorized/full attention, QK-RMSNorm + PyTorch SDPA, cross-attention, gradient checkpointing) and `yunmo/models/profile.py` (`tiny` 14.18M, `small` 69.80M, `base` 130.21M).
- **Phase 5 (Training Engine):** Rectified flow objective (`flow.py`), `EMAModel`, `CachedLatentDataset` with 10% CFG dropout, resumable training loop (`train.py`) with TensorBoard, NaN guard, atomic checkpoints, and passing CPU `scripts/overfit_test.py`.
- **Phase 6 (Sampling & Inference):** Euler/Heun ODE sampler (`sampler.py`) with CFG, CLI `yunmo/sample/generate.py` with sidecar JSON reproducibility, safety rails, and `scripts/benchmark_sampling.py`.
- **Phase 7 (Evaluation):** Fixed 16-prompt bilingual `configs/eval.yaml`, anime metrics (`yunmo/eval/metrics.py`), `PeriodicEvalCallback`, `scripts/eval_report.py` with baseline comparison and `human_review.csv`.
- **Phase 8 (Demo & Docs):** Gradio demo UI (`yunmo/app/demo.py`), `docs/ARCHITECTURE.md`, `docs/DATA.md`, `docs/TRAINING_ON_1660.md`, `docs/TROUBLESHOOTING.md`, `scripts/check.ps1`, and `requirements-lock.txt`.
