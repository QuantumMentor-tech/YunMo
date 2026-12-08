# YunMo Data Pipeline & Licensing

## Pipeline Overview
1. Place raw videos under `data/raw/<source_id>/`.
2. Register each `source_id` in `configs/data.yaml` with `style_tag`, `license_note`, manual `exclude_ranges` (OP/ED/recap/credits in seconds), optional `crop_override`, and `subtitle_region`.
3. Run `.\run.bat data` (`python -m yunmo.data.build_dataset --config configs\data.yaml`).
4. Inspect `outputs/reports/phase1_report.md` via `.\run.bat report`.

## Filtering Rationale (Anime / Donghua)
- **Duplicate frames (`unique_frame_ratio`):** Anime uses limited animation ("on twos/threes"); static title cards and still holds are rejected while genuine twos/threes pass.
- **Second-pass cut verification (`has_internal_cut`):** Anime has frequent hard cuts; every extracted segment is re-checked frame-by-frame so no shot boundary remains inside a clip.
- **Black bars (`black_bar_crop`):** Auto-crops top/bottom letterbox or side pillarbox bars before square center-cropping.
- **Burned-in subtitles (`subtitle_score`) & corner watermarks (`watermark_score`):** Donghua rips commonly embed hardsubs and TV/platform logos; both are scored and rejected with explicit reasons.
- **Near-duplicate removal (`dedup.py`):** Perceptual hashing (`pHash` Hamming distance) prevents recurring stock shots from dominating training.

## Metadata Schema (`data/metadata/metadata.jsonl`)
One JSON object per line containing:
`id`, `source_id`, `style_tag`, `src_start`, `src_end`, `n_frames`, `fps`, `width`, `height`, `unique_frame_ratio`, `motion_score`, `static_flag`, `flash_flag`, `black_bar_crop`, `subtitle_score`, `watermark_score`, `phash`, `status` (`kept` / `rejected`), `reject_reason`, `license_note`, plus merged Phase 2 caption fields (`caption_en`, `caption_zh`, `tags`, `camera`, `motion_level`, `num_characters`, `has_text`, `quality`).

Rejected clips are **never silently deleted** from metadata.

## Licensing & Privacy
- Anime and donghua source material is copyrighted.
- Keep `data/` private (gitignored), document every source in `license_note`, and do not redistribute raw/processed datasets or publish weights trained on copyrighted clips without proper rights.
- Phase 2 API captioning sends 4 sampled frames per kept clip to a third-party VLM API; an explicit `--confirm` flag is required for non-dummy backends.
