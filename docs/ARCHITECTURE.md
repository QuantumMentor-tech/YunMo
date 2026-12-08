# YunMo Architecture

## End-to-End Pipeline
```text
Raw Video (.mp4/.mkv)
  └─> [Phase 1] PySceneDetect + Manual OP/ED Exclude + Anime Filters + pHash Dedup
        └─> [Phase 2] Pluggable VLM API Captioner (EN + ZH + Booru Tags)
              └─> [Phase 3] Frozen CogVideoX VAE (8x spatial, 4x temporal, tiling) + Frozen mT5-small
                    └─> [Phase 4-5] YunMoDiT + Rectified Flow Matching + EMA
                          └─> [Phase 6] Euler / Heun ODE Sampler + CFG
                                └─> [Phase 7-8] Anime Eval Suite & Gradio Demo
```

## Tensor Shapes (`tiny`: `64x64x9`, `small`: `128x128x17`)
- **Input video clip:** `(B, 3, T, H, W)` in `[-1, 1]` where `T = 4k + 1` (e.g. `9` or `17`).
- **CogVideoX VAE latent:** `(B, 16, T_lat, H_lat, W_lat)` where `T_lat = (T - 1) // 4 + 1`, `H_lat = H // 8`, `W_lat = W // 8`.
  - `64x64x9` -> `(B, 16, 3, 8, 8)`
  - `128x128x17` -> `(B, 16, 5, 16, 16)`
- **Patchified DiT tokens (`patch_size=(1, 2, 2)`):** `(B, T'*H'*W', D)` where `H'=H_lat//2`, `W'=W_lat//2`.
- **Text embeddings (`google/mt5-small`):** `(B, 77, 512)` + boolean/int mask `(B, 77)`.
- **Predicted velocity:** `(B, 16, T_lat, H_lat, W_lat)`.

## Model Configurations
| Config | Hidden | Depth | Heads | Params | Target Hardware |
|---|---:|---:|---:|---:|---|
| `tiny` | 256 | 8 | 4 | 14.18M | CPU debug & overfit |
| `small` | 512 | 10 | 8 | 69.80M | GTX 1660 (6 GB) |
| `base` | 640 | 12 | 10 | 130.21M | GTX 1660 (ckpt) / Cloud GPU |

## Design Choices
1. **Factorized Spatio-Temporal Attention:** Splits spatial `(B*T', H'*W', D)` and temporal `(B*H'*W', T', D)` attention for lower memory and faster CPU/6 GB GPU execution, with a config switch for `full` 3D attention.
2. **3D RoPE (`rope_3d`):** Splits `head_dim` across `(t, h, w)` so models trained at `64x64` or `128x128` generalize across variable `(T, H, W)` shapes.
3. **QK-RMSNorm + PyTorch SDPA:** Prevents attention logit explosion in `fp16` on Turing (GTX 1660) without requiring `flash-attn` or `triton` on Windows.
4. **Rectified Flow (`v = noise - x0`):** Straighter ODE trajectories enable clean 20–30 step Euler sampling.
