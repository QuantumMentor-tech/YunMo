# Architecture Decisions — YunMo (云墨)

## Phase 3: Video VAE Selection

### Candidates Verified in `diffusers==0.32.2`

*(Note: `AutoencoderKLWan` is not present in `diffusers==0.32.2`.)*

| Metric | `AutoencoderKLCogVideoX` (`THUDM/CogVideoX-2b`) | `AutoencoderKLHunyuanVideo` | `AutoencoderKLLTXVideo` |
|---|---:|---:|---:|
| **License** | Apache-2.0 | Tencent Hunyuan Community | LTX-Video Open Model |
| **Parameters** | **215.58M** | 246.48M | 419.19M |
| **Latent Channels** | 16 | 16 | 128 |
| **Spatial Compression** | 8x | 8x | 32x |
| **Temporal Compression** | 4x | 4x | 8x |
| **Frame-Count Rule** | `4k + 1` (e.g. 9, 17) | `4k + 1` (e.g. 9, 17) | `8k + 1` (e.g. 9, 17) |
| **Latent Shape (`128x128x17`)** | `(1, 16, 5, 16, 16)` | `(1, 16, 5, 16, 16)` | `(1, 128, 3, 4, 4)` |
| **Scaling / Shift Factor** | `1.15258426` / `None` | `0.476986` / `None` | `1.0` / `None` |
| **Tiling & Slicing** | Yes / Yes | Yes / Yes | Yes / Yes |
| **CPU RSS (`128x128x17`, fp32)** | ~2.79 GB peak RSS | ~1.80–2.4 GB RSS | ~2.22 GB RSS |

### Decision
**Selected:** `AutoencoderKLCogVideoX` (`THUDM/CogVideoX-2b`, `subfolder="vae"`).

**Why:**
1. **Lightest model (`215.58M` params)** and Apache-2.0 licensed.
2. **8x spatial compression** preserves thin anime line art far better than LTX-Video's 32x spatial compression (`128x128 -> 4x4` latents).
3. **Tiling and slicing** keep CPU RAM well below the 12 GB ceiling at `128x128x17` and fit comfortably on a 6 GB GTX 1660 in Phase 9+.
4. **Scale/shift normalization:** `scaling_factor = 1.15258426`, `shift_factor = None` (read dynamically from `vae.config`).

