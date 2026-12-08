# Training YunMo on a GTX 1660 (6 GB VRAM)

> **Hardware notes:** GTX 1660 (Turing TU116) has **6 GB VRAM**, **no Tensor Cores**, and **does NOT support `bf16`**. Use `fp16` autocast + `GradScaler` with `--fp32` available as a fallback.

## Step-by-Step Upgrade Checklist

1. **Install NVIDIA Driver**
   - Install the latest Game Ready or Studio driver from nvidia.com and reboot.
   - Verify in PowerShell: `nvidia-smi` (confirm Driver Version and CUDA Version >= 12.1).

2. **Install CUDA Build of PyTorch**
   - Visit https://pytorch.org/get-started/locally/ to confirm the latest Windows pip command for your CUDA version, or run:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     pip uninstall -y torch torchvision
     pip install -r requirements-gpu.txt
     ```
   - Verify CUDA in Python:
     ```powershell
     python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
     ```

3. **Run Environment Smoke Test**
   - Temporarily set `hardware.device: "cuda"` in `configs/tiny.yaml` (or test `configs/small.yaml`):
     ```powershell
     python scripts\smoke_test.py --config configs\small.yaml
     ```

4. **Verify `fp16` Stability**
   - Run a short 20-step test on `configs/small.yaml` and inspect console logs for `NaN`/`Inf` grad norms or `GradScaler` skips:
     ```powershell
     python -m yunmo.train.train --config configs\small.yaml --max-steps 20
     ```
   - If `fp16` produces repeated NaNs, re-run with `--fp32` (or set `hardware.precision: "fp32"` in `configs/small.yaml`).

5. **Run GPU Overfit Test**
   ```powershell
   python scripts\overfit_test.py --config configs\tiny.yaml --synthetic --steps 400
   ```
   - Confirm `Overfit Test PASSED` and check `nvidia-smi` peak VRAM.

6. **Find Maximum Safe Batch Size**
   - Profile before launching:
     ```powershell
     python -m yunmo.models.profile --configs configs\small.yaml --batch-size 1 --latent-shape 16 5 16 16
     ```
   - Start with `batch_size: 1`, `grad_accum_steps: 4`, `gradient_checkpointing: true`. Increase `batch_size` to `2` only if peak VRAM stays below **5.3 GB**.

7. **Launch Training**
   ```powershell
   python -m yunmo.train.train --config configs\small.yaml
   ```
   - Resume anytime with `--resume latest`.

## Common Issues & Fixes

| Symptom | Likely Cause | Fix |
|---|---|---|
| `CUDA out of memory` | Batch size or resolution too high for 6 GB | Keep `batch_size: 1`, `grad_accum_steps: 4`, `gradient_checkpointing: true`, `height/width: 128`, and use `--sequential-cfg` during sampling |
| `NaN/Inf` loss or halting after 5 steps | `fp16` overflow in Turing attention/norm layers | Pass `--fp32` or set `hardware.precision: "fp32"` in config; lower `lr` from `1e-4` to `5e-5` |
| GPU clocks drop / slow steps after 10 min | Thermal throttling on 6 GB card | Improve case airflow, set custom fan curve, or add brief `save_every` checkpoints and pause between long runs |
