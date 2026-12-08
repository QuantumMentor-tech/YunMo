# Windows Troubleshooting Guide

## 1. `ffmpeg was not found on PATH`
- **Fix:**
  ```powershell
  winget install Gyan.FFmpeg
  ```
  Close and reopen PowerShell so the updated `PATH` takes effect, then verify with `ffmpeg -version`.

## 2. `av` (PyAV) tries to compile from source / `Microsoft Visual C++ 14.0 required`
- **Cause:** Older `av` versions lack prebuilt Windows wheels for Python 3.11.
- **Fix:** Ensure `av>=13.0.0,<19.0.0` (e.g. `av==18.1.1`) is installed using prebuilt wheels:
  ```powershell
  pip install --only-binary :all: "av>=13.0.0,<19.0.0"
  ```

## 3. Windows Path Length Errors (`FileNotFoundError` on deep paths)
- **Fix:** Keep the repository path short (e.g., `C:\dev\yunmo-video`) or enable Windows Long Paths in PowerShell (Admin):
  ```powershell
  Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1
  ```

## 4. `RuntimeError: An attempt has been made to start a new process before...` (`DataLoader` multiprocessing)
- **Cause:** Windows uses `spawn` instead of `fork`.
- **Fix:** Keep `hardware.num_workers: 0` in YAML configs for CPU/debugging (and `0–2` on GPU), and always run entry-point scripts via `python -m ...` or scripts with `if __name__ == "__main__":`.

## 5. `python` points to Python 3.15 or wrong version
- **Fix:** Always activate `.venv` (`.\.venv\Scripts\Activate.ps1`) or invoke `py -3.11` explicitly.
