@echo off
setlocal enabledelayedexpansion

set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Run: py -3.11 -m venv .venv ^&^& .\.venv\Scripts\pip.exe install -r requirements-cpu.txt
    exit /b 1
)

set "CMD=%~1"
if "%CMD%"=="" goto :help

if /I "%CMD%"=="smoke" (
    "%VENV_PY%" scripts\smoke_test.py --config configs\tiny.yaml
    exit /b %ERRORLEVEL%
)
if /I "%CMD%"=="test" (
    "%VENV_PY%" -m pytest
    exit /b %ERRORLEVEL%
)
if /I "%CMD%"=="synth" (
    "%VENV_PY%" scripts\make_synthetic_videos.py --config configs\data.yaml
    exit /b %ERRORLEVEL%
)
if /I "%CMD%"=="data" (
    "%VENV_PY%" -m yunmo.data.build_dataset --config configs\data.yaml
    exit /b %ERRORLEVEL%
)
if /I "%CMD%"=="report" (
    "%VENV_PY%" scripts\data_report.py --config configs\data.yaml
    exit /b %ERRORLEVEL%
)

echo [ERROR] Unknown command: %CMD%
:help
echo Usage: run.bat ^<command^>
echo   smoke   - Run Phase 0 environment smoke test
echo   test    - Run pytest test suite
echo   synth   - Generate synthetic anime test videos in data\raw\
echo   data    - Run Phase 1 data pipeline (split, filter, dedup, encode)
echo   report  - Generate Phase 1 markdown and PNG data-quality report
exit /b 1

