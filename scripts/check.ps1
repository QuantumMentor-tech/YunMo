$ErrorActionPreference = "Stop"

$VenvPy = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment not found at $VenvPy"
    exit 1
}

Write-Host "[1/3] Running syntax/bytecode lint check..."
& $VenvPy -m compileall -q yunmo scripts tests
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/3] Running pytest suite..."
& $VenvPy -m pytest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/3] Running environment smoke test..."
& $VenvPy scripts\smoke_test.py --config configs\tiny.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "ALL CHECKS PASSED."
exit 0
