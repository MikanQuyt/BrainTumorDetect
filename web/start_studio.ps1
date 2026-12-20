# One-command launcher for BrainTumorDetect MRI Studio (FastAPI :8000 + Next.js :3000)
# Usage (from repository root): .\web\start_studio.ps1
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$env:NO_ALBUMENTATIONS_UPDATE = "1"

Write-Host "Starting FastAPI inference server at http://127.0.0.1:8000 ..." -ForegroundColor Green
$ApiProc = Start-Process -FilePath (Join-Path $RepoRoot "venv\Scripts\python.exe") `
    -ArgumentList "-m", "app.api_server", "--host", "127.0.0.1", "--port", "8000", "--preset", "brisc2025", "--device", "cpu", "--local-files-only" `
    -WorkingDirectory $RepoRoot -PassThru

try {
    Write-Host "Starting Next.js MRI Studio at http://127.0.0.1:3000 ..." -ForegroundColor Green
    Push-Location (Join-Path $RepoRoot "web")
    if (-not (Test-Path ".next")) {
        & npm.cmd run build
    }
    & npm.cmd run start
} finally {
    Pop-Location -ErrorAction SilentlyContinue
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
}
