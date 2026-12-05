$ErrorActionPreference = "Stop"
Write-Host "=== Vision OS Control — Windows Setup ===" -ForegroundColor Cyan

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv package manager..." -ForegroundColor Yellow
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "Creating Python 3.12 virtual environment and installing dependencies..." -ForegroundColor Cyan
uv sync --python 3.12 --extra dev

Write-Host "Downloading MediaPipe Face & Hand task models..." -ForegroundColor Cyan
uv run vision setup-models

Write-Host "Running environment diagnostics..." -ForegroundColor Cyan
uv run vision doctor

Write-Host ""
Write-Host "Setup complete! Launch Control Center anytime via:" -ForegroundColor Green
Write-Host "  uv run vision ui" -ForegroundColor White
Write-Host "Or double-click: scripts\launch_vision.bat" -ForegroundColor White
