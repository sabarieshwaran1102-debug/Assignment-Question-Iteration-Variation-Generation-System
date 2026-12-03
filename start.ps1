# ─────────────────────────────────────────────────────────────────
# AMIGO Full-Stack Launcher
# Starts the FastAPI backend (port 8000) and Vite frontend (port 5173)
# in separate PowerShell windows.
#
# Usage:
#   .\start.ps1                   # mock mode (default)
#   .\start.ps1 -Mode local       # real Qwen 3 4B + Nomic via Ollama
# ─────────────────────────────────────────────────────────────────
param(
  [ValidateSet('mock','local')]
  [string]$Mode = 'mock'
)

$root = $PSScriptRoot

# ── Backend environment ──────────────────────────────────────────
if ($Mode -eq 'local') {
  $env:LLM_PROVIDER        = 'local'
  $env:EMBEDDING_PROVIDER  = 'ollama'
  $env:LOCAL_MODEL         = 'qwen3:4b'
  $env:EMBEDDING_MODEL     = 'nomic-embed-text:latest'
  $env:EMBEDDING_DIMENSION = '768'
  $env:LOCAL_BASE_URL      = 'http://localhost:11434'
  Write-Host "Starting in LOCAL mode (Qwen 3 4B + Nomic Embed Text)" -ForegroundColor Cyan
} else {
  $env:LLM_PROVIDER       = 'mock'
  $env:EMBEDDING_PROVIDER = 'mock'
  Write-Host "Starting in MOCK mode (no Ollama required)" -ForegroundColor Yellow
}

# ── Start backend ────────────────────────────────────────────────
Write-Host "Starting backend on http://localhost:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList @(
  '-NoExit', '-Command',
  "cd '$root'; .venv\Scripts\uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --reload"
)

Start-Sleep -Seconds 2

# ── Start frontend ───────────────────────────────────────────────
Write-Host "Starting frontend on http://localhost:5173 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList @(
  '-NoExit', '-Command',
  "cd '$root\frontend'; npm run dev"
)

Write-Host ""
Write-Host "─────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host "  Backend  : http://localhost:8000/api/v1/health"      -ForegroundColor White
Write-Host "  Frontend : http://localhost:5173"                    -ForegroundColor White
Write-Host "  API docs : http://localhost:8000/docs"               -ForegroundColor White
Write-Host "─────────────────────────────────────────────────────" -ForegroundColor DarkGray
