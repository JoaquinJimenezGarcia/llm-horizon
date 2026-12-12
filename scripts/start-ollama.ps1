# Start Ollama with memory-friendly settings for Horizon (NVIDIA Windows/Linux).
# On macOS / Apple Silicon, use scripts/start-ollama.sh instead.
# Safe to re-run: if ollama serve is already listening, this only sets the process env for a new serve.

$ErrorActionPreference = "Stop"

$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_KEEP_ALIVE = "30m"

$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Write-Error "ollama not found on PATH. Install from https://ollama.com and retry."
    exit 1
}

function Test-OllamaUp {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -UseBasicParsing -TimeoutSec 2
        return $resp.StatusCode -eq 200
    } catch {
        return $false
    }
}

if (Test-OllamaUp) {
    Write-Host "Ollama is already running on http://127.0.0.1:11434"
    Write-Host "Note: env vars above apply only to a new 'ollama serve' process."
    Write-Host "If the existing server was started without them, stop it and re-run this script."
    exit 0
}

Write-Host "Starting ollama serve with:"
Write-Host "  OLLAMA_FLASH_ATTENTION=$($env:OLLAMA_FLASH_ATTENTION)"
Write-Host "  OLLAMA_KV_CACHE_TYPE=$($env:OLLAMA_KV_CACHE_TYPE)"
Write-Host "  OLLAMA_NUM_PARALLEL=$($env:OLLAMA_NUM_PARALLEL)"
Write-Host "  OLLAMA_KEEP_ALIVE=$($env:OLLAMA_KEEP_ALIVE)"

Start-Process -FilePath $ollama.Source -ArgumentList "serve" -WindowStyle Hidden

$deadline = (Get-Date).AddSeconds(30)
while (-not (Test-OllamaUp)) {
    if ((Get-Date) -gt $deadline) {
        Write-Error "Timed out waiting for Ollama to become ready."
        exit 1
    }
    Start-Sleep -Milliseconds 400
}

Write-Host "Ollama is ready at http://127.0.0.1:11434"
