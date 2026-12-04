# One-time setup for Windows. Usage: .\setup.ps1
# If PowerShell blocks the script, run once:
#   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Test-Command($name) {
    return [bool](Get-Command $name -ErrorAction SilentlyContinue)
}

# --- winget is required for installs ---
if (-not (Test-Command winget)) {
    Write-Error "winget is required. Install 'App Installer' from the Microsoft Store, then re-run."
    exit 1
}

# --- Install Ollama ---
if (-not (Test-Command ollama)) {
    Write-Host "Installing Ollama..."
    winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
    # Refresh PATH for this session
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path","User")
}

# --- Install FFmpeg ---
if (-not (Test-Command ffmpeg)) {
    Write-Host "Installing FFmpeg..."
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path","User")
}

# --- Install Python 3.12 ---
# Python 3.12 has ready-made wheels for every dependency; 3.13/3.14/3.15 may force slow
# source builds that fail (onnxruntime, pydantic-core, etc.).
if (-not (Test-Command py)) {
    Write-Host "Installing Python 3.12..."
    winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path","User")
}

$PY = "py -3.12"

# --- Recreate .venv if it isn't Python 3.12 ---
if (Test-Path ".venv\Scripts\python.exe") {
    $verOk = & cmd /c "$PY -c `"import sys; print(sys.version_info[:2] == (3, 12))`"" 2>$null
    # Check the *existing* venv, not the system python
    $venvOk = & .\.venv\Scripts\python.exe -c "import sys; print(sys.version_info[:2] == (3, 12))" 2>$null
    if ($venvOk -ne "True") {
        Write-Host "Existing .venv is not Python 3.12 - recreating it"
        Remove-Item -Recurse -Force .venv
    }
}
if (-not (Test-Path ".venv")) {
    & cmd /c "$PY -m venv .venv"
}
. .\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
playwright install chromium

# --- Voice transcription is optional: a failure here must not break the install ---
try {
    python -m pip install -r requirements-voice.txt
} catch {
    Write-Host "WARNING: voice transcription not installed (text still works). Retry later: pip install -r requirements-voice.txt"
}

# --- Detect RAM and choose model ---
$RAM_GB = [math]::Floor((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
if     ($RAM_GB -ge 24) { $MODEL = "qwen3:14b" }
elseif ($RAM_GB -ge 16) { $MODEL = "qwen3:8b"  }
else                    { $MODEL = "qwen3:4b"  }
Write-Host "Detected $RAM_GB GB RAM -> using $MODEL"

# --- Start Ollama if not running (no brew services on Windows) ---
$ollamaExe = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if (-not (Test-Path $ollamaExe)) { $ollamaExe = "ollama" }  # fallback to PATH
if (-not (Get-Process ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Starting Ollama..."
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

# --- Pull the model (use full path to avoid PATH issues) ---
& $ollamaExe pull $MODEL

# --- Create .env if missing, then update DAVE_MODEL ---
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
}
$envContent = Get-Content ".env"
if ($envContent -match '^DAVE_MODEL=') {
    $envContent = $envContent -replace '^DAVE_MODEL=.*', "DAVE_MODEL=$MODEL"
} else {
    $envContent += "DAVE_MODEL=$MODEL"
}
Set-Content -Path ".env" -Value $envContent

Write-Host ""
Write-Host "Done. Start chatting with:  .\.venv\Scripts\Activate.ps1 ; python -m dave"