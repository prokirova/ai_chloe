# One-time setup for Windows. Usage: .\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$firstOllamaInstall = -not (Test-Path -LiteralPath ".env") -and
    -not $env:CHLOE_PROVIDER -and -not $env:CHLOE_MODEL

function Test-Command($name) {
    return [bool](Get-Command $name -ErrorAction SilentlyContinue)
}

# --- winget is required for installs ---
if (-not (Test-Command winget)) {
    Write-Error "winget is required. Install 'App Installer' from the Microsoft Store, then re-run."
    exit 1
}

# --- Install Ollama ---
if ($firstOllamaInstall -and -not (Test-Command ollama)) {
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
$hasPython312 = $false
if (Test-Command py) {
    & py -3.12 -V 2>$null
    $hasPython312 = ($LASTEXITCODE -eq 0)
}
if (-not $hasPython312) {
    Write-Host "Installing Python 3.12..."
    winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path","User")
}

# Keep existing environments intact.
if (Test-Path ".venv\Scripts\python.exe") {
    & .\.venv\Scripts\python.exe -c "import sys; sys.exit(sys.version_info[:2] != (3,12))"
    if ($LASTEXITCODE -ne 0) { throw "Move the existing .venv aside before installing Python 3.12." }
} else {
    & py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 could not create .venv." }
}
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $python -m pip install -U pip
& $python -m pip install -r requirements-dev.txt -r requirements-desktop.txt
if ($LASTEXITCODE -ne 0) { throw "Installation of required packages failed." }
& $python -m pip install --no-deps --editable .
if ($LASTEXITCODE -ne 0) { throw "Chloe package installation failed." }
& $python -m playwright install chromium
if ($LASTEXITCODE -ne 0) { throw "Chromium installation failed." }
& $python -m pip install -r requirements-voice.txt
if ($LASTEXITCODE -ne 0) { Write-Warning "Optional voice transcription is unavailable." }

if (-not $firstOllamaInstall) {
    Write-Host "Chloe installed. Existing model settings preserved. Start with .\.venv\Scripts\python.exe -m chloe"
    return
}

# --- Detect RAM and choose model for a new installation ---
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

if ($LASTEXITCODE -ne 0) { throw "Ollama could not download the model." }
if (-not (Test-Path ".env")) {
    $template = Get-Content -Raw -Encoding UTF8 ".env.example"
    $content = $template -replace '(?m)^CHLOE_MODEL=[^\r\n]*', "CHLOE_MODEL=$MODEL"
    [System.IO.File]::WriteAllText((Join-Path $PSScriptRoot ".env"), $content, [System.Text.UTF8Encoding]::new($false))
}

Write-Host ""
Write-Host "Done. Start chatting with:  .\.venv\Scripts\Activate.ps1 ; python -m chloe"
Write-Host "Open a project with .\.venv\Scripts\python.exe -m chloe code ."
