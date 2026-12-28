#!/usr/bin/env bash
# One-time setup for macOS. Usage: ./setup.sh
set -e
cd "$(dirname "$0")"

command -v brew >/dev/null || { echo "Install Homebrew first: https://brew.sh"; exit 1; }

first_ollama_install=false
if [ ! -e .env ] && [ -z "$CHLOE_PROVIDER" ] && [ -z "$CHLOE_MODEL" ]; then
  first_ollama_install=true
  brew list ollama >/dev/null 2>&1 || brew install ollama
fi
brew list ffmpeg >/dev/null 2>&1 || brew install ffmpeg

# Python 3.12 has ready-made wheels for every dependency; 3.13/3.14 may force slow source builds that fail.
brew list python@3.12 >/dev/null 2>&1 || brew install python@3.12
PY="$(brew --prefix python@3.12)/bin/python3.12"

if [ -x .venv/bin/python ] && ! .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)'; then
  echo "Move the existing .venv aside before installing Python 3.12."
  exit 1
fi
[ -x .venv/bin/python ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-dev.txt -r requirements-desktop.txt
python -m pip install --no-deps --editable .
playwright install chromium

# Voice transcription is optional: a failure here must not break the install.
pip install -r requirements-voice.txt || echo "WARNING: voice transcription not installed (text still works). Retry later: pip install -r requirements-voice.txt"

if [ "$first_ollama_install" != true ]; then
  echo "Chloe installed. Existing model settings preserved. Start with .venv/bin/python -m chloe"
  exit 0
fi

RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if   [ "$RAM_GB" -ge 24 ]; then MODEL=qwen3:14b
elif [ "$RAM_GB" -ge 16 ]; then MODEL=qwen3:8b
else                            MODEL=qwen3:4b
fi
echo "Detected ${RAM_GB} GB RAM -> using $MODEL"

brew services start ollama >/dev/null 2>&1 || (ollama serve >/dev/null 2>&1 &)
sleep 3
ollama pull "$MODEL"

if [ ! -f .env ]; then
  sed "s/^CHLOE_MODEL=.*/CHLOE_MODEL=$MODEL/" .env.example > .env
fi

echo
echo "Done. Start chatting with:  source .venv/bin/activate && python -m chloe"
echo "Open a project with .venv/bin/python -m chloe code ."
