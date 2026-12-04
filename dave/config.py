import os
import pathlib
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

HOME = pathlib.Path(os.getenv("DAVE_HOME", pathlib.Path.home() / ".dave"))
HOME.mkdir(parents=True, exist_ok=True)

MODEL = os.getenv("DAVE_MODEL", "qwen3:8b")
WORKDIR = pathlib.Path(os.getenv("DAVE_WORKDIR", "~/DaveWorkspace")).expanduser()
WORKDIR.mkdir(parents=True, exist_ok=True)
WHISPER_MODEL = os.getenv("DAVE_WHISPER", "small")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_ALLOWED_ID = int(os.getenv("TELEGRAM_ALLOWED_ID") or 0)
THINK = os.getenv("DAVE_THINK", "0") == "1"  # 1 = let the model reason first (slower, better tool use)
MAX_STEPS = 12

# Paths the agent may never read or write
BLOCKED = [".ssh", ".aws", ".gnupg", "Library/Keychains", ".dave/browser-profile", ".env"]