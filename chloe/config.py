import os
import pathlib
from datetime import datetime
from zoneinfo import ZoneInfo

from .migration import LEGACY_DIR, directories, load_environment

ROOT = pathlib.Path(__file__).resolve().parent.parent
load_environment(ROOT / ".env")
HOME, WORKDIR = directories(pathlib.Path.home())

LLM_PROVIDER = os.getenv("CHLOE_PROVIDER", "ollama").lower()
LLAMA_BASE_URL = os.getenv(
    "CHLOE_LLAMA_URL", "http://127.0.0.1:8080/v1"
)
LLAMA_MODEL = os.getenv("CHLOE_LLAMA_MODEL", "OCC-4B")
MODEL = os.getenv("CHLOE_MODEL", "qwen3:8b")
WHISPER_MODEL = os.getenv("CHLOE_WHISPER", "small")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_ALLOWED_ID = int(os.getenv("TELEGRAM_ALLOWED_ID") or 0)
TELEGRAM_PROJECT = os.getenv("CHLOE_TELEGRAM_PROJECT", "").strip()
THINK = os.getenv("CHLOE_THINK", "0") == "1"  # 1 = let the model reason first (slower, better tool use)
NUM_CTX = int(os.getenv("CHLOE_CTX", "8192"))  # context window in tokens
BASE_PREDICT = int(os.getenv("CHLOE_NUM_PREDICT", "2048"))  # max tokens in one answer without thinking
NUM_PREDICT = BASE_PREDICT * 2 if THINK else BASE_PREDICT  # effective default answer budget
MAX_TOOL_CHARS = int(os.getenv("CHLOE_TOOL_CHARS", "8000"))  # a tool result longer than this is cut before the model sees it
MAX_STEPS = 8
CHLOE_TIMEZONE = os.getenv("CHLOE_TIMEZONE", "Europe/Moscow")
WEB_BLOCKED_DOMAINS = ("ua", "укр", "ua.tribuna.com", "ukr.net", "ukrinform.net", *(
    domain.strip() for domain in os.getenv("CHLOE_BLOCKED_WEB_DOMAINS", "").split(",") if domain.strip()
))


def local_now():
    return datetime.now(ZoneInfo(CHLOE_TIMEZONE))

# Paths the agent may never read or write
BLOCKED = [".ssh", ".aws", ".gnupg", "Library/Keychains", ".chloe/browser-profile", LEGACY_DIR,
           ".chloe-migration-", ".env"]

# ---------------------------------------------------------------------------
# OpenAI-совместимые провайдеры
# ---------------------------------------------------------------------------

def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return default


ZAI_API_KEY = _env_first("CHLOE_ZAI_KEY", "ZAI_API_KEY", "ZHIPUAI_API_KEY")
ZAI_BASE_URL = os.getenv("CHLOE_ZAI_URL", "https://api.z.ai/api/paas/v4").rstrip("/")
ZAI_MODEL = os.getenv("CHLOE_ZAI_MODEL", "glm-4.7-flash")
ZAI_THINKING = os.getenv("CHLOE_ZAI_THINKING", "auto").strip().lower()  # auto | on | off

PROVIDERS = {
    "llama": dict(
        base_url=LLAMA_BASE_URL,
        api_key="local",
        model=LLAMA_MODEL,
        extra_keys=("top_k",),
        extra_body={},
        drop=(),
        normalize_content=False,
        max_temperature=2.0,
        max_tools=None,
    ),
    "zai": dict(
        base_url=ZAI_BASE_URL,
        api_key=ZAI_API_KEY,
        model=ZAI_MODEL,
        extra_keys=(),
        extra_body=(
            {"thinking": {"type": "disabled"}} if ZAI_THINKING == "off" else {}
        ),
        drop=("top_k",),
        normalize_content=True,
        max_temperature=1.0,
        max_tools=128,
    ),
    # "kimi": dict(base_url=KIMI_BASE_URL, api_key=KIMI_API_KEY, model=KIMI_MODEL,
    #              extra_keys=(), extra_body={}, drop=("top_k",),
    #              normalize_content=True, max_temperature=1.0, max_tools=None),
}
