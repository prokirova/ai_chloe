"""Per-session model profiles. Credentials live only in the provider config."""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from . import config

COMMANDS = {"/model", "/models", "/api", "/local"}
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
LABELS = {"api": "API", "local": "локальная модель", "remote": "удалённый сервер"}


@dataclass(frozen=True)
class Profile:
    provider: str
    model: str
    ctx: int = config.NUM_CTX
    think: bool = config.THINK
    predict: int = config.BASE_PREDICT
    gguf: str | None = None

    def __post_init__(self):
        if self.provider not in ("ollama", *config.PROVIDERS):
            raise ValueError(f"Неизвестный провайдер: {self.provider}")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Укажите имя модели")
        if self.gguf is not None and (
            self.provider != "llama" or not isinstance(self.gguf, str) or not self.gguf
        ):
            raise ValueError("Путь gguf допустим только для провайдера llama")
        if type(self.ctx) is not int or self.ctx < 2048:
            raise ValueError("Контекст должен быть целым числом от 2048")
        if type(self.predict) is not int or self.predict < 1 or type(self.think) is not bool:
            raise ValueError("Нужны predict > 0 и think = true/false")

    def describe(self):
        source = " · GGUF" if self.gguf else ""
        return f"{self.provider}/{self.model} · ctx={self.ctx} think={int(self.think)} predict={self.predict}{source}"

    @property
    def remote_host(self):
        if self.gguf:
            return None
        url = (
            os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
            if self.provider == "ollama"
            else config.PROVIDERS[self.provider]["base_url"]
        )
        endpoint = urlsplit(url if "://" in url else "//" + url)
        if (
            not endpoint.hostname
            or endpoint.username
            or endpoint.password
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("Проверьте адрес провайдера. Укажите ключ отдельно от URL.")
        if endpoint.hostname in LOCAL_HOSTS:
            return None
        if self.provider not in {"ollama", "llama"} and endpoint.scheme != "https":
            raise ValueError("Для внешнего API нужен адрес HTTPS.")
        return endpoint.hostname

    @property
    def kind(self):
        if self.provider not in {"ollama", "llama"}:
            return "api"
        return "remote" if self.remote_host else "local"

    def check_settings(self):
        if self.provider != "ollama" and not config.PROVIDERS[self.provider]["api_key"].strip():
            raise ValueError(f"Добавьте DAVE_{self.provider.upper()}_KEY в .env и перезапустите Chloe.")
        return self.remote_host


def profiles(*, profile_file=None):
    result = {"ollama": Profile("ollama", config.MODEL)}
    for provider, spec in config.PROVIDERS.items():
        think = config.THINK
        if provider == "zai" and config.ZAI_THINKING != "auto":
            think = config.ZAI_THINKING == "on"
        result[provider] = Profile(provider, spec["model"], think=think)
    for model in ("OCC-4B", "Ornith-1.5-9B", "NeoHorse-1-9B"):
        folder = Path(os.getenv("DAVE_MODEL_DIR", config.ROOT / "models")).expanduser()
        file = folder / (model + ".gguf")
        name = config.LLAMA_MODEL if model.casefold() in config.LLAMA_MODEL.casefold() else model
        result[model] = Profile(
            "llama",
            model if file.is_file() else name,
            think=False,
            gguf=str(file) if file.is_file() else None,
        )
    path = profile_file if profile_file is not None else config.HOME / "models.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("В models.json нужен объект с профилями")
        for key, values in data.items():
            if not key or any(c.isspace() for c in key) or not isinstance(values, dict):
                raise ValueError("Некорректное имя или описание профиля")
            try:
                result[key] = replace(result[key], **values) if key in result else Profile(**values)
            except TypeError as exc:
                raise ValueError(f"Некорректные поля профиля {key}") from exc
    return result


def resolve(key, *, profile_file=None):
    available = profiles(profile_file=profile_file)
    return _resolve(key, available)


def _resolve(key, available):
    if key in available:
        return available[key]
    provider, sep, model = key.partition("/")
    if sep and provider in available and provider in ("ollama", *config.PROVIDERS):
        if not model or len(key) > 160 or not model.isprintable() or any(c.isspace() for c in model):
            raise ValueError("Укажите имя модели без пробелов в формате провайдер/модель.")
        return replace(available[provider], model=model, gguf=None)
    raise ValueError(f"Неизвестный профиль {key}. Список доступен через /models.")


def select(session, current, command, argument=""):
    """Use the same switch in standalone chat, projects and server sessions."""
    from . import llm, memory

    available = profiles()
    if command == "/models":
        lines = [f"Текущая модель · {current}", "/api [модель] · /local [профиль] · /model профиль"]
        for name, profile in available.items():
            try:
                profile.check_settings()
                label = LABELS[profile.kind]
            except ValueError as exc:
                label = str(exc)
            lines.append(f"{'*' if name == current else ' '} {name} — {profile.describe()} · {label}")
        return current, "\n".join(lines)
    if command == "/model" and not argument:
        profile = _resolve(current, available)
        if profile.provider == "llama" and not profile.gguf and not profile.remote_host:
            try:
                profile = llm.validate_profile(profile)
            except ValueError as exc:
                return current, f"{profile.provider}/{profile.model} · {exc} Переключиться на API — /api."
        return current, profile.describe()

    try:
        previous = _resolve(current, available).kind
    except ValueError:
        previous = None  # A removed profile must not prevent switching away.
    key = argument
    if command in {"/api", "/local"}:
        kind = command[1:]
        if not key:
            local = config.LLM_PROVIDER if config.LLM_PROVIDER in {"llama", "ollama"} else "llama"
            fallback = "zai" if kind == "api" else local
            key = current if previous == kind else memory.preferred_model(session, kind) or fallback
        elif command == "/api" and key not in available and key.startswith("glm-"):
            key = "zai/" + key
    profile = _resolve(key, available)
    if command in {"/api", "/local"} and profile.kind != command[1:]:
        raise ValueError(f"Этот профиль не подходит для {command}. Выберите профиль через /models.")
    profile = llm.validate_profile(profile)
    choices = [(previous, current)] if previous else []
    choices.append((profile.kind, key))
    memory.model(session, key, choices=choices)
    return key, f"{profile.describe()} · {LABELS[profile.kind]}"
