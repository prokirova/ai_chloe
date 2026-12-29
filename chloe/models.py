"""Per-session model profiles. Credentials live only in the provider config."""

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from . import config

COMMANDS = {"/model", "/models", "/api", "/local"}
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
LABELS = {"api": "API", "local": "локальная модель", "remote": "удалённый сервер"}
LOCAL_HINT = "Для перехода на локальную модель введите /local."
_LOCAL_REQUEST = re.compile(
    r"(?:пожалуйста[, ]+)?(?:переключи(?:сь| меня)?|перейди|вернись|верни меня|мне нужно переключиться)"
    r"\s+(?:с\s+(?:api|апи|z\.ai)\s+)?на\s+(?:локальн(?:ую(?:\s+модель)?|ый\s+профиль)|локалку)"
    r"|(?:switch|go back)\s+(?:from\s+(?:the\s+)?api\s+)?to\s+(?:the\s+)?local(?:\s+model)?",
    re.I,
)


def local_request(text):
    """Only direct text commands may change the session before a model is contacted."""
    return bool(_LOCAL_REQUEST.fullmatch(text.strip().rstrip(".!")))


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
        try:
            endpoint = urlsplit(url if "://" in url else "//" + url)
            _ = endpoint.port  # Validate the port without including its raw value in errors.
        except ValueError:
            raise ValueError("Проверьте адрес и порт провайдера.") from None
        if (
            not endpoint.hostname
            or endpoint.username
            or endpoint.password
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("Проверьте адрес провайдера. Укажите ключ отдельно от URL.")
        if endpoint.hostname in LOCAL_HOSTS:
            if self.provider == "ollama" and self.model.casefold().endswith((":cloud", "-cloud")):
                return "ollama.com"
            # API profiles may use a local forwarder. They still require consent.
            return None if self.provider in {"llama", "ollama"} else endpoint.hostname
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
            raise ValueError(f"Добавьте CHLOE_{self.provider.upper()}_KEY в .env и перезапустите Chloe.")
        return self.remote_host


def profiles(*, profile_file=None):
    result = {"ollama": Profile("ollama", config.MODEL)}
    for provider, spec in config.PROVIDERS.items():
        think = config.THINK
        if provider == "zai" and config.ZAI_THINKING != "auto":
            think = config.ZAI_THINKING == "on"
        result[provider] = Profile(provider, spec["model"], think=think)
    for model in ("OCC-4B", "Ornith-1.5-9B", "NeoHorse-1-9B"):
        folder = Path(os.getenv("CHLOE_MODEL_DIR", config.ROOT / "models")).expanduser()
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


def status_answer(profile: Profile, question: str, candidate: str) -> str:
    """Check a short status answer against the responding provider without exposing its URL."""
    remote = bool(profile.remote_host)
    local_terms = r"(?i)\b(?:локаль\w*|local\w*)\b"
    remote_terms = r"(?i)\b(?:удал[её]н\w*|облач\w*|remote\w*|cloud)\b"
    expected, opposite = (remote_terms, local_terms) if remote else (local_terms, remote_terms)
    if (profile.model in candidate and re.search(expected, candidate)
            and not re.search(opposite, candidate) and not re.search(r"(?i)\b(?:не|not)\b", candidate)):
        return candidate
    if re.search("[а-яё]", question, re.I):
        where = "на удалённом сервере" if remote else "локально"
        return f"Я работаю {where} на модели {profile.model} ({profile.provider})."
    where = "remotely" if remote else "locally"
    return f"I'm using {profile.model} ({profile.provider}) {where}."


def _status(profile):
    """Only probe an already configured loopback server. Never start inference here."""
    from . import llm

    try:
        host = profile.check_settings()
    except ValueError as exc:
        return str(exc)
    if host or profile.kind == "api":
        return f"{LABELS[profile.kind]} · внешнее подключение не проверялось."
    if profile.provider != "llama":
        return "Локальная модель · доступность Ollama не проверялась."
    if profile.gguf:
        try:
            llm.validate_profile(profile)
        except (ValueError, OSError):
            return "Локальная модель недоступна. Проверьте файл GGUF и llama-server. Для API введите /api."
        return "Локальный GGUF · запуск llama.cpp по первому запросу."
    try:
        active = llm.validate_profile(profile)
    except llm.ModelNotFound:
        return "Сервер llama.cpp доступен, но выбранная модель не загружена. Проверьте профиль или введите /api."
    except (ValueError, OSError):
        return "Сервер модели llama.cpp недоступен. Проверьте запуск llama-server и CHLOE_LLAMA_URL или введите /api."
    limit = f" · рабочий ctx={active.ctx}" if active.ctx != profile.ctx else ""
    return f"Модель доступна на llama.cpp{limit}."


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
        alias = "" if current == f"{profile.provider}/{profile.model}" else f"{current} · "
        hint = " " + LOCAL_HINT if profile.kind == "api" else ""
        return current, f"Профиль {alias}{profile.describe()}\n{_status(profile)}{hint}"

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
    note = ""
    # A remote provider is only contacted by an explicitly approved turn.
    if not profile.check_settings():
        try:
            profile = llm.validate_profile(profile)
        except llm.ModelServerUnavailable as exc:
            # /local selects local-only mode even before llama.cpp is ready.
            # An explicitly named profile must still pass validation.
            if command == "/local" and not argument:
                note = f"\n{exc} Запросы в API не отправляются."
            elif command == "/local" and previous == "api":
                raise ValueError(f"{exc} Профиль API не изменён. {LOCAL_HINT}") from None
            else:
                raise
    if profile.kind == "api":
        note = "\n" + LOCAL_HINT
    choices = [(previous, current)] if previous else []
    choices.append((profile.kind, key))
    memory.model(session, key, choices=choices)
    return key, f"{profile.describe()} · {LABELS[profile.kind]}{note}"
