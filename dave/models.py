"""Per-session model profiles. Credentials live only in the provider config."""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

from . import config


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
    if key in available:
        return available[key]
    provider, sep, model = key.partition("/")
    if sep and provider in available and provider in ("ollama", *config.PROVIDERS):
        return replace(available[provider], model=model, gguf=None)
    raise ValueError(f"Неизвестный профиль {key}. Список доступен через /models.")
