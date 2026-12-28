"""Chloe, a personal assistant for local and explicitly selected remote models."""

APP_NAME = "Chloe"
APP_NAME_RU = "Хлоя"


def version():
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "VERSION"
    if source.is_file():
        return source.read_text(encoding="utf-8").strip()
    from importlib.metadata import version as distribution_version

    return distribution_version("chloe-ai")
