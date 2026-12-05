import sys

import pytest

import dave.telegram_bot as bot


def test_missing_whisper_gives_a_clear_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # makes `import faster_whisper` raise ImportError
    monkeypatch.setattr(bot, "_whisper", None)

    with pytest.raises(RuntimeError, match="requirements-voice.txt"):
        bot.transcribe("any.ogg")
