import sys

import pytest

import dave.telegram_bot as bot


def test_missing_whisper_gives_a_clear_install_hint(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "faster_whisper", None
    )  # makes `import faster_whisper` raise ImportError
    monkeypatch.setattr(bot, "_whisper", None)

    with pytest.raises(RuntimeError, match="requirements-voice.txt"):
        bot.transcribe("any.ogg")


def test_voice_in_progress_cannot_confirm_a_later_question(monkeypatch):
    import asyncio
    import queue
    from pathlib import Path
    from types import SimpleNamespace

    waiting = queue.Queue()
    downloads = []
    messages = []
    monkeypatch.setattr(bot, "TELEGRAM_ALLOWED_ID", 43)
    monkeypatch.setattr(bot, "pending", {})
    monkeypatch.setattr(bot, "remote", SimpleNamespace(in_project=False, sessions={"chat": "sid"}))
    monkeypatch.setattr(bot, "transcribe", lambda _: "да")
    monkeypatch.setattr(bot, "dispatch", lambda *_: pytest.fail("Voice should not be dispatched"))

    async def get_file():
        async def download_to_drive(path):
            # A different job starts waiting during attachment processing.
            bot.pending[43] = waiting
            downloads.append(Path(path))
            Path(path).write_bytes(b"test")

        return SimpleNamespace(download_to_drive=download_to_drive)

    async def reply(text):
        messages.append(text)

    msg = SimpleNamespace(voice=SimpleNamespace(get_file=get_file), reply_text=reply)
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=43), effective_chat=SimpleNamespace(id=43), message=msg
    )
    asyncio.run(bot._handle(update, None))
    assert waiting.empty()
    assert "текстом" in messages[-1]
    assert not downloads[0].exists()
