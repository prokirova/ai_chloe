import asyncio
import queue
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import chloe.telegram_bot as bot
from chloe import memory
from chloe.platform.telegram import TelegramClient


def test_missing_whisper_gives_a_clear_install_hint(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "faster_whisper", None
    )  # makes `import faster_whisper` raise ImportError
    monkeypatch.setattr(bot, "_whisper", None)

    with pytest.raises(RuntimeError, match="requirements-voice.txt"):
        bot.transcribe("any.ogg")


def test_voice_in_progress_cannot_confirm_a_later_question(monkeypatch):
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


@pytest.fixture
def incoming(monkeypatch):
    sent, downloads = [], []
    monkeypatch.setattr(bot, "TELEGRAM_ALLOWED_ID", 73)
    monkeypatch.setattr(bot, "pending", {})
    monkeypatch.setattr(bot, "projects", {})
    monkeypatch.setattr(bot, "remote", None)

    async def get_file():
        async def download_to_drive(path):
            downloads.append(Path(path))
            Path(path).write_bytes(b"test")

        return SimpleNamespace(download_to_drive=download_to_drive)

    async def reply(text):
        sent.append(text)

    def receive(kind="voice"):
        msg = SimpleNamespace(voice=None, audio=None, reply_text=reply)
        setattr(msg, kind, SimpleNamespace(get_file=get_file))
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=73), effective_chat=SimpleNamespace(id=73), message=msg
        )
        asyncio.run(bot.handle(update, None))
        assert downloads and not downloads[0].exists()
        return sent

    return receive


@pytest.mark.parametrize("transcript", ["/new", "/api", "/project", "/cancel 123", "/background task"])
@pytest.mark.parametrize("server", [False, True])
def test_transcripts_are_prompts_not_commands(incoming, monkeypatch, server, transcript):
    prompts = []
    monkeypatch.setattr(bot, "transcribe", lambda _: transcript)
    memory.reset("tg73")
    memory.add("tg73", "user", "original")

    def submit(sid, text, *, literal):
        assert literal is True and sid == "test-server"
        prompts.append(text)
        return {"id": "test-job"}

    def run(text, session, confirm):
        assert session == "tg73"
        prompts.append(text)
        return "reply"

    if server:
        client = SimpleNamespace(
            create=lambda **kw: {"id": "test-server"}, submit=submit, follow=lambda *a: {"result": "reply"}
        )
        monkeypatch.setattr(bot, "remote", TelegramClient(client, 73, None))
    else:
        monkeypatch.setattr(bot, "agent", SimpleNamespace(run=run))
    assert incoming("audio" if server else "voice") == [f"🎤 {transcript}", "reply"]
    assert prompts == [transcript] and memory.recent("tg73")[0]["content"] == "original"
    assert not bot.projects


@pytest.mark.parametrize("failure", ["empty", "version", "invalid"])
def test_bad_voice_never_starts_an_action_or_exposes_error(incoming, monkeypatch, failure, capsys):
    def transcribe(path):
        if failure == "version":
            raise TypeError("private payload: unexpected keyword argument 'metadata_errors'")
        if failure == "invalid":
            raise ValueError("private payload")
        return [], None

    monkeypatch.setattr(bot, "_whisper", SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(bot, "dispatch", lambda *_: pytest.fail("unexpected action"))
    replies = incoming()
    assert len(replies) == 1
    assert "private payload" not in replies[0] + capsys.readouterr().out
    assert ("requirements-voice.txt" in replies[0]) == (failure == "version")


@pytest.mark.parametrize("suffix", ["", "конец"])
def test_text_attachment_reads_only_the_preview(tmp_path, monkeypatch, suffix):
    sent, requests = [], []
    monkeypatch.setattr(bot, "TELEGRAM_ALLOWED_ID", 72)
    monkeypatch.setattr(bot, "WORKDIR", tmp_path)
    monkeypatch.setattr(bot, "pending", {})
    monkeypatch.setattr(bot, "projects", {})
    monkeypatch.setattr(bot, "remote", None)
    monkeypatch.setattr(bot, "dispatch", lambda text, *args: requests.append(text) or "ok")
    body = "ё🚀" * 10000

    async def get_file():
        async def download_to_drive(path):
            Path(path).write_text(body + suffix, encoding="utf-8")

        return SimpleNamespace(download_to_drive=download_to_drive)

    async def reply(text):
        sent.append(text)

    document = SimpleNamespace(file_size=63128, file_name="Текст.txt", get_file=get_file)
    message = SimpleNamespace(voice=None, audio=None, document=document, caption="Прочти", reply_text=reply)
    user = SimpleNamespace(id=72)
    update = SimpleNamespace(effective_user=user, effective_chat=user, message=message)
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs: pytest.fail("unbounded read"))
    asyncio.run(bot._handle(update, None))
    assert sent == ["ok"] and len(requests) == 1
    assert body in requests[0] and "конец" not in requests[0]
    assert ("truncated" in requests[0]) == bool(suffix)
    assert next((tmp_path / "inbox").iterdir()).read_bytes() == (body + suffix).encode("utf-8")
