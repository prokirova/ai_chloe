"""Telegram front-end: text + voice messages, with yes/no confirmations in chat."""
import argparse
import asyncio
import queue
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from telegram.ext import Application, MessageHandler, filters

from . import core, execution
from .agent import Agent
from .answers import is_yes
from .attachments import safe_attachment_path  # noqa: F401  (re-exported)
from .config import (
    TELEGRAM_ALLOWED_ID,
    TELEGRAM_PROJECT,
    TELEGRAM_TOKEN,
    WHISPER_MODEL,
    WORKDIR,
)

agent = Agent()
pool = ThreadPoolExecutor(1)  # one worker thread: the browser must stay on a single thread
speech_pool = ThreadPoolExecutor(1)  # load and reuse one Whisper instance, separate from chat approvals
pending: dict[int, queue.Queue] = {}
projects = {}
remote = None
_whisper = None


def dispatch(text, chat, kind, confirm):
    if remote is not None:
        return remote.dispatch(text, chat, kind, confirm)
    session = f"tg{chat}"
    if kind == "text" and text.strip().split(maxsplit=1)[:1] == ["/project"]:
        if chat != TELEGRAM_ALLOWED_ID or not TELEGRAM_PROJECT:
            return "Для /project нужен личный чат и локально заданный CHLOE_TELEGRAM_PROJECT."
        if not Path(TELEGRAM_PROJECT).is_absolute():
            return "В CHLOE_TELEGRAM_PROJECT укажите абсолютный путь к проекту."
        if text.strip() != "/project":
            return "В Telegram доступен только настроенный проект. Откройте его через /project."
        if chat not in projects:
            from .coding.project import Project
            projects[chat] = Project(TELEGRAM_PROJECT, session=session, confirm=confirm)
        return projects[chat].command("/project") + "\n/help · /close"
    if chat in projects:
        if kind != "text":
            return "В режиме проекта доступны текстовые команды."
        if text.strip() == "/close":
            projects.pop(chat).close()
            return "Проект закрыт."
        return core.project_reply(projects[chat], text, confirm)
    return core.respond(agent, text, session, confirm, literal=kind != "text")


class VoiceError(RuntimeError):
    """A safe, actionable transcription problem for the Telegram user."""


def transcribe(path: str) -> str:
    global _whisper
    if _whisper is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceError(
                "Распознавание речи не установлено. Выполните python -m pip install -r requirements-voice.txt "
                "в окружении бота и перезапустите его."
            ) from exc
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    try:
        segments, _ = _whisper.transcribe(path)
        return " ".join(s.text.strip() for s in segments).strip()
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise
        raise VoiceError(
            "Версии PyAV и faster-whisper несовместимы. Выполните python -m pip install -r "
            "requirements-voice.txt и перезапустите бота."
        ) from None


TEXT_EXT = {".txt", ".md", ".py", ".json", ".csv", ".yaml", ".yml", ".toml", ".js", ".ts", ".html", ".css",
            ".xml", ".log", ".sh", ".sql", ".ini", ".cfg", ".tex", ".rst"}

async def _handle(update, ctx):
    if not update.effective_user or update.effective_user.id != TELEGRAM_ALLOWED_ID or not update.message:
        return
    chat = update.effective_chat.id
    if remote is not None and chat != TELEGRAM_ALLOWED_ID:
        return
    loop = asyncio.get_running_loop()
    msg = update.message
    kind = "voice" if msg.voice else "audio" if msg.audio else "document" if msg.document else "text" if msg.text else "other"
    if (chat in projects or (remote and remote.in_project)) and kind != "text":
        await msg.reply_text("В режиме проекта доступны текстовые команды.")
        return
    if chat in pending and kind != "text":
        await msg.reply_text("Ответьте на запрос подтверждения текстом.")
        return
    print(f"[chloe] message type={kind}", flush=True)

    voice = msg.voice or msg.audio
    if voice:
        f = await voice.get_file()
        with tempfile.TemporaryDirectory(prefix="chloe-voice-") as directory:
            path = str(Path(directory) / "audio.ogg")
            await f.download_to_drive(path)
            try:
                text = await loop.run_in_executor(speech_pool, execution.queued(transcribe, path, speech=True))
            except VoiceError as exc:
                await msg.reply_text(str(exc))
                return
            except (OSError, ValueError, RuntimeError, TypeError, EOFError):
                await msg.reply_text("Не удалось распознать аудио. Проверьте файл и настройки распознавания речи.")
                return
        if not text.strip():
            await msg.reply_text("Не удалось разобрать речь. Попробуйте ещё раз или напишите текстом.")
            return
        for i in range(0, len(text), 4000):
            await msg.reply_text(f"🎤 {text[i:i + 4000]}")
    elif msg.document:
        doc = msg.document

        if doc.file_size and doc.file_size > 25_000_000:
            await msg.reply_text("File is too big (limit 25 MB).")
            return

        inbox = WORKDIR / "inbox"
        dest = safe_attachment_path(doc.file_name, inbox)

        f = await doc.get_file()
        await f.download_to_drive(str(dest))

        if not dest.is_file():
            await msg.reply_text("File download failed.")
            return

        text = (msg.caption or "Look at this file.") + (
            f"\n\n[attached file saved at {dest}]"
        )

        if dest.suffix.lower() in TEXT_EXT:
            # Read one extra character to distinguish exactly-full and truncated previews.
            with dest.open(encoding="utf-8", errors="replace") as stream:
                body = stream.read(20001)

            text += f"\n--- content of {dest.name} ---\n{body[:20000]}"

            if len(body) > 20000:
                text += "\n--- (truncated; read the rest with read_file) ---"
    else:
        text = msg.text or ""
    if not text:
        await msg.reply_text("I can read text, voice messages and files.")
        return

    # A question may have arrived while we downloaded or transcribed a file.
    # Only a text message can answer it, and only for the current prompt.
    question = pending.get(chat)
    if (remote and remote.sessions and kind == "text"
            and text.split(maxsplit=1)[:1] in (["/jobs"], ["/pause"], ["/cancel"])):
        # The ordinary worker may be following the very job the user wants to stop.
        reply = await asyncio.to_thread(dispatch, text, chat, kind, lambda _: False)
        if question is not None and reply in {"pausing", "cancelling"}:
            question.put("no")
        for i in range(0, len(reply), 4000):
            await msg.reply_text(reply[i:i + 4000])
        return
    if question is not None:
        if kind == "text":
            question.put(text)
        else:
            await msg.reply_text("Ответьте на запрос подтверждения текстом.")
        return

    def confirm(question: str) -> bool:
        q = queue.Queue()
        pending[chat] = q
        try:
            for i in range(0, len(question), 3500):
                asyncio.run_coroutine_threadsafe(ctx.bot.send_message(chat, question[i:i+3500]), loop).result()
            asyncio.run_coroutine_threadsafe(ctx.bot.send_message(chat, "⚠️ Reply yes / no"), loop).result()
            ans = q.get(timeout=300)
        except queue.Empty:
            ans = "no"
        finally:
            pending.pop(chat, None)
        return is_yes(ans)

    reply = await loop.run_in_executor(pool, execution.queued(dispatch, text, chat, kind, confirm))
    for i in range(0, len(reply), 4000):
        await msg.reply_text(reply[i:i + 4000])


async def handle(update, ctx):
    try:
        await _handle(update, ctx)
    except Exception as exc:
        # Exceptions from Telegram and HTTP libraries can include tokens, URLs or user data.
        print(f"[chloe] message failed ({type(exc).__name__})", flush=True)
        try:
            await update.message.reply_text("Не удалось обработать сообщение. Проверьте подключение и настройки бота.")
        except Exception:
            pass


def main(argv=None):
    global remote
    parser = argparse.ArgumentParser(prog="python -m chloe telegram")
    parser.add_argument("--server", action="store_true", help="Use the local Chloe server")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if not TELEGRAM_TOKEN or not TELEGRAM_ALLOWED_ID:
        raise SystemExit("Set TELEGRAM_TOKEN and TELEGRAM_ALLOWED_ID in .env first.")
    if args.server:
        from .platform.telegram import TelegramClient
        remote = TelegramClient(None, TELEGRAM_ALLOWED_ID, TELEGRAM_PROJECT, port=args.port)
    app = Application.builder().token(TELEGRAM_TOKEN).concurrent_updates(True).build()
    app.add_handler(MessageHandler(filters.TEXT | filters.VOICE | filters.AUDIO | filters.Document.ALL, handle))
    print("Telegram bot running. Ctrl+C to stop.")
    try:
        app.run_polling()
    finally:
        if remote:
            if remote.client is not None:
                remote.client.close()
            remote = None
        for question in list(pending.values()):
            question.put("no")
        if agent.tools.browser.pw is not None:
            # Synchronous Playwright must be stopped on the same thread that started it.
            pool.submit(agent.close).result()
        for project in projects.values():
            project.close()
        projects.clear()
