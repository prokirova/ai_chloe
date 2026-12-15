"""Telegram front-end: text + voice messages, with yes/no confirmations in chat."""
import asyncio
import queue
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from telegram.ext import Application, MessageHandler, filters

from .agent import Agent
from .answers import is_yes
from .attachments import safe_attachment_path  # noqa: F401  (re-exported)
from .config import TELEGRAM_ALLOWED_ID, TELEGRAM_TOKEN, TELEGRAM_PROJECT, WHISPER_MODEL, WORKDIR

agent = Agent()
pool = ThreadPoolExecutor(1)  # one worker thread: the browser must stay on a single thread
pending: dict[int, queue.Queue] = {}
projects = {}
_whisper = None


def dispatch(text, chat, kind, confirm):
    session = f"tg{chat}"
    if kind == "text" and text.strip().split(maxsplit=1)[:1] == ["/project"]:
        if chat != TELEGRAM_ALLOWED_ID or not TELEGRAM_PROJECT:
            return "Для /project нужен личный чат и локально заданный DAVE_TELEGRAM_PROJECT."
        if not Path(TELEGRAM_PROJECT).is_absolute():
            return "В DAVE_TELEGRAM_PROJECT укажите абсолютный путь к проекту."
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
        project = projects[chat]
        project.confirm = confirm
        return project.command(text)
    return (agent.command if kind == "text" else agent.run)(text, session, confirm)


def transcribe(path: str) -> str:
    global _whisper
    if _whisper is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Voice transcription is not installed. Run: pip install -r requirements-voice.txt "
                "(works best on Python 3.12)"
            ) from exc
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    segments, _ = _whisper.transcribe(path)
    return " ".join(s.text.strip() for s in segments)


TEXT_EXT = {".txt", ".md", ".py", ".json", ".csv", ".yaml", ".yml", ".toml", ".js", ".ts", ".html", ".css",
            ".xml", ".log", ".sh", ".sql", ".ini", ".cfg", ".tex", ".rst"}

async def _handle(update, ctx):
    if update.effective_user.id != TELEGRAM_ALLOWED_ID:
        return
    chat = update.effective_chat.id
    loop = asyncio.get_running_loop()
    msg = update.message
    kind = "voice" if msg.voice else "audio" if msg.audio else "document" if msg.document else "text" if msg.text else "other"
    if chat in projects and kind != "text":
        await msg.reply_text("В режиме проекта доступны текстовые команды.")
        return
    print(f"[dave] message from {chat}: {kind}", flush=True)

    voice = msg.voice or msg.audio
    if voice:
        f = await voice.get_file()
        path = tempfile.mktemp(suffix=".ogg")
        await f.download_to_drive(path)
        text = await loop.run_in_executor(None, transcribe, path)
        await msg.reply_text(f"🎤 {text}")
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
            body = dest.read_text(
                encoding="utf-8",
                errors="replace",
            )

            text += f"\n--- content of {dest.name} ---\n{body[:20000]}"

            if len(body) > 20000:
                text += "\n--- (truncated; read the rest with read_file) ---"
    else:
        text = msg.text or ""
    if not text:
        await msg.reply_text("I can read text, voice messages and files.")
        return

    if chat in pending:  # this message answers a confirmation question
        pending[chat].put(text)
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

    reply = await loop.run_in_executor(pool, lambda: dispatch(text, chat, kind, confirm))
    for i in range(0, len(reply), 4000):
        await msg.reply_text(reply[i:i + 4000])


async def handle(update, ctx):
    try:
        await _handle(update, ctx)
    except Exception as e:  # never fail silently
        traceback.print_exc()
        try:
            await update.message.reply_text(f"Error: {e}")
        except Exception:
            pass


def main():
    if not TELEGRAM_TOKEN or not TELEGRAM_ALLOWED_ID:
        raise SystemExit("Set TELEGRAM_TOKEN and TELEGRAM_ALLOWED_ID in .env first.")
    app = Application.builder().token(TELEGRAM_TOKEN).concurrent_updates(True).build()
    app.add_handler(MessageHandler(filters.TEXT | filters.VOICE | filters.AUDIO | filters.Document.ALL, handle))
    print("Telegram bot running. Ctrl+C to stop.")
    try:
        app.run_polling()
    finally:
        for project in projects.values():
            project.close()
        projects.clear()
