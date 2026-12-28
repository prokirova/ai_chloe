"""Compare standalone CLI and Telegram on a warm loopback llama.cpp. Run as a module."""

import argparse
import asyncio
import json
import os
import re
import tempfile
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace

CHAT = "Сколько будет 27 плюс 14? Ответь только числом."
REVIEW = (
    "/review Вызови read_code ровно один раз для app.py со строк 1 по 1. "
    "Ответь только числом из переменной CODE."
)
OWNER = 617


def summary(rows):
    return {
        "runs": len(rows),
        "median": {k: round(median(row[k] for row in rows), 3) for k in rows[0]},
        "samples": [{k: round(v, 3) for k, v in row.items()} for row in rows],
    }


async def telegram(text):
    """Include the real single-worker queue and message handler, without Telegram network I/O."""
    from chloe import telegram_bot as bot

    replies = []

    async def reply_text(message):
        replies.append(message)

    message = SimpleNamespace(voice=None, audio=None, document=None, text=text, reply_text=reply_text)
    owner = SimpleNamespace(id=OWNER)
    await bot._handle(SimpleNamespace(effective_user=owner, effective_chat=owner, message=message), None)
    return "".join(replies)


async def compare(root, runs, voice=None):
    from chloe import core, execution, memory
    from chloe import telegram_bot as bot
    from chloe.agent import Agent
    from chloe.coding.project import Project

    # Keep the default chat's initial schemas. Even unsolicited calls cannot access
    # files, the desktop, the network, or a shell during this arithmetic prompt.
    allowed = {"select_tools", "plan_task", "recall"}
    cli = Agent(allowed_tools=allowed)
    bot.agent = Agent(allowed_tools=allowed)
    report = {}
    with Project(root, mode="review", model="llama") as project:
        for mode, text, expected in (("chat", CHAT, "41"), ("review", REVIEW, "92746")):
            if mode == "chat":
                sessions = {"cli": "cli", "telegram": f"tg{OWNER}"}
            else:
                await telegram("/project")
                await telegram("/mode review")
                sessions = {"cli": project.session, "telegram": bot.projects[OWNER].session}
            rows = {name: [] for name in sessions}
            for index in range(runs + 1):
                # Discard one full warm-up per client and alternate which runs first.
                for name in list(sessions) if index % 2 else reversed(sessions):
                    memory.reset(sessions[name])
                    with execution.measure() as stats:
                        if name == "telegram":
                            result = await telegram(text)
                        elif mode == "review":
                            result = project.command(text)
                        else:
                            result = core.respond(cli, text, sessions[name], lambda _: False)
                    if not re.search(rf"\b{expected}\b", result) or not stats.model_calls:
                        raise RuntimeError(f"{mode}/{name} · неверный ответ, проверьте локальный профиль.")
                    if index:
                        rows[name].append(asdict(stats))
            report[mode] = {name: summary(values) for name, values in rows.items()}
    if voice:
        # Decode a local clip only. Never feed an arbitrary transcript to the agent.
        rows = []
        loop = asyncio.get_running_loop()
        for index in range(runs + 1):
            with execution.measure() as stats:
                speech = await loop.run_in_executor(
                    bot.speech_pool, execution.queued(bot.transcribe, str(voice), speech=True)
                )
            if not speech.strip():
                raise RuntimeError("В записи не обнаружена речь.")
            if index:
                rows.append(asdict(stats))
        report["speech"] = summary(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model ID from /v1/models")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--voice", type=Path, help="Optional speech sample for a separate offline Whisper test"
    )
    args = parser.parse_args()
    if args.runs < 1 or not 1 <= args.port <= 65535:
        parser.error("Нужны положительное число повторов и корректный номер порта.")
    if args.voice and not args.voice.is_file():
        parser.error("Укажите файл аудиозаписи.")
    # Set the throw-away database paths before importing any application modules.
    with tempfile.TemporaryDirectory(prefix="chloe-clients-") as directory:
        base = Path(directory)
        root = base / "project"
        root.mkdir()
        (root / "app.py").write_text("CODE = 92746\n", encoding="utf-8")
        os.environ.update(
            CHLOE_HOME=str(base / "db"),
            CHLOE_WORKDIR=str(base / "work"),
            CHLOE_PROVIDER="llama",
            CHLOE_LLAMA_URL=f"http://127.0.0.1:{args.port}/v1",
            CHLOE_LLAMA_MODEL=args.model,
            CHLOE_CTX="8192",
            CHLOE_THINK="0",
            CHLOE_NUM_PREDICT="256",
            TELEGRAM_ALLOWED_ID=str(OWNER),
            TELEGRAM_TOKEN="",
            CHLOE_TELEGRAM_PROJECT=str(root),
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        from chloe import config

        # A caller importing this entry point after starting Chloe may have a live database.
        if config.HOME != base / "db" or config.WORKDIR != base / "work":
            raise RuntimeError("Запустите замер в отдельном процессе через python -m benchmarks.clients.")
        from chloe import memory
        from chloe import telegram_bot as bot

        try:
            with open(os.devnull, "w") as sink, redirect_stdout(sink):
                report = asyncio.run(compare(root, args.runs, args.voice))
        finally:
            bot.pool.shutdown()
            bot.speech_pool.shutdown()
            for project in bot.projects.values():
                project.close()
            memory._db.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
