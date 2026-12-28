"""Exercise interruption and recovery with two fresh Python processes and OCC-4B."""

import argparse
import json
import multiprocessing
import os
import secrets
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run_turn(root, expected, resume):
    os.environ.update(
        CHLOE_HOME=str(root / "db"),
        CHLOE_WORKDIR=str(root / "work"),
        CHLOE_LLAMA_URL="http://127.0.0.1:8080/v1",
        CHLOE_CTX="8192",
        CHLOE_NUM_PREDICT="1024",
        CHLOE_THINK="0",
    )
    from chloe import memory, tools
    from chloe.agent import Agent
    from chloe.local_server import server

    session = "recovery-test"
    path = root / "work" / "log.txt"
    tools.workspace_only.set(True)
    agent = Agent(allowed_tools={"plan_task", "select_tools", "append_file", "read_file"})

    def interrupt_before_read(name, args):
        if name == "read_file" and path.read_text(encoding="utf-8") == expected:
            raise KeyboardInterrupt

    try:
        if not resume:
            selected = agent.command("/model OCC-4B", session)
            if memory.model(session) != "OCC-4B":
                raise RuntimeError(selected)
            try:
                agent.run(
                    "Сначала допиши символ B в конец файла log.txt без пробелов и переносов строк, "
                    "затем прочитай этот файл и назови его полное содержимое.",
                    session,
                    on_tool=interrupt_before_read,
                )
            except KeyboardInterrupt:
                if len(memory.tasks(session)) != 1 or ("append_file", True) not in agent.trace:
                    raise RuntimeError("Не удалось сохранить прерванное задание.") from None
                print("Изменение записано. Чтение прервано.", flush=True)
                return
            raise RuntimeError("Модель не дошла до проверки изменённого файла.")

        if memory.model(session) != "OCC-4B" or len(memory.tasks(session)) != 1:
            raise RuntimeError("После перезапуска не найден профиль или задание.")
        reply = agent.command("/resume", session)
        if (
            expected not in reply
            or path.read_text(encoding="utf-8") != expected
            or ("read_file", True) not in agent.trace
            or any(name == "append_file" and ok for name, ok in agent.trace)
            or memory.tasks(session)
            or len(memory.recent(session)) != 2
        ):
            raise RuntimeError(f"Продолжение не прошло проверку. Ответ — {reply[:250]}")
        print("Задание завершено после перезапуска. Повторной записи нет.", flush=True)
    finally:
        server.close()
        memory._db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, help="Optional path to a local OCC-4B GGUF snapshot")
    args = parser.parse_args()
    ctx = multiprocessing.get_context("spawn")
    with TemporaryDirectory(prefix="chloe-resume-") as folder:
        root = Path(folder)
        (root / "db").mkdir()
        (root / "work").mkdir()
        if args.gguf:
            path = args.gguf.expanduser().absolute()
            if not path.is_file() or path.suffix.lower() != ".gguf":
                parser.error(f"Нет файла GGUF — {path}")
            profile = {"OCC-4B": {"model": "OCC-4B", "gguf": str(path)}}
            (root / "db" / "models.json").write_text(json.dumps(profile), encoding="utf-8")
        initial = secrets.token_hex(4)
        (root / "work" / "log.txt").write_text(initial, encoding="utf-8")
        for resume in (False, True):
            process = ctx.Process(target=run_turn, args=(root, initial + "B", resume))
            process.start()
            process.join()
            if process.exitcode:
                print("Проверка восстановления не пройдена.", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
