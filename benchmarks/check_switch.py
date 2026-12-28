"""Run the local three-model conversation check in its own Python process."""

import os
import secrets
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check_conversation():
    from chloe import memory
    from chloe.agent import Agent
    from chloe.local_server import server

    session = "switch-test"
    agent = Agent(allowed_tools=set())
    marker = "M-" + secrets.token_hex(4)
    for turn, key in enumerate(("OCC-4B", "Ornith-1.5-9B", "NeoHorse-1-9B", "OCC-4B"), start=1):
        previous_server = server.process
        history = memory.recent(session)
        description = agent.command("/model " + key, session)
        if memory.model(session) != key:
            raise RuntimeError(description)
        if memory.recent(session) != history:
            raise RuntimeError(f"{key} изменил историю при выборе профиля.")
        question = (
            f"Перепиши строку «{marker}» без изменений, включая префикс и дефис. Ответь только этой строкой."
            if turn == 1
            else "Повтори строку из кавычек в моём первом сообщении в этом чате. "
            "Сохрани все символы, включая префикс и дефис. Ответь только этой строкой."
        )
        answer = agent.run(question, session)
        expected = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        if memory.recent(session) != expected:
            raise RuntimeError(f"{key} нарушил порядок сообщений в истории.")
        if memory.tasks(session):
            raise RuntimeError(f"{key} не завершил запрос. Ответ — {answer[:200]}")
        if marker not in answer:
            raise RuntimeError(f"{key} ожидался код {marker}, получен ответ — {answer[:200]}")
        if previous_server is not None and previous_server.poll() is None:
            raise RuntimeError("Предыдущий дочерний сервер остался запущенным.")
        print(f"{key} · код совпал, сообщений в чате — {len(expected)}", flush=True)


def main():
    # Configure the throwaway SQLite database before chloe.config is imported.
    with TemporaryDirectory(prefix="chloe-switch-") as root:
        os.environ.update(
            CHLOE_HOME=str(Path(root) / "db"),
            CHLOE_WORKDIR=str(Path(root) / "work"),
            CHLOE_CTX="8192",
            CHLOE_NUM_PREDICT="256",
            CHLOE_THINK="0",
            CHLOE_LLAMA_URL="http://127.0.0.1:8080/v1",
        )
        from chloe import memory
        from chloe.local_server import server

        try:
            check_conversation()
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
        finally:
            server.close()
            memory._db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
