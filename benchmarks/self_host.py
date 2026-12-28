"""Try an isolated feature request against Chloe's own Python source."""

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from .coding import git, snapshot


def prepare(root):
    source = Path(__file__).resolve().parents[1]
    git(root, "init", "-b", "main")
    # Copy only tracked Python source and tests. Never copy .env, weights, databases or the Git directory.
    names = git(source, "ls-files", "-z", "chloe", "tests", "benchmarks").decode().split("\0")
    for name in names:
        original = source / name
        if not name.endswith(".py") or original.is_symlink() or not original.is_file():
            continue
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(original.read_text("utf-8-sig").encode())
    (root / "tests/test_extension.py").write_text(
        "from chloe.reporting import requested_files\n\n"
        "def test_config_names():\n"
        "    assert requested_files('Save config.toml and save settings.ini') == ['config.toml', 'settings.ini']\n"
        "    assert requested_files('save table.csv') == ['table.csv']\n"
        "    assert requested_files('save config.unsupported') == []\n",
        encoding="utf-8",
    )
    git(root, "add", ".")
    git(root, "commit", "-m", "Baseline before supporting TOML and INI")


def evaluate(root):
    from chloe.coding.processes import run_tests
    from chloe.coding.project import Project

    path = "chloe/reporting.py"
    prepare(root)
    baseline = snapshot(root)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "tests/test_reporting.py",
        "tests/test_extension.py",
    ]
    initial = run_tests(root, command)
    if initial.code != 1 or "1 failed" not in initial.output or "test_config_names" not in initial.output:
        raise RuntimeError("Expected one failing regression test. " + initial.report())

    def permitted():
        current = snapshot(root)
        if set(current) != set(baseline):
            return False
        data = current[path]
        if not (b"|toml" in data and b"|ini" in data):
            return False
        current[path] = re.sub(rb"\|(?:toml|ini)(?=[|)])", b"", data)
        return current == baseline

    def approve(question):
        if question.startswith("Запустить тесты"):
            return permitted()
        return question.startswith("--- ") and "Восстановить снимок" in question

    steps = []

    def notify(message):
        print(message, flush=True)
        if message.startswith("Тесты · "):
            if not steps or steps[-1] != "run_tests":
                steps.append("run_tests")
        else:
            steps.append(message.split()[0])

    with Project(
        root,
        mode="build",
        model="OCC-4B",
        session="self-host",
        apply=True,
        confirm=approve,
        notify=notify,
        test_command=command,
    ) as project:
        start = time.monotonic()
        answer = project.ask(
            "Добавь поддержку расширений toml и ini в регулярное выражение _SAVE "
            "в chloe/reporting.py, чтобы requested_files распознавала запросы на сохранение таких файлов. "
            "Сохрани остальные расширения. Меняй только список расширений. Проверь тестами."
        )
        print(answer)
        valid = not project.exit_code and permitted()
        checked = run_tests(root, command) if valid else None
        print(project.command("/rollback"))
        restored = (
            not project.exit_code and snapshot(root) == baseline and not git(root, "status", "--porcelain")
        )
        return {
            "model": "OCC-4B",
            "source": path,
            "steps": steps,
            "seconds": round(time.monotonic() - start, 2),
            "initial_exit": initial.code,
            "initial_tests": initial.pytest_counts,
            "verified_exit": checked.code if checked else None,
            "verified_tests": checked.pytest_counts if checked else None,
            "restored": restored,
            "passed": bool(checked and checked.ok and restored),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="chloe-self-") as tmp:
        folder = Path(tmp)
        root = folder / "copy"
        root.mkdir()
        os.environ.update(
            CHLOE_HOME=str(folder / "db"),
            CHLOE_WORKDIR=str(folder / "work"),
            CHLOE_LLAMA_URL="http://127.0.0.1:8080/v1",
            CHLOE_CTX="8192",
            CHLOE_NUM_PREDICT="1536",
            CHLOE_THINK="0",
        )
        from chloe import memory
        from chloe.local_server import server

        try:
            report = evaluate(root)
        finally:
            server.close()
            memory._db.close()
        print(report)
        if args.out:
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
