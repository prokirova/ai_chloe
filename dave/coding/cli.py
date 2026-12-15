"""Interactive project shell and one-shot coding tasks."""

import argparse
import re
import sqlite3
import sys

from .. import memory
from ..answers import is_yes
from .project import MODES, Project


def safe_print(value):
    print(re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "�", str(value)), flush=True)


def confirm(question):
    safe_print(question)
    try:
        return is_yes(input("Разрешить? [y/N] "))
    except EOFError:
        return False


def interact(project):
    safe_print(project.command("/project"))
    safe_print("/help · /mode plan|build|debug|review · /multi · /close")
    while True:
        try:
            line = memory.clean(input(f"{project.mode} > ")).strip()
            if line in ("/quit", "quit", "/close"):
                return 0
            if line == "/multi":
                parts = []
                while True:
                    part = memory.clean(input("... "))
                    if part.strip() in ("/send", "/cancel"):
                        break
                    parts.append(part)
                line = "\n".join(parts) if part.strip() == "/send" else ""
            if line:
                safe_print(project.command(line))
        except EOFError:
            return 0
        except KeyboardInterrupt:
            safe_print("\nПрервано. Проверьте /tasks и /checkpoints.")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m dave code", description=__doc__)
    parser.add_argument("path", nargs="?", default=".")
    parser.add_argument("--mode", choices=MODES, default="plan")
    parser.add_argument("--model")
    parser.add_argument("--task", help="Single task or project command")
    parser.add_argument("--apply", action="store_true", help="Approve file edits in this project")
    parser.add_argument(
        "--allow-tests",
        action="store_true",
        help="Run project tests with your permissions. Trusted repositories only.",
    )
    parser.add_argument("--test-command", help="Explicit test command, without shell expansion")
    parser.add_argument("--timeout", type=int, default=120, help="Test timeout in seconds")
    args = vars(parser.parse_args(argv))
    root = args.pop("path")
    task = args.pop("task")
    try:
        with Project(root, confirm=confirm, notify=safe_print, **args) as project:
            if task is None:
                return interact(project)
            result = project.command(task)
            safe_print(result)
            return project.exit_code
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        safe_print(f"Ошибка проекта — {exc}")
        return 2
    except KeyboardInterrupt:
        safe_print("\nПрервано. Проверьте /tasks и /checkpoints.")
        return 130
