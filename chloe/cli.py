import argparse
import sys

from . import APP_NAME, config, core, memory, models
from .agent import Agent
from .answers import is_yes


class QuitRequested(BaseException):
    pass


def read_input(prompt):
    line = memory.clean(input(prompt))
    if line.strip().casefold() in {"quit", "/quit"}:
        raise QuitRequested
    return line


def confirm(q):
    return is_yes(read_input(f"\n⚠️  {q}\n   Разрешить? [да/Нет] "))


def main(argv=()):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m chloe")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--api", action="store_const", dest="switch", const="/api")
    choice.add_argument("--local", action="store_const", dest="switch", const="/local")
    choice.add_argument("--model")
    options = parser.parse_args(argv)
    if options.switch or options.model is not None:
        try:
            _, selection = models.select(
                "cli",
                memory.model("cli") or config.LLM_PROVIDER,
                options.switch or "/model",
                options.model or "",
            )
            if options.switch == "/local":
                print(selection)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    agent = Agent()
    try:
        _loop(agent)
    except (QuitRequested, EOFError):
        return
    finally:
        agent.close()


def _loop(agent):
    current = memory.model("cli") or config.LLM_PROVIDER
    print(f"{APP_NAME} · {current} · /api /local /model /models /project [путь]")
    print("/hardware /permissions /tasks /resume [id] /discard <id> /new /facts /forget <id> /multi /quit")
    while True:
        try:
            text = read_input("\nyou > ").strip()
        except KeyboardInterrupt:
            print("\nВвод отменён. Для выхода введи /quit.")
            continue
        except EOFError:
            break
        if not text:
            continue
        if text.split()[0] == "/project":
            from .coding.cli import main as project_main

            parts = text.split(maxsplit=1)
            project_main(["--", parts[1].strip('"') if len(parts) == 2 else "."])
            continue
        if text == "/multi":  # several lines as ONE request; finish with /send (or /cancel)
            lines = []
            while True:
                try:
                    line = read_input("... ")
                except (EOFError, KeyboardInterrupt):
                    lines = []
                    break
                if line.strip() == "/send":
                    break
                if line.strip() == "/cancel":
                    lines = []
                    break
                lines.append(line)
            text = "\n".join(lines).strip()
            if not text:
                print("(empty, nothing sent)")
                continue
        try:
            reply = core.respond(agent, text, "cli", confirm)
        except KeyboardInterrupt:
            print("\nВыполнение прервано. /tasks — список, /resume — продолжить.")
            continue
        print(f"\n{APP_NAME} > {reply}")
