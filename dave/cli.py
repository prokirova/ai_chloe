import sys

from . import core, memory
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
    ans = read_input(f"\n⚠️  {q}\n   Allow? [y/N] ")
    ok = is_yes(ans)
    if not ok:
        print(f"   (got {ans!r} - treated as NO. Type y or yes to allow)")
    return ok


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        _loop()
    except (QuitRequested, EOFError):
        return


def _loop():
    agent = Agent()
    print("Chloe · /project [path] /model /models /hardware /permissions /tasks /resume [id] /discard <id> /new  /facts  /forget <id>  /multi  /quit")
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
        print(f"\nChloe > {reply}")
