from . import memory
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
    try:
        _loop()
    except QuitRequested:
        return


def _loop():
    agent = Agent()
    print("D.A.V.E. (local). Commands: /new  /facts  /forget <id>  /multi  /quit")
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
        elif text == "/new":
            memory.reset("cli")
            print("Chat cleared.")
            continue
        if text == "/facts":
            for i, f in memory.facts():
                print(f"{i}: {f}")
            continue
        if text.startswith("/forget "):
            memory.forget(int(text.split()[1]))
            continue
        try:
            reply = agent.run(text, "cli", confirm)
        except KeyboardInterrupt:
            print("\nВыполнение запроса прервано.")
            continue
        print(f"\ndave > {reply}")
