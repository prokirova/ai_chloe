from . import memory
from .agent import Agent
from .answers import is_yes


def confirm(q):
    ans = input(f"\n⚠️  {q}\n   Allow? [y/N] ")
    ok = is_yes(ans)
    if not ok:
        print(f"   (got {ans!r} - treated as NO. Type y or yes to allow)")
    return ok


def main():
    agent = Agent()
    print("D.A.V.E. (local). Commands: /new  /facts  /forget <id>  /quit")
    while True:
        try:
            text = memory.clean(input("\nyou > ")).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/new":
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
        reply = agent.run(text, "cli", confirm)
        print(f"\ndave > {reply}")