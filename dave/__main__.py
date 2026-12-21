import sys


def start():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command in {"serve", "server"}:
        from .platform.server import main
    elif command == "connect":
        from .platform.cli import main
    elif command == "code":
        from .coding.cli import main
    elif command == "telegram":
        from .telegram_bot import main
    elif command in {"--help", "-h"}:
        print("python -m dave [--api | --local | --model ПРОФИЛЬ]")
        print("python -m dave [code | telegram | serve | connect] [--help]")
        return 0
    elif command == "--version":
        from pathlib import Path

        print((Path(__file__).resolve().parents[1] / "VERSION").read_text().strip())
        return 0
    else:
        from .cli import main

        return main(sys.argv[1:])
    return main(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(start())
