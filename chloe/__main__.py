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
        print("python -m chloe [--api | --local | --model ПРОФИЛЬ]")
        print("python -m chloe [code | telegram | serve | connect] [--help]")
        return 0
    elif command == "--version":
        from . import version

        print(version())
        return 0
    else:
        from .cli import main

        return main(sys.argv[1:])
    return main(sys.argv[2:])


if __name__ == "__main__":
    from .migration import MigrationError

    try:
        raise SystemExit(start())
    except MigrationError as error:
        raise SystemExit(f"Chloe · {error}") from None
