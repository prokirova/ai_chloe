import sys

if len(sys.argv) > 1 and sys.argv[1] == "code":
    from .coding.cli import main
    raise SystemExit(main(sys.argv[2:]))
elif len(sys.argv) > 1 and sys.argv[1] == "telegram":
    from .telegram_bot import main
else:
    from .cli import main
main()
