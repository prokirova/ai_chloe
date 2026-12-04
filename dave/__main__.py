import sys

if len(sys.argv) > 1 and sys.argv[1] == "telegram":
    from .telegram_bot import main
else:
    from .cli import main
main()
