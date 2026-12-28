"""Start a single local server. No reloads or multiple processes sharing the same queue."""

import argparse
from pathlib import Path

import uvicorn

from .auth import credential
from .extensions import load_registry


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m chloe serve", description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument(
        "--project", action="append", type=Path, default=[], help="Allow this exact project root"
    )
    parser.add_argument("--extensions", type=Path, help="Trusted local registry configuration")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent job slots (1-16)")
    parser.add_argument("--approval-timeout", type=int, default=300, help="Seconds before refusing a request")
    parser.add_argument("--allow-group", choices=["web", "desktop", "shell"], action="append", default=[])
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 1 <= args.workers <= 16 or args.approval_timeout < 1:
        parser.error("Проверьте порт, число обработчиков и таймаут.")
    from .api import create_app

    try:
        token = credential(create=True)
        registry = load_registry(args.extensions)
        app = create_app(
            token,
            projects=args.project,
            groups=args.allow_group,
            registry=registry,
            workers=args.workers,
            approval_timeout=args.approval_timeout,
        )
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(f"Chloe · http://127.0.0.1:{args.port}/v1 · python -m chloe connect --port {args.port}", flush=True)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=args.port,
        proxy_headers=False,
        access_log=False,
        ws="none",
        timeout_graceful_shutdown=3,
    )
