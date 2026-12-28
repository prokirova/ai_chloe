"""Terminal adapter for a running Chloe server."""

import argparse
import sys

import httpx

from ..console import confirm, safe_print
from .client import UNAVAILABLE, Client


def progress(event):
    kind = event["type"]
    data = event["data"]
    if kind == "tool.started":
        safe_print(f"· {data['name']}")
    elif kind == "checkpoint.saved":
        safe_print(f"· Снимок #{data['number']}")


def display(job):
    safe_print(job["result"] or job["status"])
    return int(job["status"] != "succeeded")


def run(client, args):
    if args.list:
        for session in client.request("GET", "sessions"):
            safe_print(f"{session['id']} · {session['mode']} · {session['project'] or session['title']}")
        return 0
    if args.follow:
        return display(client.follow(args.follow, confirm, progress))
    if args.session:
        session = client.request("GET", f"sessions/{args.session}")
        options = {
            k: v for k, v in vars(args).items() if k in {"mode", "model", "extensions"} and v is not None
        }
        if options:
            session = client.request("PATCH", f"sessions/{args.session}", json=options)
    else:
        session = client.create(
            project=args.project, mode=args.mode, model=args.model, extensions=args.extensions or []
        )
    sid = session["id"]
    safe_print(f"Chloe · {sid} · {session['mode']} · {session['model']}")
    if args.task is None:
        safe_print(
            "/api /local /model /models /history /tools /tool <name> <json> /jobs /pause /resume /cancel /follow /new /quit"
        )
    while True:
        try:
            text = (args.task if args.task is not None else input("you > ")).strip()
            if text in {"/quit", "/close", "quit"}:
                return 0
            if not text:
                if args.task is not None:
                    return 1
                continue
            reply = client.action(sid, text, confirm, progress)
            if reply is not None:
                safe_print(reply)
                if args.task is not None:
                    return 0
                continue
            job = client.submit(sid, text)
            safe_print(f"Задание · {job['id']}")
            if args.detach:
                return 0
            code = display(client.follow(job["id"], confirm, progress))
            if args.task is not None:
                return code
        except EOFError:
            return 0
        except KeyboardInterrupt:
            safe_print("\nОжидание прервано. Задания на сервере остаются доступны через /jobs.")
            if args.task is not None:
                return 130
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            safe_print(UNAVAILABLE if isinstance(exc, httpx.HTTPError) else str(exc))
            if args.task is not None:
                return 1


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m chloe connect", description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--list", action="store_true")
    destination.add_argument("--session")
    destination.add_argument("--project")
    destination.add_argument("--follow", help="Follow an existing server job")
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=["plan", "build", "debug", "review", "chat"])
    parser.add_argument("--extension", dest="extensions", action="append")
    parser.add_argument("--task")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args(argv)
    if args.detach and not args.task:
        parser.error("--detach требует --task")
    try:
        with Client(args.port) as client:
            return run(client, args)
    except httpx.HTTPError:
        safe_print(
            f"Сервер Chloe недоступен. В другом терминале запустите python -m chloe serve --port {args.port}. "
            "Для чата без сервера используйте python -m chloe или python -m chloe --api."
        )
        return 1
    except (ValueError, RuntimeError, OSError) as exc:
        safe_print(str(exc))
        return 1
    except KeyboardInterrupt:
        return 130
