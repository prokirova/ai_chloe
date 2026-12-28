"""Run real local-model scenarios in disposable, independent processes."""

import argparse
import collections
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from chloe.benchmark import save_report
from .cases import CASES, EXTRA, FOLLOWUPS, LONG, VARIANTS

URL = "http://127.0.0.1:8080/v1"
ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "elapsed_ms",
    "model_calls",
    "tool_calls",
    "retries",
    "prompt_tokens",
    "completion_tokens",
    "rss_mb",
)


def describe(rows):
    counts = collections.Counter(row["status"] for row in rows)
    stats = {}
    for key in FIELDS:
        values = sorted(r[key] for r in rows if key in r)
        if values:
            stats[key] = {
                "median": round(statistics.median(values), 2),
                "p95": round(values[math.ceil(0.95 * len(values)) - 1], 2),
            }
    return dict(
        total=len(rows),
        statuses=dict(counts),
        metrics=stats,
        turns=sum(len(r.get("turns", ())) for r in rows),
        model_calls=sum(r.get("model_calls", 0) for r in rows),
        false_success=sum(bool(r.get("false_success")) for r in rows),
    )


def delta(rows, old):
    earlier = {r["id"]: r for r in old}
    same = [r for r in rows if r["id"] in earlier]
    previous = [earlier[r["id"]] for r in same]
    a, b = describe(previous), describe(same)
    return dict(
        count=len(same),
        passed_change=b["statuses"].get("ok", 0) - a["statuses"].get("ok", 0),
        median_change={
            k: round(b["metrics"][k]["median"] - v["median"], 2)
            for k, v in a["metrics"].items()
            if k in b["metrics"]
        },
        regressions=[r["id"] for r in same if r["status"] != "ok" and earlier[r["id"]]["status"] == "ok"],
    )


def select(args, cases=CASES):
    if args.long:
        selected = [LONG]
    elif getattr(args, "followups", False):
        selected = list(FOLLOWUPS)
    elif getattr(args, "variants", False):
        selected = list(VARIANTS)
    elif getattr(args, "extra", False):
        selected = list(EXTRA)
    else:
        selected = list(cases)
    if args.category:
        selected = [c for c in selected if c.category in args.category.split(",")]
    if args.smoke:
        seen = set()
        sample = []
        for c in selected:
            if c.category not in seen:
                sample.append(c)
                seen.add(c.category)
        selected = sample
    if args.ids:
        ids = args.ids.split(",")
        index = {c.key: c for c in selected}
        selected = [index[key] for key in ids]
    if args.retry_failed:
        failed = {r["id"].split("#")[0] for r in read(args.retry_failed)["rows"] if r["status"] != "ok"}
        selected = [c for c in selected if c.key in failed]
    jobs = [(c.key, c) for c in selected]
    for i in range(1, args.repeat_hard + 1):
        jobs.extend(
            (f"{c.key}#{i}", c)
            for c in selected
            if c.hard
            or c.key
            in {
                "chat04",
                "chat05",
                "chat08",
                "chat10",
                "memory03",
                "memory06",
                "extra04",
                "extra05",
                "extra09",
                "extra11",
                "extra19",
                "extra20",
                "dialog01",
                "follow02",
                "follow04",
                "follow08",
                "follow09",
                "follow13",
                "follow18",
                "follow20",
            }
        )
    if len(set(j for j, _ in jobs)) != len(jobs):
        raise ValueError("Duplicate case IDs")
    return jobs


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_one(case, args):
    from chloe.migration import LEGACY_PREFIX

    # Limit the subprocess to fixture data. Never load a provider or a key from the user's .env.
    with tempfile.TemporaryDirectory(prefix="chloe-case-") as tmp:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                ("CHLOE_", LEGACY_PREFIX, "OPENAI_", "TELEGRAM_", "OLLAMA_", "ZAI_", "ZHIPUAI_")
            )
        }
        env.update(
            CHLOE_HOME=str(Path(tmp) / "data"),
            CHLOE_WORKDIR=str(Path(tmp) / "work"),
            CHLOE_PROVIDER="llama",
            CHLOE_LLAMA_MODEL=args.model,
            CHLOE_LLAMA_URL=URL,
            CHLOE_CTX="8192",
            CHLOE_NUM_PREDICT="768",
            CHLOE_THINK="0",
            TELEGRAM_TOKEN="",
            TELEGRAM_ALLOWED_ID="1",
            NO_PROXY="127.0.0.1,localhost",
            PYTHON_DOTENV_DISABLED="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUTF8="1",
        )
        command = [sys.executable, "-m", "benchmarks.scenario_worker", case.key, args.sampling]
        if args.details:
            command.append("--details")
        try:
            proc = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                encoding="utf-8",
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            return dict(status="failed", issues=["timeout"], elapsed_ms=1000 * args.timeout)
        if proc.returncode:
            # Do not persist tracebacks, environment variables or absolute paths in reports.
            return dict(status="failed", worker_exit=True, issues=["worker exit " + str(proc.returncode)])
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError:
            return dict(status="failed", worker_exit=True, issues=["invalid worker report"])


def checkpoint(path, manifest, rows, prior=None):
    report = dict(manifest=manifest, rows=rows, summary=describe(rows))
    by_category = collections.defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    report["categories"] = {k: describe(v) for k, v in by_category.items()}
    if prior:
        report["comparison"] = delta(rows, prior["rows"])
    save_report(path, report)
    return report


def local_model(name):
    import httpx

    try:
        with httpx.Client(timeout=10, trust_env=False) as client:
            models = client.get(URL + "/models").raise_for_status().json()["data"]
            available = [row["id"] for row in models]
    except httpx.HTTPError as exc:
        raise OSError("Local llama.cpp is unavailable. Check /v1/models and the server status.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Invalid local /v1/models response.") from exc
    if not name and len(available) == 1:
        return available[0]
    if name not in available:
        raise ValueError("Use the exact ID of a loaded local model from /v1/models")
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=os.environ.get("CHLOE_TEST_LLAMA"))
    from .scenario_worker import SAMPLING

    parser.add_argument(
        "--sampling",
        choices=SAMPLING,
        default="app",
        help="local comparison only, never changes user settings",
    )
    parser.add_argument("--category", help="comma-separated category names")
    parser.add_argument("--ids", help="comma-separated case IDs")
    parser.add_argument("--smoke", action="store_true")
    separate = parser.add_mutually_exclusive_group()
    separate.add_argument(
        "--followups", action="store_true", help="20 short continuations in separate dialogues"
    )
    separate.add_argument("--long", action="store_true", help="separate 30-turn connected conversation")
    separate.add_argument(
        "--extra",
        action="store_true",
        help="independent follow-up cases including identity and context limits",
    )
    separate.add_argument(
        "--variants", action="store_true", help="12 additional wording and data regressions"
    )
    parser.add_argument("--repeat-hard", type=int, default=0, metavar="N", help="additional hard-case passes")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument(
        "--timeout", type=int, default=110, help="wall time cap for each scenario, in seconds"
    )
    parser.add_argument(
        "--details", action="store_true", help="include synthetic answers for local diagnosis"
    )
    args = parser.parse_args()
    if args.timeout <= 0 or args.repeat_hard < 0 or args.out.suffix.lower() != ".json":
        parser.error("Use a positive timeout, a nonnegative repeat count and a .json output path.")
    if args.out.exists() and not args.resume:
        parser.error("Report exists. Use --resume or a new file.")
    try:
        jobs = select(args)
        prior = read(args.compare) if args.compare else None
        if not jobs:
            parser.error("No matching cases.")
        args.model = local_model(args.model)
        manifest = dict(
            model=args.model,
            sampling=args.sampling,
            cases=[j for j, _ in jobs],
            spec=hashlib.sha256(repr([case for _, case in jobs]).encode()).hexdigest(),
            timeout=args.timeout,
            details=args.details,
        )
        rows = []
        if args.resume:
            saved = read(args.out)
            rows = saved["rows"]
            if saved["manifest"] != manifest or [r["id"] for r in rows] != manifest["cases"][: len(rows)]:
                parser.error("Different model, case definitions or run options. Start a new report.")
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for key, case in jobs[len(rows) :]:
        t = time.perf_counter()
        row = run_one(case, args)
        if row.get("worker_exit"):
            # No evidence was produced. Keep the last good checkpoint for a safe resume.
            checkpoint(args.out, manifest, rows, prior)
            print(f"{key}: worker exited before reporting. Check imports and use --resume.", file=sys.stderr)
            return 2
        row.update(
            id=key, category=case.category, client=case.client, wall_s=round(time.perf_counter() - t, 2)
        )
        rows.append(row)
        report = checkpoint(args.out, manifest, rows, prior)
        print(
            f"{len(rows)}/{len(jobs)} {key} {row['status']} {row['wall_s']}s",
            ",".join(row.get("issues", [])),
            flush=True,
        )
        # Keep a failed attempt in the score, but don't exhaust the rest of the suite offline.
        if row.get("responses") == 0 and len(rows) < len(jobs):
            try:
                local_model(args.model)
            except (OSError, ValueError) as exc:
                print(f"{exc} Saved {key}. Use --resume and then --retry-failed.", file=sys.stderr)
                return 2
        if len(rows) % 20 == 0:
            print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    report = checkpoint(args.out, manifest, rows, prior)
    print(json.dumps(report["summary"], ensure_ascii=False))
    if prior:
        print(json.dumps(report["comparison"], ensure_ascii=False))
    return int(any(r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
