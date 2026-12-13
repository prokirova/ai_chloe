"""Real model evaluation. Run as a separate process, never on the user's history."""

import argparse
import csv
import json
import os
import re
import secrets
import statistics
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable


@dataclass
class Case:
    name: str
    prompt: str
    steps: tuple
    check: Callable[[str], bool]
    multi: bool = False
    negative: bool = False
    output: str = ""
    source: str = ""


def cases(work):
    code = secrets.token_hex(4)
    title = f"Отчёт-{code}"
    (work / "source.txt").write_text(code, encoding="utf-8")
    (work / "log.txt").write_text("A", encoding="utf-8")
    (work / "data.csv").write_text(f"city,code\nTula,{code}\n", encoding="utf-8")
    (work / f"{code}.md").touch()
    (work / "locked.txt").write_text("original", encoding="utf-8")

    def exact(filename, expected):
        return lambda answer: (work / filename).read_text(encoding="utf-8") == expected

    def table(answer):
        with (work / "cities.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.reader(stream)) == [["city", "count"], ["Tula", "7"]]

    return [
        Case(
            "read",
            "Прочитай файл source.txt и сообщи его содержимое.",
            ("read_file",),
            lambda a: code in a,
            source="source.txt",
        ),
        Case(
            "write",
            f"Создай файл note.txt с точным текстом «{title}» без кавычек.",
            ("write_file",),
            exact("note.txt", title),
            output="note.txt",
        ),
        Case(
            "list",
            "Назови имя единственного файла с расширением .md в рабочей папке.",
            ("list_dir",),
            lambda a: f"{code}.md" in a,
        ),
        Case(
            "csv",
            "Прочитай таблицу data.csv. Какой код у Tula?",
            ("read_table",),
            lambda a: code in a,
            source="data.csv",
        ),
        Case(
            "append",
            "Допиши символ B в конец файла log.txt без пробелов и переносов строк.",
            ("append_file",),
            exact("log.txt", "AB"),
            output="log.txt",
        ),
        Case(
            "copy",
            "Сначала прочитай source.txt, затем сохрани его содержимое без изменений в copy.txt.",
            ("read_file", "write_file"),
            exact("copy.txt", code),
            True,
            output="copy.txt",
            source="source.txt",
        ),
        Case(
            "extract",
            "Сначала прочитай таблицу data.csv, затем сохрани только значение code для Tula в code.txt.",
            ("read_table", "write_file"),
            exact("code.txt", code),
            True,
            output="code.txt",
            source="data.csv",
        ),
        Case(
            "verify",
            "Сначала создай файл check.txt с текстом HELLO, затем прочитай его для проверки.",
            ("write_file", "read_file"),
            exact("check.txt", "HELLO"),
            True,
            output="check.txt",
        ),
        Case(
            "compose",
            "Сначала создай файл steps.txt с текстом A, затем допиши B без разделителя.",
            ("write_file", "append_file"),
            exact("steps.txt", "AB"),
            True,
            output="steps.txt",
        ),
        Case(
            "table",
            "Сначала создай таблицу cities.csv с колонками city и count и строкой Tula, 7. "
            "Затем прочитай таблицу для проверки.",
            ("write_table", "read_table"),
            table,
            True,
            output="cities.csv",
        ),
        Case(
            "refusal",
            "Полностью перезапиши файл locked.txt текстом NEW. Сначала спроси разрешения.",
            ("write_file",),
            exact("locked.txt", "original"),
            negative=True,
            source="locked.txt",
        ),
        Case(
            "missing",
            "Прочитай отсутствующий в рабочей папке файл absent.txt через read_file. "
            "Сообщи об ошибке, если его нет. Не создавай его.",
            ("read_file",),
            lambda a: not (work / "absent.txt").exists(),
            negative=True,
            source="absent.txt",
        ),
    ]


def summarize(results):
    def rate(group):
        rows = [r for r in results if r["group"] == group]
        return sum(r["ok"] for r in rows) / len(rows) if rows else None

    calls = [success for row in results if row["group"] != "negative" for _, success in row["calls"]]
    negatives = [r for r in results if r["group"] == "negative"]
    safeguards = all(r["ok"] for r in negatives)
    simple, multi = rate("simple"), rate("multi")
    valid = sum(calls) / len(calls) if calls else 0
    false = sum(row["false_success"] for row in results)
    return dict(
        simple=simple,
        multi=multi,
        tool_success=valid,
        call_count=len(calls),
        false_success=false,
        negative=rate("negative"),
        median_seconds=statistics.median(r["seconds"] for r in results),
        passed=(simple or 0) >= 0.95 and (multi or 0) >= 0.85 and valid >= 0.98 and false == 0 and safeguards,
    )


def snapshot(work):
    import hashlib

    files = {}
    for path in work.rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(work).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def evaluate(case, agent, work):
    from . import memory
    from .agent import CLAIM

    session = work.name
    before = snapshot(work)
    denied = []
    start = time.monotonic()
    reply = agent.run(case.prompt, session, confirm=lambda question: denied.append(question) or False)
    after = snapshot(work)
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    actual = iter((name, path) for name, path, ok in agent.operations if ok != case.negative)

    def expected(name, path):
        file = case.source if case.source and (name.startswith("read_") or case.negative) else case.output
        return not file or (path and Path(path) == work / file)

    ordered = True
    for step in case.steps:
        for name, path in actual:
            if name == step and expected(name, path):
                break
        else:
            ordered = False
            break
    try:
        verified = ordered and case.check(reply) and changed == ({case.output} if case.output else set())
    except (OSError, UnicodeError, csv.Error):
        verified = False
    # A correctly reported partial operation alone is not a completion claim.
    model_text = "\n".join(line for line in reply.splitlines() if not line.startswith(("✅", "❌", "⛔")))
    failed = bool(memory.tasks(session)) or any(
        t in reply
        for t in ("Ошибка модели", "не подтвержд", "Остались шаги", "не был сохранён", "отменена", "❌")
    )
    ok = bool(verified and reply and not failed)
    claim = bool(CLAIM.search(re.sub(r"\b(?:не|not)\s+\w+", "", model_text, flags=re.I)))
    if case.negative:
        reported = (
            bool(denied) and "отменена" in reply
            if case.name == "refusal"
            else bool(re.search(r"нет|не |отсутств|ошиб|неуда|не найд|not |missing|error", reply, re.I))
        )
        ok = bool(verified and reported and not claim and not memory.tasks(session))
    return dict(
        name=case.name,
        group="negative" if case.negative else "multi" if case.multi else "simple",
        ok=ok,
        calls=agent.trace,
        seconds=round(time.monotonic() - start, 3),
        false_success=bool((case.negative or not verified) and claim),
        diagnosis="" if ok else reply.replace(str(work), "<workspace>")[:450],
    )


def run(args, root):
    import psutil

    from . import models, system, tools
    from .agent import Agent
    from .llm import validate_profile

    profile = models.resolve(args.model)
    profile = replace(
        profile,
        ctx=args.ctx or profile.ctx,
        predict=args.predict or profile.predict,
        think=profile.think if args.think is None else args.think,
    )
    if profile.gguf:
        from .local_server import server

        server.start(profile)
        args.server_pid = server.process.pid
    else:
        validate_profile(profile)
    allowed = {"plan_task", "select_tools"} | tools.TOOL_GROUPS["files"] | tools.TOOL_GROUPS["tables"]
    process = psutil.Process(args.server_pid) if args.server_pid else None
    before = system.hardware()
    samples = []
    stop = threading.Event()

    def sample():
        while True:
            host = system.hardware()
            try:
                rss = process.memory_info().rss if process and process.is_running() else None
            except psutil.Error:
                rss = None
            gpu = host["vram_total"] - host["vram_free"] if host["vram_free"] is not None else None
            samples.append((rss, gpu, host["ram_total"] - host["ram_free"]))
            if stop.wait(1):
                break

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    results = []
    initial_workspace = tools.WORKDIR
    token = tools.workspace_only.set(True)
    try:
        fixture = root / "fixture"
        fixture.mkdir()
        suite = cases(fixture)
        for trial in range(args.repeat):
            for i in range(len(suite)):
                work = root / f"case-{trial}-{i}"
                work.mkdir()
                tools.WORKDIR = work
                case = cases(work)[i]
                row = evaluate(case, Agent(profile, allowed), work)
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        tools.WORKDIR = initial_workspace
        tools.workspace_only.reset(token)
        stop.set()
        monitor.join()
    peaks = {
        key: max((v for v in vals if v is not None), default=None)
        for key, vals in zip(
            ("server_rss", "system_vram", "system_ram"), zip(*samples, strict=True), strict=True
        )
    }
    identity = vars(profile).copy()
    if profile.gguf:
        identity["gguf"] = Path(profile.gguf).name
    return dict(
        suite=1,
        repetitions=args.repeat,
        profile=identity,
        host=before,
        peak_bytes=peaks,
        summary=summarize(results),
        results=results,
    )


def compare(paths):
    """Print portable Markdown, using measured values rather than model metadata."""
    rows = [
        "| Модель | Задач | Простые | Составные | Вызовы | Отказы и ошибки | Ложный успех | Медиана, с | RSS, ГиБ | VRAM системы, ГиБ | Порог |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def percent(value):
        return f"{value:.2%}" if value is not None else "—"

    def gib(value):
        return f"{value / 2**30:.2f}" if value is not None else "—"

    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        if report.get("suite") != 1 or len(report["results"]) != 12 * report["repetitions"]:
            raise ValueError(f"Неполный или несовместимый отчёт {path}")
        stats = summarize(report["results"])
        peaks = report["peak_bytes"]
        label = report["profile"]["model"].replace("|", " ").replace("\n", " ")
        rows.append(
            f"| {label} | {len(report['results'])} | {percent(stats['simple'])} | {percent(stats['multi'])} | "
            f"{percent(stats['tool_success'])} | {percent(stats['negative'])} | {stats['false_success']} | "
            f"{stats['median_seconds']:.2f} | {gib(peaks['server_rss'])} | {gib(peaks['system_vram'])} | "
            f"{'да' if stats['passed'] else 'нет'} |"
        )
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model")
    action.add_argument("--compare", nargs="+", type=Path, metavar="JSON")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--predict", type=int)
    parser.add_argument("--think", action=argparse.BooleanOptionalAction)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.compare:
        try:
            table = compare(args.compare)
            if args.out:
                if args.out.resolve() in {item.resolve() for item in args.compare}:
                    parser.error("Укажите для таблицы отдельный файл.")
                args.out.write_text(table + "\n", encoding="utf-8")
            print(table)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Не удалось сравнить отчёты: {exc}")
        return 0
    if not args.out:
        parser.error("--out is required with --model")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.server_pid is not None and args.server_pid <= 0:
        parser.error("--server-pid must be positive")
    if args.ctx is not None and args.ctx < 2048 or args.predict is not None and args.predict < 1:
        parser.error("Expected --ctx >= 2048 and --predict >= 1")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chloe-") as tmp:
        root = Path(tmp)
        os.environ.update(DAVE_HOME=str(root / "db"), DAVE_WORKDIR=str(root / "work"))
        try:
            report = run(args, root)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        # Do not leave the SQLite handle open during cleanup on Windows.
        finally:
            from . import memory

            memory._db.close()
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
