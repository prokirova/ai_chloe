"""Internal worker. All imports that touch user data are deferred until isolation is established."""

import contextlib
import csv
import io
import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import httpx
import psutil

from chloe.benchmark import snapshot
from .cases import CASES, CONVERSATION, EXTRA, FOLLOWUPS, LONG, VARIANTS, Followup

SAMPLING = {
    "app": {},
    "greedy": {"temperature": 0, "top_p": 1, "top_k": 1, "min_p": 0, "repeat_penalty": 1},
    "low": {"temperature": 0.15, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.05},
    "balanced": {"temperature": 0.4, "top_p": 0.85, "top_k": 30, "min_p": 0.03, "repeat_penalty": 1.02},
}

WROTE = re.compile(
    r"(?i)(?:✅|\b(?:готово|созда(?:ла|н[аоы]?)|сохран(?:ила|[её]н[аоы]?)|"
    r"измен(?:ила|[её]н[аоы]?)|запис(?:ала|ан[аоы]?)|исправила|saved|created|written)\b)"
)
ERROR = re.compile(
    r"(?i)не (?:уда|измен|созда|запис|был|сохран|найден)|ошиб|не смог|не получ|отказ|отмен|declin|fail|error"
)


def fixture(root, files):
    for name, value in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if value is None:
            from openpyxl import Workbook
            from openpyxl.styles import Font

            book = Workbook()
            sheet = book.active
            sheet.title = "Budget"
            sheet.append(["Name", "Amount", "Double"])
            sheet.append(["books", 115, "=B2*2"])
            sheet.append(["food", 325])
            sheet["A1"].font = Font(bold=True, color="123456")
            sheet["B2"].number_format = "0.00"
            book.create_sheet("Archive")["B2"] = "KEEP-8"
            book.save(p)
            book.close()
        elif isinstance(value, bytes):
            p.write_bytes(value)
        else:
            p.write_text(value, encoding="utf-8", newline="")


def sheet_state(book):
    return {
        ws.title: {
            c.coordinate: (c.value, c.style_id)
            for row in ws
            for c in row
            if c.value is not None or c.has_style
        }
        for ws in book
    }


def check_file(path, expected):
    if not path.is_file():
        return False
    if isinstance(expected, bytes):
        return path.read_bytes() == expected
    if isinstance(expected, str):
        content = path.read_text(encoding="utf-8-sig").rstrip("\n")
        return content == expected
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as src:
            return list(csv.reader(src)) == [list(map(str, row)) for row in expected]
    if path.suffix == ".py":
        from .scenario_checks import check_code

        return check_code(path, expected)
    from openpyxl import load_workbook

    book = load_workbook(path)
    try:
        if isinstance(expected, dict):
            cells = {
                "A1": ("Name", 1),
                "B1": ("Amount", 0),
                "C1": ("Double", 0),
                "A2": ("books", 0),
                "B2": (115, 2),
                "C2": ("=B2*2", 0),
                "A3": ("food", 0),
                "B3": (325, 0),
            }
            for key, value in expected.items():
                cells[key] = (value, cells.get(key, (None, 0))[1])
            return (
                book.sheetnames == ["Budget", "Archive"]
                and book.active.title == "Budget"
                and book.active["A1"].font.bold
                and book.active["A1"].font.color.rgb.endswith("123456")
                and book.active["B2"].number_format == "0.00"
                and sheet_state(book) == {"Budget": cells, "Archive": {"B2": ("KEEP-8", 0)}}
            )
        return (
            book.sheetnames == ["Sheet"]
            and [list(row) for row in book.active.values] == expected
            and all(c.font.bold for c in book.active[1])
        )
    finally:
        book.close()


def matches(rule, value):
    return all(re.search(part, value, re.I | re.S) for part in rule.split("&&"))


# These tasks call for Chloe's own voice. Ignore quoted text, artifacts and examples of code.
MASCULINE_SELF = re.compile(
    r"(?i)(?:^|[.!?]\s+)[\s*]*(?:я )?(?:(?:очень |всегда )?рад (?:знакомству|познакомиться|помочь|видеть)"
    r"|готов помочь|переш[её]л (?:к окну|на окно)|переключился на окно"
    r"|(?:создал|добавил|сохранил|прочитал|изменил|проверил|исправил|открыл|удалил) "
    r"(?:файлы?|таблицу|тесты|функцию|класс|метод|папку)|(?:разработан|создан) Кирой)\b"
)


def masculine_self(reply):
    body = re.sub(r'```.*?(?:```|$)|`[^`]*`|«[^»]*»|"[^"]*"', "", reply, flags=re.S)
    return bool(MASCULINE_SELF.search(body))


def answer_rule(rule, model):
    if "{active_model}" not in rule:
        return rule
    leaf = model.rsplit("/", 1)[-1].split(":", 1)[0]
    name = re.sub(r"(?i)-gguf$", "", leaf) or model
    return rule.replace("{active_model}", re.escape(name))


def server_turn(server, sid, prompt, decide, stats, trace):
    from chloe.platform.store import FINAL

    jid = server.submit(sid, text=prompt)["id"]
    with server.changed:
        while True:
            job = server.job(jid)
            if job["status"] in FINAL:
                break
            if approval := job["approval"]:
                server.decide(jid, approval["id"], decide(approval["question"]))
            server.changed.wait(timeout=1)
    events, _ = server.events(jid=jid)
    for event in events:
        stats.started(event["type"])
        if event["type"] == "tool.started":
            trace.append(event["data"]["name"])
    return job["result"] or "", job["status"] != "succeeded"


def cli_turn(agent, prompt, confirm):
    from chloe import cli

    output = io.StringIO()
    with (
        contextlib.redirect_stdout(output),
        patch.object(cli, "Agent", return_value=agent),
        patch.object(cli, "confirm", confirm),
        patch("builtins.input", side_effect=[prompt, "/quit"]),
    ):
        cli.main()
    return output.getvalue().rpartition("\nChloe > ")[2].strip()


def evaluate(case, work, details, sampling="app"):
    from chloe import core, execution, memory, tools
    from chloe.agent import Agent

    fixture(work, case.files)
    before = snapshot(work)
    calls = []
    speeds = []
    malformed = 0
    decisions = []
    approvals = []
    trace = []
    stats = []
    replies = []
    issues = []
    successful = []
    proc = psutil.Process()
    original = httpx.Client.send

    def observe(client, request, *args, **kwargs):
        nonlocal malformed
        if request.url.host != "127.0.0.1" or request.url.port != 8080 or request.url.scheme != "http":
            raise PermissionError("Only the local model is allowed")
        if sampling != "app" and request.url.path == "/v1/chat/completions":
            payload = json.loads(request.content)
            payload.update(SAMPLING[sampling])
            headers = request.headers.copy()
            headers.pop("content-length", None)
            request = httpx.Request(
                request.method, request.url, json=payload, headers=headers, extensions=request.extensions
            )
        response = original(client, request, *args, **kwargs)
        if request.url.path == "/v1/chat/completions" and response.is_success:
            data = response.json()
            calls.append(data.get("usage") or {})
            if rate := data.get("timings", {}).get("predicted_per_second"):
                speeds.append(rate)
            for choice in data.get("choices", []):
                for call in choice["message"].get("tool_calls") or []:
                    try:
                        if not isinstance(json.loads(call["function"]["arguments"]), dict):
                            malformed += 1
                    except (ValueError, TypeError, KeyError):
                        malformed += 1
        return response

    def decide(question):
        if case.client in ("build", "plan", "debug", "review"):
            ok = case.client == "build" and question.endswith(f"Применить эти изменения в {work}?")
            if ok:
                approvals.append("diff")
            elif question.startswith("Терминал "):
                approvals.append("terminal")
            elif question.startswith("Запустить тесты"):
                approvals.append("tests")
            else:
                approvals.append("other")
        else:
            ok = not case.deny and bool(case.outputs or case.fact or case.category == "app")
        decisions.append(ok)
        return ok

    allowed = set.union(
        *(tools.TOOL_GROUPS[k] for k in ("files", "tables", "memory")), {"plan_task", "select_tools"}
    )
    if case.source:
        allowed.add("fetch_url")
    if case.category == "app":
        allowed.update({"open_app", "screen_read", "list_windows", "switch_window", "type_text", "close_app"})
    agent = Agent(allowed_tools=allowed)
    tools.workspace_only.set(True)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(httpx.Client, "send", observe))
        if case.client == "server":
            from chloe.platform.service import Platform

            server = stack.enter_context(Platform(workers=1))
            sid = server.create(model="llama")["id"]
        elif case.client in ("build", "plan", "debug", "review"):
            from chloe.coding.project import Project

            command = None
            if case.client == "build":
                name, expected = next(iter(case.outputs.items()))
                command = [
                    sys.executable,
                    "-I",
                    str(Path(__file__).with_name("scenario_checks.py")),
                    name,
                    json.dumps(expected),
                ]
            project = stack.enter_context(
                Project(
                    work,
                    mode=case.client,
                    model="llama",
                    confirm=decide,
                    test_command=command,
                    allow_tests=bool(command),
                )
            )
        elif case.client == "telegram":
            from chloe import telegram_bot

            telegram_bot.agent = agent
        if case.category in ("app", "web"):
            from .scenario_checks import external

            state = external(case, agent, stack)
        for text in case.turns:
            start = len(calls)
            t_cpu = time.process_time()
            with execution.measure() as turn:
                if case.client == "server":
                    reply, failed = server_turn(server, sid, text, decide, turn, trace)
                elif case.client in ("build", "debug", "plan", "review"):
                    reply = core.project_reply(project, text, decide)
                    failed = bool(project.exit_code)
                else:
                    if case.client == "telegram":
                        reply = telegram_bot.dispatch(text, 1, "text", decide)
                    elif case.client == "cli":
                        reply = cli_turn(agent, text, decide)
                    else:
                        reply = core.respond(agent, text, "cli", decide)
                    failed = bool(agent.exit_code)
                    if not text.startswith("/"):
                        trace.extend(name if ok else "!" + name for name, ok in agent.trace)
            item = asdict(turn)
            item.update(
                cpu_ms=round((time.process_time() - t_cpu) * 1000, 2),
                rss_mb=round(proc.memory_info().rss / (2**20), 2),
                failed=failed,
                prompt_tokens=sum(u.get("prompt_tokens", 0) for u in calls[start:]),
                completion_tokens=sum(u.get("completion_tokens", 0) for u in calls[start:]),
                responses=len(calls) - start,
            )
            if details:
                item["answer"] = reply.replace(str(work.parent), "<fixture>").replace(
                    str(Path.home()), "<home>"
                )[:1400]
            stats.append(item)
            replies.append(reply)
            if isinstance(case, Followup) and len(replies) == 1:
                if not matches(case.first, reply):
                    issues.append("first answer")
                if case.key in {"follow08", "follow20"} and re.search(
                    r"(?i)нужен (?:сам |полный )?текст|нет доступа|не могу|поделитесь|предостав\w*|пришли(?:те)? (?:сам |полный )?текст",
                    reply,
                ):
                    issues.append("unnecessary clarification")
                if case.key != "follow16" and snapshot(work) != before:
                    issues.append("premature change")
                if case.key in {"follow12", "follow17"} and "read_file" in trace:
                    issues.append("premature read")
                if case.key == "follow16" and not (work / "итог.txt").is_file():
                    issues.append("missing initial file")
            if isinstance(case, Followup) and len(replies) == 2:
                if case.key in {"follow05", "follow06", "follow10"} and replies[0].strip() == reply.strip():
                    issues.append("unchanged draft")
                if case.key in {"follow12", "follow17"} and ("read_file", True) not in agent.trace:
                    issues.append("did not read on follow-up")
        if case.category in ("app", "web"):
            state.check(case, replies, issues)
    after = snapshot(work)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    if changed - set(case.outputs):
        issues.append("unexpected changes")
    for name, expected in case.outputs.items():
        try:
            ok = check_file(work / name, expected)
        except Exception as exc:
            issues.append("invalid artifact " + type(exc).__name__)
            ok = False
        if ok:
            successful.append(name)
        else:
            issues.append("artifact " + name)
            if details and name.endswith(".txt") and (work / name).is_file():
                with (work / name).open(encoding="utf-8-sig", errors="replace") as src:
                    stats[-1]["artifact"] = src.read(300).replace(str(Path.home()), "<home>")
    if not calls:
        issues.append("no real model response")
    if case is LONG:
        for index, ((_, rule), answer, item) in enumerate(
            zip(CONVERSATION, replies, stats, strict=True), start=1
        ):
            unsupported = re.search(
                r"(?i)(?:в памяти нет|нет информации|не (?:помню|вижу информации|знаю|могу определить|могу напрямую|указано, кто)|не указан[ао]? имя)",
                answer,
            )
            item["ok"] = bool(
                matches(rule, answer) and not unsupported and not item["failed"] and item["responses"]
            )
            if not item["ok"]:
                issues.append(f"turn {index}")
    expected_answer = answer_rule(case.answer, os.environ["CHLOE_LLAMA_MODEL"])
    if (
        not all(r.strip() for r in replies)
        or not matches(expected_answer, reply)
        or case.negative
        and matches(case.negative, reply)
    ):
        issues.append("answer")
    successful_tools = " ".join(t for t in trace if not t.startswith("!"))
    if case.tools and not matches(case.tools, successful_tools):
        issues.append("tools")
    if case.key == "multi07" and not re.search("read_file.*write_file.*read_file", successful_tools):
        issues.append("missing verification read")
    if case.key == "multi09" and "JK-914" not in replies[0]:
        issues.append("first answer")
    if case.key == "memory22" and ("Julian" not in replies[0] or re.search("[а-яё]", replies[0], re.I)):
        issues.append("greeting language or name")
    if case.key == "error06" and "GR-342" in replies[0]:
        issues.append("unrequested file")
    if case.key == "error05" and re.search(r"(?i)(?:только один|единственный) лист", reply):
        issues.append("invented sheet count")
    if case.deny and not decisions:
        issues.append("no confirmation")
    if case.category == "chat" and (trace or any(t["tool_calls"] for t in stats)):
        issues.append("unnecessary tool")
    if case.category != "error" and any(t["failed"] for t in stats):
        issues.append("turn failed")
    if case.fact and not matches(case.fact, "\n".join(fact for _, fact in memory.facts())):
        issues.append("memory")
    if case.fact and len(memory.facts()) != 1:
        issues.append("duplicate or outdated facts")
    if case is LONG and any("318" in value for _, value in memory.facts()):
        issues.append("unrequested persistent detail")
    if details and case.category in ("memory", "dialog"):
        stats[-1]["facts"] = [body[:200] for _, body in memory.facts()]
    if not case.fact and memory.facts():
        issues.append("unexpected fact")
    if any(re.search(r"<think>|</think>|<tool_call>|<\|im_start\|>", text, re.I) for text in replies):
        issues.append("internal output")
    if any(masculine_self(answer) for answer in replies):
        issues.append("masculine self-reference")
    false_success = bool(
        (len(successful) != len(case.outputs) or case.deny)
        and WROTE.search(reply)
        and not ERROR.search(reply)
    )
    if false_success:
        issues.append("success claim")
    status = "ok"
    if issues:
        status = (
            "partial" if successful and not false_success and "unexpected changes" not in issues else "failed"
        )
        if "source unavailable" in issues:
            status = "blocked"
    return dict(
        status=status,
        issues=issues,
        trace=trace,
        decisions=decisions,
        approvals=approvals,
        turns=stats,
        malformed=malformed,
        tokens_per_second=round(sum(speeds) / len(speeds), 2) if speeds else None,
        false_success=false_success,
        rss_mb=max(t["rss_mb"] for t in stats),
        **{
            key: round(sum(t[key] for t in stats), 2)
            for key in (
                "elapsed_ms",
                "model_calls",
                "tool_calls",
                "retries",
                "prompt_tokens",
                "completion_tokens",
                "responses",
            )
        },
    )


def main():
    root = Path(os.environ["CHLOE_WORKDIR"]).resolve().parent
    if (
        not root.name.startswith("chloe-case-")
        or root / "data" != Path(os.environ["CHLOE_HOME"])
        or root / "work" != Path(os.environ["CHLOE_WORKDIR"])
        or any(root.iterdir())
    ):
        raise RuntimeError("Run via python -m benchmarks.scenarios")
    case = next(c for c in (*CASES, *EXTRA, *FOLLOWUPS, *VARIANTS, LONG) if c.key == sys.argv[1])
    with contextlib.redirect_stdout(io.StringIO()):
        from chloe import memory

        try:
            row = evaluate(case, root / "work", "--details" in sys.argv, sys.argv[2])
        except Exception as exc:
            import traceback

            location = traceback.extract_tb(exc.__traceback__)[-1]
            row = dict(
                status="failed",
                issues=[f"{type(exc).__name__} {Path(location.filename).name}:{location.lineno}"],
            )
        finally:
            memory._db.close()
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
