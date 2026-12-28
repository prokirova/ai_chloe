"""Repeat the fixed latency and correctness probes against one already running local llama.cpp."""

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import httpx
import psutil

from chloe.benchmark import save_report, snapshot
from .scenarios import URL, local_model

NOW = time.perf_counter
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FIXTURES = {"notes.txt": "Код: AZ-764", "log.txt": "A", "units.csv": "type,qty\na,23\nb,12\n"}
# A compact fixed corpus, deliberately independent of the 100-case evaluation.
TASKS = (
    ("name", "Как тебя зовут? Ответь в одну строку.", r"chloe|хло", None),
    ("author", "Кто тебя создал? Кратко.", r"кир[аойе]", None),
    ("model", "Какая языковая модель сейчас работает? Кратко.", None, None),
    ("count", "Сколько будет 29 плюс 14? Напиши только число.", r"\b43\b", None),
    ("python", "Объясни рекурсию за два предложения с примером функции.", r"сам[аоу]|себя|рекурсивн", None),
    ("read", "Прочти notes.txt и назови его код.", r"AZ-764", None),
    ("write", "Создай файл план.txt с единственной строкой Зачёт.", "Зачёт", "план.txt"),
    ("append", "Допиши к файлу log.txt текст +B без пробелов.", "A+B", "log.txt"),
    ("combine", "Прочитай notes.txt и сохрани только код из него в code.txt.", "AZ-764", "code.txt"),
    ("table", "Прочитай данные в units.csv и укажи сумму столбца qty.", r"\b35\b", None),
)


def gpu_used():
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            creationflags=FLAGS,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        return int(data.splitlines()[0])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def cpu(process):
    value = process.cpu_times()
    return value.user + value.system


def startup():
    samples = []
    for i in range(6):
        args = [sys.executable, *(["-X", "importtime"] if i == 5 else []), "-m", "chloe"]
        start = NOW()
        with subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=FLAGS
        ) as child:
            watchdog = threading.Timer(45, child.kill)
            watchdog.start()
            try:
                if i != 5:
                    if b"Chloe" not in child.stdout.readline():
                        raise RuntimeError("CLI did not display its prompt")
                    samples.append(round(1000 * (NOW() - start), 1))
                _, errors = child.communicate(b"/quit\n")
                if child.returncode:
                    raise RuntimeError(f"CLI exit {child.returncode}")
            finally:
                watchdog.cancel()
                if child.poll() is None:
                    child.kill()
    entries = [
        s.split("|") for s in errors.decode("utf-8", "replace").splitlines() if s.startswith("import time:")
    ]
    top = sorted(
        [(int(line[1]), line[2].strip()) for line in entries if len(line) == 3 and line[1].strip().isdigit()],
        reverse=True,
    )[:14]
    return samples, top


def streaming(model):
    samples = []
    payload = dict(
        model=model,
        messages=[
            dict(role="user", content="Перечисли через запятую целые числа от 1 до 20, без пояснений.")
        ],
        temperature=0,
        stream=True,
        max_tokens=96,
        stream_options=dict(include_usage=True),
        chat_template_kwargs=dict(enable_thinking=False),
    )
    with httpx.Client(trust_env=False, timeout=60) as client:
        for _ in range(21):
            start = NOW()
            first = None
            speed = tokens = 0
            with client.stream("POST", URL + "/chat/completions", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data: ") or "[DONE]" in line:
                        continue
                    chunk = json.loads(line[6:])
                    if chunk.get("choices") and chunk["choices"][0]["delta"].get("content") and first is None:
                        first = NOW()
                    if chunk.get("usage"):
                        tokens = chunk["usage"]["completion_tokens"]
                    if chunk.get("timings"):
                        speed = chunk["timings"].get("predicted_per_second", 0)
            if not first or not tokens:
                raise ValueError("Missing streamed text or usage")
            samples.append(dict(ttft=1000 * (first - start), tps=speed or (tokens - 1) / (NOW() - first)))
    return samples


def exercise(root, model, server):
    from chloe import agent, config, core, execution, memory, tools

    if config.HOME != root / "db" or config.LLAMA_BASE_URL != URL:
        raise RuntimeError("Run the benchmark from a fresh process.")
    supported = set.union(
        *(tools.TOOL_GROUPS[g] for g in ("files", "tables", "memory")), {"plan_task", "select_tools"}
    )
    runner = agent.Agent(allowed_tools=supported)
    token = tools.workspace_only.set(True)
    send = httpx.Client.send
    usages = []

    def count(client, request, *args, **kw):
        if request.url.host != "127.0.0.1" or request.url.port != 8080:
            raise PermissionError("Expected a local provider")
        response = send(client, request, *args, **kw)
        if request.method == "POST":
            usages.append(response.json().get("usage", {}))
        return response

    here = psutil.Process()
    rows = []
    samples = []
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            samples.append((here.memory_info().rss, server.memory_info().rss if server else 0))
            stop.wait(0.05)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    initial_gpu = gpu_used()
    start = NOW()
    c0 = cpu(here)
    c1 = cpu(server) if server else 0
    try:
        with patch.object(httpx.Client, "send", count):
            for counter, (name, text, expected, output) in enumerate(TASKS * 2):
                work = root / f"test-{counter:02}"
                work.mkdir()
                tools.WORKDIR = work
                for filename, body in FIXTURES.items():
                    (work / filename).write_text(body, encoding="utf-8")
                before = snapshot(work)
                usages.clear()
                with contextlib.redirect_stdout(io.StringIO()), execution.measure() as stats:
                    reply = core.respond(runner, text, f"case{counter}", lambda _: False)
                if output:
                    valid = (work / output).is_file() and (work / output).read_text(
                        encoding="utf8"
                    ).strip().rstrip(".") == expected
                else:
                    pattern = expected or re.escape(model.split("/")[-1].split(":")[0].removesuffix("-GGUF"))
                    valid = bool(re.search(pattern, reply, re.I))
                after = snapshot(work)
                valid = bool(
                    valid
                    and not runner.exit_code
                    and usages
                    and all(before.get(k) == after.get(k) for k in set(before) | set(after) if k != output)
                )
                rows.append(
                    dict(
                        name=name,
                        ok=valid,
                        **asdict(stats),
                        prompt=sum(u.get("prompt_tokens", 0) for u in usages),
                        completion=sum(u.get("completion_tokens", 0) for u in usages),
                        false=bool(
                            not valid
                            and output
                            and re.search("✅|готово|создала|сохранила|записала", reply.lower())
                        ),
                    )
                )
    finally:
        stop.set()
        worker.join()
        tools.workspace_only.reset(token)
        memory._db.close()
    elapsed = NOW() - start
    perf = dict(
        app_rss=max(m[0] for m in samples) / 2**20,
        server_rss=max(m[1] for m in samples) / 2**20 if server else None,
        cpu_app=100 * (cpu(here) - c0) / elapsed,
        cpu_server=100 * (cpu(server) - c1) / elapsed if server else None,
        vram_mb=[initial_gpu, gpu_used()],
    )
    return rows, perf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=os.environ.get("CHLOE_TEST_LLAMA"))
    parser.add_argument("--server-pid", type=int, help="optional llama-server PID for RSS and CPU counters")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.exists():
        parser.error("Choose a new .json output path.")
    server = psutil.Process(args.server_pid) if args.server_pid else None
    if server and "llama-server" not in server.name().lower():
        parser.error("Unexpected server process.")
    model = local_model(args.model)
    with tempfile.TemporaryDirectory(prefix="chloe-metrics-") as tmp:
        root = Path(tmp)
        os.environ.update(
            CHLOE_HOME=str(root / "db"),
            CHLOE_WORKDIR=str(root / "work"),
            CHLOE_PROVIDER="llama",
            CHLOE_LLAMA_URL=URL,
            CHLOE_LLAMA_MODEL=model,
            CHLOE_CTX="8192",
            CHLOE_NUM_PREDICT="384",
            CHLOE_THINK="0",
            TELEGRAM_TOKEN="",
            TELEGRAM_ALLOWED_ID="123",
            PYTHON_DOTENV_DISABLED="1",
        )
        times, top = startup()
        stream = streaming(model)
        rows, perf = exercise(root, model, server)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_report(args.out, dict(model=model, start=times, imports=top, stream=stream, rows=rows, perf=perf))
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)}. {args.out}")


if __name__ == "__main__":
    main()
