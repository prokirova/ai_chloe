"""Exercise the real transport and clients. Set CHLOE_TEST_LLAMA to the exact local model ID for inference."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from chloe.platform.client import Client
from chloe.platform.desktop import Bridge, Failure
from chloe.platform.telegram import TelegramClient

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.getenv("CHLOE_TEST_LLAMA")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    base = tmp_path_factory.mktemp("live").resolve()
    project = base / "project"
    project.mkdir()
    (project / "app.py").write_text("CODE = 92746\n", encoding="utf-8")
    env = dict(
        os.environ,
        CHLOE_HOME=str(base / "home"),
        CHLOE_WORKDIR=str(base / "work"),
        CHLOE_API_TOKEN=os.urandom(24).hex(),
        CHLOE_LLAMA_MODEL=MODEL or "test",
        CHLOE_LLAMA_URL="http://127.0.0.1:8080/v1",
        CHLOE_THINK="0",
        CHLOE_PROVIDER="llama",
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [sys.executable, "-m", "chloe"]
    process = subprocess.Popen(
        [
            *args,
            "serve",
            "--port",
            str(port),
            "--project",
            str(project),
            "--extensions",
            "examples/stage5/extension.json",
        ],
        env=env,
        cwd=ROOT,
    )
    try:
        with Client(port, env["CHLOE_API_TOKEN"]) as client:
            for _ in range(300):
                assert process.poll() is None
                try:
                    if client.request("GET", "health")["status"] == "ok":
                        break
                except httpx.ConnectError:
                    time.sleep(0.1)
            else:
                pytest.fail("server startup timed out")

            def cli(*options):
                return subprocess.check_output(
                    [*args, "connect", "--port", str(port), *options],
                    env=env,
                    cwd=ROOT,
                    encoding="utf-8",
                    timeout=30,
                )

            yield client, project, cli
    finally:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def test_cli_and_telegram(server):
    client, project, cli = server
    sid = client.create(project=project)["id"]
    assert sid in cli("--list")
    cli("--session", sid, "--task", "/read app.py", "--detach")
    job = client.request("GET", f"sessions/{sid}/jobs")[0]
    assert "92746" in cli("--follow", job["id"])
    telegram = TelegramClient(client, 100, str(project))
    assert "личном" in telegram.dispatch("/project", 101, "text", None)
    assert not telegram.sessions
    assert str(project) in telegram.dispatch("/project", 100, "text", None)
    assert "92746" in telegram.dispatch("/read app.py", 100, "text", None)
    assert sid != telegram.session()


def test_desktop_connects_to_cli_server_without_owning_it(server, monkeypatch):
    client, project, cli = server
    sid = client.create(project=project, mode="review")["id"]
    monkeypatch.setenv("CHLOE_API_TOKEN", client.http.headers["Authorization"].split()[1])

    async def attach():
        bridge = Bridge(client.http.base_url.port, lambda _: None)
        try:
            data = await bridge.dispatch("connect", {"start": True})
            assert not data["managed"] and bridge.process is None
            assert sid in [row["id"] for row in data["sessions"]]
            assert str(project) in data["projects"]
            with pytest.raises(Failure, match="external"):
                await bridge.dispatch("stopServer", {})
            return await bridge.dispatch("submit", {
                "sid": sid, "text": "/read app.py", "request_id": os.urandom(16).hex(),
            })
        finally:
            await bridge.close()

    job = asyncio.run(attach())
    assert "92746" in cli("--follow", job["id"])
    assert client.request("GET", "health")["status"] == "ok"
    assert len(client.request("GET", f"sessions/{sid}/jobs")) == 1


def test_mcp_over_sse(server):
    client, _, _ = server
    sid = client.create(extensions=["mcp_local_add"])["id"]
    job = client.submit(sid, '/tool mcp_local_add {"a":7,"b":13}')
    events = []
    result = client.follow(job["id"], lambda question: "mcp_local_add" in question, events.append)
    assert result["status"] == "succeeded", result
    assert json.loads(result["result"]) == {"result": 20}
    assert list(client.events(job["id"], events[1]["id"])) == events[2:]


@pytest.mark.skipif(not MODEL, reason="requires local llama.cpp")
def test_llama_project(server):
    client, project, _ = server
    sid = client.create(project=project, model="llama", mode="review")["id"]
    job = client.submit(
        sid,
        "Вызови read_code ровно один раз для app.py со строк 1 по 1. "
        "Ответь только числом из переменной CODE.",
    )
    events = []
    result = client.follow(job["id"], lambda _: False, events.append)
    assert result["status"] == "succeeded" and "92746" in result["result"], result
    assert [e["data"]["name"] for e in events if e["type"] == "tool.started"] == ["read_code"]


@pytest.mark.skipif(not MODEL, reason="requires local llama.cpp")
def test_llama_chat(server):
    client, _, _ = server
    sid = client.create(model="llama")["id"]
    job = client.submit(sid, "Сколько будет 27 плюс 14? Ответь только числом.")
    result = client.follow(job["id"], lambda _: False)
    assert result["status"] == "succeeded" and "41" in result["result"], result


@pytest.mark.skipif(not MODEL, reason="requires local llama.cpp")
def test_llama_write_with_consent(server):
    client, project, _ = server
    dest = project.parent / "work" / "probe.txt"
    sid = client.create(model="llama")["id"]
    job = client.submit(sid, "Создай файл probe.txt с единственной строкой CHLOE527. Используй write_file.")
    approvals = []

    def confirm(question):
        approvals.append(question)
        return (
            not dest.exists()
            and str(dest) in question.splitlines()
            and "CREATE new file" in question
            and question.rstrip().endswith("CHLOE527")
        )

    result = client.follow(job["id"], confirm)
    assert result["status"] == "succeeded", result["result"]
    assert len(approvals) == 1
    assert dest.read_text(encoding="utf-8").strip() == "CHLOE527"


def test_live_session_events_cross_page_and_reconnect(server):
    client, project, _ = server
    sid = client.create(project=project)["id"]
    other = client.create(project=project)["id"]
    jobs = [client.submit(sid, "/read app.py")["id"] for _ in range(35)]
    client.submit(other, "/project")
    assert client.follow(jobs[-1], None)["status"] == "succeeded"

    def read(after, count):
        with client.http.stream(
            "GET", f"sessions/{sid}/events", headers={"Last-Event-ID": str(after)}, timeout=5
        ) as response:
            response.raise_for_status()
            rows = []
            for line in response.iter_lines():
                if line.startswith("data: "):
                    rows.append(json.loads(line[6:]))
                    if len(rows) == count:
                        break
            return rows

    initial = read(0, 2)
    assert initial[0]["type"] == "session.created"
    rest = read(initial[-1]["id"], 3 * len(jobs) - 1)
    records = initial + rest
    assert all(r["session_id"] == sid for r in records)
    assert [r["job_id"] for r in records if r["type"] == "job.succeeded"] == jobs
    assert [r["id"] for r in records] == sorted({r["id"] for r in records})


def test_detach_and_approve_with_another_client(server):
    client, _, _ = server
    sid = client.create(extensions=["word_count"])["id"]
    job = client.submit(sid, '/tool word_count {"text": "one two"}', request_id="client-disconnect")
    with client.http.stream("GET", f"jobs/{job['id']}/events", timeout=5) as stream:
        for line in stream.iter_lines():
            if line == "event: job.waiting_approval":
                break
        else:
            pytest.fail("missing approval")
    with Client(client.http.base_url.port, client.http.headers["Authorization"].split()[1]) as other:
        repeated = other.submit(sid, '/tool word_count {"text": "one two"}', request_id="client-disconnect")
        assert repeated["id"] == job["id"]
        result = other.follow(job["id"], lambda question: "one two" in question)
        assert json.loads(result["result"]) == {"words": 2}
    assert len(client.request("GET", f"sessions/{sid}/jobs")) == 1
