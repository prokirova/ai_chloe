"""The same newline protocol used by the native window, with a real isolated server."""

import asyncio
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from chloe.platform.desktop import Bridge, Failure

ROOT = Path(__file__).resolve().parents[1]


class Window:
    def __init__(self, env):
        self.counter = 0
        self.stream = []
        self.pending = queue.Queue()
        runtime = env.get("CHLOE_TEST_RUNTIME")
        command = [runtime] if runtime else [sys.executable, "-m", "chloe.platform.desktop"]
        self.process = subprocess.Popen(
            command, cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
        )
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        for line in self.process.stdout:
            self.pending.put(json.loads(line))
        self.pending.put(None)

    def close(self):
        if not self.process.stdin.closed:
            self.process.stdin.close()
            self.process.wait(10)
            self.reader.join(2)
            self.process.stdout.close()
            assert self.process.returncode == 0

    def request(self, op, *, error=None, **data):
        self.counter += 1
        self.process.stdin.write(json.dumps({"id": self.counter, "op": op, "data": data}) + "\n")
        self.process.stdin.flush()
        while True:
            result = self.pending.get(timeout=50)
            assert result is not None, "broker exited"
            if "stream" in result:
                self.stream.append(result["stream"])
                continue
            assert result["id"] == self.counter
            if error:
                assert result["error"]["code"] == error, result
                return result["error"]
            assert "error" not in result, result
            return result["result"]

    def wait(self, jid, state):
        for _ in range(300):
            job = self.request("job", jid=jid)
            if job["status"] == state:
                return job
            if job["status"] in {"failed", "cancelled", "succeeded"}:
                pytest.fail(str(job))
            time.sleep(0.06)
        pytest.fail(f"{jid} did not reach {state}")

    def submit(self, sid, text, request_id=None, **kwargs):
        return self.request("submit", sid=sid, text=text, request_id=request_id or uuid4().hex, **kwargs)["id"]


def local_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_native_project_selection_updates_running_server_and_preserves_settings(tmp_path):
    base = tmp_path.resolve()
    home, listed, chosen = base / "home", base / "listed", base / "Проект с пробелами"
    for folder in (home, listed, chosen):
        folder.mkdir()
    (chosen / "пример.py").write_text("value = 7213\n", encoding="utf-8")
    settings = home / "desktop.json"
    previous = {"projects": [str(listed)], "unrelated": True}
    settings.write_text(json.dumps(previous), encoding="utf-8")
    env = dict(os.environ, CHLOE_HOME=str(home), CHLOE_WORKDIR=str(base / "work"),
               CHLOE_DESKTOP_PORT=str(local_port()), CHLOE_API_TOKEN=uuid4().hex,
               CHLOE_PROVIDER="ollama", PYTHON_DOTENV_DISABLED="1")
    env.pop("CHLOE_DESKTOP_PROJECTS", None)
    window = Window(env)
    try:
        initial = window.request("connect", start=True)
        assert initial["canPickProject"] and initial["projects"] == [str(listed)]
        window.request("create", project=str(chosen), error="http403")
        for path in (str(home), "relative", str(chosen / "пример.py"), str(base / "missing")):
            window.request("pickProject", path=path, error="projectFolder")
        assert json.loads(settings.read_text("utf-8")) == previous
        # This is the private native-to-adapter pipe. The renderer cannot send paths here.
        for _ in range(2):
            selection = window.request("pickProject", path=str(chosen))
            assert selection == {"project": str(chosen), "projects": sorted([str(listed), str(chosen)])}
        assert json.loads(settings.read_text("utf-8")) == dict(previous, selectedProjects=[str(chosen)])
        session = window.request("create", project=str(chosen))
        assert session["mode"] == "plan"
        assert "7213" in window.request("files", sid=session["id"], path="пример.py")["content"]
        window.request("create", project=str(base), error="http403")
        window.request("files", sid=session["id"], path="../listed", error="http403")
        window.request("stopServer")
    finally:
        window.close()


def test_real_desktop_detach_resume_review_build_and_test(tmp_path):
    tmp_path = tmp_path.resolve()
    repo = tmp_path / "Проект с пробелами"
    repo.mkdir()
    target = repo / "пример.py"
    target.write_text("x = 1\n", encoding="utf8")
    (repo / "test_app.py").write_text("from пример import x\ndef test_data(): assert x == 2\n", "utf8")
    (repo / "fix.diff").write_text(
        "--- a/пример.py\n+++ b/пример.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n", encoding="utf8"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / ".env").write_text("private", "utf8")
    port = local_port()
    token = uuid4().hex
    env = dict(os.environ, CHLOE_HOME=str(tmp_path / "home"), CHLOE_WORKDIR=str(tmp_path / "work"),
               CHLOE_DESKTOP_PORT=str(port), CHLOE_API_TOKEN=token,
               CHLOE_DESKTOP_PROJECTS=json.dumps([str(repo)]), CHLOE_PROVIDER="llama",
               CHLOE_LLAMA_URL=f"http://127.0.0.1:{local_port()}/v1", PYTHON_DOTENV_DISABLED="1")
    window = Window(env)
    try:
        window.request("connect", start=False, error="offline")
        overview = window.request("connect", start=True)
        assert overview["projects"] == [str(repo)] and overview["managed"]
        assert not overview["canPickProject"]
        window.request("pickProject", path=str(tmp_path), error="external")
        assert token not in str(overview)
        assert window.request("profile", model="llama")["state"] == "unavailable"
        window.request("create", project=str(tmp_path), error="http403")
        session = window.request("create", project=str(repo), title="Сценарий", mode="review")
        sid = session["id"]
        assert "пример.py" in str(window.request("files", sid=sid))
        assert window.request("files", sid=sid, path="пример.py")["content"] == "x = 1\n"
        for path in (".env", "../пример.py", str(target)):
            window.request("files", sid=sid, path=path, error="http403")
        window.request("watch", sid=sid, after=0, subscription=uuid4().hex)
        assert "x = 1" in window.wait(window.submit(sid, "/read пример.py"), "succeeded")["result"]
        window.wait(window.submit(sid, "/patch fix.diff"), "failed")
        assert target.read_text("utf8") == "x = 1\n"
        window.request("update", sid=sid, mode="build")
        first = window.submit(sid, "/patch fix.diff")
        approval = window.wait(first, "waiting_approval")["approval"]
        assert "пример.py" in approval["question"] and "+x = 2" in approval["question"]
        assert approval["paths"] == [str(target)]
        assert "+x = 2" in approval["preview"]
        window.request("approval", jid=first, approval_id=approval["id"], allow=False)
        window.wait(first, "failed")
        assert target.read_text("utf8") == "x = 1\n"
        request_id = uuid4().hex
        second = window.submit(sid, "/patch fix.diff", request_id)
        pending = window.wait(second, "waiting_approval")["approval"]
        for _ in range(30):
            window.request("job", jid=second)
            if any(row.get("event", {}).get("type") == "job.waiting_approval" for row in window.stream):
                break
            time.sleep(0.05)
        last = window.stream[-1]["event"]["id"]
        window.close()

        window = Window(env)
        state = window.request("connect", start=False)
        assert state["open"][0]["id"] == second
        assert window.submit(sid, "/patch fix.diff", request_id) == second
        assert window.request("job", jid=second)["approval"] == pending
        window.request("stopServer", error="http409")
        window.request("watch", sid=sid, after=last, subscription=uuid4().hex)
        window.request("approval", jid=second, approval_id=approval["id"], allow=True, error="http409")
        window.request("approval", jid=second, approval_id=pending["id"], allow=True)
        window.wait(second, "succeeded")
        assert target.read_text("utf8") == "x = 2\n"
        assert "+x = 2" in window.wait(window.submit(sid, "/diff"), "succeeded")["result"]
        tests = window.submit(sid, "/test")
        command = window.wait(tests, "waiting_approval")["approval"]
        assert "pytest" in command["question"]
        assert "pytest" in command["preview"] and command["paths"] == [str(repo)]
        window.request("approval", jid=tests, approval_id=command["id"], allow=True)
        assert "1 passed" in window.wait(tests, "succeeded")["result"]
        assert "1 passed" in str(window.request("activity", jid=tests))
        events = [entry["event"] for entry in window.stream]
        assert events and all(event["id"] > last for event in events)
        assert len([e for e in events if e["job_id"] == second and e["type"] == "job.succeeded"]) == 1
        assert sum(j["id"] == second for j in window.request("jobs", sid=sid)) == 1
        canceled = window.submit(sid, "/test")
        window.wait(canceled, "waiting_approval")
        window.request("cancel", jid=canceled)
        window.wait(canceled, "cancelled")
        assert token not in str(window.stream)
        assert window.request("stopServer")["status"] == "stopping"
        for _ in range(100):
            with socket.socket() as probe:
                probe.settimeout(0.1)
                if probe.connect_ex(("127.0.0.1", port)) != 0:
                    break
            time.sleep(0.1)
        else:
            pytest.fail("server still running")
        restored = window.request("connect", start=True)
        assert restored["sessions"] == [dict(session, mode="build")]
        assert window.request("job", jid=second)["status"] == "succeeded"
        window.request("stopServer")
    finally:
        window.close()


def test_no_credentials_or_writes_to_an_unrelated_server():
    async def run():
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(302, headers={"location": "https://example.invalid/"})

        bridge = Bridge(8765, lambda row: None, transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(Failure, match="wrongServer"):
                await bridge.connect(True)
            for op, data in [("job", {"jid": "https://other.invalid"}),
                             ("connect", {"port": 80}), ("exec", {}), ("stopServer", {})]:
                with pytest.raises(Failure):
                    await bridge.dispatch(op, data)
            assert len(requests) == 1 and "authorization" not in requests[0].headers
        finally:
            await bridge.close()

    asyncio.run(run())


def test_concurrent_session_switches_keep_only_the_last_stream():
    async def run():
        active = set()
        bridge = Bridge(8765, lambda row: None)

        async def stream(_sid, subscription, _after):
            active.add(subscription)
            try:
                await asyncio.Event().wait()
            finally:
                active.remove(subscription)

        bridge.stream = stream
        sid, subscriptions = uuid4().hex, [uuid4().hex for _ in range(3)]

        async def select(i):
            await bridge.dispatch("watch", {"sid": sid, "after": i, "subscription": subscriptions[i]})
            await asyncio.sleep(0)

        try:
            await select(0)
            assert active == {subscriptions[0]}
            await asyncio.gather(select(1), select(2))
            await bridge.dispatch("unwatch", {"subscription": subscriptions[1]})
            assert active == {subscriptions[2]}
        finally:
            await bridge.close()
        assert not active

    asyncio.run(run())


def test_only_submission_retries_a_lost_response_and_keeps_the_key():
    async def run():
        calls = []

        def handler(request):
            calls.append((request.url.path, json.loads(request.content)))
            if len(calls) != 2:
                raise httpx.ReadError("connection lost", request=request)
            return httpx.Response(200, json={"id": "only-job"})

        bridge = Bridge(8765, lambda row: None, transport=httpx.MockTransport(handler))
        bridge.auth = {"Authorization": "Bearer " + uuid4().hex}
        request_id = uuid4().hex
        try:
            result = await bridge.dispatch("submit", {"sid": uuid4().hex, "request_id": request_id, "text": "Hi"})
            assert result == {"id": "only-job"}
            assert len(calls) == 2 and calls[0] == calls[1] and calls[0][1]["request_id"] == request_id
            with pytest.raises(httpx.ReadError):
                await bridge.dispatch("approval", {"jid": uuid4().hex, "approval_id": uuid4().hex, "allow": True})
            assert len(calls) == 3
        finally:
            await bridge.close()

    asyncio.run(run())
