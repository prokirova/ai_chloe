"""Platform contracts independent of installed models and user data."""

import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from chloe import agent, config, llm, memory
from chloe.platform.api import create_app
from chloe.platform.auth import credential
from chloe.platform.engine import session_key
from chloe.platform.service import Platform
from chloe.platform.store import Conflict, Missing, Store
from chloe.registry import ToolRegistry

TOKEN = "a" * 40


def wait(service, job, status="succeeded", timeout=6):
    with service.changed:
        ok = service.changed.wait_for(lambda: service.job(job["id"])["status"] == status, timeout)
        current = service.job(job["id"])
        assert ok, (current["status"], current["result"])
        return current


def response(message="", tool_name=None, **args):
    calls = []
    if tool_name:
        fn = SimpleNamespace(name=tool_name, arguments=json.dumps(args))
        calls.append(SimpleNamespace(id="call", function=fn))
    return llm._response(SimpleNamespace(content=message, tool_calls=calls), 1, "fake")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path.resolve() / "repo"
    root.mkdir()
    (root / "app.py").write_bytes(b"x=1\n")
    (root / "fix.diff").write_bytes(b"--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x=1\n+x=2\n")
    return root


@pytest.fixture
def platform(repo, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    registry = ToolRegistry()
    registry.register("echo", "Repeat", {"type": "object"}, lambda args: args)
    with Platform(path=repo.parent / "db", projects=[repo], registry=registry) as service:
        yield service


@pytest.fixture
def api(repo):
    app = create_app(TOKEN, path=repo.parent / "api", projects=[repo])
    with TestClient(
        app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 1234),
        headers={"Authorization": "Bearer " + TOKEN},
    ) as client:
        yield client


def test_token(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.delenv("CHLOE_API_TOKEN", raising=False)
    assert credential(create=True) == credential() == credential(create=True)
    if os.name != "nt":
        path = tmp_path / "platform.token"
        path.chmod(0o644)
        with pytest.raises(PermissionError):
            credential()
    monkeypatch.setenv("CHLOE_API_TOKEN", "short")
    with pytest.raises(ValueError):
        credential()


@pytest.mark.parametrize(
    "headers,code",
    [
        ({"Authorization": ""}, 401),
        ({"Host": "external.invalid"}, 403),
        ({"Origin": "null"}, 403),
        ({"Content-Length": "200000"}, 413),
    ],
)
def test_api_boundary(api, headers, code):
    assert api.get("/v1/health", headers=headers).status_code == code


def test_api_lifecycle(api, repo):
    assert api.get("/v1/projects").json() == [str(repo)]
    assert api.post("/v1/sessions", json={"project": str(repo.parent)}).status_code == 403
    assert api.post("/v1/sessions", json={"mode": "build"}).status_code == 422
    assert api.post("/v1/sessions", json={"model": "invalid"}).status_code == 422
    assert api.post("/v1/sessions", json={"extensions": ["echo"]}).status_code == 422
    path = "/v1/sessions/" + api.post("/v1/sessions", json={"project": str(repo)}).json()["id"]
    assert "edit_code" not in {x["name"] for x in api.get(path + "/tools").json()}
    assert api.patch(path, json={"mode": "build"}).status_code == 200
    assert "edit_code" in {x["name"] for x in api.get(path + "/tools").json()}
    assert api.patch(path, json={"project": "private"}).status_code == 422
    assert api.get(path + "/history?before=-1").status_code == 422
    assert api.get(path + "/jobs?limit=10000").status_code == 422
    assert api.delete(path).status_code == 204
    assert api.get(path).status_code == 404


def test_job_replay(api):
    sid = api.post("/v1/sessions", json={}).json()["id"]
    path = f"/v1/sessions/{sid}/jobs"
    data = {"text": "/models", "request_id": "same"}
    result = api.post(path, json=data)
    assert result.status_code == 202
    jid = result.json()["id"]
    assert api.post(path, json=data).json()["id"] == jid
    assert api.post(path, json=dict(data, text="/facts")).status_code == 409
    assert api.post(path, json={"text": "/new"}).status_code == 422
    assert api.post(path, json={"text": "/facts", "literal": "false"}).status_code == 422
    events = f"/v1/jobs/{jid}/events"
    result = api.get(events)
    assert result.headers["content-type"].startswith("text/event-stream")
    rows = [json.loads(s[6:]) for s in result.text.splitlines() if s.startswith("data: ")]
    assert [e["type"] for e in rows] == ["job.queued", "job.running", "job.succeeded"]
    tail = api.get(events, headers={"Last-Event-ID": str(rows[1]["id"])})
    assert tail.text.count("data: ") == 1 and "job.succeeded" in tail.text
    assert api.get(events, headers={"Last-Event-ID": "bad"}).status_code == 422
    assert api.delete(f"/v1/sessions/{sid}/history").status_code == 204
    assert api.get(events).status_code == 404


def test_telegram_voice_controls_reach_server_as_chat_text(api, monkeypatch):
    import httpx

    from chloe.platform.client import Client
    from chloe.platform.telegram import TelegramClient

    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    prompts = []

    def answer(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        return response("Ответ")

    def route(request):
        reply = api.request(request.method, request.url.path, content=request.content, headers=dict(request.headers))
        return httpx.Response(reply.status_code, content=reply.content)

    monkeypatch.setattr(agent, "llm_chat", answer)
    with Client(token=TOKEN, transport=httpx.MockTransport(route)) as client:
        bot = TelegramClient(client, 73, None)
        sid = bot.session()
        controls = ["/api", "/new", "/tool echo", "/cancel 123"]
        for text in controls:
            assert bot.dispatch(text, 73, "voice", None) == "Ответ"
        assert prompts == controls
        assert bot.session() == sid and api.get(f"/v1/sessions/{sid}").json()["model"] == "ollama"
        history = api.get(f"/v1/sessions/{sid}/history").json()
        assert [row["content"] for row in history if row["role"] == "user"] == controls


def test_independent_memory_and_history(platform, monkeypatch):
    a, b = [platform.create() for _ in range(2)]
    with memory.isolated(session_key(a)):
        memory.remember("несвязанный фиолетовый")
        number = memory.facts()[0][0]
    with memory.isolated(session_key(b)):
        assert not memory.search("фиолетовый")
        assert not memory.forget(number)
    assert "фиолетовый" in wait(platform, platform.submit(a["id"], text="/facts"))["result"]
    assert "фиолетовый" not in wait(platform, platform.submit(b["id"], text="/facts"))["result"]
    monkeypatch.setattr(agent, "llm_chat", lambda *a, **kw: response("чай"))
    wait(platform, platform.submit(a["id"], text="Напиток?"))
    last = platform.history(a["id"], 1)[0]
    assert last["content"] == "чай"
    assert platform.history(a["id"], before=last["id"])[0]["content"] == "Напиток?"
    assert not platform.history(b["id"])
    platform.clear(a["id"], delete=True)
    with memory.isolated(session_key(a)):
        assert not memory.facts()
    with pytest.raises(Missing):
        platform.session(a["id"])


def decide(service, job, allow=True):
    question = wait(service, job, "waiting_approval")["approval"]
    service.decide(job["id"], question["id"], allow)
    return question


def test_project_serialization_and_rollback(platform, repo):
    a, b = [platform.create(project=str(repo), mode="build")["id"] for _ in range(2)]
    job = platform.submit(a, text="/patch fix.diff")
    wait(platform, job, "waiting_approval")
    pending = platform.submit(b, text="/read app.py")
    other = platform.create()["id"]
    wait(platform, platform.submit(other, text="/models"))
    assert platform.job(pending["id"])["status"] == "queued"
    with pytest.raises(Conflict):
        platform.clear(a)
    with pytest.raises(Conflict):
        platform.update(b, mode="plan")
    with pytest.raises(Conflict):
        platform.decide(job["id"], "wrong", True)
    question = decide(platform, job)
    assert "+x=2" in question["question"]
    wait(platform, job)
    with pytest.raises(Conflict):
        platform.decide(job["id"], question["id"], True)
    assert "x=2" in wait(platform, pending)["result"]
    rollback = platform.submit(a, text="/rollback")
    decide(platform, rollback)
    wait(platform, rollback)
    assert (repo / "app.py").read_bytes() == b"x=1\n"


def test_approval_denied_and_timeout(platform):
    with pytest.raises(PermissionError):
        platform.submit(platform.create()["id"], tool="echo", arguments={})
    sid = platform.create(extensions=["echo"])["id"]
    job = platform.submit(sid, tool="echo", arguments={"text": "private"})
    decide(platform, job, False)
    wait(platform, job, "failed")
    assert "private" not in str(platform.events(jid=job["id"]))
    with pytest.raises(Conflict):
        platform.resume(job["id"])
    platform.approval_timeout = 0.1
    job = platform.submit(sid, tool="echo", arguments={})
    wait(platform, job, "failed")
    assert "approval.expired" in str(platform.events(jid=job["id"]))


def test_queued_and_active_stop(platform):
    sid = platform.create(extensions=["echo"])["id"]
    first = platform.submit(sid, tool="echo", arguments={})
    wait(platform, first, "waiting_approval")
    second = platform.submit(sid, text="/models")
    assert platform.stop(second["id"], pause=True)["status"] == "paused"
    platform.stop(first["id"])
    wait(platform, first, "cancelled")
    platform.resume(second["id"])
    assert wait(platform, second)["attempt"] == 1


def test_pause_resume_drops_late_answer(platform, monkeypatch):
    release = threading.Event()
    entered = threading.Event()

    def slow(*a, **kw):
        entered.set()
        release.wait(5)
        return response("устарел")

    monkeypatch.setattr(agent, "llm_chat", slow)
    sid = platform.create()["id"]
    job = platform.submit(sid, text="Добрый день")
    try:
        assert entered.wait(4)
        platform.stop(job["id"], pause=True)
        wait(platform, job, "paused")
        monkeypatch.setattr(agent, "llm_chat", lambda *a, **kw: response("новый"))
        platform.resume(job["id"])
    finally:
        release.set()
    assert wait(platform, job)["result"] == "новый"
    assert [r["content"] for r in platform.history(sid)] == ["Добрый день", "новый"]


def test_restart(tmp_path):
    path = tmp_path / "platform.db"
    registry = ToolRegistry()
    registry.register("echo", "Echo", {"type": "object"}, lambda args: args)
    with Platform(path=path, registry=registry, max_queue=1) as service:
        with pytest.raises(Conflict):
            Store(path)
        sid = service.create(extensions=["echo"])["id"]
        active = service.submit(sid, tool="echo", arguments={})
        wait(service, active, "waiting_approval")
        queued = service.submit(sid, text="/models")
        with pytest.raises(Conflict):
            service.submit(sid, text="/models")
    with Platform(path=path, registry=registry) as service:
        assert service.job(active["id"])["status"] == "interrupted"
        assert service.job(queued["id"])["status"] == "paused"
        with pytest.raises(Conflict):
            service.resume(active["id"])
        service.resume(queued["id"])
        wait(service, queued)


def test_cancel_test_process(platform, repo):
    sid = platform.create(project=str(repo), mode="debug")["id"]
    argv = [sys.executable, "-c", "import time; time.sleep(30)"]
    job = platform.submit(sid, text="/test " + json.dumps(argv))
    decide(platform, job)
    deadline = time.monotonic() + 4
    while "tests.started" not in str(platform.events(jid=job["id"])):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    platform.stop(job["id"])
    wait(platform, job, "cancelled")


def test_catalog_restricts_planner(platform):
    session = platform.create(extensions=["echo"])
    catalog = {e["name"]: e for e in platform.engine.catalog(session)}
    assert "run_shell" not in catalog and "echo" in catalog
    steps = catalog["plan_task"]["parameters"]["properties"]["steps"]
    names = steps["items"]["properties"]["tool"]["enum"]
    assert set(names) == catalog.keys() - {"plan_task", "select_tools"}
    groups = catalog["select_tools"]["parameters"]["properties"]["group"]["enum"]
    assert set(groups) == {"files", "tables", "memory"}


def test_restart_after_approval_prompt(repo, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    args = {"path": repo.parent / "restart.db", "projects": [repo]}
    monkeypatch.setattr(
        llm, "chat", lambda *a, **kw: response(tool_name="edit_code", path="app.py", old="1", new="4")
    )
    with Platform(**args) as first:
        sid = first.create(project=str(repo), mode="build")["id"]
        job = first.submit(sid, text="Обнови app.py")
        question = wait(first, job, "waiting_approval")["approval"]
    with Platform(**args) as second:
        assert second.job(job["id"])["status"] == "paused"
        second.resume(job["id"])
        current = wait(second, job, "waiting_approval")
        assert current["approval"]["id"] != question["id"]
        with pytest.raises(Conflict):
            second.decide(job["id"], question["id"], True)
        second.stop(job["id"])
        wait(second, job, "cancelled")
        assert not memory.tasks(session_key(second.session(sid)))
        assert (repo / "app.py").read_bytes() == b"x=1\n"


def test_project_build_over_api(api, repo):
    session = api.post("/v1/sessions", json={"project": str(repo), "mode": "build"}).json()
    path = f"/v1/sessions/{session['id']}/jobs"
    job = api.post(path, json={"text": "/patch fix.diff"}).json()
    root = "/v1/jobs/" + job["id"]
    current = wait(api.app.state.service, job, "waiting_approval")
    question = current["approval"]["id"]
    assert api.post(root + "/approval", json={"approval_id": question, "allow": 1}).status_code == 422
    assert api.post(root + "/approval", json={"approval_id": question, "allow": True}).status_code == 200
    assert "checkpoint.saved" in api.get(root + "/events").text
    assert (repo / "app.py").read_bytes() == b"x=2\n"
    assert api.get("/openapi.json").json()["info"]["version"] == "0.6.0"


def outcome(service, job):
    with service.changed:
        states = {"failed", "succeeded", "cancelled", "paused", "interrupted"}
        assert service.changed.wait_for(lambda: service.job(job["id"])["status"] in states, 6)
        return service.job(job["id"])


def test_no_success_for_unperformed_action(platform, monkeypatch):
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: response("Готово, команду выполнил."))
    job = platform.submit(platform.create()["id"], text="Выполни команду echo test")
    result = outcome(platform, job)
    assert "не было выполнено" in result["result"]
    assert result["status"] == "failed"


def test_approval_cannot_overwrite_newer_version(platform, monkeypatch, tmp_path):
    from chloe import tools

    monkeypatch.setattr(tools, "WORKDIR", tmp_path.resolve())
    path = tmp_path / "shared.txt"
    path.write_text("original")

    def chat(**kw):
        user = next(m["content"] for m in kw["messages"] if m["role"] == "user")
        if any(m["role"] == "tool" for m in kw["messages"]):
            return response("Проверка завершена.")
        return response(tool_name="write_file", path="shared.txt", content=user.split()[-1])

    monkeypatch.setattr(agent, "llm_chat", chat)
    a, b = [platform.create()["id"] for _ in range(2)]
    first = platform.submit(a, text="Запиши в shared.txt alpha")
    wait(platform, first, "waiting_approval")
    other = platform.submit(b, text="Запиши в shared.txt bravo")
    decide(platform, other)
    assert outcome(platform, other)["status"] == "succeeded"
    assert path.read_text() == "bravo"
    decide(platform, first)
    result = outcome(platform, first)
    assert path.read_text() == "bravo"
    assert result["status"] == "failed"


def test_cancel_during_non_interruptible_extension(platform):
    entered = threading.Event()
    release = threading.Event()

    def slow(args):
        entered.set()
        release.wait(4)
        return "returned late"

    platform.engine.registry.register("slow", "Slow plugin", {"type": "object"}, slow)
    sid = platform.create(extensions=["slow"])["id"]
    job = platform.submit(sid, tool="slow", arguments={})
    decide(platform, job)
    try:
        assert entered.wait(3)
        assert platform.stop(job["id"])["status"] == "cancelling"
    finally:
        release.set()
    assert outcome(platform, job)["status"] == "cancelled"
    with pytest.raises(Conflict):
        platform.resume(job["id"])


def test_declined_code_tool_closes_event(platform, repo, monkeypatch):
    monkeypatch.setattr(
        llm, "chat", lambda *a, **kw: response(tool_name="edit_code", path="app.py", old="1", new="4")
    )
    sid = platform.create(project=str(repo), mode="build")["id"]
    job = platform.submit(sid, text="Измени app.py")
    decide(platform, job, False)
    wait(platform, job, "failed")
    events, done = platform.events(jid=job["id"])
    assert done
    assert [(e["type"], e["data"].get("ok")) for e in events if e["type"].startswith("tool.")] == [
        ("tool.started", None),
        ("tool.finished", False),
    ]


def test_duplicate_read_does_not_report_extra_execution(platform, repo, monkeypatch):
    replies = iter(
        [
            response(tool_name="read_code", path="app.py"),
            response(tool_name="read_code", path="app.py"),
            response("Значение x равно 1."),
        ]
    )
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: next(replies))
    sid = platform.create(project=str(repo))["id"]
    job = platform.submit(sid, text="Проверь значение x в app.py")
    wait(platform, job)
    events, _ = platform.events(jid=job["id"])
    assert [e["type"] for e in events if e["type"].startswith("tool.")] == [
        "tool.started",
        "tool.finished",
        "tool.skipped",
    ]


@pytest.mark.parametrize(
    "operation", ["write_cell", "fill_formula", "set_formula", "write_table", "append_file"]
)
def test_changed_target_during_confirmation(tmp_path, monkeypatch, operation):
    from chloe import tools
    from openpyxl import Workbook

    monkeypatch.setattr(tools, "WORKDIR", tmp_path.resolve())
    path = tmp_path / ("test.txt" if operation == "append_file" else "test.xlsx")
    if operation == "append_file":
        path.write_bytes(b"first")
    else:
        workbook = Workbook()
        workbook.active["A1"] = "=1"
        workbook.save(path)
        workbook.close()

    def change(question):
        path.write_bytes(b"another version")
        return True

    api = tools.Tools()
    api.require_confirmation = True
    api.confirm = change
    args = {
        "append_file": ("more",),
        "write_cell": ("A1", 10),
        "set_formula": ("A1", "=2"),
        "fill_formula": ("A1", "A1:A2"),
        "write_table": (["val"], [[1]]),
    }
    token = tools.workspace_only.set(True)
    try:
        try:
            result = getattr(api, operation)(path.name, *args[operation])
        except ValueError as exc:
            result = str(exc)
        assert "изменился" in result
        assert path.read_bytes() == b"another version"
    finally:
        tools.workspace_only.reset(token)


def test_history_and_result_reference_the_same_server_job(platform, repo, monkeypatch):
    monkeypatch.setattr(
        llm, "chat", lambda *a, **kw: response(tool_name="edit_code", path="app.py", old="1", new="4")
    )
    sid = platform.create(project=str(repo), mode="build")["id"]
    job = platform.submit(sid, text="Измени app.py")
    decide(platform, job, False)
    result = wait(platform, job, "failed")["result"]
    assert f"/resume {job['id']}" in result
    assert platform.history(sid)[-1]["content"] == result
    help_text = wait(platform, platform.submit(sid, text="/help"))["result"]
    assert "/discard" not in help_text and "/jobs" in help_text


def test_command_settings_publish_session_event(platform, repo):
    sid = platform.create(project=str(repo))["id"]
    job = platform.submit(sid, text="/mode review")
    wait(platform, job)
    assert platform.session(sid)["mode"] == "review"
    events, _ = platform.events(sid=sid)
    assert [e["data"] for e in events if e["type"] == "session.updated"] == [{"fields": ["mode"]}]


def test_restricted_server_desktop_requires_explicit_approval(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    launched = []
    monkeypatch.setattr(
        agent.system.SystemTools, "open_app", lambda self, name: launched.append(name) or "OK"
    )
    replies = iter([response(tool_name="open_app", name="Mail"), response("OK")])
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: next(replies))
    with Platform(path=tmp_path / "desktop", groups=["desktop"], approval_timeout=0.3) as service:
        sid = service.create()["id"]
        job = service.submit(sid, text="Открой приложение Mail и отправь текст")
        result = outcome(service, job)
        assert not launched
        assert result["status"] == "failed"
        assert "approval.expired" in str(service.events(jid=job["id"]))


@pytest.mark.parametrize("exception", [TypeError, RuntimeError])
def test_plugin_failure_after_effect_blocks_replay(platform, monkeypatch, exception):
    effects = []

    def plugin(args):
        effects.append(args)
        raise exception("sensitive plugin details")

    platform.engine.registry.register("change", "Change", {"type": "object"}, plugin)
    replies = iter([response(tool_name="change", x=1), response(tool_name="change", x=2), response("OK")])
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: next(replies))
    sid = platform.create(extensions=["change"])["id"]
    platform.approval_timeout = 1
    job = platform.submit(sid, text="Use change")
    decide(platform, job)
    result = outcome(platform, job)
    events, _ = platform.events(jid=job["id"])
    assert len([e for e in events if e["type"] == "job.waiting_approval"]) == 1
    assert effects == [{"x": 1}]
    assert result["status"] == "failed" and "change" in result["result"]
    assert "sensitive plugin details" not in result["result"]
    with pytest.raises(Conflict):
        platform.resume(job["id"])


def test_invalid_unicode_from_plugin_does_not_kill_worker(tmp_path):
    registry = ToolRegistry()
    registry.register("bad_text", "Broken response", {"type": "object"}, lambda _: "\udcff")
    with Platform(path=tmp_path / "platform.db", workers=1, registry=registry) as service:
        sid = service.create(extensions=["bad_text"])["id"]
        job = service.submit(sid, tool="bad_text", arguments={})
        decide(service, job)
        wait(service, job, "failed", 2)
        wait(service, service.submit(sid, text="/models"))


def test_recover_after_abrupt_worker_exit(tmp_path, monkeypatch):
    # Exit a child process inside a real approved handler. It cannot run any
    # Python cleanup, while another session has a pending question and a queue.
    code = """
import json, os, sys, threading
from pathlib import Path
from types import SimpleNamespace as NS
from chloe import agent, llm
from chloe.platform.service import Platform
from chloe.registry import ToolRegistry

root = Path(sys.argv[1])
def crash(args):
    (root / "effect").write_text("once")
    os._exit(0)

def chat(**kwargs):
    call = NS(function=NS(name="effect", arguments={}))
    return llm._response(NS(tool_calls=[call], content=""), 1, "fake")

agent.llm_chat = chat
registry = ToolRegistry()
registry.register("effect", "Record", {"type":"object"}, crash)
server = Platform(path=root / "state", registry=registry, workers=2)
def start():
    sid = server.create(extensions=["effect"])["id"]
    job = server.submit(sid, text="Use effect", request_id="same")
    with server.changed:
        assert server.changed.wait_for(lambda: server.job(job["id"])["approval"], 5)
    return server.job(job["id"])

first = start()
waiting = start()
queued = server.submit(waiting["session_id"], text="/models")
(root / "jobs.json").write_text(json.dumps([first, waiting, queued]))
server.decide(first["id"], first["approval"]["id"], True)
threading.Event().wait(5)
raise AssertionError("handler did not run")
"""
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        timeout=25,
        check=True,
        env=dict(
            os.environ,
            CHLOE_HOME=str(memory.HOME),
            CHLOE_WORKDIR=str(tmp_path / "work"),
            CHLOE_PROVIDER="ollama",
            OLLAMA_HOST="http://127.0.0.1:11434",
        ),
    )
    first, waiting, queued = json.loads((tmp_path / "jobs.json").read_text())
    replies = iter([response(tool_name="effect"), response("Возобновлено")])
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: next(replies))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    registry = ToolRegistry()
    effects = []
    registry.register("effect", "Record", {"type": "object"}, lambda args: effects.append(args) or "OK")
    with Platform(path=tmp_path / "state", registry=registry) as service:
        assert (tmp_path / "effect").read_text() == "once"
        assert service.job(first["id"])["status"] == "interrupted"
        assert service.submit(first["session_id"], text="Use effect", request_id="same")["id"] == first["id"]
        with pytest.raises(Conflict):
            service.resume(first["id"])
        assert service.job(queued["id"])["status"] == "paused"
        assert service.job(waiting["id"])["approval"] is None
        with pytest.raises(Conflict):
            service.decide(waiting["id"], waiting["approval"]["id"], True)
        service.resume(waiting["id"])
        question = wait(service, waiting, "waiting_approval")["approval"]
        assert question["id"] != waiting["approval"]["id"] and not effects
        service.decide(waiting["id"], question["id"], True)
        assert wait(service, waiting)["result"] == "Возобновлено"
        service.resume(queued["id"])
        wait(service, queued)
        assert effects == [{}]
        assert len(service.history(waiting["session_id"])) == 2


def test_clear_history_keeps_project_processes_and_settings(platform, repo):
    sid = platform.create(project=str(repo), mode="build")["id"]
    wait(platform, platform.submit(sid, text="/testcmd python -V"))
    job = platform.submit(sid, text="/start demo " + json.dumps([sys.executable, "-u", "-c", "input()"]))
    decide(platform, job)
    wait(platform, job)
    proc = platform.engine.open_projects[sid].terminals.sessions["demo"].process
    platform.clear(sid)
    assert not platform.jobs(sid)
    assert proc.poll() is None
    assert "demo" in wait(platform, platform.submit(sid, text="/terminals"))["result"]
    assert "python -V" in wait(platform, platform.submit(sid, text="/testcmd"))["result"]
    platform.clear(sid, delete=True)
    assert proc.poll() is not None


def test_removed_project_handled_by_api(api, repo):
    path = "/v1/sessions"
    session = api.post(path, json={"project": str(repo)}).json()
    repo.rename(repo.with_name("moved"))
    assert api.post(path, json={"project": str(repo)}).status_code == 403
    assert api.patch(f"{path}/{session['id']}", json={"mode": "build"}).status_code == 403
    assert api.delete(f"{path}/{session['id']}").status_code == 204


def test_concurrent_retries_preserve_fifo_per_session(platform):
    from concurrent.futures import ThreadPoolExecutor

    sessions = [platform.create()["id"] for _ in range(4)]

    def submit(i):
        return platform.submit(sessions[i % 4], text="/facts", request_id=str(i))["id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(submit, [i for i in range(24) for _ in range(3)]))
    assert len(set(ids)) == 24
    for jid in set(ids):
        wait(platform, {"id": jid})
    for sid in sessions:
        events, _ = platform.events(sid=sid)
        queued = [e["job_id"] for e in events if e["type"] == "job.queued"]
        finished = [e["job_id"] for e in events if e["type"] == "job.succeeded"]
        assert len(queued) == 6 and queued == finished
        assert [e["type"] for e in events if e["type"] in {"job.running", "job.succeeded"}] == [
            "job.running",
            "job.succeeded",
        ] * 6


def test_openapi_matches_bearer_and_sse(api):
    assert api.get("/openapi.json", headers={"Authorization": ""}).status_code == 401
    schema = api.get("/openapi.json").json()
    assert schema["security"] == [{"localToken": []}]
    assert schema["components"]["securitySchemes"]["localToken"] == {"type": "http", "scheme": "bearer"}
    assert TOKEN not in json.dumps(schema)
    for path in ("/v1/sessions/{sid}/events", "/v1/jobs/{jid}/events"):
        endpoint = schema["paths"][path]["get"]
        assert set(endpoint["responses"]["200"]["content"]) == {"text/event-stream"}
        assert any(
            p["name"].lower() == "last-event-id" and p["in"] == "header" for p in endpoint["parameters"]
        )


@pytest.mark.parametrize("project", [False, True])
def test_switch_cloud_and_back_inside_session(platform, repo, monkeypatch, project):
    monkeypatch.setitem(config.PROVIDERS["zai"], "api_key", "fake-key")
    monkeypatch.setitem(config.PROVIDERS["zai"], "base_url", "https://provider.invalid/v1")
    sid = platform.create(project=str(repo) if project else None, model="ollama/tiny")["id"]
    other = platform.create()["id"]
    calls = []

    def predict(*args, **kwargs):
        calls.append(kwargs["profile"].model)
        return response("OK")

    monkeypatch.setattr(agent, "llm_chat", predict)
    monkeypatch.setattr(llm, "chat", predict)

    def run(text):
        return wait(platform, platform.submit(sid, text=text))["result"]

    assert "zai/glm-test" in run("/api glm-test")
    assert "zai/glm-test" in run("/model")
    assert "fake-key" not in run("/models")
    assert platform.session(sid)["model"] == "zai/glm-test"
    assert platform.session(other)["model"] == "ollama"
    job = platform.submit(sid, text="проверка")
    prompt = wait(platform, job, "waiting_approval")["approval"]
    assert "provider.invalid" in prompt["question"] and not calls
    platform.decide(job["id"], prompt["id"], True)
    assert wait(platform, job)["result"] == "OK"
    assert "ollama/tiny" in run("/local")
    assert run("привет") == "OK"
    assert calls == ["glm-test", "tiny"]
    assert "zai/glm-test" in run("/api")
    events, _ = platform.events(sid=sid)
    assert sum(e["type"] == "session.updated" for e in events) == 3


def test_model_selection_by_id_via_rest(api):
    req = api.post("/v1/sessions", json={"model": "ollama/my-model"})
    assert req.status_code == 201 and req.json()["model"] == "ollama/my-model"
    path = "/v1/sessions/" + req.json()["id"]
    assert api.patch(path, json={"model": "zai/glm-test"}).json()["model"] == "zai/glm-test"
    assert api.patch(path, json={"model": "bad-provider/xxx"}).status_code == 422
    assert api.get(path).json()["model"] == "zai/glm-test"


def test_pause_inventory_preserves_local_processing(platform, tmp_path, monkeypatch):
    from chloe import tools

    work = tmp_path / "inventory"
    work.mkdir()
    monkeypatch.setattr(tools, "WORKDIR", work)
    monkeypatch.setitem(config.PROVIDERS["zai"], "base_url", "https://example.invalid/v1")
    monkeypatch.setitem(config.PROVIDERS["zai"], "api_key", "")
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: pytest.fail("local operation"))
    (work / "info.txt").write_text("sample")
    sid = platform.create(model="zai")["id"]
    job = platform.submit(sid, text="Составь список всех файлов рабочей папки и сохрани его в files.xlsx")
    approval = wait(platform, job, "waiting_approval")["approval"]
    assert "CREATE new table" in approval["question"]
    platform.stop(job["id"], pause=True)
    wait(platform, job, "paused")
    assert not (work / "files.xlsx").exists()
    platform.resume(job["id"])
    current = wait(platform, job, "waiting_approval")["approval"]
    assert current["id"] != approval["id"]
    assert "CREATE new table" in current["question"]
    platform.decide(job["id"], current["id"], True)
    assert "Строк с данными — 1" in wait(platform, job)["result"]
    assert (work / "files.xlsx").is_file()
    events, _ = platform.events(jid=job["id"])
    assert not any(e["type"].startswith("model.") for e in events)


def test_inference_deadline_is_distinct_from_poll_interval(platform):
    def fail():
        raise TimeoutError("fixture timed out")
    with pytest.raises(TimeoutError,match="fixture timed out"):
        platform._predict(fail,threading.Event())
    assert platform._predict(lambda:42,threading.Event())==42


def test_cancelled_inference_discards_late_value_and_releases_slot(platform):
    from chloe import execution

    stop = threading.Event()
    def finish_after_stop():
        stop.set()
        return "late"
    with pytest.raises(execution.Stopped):
        platform._predict(finish_after_stop,stop)
    assert platform._predict(lambda:"fresh",threading.Event())=="fresh"
