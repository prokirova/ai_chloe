"""Opt-in Desktop projections over the original FastAPI and SQLite service."""

import json
import os
import threading
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from chloe import agent, config, execution, llm, models, tools
from chloe.platform.api import create_app
from chloe.platform.views import model_status

TOKEN = "t" * 40


def test_project_picker_ignores_stale_folders_and_rejects_replaced_links(tmp_path, monkeypatch):
    from chloe.platform.desktop_projects import projects, remember_project

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(config, "HOME", home)
    monkeypatch.delenv("CHLOE_DESKTOP_PROJECTS", raising=False)
    project = tmp_path / "shop"
    project.mkdir()
    root = remember_project(str(project))
    assert projects() == {root}
    moved = tmp_path / "moved"
    project.rename(moved)
    assert not projects()
    try:
        project.symlink_to(moved, target_is_directory=True)
    except OSError:
        return  # Windows accounts without the symlink privilege.
    assert not projects()
    with pytest.raises(PermissionError):
        remember_project(str(project))


@pytest.fixture
def api(tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    root = tmp_path / "тест проекта"
    root.mkdir()
    work = tmp_path / "папка"
    work.mkdir()
    for module in (tools, config):
        monkeypatch.setattr(module, "WORKDIR", work)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    app = create_app(TOKEN, projects=[root], path=tmp_path / "db")
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5555),
                    headers={"Authorization": "Bearer " + TOKEN}) as client:
        yield client, app.state.service, root, work


def wait(platform, job, state="succeeded"):
    with platform.changed:
        assert platform.changed.wait_for(lambda: platform.job(job["id"])["status"] == state, 6), \
            platform.job(job["id"])
        return platform.job(job["id"])


def test_file_views_reuse_boundaries_and_no_shutdown_of_external_server(api, monkeypatch):
    client, service, project, work = api
    sid = service.create(project=str(project))["id"]
    chat = service.create()["id"]
    route = f"/v1/sessions/{sid}/files"
    folder = project / "Данные"
    folder.mkdir()
    (folder / "ёж.txt").write_text("Проверка\n", "utf8")
    (project / ".gitignore").write_text("outside.txt\n", "utf8")
    for path in ["outside.txt", "sensitive.pem", ".env", "data.db", "inbox.txt"]:
        (project / path).write_text("private", "utf8")
    os.link(project / "inbox.txt", project / "extra.txt")
    assert client.get(route).json()["entries"] == [
        {"name": "Данные", "path": "Данные", "directory": True},
        {"name": ".gitignore", "path": ".gitignore", "directory": False},
    ]
    allowed = client.get(route, params={"path": "Данные/ёж.txt"}).json()
    assert allowed["content"] == "Проверка\n" and len(allowed["revision"]) == 64
    for path in ("../x", "outside.txt", "sensitive.pem", "data.db", "extra.txt", "C:\\x", "//share/f"):
        assert client.get(route, params={"path": path}).status_code == 403
    assert client.get(route, headers={"Origin": "http://tauri.localhost"}).status_code == 403
    assert client.get(route, headers={"Host": "invalid.test"}).status_code == 403
    assert client.get(route, headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert client.post("/v1/desktop/stop").status_code == 404
    service.engine.roots.clear()
    assert client.get(route).status_code == 403
    (work / "таблица.csv").write_text("имя,цена\nчай,100\n", "utf8")
    result = client.get(f"/v1/sessions/{chat}/files", params={"path": "таблица.csv"}).json()
    assert json.loads(result["content"])["rows"] == [["чай", "100"]]
    assert client.get(f"/v1/sessions/{chat}/files", params={"path": str(project)}).status_code == 403


def test_attached_text_never_becomes_a_command_or_escapes_consent(api, monkeypatch):
    client, platform, _, work = api
    monkeypatch.setitem(config.PROVIDERS["zai"], "api_key", "synthetic-key")
    monkeypatch.setitem(config.PROVIDERS["zai"], "base_url", "https://fixture.invalid/v1")
    calls = []

    def answer(**kwargs):
        calls.append(kwargs["messages"])
        return llm._response(NS(content="Принято", tool_calls=[]), 1, "zai")

    monkeypatch.setattr(agent, "llm_chat", answer)
    path = work / "Вопрос.txt"
    path.write_text("/local\nСодержимое материала 7654", "utf8")
    sid = platform.create(model="zai")["id"]
    route = f"/v1/sessions/{sid}"
    item = client.get(route + "/files", params={"path": path.name}).json()
    body = {"text": "Изучи вложение", "progress": True,
            "attachments": [{"path": path.name, "revision": item["revision"]}]}
    assert client.get("/v1/models/status?model=zai").json()["state"] == "unverified"
    assert "synthetic-key" not in client.get("/v1/models").text
    first = client.post(route + "/jobs", json=body).json()
    approval = wait(platform, first, "waiting_approval")["approval"]
    assert not calls and approval["kind"] == "cloud" and approval["host"] == "fixture.invalid"
    assert approval["paths"] == [str(path)]
    assert path.name in approval["question"] and "7654" not in approval["question"]
    platform.decide(first["id"], approval["id"], False)
    assert "отменена" in wait(platform, first, "failed")["result"] and not calls
    second = client.post(route + "/jobs", json=body).json()
    approval = wait(platform, second, "waiting_approval")["approval"]
    platform.decide(second["id"], approval["id"], True)
    assert wait(platform, second)["result"] == "Принято"
    assert len(calls) == 1 and "7654" in str(calls[0])
    assert "7654" not in client.get(route + "/history").text
    assert "7654" not in client.get("/v1/jobs/" + second["id"] + "/events").text
    assert platform.session(sid)["model"] == "zai"
    path.write_text("new", "utf8")
    changed = client.post(route + "/jobs", json=body).json()
    assert "изменилось" in wait(platform, changed, "failed")["result"] and len(calls) == 1
    body["attachments"][0]["path"] = "../not-allowed.txt"
    denied = client.post(route + "/jobs", json=body).json()
    assert wait(platform, denied, "failed")["approval"] is None and len(calls) == 1


def test_draft_is_transient_cancel_drops_late_chunks(api, monkeypatch):
    client, platform, _, _ = api
    waiting, release, ended = threading.Event(), threading.Event(), threading.Event()

    def inference(**kw):
        try:
            execution.preview()("pending draft")
            waiting.set()
            release.wait(6)
            execution.preview()("late text")
            return llm._response(NS(content="late final", tool_calls=[]), 1, "fake")
        finally:
            ended.set()

    monkeypatch.setattr(agent, "llm_chat", inference)
    sid = platform.create()["id"]
    job = platform.submit(sid, text="Привет", progress=True)
    try:
        assert waiting.wait(4)
        assert platform.job(job["id"])["preview"] == "pending draft"
        assert "pending draft" not in str(platform.events(jid=job["id"]))
        platform.stop(job["id"])
        stopped = wait(platform, job, "cancelled")
        assert not stopped["preview"] and "late" not in stopped["result"]
    finally:
        release.set()
    assert ended.wait(4)
    assert "late" not in client.get(f"/v1/sessions/{sid}/history").text
    assert not platform.open_jobs()


def test_tool_output_pagination_and_clear(api):
    client, service, project, _ = api
    sid = service.create(project=str(project), mode="build")["id"]
    session = f"/v1/sessions/{sid}"
    job = service.submit(sid, text="/test python -c \"print('evidence-233')\"", progress=True)
    approval = wait(service, job, "waiting_approval")["approval"]
    assert approval["kind"] == "tests" and approval["paths"] == [str(project)]
    assert service.open_jobs()[0]["id"] == job["id"]
    service.decide(job["id"], approval["id"], True)
    wait(service, job)
    log = f"/v1/jobs/{job['id']}"
    events = client.get(log + "/activity").json()
    assert "evidence-233" in str(events)
    assert "evidence-233" not in client.get(log + "/events").text
    assert client.get(log + "/activity", params={"after": events[1]["id"]}).json() == events[2:]
    later = service.submit(sid, text="/project")
    wait(service, later)
    assert client.get(session + "/jobs?limit=1").json()[0]["id"] == later["id"]
    assert client.get(session + "/jobs", params={"before": later["id"]}).json()[0]["id"] == job["id"]
    assert client.delete(session + "/history").status_code == 204
    assert client.get(log + "/activity").status_code == 404
    assert service.db.execute("SELECT count(*) FROM job_outputs").fetchone()[0] == 0


def test_no_remote_probes_or_weight_loads(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("An external connection or inference was attempted")
    monkeypatch.setattr(llm.server, "start", forbidden)
    monkeypatch.setattr(llm, "validate_profile", forbidden)
    monkeypatch.setenv("OLLAMA_HOST", "https://models.invalid")
    monkeypatch.setitem(config.PROVIDERS["llama"], "base_url", "http://other.invalid")
    monkeypatch.setitem(config.PROVIDERS["zai"], "api_key", "synthetic")
    for profile in ("llama", "ollama", "zai"):
        assert model_status(profile)["state"] == "unverified"
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    assert models.resolve("ollama/demo:cloud").remote_host == "ollama.com"
    assert model_status("ollama/demo:cloud")["state"] == "unverified"
    monkeypatch.setitem(config.PROVIDERS["zai"], "api_key", "")
    assert model_status("zai")["state"] == "error"


def test_cross_session_model_preferences(api, monkeypatch):
    _, platform, _, _ = api
    monkeypatch.setitem(config.PROVIDERS["zai"], "api_key", "synthetic")
    first = platform.create(model="ollama/small")["id"]
    other = platform.create()["id"]
    platform.update(first, model="zai/demo")
    wait(platform, platform.submit(first, text="/local"))
    assert platform.session(first)["model"] == "ollama/small"
    wait(platform, platform.submit(first, text="/api"))
    assert platform.session(first)["model"] == "zai/demo"
    assert platform.session(other)["model"] == "ollama"
