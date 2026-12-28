import json
import socket
import threading
import time

import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP

from chloe import agent, llm
from chloe.coding.project import Project
from chloe.coding.runtime import CodingRun
from chloe.models import Profile
from chloe.platform.extensions import load_registry
from chloe.registry import ToolRegistry
from examples.stage5.words import register


@pytest.fixture
def registry():
    tools = ToolRegistry()
    register(tools)
    return tools


def test_registry_validation(registry):
    with pytest.raises(ValueError):
        register(registry)
    for invalid in ("read_code", "write_file", "user.name", "run_tests"):
        with pytest.raises(ValueError):
            registry.register(invalid, "Bad", {"type": "object"}, print)
    with pytest.raises(ValueError):
        registry.register("bad", "Bad", {"type": "object", "$ref": "https://example.org/"}, print)
    with pytest.raises(ValueError):
        registry.invoke("word_count", {"text": 22}, lambda _: pytest.fail("invalid arguments"))
    with pytest.raises(PermissionError):
        registry.invoke("word_count", {"text": "hello"}, lambda _: False)
    assert not registry.select([]).names()
    assert "word_count" not in {x["name"] for x in registry.catalog("review")}
    assert json.loads(registry.invoke("word_count", {"text": "один два"}, lambda _: True))["words"] == 2


@pytest.mark.parametrize(
    "server",
    [
        {"url": "http://remote.invalid/mcp"},
        {"url": "https://example.org?key=value"},
        {"command": "$PYTHON", "url": "https://example.org"},
        {"command": "$PYTHON", "tools": []},
        {"command": "$PYTHON", "timeout": 0},
        {"command": "$PYTHON", "bearer_env": "TOKEN"},
    ],
)
def test_invalid_mcp(tmp_path, server):
    path = tmp_path / "extensions.json"
    path.write_text(json.dumps({"mcp": {"demo": {"tools": ["a"], **server}}}))
    with pytest.raises(ValueError):
        load_registry(path)


def test_mcp_timeout(tmp_path):
    path = tmp_path / "extensions.json"
    path.write_text(
        json.dumps(
            {
                "mcp": {
                    "slow": {
                        "tools": ["a"],
                        "command": "$PYTHON",
                        "args": ["-c", "import time; time.sleep(15)"],
                        "timeout": 1,
                    }
                }
            }
        )
    )
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="slow"):
        load_registry(path)
    assert time.monotonic() - started < 10


def test_http_mcp(tmp_path):
    demo = FastMCP("test", stateless_http=True, json_response=True)

    @demo.tool()
    def double(value: int) -> int:
        return 2 * value

    @demo.tool()
    def hidden() -> int:
        return 4

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(demo.streamable_http_app(), ws="none", log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 6
            while not server.started:
                assert time.monotonic() < deadline
                time.sleep(0.02)
            path = tmp_path / "http.json"
            path.write_text(
                json.dumps(
                    {
                        "mcp": {
                            "numbers": {
                                "tools": ["double"],
                                "url": f"http://127.0.0.1:{port}/mcp",
                                "timeout": 5,
                            }
                        }
                    }
                )
            )
            registry = load_registry(path)
            assert registry.names() == ["mcp_numbers_double"]
            result = registry.invoke("mcp_numbers_double", {"value": 9}, lambda _: True)
            assert json.loads(result)["result"] == 18
        finally:
            server.should_exit = True
            thread.join(5)


def test_coding_registry_only_build(tmp_path, registry):
    with Project(tmp_path, registry=registry, confirm=lambda _: True) as project:
        profile = Profile("ollama", "fake")
        for mode in ("plan", "review", "debug"):
            assert "word_count" not in CodingRun(project, mode, profile).allowed
        project.set_mode("build")
        assert "word_count" not in CodingRun(project, "plan", profile, child=True).allowed
        run = CodingRun(project, "build", profile)
        args = {"text": "one two three"}
        assert json.loads(run.perform("word_count", args))["words"] == 3
        with pytest.raises(ValueError):
            run.perform("word_count", args)


def test_work_agent_extension(registry, monkeypatch):
    from types import SimpleNamespace

    approvals = []

    def chat(messages, tools, **kwargs):
        assert "word_count" in {t["function"]["name"] for t in tools}
        fn = SimpleNamespace(name="word_count", arguments={"text": "a b"})
        if messages[-1]["role"] == "tool":
            assert json.loads(messages[-1]["content"])["words"] == 2
            reply = SimpleNamespace(content="2", tool_calls=[])
        else:
            reply = SimpleNamespace(content="", tool_calls=[SimpleNamespace(function=fn)])
        return llm._response(reply, len(messages), "fake")

    monkeypatch.setattr(agent, "llm_chat", chat)
    app = agent.Agent(Profile("ollama", "fake"), {"word_count", "plan_task"}, registry=registry)
    assert app.run("Use word_count", "test-registry", lambda q: approvals.append(q) or True) == "2"
    assert len(approvals) == 1


def test_cancel_real_stdio_mcp_and_release_worker(tmp_path):
    import psutil
    from chloe.platform.service import Platform

    marker = tmp_path / "started"
    (tmp_path / "server.py").write_text(
        """import asyncio, os
from pathlib import Path
from mcp.server.fastmcp import FastMCP

server = FastMCP("slow")
@server.tool()
async def slow() -> str:
    Path("started").write_text(str(os.getpid()))
    await asyncio.sleep(60)
    return "late"

server.run(transport="stdio")
""",
        encoding="utf-8",
    )
    spec = tmp_path / "mcp.json"
    spec.write_text(
        json.dumps(
            {"mcp": {"slow": {"command": "$PYTHON", "args": ["server.py"], "tools": ["slow"], "timeout": 20}}}
        )
    )
    with Platform(path=tmp_path / "db", registry=load_registry(spec), workers=1) as service:
        sid = service.create(extensions=["mcp_slow_slow"])["id"]
        job = service.submit(sid, tool="mcp_slow_slow", arguments={})
        jid = job["id"]
        with service.changed:
            assert service.changed.wait_for(lambda: service.job(jid)["approval"], 4)
            service.decide(jid, service.job(jid)["approval"]["id"], True)
        deadline = time.monotonic() + 12
        while not marker.exists() or not marker.stat().st_size:
            assert time.monotonic() < deadline, service.job(jid)
            time.sleep(0.02)
        child = psutil.Process(int(marker.read_text()))
        service.stop(jid)
        another = service.submit(sid, text="/models")
        with service.changed:
            assert service.changed.wait_for(lambda: service.job(another["id"])["status"] == "succeeded", 8)
        assert service.job(jid)["status"] == "cancelled"
        assert not child.is_running()
