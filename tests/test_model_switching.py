"""Exercise both sides of a switch without contacting an external provider."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import httpx
import pytest

from chloe import config, core, llm, memory
from chloe.agent import Agent
from chloe.coding.project import Project
from chloe.platform.client import Client


@pytest.fixture
def provider(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HOME", tmp_path / "home")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    spec = config.PROVIDERS["zai"]
    monkeypatch.setitem(spec, "api_key", "placeholder-key")
    monkeypatch.setitem(spec, "base_url", "https://provider.invalid/v1")
    monkeypatch.setitem(spec, "model", "glm-test")
    monkeypatch.setattr(config, "ZAI_THINKING", "off")
    calls = []

    def handler(request):
        assert request.url == "https://provider.invalid/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer placeholder-key"
        body = json.loads(request.content)
        calls.append(body)
        message = {"role": "assistant", "content": "Принято"}
        if body["model"] == "glm-denied":
            return httpx.Response(401, json={"error": {"message": "invalid placeholder-key"}})
        if body["model"] == "glm-tools" and len(calls) == 1:
            message.update(
                content=None,
                tool_calls=[
                    {
                        "id": "read1",
                        "type": "function",
                        "function": {
                            "name": "read_code",
                            "arguments": json.dumps({"path": "a.py", "start": 1, "end": 1}),
                        },
                    }
                ],
            )
        return httpx.Response(
            200,
            json={
                "id": "example",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                        "message": message,
                    }
                ],
            },
        )

    with llm.OpenAI(
        base_url=spec["base_url"],
        api_key=spec["api_key"],
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as client:
        monkeypatch.setattr(llm, "_client", client)
        monkeypatch.setattr(llm, "_client_key", (spec["base_url"], spec["api_key"]))
        yield calls


def test_fast_switch_returns_to_exact_profile_without_losing_history(provider, monkeypatch):
    local = []

    def answer(**body):
        local.append(body)
        return NS(message=NS(content="локально", tool_calls=None))

    monkeypatch.setattr(llm.ollama, "chat", answer)
    s = "fast-switch"
    chat = Agent()
    assert "ollama/tiny" in chat.command("/model ollama/tiny", s)
    assert chat.run("Маркер 4123", s) == "локально"
    assert "zai/glm-test" in core.respond(chat, "/api", s, None)
    assert "placeholder-key" not in chat.command("/models", s)
    assert not provider
    assert "отменена" in chat.run("Не передавай", s, lambda _: False)
    assert not provider and "Не передавай" not in str(memory.recent(s))
    assert "Принято" == Agent().run("продолжи", s, lambda q: "provider.invalid" in q)
    assert len(provider) == 1
    assert "Маркер 4123" in str(provider[0]["messages"])
    assert provider[0]["thinking"] == {"type": "disabled"}
    assert "chat_template_kwargs" not in provider[0] and "top_k" not in provider[0]
    assert "glm-fast" in chat.command("/api glm-fast", s)
    assert "ollama/tiny" in chat.command("/local", s)
    assert chat.run("продолжи", s) == "локально"
    assert local[-1]["model"] == "tiny" and "Принято" in str(local[-1]["messages"])
    assert "zai/glm-fast" in Agent().command("/api", s)
    assert memory.model("other-switch") is None


def test_switch_rejects_misconfiguration_without_losing_model(provider, monkeypatch, tmp_path):
    agent = Agent()
    with Project(tmp_path, model="ollama/tiny") as project:
        session = project.session
        assert "не подходит" in project.command("/local zai")
        assert "не подходит" in project.command("/api ollama")
        monkeypatch.setitem(config.PROVIDERS["zai"], "api_key", "")
        assert "CHLOE_ZAI_KEY" in project.command("/api")
        assert "CHLOE_ZAI_KEY" in agent.command("/api", "bad-key")
        assert project.model == "ollama/tiny" and memory.model(session) is None
        assert agent.exit_code == 1 and memory.model("bad-key") is None
        assert not provider


def test_cloud_project_switch_calls_tools_after_approval(provider, tmp_path):
    (tmp_path / "a.py").write_text("X = 2019")
    with Project(tmp_path, model="ollama/small") as project:
        assert "zai/glm-tools" in project.command("/api zai/glm-tools")
        assert not provider
        assert "отклонена" in project.command("/review прочти код")
        assert not provider
        questions = []
        project.confirm = lambda q: questions.append(q) or True
        answer = project.command("/review Вызови read_code ровно один раз для a.py со строк 1 по 1")
        assert answer == "Принято" and len(questions) == 1
        assert len(provider) == 2
        assert provider[0]["tools"][0]["function"]["name"] == "read_code"
        assert "tools" not in provider[1]
        tool = next(m for m in provider[1]["messages"] if m["role"] == "tool")
        assert tool == {"role": "tool", "tool_call_id": "read1", "content": "1: X = 2019"}
        assert "ollama/small" in project.command("/local")
        assert "zai/glm-tools" in project.command("/api")
    with Project(tmp_path) as reopened:
        assert reopened.model == "zai/glm-tools"


def test_provider_error_hides_credentials_in_history_and_logs(provider, capsys):
    chat = Agent()
    sid = "secret-echo"
    chat.command("/api glm-denied", sid)
    reply = chat.run("hello", sid, lambda _: True)
    assert "HTTP 401" in reply and "/local" in reply
    assert "placeholder-key" not in reply + str(memory.recent(sid)) + capsys.readouterr().out
    assert len(provider) == 1 and chat.exit_code == 1
    assert "ollama/" in chat.command("/local", sid)


def test_local_only_switch_cannot_select_external_host(provider, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "https://ollama.example.org")
    assert "не подходит" in Agent().command("/local ollama", "remote-ollama")
    assert memory.model("remote-ollama") is None
    assert "zai/glm-test" in Agent().command("/api", "remote-ollama")


def test_cli_switch_on_startup_without_inference(tmp_path):
    env = dict(
        os.environ,
        CHLOE_HOME=str(tmp_path / "home"),
        CHLOE_WORKDIR=str(tmp_path / "work"),
        CHLOE_PROVIDER="ollama",
        CHLOE_ZAI_KEY="test",
        CHLOE_ZAI_URL="https://provider.invalid/v1",
        OLLAMA_HOST="http://127.0.0.1:11434",
    )

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "chloe", *args],
            env=env,
            input="/quit\n",
            encoding="utf-8",  # chloe.cli always writes UTF-8 to a pipe, including on Windows.
            capture_output=True,
            check=True,
            timeout=20,
        ).stdout

    assert "Chloe · ollama/tiny" in run("--model", "ollama/tiny")
    assert "Chloe · zai" in run("--api")
    assert "Chloe · zai" in run()
    assert "Chloe · ollama/tiny" in run("--local")


def test_missing_platform_token_explains_standalone_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.delenv("CHLOE_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="python -m chloe --api.*python -m chloe serve"):
        Client()
    assert not (tmp_path / "platform.token").exists()


def test_switch_back_from_api_uses_active_llama_limit(provider, monkeypatch, tmp_path):
    from contextlib import nullcontext
    from chloe import agent

    monkeypatch.setitem(config.PROVIDERS["llama"], "base_url", "http://127.0.0.1:8080/v1")
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "models.json").write_text(
        json.dumps({"desktop": {"provider": "llama", "model": "test-local", "ctx": 131072}})
    )
    item = NS(id="test-local", meta={"n_ctx": 16384, "n_ctx_train": 262144})
    client = NS(models=NS(list=lambda: [item]))
    monkeypatch.setattr(llm, "OpenAI", lambda **kw: nullcontext(client))
    requests = []

    def answer(**kwargs):
        requests.append(kwargs)
        return llm._response(NS(content="да"), 1, "llama")

    monkeypatch.setattr(agent, "llm_chat", answer)
    sid = "active-context"
    memory.model(sid, "desktop")
    chat = Agent()
    assert "zai/glm-test" in chat.command("/api", sid)
    assert "ctx=16384" in chat.command("/local", sid)
    assert "ctx=16384" in chat.command("/model", sid)
    assert chat.run("привет", sid) == "да"
    assert requests[0]["profile"].ctx == requests[0]["options"]["num_ctx"] == 16384
    assert not provider


def test_switch_api_works_during_local_outage(provider, monkeypatch):
    def offline(**kw):
        raise OSError("offline")

    monkeypatch.setattr(llm, "OpenAI", offline)
    sid = "offline"
    memory.model(sid, "llama")
    chat = Agent()
    assert "zai/glm-test" in chat.command("/api", sid)
    reply = chat.command("/local llama", sid)
    assert "llama.cpp" in reply and "/local" in reply and chat.exit_code == 1
    assert memory.model(sid) == "zai"
    assert not provider


@pytest.mark.parametrize("text", [
    "Переключись с API на локальную модель.",
    "Мне нужно переключиться с API на локальную модель",
    "Переключи меня на локалку",
])
def test_local_request_is_a_control_before_cloud_consent(provider, tmp_path, text):
    chat = Agent()
    sid = "switch-by-text"
    chat.command("/model ollama/tiny", sid)
    chat.command("/api", sid)
    assert "/local" in chat.command("/api", sid)
    assert "/local" in chat.command("/model", sid)
    reply = core.respond(chat, text, sid, pytest.fail)
    assert "ollama/tiny" in reply and memory.model(sid) == "ollama/tiny"
    assert not memory.recent(sid)
    with Project(tmp_path, model="ollama/project-local", confirm=pytest.fail) as project:
        project.command("/api")
        assert "ollama/project-local" in project.command("Вернись на локальную модель")
        assert project.model == "ollama/project-local"
    assert not provider


@pytest.mark.parametrize("text,literal", [
    ("Переключись с API на локальную модель", True),
    ("Как переключиться с API на локальную модель?", False),
    ("Не переключайся на локальную модель", False),
    ("Переключись на окно Chrome", False),
])
def test_only_explicit_text_requests_change_mode(text, literal):
    prompts = []
    chat = NS(run=lambda message, *_: prompts.append(message))
    core.respond(chat, text, "unrelated", None, literal=literal)
    assert prompts == [text]
