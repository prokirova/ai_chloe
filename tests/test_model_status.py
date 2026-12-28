"""Failures at the model and at the Chloe transport have different remedies."""

import httpx
import pytest

from chloe import config, llm, memory, telegram_bot
from chloe.agent import Agent
from chloe.platform.client import Client
from chloe.platform.telegram import TelegramClient

TOKEN = "private-test-value" * 2


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(config, "LLM_PROVIDER", "llama")
    monkeypatch.setitem(config.PROVIDERS["llama"], "base_url", "http://127.0.0.1:8080/v1")
    monkeypatch.setitem(config.PROVIDERS["llama"], "model", "tiny")
    monkeypatch.setitem(config.PROVIDERS["zai"], "base_url", "https://provider.invalid/v1")
    monkeypatch.setitem(config.PROVIDERS["zai"], "api_key", TOKEN)
    monkeypatch.setitem(config.PROVIDERS["zai"], "model", "glm-fake")
    requests = []
    online = []

    def handle(request):
        requests.append(request)
        assert request.method == "GET" and str(request.url) == "http://127.0.0.1:8080/v1/models"
        if not online:
            raise httpx.ConnectError(TOKEN)
        return httpx.Response(200, json={"data": [{"id": "tiny", "meta": {"n_ctx": 4096}}]})

    monkeypatch.setattr(llm, "_http_client", lambda url: httpx.Client(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(telegram_bot, "agent", Agent())
    monkeypatch.setattr(telegram_bot, "remote", None)
    monkeypatch.setattr(telegram_bot, "projects", {})
    return requests, online


def test_standalone_offline_profile_and_recovery(local):
    requests, online = local
    sid = "tg648"
    memory.model(sid, "llama/tiny")
    memory.add(sid, "user", "history marker")

    def send(text):
        return telegram_bot.dispatch(text, 648, "text", lambda _: pytest.fail("unexpected consent"))

    reply = send("/model")
    assert "llama/tiny" in reply and "ctx=" in reply and "/api" in reply
    assert "llama.cpp" in reply and "недоступ" in reply and "сервер Chloe" not in reply
    assert TOKEN not in reply and "ConnectError" not in reply
    assert memory.model(sid) == "llama/tiny"
    assert "llama/tiny" in send("/models")
    assert len(requests) == 1
    online.append(True)
    assert "ctx=4096" in send("/model")
    assert memory.model(sid) == "llama/tiny"
    online.clear()
    assert "zai/glm-fake" in send("/api")
    assert "zai/glm-fake" in send("/model")
    assert "отменена" in telegram_bot.dispatch("private", 648, "text", lambda _: False)
    assert len(requests) == 2 and memory.model(sid) == "zai"
    assert memory.recent(sid) == [{"role": "user", "content": "history marker"}]


def test_local_mode_exits_api_even_before_llama_starts(local):
    requests, online = local
    sid = "switch-while-offline"
    memory.model(sid, "llama/tiny")
    chat = Agent()
    assert "zai/glm-fake" in chat.command("/api", sid)
    reply = chat.command("/local", sid)
    assert "llama/tiny" in reply and "недоступ" in reply and "/api" not in reply
    assert memory.model(sid) == "llama/tiny" and memory.preferred_model(sid, "api") == "zai"
    assert "недоступ" in Agent().run("локальный запрос", sid, pytest.fail)
    assert len(requests) == 2 and not memory.recent(sid)
    online.append(True)
    assert "ctx=4096" in Agent().command("/model", sid)
    assert "zai/glm-fake" in Agent().command("/api", sid)


@pytest.mark.parametrize("status", [503, 401])
def test_local_mode_distinguishes_startup_from_bad_credentials(local, monkeypatch, status):
    def handle(request):
        return httpx.Response(status, json={"error": {"message": TOKEN}})

    monkeypatch.setattr(llm, "_http_client", lambda url: httpx.Client(transport=httpx.MockTransport(handle)))
    sid = f"switch-status-{status}"
    chat = Agent()
    chat.command("/api", sid)
    reply = chat.command("/local", sid)
    assert TOKEN not in reply
    if status == 503:
        assert "пока не готов" in reply and memory.model(sid) == "llama" and not chat.exit_code
    else:
        assert memory.model(sid) == "zai" and chat.exit_code


def test_status_distinguishes_wrong_model_without_echoing_server_data(local, monkeypatch):
    def handle(request):
        return httpx.Response(200, json={"data": [{"id": TOKEN}]})

    monkeypatch.setattr(llm, "_http_client", lambda url: httpx.Client(transport=httpx.MockTransport(handle)))
    memory.model("wrong-model", "llama/tiny")
    reply = Agent().command("/model", "wrong-model")
    assert "llama/tiny" in reply and "llama.cpp доступен" in reply and "не загружена" in reply
    assert TOKEN not in reply and memory.model("wrong-model") == "llama/tiny"


@pytest.mark.parametrize("status", [200, 401, 503])
def test_invalid_model_listing_keeps_saved_profile_private_errors(local, monkeypatch, status):
    def handle(request):
        return httpx.Response(status, text=TOKEN, headers={"content-type": "application/json"})

    monkeypatch.setattr(llm, "_http_client", lambda url: httpx.Client(transport=httpx.MockTransport(handle)))
    sid = f"invalid-listing-{status}"
    memory.model(sid, "llama/tiny")
    reply = Agent().command("/model", sid)
    assert "llama/tiny" in reply and "недоступ" in reply and "/api" in reply
    assert TOKEN not in reply and "Error" not in reply and memory.model(sid) == "llama/tiny"


def test_remote_profile_selection_and_status_do_not_probe_remote_llama(local, monkeypatch):
    requests, _ = local
    monkeypatch.setitem(config.PROVIDERS["llama"], "base_url", "https://provider.invalid/v1")
    agent = Agent()
    sid = "remote-status"
    assert "llama/tiny" in agent.command("/model llama/tiny", sid)
    assert "llama/tiny" in agent.command("/model", sid)
    assert "отменена" in agent.run("private", sid, lambda _: False)
    assert not requests


def test_invalid_provider_url_never_echoes_credentials(local, monkeypatch):
    monkeypatch.setitem(config.PROVIDERS["llama"], "base_url", f"http://127.0.0.1:{TOKEN}/v1")
    chat = Agent()
    for command in ("/model", "/models"):
        reply = chat.command(command, "invalid-url")
        assert TOKEN not in reply and "порт" in reply
    assert not local[0]


def test_error_during_generation_is_a_provider_failure(local, monkeypatch, capsys):
    from chloe import agent

    def disconnect(**kwargs):
        raise httpx.ReadError(TOKEN)

    local[1].append(True)
    monkeypatch.setattr(agent, "llm_chat", disconnect)
    reply = telegram_bot.dispatch("hello", 655, "text", None)
    assert "llama.cpp недоступен" in reply and "Chloe недоступен" not in reply
    output = reply + str(memory.recent("tg655")) + capsys.readouterr().out
    assert TOKEN not in output and "ReadError" not in output


@pytest.mark.parametrize("failure", ["connect", "timeout", "server", "auth"])
def test_server_error_does_not_guess_a_local_model(failure, local):
    def offline(request):
        if failure == "connect":
            raise httpx.ConnectError(TOKEN)
        if failure == "timeout":
            raise httpx.ReadTimeout(TOKEN)
        return httpx.Response(401 if failure == "auth" else 503, json={"detail": TOKEN})

    with Client(token=TOKEN, transport=httpx.MockTransport(offline)) as client:
        bot = TelegramClient(client, 21, None)
        reply = bot.dispatch("/model", 21, "text", None)
        assert "Chloe" in reply and "llama" not in reply and "zai" not in reply
        assert ("401" if failure == "auth" else "недоступ") in reply
        assert TOKEN not in reply and "httpx" not in reply and "Error" not in reply
        assert not bot.sessions and not local[0]


def test_server_profile_survives_loss_of_chloe_and_model(local, tmp_path):
    from fastapi.testclient import TestClient

    from chloe.platform.api import create_app
    from chloe.platform.engine import session_key

    requests, online = local
    disconnected = False

    def route(request):
        if disconnected:
            raise httpx.ConnectError(TOKEN)
        response = api.request(
            request.method, request.url.path, content=request.content, headers=dict(request.headers)
        )
        return httpx.Response(response.status_code, content=response.content)

    app = create_app(TOKEN, path=tmp_path / "platform")
    with (
        TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 1234)) as api,
        Client(token=TOKEN, transport=httpx.MockTransport(route)) as client,
    ):
        bot = TelegramClient(client, 35, None)
        sid = bot.session()
        key = session_key(app.state.service.session(sid))
        memory.add(key, "user", "original conversation")
        status = bot.dispatch("/model", 35, "text", None)
        assert "llama/tiny" in status and "llama.cpp" in status and "недоступ" in status
        assert "Chloe недоступен" not in status and TOKEN not in status
        disconnected = True
        status = bot.dispatch("/model", 35, "text", None)
        assert "Chloe недоступен" in status and "llama" not in status and TOKEN not in status
        disconnected = False
        online.append(True)
        assert "ctx=4096" in bot.dispatch("/model", 35, "text", None)
        assert bot.session() == sid and app.state.service.session(sid)["model"] == "llama"
        assert "zai/glm-fake" in bot.dispatch("/api", 35, "text", None)
        assert "zai/glm-fake" in bot.dispatch("/model", 35, "text", None)
        assert len(requests) == 2
        assert memory.recent(key) == [{"role": "user", "content": "original conversation"}]


def test_lost_event_stream_offers_follow_without_replaying_job(local):
    submissions = []

    def route(request):
        if request.url.path.endswith("/sessions"):
            return httpx.Response(201, json={"id": "test"})
        if request.url.path.endswith("/jobs"):
            submissions.append(request)
            return httpx.Response(202, json={"id": "a" * 32})
        assert request.url.path.endswith("/events")
        raise httpx.ReadError(TOKEN)

    with Client(token=TOKEN, transport=httpx.MockTransport(route)) as client:
        bot = TelegramClient(client, 44, None)
        status = bot.dispatch("/model", 44, "text", None)
        assert "Chloe недоступен" in status and "/follow " + "a" * 32 in status
        assert TOKEN not in status and "llama" not in status and len(submissions) == 1
        assert bot.sessions == {"chat": "test"} and not local[0]


def test_first_connection_retries_after_server_creates_token(monkeypatch, local):
    from chloe.platform import telegram

    def route(request):
        if request.url.path.endswith("/sessions"):
            return httpx.Response(201, json={"id": "test"})
        assert request.url.path.endswith("/jobs")
        return httpx.Response(200, json=[])

    monkeypatch.delenv("CHLOE_API_TOKEN", raising=False)
    monkeypatch.setattr(telegram, "Client", lambda port: Client(port, transport=httpx.MockTransport(route)))
    bot = TelegramClient(None, 45, None, port=8844)
    assert "Chloe недоступен" in bot.dispatch("/model", 45, "text", None)
    assert not bot.sessions and bot.client is None
    token_file = config.HOME / "platform.token"
    token_file.write_text(TOKEN)
    token_file.chmod(0o600)
    try:
        assert "Нет заданий" in bot.dispatch("/jobs", 45, "text", None)
        assert bot.client.http.base_url.port == 8844
    finally:
        if bot.client:
            bot.client.close()
