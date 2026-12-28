"""Source-only mode: no source -> no answer; quotes must really come from the retrieved text."""
import http.server
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import chloe.llm as llm
import chloe.tools as tools_module
from chloe import config
from chloe.agent import Agent, GROUND_NUDGE, NOT_VERIFIED
from chloe.grounding import is_source_only, unverified_quotes, usable_evidence

DOC = (
    "asyncio — Asynchronous I/O. asyncio is a library to write concurrent code using the async/await syntax. "
    "asyncio is used as a foundation for multiple Python asynchronous frameworks that provide high-performance "
    "network and web-servers, database connection libraries, distributed task queues, etc. "
) * 2  # > 300 chars


# ---------------------------------------------------------------- unit tests

@pytest.mark.parametrize("text", [
    "Что такое asyncio? Используй только официальную документацию, не отвечай из памяти.",
    "Ответь только из документации",
    "Если текст статьи не получен, так и скажи",
    "Используй только эту страницу: https://docs.python.org/3/library/asyncio.html",
    "Возьми только информацию с этой страницы",
    "Не используй свои знания",
    "Не отвечай по памяти",
    "Use only the page, do not use your own knowledge",
    "Don't answer from memory",
    "ТОЛЬКО ИЗВЛЕЧЁННЫЙ ТЕКСТ, пожалуйста",  # capitals and ё
])
def test_source_only_is_detected(text):
    assert is_source_only(text)


@pytest.mark.parametrize("text", [
    "Что такое asyncio?",
    "Объясни своими словами, как работает event loop",
    "Создай файл notes.md",
    "Найди в интернете версию Python",
    "",
])
def test_ordinary_requests_are_not_source_only(text):
    assert not is_source_only(text)


def test_usable_evidence_filters_errors_and_stubs():
    assert usable_evidence([DOC]) == [DOC.strip()]
    assert usable_evidence(["Error: timed out"]) == []
    assert usable_evidence(["short"]) == []
    assert usable_evidence(["SEARCH FAILED (auto: timeout) " + "x" * 400]) == []
    assert usable_evidence(["Opened: x\nTitle: y\n\nPAGE CONTENT:\nCould not read page content: boom " + "x" * 400]) == []
    assert usable_evidence(["ERROR: Page opened, but article text was not extracted."]) == []


def test_real_quote_passes_even_with_different_case_and_spacing():
    answer = 'Документация говорит: «ASYNCIO is a   library to write\nconcurrent code using the async/await syntax».'
    assert unverified_quotes(answer, [DOC]) == []


def test_invented_quote_is_caught():
    answer = 'В документации написано: "asyncio is a library to write turbo-charged code".'
    assert unverified_quotes(answer, [DOC]) == ["asyncio is a library to write turbo-charged code"]


def test_short_quoted_terms_are_ignored():
    assert unverified_quotes('Модуль называется "asyncio" и «loop».', [DOC]) == []


# ---------------------------------------------------------------- agent scenarios

def call(name, **args):
    return NS(function=NS(name=name, arguments=args))


def reply(content="", calls=None):
    return NS(message=NS(content=content, tool_calls=calls))


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", workspace)
    agent = Agent()
    agent.tools.fetch_url = lambda url=None, **kw: DOC
    return NS(agent=agent, session=tmp_path.name, monkeypatch=monkeypatch, history=[])


def script(env, *replies):
    it = iter(replies)

    def fake_chat(**kwargs):
        env.history.append(list(kwargs["messages"]))
        env.options = kwargs["options"]
        return next(it)

    env.monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))


ASK = "Что такое asyncio? Только официальную документацию, не отвечай из памяти."


def test_answering_without_a_source_is_blocked_then_corrected(env):
    script(
        env,
        reply("asyncio — это библиотека для асинхронности."),                      # from memory: not allowed
        reply("", [call("fetch_url", url="https://docs.python.org/3/library/asyncio.html")]),
        reply('Определение: «asyncio is a library to write concurrent code using the async/await syntax».'),
    )

    answer = env.agent.run(ASK, env.session)

    assert "asyncio is a library to write concurrent code" in answer
    assert "⚠️" not in answer
    assert any(isinstance(m, dict) and m.get("content") == GROUND_NUDGE for m in env.history[1])


def test_model_that_never_fetches_gets_a_refusal_not_a_guess(env):
    script(env, reply("Из памяти: это библиотека."), reply("Из памяти: это библиотека."), reply("Из памяти: это библиотека."))

    answer = env.agent.run(ASK, env.session)

    assert answer == NOT_VERIFIED
    assert "библиотека" not in answer


def test_failed_page_has_one_retry_and_does_not_block_another_source(env):
    primary = "https://docs.python.org/3/library/asyncio.html"
    other = "https://docs.python.org/3/library/asyncio-task.html"
    attempts = []

    def fetch(url, **kw):
        attempts.append(url)
        if url.startswith(primary):
            raise OSError("test connection failed")
        return DOC

    env.agent.tools.fetch_url = fetch
    env.agent.tools.browser_open = lambda url: "Error: no browser available"
    answer = "asyncio is a library to write concurrent code."
    script(
        env,
        reply("", [call("fetch_url", url=primary)]),
        reply("", [call("fetch_url", url=primary + "#section")]),
        reply("", [call("fetch_url", url=primary + "#other")]),
        reply("", [call("fetch_url", url=other)]),
        reply(answer),
    )
    assert answer in env.agent.run(ASK, env.session)
    assert attempts == [primary, primary + "#section", other]
    assert any("failed twice" in str(m.get("content")) for m in env.history[-1] if isinstance(m, dict))

    # A new user request is independent and can use the recovered source.
    env.agent.tools.fetch_url = lambda url, **kw: attempts.append(url) or DOC
    script(env, reply("", [call("fetch_url", url=primary)]), reply(answer))
    assert answer in env.agent.run(ASK, env.session)
    assert attempts[-1] == primary


def test_failed_fetch_means_no_factual_answer(env):
    env.agent.tools.fetch_url = lambda url=None, **kw: "Error: timed out"
    env.agent.tools.browser_open = lambda url: "Error: browser unavailable"
    script(
        env,
        reply("", [call("fetch_url", url="https://docs.python.org/")]),
        reply("Но я всё равно знаю: asyncio это библиотека."),
        reply("Но я всё равно знаю: asyncio это библиотека."),
        reply("Но я всё равно знаю: asyncio это библиотека."),
    )

    assert env.agent.run(ASK, env.session) == NOT_VERIFIED


def test_invented_quote_is_sent_back_for_correction(env):
    script(
        env,
        reply("", [call("fetch_url", url="https://docs.python.org/3/library/asyncio.html")]),
        reply('В документации: «asyncio is a library for turbo-charged magic code».'),   # invented
        reply('В документации: «asyncio is a library to write concurrent code using the async/await syntax».'),
    )

    answer = env.agent.run(ASK, env.session)

    assert "turbo" not in answer
    assert "⚠️" not in answer
    assert "concurrent code" in answer


def test_quote_that_stays_invented_gets_a_visible_warning(env):
    lie = 'В документации: «asyncio is a library for turbo-charged magic code».'
    script(env, reply("", [call("fetch_url", url="https://x.org")]), reply(lie), reply(lie))

    answer = env.agent.run(ASK, env.session)

    assert "Не найдено дословно в источнике" in answer


def test_normal_requests_are_not_affected(env):
    script(env, reply("Привет! Чем помочь?"))

    assert env.agent.run("привет", env.session) == "Привет! Чем помочь?"


def test_long_tool_output_is_clipped_for_the_model_but_kept_for_checking(env):
    env.agent.tools.fetch_url = lambda url=None, **kw: DOC * 200   # far longer than MAX_TOOL_CHARS
    script(
        env,
        reply("", [call("fetch_url", url="https://x.org")]),
        reply('Определение: «asyncio is a library to write concurrent code using the async/await syntax».'),
    )

    answer = env.agent.run(ASK, env.session)

    tool_msg = [m for m in env.history[-1] if isinstance(m, dict) and m.get("role") == "tool"][-1]["content"]
    assert len(tool_msg) < config.MAX_TOOL_CHARS + 100
    assert "[...truncated" in tool_msg
    assert "⚠️" not in answer


def test_model_options_come_from_config(env):
    script(env, reply("ok"))

    env.agent.run("привет", env.session)

    assert env.options["num_ctx"] == config.NUM_CTX
    assert env.options["num_predict"] == config.NUM_PREDICT


# ---------------------------------------------------------------- markdown URL end to end

class _Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = ("<html><body><p>" + DOC + "</p></body></html>").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_markdown_url_from_the_model_is_fetched_for_real(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    server = http.server.HTTPServer(("127.0.0.1", 0), _Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        agent = Agent()           # real fetch_url this time
        it = iter([
            reply("", [call("fetch_url", url=f"[{url}]({url})")]),
            reply('Определение: «asyncio is a library to write concurrent code using the async/await syntax».'),
        ])
        monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: next(it)))

        answer = agent.run(ASK, tmp_path.name)
    finally:
        server.shutdown()

    assert "concurrent code" in answer and "⚠️" not in answer
    assert answer != NOT_VERIFIED
