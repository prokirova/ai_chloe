"""fetch_url: TLS context, page decoding, and a 'search -> fetch -> table' flow with a scripted model.

Sample page content is made up for the tests; nothing touches the network.
"""
import ssl
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import chloe.llm as llm
import chloe.tools as tools_module
from chloe.agent import Agent
from chloe.tools import Tools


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
    tools = Tools()
    tools.confirm = lambda q: True
    return NS(tools=tools, workspace=workspace, session=tmp_path.name)


def serve(monkeypatch, body, charset=None):
    asked = []

    def fake_get(url, timeout=15, limit=1_500_000):
        asked.append(url)
        return url, charset, body

    monkeypatch.setattr(tools_module, "_http_get", fake_get)
    return asked


def test_ssl_context_verifies_certificates():
    ctx = tools_module._ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname


def test_fetch_url_goes_through_the_shared_downloader(env, monkeypatch):
    asked = serve(monkeypatch, "<html><h1>Курсы</h1><p>91,0482</p></html>".encode())
    assert "91,0482" in env.tools.fetch_url("https://example.org/")
    assert asked == ["https://example.org/"]


def test_fetch_url_keeps_structured_dates_from_calendar_pages(env, monkeypatch):
    serve(monkeypatch, b"""<html><body>
    <script type="application/ld+json">
        {"@graph":[{"name":"Lecture","startDate":"2026-12-12T18:30:00+03:00"}]}
    </script>
    <p>Opening <time datetime="2026-12-13">Sunday</time> at 6.30pm</p>
    </body></html>""")
    text = env.tools.fetch_url("https://example.org/calendar")
    assert "Lecture | startDate: 2026-12-12T18:30:00+03:00" in text
    assert "Sunday (2026-12-13)" in text
    assert "6.30pm (18:30)" in text
    assert "@graph" not in text


def test_xml_declared_windows_1251_is_decoded(env, monkeypatch):
    xml = '<?xml version="1.0" encoding="windows-1251"?><R><Name>Доллар США</Name></R>'.encode("windows-1251")
    serve(monkeypatch, xml)  # server sent no charset in the header
    assert "Доллар США" in env.tools.fetch_url("https://example.org/data.xml")


def test_meta_charset_is_used_when_header_has_none(env, monkeypatch):
    page = '<html><head><meta charset="windows-1251"></head><body>Привет</body></html>'.encode("windows-1251")
    serve(monkeypatch, page)
    assert "Привет" in env.tools.fetch_url("https://example.org/")


def test_header_charset_wins_and_unknown_charset_does_not_crash():
    assert tools_module._decode("Привет".encode("utf-8"), "utf-8") == "Привет"
    assert tools_module._decode(b'<?xml version="1.0" encoding="no-such-charset"?>ok') .endswith("ok")


def test_search_fetch_table_flow(env, monkeypatch):
    serve(monkeypatch, "<html><body>USD 78,12 EUR 91,05</body></html>".encode())
    steps = iter([
        reply("", [call("fetch_url", url="https://example.org/rates")]),
        reply("", [call("write_table", path="rates.xlsx", columns=["Валюта", "Курс"],
                        rows=[["USD", 78.12], ["EUR", 91.05]])]),
        reply("Таблица готова."),
    ])
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: next(steps)))
    agent = Agent()
    agent.tools = env.tools

    answer = agent.run("возьми курсы с https://example.org/rates и сделай таблицу rates.xlsx", env.session,
                       confirm=lambda q: True)

    from openpyxl import load_workbook
    assert "Таблица готова." in answer
    assert list(load_workbook(env.workspace / "rates.xlsx").active.values)[1:] == [("USD", 78.12), ("EUR", 91.05)]
def test_nested_table_cells_keep_their_rows():
    from chloe.tools import _page_text

    assert _page_text(
        "<html><body><table>"
        "<tr><td><div>A</div></td><td><p>1</p></td><td><div>82,7961</div></td></tr>"
        "<tr><td><div>B</div></td><td><p>1</p></td><td><div>89,8007</div></td></tr>"
        "</table></body></html>"
    ).splitlines() == ["A | 1 | 82,7961", "B | 1 | 89,8007"]


def test_calendar_orders_upcoming_events_and_ignores_placeholders(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime(2026, 12, 12, 17, tzinfo=ZoneInfo("Europe/Moscow"))
    monkeypatch.setattr(tools_module, "local_now", lambda: now)
    page = tools_module._page_text("""<html><body>
        <script type="application/ld+json">[
          {"name":"Past","startDate":"2026-11-01"},
          {"name":"Seminar","startDate":"2026-12-15"},
          {"name":"Lecture","startDate":"2026-12-12"},
          {"name":"Cancelled","startDate":"2026-12-13","eventStatus":"EventCancelled"}
        ]</script>
        <div data-start="1797096600000">18:30</div>
        <div data-start="1797364800000">TBD</div>
    </body></html>""")
    assert page.index("Lecture") < page.index("Seminar") < page.index("Past")
    assert "20:30 Europe/Moscow" in page
    assert "23:00" not in page and "Cancelled" not in page


@pytest.mark.parametrize("timeout", [True, False])
def test_interrupted_download_is_not_retrieved_evidence_and_can_be_retried(env, monkeypatch, timeout):
    from urllib.error import URLError

    def unavailable(*args, **kwargs):
        if timeout:
            raise TimeoutError("simulated timeout")
        raise URLError("offline")

    monkeypatch.setattr(tools_module, "_http_get", unavailable)
    url = "https://example.org/manual"
    model = iter([reply(calls=[call("fetch_url", url=url)])] + [reply("Страница недоступна.")] * 8)
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kwargs: next(model)))
    agent = Agent(allowed_tools={"fetch_url"})
    result = agent.run(f"Прочитай {url} и назови код документа.", env.session)
    assert ("fetch_url", False) in agent.trace
    assert "недоступ" in result.lower() or agent.exit_code
    assert "✅" not in result
    serve(monkeypatch, b"<html><body>Reference AB-771</body></html>")
    assert "AB-771" in agent.tools.fetch_url(url)


def test_closed_tab_restarts_a_private_context_and_shutdown_is_idempotent(env, monkeypatch):
    from playwright import sync_api

    closed = []
    browser = env.tools.browser
    browser.page = NS(is_closed=lambda: True)
    browser.pw = NS(stop=lambda: closed.append("old driver"))
    browser.ctx = NS(close=lambda: closed.append("old context"))
    page = NS(is_closed=lambda: False)
    context = NS(close=lambda: closed.append("context"), pages=[page], route=lambda *args: None)
    engine = NS(launch_persistent_context=lambda *args, **kwargs: context)
    driver = NS(stop=lambda: closed.append("driver"), chromium=engine)
    monkeypatch.setattr(sync_api, "sync_playwright", lambda: NS(start=lambda: driver))
    browser._ensure()
    browser._ensure()
    assert browser.page is page and closed == ["old context", "old driver"]
    browser.close()
    browser.close()
    assert closed == ["old context", "old driver", "context", "driver"]
    assert browser.page is browser.ctx is browser.pw is None


def test_long_document_preserves_short_highlighted_code_and_indent(env, monkeypatch):
    sample = (
        '<pre><code><span>@</span><span>api</span><span>.</span><span>post</span>'
        '<span>(</span><span>&quot;/&quot;</span><span>)</span>\n'
        '<span>def</span> submit():\n    <span>return</span> 1 &lt; 2\n</code></pre>'
    )
    text = "<html><body><main>" + sample + "".join(
        f"<p>Long detailed paragraph of documentation {i}.</p>" for i in range(260)
    ) + "</main></body></html>"
    serve(monkeypatch, text.encode())
    page = env.tools.fetch_url("https://example.org/doc")
    assert '@api.post("/")\ndef submit():\n    return 1 < 2' in page
    assert len(page) <= 6500


def test_repeated_code_lines_are_preserved_without_navigation():
    doc = "<html><body><nav>ignore</nav><pre><code>x += 1\nx += 1\nprint(x)</code></pre></body></html>"
    assert "x += 1\nx += 1\nprint(x)" in tools_module._page_text(doc)
    assert "ignore" not in tools_module._page_text(doc)


def test_matching_short_code_identifiers_reach_model_and_source_link_is_clickable(env, monkeypatch):
    site = "https://example.org/ops/"
    serve(monkeypatch, b'<html><body><pre><code>@router.put("/")\ndef create(): pass</code></pre></body></html>')
    seen = []
    responses = iter([reply(calls=[call("fetch_url", url=site)]), reply(f'@router.put("/")\n\nИсточник \x60{site}\x60')])

    def respond(**kwargs):
        seen.append(kwargs["messages"].copy())
        return next(responses)

    monkeypatch.setattr(llm, "ollama", NS(chat=respond))
    runner = Agent(allowed_tools={"fetch_url"})
    answer = runner.run(f"Проверь страницу {site} и назови декоратор метода PUT.", env.session)
    result = next(msg["content"] for msg in seen[-1] if msg["role"] == "tool")
    assert "Matching lines" in result and "@router.put" in result
    assert f"<{site}>" in answer and "@router.put" in answer
