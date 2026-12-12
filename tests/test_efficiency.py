"""Fewer wasted steps, same answer quality: page cleaning, numbers in XLSX, duplicate calls, a reserved last step.

Pages and values below are made-up samples; nothing touches the network.
"""
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import dave.agent as agent_mod
import dave.llm as llm
import dave.tools as tools_module
from dave.agent import FINAL_STEP, RUSSIAN_MONTHS, Agent
from dave.tools import Tools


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
    agent.tools.confirm = lambda q: True
    return NS(agent=agent, tools=agent.tools, workspace=workspace, session=tmp_path.name)


def serve(monkeypatch, body):
    asked = []

    def fake_get(url, timeout=15, limit=1_500_000):
        asked.append(url)
        return url, "utf-8", body

    monkeypatch.setattr(tools_module, "_http_get", fake_get)
    return asked


# a data page: a long menu made of <div>s comes BEFORE the table, like on many official sites
LETTERS = "абвгдежзик"
MENU = "".join(f"<div><a href='/p{a}{b}{c}'>Пункт {a}{b}{c}</a></div>" for a in LETTERS for b in LETTERS for c in LETTERS)
PAGE = f"""<html><head><title>Курсы</title></head><body>
<div class="menu">{MENU}</div>
<h1>Официальные курсы валют</h1>
<table><tr><th>Код</th><th>Валюта</th><th>Курс</th></tr>
<tr><td>USD</td><td>Доллар США</td><td>83,79</td></tr>
<tr><td>EUR</td><td>Евро</td><td>91,04</td></tr></table>
<p>Курсы установлены Банком России на 09.12.2026 и действуют до следующего рабочего дня.</p>
</body></html>"""


def test_data_table_survives_a_long_menu(env, monkeypatch):
    serve(monkeypatch, PAGE.encode())
    out = env.tools.fetch_url("https://example.org/rates")
    assert "USD | Доллар США | 83,79" in out and "EUR | Евро | 91,04" in out
    assert "## Официальные курсы валют" in out
    body = out.split("LINKS ON THIS PAGE")[0]
    assert "Пункт" not in body and len(body) < 1500          # the 10 000-character menu is gone, the data stays


def test_short_page_keeps_all_its_text(env, monkeypatch):
    serve(monkeypatch, "<html><body><h1>Заголовок</h1><p>Да</p><p>Привет</p></body></html>".encode())
    out = env.tools.fetch_url("https://example.org/")
    assert "Да" in out and "Привет" in out


def test_embedded_markup_in_attributes_does_not_leak_into_results(env, monkeypatch):
    page = """<html><body><div data-meta='{"html":"<ref>hidden citation</ref>"}'>
        <p>Visible description</p></div></body></html>"""
    serve(monkeypatch, page.encode())
    assert env.tools.fetch_url("https://example.org/") == "Visible description"


def test_xml_and_json_are_returned_as_text(env, monkeypatch):
    serve(monkeypatch, b'<?xml version="1.0"?><R><V><Code>USD</Code><Value>83,79</Value></V></R>')
    assert "USD" in env.tools.fetch_url("https://example.org/d.xml") and "83,79" in env.tools.fetch_url("https://example.org/d.xml")


def test_numbers_written_as_text_become_numbers_in_xlsx(env):
    result = env.tools.write_table("r.xlsx", ["Дата", "Код", "Курс", "Объём", "Индекс"],
                                   [["09.12.2026", "USD", "83.79", "1 234,5", "007"]])
    assert result.startswith("Table created")
    from openpyxl import load_workbook
    row = list(load_workbook(env.workspace / "r.xlsx").active.values)[1]
    assert row == ("09.12.2026", "USD", 83.79, 1234.5, "007")


def test_identical_read_calls_run_only_once(env, monkeypatch):
    asked = serve(monkeypatch, b"<html><body>83,79 rubles per dollar today</body></html>")
    steps = iter([
        reply("", [call("fetch_url", url="https://example.org/a")]),
        reply("", [call("fetch_url", url="https://example.org/a")]),
        reply("Готово."),
    ])
    seen = []
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: (seen.append(kw["messages"]), next(steps))[1]))
    env.agent.run("прочитай страницу", env.session, confirm=lambda q: True)
    assert asked == ["https://example.org/a"]
    assert any("Skipped: you already called fetch_url" in str(m) for m in seen[-1])


def test_current_lookup_rejects_values_missing_from_search_results(env, monkeypatch):
    monkeypatch.setattr(env.tools, "web_search", lambda query: "Официальные данные\nhttps://example.org/")
    monkeypatch.setattr(env.tools, "fetch_url", lambda url: "Error: HTTPError: HTTP Error 404: Not Found")
    monkeypatch.setattr(env.tools, "browser_open", lambda url: pytest.fail("404 should not open a browser"))
    steps = iter([
        reply("", [call("web_search", query="курс сегодня")]),
        reply("", [call("fetch_url", url="https://example.org/")]),
        reply("Сегодня курс 83,2502 рубля."),
    ])
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: next(steps)))
    result = env.agent.run("посмотри курс евро и доллара на сегодня", env.session)
    assert "Не удалось подтвердить" in result
    assert "83,2502" not in result


def test_current_lookup_reserves_fourth_call_for_answer(env, monkeypatch):
    monkeypatch.setattr(env.tools, "fetch_url", lambda url: "Today: 12.34 mm of rain.")
    requests = []

    def fake_chat(**request):
        requests.append(request)
        if len(requests) <= 3:
            return reply("", [call("fetch_url", url=f"https://example.org/{len(requests)}")])
        return reply("Today: 12.34 mm of rain.")

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    result = env.agent.run("Look up rainfall today in Edinburgh", env.session)
    assert result == "Today: 12.34 mm of rain."
    assert len(requests) == 4
    assert {tool["function"]["name"] for tool in requests[0]["tools"]} == {"web_search", "fetch_url"}
    assert not requests[-1].get("tools")


def test_current_lookup_excludes_values_effective_tomorrow(env, monkeypatch):
    tomorrow = date.today() + timedelta(days=1)
    monkeypatch.setattr(
        env.tools, "fetch_url",
        lambda url: f"Центральный банк установил с\n{tomorrow:%d.%m.%Y}\nCNY | 12,3324",
    )
    steps = iter([
        reply("", [call("fetch_url", url="https://example.org/")]),
        reply("Сегодня курс 12,3324 рубля."),
    ])
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: next(steps)))
    result = env.agent.run("найди курс юаня сегодня", env.session)
    assert "Не удалось подтвердить" in result
    assert "12,3324" not in result


def test_current_lookup_keeps_old_chat_out_and_rejects_wrong_today(env, monkeypatch):
    today = date.today()
    old = today - timedelta(days=2)
    old_text = f"{old.day} {RUSSIAN_MONTHS[old.month - 1]} {old.year}"
    agent_mod.memory.add(env.session, "assistant", f"Сегодня, {old_text}, курс — 83,25 рубля.")
    monkeypatch.setattr(
        env.tools, "fetch_url", lambda url: f"Банк установил с {today:%d.%m.%Y}\nUSD | 82,7961"
    )
    steps = iter([
        reply("", [call("fetch_url", url="https://example.org/")]),
        reply(f"Сегодня, {old_text}, курс — 82,7961 рубля."),
    ])

    def fake_chat(**request):
        assert not any("83,25" in message["content"] for message in request["messages"])
        return next(steps)

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    result = env.agent.run("Посмотри курс доллара на сегодня", env.session)
    assert "Не удалось подтвердить" in result
    assert old_text not in result


@pytest.mark.parametrize("question, page, answer, accepted", [
    (
        "Когда откроется выставка?",
        "Exhibition opening: December 12, 2026 at 18:30.",
        "Выставка откроется завтра, **12 декабря 2026**, в 18:30.",
        True,
    ),
    (
        "Во сколько начнётся лекция?",
        "Лекция: 12.12.2026, 19:00.",
        "Лекция начнётся завтра, **15 декабря 2026**, в 19:00.",
        False,
    ),
    (
        "Когда выходят обновления?",
        "Next release: December 12, 2026.",
        "Следующий выпуск запланирован на 15 декабря 2026.",
        False,
    ),
    (
        "Когда откроется аудитория?",
        "Opening: Saturday, 12 December (6.30pm (18:30)).",
        "Аудитория откроется 12 декабря в 18:30.",
        True,
    ),
])
def test_general_date_lookup_uses_sources_and_local_calendar(env, monkeypatch, question, page, answer, accepted):
    monkeypatch.setattr(agent_mod, "local_now", lambda: NS(date=lambda: date(2026, 12, 11)))
    monkeypatch.setattr(env.tools, "web_search", lambda query: "Listing\nhttps://example.org/calendar\nDec 15, 2026")
    monkeypatch.setattr(env.tools, "fetch_url", lambda url, **kw: page)
    requests = []
    responses = [
        reply("", [call("web_search", query=question)]),
        reply(answer),
    ]
    if not accepted:
        responses.append(reply(answer))
    steps = iter(responses)

    def fake_chat(**request):
        requests.append(request)
        return next(steps)

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    result = env.agent.run(question, env.session)

    assert len(requests) == (2 if accepted else 3)
    assert {tool["function"]["name"] for tool in requests[0]["tools"]} == {"web_search", "fetch_url"}
    assert "Tomorrow is 2026-12-12" in requests[0]["messages"][0]["content"]
    assert any(page in message["content"] for message in requests[1]["messages"])
    if not accepted:
        assert requests[-1]["tools"] is None
    assert (result == answer) if accepted else result.startswith("Не удалось подтвердить")

def test_current_lookup_rejects_old_rate_article(env, monkeypatch):
    old = date.today() - timedelta(days=2)
    old_text = f"{old.day} {RUSSIAN_MONTHS[old.month - 1]} {old.year}"
    monkeypatch.setattr(
        env.tools, "fetch_url", lambda url: f"Курсы будут действовать {old_text}. USD | 83,25"
    )
    steps = iter([
        reply("", [call("fetch_url", url="https://example.org/")]),
        reply("Сегодня курс 83,25 рубля."),
    ])
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **request: next(steps)))
    result = env.agent.run("Посмотри курс доллара на сегодня", env.session)
    assert "Не удалось подтвердить" in result
    assert "83,25" not in result


def test_current_lookup_pins_known_source_to_requested_day(env, monkeypatch):
    today = date.today().strftime("%d.%m.%Y")
    requested_urls = []

    def fetch(url):
        requested_urls.append(url)
        return f"Банк России установил с {today}\nCNY | 12,3507"

    monkeypatch.setattr(env.tools, "fetch_url", fetch)
    steps = iter([
        reply("", [call("fetch_url", url="https://cbr.ru/currency_base/daily/")]),
        reply("Официальный курс — 12,3507 рубля."),
    ])
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: next(steps)))
    result = env.agent.run("найди курс юаня сегодня", env.session)
    assert "12,3507" in result
    assert requested_urls == [
        f"https://www.cbr.ru/currency_base/daily/?UniDbQuery.Posted=True&UniDbQuery.To={today}"
    ]


@pytest.mark.parametrize("fetch_result", ["Error: HTTP 403 Forbidden", ""])
def test_page_read_falls_back_to_browser_in_one_model_step(env, monkeypatch, fetch_result):
    url = "https://example.org/rates"
    monkeypatch.setattr(env.tools, "fetch_url", lambda url: fetch_result)
    opened = []

    def browser_open(url):
        opened.append(url)
        return f"Opened: {url}\n\nPAGE CONTENT:\nUSD | 83,79\nEUR | 91,04"

    monkeypatch.setattr(env.tools, "browser_open", browser_open)
    requests = []

    def fake_chat(**request):
        requests.append(request)
        if len(requests) == 1:
            return reply("", [call("fetch_url", url=f"[курсы]({url})")])
        assert any("USD | 83,79" in message["content"] for message in request["messages"])
        return reply(f"USD — 83,79 руб., EUR — 91,04 руб. Источник: {url}")

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    answer = env.agent.run(f"Назови курсы с {url}", env.session)
    assert opened == [url]
    assert len(requests) == 2
    assert "83,79" in answer and "91,04" in answer


def test_page_read_keeps_requested_term_when_context_is_short(env, monkeypatch):
    url = "https://example.org/manual"
    page = "Introduction\n" * 300 + "widget converts text into a list.\n" + "Appendix\n" * 200
    monkeypatch.setattr(agent_mod, "MAX_TOOL_CHARS", 400)
    monkeypatch.setattr(env.tools, "fetch_url", lambda url: page)

    def fake_chat(**request):
        if request["tools"]:
            return reply("", [call("fetch_url", url=url)])
        evidence = next(m["content"] for m in request["messages"] if m["role"] == "tool")
        assert "widget converts text into a list." in evidence
        return reply("Преобразует текст в список.")

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    assert "список" in env.agent.run(f"Прочитай {url} и объясни Widget.", env.session)


def test_page_read_respects_request_without_browser(env, monkeypatch):
    monkeypatch.setattr(env.tools, "fetch_url", lambda url: "Error: HTTP 403 Forbidden")
    monkeypatch.setattr(env.tools, "browser_open", lambda url: pytest.fail("Unexpected browser call"))
    steps = iter([
        reply("", [call("fetch_url", url="https://example.org/rates")]),
        reply("Курсы получить не удалось, сайт вернул HTTP 403."),
    ])
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kwargs: next(steps)))
    assert "HTTP 403" in env.agent.run("Назови курсы без браузера", env.session)


def test_web_read_only_blocks_unadvertised_write(env, monkeypatch):
    url = "https://example.org/rates"
    serve(monkeypatch, PAGE.encode())
    steps = iter([
        reply("", [call("fetch_url", url=url)]),
        reply("", [call("write_file", path="rates.txt", content="unrequested")]),
        reply("USD — 83,79, EUR — 91,04"),
    ])

    def fake_chat(**request):
        if request["tools"]:
            names = {schema["function"]["name"] for schema in request["tools"]}
            assert "fetch_url" in names
            assert names.isdisjoint({"write_file", "write_cell", "run_shell"})
        else:
            assert FINAL_STEP in str(request["messages"])
        return next(steps)

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    assert "83,79" in env.agent.run(f"Назови курсы с {url}", env.session, confirm=lambda q: True)
    assert not (env.workspace / "rates.txt").exists()


def test_web_read_and_save_keeps_file_tools(env, monkeypatch):
    url = "https://example.org/rates"
    serve(monkeypatch, PAGE.encode())
    steps = iter([
        reply("", [call("fetch_url", url=url)]),
        reply("", [call("write_table", path="rates.xlsx", columns=["USD"], rows=[[83.79]])]),
        reply("Готово."),
    ])

    def fake_chat(**request):
        assert "write_table" in {schema["function"]["name"] for schema in request["tools"]}
        return next(steps)

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    env.agent.run(f"Назови курсы с {url} и сохрани в rates.xlsx", env.session, confirm=lambda q: True)
    assert (env.workspace / "rates.xlsx").is_file()


def test_last_step_is_kept_for_the_answer(env, monkeypatch):
    serve(monkeypatch, b"<html><body>83,79 rubles</body></html>")
    monkeypatch.setattr(agent_mod, "MAX_STEPS", 3)
    steps = iter([
        reply("", [call("fetch_url", url="https://example.org/1")]),
        reply("", [call("fetch_url", url="https://example.org/2")]),
        reply("Доллар: 83,79 руб. (источник: example.org)."),
    ])
    tools_seen = []

    def fake_chat(**kw):
        tools_seen.append((kw.get("tools"), kw["messages"]))
        return next(steps)

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    answer = env.agent.run("найди курс доллара", env.session, confirm=lambda q: True)

    assert "83,79" in answer and "лимит" not in answer
    assert tools_seen[0][0] and tools_seen[1][0]            # tools offered while working
    assert tools_seen[2][0] is None                          # none on the last step
    assert FINAL_STEP in str(tools_seen[2][1])


def test_final_step_not_used_before_any_tool_call(env, monkeypatch):
    monkeypatch.setattr(agent_mod, "MAX_STEPS", 3)
    seen = []

    def fake_chat(**kw):
        seen.append(kw.get("tools"))
        return reply("Привет!")

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    assert env.agent.run("привет", env.session) == "Привет!"
    assert seen[0]  # a plain chat still gets its tools on the first step


def test_invalid_relative_day_falls_back_to_retrieved_schedule(env, monkeypatch):
    monkeypatch.setattr(agent_mod, "local_now", lambda: NS(date=lambda: date(2026, 12, 12)))
    url = "https://example.org/schedule"
    monkeypatch.setattr(env.tools, "web_search", lambda query: "Schedule\n" + url)
    monkeypatch.setattr(env.tools, "fetch_url", lambda **kw:
                        "Structured dates from the page:\nLecture | startDate: 2026-12-12")
    wrong = reply("Завтра, 12 декабря 2026, в 15:30")
    steps = iter([reply("", [call("web_search", query="Lecture")]), wrong, wrong])
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: next(steps)))
    result = env.agent.run("Когда лекция?", env.session)
    assert "Lecture" in result and "12.12.2026" in result and url in result
    assert "Завтра" not in result and "15:30" not in result


def test_smaller_server_window_retries_inference_without_repeating_write(env, monkeypatch):
    monkeypatch.setattr(agent_mod, "NUM_CTX", 32768)
    attempts = []

    def chat(**kw):
        attempts.append(kw["options"]["num_ctx"])
        if len(attempts) == 1:
            return reply("", [call("append_file", path="test.txt", content="once")])
        if len(attempts) == 2:
            raise ValueError("request exceeds the available context size (16384 tokens)")
        return reply("Готово")

    (env.workspace / "test.txt").write_text("")
    monkeypatch.setattr(llm, "ollama", NS(chat=chat))
    env.agent.run("Допиши once в test.txt", env.session)
    assert attempts == [32768, 32768, 16384]
    assert (env.workspace / "test.txt").read_text() == "once"
