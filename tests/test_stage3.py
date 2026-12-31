"""Stage 3 regression and native integration tests."""

import json
import platform
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from chloe import config, llm, memory, models, system, tools, web_reader
from chloe.agent import Agent
from chloe.benchmark import summarize
from chloe.reporting import attempted


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    folder = tmp_path / "работа"
    folder.mkdir()
    monkeypatch.setattr(tools, "WORKDIR", folder)
    return folder


def call(tool, **args):
    return NS(message=NS(content="", tool_calls=[NS(function=NS(name=tool, arguments=args))]))


def answer(text):
    return NS(message=NS(content=text, tool_calls=[]))


def script(monkeypatch, *actions):
    actions = iter(actions)
    seen = []

    def chat(**kwargs):
        seen.append(kwargs)
        msg = next(actions)
        if isinstance(msg, BaseException):
            raise msg
        return msg

    monkeypatch.setattr(llm.ollama, "chat", chat)
    return seen


def test_profile_persists_with_history_and_isolation(workspace, monkeypatch):
    monkeypatch.setattr(config, "HOME", workspace)
    (workspace / "models.json").write_text(
        json.dumps(
            {"fast": {"provider": "ollama", "model": "tiny", "ctx": 6144, "predict": 500, "think": True}}
        )
    )
    seen = script(monkeypatch, answer("Первый ответ"), answer("Второй ответ"))
    agent = Agent()
    session = "switch"
    agent.run("привет", session)
    assert "tiny" in agent.command("/model fast", session)
    assert "Неизвестный" in agent.command("/model missing", session)
    Agent().run("продолжи", session)
    assert seen[1]["model"] == "tiny" and seen[1]["think"]
    assert seen[1]["options"]["num_ctx"] == 6144
    assert seen[1]["options"]["num_predict"] == 1000
    assert any(m["content"] == "Первый ответ" for m in seen[1]["messages"])
    assert memory.model("other-chat") is None


def test_interrupted_batch_is_not_reexecuted(workspace, monkeypatch):
    file = workspace / "a.txt"
    file.write_text("one")
    plan = call("plan_task", steps=[{"tool": "append_file"}, {"tool": "read_file"}])
    append = call("append_file", path="a.txt", content="two")
    script(monkeypatch, plan, append, KeyboardInterrupt())
    session = "recover"
    with pytest.raises(KeyboardInterrupt):
        Agent().run("Сначала допиши two в a.txt, затем прочитай его", session)
    assert file.read_text() == "onetwo"
    number, _, state = memory.tasks(session)[0]
    assert state["pending"] == [{"tool": "read_file"}]
    assert "Нет прерванной" in Agent().command(f"/resume {number}", "other-chat")
    seen = script(monkeypatch, append, call("read_file", path="a.txt"), answer("onetwo"))
    assert "onetwo" in Agent().command("/resume", session)
    assert file.read_text() == "onetwo"
    assert any("Text appended" in m["content"] for m in seen[0]["messages"])
    assert len([m for m in memory.recent(session) if m["role"] == "user"]) == 1
    assert not memory.tasks(session)


def test_crash_during_mutation_is_not_retried(workspace, monkeypatch):
    agent = Agent()

    def interrupted(**kwargs):
        (workspace / "effect.txt").write_text("committed")
        raise KeyboardInterrupt

    monkeypatch.setattr(agent.tools, "write_file", interrupted)
    script(monkeypatch, call("write_file", path="effect.txt", content="foo"))
    with pytest.raises(KeyboardInterrupt):
        agent.run("создай effect.txt", "uncertain")
    assert "Автоповтор заблокирован" in Agent().command("/resume", "uncertain")
    assert (workspace / "effect.txt").read_text() == "committed"
    memory.reset("uncertain")
    assert not memory.tasks("uncertain")


def test_provider_outage_and_resume(workspace, monkeypatch):
    script(monkeypatch, ConnectionError("offline"))
    reply = Agent().run("привет", "outage")
    assert "Ollama недоступен" in reply and "ConnectionError" not in reply
    script(monkeypatch, answer("Привет"))
    assert Agent().command("/resume", "outage") == "Привет"
    assert not memory.tasks("outage")


def test_concurrent_claim_rejected():
    number, _, _ = memory.begin("race", "text")
    try:
        with pytest.raises(ValueError, match="выполняется"):
            memory.begin("race", "", number)
    finally:
        memory.finish(number, "race")


def test_repeated_change_is_blocked_after_resume(workspace, monkeypatch):
    path = workspace / "log.txt"
    path.write_text("a")
    append = call("append_file", path="log.txt", content="b")
    script(monkeypatch, append, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        Agent().run("допиши b в log.txt", "repeated")
    seen = script(monkeypatch, append, answer("В файле ab"))
    Agent().command("/resume", "repeated")
    assert "before interruption" in str(seen[-1]) and path.read_text() == "ab"


def test_function_formats_and_ids():
    fn = NS(name="list_dir", arguments="{}")
    message, hist = llm._response(NS(content=None, function_call=fn), 2, "llama")
    assert message.tool_calls[0].function.arguments == {}
    assert hist["tool_calls"][0]["id"] == message.tool_calls[0].id
    dup = NS(id="same", function=fn)
    message, _ = llm._response(NS(content="", tool_calls=[dup, dup]), 2, "llama")
    assert len({call.id for call in message.tool_calls}) == 2


@pytest.mark.parametrize("ctx,think", [(0, True), ("4096", False), (4096, "off")])
def test_invalid_profiles(ctx, think):
    with pytest.raises(ValueError):
        models.Profile("llama", "test", ctx=ctx, think=think)


@pytest.mark.parametrize("path", [".ENV", ".SsH/id", ".AWS/config", "Library/KEYCHAINS/private"])
def test_private_paths(workspace, path):
    with pytest.raises(PermissionError):
        tools.Tools().write_file(path, "x")


def test_workspace_boundary(workspace):
    token = tools.workspace_only.set(True)
    try:
        with pytest.raises(PermissionError):
            tools.Tools().write_file("../outside.txt", "x")
        assert not (workspace.parent / "outside.txt").exists()
    finally:
        tools.workspace_only.reset(token)


@pytest.fixture
def desktop_chat(workspace, monkeypatch):
    token = tools.workspace_only.set(True)
    try:
        yield Agent(managed=True, allowed_tools={"read_file", "list_dir", "web_search", "fetch_url",
                                                "open_app", "list_apps"})
    finally:
        tools.workspace_only.reset(token)


def test_desktop_refuses_outside_file_before_basename_substitution(desktop_chat, workspace, monkeypatch):
    outside = workspace.parent / "договор.txt"
    outside.write_text("outside")
    (workspace / outside.name).write_text("inside")
    calls = script(monkeypatch)
    result = desktop_chat.run(f"Прочитай файл {outside}", "outside")
    assert "Нет доступа" in result and str(workspace) in result
    assert desktop_chat.exit_code and not calls


def test_desktop_does_not_invent_an_empty_file_after_skipped_read(desktop_chat, monkeypatch):
    seen = script(monkeypatch)
    result = desktop_chat.run("Прочитай файл договор.txt", "skipped")
    assert desktop_chat.exit_code and "не найдены" in result and "пустой" not in result and not seen


def test_desktop_lists_actual_workspace_and_never_guesses(workspace, desktop_chat, monkeypatch):
    seen = script(monkeypatch)
    assert "пуста" in desktop_chat.run("Что в моей папке?", "inventory")
    (workspace / "(empty)").touch()
    assert "(empty)" in desktop_chat.run("Покажи файлы", "inventory")
    (workspace / "записи.txt").write_text("PRIVATE")
    result = desktop_chat.run("что в моей папке", "inventory")
    assert str(workspace) in result and "записи.txt" in result and "PRIVATE" not in result
    assert desktop_chat.trace == [("list_dir", True)]
    monkeypatch.setattr(Path, "iterdir", lambda self: (_ for _ in ()).throw(PermissionError("denied")))
    result = desktop_chat.run("покажи файлы в рабочей папке", "inventory")
    assert desktop_chat.exit_code and "Нет доступа" in result and "пуста" not in result and not seen


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS installed application bundles")
@pytest.mark.parametrize(("request_text", "name"), [
    ("открой safari", "Safari"), ("открой заметки", "Notes"), ("Запусти КАЛЬКУЛЯТОР!", "Calculator"),
    ("Открой Сообщения", "Messages"), ("Open Salesforce", "Salesforce"),
])
def test_desktop_direct_app_needs_no_second_prompt(desktop_chat, workspace, monkeypatch, request_text, name):
    from chloe import apps

    app = workspace / f"{name}.app"
    app.mkdir()
    calls = []
    seen = script(monkeypatch)
    monkeypatch.setattr(apps, "installed", lambda refresh=False: {name: str(app)})
    monkeypatch.setattr(apps, "_launch", calls.append)
    reply = desktop_chat.run(request_text, "explicit-app", lambda q: pytest.fail(q))
    assert name in reply and not desktop_chat.exit_code
    assert calls == [str(app)] and desktop_chat.trace == [("open_app", True)] and not seen


def test_desktop_direct_app_list_is_local_but_model_requests_still_ask(desktop_chat, workspace, monkeypatch):
    from chloe import apps

    app = workspace / "Editor.app"
    app.mkdir()
    seen = script(monkeypatch)
    monkeypatch.setattr(apps, "installed", lambda refresh=False: {"Editor": str(app)})
    monkeypatch.setattr(apps, "_launch", lambda target: pytest.fail(target))
    reply = desktop_chat.run("Покажи установленные приложения", "local-apps", lambda q: pytest.fail(q))
    assert "Editor" in reply and not desktop_chat.exit_code and not seen
    prompts = []
    desktop_chat.tools.confirm = lambda q: prompts.append(q) or False
    assert desktop_chat.tools.open_app(name="Editor", exact=True).startswith("User declined.")
    assert desktop_chat.tools.list_apps().startswith("User declined.")
    assert len(prompts) == 2 and str(app) in prompts[0]


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS installed application bundles")
def test_desktop_partial_name_still_requires_confirmation(desktop_chat, workspace, monkeypatch):
    from chloe import apps

    app = workspace / "Notes.app"
    app.mkdir()
    seen = script(monkeypatch)
    prompts, calls = [], []
    monkeypatch.setattr(apps, "installed", lambda refresh=False: {"Notes": str(app)})
    monkeypatch.setattr(apps, "_launch", calls.append)
    result = desktop_chat.run("открой Not", "notes", lambda q: prompts.append(q) or False)
    assert not calls and desktop_chat.exit_code and "отменено" in result
    result = desktop_chat.run("открой Not", "notes", lambda q: prompts.append(q) or True)
    assert calls == [str(app)] and not desktop_chat.exit_code and "Notes" in result
    assert len(prompts) == 2 and all(str(app) in q for q in prompts) and not seen


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS installed application bundles")
def test_desktop_does_not_silently_launch_an_ambiguous_or_redirected_app(desktop_chat, workspace, monkeypatch):
    from chloe import apps

    script(monkeypatch)
    app = workspace / "Editor.app"
    app.mkdir()
    other = workspace / "Editor Plus.app"
    other.mkdir()
    installed = {"Editor": str(app), "Editor Plus": str(other)}
    monkeypatch.setattr(apps, "installed", lambda refresh=False: installed)
    monkeypatch.setattr(apps, "_launch", lambda target: pytest.fail(target))
    reply = desktop_chat.run("открой Edit", "ambiguous", lambda q: pytest.fail(q))
    assert desktop_chat.exit_code and "Editor Plus" in reply and "Editor" in reply
    link = workspace / "Shortcut.app"
    link.symlink_to(other)
    installed["Shortcut"] = str(link)
    prompts = []
    desktop_chat.run("открой Shortcut", "shortcut", lambda q: prompts.append(q) or False)
    assert desktop_chat.exit_code and len(prompts) == 1 and str(other) in prompts[0]


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS installed application bundles")
def test_desktop_direct_launch_failure_is_not_success(desktop_chat, workspace, monkeypatch):
    from chloe import apps

    app = workspace / "Calendar.app"
    app.mkdir()
    monkeypatch.setattr(apps, "installed", lambda refresh=False: {"Calendar": str(app)})

    def failed(target):
        raise OSError("macOS отклонила запуск приложения.")

    monkeypatch.setattr(apps, "_launch", failed)
    result = desktop_chat.run("Открой календарь", "failed-app")
    assert desktop_chat.exit_code and "macOS отклонила" in result and "Открыто приложение" not in result


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS scoped file reads")
@pytest.mark.parametrize(("folder", "request_text"), [
    ("Downloads", "прочитай файл «мой текст.txt» из Загрузок"),
    ("Desktop", "покажи файл мой текст.txt на рабочем столе"),
    ("Documents", "прочитай ~/Documents/мой текст.txt"),
])
def test_desktop_only_reads_the_approved_path(workspace, desktop_chat, monkeypatch, folder, request_text):
    seen = script(monkeypatch)
    selected = workspace.parent / folder / "мой текст.txt"
    selected.parent.mkdir()
    selected.write_text("outside")
    (workspace / selected.name).write_text("inside")
    prompts = []
    for allow in (False, True, False):
        result = desktop_chat.run(request_text, folder, lambda q: prompts.append(q) or allow)
        assert ("outside" in result) == allow and "inside" not in result
        assert bool(desktop_chat.exit_code) != allow
    assert not seen and len(prompts) == 3 and all(str(selected) in q for q in prompts)
    for action in (desktop_chat.tools.read_file, desktop_chat.tools.list_dir,
                   lambda p: desktop_chat.tools.write_file(p, "new")):
        with pytest.raises(PermissionError):
            action(str(selected))
    assert selected.read_text() == "outside"


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS scoped file reads")
def test_selected_file_rejects_replacement_links_and_secrets(workspace, desktop_chat, monkeypatch):
    script(monkeypatch)
    parent = workspace.parent / "Documents"
    parent.mkdir()
    file = parent / "один.txt"
    file.write_text("original")
    other = parent / "другой.txt"
    other.write_text("replacement")

    def replace(question):
        other.replace(file)
        return True

    result = desktop_chat.run(f"прочитай {file}", "replace", replace)
    assert desktop_chat.exit_code and "изменился" in result and "replacement" not in result
    other.symlink_to(file)
    private = parent / ".env"
    private.write_text("private")
    for path in (other, private, parent / ".." / file.relative_to(parent.parent)):
        result = desktop_chat.run(f"прочитай файл {path}", "blocked", lambda q: pytest.fail(q))
        assert desktop_chat.exit_code and "Нет доступа" in result


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS scoped file reads")
def test_desktop_analysis_reads_user_named_files_only_with_consent(workspace, desktop_chat, monkeypatch):
    seen = script(monkeypatch, answer("Код — RUN-394."))
    selected = workspace.parent / "Downloads" / "заявка.txt"
    selected.parent.mkdir()
    selected.write_text("RUN-394")
    (workspace / selected.name).write_text("WRONG")
    prompts = []
    query = "Прочитай заявку в файле ~/Downloads/заявка.txt и назови код"
    denied = desktop_chat.run(query, "analysis-denied", lambda q: prompts.append(q) or False)
    assert not seen and desktop_chat.exit_code and "отменено" in denied
    result = desktop_chat.run(query, "analysis", lambda q: prompts.append(q) or True)
    assert not desktop_chat.exit_code and "RUN-394" in result
    assert len(prompts) == 2 and all(str(selected) in q for q in prompts)
    assert "WRONG" not in str(seen) and "RUN-394" in str(seen) and not seen[0]["tools"]


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS scoped file reads")
def test_desktop_csv_preview_is_structured(workspace, desktop_chat, monkeypatch):
    seen = script(monkeypatch)
    path = workspace.parent / "Documents" / "товар.csv"
    path.parent.mkdir()
    path.write_text("Название,Цена\nБумага,80\n")
    reply = desktop_chat.run("Прочитай ~/Documents/товар.csv", "csv", lambda q: True)
    assert not seen and json.loads(reply)["rows"] == [["Бумага", "80"]]
    assert not desktop_chat.exit_code


def test_no_search_does_not_claim_to_have_found_sources(workspace, monkeypatch):
    calls = script(monkeypatch)
    agent = Agent(allowed_tools={"read_file"})
    result = agent.run("когда играет барселона", "desktop-disabled-web")
    assert agent.exit_code and "веб-поиск отключён" in result and not calls


def test_desktop_search_retries_static_html_without_approval(desktop_chat, monkeypatch):
    calls = []

    def search(url, timeout):
        calls.append(url)
        if "lite.duckduckgo.com" in url:
            raise OSError("HTTP 403")
        return '<a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.org%2Finfo">Source</a>'

    monkeypatch.setattr(web_reader, "search_html", search)
    monkeypatch.setattr(web_reader, "read", lambda url, timeout: "<p>Высота — 330 метров.</p>")
    script(monkeypatch, call("web_search", query="tower height"),
           call("fetch_url", url="https://example.org/info"), answer("330 метров."))
    result = desktop_chat.run("Какая сейчас высота башни?", "auto-web", pytest.fail)
    assert len(calls) == 2 and "html.duckduckgo.com" in calls[1]
    assert not desktop_chat.exit_code and "330" in result and "https://example.org/info" in result


@pytest.mark.parametrize(("question", "attachment"), [
    ("Когда откроется выставка? Ответь без интернета", ""),
    ("Какая сейчас стоимость доставки?", "Private attachment data"),
])
def test_desktop_offline_request_has_no_web_tools(desktop_chat, monkeypatch, question, attachment):
    from chloe import execution

    monkeypatch.setattr(execution, "references", lambda: attachment)
    seen = script(monkeypatch, answer("Без проверки не знаю."))
    desktop_chat.run(question, "offline", pytest.fail)
    assert not any(t["function"]["name"] in {"web_search", "fetch_url"} for t in seen[0]["tools"] or [])


def test_desktop_unknown_fact_triggers_search_without_permission(desktop_chat, monkeypatch):
    url = "https://example.org/about"
    monkeypatch.setattr(web_reader, "search_html", lambda *a, **kw: f'<a class="result-link" href="{url}">About</a>')
    monkeypatch.setattr(web_reader, "read", lambda *a, **kw: "<p>Основатель музея — Андрей.</p>")
    requests = script(monkeypatch, answer("Не знаю."), call("web_search", query="история музея"),
                      call("fetch_url", url=url), answer("Основатель музея — Андрей."))
    result = desktop_chat.run("Кто основал музей?", "uncertain", pytest.fail)
    assert [s["function"]["name"] for s in requests[0]["tools"]] == ["web_search"]
    assert not desktop_chat.exit_code and "Андрей" in result and url in result


def test_desktop_simple_chat_stays_local(desktop_chat, monkeypatch):
    monkeypatch.setattr(web_reader, "search_html", lambda *a, **kw: pytest.fail("unexpected network"))
    script(monkeypatch, answer("Привет!"))
    assert desktop_chat.run("Привет", "greet", pytest.fail) == "Привет!"


def test_desktop_does_not_visit_invented_results(desktop_chat, monkeypatch):
    monkeypatch.setattr(web_reader, "search_html", lambda *a, **kw: "<p>No results</p>")
    monkeypatch.setattr(web_reader, "read", lambda *a, **kw: pytest.fail("unknown URL"))
    script(monkeypatch, call("web_search", query="выставка"),
           call("fetch_url", url="https://invented.example/"), answer("Не знаю"), answer("Не знаю"))
    desktop_chat.run("Когда откроется выставка?", "failed-search", pytest.fail)
    assert desktop_chat.exit_code


@pytest.mark.parametrize("query", ["~/Documents/report.txt", "password=secret", "a@example.org"])
def test_desktop_blocks_private_search_terms(desktop_chat, monkeypatch, query):
    monkeypatch.setattr(web_reader, "search_html", lambda *a, **kw: pytest.fail("private query"))
    assert desktop_chat.tools.web_search(query).startswith("Error:")


@pytest.mark.parametrize(("question", "page", "wrong", "right"), [
    ("Найди в интернете стоимость доставки", "Доставка стоит 420 рублей.", "Цена 800 рублей.", "Цена 420 рублей."),
    ("Когда открывается музей?", "Открытие 12.02.2090 в 11:30.", "12.02.2090 в 14:30.", "12.02.2090 в 11:30."),
    ("Проверь в браузере девиз", "Девиз «Все дороги ведут домой».",
     "«Мы всегда открыты всему новому»", "«Все дороги ведут домой»"),
    ("Узнай в сети, кто автор", "Автор — Иван.", "Иван. https://invented.example/", "Автор — Иван."),
])
def test_desktop_checks_page_not_search_preview(desktop_chat, monkeypatch, question, page, wrong, right):
    url = "https://example.org/info"
    prompts, calls = [], []

    def read(link, timeout):
        calls.append(link)
        if link == url:
            return f"<html><body><p>{page}</p></body></html>"
        return (f'<html><body><table><tr><td><a class="result-link" href="{url}">Source</a></td></tr>'
                f'<tr><td class="result-snippet">{wrong}</td></tr></table></body></html>')

    monkeypatch.setattr(web_reader, "search_html", read)
    monkeypatch.setattr(web_reader, "read", read)
    script(monkeypatch, call("web_search", query="sample"), call("fetch_url", url=url), answer(wrong), answer(right))
    result = desktop_chat.run(question, "verified", lambda q: prompts.append(q) or True)
    assert not prompts
    assert len(calls) == 2 and calls[1] == url
    assert not desktop_chat.exit_code and right in result and url in result and wrong not in result


def test_desktop_rejects_repeated_unsupported_answer(desktop_chat, monkeypatch):
    url = "https://example.org/info"
    monkeypatch.setattr(web_reader, "read", lambda *a, **kw: "<p>Курс для начинающих стоит 150 рублей.</p>")
    bad = answer("Курс стоит 400 рублей.")
    script(monkeypatch, call("fetch_url", url=url), bad, bad)
    result = desktop_chat.run("Прочитай " + url, "unsupported", lambda q: True)
    assert desktop_chat.exit_code and "подтвердить" in result and "400" not in result


def test_desktop_keeps_verified_dates_and_clocks_together(desktop_chat, monkeypatch):
    url = "https://example.org/program"
    monkeypatch.setattr(web_reader, "read", lambda *a, **kw: """<html><body>
        <script type="application/ld+json">[
          {"name":"Лекция","startDate":"2090-01-02T18:30"},
          {"name":"Мастер-класс","startDate":"2090-01-03T11:00"}
        ]</script></body></html>""")
    wrong = answer("Лекция 02.01.2090 в 11:00.")
    monkeypatch.setattr(web_reader, "search_html", lambda *a, **kw: f'<a class="result-link" href="{url}">Source</a>')
    script(monkeypatch, call("web_search", query="лекция"), call("fetch_url", url=url), wrong, wrong)
    result = desktop_chat.run("Когда лекция?", "program", lambda q: True)
    assert "02.01.2090 — Лекция · 18:30" in result and url in result
    assert "02.01.2090 в 11:00" not in result and not desktop_chat.exit_code


def test_desktop_rejects_a_claim_when_only_a_search_preview_exists(desktop_chat, monkeypatch):
    monkeypatch.setattr(web_reader, "search_html", lambda *a, **kw:
                        '<a class="result-link" href="https://example.org">Цена 400</a>')
    bad = answer("Цена 400 рублей.")
    script(monkeypatch, call("web_search", query="цена"), bad, bad)
    prompts = []
    result = desktop_chat.run("Найди в интернете цену", "preview", lambda q: prompts.append(q) or True)
    assert not prompts and desktop_chat.exit_code and "400" not in result


def test_desktop_private_network_is_not_a_web_source(monkeypatch):
    import socket

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("127.0.0.1", 443))])
    with pytest.raises(PermissionError):
        web_reader._check_destination("https://example.test/secret")
    with pytest.raises(ValueError):
        web_reader._check_destination("file:///private.txt")


def test_isolated_agent_cannot_use_other_tools(workspace, monkeypatch):
    agent = Agent(allowed_tools={"read_file"})
    script(monkeypatch, call("write_file", path="bad.txt", content="x"), answer("Не удалось"))
    agent.run("создай bad.txt", "restrict")
    assert not (workspace / "bad.txt").exists()
    assert agent.trace == [("write_file", False)]


def test_chat_without_tools_does_not_advertise_actions(workspace, monkeypatch):
    agent = Agent(allowed_tools=set())
    seen = script(monkeypatch, answer("Нет доступа к файлам."))
    agent.run("Сначала прочитай файл, затем покажи его", "chat-only")
    assert len(seen) == 1 and not seen[0]["tools"]
    messages = seen[0]["messages"]
    assert "No tools are available" in messages[0]["content"]
    assert not any(name in message["content"] for message in messages for name in (
        "plan_task", "select_tools", "read_file", "write_file"
    ))
    assert not agent.operations


def test_exact_file_identity():
    assert not attempted("a.txt", [("created", "beta.txt")])


def test_no_false_success_in_history(workspace, monkeypatch):
    script(monkeypatch, *[answer("Готово!")] * 3)
    reply = Agent().run("создай a.txt", "no-effect")
    assert "Готово!" not in reply and reply == memory.recent("no-effect")[-1]["content"]


def test_native_file_permissions_and_unicode(workspace):
    api = tools.Tools()
    path = "каталог с пробелом/данные.txt"
    assert api.write_file(path, "ёж\nлампа").startswith("File created")
    assert api.write_file(path, "overwritten").startswith("User declined")
    assert "ёж\nлампа" in api.read_file(path)


def test_resource_detection(monkeypatch):
    monkeypatch.setattr(system.platform, "system", lambda: "Windows")
    monkeypatch.setattr(system.shutil, "which", lambda name: name)
    monkeypatch.setattr(system.subprocess, "check_output", lambda *a, **k: "8192, 2000\n4096, 3200")
    assert system.hardware()["vram_free"] == 3200 * 2**20
    monkeypatch.setattr(system.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(system.platform, "machine", lambda: "arm64")
    assert system.hardware()["shared"]


@pytest.mark.skipif(platform.system() not in {"Darwin", "Windows"}, reason="target OS only")
def test_native_diagnostics():
    data = system.hardware()
    assert data["ram_total"] >= data["ram_free"] > 0
    assert tools.desktop_path().is_absolute()


def test_benchmark_rejects_incomplete_or_false_results():
    rows = [dict(ok=True, calls=[("read_file", True)], false_success=False, group="simple", seconds=1)]
    assert not summarize(rows)["passed"]
    rows.append(dict(rows[0], group="multi"))
    assert summarize(rows)["passed"]
    rows[0]["false_success"] = True
    assert not summarize(rows)["passed"]


def test_system_adapter_permissions_and_shell(workspace):
    api = tools.Tools()
    assert "Команды оболочки требуют подтверждения" in api.system.permissions(workspace)
    assert api.run_shell("echo chloe").startswith("User declined")
    api.confirm = lambda question: True
    result = api.run_shell("echo chloe")
    assert result.startswith("exit=0\n") and "chloe" in result


def test_native_window_discovery_is_read_only():
    from chloe import desktop

    if platform.system() in {"Windows", "Darwin"}:
        assert isinstance(desktop._windows(), list)


def test_native_desktop_permission_check_on_mac(monkeypatch, workspace):
    import sys

    monkeypatch.setattr(system.platform, "system", lambda: "Darwin")
    monkeypatch.setitem(sys.modules, "ApplicationServices", NS(AXIsProcessTrusted=lambda: False))
    monkeypatch.setitem(sys.modules, "Quartz", NS(CGPreflightScreenCaptureAccess=lambda: True))
    result = tools.Tools().system.permissions(workspace)
    assert "Универсальный доступ: нет" in result and "Запись экрана: да" in result


def test_gguf_auto_discovery_and_profile_switch(workspace, monkeypatch):
    monkeypatch.setenv("CHLOE_MODEL_DIR", str(workspace))
    gguf = workspace / "Ornith-1.5-9B.gguf"
    gguf.touch()
    assert models.resolve("Ornith-1.5-9B").gguf == str(gguf)
    assert models.resolve("llama/something-else").gguf is None


def test_gguf_snapshot_preserves_link_name(tmp_path, monkeypatch):
    from chloe import local_server

    blob = tmp_path / "abc123"
    blob.write_bytes(b"GGUF")
    chosen = tmp_path / "snapshot.gguf"
    try:
        chosen.symlink_to(blob)
    except OSError:
        # On Windows without Developer Mode, emulate suffix loss during resolve.
        chosen.write_bytes(blob.read_bytes())
        original = type(chosen).resolve
        monkeypatch.setattr(type(chosen), "resolve",
                            lambda path, **kw: blob if path == chosen else original(path, **kw))
    assert local_server.gguf_path(chosen) == chosen
    with pytest.raises(ValueError, match="GGUF"):
        local_server.gguf_path(blob)
    with pytest.raises(ValueError, match="GGUF"):
        local_server.gguf_path(tmp_path / "missing.gguf")


def test_model_failure_does_not_change_other_sessions(workspace, monkeypatch):
    monkeypatch.setattr(config, "HOME", workspace)
    (workspace / "models.json").write_text("[]")
    assert "Ошибка" in Agent().command("/model nope", "bad-profile")
    assert memory.model("bad-profile") is None


def test_model_switch_cloud_request(monkeypatch):
    requests = []

    def create(**request):
        requests.append(request)
        return NS(choices=[NS(message=NS(content="hi", tool_calls=[]))])

    monkeypatch.setattr(llm, "_client", NS(chat=NS(completions=NS(create=create))))
    monkeypatch.setattr(llm, "_client_key", (config.LLAMA_BASE_URL, "local"))
    llm.chat([], [], {}, models.Profile("llama", "test", think=False))
    assert requests[0]["model"] == "test"
    assert not requests[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"]


def test_resume_detects_a_changed_output(workspace, monkeypatch):
    script(monkeypatch, call("write_file", path="a.txt", content="first"), KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        Agent().run("создай a.txt", "stale")
    (workspace / "a.txt").write_text("someone else")
    assert "изменились" in Agent().command("/resume", "stale")
    assert (workspace / "a.txt").read_text() == "someone else"
    memory.reset("stale")


def test_stale_file_at_finish_is_not_reported_successful(workspace, monkeypatch):
    def chat(**kw):
        if any(m["role"] == "tool" for m in kw["messages"]):
            (workspace / "a.txt").unlink()
            return answer("Готово!")
        return call("write_file", path="a.txt", content="value")

    monkeypatch.setattr(llm.ollama, "chat", chat)
    result = Agent().run("создай a.txt", "stale-finish")
    assert "Не удалось подтвердить" in result and "✅" not in result and "Готово!" not in result


def test_unrelated_read_is_insufficient_for_success(workspace, monkeypatch):
    script(monkeypatch, call("list_dir"), answer("Готово!"), answer("Готово!"))
    result = Agent().run("Создай файл с примером", "unrelated")
    assert "Выполнение не подтверждено" in result and "Готово" not in result


def test_cancelled_confirmation_can_be_asked_again(workspace, monkeypatch):
    file = workspace / "safe.txt"
    file.write_text("a")
    action = call("write_file", path="safe.txt", content="b")
    script(monkeypatch, action, action, answer("Готово"))

    def interrupt(prompt):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Agent().run("перезапиши safe.txt", "interrupted-prompt", interrupt)
    assert file.read_text() == "a"
    asked = []
    Agent().command("/resume", "interrupted-prompt", lambda q: asked.append(q) or True)
    assert len(asked) == 1 and file.read_text() == "b"


def test_identical_shell_is_not_executed_twice(workspace, monkeypatch):
    agent = Agent()
    runs = []
    monkeypatch.setattr(agent.tools, "run_shell", lambda command: runs.append(command) or "exit=0\nok")
    act = call("run_shell", command="example")
    script(monkeypatch, act, act, answer("ok"))
    agent.run("выполни команду example", "once")
    assert runs == ["example"]


def test_workspace_path_escape_via_alias(workspace, monkeypatch):
    real = workspace.parent / "outside.txt"
    real.write_text("unchanged")
    original = Path.resolve
    monkeypatch.setattr(
        Path, "resolve", lambda path, **kw: real if path.name == "link" else original(path, **kw)
    )
    token = tools.workspace_only.set(True)
    try:
        with pytest.raises(PermissionError):
            tools.Tools().append_file("link", "change")
        assert real.read_text() == "unchanged"
    finally:
        tools.workspace_only.reset(token)


def test_discard_is_session_scoped_and_keeps_history():
    number, _, _ = memory.begin("discard", "test request")
    assert not memory.discard("discard", number)
    memory.finish(number, "discard", keep=True)
    assert not memory.discard("other", number)
    assert "история сохранены" in Agent().command(f"/discard {number}", "discard")
    assert not memory.tasks("discard")
    assert memory.recent("discard")[0]["content"] == "test request"


def test_process_exit_leaves_recoverable_task(workspace, monkeypatch):
    import os
    import subprocess
    import sys

    code = """
import os
from chloe import memory
task, _, _ = memory.begin("abrupt", "resume after restart")
memory.checkpoint(task, {"events": [], "revision": 2})
os._exit(0)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        timeout=30,
        env={**os.environ, "CHLOE_HOME": str(memory.HOME), "CHLOE_WORKDIR": str(workspace)},
    )
    assert memory.tasks("abrupt")[0][2]["revision"] == 2
    script(monkeypatch, answer("back"))
    assert Agent().command("/resume", "abrupt") == "back"
    assert not memory.tasks("abrupt")


def test_write_failure_preserves_original(workspace, monkeypatch):
    file = workspace / "file.txt"
    file.write_text("original")
    api = tools.Tools()
    api.confirm = lambda _: True

    def failed_write(staged, value):
        raise OSError("no space")

    monkeypatch.setattr(Path, "write_bytes", failed_write)
    with pytest.raises(OSError, match="no space"):
        api.write_file("file.txt", "partial")
    assert file.read_text() == "original"
    assert list(workspace.iterdir()) == [file]


def test_no_overwrite_race_on_create(workspace):
    file = workspace / "new.txt"
    with pytest.raises(FileExistsError):
        with tools._staged_file(file, False) as temp:
            temp.write_text("new")
            file.write_text("created by another process")
    assert file.read_text() == "created by another process"


def test_no_tool_call_even_if_truncated_arguments_parse():
    fn = NS(name="write_file", arguments='{"path":"t.txt","content":"a"}')
    result, _ = llm._response(NS(tool_calls=[NS(function=fn)], content=""), 0, "llama", True)
    assert "token limit" in result.tool_calls[0].function.error


def test_mismatched_llama_server_keeps_current_model(monkeypatch):
    from contextlib import nullcontext

    client = NS(models=NS(list=lambda: [NS(id="actual")]))
    monkeypatch.setattr(llm, "OpenAI", lambda **kw: nullcontext(client))
    memory.model("wrong-server", "ollama")
    assert "actual" in Agent().command("/model llama/missing", "wrong-server")
    assert memory.model("wrong-server") == "ollama"


def test_switch_provider_with_real_http_history(monkeypatch):
    import http.server
    import threading

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send({"object": "list", "data": [{"id": "chat", "object": "model"}]})

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send(
                {
                    "id": "123",
                    "object": "chat.completion",
                    "model": "chat",
                    "created": 1,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "hello"},
                        }
                    ],
                }
            )

        def send(self, body):
            payload = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setitem(
                config.PROVIDERS["llama"], "base_url", f"http://127.0.0.1:{server.server_port}/v1"
            )
            script(monkeypatch, answer("Маркер-245"))
            agent = Agent()
            agent.run("привет", "provider-http")
            assert "llama/chat" in agent.command("/model llama/chat", "provider-http")
            assert agent.run("hello", "provider-http") == "hello"
            assert "Маркер-245" in str(seen[0]["messages"])
            assert seen[0]["model"] == "chat"
        finally:
            server.shutdown()
            thread.join()


def test_explicit_dependency_repairs_incorrect_plan_before_a_write(workspace, monkeypatch):
    plan = call("plan_task", steps=[{"tool": "append_file"}, {"tool": "append_file"}])
    seen = script(monkeypatch, plan, call("write_file", path="example.txt", content="A"),
                  call("append_file", path="example.txt", content="B"), answer("Готово"))
    agent = Agent()
    agent.run("Создай файл example.txt с текстом A, затем допиши B", "ordered")
    assert [t["function"]["name"] for t in seen[1]["tools"]] == ["write_file"]
    assert (workspace / "example.txt").read_text() == "AB"
    assert all(ok for name, ok in agent.trace)


def test_conditional_tasks_keep_their_constraints():
    from chloe.runtime import ordered_file_actions
    assert ordered_file_actions("Прочитай a.txt, затем если разрешено, создай b.txt") == []
    assert ordered_file_actions("Прочитай a.csv, затем сохрани результат в b.txt") == [
        "read_table", "write_file"
    ]


def test_request_approval_after_an_inspection(workspace, monkeypatch):
    path = workspace / "existing.txt"
    path.write_text("original")
    script(monkeypatch, call("read_file", path=path.name), answer("Нужно разрешение на перезапись файла."),
           call("write_file", path=path.name, content="new"))
    prompts = []
    result = Agent().run("Перезапиши existing.txt. Сначала спроси разрешения.", "ask-after-read",
                         confirm=prompts.append)
    assert len(prompts) == 1 and "отменена" in result
    assert path.read_text() == "original"
