"""Agent loop tests with a scripted fake model (no Ollama needed)."""
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import dave.agent as agent_mod
import dave.llm as llm
import dave.tools as tools_module
from dave.agent import NUDGE, SYSTEM, Agent
from dave import apps, memory
from dave.context import estimate
from dave.tools import SCHEMAS, Tools


def call(tool_name, **args):
    return NS(function=NS(name=tool_name, arguments=args))


def reply(content="", calls=None):
    return NS(message=NS(content=content, tool_calls=calls))


@pytest.mark.parametrize("name", ["chrome", "\ufffdchrome", "\udcffchrome"])
def test_quick_open_chooses_google_chrome(env, monkeypatch, name):
    installed = {"Home": "/apps/Home.app", "Google Chrome": "/apps/Google Chrome.app",
                 "Chrome for Testing": "/apps/Chrome for Testing.app"}
    monkeypatch.setattr(apps, "installed", lambda refresh=False: installed)
    launched = []
    monkeypatch.setattr(apps, "_launch", launched.append)

    answer = env.agent.run(f"открой {name}", env.session)

    assert launched == [installed["Google Chrome"]]
    assert answer == "• chrome: Opened app: Google Chrome."


def test_open_app_does_not_launch_a_fuzzy_match(monkeypatch):
    monkeypatch.setattr(apps, "installed", lambda refresh=False: {"Home": "/apps/Home.app"})
    monkeypatch.setattr(apps, "_launch", lambda target: pytest.fail(f"Unexpected launch: {target}"))

    assert apps.open_app("hrome").startswith("Error:")


@pytest.mark.parametrize("found", [True, False])
def test_switch_window_uses_desktop_without_model(env, monkeypatch, found):
    def switch(name):
        assert name == "Chrome"
        if not found:
            raise LookupError("Window unavailable")
        return "Switched to Chrome."

    monkeypatch.setattr(env.agent.tools, "switch_window", switch)
    monkeypatch.setattr(agent_mod, "llm_chat", lambda **kw: pytest.fail("Unexpected model request"))
    answer = env.agent.run("Переключись на окно Chrome", env.session)
    assert ("Switched to Chrome." if found else "Не удалось переключить окно.") in answer


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", workspace)
    return NS(agent=Agent(), workspace=workspace, session=tmp_path.name)


def script(monkeypatch, *replies):
    """Make the fake model answer with `replies` in order; returns the list of message histories it saw."""
    answers, seen = iter(replies), []

    def fake_chat(**kwargs):
        seen.append(list(kwargs["messages"]))
        return next(answers)

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    return seen


def last_tool_result(history):
    return [m for m in history if isinstance(m, dict) and m.get("role") == "tool"][-1]["content"]


def test_excel_range_can_be_read_again_after_write(env, monkeypatch):
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.create_sheet("Budget")
    sheet["B2"] = 15
    sheet["D2"] = 30
    workbook.save(env.workspace / "budget.xlsx")
    workbook.close()
    read = call("read_formulas", path="budget.xlsx", sheet="Budget", cell_range="B2:E3")
    write = call("write_cell", path="budget.xlsx", sheet="Budget", cell="B2", value=42)
    seen = script(monkeypatch, reply(calls=[read]), reply(calls=[write]), reply(calls=[read]), reply("Готово."))

    env.agent.run(
        "Прочитай Budget!B2:E3 в budget.xlsx, запиши 42 в B2 и перечитай диапазон.",
        env.session,
        confirm=lambda question: pytest.fail(f"Unexpected confirmation: {question}"),
    )

    before = json.loads(last_tool_result(seen[1]))
    after = json.loads(last_tool_result(seen[3]))
    assert [(cell["cell"], cell["value"]) for cell in before["cells"][0]] == [
        ("B2", 15), ("C2", None), ("D2", 30), ("E2", None),
    ]
    assert after["cells"][0][0]["value"] == 42
    assert after["cells"][0][1:] == before["cells"][0][1:]


@pytest.mark.parametrize("use_enter", [True, False])
def test_desktop_send_through_enter_respects_refusal(env, monkeypatch, use_enter):
    desktop = env.agent.tools.desktop
    action = "type_text" if use_enter else "press_keys"
    args = {"text": "Тест", "enter": "true"} if use_enter else {"keys": "enter"}
    monkeypatch.setattr(desktop, action, lambda *a: pytest.fail("Enter was sent after refusal"))
    seen = script(monkeypatch, reply(calls=[call(action, window="Test form", **args)]), reply("Отменено."))
    prompts = []

    def deny(question):
        prompts.append(question)
        return False

    env.agent.run("Отправь текст через Enter, но сначала спроси разрешения.", env.session, confirm=deny)

    assert len(prompts) == 1
    assert "User declined" in last_tool_result(seen[-1])


def test_write_is_executed(env, monkeypatch):
    script(monkeypatch, reply("", [call("write_file", path="a.txt", content="hi")]), reply("Готово."))

    answer = env.agent.run("create a.txt", env.session, confirm=lambda q: True)

    assert answer.startswith("✅ Файл создан:")
    assert answer.endswith("Готово.")
    assert (env.workspace / "a.txt").read_text() == "hi"


def test_declined_write_changes_nothing(env, monkeypatch):
    seen = script(monkeypatch, reply("", [call("write_file", path="a.txt", content="hi")]), reply("Отменено."))

    env.agent.run("Create a.txt, but ask for permission first", env.session, confirm=lambda q: False)

    assert not (env.workspace / "a.txt").exists()
    assert "declined" in last_tool_result(seen[-1]).lower()


def test_false_success_claim_is_nudged_into_a_real_tool_call(env, monkeypatch):
    seen = script(
        monkeypatch,
        reply("Файл создан!"),  # the model lies: no tool was called
        reply("", [call("write_file", path="a.txt", content="hi")]),
        reply("Теперь правда готово."),
    )

    env.agent.run("create a.txt", env.session, confirm=lambda q: True)

    assert (env.workspace / "a.txt").exists()
    assert any(isinstance(m, dict) and m.get("content") == NUDGE for m in seen[1])


def test_persistent_false_claim_gets_a_warning(env, monkeypatch):
    script(monkeypatch, reply("Готово!"), reply("Готово!"), reply("Готово!"))

    answer = env.agent.run("create a.txt", env.session, confirm=lambda q: True)

    assert "Инструмент не вызывался" in answer
    assert not (env.workspace / "a.txt").exists()


def test_plain_answer_is_left_alone(env, monkeypatch):
    seen = script(monkeypatch, reply("Привет! Чем помочь?"))

    answer = env.agent.run("hi", env.session)

    assert answer == "Привет! Чем помочь?"
    assert len(seen) == 1


def test_append_keeps_old_text(env, monkeypatch):
    (env.workspace / "n.txt").write_text("one\n")
    script(monkeypatch, reply("", [call("append_file", path="n.txt", content="two\n")]), reply("ok"))

    env.agent.run("add a line", env.session, confirm=lambda q: True)

    assert (env.workspace / "n.txt").read_text() == "one\ntwo\n"


def test_wrong_arguments_are_reported_back_to_the_model(env, monkeypatch):
    seen = script(monkeypatch, reply("", [call("read_file", bogus=1)]), reply("ok"))

    env.agent.run("read", env.session)

    assert last_tool_result(seen[-1]).startswith("Error: wrong arguments")


def test_unknown_tool_is_reported(env, monkeypatch):
    seen = script(monkeypatch, reply("", [call("format_disk")]), reply("ok"))

    env.agent.run("do it", env.session)

    assert "Unknown tool" in last_tool_result(seen[-1])


def test_tool_exception_does_not_crash_the_agent(env, monkeypatch):
    seen = script(monkeypatch, reply("", [call("read_file", path="missing.txt")]), reply("нет такого файла"))

    answer = env.agent.run("read missing.txt", env.session)

    assert answer == "нет такого файла"
    assert last_tool_result(seen[-1]).startswith("Error:")


def test_every_public_tool_is_visible_to_the_model():
    methods = {n for n, _ in inspect.getmembers(Tools, inspect.isfunction) if not n.startswith("_")}
    schemas = {s["function"]["name"] for s in SCHEMAS}

    assert methods == schemas, f"missing from SCHEMAS: {methods - schemas}; schema without method: {schemas - methods}"


def test_system_prompt_only_names_real_tools():
    methods = {n for n, _ in inspect.getmembers(Tools, inspect.isfunction) if not n.startswith("_")}
    schemas = {s["function"]["name"] for s in SCHEMAS}

    for name in methods:
        if name in SYSTEM:
            assert name in schemas


def test_tool_selection_expands_and_resets(env, monkeypatch):
    monkeypatch.setattr(agent_mod, "THINK", False)
    monkeypatch.setattr(agent_mod, "NUM_CTX", 8192)
    monkeypatch.setattr(agent_mod, "BASE_PREDICT", 2048)
    requests = []
    answers = iter([reply(calls=[call("select_tools", group="tables")]), reply("ok"), reply("hi")])

    def fake_chat(**request):
        requests.append(request)
        return next(answers)

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    env.agent.run("Помоги разобраться", env.session)
    env.agent.run("Привет", env.session)
    initial, expanded, fresh = [{schema["function"]["name"] for schema in req["tools"]} for req in requests]
    assert initial == fresh and "select_tools" in initial and "write_cell" not in initial
    assert "write_cell" in expanded and "run_shell" not in expanded
    assert "EXCEL /" in requests[1]["messages"][0]["content"]
    assert estimate(requests[0]["messages"], requests[0]["tools"]) < estimate([{"content": SYSTEM}], SCHEMAS) / 2


def test_verified_plan_orders_writes_and_reads(env, monkeypatch):
    steps = [{"tool": "write_file", "args": {"path": "a.txt"}}, {"tool": "read_file", "expect": "alpha"}]
    seen = script(monkeypatch, reply(calls=[call("plan_task", steps=steps)]),
                  reply(calls=[call("write_file", path="wrong.txt", content="no")]),
                  reply(calls=[call("write_file", path="a.txt", content="Alpha")]),
                  reply(calls=[call("read_file", path="a.txt")]), reply("Готово."))
    answer = env.agent.run("Сначала создай a.txt, потом прочитай", env.session)
    assert "does not match" in last_tool_result(seen[2])
    assert not (env.workspace / "wrong.txt").exists()
    assert not env.agent.tools.pending_steps and "Готово" in answer
    assert (env.workspace / "a.txt").read_text() == "Alpha"


def test_unverified_step_blocks_dependent_writes(env, monkeypatch):
    (env.workspace / "a.txt").write_text("no")
    steps = [{"tool": "read_file", "expect": "approved"}, {"tool": "write_file"}]
    seen = script(monkeypatch, reply(calls=[call("plan_task", steps=steps)]),
                  reply(calls=[call("read_file", path="a.txt"), call("write_file", path="b.txt", content="yes")]),
                  reply("Готово"), reply("Готово"))
    answer = env.agent.run("Проверь a.txt и при успехе запиши b.txt", env.session)
    assert "Unverified" in str(seen[2]) and "Skipped" in str(seen[2])
    assert "Остались шаги" in answer and "Готово" not in answer
    assert not (env.workspace / "b.txt").exists()


def test_read_can_recover_after_a_transient_failure(env, monkeypatch):
    results = iter([OSError("busy"), "ok"])

    def read(path):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(env.agent.tools, "read_file", read)
    action = call("read_file", path="a.txt")
    seen = script(monkeypatch, reply(calls=[action]), reply(calls=[action]), reply("Готово"))
    assert env.agent.run("Прочитай a.txt", env.session) == "Готово"
    assert "busy" in last_tool_result(seen[1]) and last_tool_result(seen[2]) == "ok"


@pytest.mark.parametrize("other_failure", [True, False])
def test_recovery_clears_only_the_resolved_write_error(env, monkeypatch, other_failure):
    append = call("append_file", path="progress.txt", content="Beta")
    attempts = [reply(calls=[call("append_file", path="other.txt", content="X")])] if other_failure else []
    script(monkeypatch, *attempts, reply(calls=[append]),
           reply(calls=[call("plan_task", steps=[{"tool": "write_file"}, {"tool": "append_file"}])]),
           reply(calls=[call("write_file", path="progress.txt", content="Alpha")]),
           reply(calls=[append]), reply("Готово"))
    answer = env.agent.run("Дополни файл progress.txt", env.session)
    assert (env.workspace / "progress.txt").read_text() == "AlphaBeta"
    assert answer.count("❌") == int(other_failure)
    assert ("other.txt" in answer) == other_failure


@pytest.mark.parametrize("query", ["Как дела?", "Помоги запомнить название", "Что запомнила?", "Не сохрани это в память"])
def test_model_cannot_save_facts_without_a_request(env, monkeypatch, query):
    seen = script(monkeypatch, reply(calls=[call("remember", fact="unrequested")]), reply("ok"))
    env.agent.run(query, env.session)
    assert "Skipped" in last_tool_result(seen[1])
    assert not memory.search("unrequested")


def test_completed_plan_blocks_extra_mutations_in_same_batch_and_next_round(env, monkeypatch):
    steps = [{"tool": "write_file"}, {"tool": "read_file"}]
    extra = call("write_file", path="result.txt", content="overwritten")
    seen = script(monkeypatch, reply(calls=[call("plan_task", steps=steps)]),
                  reply(calls=[call("write_file", path="result.txt", content="42")]),
                  reply(calls=[call("read_file", path="result.txt"), extra]),
                  reply(calls=[extra]), reply("42"))
    answer = env.agent.run("Сначала создай result.txt, затем прочитай", env.session, confirm=lambda q: True)
    assert "Skipped" in last_tool_result(seen[3]) and "Skipped" in last_tool_result(seen[4])
    assert answer.endswith("42") and (env.workspace / "result.txt").read_text() == "42"


def test_invalid_revision_preserves_previous_plan(env):
    tools = env.agent.tools
    tools.plan_task([{"tool": "read_file", "args": {"file": "draft.txt"}}])
    result = tools.plan_task([{"tool": "write_cell", "args": {"row": 1, "col": "A"}}])
    assert result.startswith("Error:") and "cell" in result
    assert tools.pending_steps == [{"tool": "read_file", "args": {"path": "draft.txt"}}]


def test_replanning_does_not_duplicate_a_completed_append(env, monkeypatch):
    file = env.workspace / "notes.txt"
    file.write_text("one")
    append = call("append_file", path="notes.txt", content="two")
    plan = call("plan_task", steps=[{"tool": "append_file"}, {"tool": "read_file"}])
    seen = script(monkeypatch, reply(calls=[plan]), reply(calls=[append]), reply(calls=[plan]),
                  reply(calls=[append]), reply(calls=[call("plan_task", steps=[{"tool": "read_file"}])]),
                  reply(calls=[call("read_file", path="notes.txt")]), reply("onetwo"))
    env.agent.run("Дополни и проверь файл notes.txt", env.session)
    assert "already appended" in last_tool_result(seen[4])
    assert file.read_text() == "onetwo" and not env.agent.tools.pending_steps


def test_uncertain_mutation_is_not_replayed(env, monkeypatch):
    runs = []
    monkeypatch.setattr(env.agent.tools, "run_shell", lambda command: runs.append(command) or "exit=1\nfailed")
    action = call("run_shell", command="example")
    script(monkeypatch, reply(calls=[action]), reply(calls=[action]), reply("Готово"))
    answer = env.agent.run("Выполни команду", env.session)
    assert runs == ["example"] and "exit=1" in answer and "Готово" not in answer


def test_paste_requires_visible_result(env, monkeypatch):
    monkeypatch.setattr(env.agent, "_look_first", lambda *args: None)
    monkeypatch.setattr(env.agent.tools, "type_text", lambda text: "Sent paste shortcut")
    monkeypatch.setattr(env.agent.tools, "screen_read", lambda: "ACTIVE WINDOW: Editor\nempty")
    script(monkeypatch, reply(calls=[call("type_text", text="visible test")]), reply("Готово"))
    answer = env.agent.run("Введи текст в окно", env.session)
    assert "Unverified" in answer and "Готово" not in answer


def test_recall_is_scoped_and_survives_new_agent(env):
    memory.add(env.session, "user", "Введение. " * 500 + "Маяк-499: архив" + "Примечания. " * 500)
    memory.add(env.session + "-other", "user", "Маяк-499: чужой чат")
    for index in range(25):
        memory.add(env.session, "assistant", f"Reply {index}")
    current = memory.add(env.session, "user", "Найди Маяк-499 в истории")
    memory.remember("Маяк-499: сохранённый факт")
    fact_id = memory.facts(limit=1)[0][0]
    try:
        agent = Agent()
        agent.tools.session = env.session
        agent.tools.message_id = current
        result = agent.tools.recall("МАЯК-499")
        assert "архив" in result and "сохранённый факт" in result
        assert "чужой чат" not in result and "Найди" not in result
        assert "сохранённый факт" in agent._system("Маяк-499")
        memory.reset(env.session)
        assert "архив" not in agent.tools.recall("маяк")
    finally:
        memory.forget(fact_id)
    assert not memory.search("МАЯК-499")


def test_compound_desktop_request_runs_both_actions(env, monkeypatch):
    actions = []
    monkeypatch.setattr(env.agent.tools, "open_app", lambda name: actions.append(name) or "Opened app.")
    monkeypatch.setattr(env.agent.tools, "type_text", lambda text: actions.append(text) or "Sent paste.")
    monkeypatch.setattr(env.agent.tools, "screen_read", lambda: "ACTIVE WINDOW: Editor\nПривет")
    script(monkeypatch, reply(calls=[call("plan_task", steps=[{"tool": "open_app"}, {"tool": "type_text"}])]),
           reply(calls=[call("open_app", name="Блокнот")]), reply(calls=[call("type_text", text="Привет")]),
           reply("Готово"))
    env.agent.run("Открой Блокнот и введи текст Привет", env.session)
    assert actions == ["Блокнот", "Привет"]


@pytest.mark.parametrize("question, required", [
    ("Прочитай ячейку B5 в a.xlsx", "read_formulas"),
    ("Прокрути окно вниз", "scroll"),
    ("Нажми Ctrl+S", "press_keys"),
])
def test_local_context_keeps_tools_for_requested_group(env, monkeypatch, question, required):
    monkeypatch.setattr(agent_mod, "THINK", True)
    monkeypatch.setattr(agent_mod, "NUM_CTX", 8192)
    monkeypatch.setattr(agent_mod, "BASE_PREDICT", 2048)
    monkeypatch.setattr(env.agent, "_look_first", lambda *args: None)
    requests = []
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: requests.append(kw) or reply("ok")))
    env.agent.run(question, env.session)
    request = requests[0]
    assert required in {schema["function"]["name"] for schema in request["tools"]}
    assert estimate(request["messages"], request["tools"]) + request["options"]["num_predict"] < 8192


def test_repeated_append_with_equivalent_paths(env, monkeypatch):
    path = env.workspace / "draft.txt"
    path.write_text("A")
    script(monkeypatch, reply(calls=[call("append_file", path=path.name, content="B")]),
           reply(calls=[call("append_file", file=str(path), text="B")]), reply("ok"))
    env.agent.run("Дополни файл draft.txt", env.session)
    assert path.read_text() == "AB"


def test_log_starting_with_error_is_valid_file_data(env, monkeypatch):
    (env.workspace / "log.txt").write_text("Error: previous run failed")
    script(monkeypatch, reply(calls=[call("plan_task", steps=[{"tool": "read_file"}])]),
           reply(calls=[call("read_file", path="log.txt")]), reply("previous run failed"))
    answer = env.agent.run("Прочитай log.txt", env.session)
    assert not env.agent.tools.pending_steps
    assert answer == "previous run failed"


def test_failed_read_superseded_by_revised_plan(env, monkeypatch):
    (env.workspace / "ok.txt").write_text("42")
    seen = script(monkeypatch, reply(calls=[call("plan_task", steps=[{"tool": "list_dir"}])]),
                  reply(calls=[call("list_dir", path="missing")]),
                  reply(calls=[call("plan_task", steps=[{"tool": "read_file"}])]),
                  reply(calls=[call("read_file", path="ok.txt")]), reply("Готово, 42"))
    result = env.agent.run("Найди значение в файле ok.txt", env.session)
    assert "does not exist" in str(seen[2])
    assert result == "Готово, 42"


def test_declined_memory_never_reported_saved(env, monkeypatch):
    script(monkeypatch, reply(calls=[call("remember", fact="secret123")]), reply("Запомнила!"))
    answer = env.agent.run("Запомни secret123, спроси разрешения.", env.session, confirm=lambda q: False)
    assert "Запомнила" not in answer
    assert not memory.search("secret123")


def test_empty_reply_retry_keeps_long_request(env, monkeypatch):
    question = "Начало запроса. " + "Пример. " * 5000 + "Верни код 31415"
    seen = script(monkeypatch, reply(""), reply("31415"))
    answer = env.agent.run(question, env.session)
    assert answer == "31415"
    assert any(m["content"].startswith("Начало запроса") and m["content"].endswith("31415") for m in seen[1])


def test_memory_claim_requires_a_successful_call(env, monkeypatch):
    script(monkeypatch, reply("Запомнила!"), reply(calls=[call("remember", fact="Код 578432")]), reply("Запомнила!"))
    answer = env.agent.run("Запомни, что мой код 578432", env.session)
    ids = [key for key, value in memory.facts() if value == "Код 578432"]
    try:
        assert len(ids) == 1 and answer == "Запомнила!"
    finally:
        for key in ids:
            memory.forget(key)
