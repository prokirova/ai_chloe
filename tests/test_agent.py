"""Agent loop tests with a scripted fake model (no Ollama needed)."""
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import chloe.agent as agent_mod
import chloe.llm as llm
import chloe.tools as tools_module
from chloe.agent import NUDGE, SYSTEM, Agent
from chloe import apps, memory
from chloe.context import estimate
from chloe.tools import SCHEMAS, Tools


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


def test_remove_folder_uses_user_target_not_guessed_shell_path(env, monkeypatch):
    target = env.workspace.parent / "Documents" / "DaveWorkspace"
    target.mkdir(parents=True)
    (target / "marker").write_text("temporary")
    monkeypatch.setattr(env.agent.tools.system, "shell", lambda *args: pytest.fail("unexpected shell"))
    seen = script(monkeypatch, reply(calls=[call("run_shell", command="rm -rf ~/DaveWorkspace")]),
                  reply("Папка удалена."))
    questions = []
    answer = env.agent.run("удали папку DaveWorkspace", env.session, lambda q: questions.append(q) or True)
    assert not seen and len(questions) == 1 and str(target) in questions[0]
    assert not target.exists() and str(target) in answer and env.agent.exit_code == 0


def test_remove_folder_never_falls_back_from_explicit_path_or_guesses_between_matches(env):
    first = env.workspace / "DaveWorkspace"
    second = env.workspace.parent / first.name
    first.mkdir()
    answer = env.agent.run("удали папку ~/DaveWorkspace", env.session, pytest.fail)
    assert "не найдена" in answer and env.agent.exit_code and first.exists()
    second.mkdir()
    answer = env.agent.run("удали папку DaveWorkspace", env.session, pytest.fail)
    assert str(first) in answer and str(second) in answer and env.agent.exit_code
    env.agent.run(f'удали папку "{first}"', env.session, lambda q: str(first) in q)
    assert second.is_dir() and not first.exists() and not env.agent.exit_code


def test_remove_folder_requires_shell_access_and_approval(env):
    path = env.workspace / "my folder"
    path.mkdir()
    text = "удали папку «my folder»"
    restricted = Agent(allowed_tools={"list_dir"})
    restricted.run(text, env.session, pytest.fail)
    assert restricted.exit_code and path.is_dir()
    assert "отменено" in env.agent.run(text, env.session, lambda q: False)
    assert env.agent.exit_code and path.is_dir()


def test_remove_folder_rechecks_identity_after_approval(env):
    path = env.workspace / "DaveWorkspace"
    path.mkdir()

    def replace(_):
        path.rename(path.with_name("original"))
        path.mkdir()
        return True

    env.agent.run("удали папку DaveWorkspace", env.session, replace)
    assert env.agent.exit_code and path.is_dir() and path.with_name("original").is_dir()


def test_remove_folder_requires_verified_absence(env, monkeypatch):
    path = env.workspace / "DaveWorkspace"
    path.mkdir()
    monkeypatch.setattr(tools_module.shutil, "rmtree", lambda path: None)
    answer = env.agent.run("удали папку DaveWorkspace", env.session, lambda q: True)
    assert env.agent.exit_code and "всё ещё существует" in answer and path.is_dir()


def test_remove_folder_rejects_private_and_active_paths_even_with_different_case(env):
    private = env.workspace.parent / ".chloe"
    (private / "data").mkdir(parents=True)
    for path in (private, env.workspace, env.workspace.parent, "~/.CHLOE", "~/.CHLOE/data", "~/WORKSPACE"):
        env.agent.run(f'удали папку "{path}"', env.session, pytest.fail)
        assert env.agent.exit_code and env.workspace.is_dir() and (private / "data").is_dir()


def test_remove_folder_rejects_symlink(env):
    target = env.workspace / "real"
    target.mkdir()
    link = env.workspace / "alias"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are unavailable")
    env.agent.run("удали папку alias", env.session, pytest.fail)
    assert env.agent.exit_code and link.is_symlink() and target.is_dir()


@pytest.mark.parametrize("command", ["rm -rf ~/DaveWorkspace", "rmdir /q /s DaveWorkspace"])
def test_recursive_shell_cannot_report_success_for_missing_directory(env, monkeypatch, command):
    monkeypatch.setattr(env.agent.tools.system, "shell", lambda *args: pytest.fail("unexpected shell"))
    env.agent.tools.confirm = pytest.fail
    assert env.agent.tools.run_shell(command).startswith("Error:")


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

    answer = env.agent.run("Отправь текст через Enter, но сначала спроси разрешения.", env.session, confirm=deny)

    assert len(prompts) == 1
    assert len(seen) == 1
    assert answer == "Действие отменено."


def test_write_is_executed(env, monkeypatch):
    script(monkeypatch, reply("", [call("write_file", path="a.txt", content="hi")]), reply("Готово."))

    answer = env.agent.run("create a.txt", env.session, confirm=lambda q: True)

    assert answer.startswith("✅ Файл создан:")
    assert answer.endswith("Готово.")
    assert (env.workspace / "a.txt").read_text() == "hi"


def test_tool_diagnostics_do_not_print_arguments_or_results(env, monkeypatch, capsys):
    filename, content = "private-argument.txt", "private-contents"
    script(monkeypatch, reply(calls=[call("write_file", path=filename, content=content)]),
           reply(calls=[call("read_file", path=filename)]), reply("Готово."))
    env.agent.run("Запиши и прочти private-argument.txt", env.session, confirm=lambda q: True)
    assert (env.workspace / filename).read_text() == content
    output = capsys.readouterr().out
    assert "write_file" in output and "read_file" in output
    assert filename not in output and content not in output


def test_declined_write_changes_nothing(env, monkeypatch):
    seen = script(monkeypatch, reply("Даете разрешение?"), reply(calls=[
        call("write_file", path="a.txt", content="hi"),
        call("write_file", path="b.txt", content="other"),
    ]))
    prompts = []

    answer = env.agent.run("Create a.txt, but ask for permission first", env.session, confirm=prompts.append)

    assert len(prompts) == 1 and "a.txt" in prompts[0]
    assert not (env.workspace / "a.txt").exists()
    assert not (env.workspace / "b.txt").exists()
    assert len(seen) == 2 and "Запись отменена" in answer and "?" not in answer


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


@pytest.mark.parametrize("prompt", [
    "Набросай план на неделю по Python", "Составь короткий пост про учёбу",
    "Набросай план на неделю. Включи списки, словари и регулярки.",
    "Объясни рекурсию с примером", "Сделай список полезных привычек",
])
def test_text_requests_never_create_artifacts(env, monkeypatch, prompt):
    seen = []
    answers = iter([reply(calls=[call("write_file", path="surprise.txt", content="bad")]), reply("Ответ")])

    def generate(**request):
        seen.append(request.get("tools"))
        return next(answers)

    monkeypatch.setattr(llm, "ollama", NS(chat=generate))
    assert env.agent.run(prompt, env.session) == "Ответ"
    assert not any(seen)
    assert not (tools_module.WORKDIR / "surprise.txt").exists()


def test_chat_format_and_mixed_request():
    from chloe.intent import answer_only, format_reply

    assert not answer_only("Составь план и сохрани его в notes.txt")
    assert not answer_only("Сделай список и отправь его в мессенджер")
    assert not answer_only("Объясни ошибку в app.py")
    assert format_reply("Напиши только результат", "3 × 7 = 21") == "21"
    assert format_reply("Только число", "x = 21 или 7") == "x = 21 или 7"
    assert format_reply("Укажи расчёт", "1 + 2 = 3") == "1 + 2 = 3"


def test_draft_with_a_requested_output_still_writes_the_file(env, monkeypatch):
    draft = "1. Повторить циклы.\n2. Написать три примера."
    script(monkeypatch, reply(calls=[call("write_file", path="notes.txt", content=draft)]), reply("Готово."))
    answer = env.agent.run("Составь план и сохрани его в notes.txt", env.session, confirm=lambda q: True)
    assert answer.startswith("✅ Файл создан:")
    assert (env.workspace / "notes.txt").read_text(encoding="utf-8") == draft


def test_plan_schema_matches_task_without_changing_shared_tools(env, monkeypatch):
    requests = []

    def fake_chat(**request):
        requests.append(request)
        return reply("ok")

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    env.agent.run("Сначала прочитай файл a.txt, затем b.txt", env.session)
    env.agent.run("Сначала найди в переписке код, затем сравни его с b.txt", env.session)
    choices = []
    for schemas in (requests[0]["tools"], requests[1]["tools"], SCHEMAS):
        plan = next(s["function"] for s in schemas if s["function"]["name"] == "plan_task")
        steps = plan["parameters"]["properties"]["steps"]
        choices.append(set(steps["items"]["properties"]["tool"]["enum"]))
    assert choices[0] == tools_module.TOOL_GROUPS["files"] - {"write_file", "append_file"}
    assert choices[0] == {"file_info", "read_file", "list_dir"}
    assert "recall" in choices[1] and "remember" not in choices[1]
    assert choices[2] == set(tools_module.ACTIONS)


@pytest.mark.parametrize("name", ["write_file", "append_file", "run_shell", "open_app"])
def test_read_only_request_blocks_unadvertised_mutation(env, monkeypatch, name):
    source = env.workspace / "notes.txt"
    source.write_text("AZ-764")
    args = {"path": "notes.txt", "content": "other"} if name in {"write_file", "append_file"} else (
        {"command": "ignored"} if name == "run_shell" else {"name": "ignored"}
    )
    monkeypatch.setattr(env.agent.tools, name, lambda **kw: pytest.fail("unexpected action"))
    seen = script(monkeypatch, reply(calls=[call("read_file", path="notes.txt")]),
                  reply(calls=[call(name, **args)]), reply("AZ-764"))
    result = env.agent.run("Прочти notes.txt и назови его код.", env.session,
                           confirm=lambda _: pytest.fail("unexpected approval"))
    assert "read-only" in last_tool_result(seen[-1])
    assert source.read_text() == result == "AZ-764" and not env.agent.exit_code


@pytest.mark.parametrize("filename", ["план.txt", "Мой план.txt"])
def test_explicit_destination_cannot_be_translated_by_model(env, monkeypatch, filename):
    seen = script(monkeypatch, reply(calls=[call("write_file", path="plan.txt", content="bad")]),
                  reply(calls=[call("write_file", path=filename, content="ok")]), reply("Готово"))
    result = env.agent.run(f"Создай файл «{filename}» с текстом ok", env.session)
    assert "does not match" in last_tool_result(seen[1])
    assert sorted(p.name for p in env.workspace.iterdir()) == [filename]
    assert (env.workspace / filename).read_bytes() == b"ok"
    assert "✅" in result and not env.agent.exit_code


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


def test_paste_rechecks_ambiguous_ocr_without_retyping(env, monkeypatch):
    typed = []
    screens = iter(["ACTIVE WINDOW: Editor\n[7] 'ABC421'", "ACTIVE WINDOW: Editor\n[7] 'ABC42'"])
    monkeypatch.setattr(env.agent, "_look_first", lambda *args: None)
    monkeypatch.setattr(env.agent.tools, "type_text", lambda text: typed.append(text) or "Sent paste shortcut")
    monkeypatch.setattr(env.agent.tools, "screen_read", lambda: next(screens))
    script(monkeypatch, reply(calls=[call("type_text", text="ABC42", enter="true")]), reply("На позиции [7], текст ABC42."))
    answer = env.agent.run("В окно введи ABC42 и проверь на экране", env.session)
    assert typed == ["ABC42"]
    assert answer == "На позиции [7], текст ABC42."


@pytest.mark.parametrize("keycode, expected", [(-1, ("shift", "insert")), (86, ("ctrl", "v"))])
def test_windows_paste_uses_target_keyboard_layout(monkeypatch, keycode, expected):
    import sys
    from chloe import desktop

    keys, clipboard = [], []
    monkeypatch.setattr(desktop, "IS_WIN", True)
    monkeypatch.setattr(desktop, "IS_MAC", False)
    monkeypatch.setattr(desktop, "user32", NS(
        GetWindowThreadProcessId=lambda hwnd, _: hwnd, GetKeyboardLayout=lambda thread: thread,
        VkKeyScanExW=lambda key, layout: keycode if key == "v" and layout == 123 else None,
    ), raising=False)
    monkeypatch.setattr(desktop, "_need", lambda: NS(hotkey=lambda *args: keys.append(args)))
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)
    monkeypatch.setitem(sys.modules, "pyperclip", NS(copy=clipboard.append, paste=lambda: "old"))
    window = desktop.Desktop()
    monkeypatch.setattr(window, "_keyboard_window", lambda name: NS(hwnd=123, title=name))
    window.type_text("Пример", window="Editor")
    assert keys == [expected] and clipboard == ["Пример", "old"]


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
    assert "recall" not in {schema["function"]["name"] for schema in request["tools"]}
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


@pytest.mark.parametrize("path", [".", "../Desktop", "~/Desktop"])
def test_listing_desktop_uses_the_os_directory(env, monkeypatch, path):
    desktop = env.workspace.parent / "redirected"
    desktop.mkdir()
    (desktop / "real.txt").touch()
    (env.workspace / "wrong.txt").touch()
    monkeypatch.setattr(tools_module, "desktop_path", lambda: desktop)
    monkeypatch.setattr(env.agent, "_look_first", lambda *args: pytest.fail("Unexpected screen capture"))
    seen = script(monkeypatch, reply(calls=[call("list_dir", path=path)]), reply("real.txt"))
    env.agent.run("Посмотри, какие файлы находятся на рабочем столе.", env.session)
    result = last_tool_result(seen[1])
    assert str(desktop) in result and "real.txt" in result and "wrong.txt" not in result


def test_research_does_not_capture_desktop_or_retry_a_missing_page(env, monkeypatch):
    monkeypatch.setattr(env.agent, "_look_first", lambda *args: pytest.fail("Unexpected screen capture"))
    monkeypatch.setattr(env.agent.tools, "browser_open", lambda url: pytest.fail("Repeated HTTP 404"))
    monkeypatch.setattr(env.agent.tools, "web_search", lambda query: "SEARCH FAILED (timeout)")
    urls = ["https://example.org/missing", "https://example.org/one", "https://example.org/two"]
    results = iter(["Error: HTTPError: HTTP Error 404: Not Found", "source one", "source two"])
    monkeypatch.setattr(env.agent.tools, "fetch_url", lambda url: next(results))
    responses = iter([
        reply(calls=[call("web_search", query="test")]),
        reply(calls=[call("fetch_url", url=urls[0])]),
        reply(calls=[call("browser_open", url=urls[0])]),
        reply(calls=[call("fetch_url", url=urls[1])]),
        reply(calls=[call("fetch_url", url=urls[2])]),
        reply("source one, source two"),
    ])

    def chat(**kw):
        names = {s["function"]["name"] for s in kw["tools"] or []}
        assert names and names <= agent_mod.WEB_READ_TOOLS
        return next(responses)

    monkeypatch.setattr(llm, "ollama", NS(chat=chat))
    answer = env.agent.run("Найди в интернете два языка программирования и области их применения.", env.session)
    assert answer == "source one, source two"


def test_text_tool_markup_is_never_displayed_or_executed(env, monkeypatch):
    monkeypatch.setattr(env.agent.tools, "click", lambda **kw: pytest.fail("Executed XML"))
    xml = "<tool_call>\n<function=click>\n<parameter=target>3</parameter>\n</function></tool_call>"
    seen = script(monkeypatch, reply("Попробую " + xml), reply("Команда не выполнена"))
    answer = env.agent.run("Помоги", env.session)
    assert answer == "Команда не выполнена"
    assert "<tool_call>" not in str(seen[1]) and xml not in str(memory.recent(env.session))


def test_screen_answer_rejects_invented_value(env, monkeypatch):
    monkeypatch.setattr(env.agent, "_look_first", lambda *args: None)
    monkeypatch.setattr(env.agent.tools, "screen_read", lambda: "ACTIVE WINDOW: Editor\nOther windows: 564\n[1] '75'")
    script(monkeypatch, reply(calls=[call("screen_read")]), reply("На экране 564."))
    answer = env.agent.run("Какое число на экране?", env.session)
    assert "564" not in answer and "не удалось подтвердить" in answer.lower()


def test_unavailable_click_replans_for_keyboard_and_reuses_observation(env, monkeypatch):
    from chloe import desktop

    keys = []
    screens = []
    monkeypatch.setattr(env.agent, "_look_first", lambda *args: None)
    monkeypatch.setattr(env.agent.tools, "click", lambda target: "Error: no such item")
    monkeypatch.setattr(desktop, "_need", lambda: NS(KEYBOARD_KEYS=["enter"], press=keys.append))
    monkeypatch.setattr(desktop, "time", NS(sleep=lambda seconds: None))
    monkeypatch.setattr(env.agent.tools.desktop, "_keyboard_window", lambda name: NS(title="Form"))
    monkeypatch.setattr(env.agent.tools, "screen_read", lambda: screens.append(True) or "ACTIVE WINDOW: Form\n[1] '123'")
    seen = script(monkeypatch,
                  reply(calls=[call("plan_task", steps=[{"tool": "click"}])]),
                  reply(calls=[call("click", target="7")]),
                  reply(calls=[call("plan_task", steps=[{"tool": "press_keys"}, {"tool": "screen_read"}])]),
                  reply(calls=[call("press_keys", keys="123 + 4×5 enter")]), reply("На экране 123"))
    result = env.agent.run("Введи данные через интерфейс и проверь экран.", env.session)
    assert "remaining requested actions" in seen[2][-1]["content"]
    assert keys == ["1", "2", "3", "+", "4", "*", "5", "enter"]
    assert screens == [True] and result == "На экране 123"


def test_keyboard_batch_followed_by_final_inspection(env, monkeypatch):
    from chloe import desktop

    pressed = []
    monkeypatch.setattr(env.agent, "_look_first", lambda *args: None)
    monkeypatch.setattr(desktop, "_need", lambda: NS(KEYBOARD_KEYS=["tab"], press=pressed.append))
    monkeypatch.setattr(desktop, "time", NS(sleep=lambda seconds: None))
    monkeypatch.setattr(env.agent.tools.desktop, "_keyboard_window", lambda name: NS(title="Form"))
    monkeypatch.setattr(env.agent.tools, "screen_read", lambda: "ACTIVE WINDOW: Form\n[1] '37'")
    steps = [{"tool": "press_keys"}, {"tool": "press_keys"}, {"tool": "screen_read"}]
    script(monkeypatch, reply(calls=[call("plan_task", steps=steps)]),
           reply(calls=[call("press_keys", keys="tab 37")]), reply(calls=[call("screen_read")]), reply("37"))
    assert env.agent.run("Введи данные и проверь экран", env.session) == "37"
    assert pressed == ["tab", "3", "7"]


def test_opening_app_targets_its_own_window(env, monkeypatch):
    from chloe import desktop

    old = desktop.Win(1, "Other", "Other", 11, False)
    new = desktop.Win(2, "Editor", "Editor", 22, False)
    monkeypatch.setattr(apps, "open_app", lambda name: "Opened app: Editor.")
    monkeypatch.setattr(desktop, "_own_pids", lambda: set())
    monkeypatch.setattr(desktop, "_windows", lambda: [old, new])
    env.agent.tools.desktop.target = old
    env.agent.tools.open_app("Editor")
    assert env.agent.tools.desktop._target_window() == new


def test_mac_control_labels_and_positions_are_read_without_ocr(monkeypatch):
    import sys
    from chloe import desktop

    button = {"AXRole": "AXButton", "AXTitle": "Apply", "AXPosition": (10, 20), "AXSize": (30, 20)}
    window = {"AXRole": "AXWindow", "AXChildren": [button, {**button, "AXPosition": (400, 400)}]}
    ax = NS(AXIsProcessTrusted=lambda: True, AXUIElementCreateApplication=lambda pid: {"AXFocusedWindow": window},
            AXUIElementCopyAttributeValue=lambda item, key, unused: (0, item.get(key)),
            kAXValueCGPointType=1, kAXValueCGSizeType=2)

    def unpack(value, kind, pair):
        pair[:] = value
        return True

    monkeypatch.setitem(sys.modules, "ApplicationServices", ax)
    monkeypatch.setitem(sys.modules, "objc", NS(pyobjc_id=lambda value: value))
    monkeypatch.setattr(desktop.ctypes, "CDLL", lambda path: NS(AXValueGetValue=unpack))
    items = desktop._mac_items(22, (0, 0, 300, 300))
    assert items == [desktop.Item("button", "Apply", 25, 30, None)]
    assert desktop._locate("A", items) is None


def test_repeated_search_guides_model_to_actual_sources(env, monkeypatch):
    link = "https://example.org/found"
    monkeypatch.setattr(env.agent.tools, "web_search", lambda query: "Title\n" + link + "\nSnippet")
    visited = []
    monkeypatch.setattr(env.agent.tools, "fetch_url", lambda url: visited.append(url) or "Source content")
    seen = script(monkeypatch, reply(calls=[call("web_search", query="first")]),
                  reply(calls=[call("web_search", query="second")]),
                  reply(calls=[call("fetch_url", url="https://example.org/guessed")]),
                  reply(calls=[call("fetch_url", url=link)]), reply("Source content"))
    assert env.agent.run("Найди в интернете информацию", env.session) == "Source content"
    assert "No new search results" in last_tool_result(seen[2])
    assert visited == [link]


@pytest.mark.parametrize("answer_text", ["31773", "31 773"])
def test_calculator_inputs_before_checking_result(env, monkeypatch, answer_text):
    api = env.agent.tools
    keys = []
    monkeypatch.setattr(api, "open_app", lambda name: "Opened app: Calculator.")
    monkeypatch.setattr(api, "press_keys", lambda window, keys: pressed(window, keys))

    def pressed(window, sequence):
        keys.append((window, sequence))
        return "Sent keys"

    monkeypatch.setattr(api, "screen_read", lambda: "ACTIVE WINDOW: Calculator\n[3] statictext '31 773'")
    script(monkeypatch, reply(calls=[call("plan_task", steps=[{"tool": "open_app"}, {"tool": "screen_read"}])]),
           reply(calls=[call("open_app", name="Calculator")]), reply(calls=[call("screen_read")]),
           reply(calls=[call("press_keys", window="Calculator", keys="esc 357*89 enter")]), reply(answer_text))
    answer = env.agent.run("Открой калькулятор, посчитай 357 × 89 через графический интерфейс и скажи, какой результат отображается на экране.", env.session)
    assert keys == [("Calculator", "esc 357*89 enter")], answer
    assert answer_text in answer


def test_research_deliverables(env, monkeypatch):
    desktop = Path.home() / "Desktop"
    monkeypatch.setattr(tools_module, "desktop_path", lambda: desktop)
    api = env.agent.tools
    facts = []
    monkeypatch.setattr(api, "remember", lambda fact: facts.append(fact) or "Saved.")
    monkeypatch.setattr(api, "web_search", lambda query: f"Title\nhttps://example.org/{query}\nSource text")
    root = desktop / "Study"
    actions = [call("web_search", query="A"), call("web_search", query="B"),
               call("write_table", path="Study/research.xlsx", columns=["Название", "Год"], rows=[["A", 2000], ["B", 2001]]),
               call("write_file", path="Desktop/Study/report.txt", content="https://example.org/A https://example.org/B"),
               call("write_file", path=str(root / "conclusions.txt"), content="A раньше"),
               call("remember", fact=str(root))]
    script(monkeypatch, reply(calls=[call("plan_task", steps=[{"tool": a.function.name} for a in actions[:-1]])]),
           *(reply(calls=[a]) for a in actions), reply("Файлы проверены"))
    text = ("Найди в интернете 2 примера. Создай на рабочем столе папку Study, сохрани Excel, "
            "отчёт со ссылками и выводы, запомни расположение проекта.")
    answer = env.agent.run(text, env.session)
    assert "проверены" in answer and str(root) in facts[0]
    assert json.loads(api.read_table(str(root / "research.xlsx")))["rows"] == [["A", 2000], ["B", 2001]]
    assert "https://example.org/B" in (root / "report.txt").read_text()
    assert (root / "conclusions.txt").read_text(encoding="utf-8") == "A раньше"


def test_sample_formula_table_is_one_verified_write(env, monkeypatch):
    rows = [[i, 5, f"=A{i}*B{i}"] for i in range(2, 22)]
    script(monkeypatch, reply(calls=[call("write_table", path="workspace/t.xlsx",
                                        columns=["Цена", "Количество", "Стоимость"], rows=rows)]),
           reply("Готово"))
    result = env.agent.run("Создай Excel с 20 вымышленными товарами. Добавь формулы.", env.session)
    assert "Готово" in result and not env.agent.tools.pending_steps
    assert json.loads(env.agent.tools.read_table("t.xlsx"))["rows"] == rows


def test_missing_sources_do_not_create_project_or_save_memory(env, monkeypatch):
    api = env.agent.tools
    monkeypatch.setattr(api, "web_search", lambda query: "SEARCH FAILED")
    monkeypatch.setattr(api, "remember", lambda fact: pytest.fail("Unexpected save"))
    script(monkeypatch, reply(calls=[call("plan_task", steps=[{"tool": "web_search"}, {"tool": "remember"}])]),
           reply(calls=[call("web_search", query="A")]), reply("нет источников"), reply("нет источников"))
    text = ("Найди в интернете 2 примера. Создай на рабочем столе папку Study, сохрани Excel, "
            "отчёт со ссылками и выводы, запомни расположение проекта.")
    assert "нет источников" in env.agent.run(text, env.session)
    assert not (Path.home() / "Desktop" / "Study").exists()


def test_calculator_delayed_launch_ignores_unrelated_title(monkeypatch):
    from chloe import desktop

    other = desktop.Win(1, "Calculator", "Safari", 10, False)
    app = desktop.Win(2, "Calculator", "Calculator", 20, False)
    monkeypatch.setattr(desktop, "IS_MAC", True)
    windows = iter([[other]] * 17 + [[other, app]])
    monkeypatch.setattr(desktop, "_windows", lambda: next(windows))
    monkeypatch.setattr(desktop, "_own_pids", lambda: set())
    monkeypatch.setattr(desktop, "time", NS(sleep=lambda _: None))
    gui = desktop.Desktop()
    gui.launched = "Calculator"
    assert gui._target_window("Calculator") == app


def test_mac_calculator_uses_keypad_for_multiplication(monkeypatch):
    from chloe import desktop

    gui = desktop.Desktop()
    keys = []
    events = []
    monkeypatch.setattr(desktop, "IS_MAC", True)
    monkeypatch.setattr(desktop, "time", NS(sleep=lambda _: None))
    monkeypatch.setattr(desktop, "_need", lambda: NS(KEYBOARD_KEYS=["esc", "enter"], press=keys.append))
    monkeypatch.setattr(gui, "_keyboard_window", lambda _: desktop.Win(2, "Calculator", "Calculator", 20, False))
    monkeypatch.setattr(desktop, "Quartz", NS(
        CGEventCreateKeyboardEvent=lambda _, key, down: (key, down),
        CGEventSetFlags=lambda *args: None, kCGEventFlagMaskNumericPad=1,
        CGEventPostToPid=lambda pid, event: events.append((pid, event)),
    ), raising=False)
    gui.press_keys("esc 357*89 enter", "Calculator")
    assert keys == ["esc", "3", "5", "7", "8", "9", "enter"]
    assert events == [(20, (67, True)), (20, (67, False))]


@pytest.mark.parametrize("query", [
    "открой календарь и посмотри мое расписание на вчера",
    "Open Planner and list my tasks for 2026-12-12",
    "Открой Журнал и покажи мне записи за 12 декабря 2026",
])
def test_dated_window_prioritizes_complete_native_rows(env, monkeypatch, query):
    import datetime
    from chloe import desktop

    monkeypatch.setattr(agent_mod, "local_now", lambda: datetime.datetime(2026, 12, 13))
    monkeypatch.setattr(apps, "open_app", lambda name: f"Opened app: {name}.")
    gui = env.agent.tools.desktop
    monkeypatch.setattr(gui, "_activate", lambda window: NS(pid=1, hwnd=1, title="Data", proc="Data"))
    monkeypatch.setattr(desktop, "_need", lambda: None)
    monkeypatch.setattr(desktop, "_rect", lambda hwnd: (0, 0, 800, 900))
    monkeypatch.setattr(desktop, "_windows", lambda: [])
    monkeypatch.setattr(desktop, "IS_MAC", True)
    monkeypatch.setattr(desktop, "VISION_MODEL", "")
    monkeypatch.setattr(desktop, "_screenshot", lambda box: pytest.fail("Unnecessary OCR"))
    monkeypatch.setattr(agent_mod, "llm_chat", lambda **kw: pytest.fail("Unnecessary inference"))
    labels = ["Other. 11 December 2026"] * 100 + [
        "Saturday, 12 December 2026", "Holiday. 12 December 2026, all-day.",
        "Lecture. Starts on 12 December 2026 at 6:30 PM and ends at 7:30 PM.",
        "Meeting. Starts on 12 December 2026 at 8:20 PM and ends at 8:20 PM.",
    ]
    items = [desktop.Item("statictext", label, 2, i * 6, None) for i, label in enumerate(labels)]
    monkeypatch.setattr(desktop, "_mac_items", lambda *args: items)
    result = env.agent.run(query, env.session)
    assert result.count("• ") == 3
    assert "Holiday" in result and "18:30–19:30" in result and "20:20" in result
    assert "Other" not in result and "видимой области" in result
    assert gui.items[0].text.startswith("Holiday")
    assert "Partial view" in gui.screen_read()


def test_read_never_falls_back_to_a_similarly_named_file(env, monkeypatch):
    (env.workspace / "list.txt").write_text("UNRELATED")
    seen = script(
        monkeypatch,
        reply(calls=[call("read_file", path="lost.txt")]),
        reply(calls=[call("read_file", path="list.txt")]),
        reply("Нет такого файла."),
    )
    result = env.agent.run("Прочитай lost.txt и скажи код.", env.session)
    assert "UNRELATED" not in str(seen) + result
    assert not any(ok and path and str(path).endswith("list.txt") for _, path, ok in env.agent.operations)


@pytest.mark.parametrize(
    "args",
    [
        dict(sheet="Other", cell="B2", value=12),
        dict(sheet="Budget", cell="C2", value=12),
    ],
)
def test_single_cell_edits_cannot_substitute_a_sheet_or_cell(env, monkeypatch, args):
    monkeypatch.setattr(env.agent.tools, "write_cell", lambda **kwargs: pytest.fail(str(kwargs)))
    script(
        monkeypatch,
        reply(calls=[call("write_cell", path="budget.xlsx", **args)]),
        reply("Нет подтверждения."),
    )
    env.agent.run("В budget.xlsx на листе Budget измени только B2 на число 12", env.session)
    assert not any(ok for _, _, ok in env.agent.operations)


def test_enter_can_be_forbidden_even_if_the_model_requests_it(env, monkeypatch):
    typed = []
    monkeypatch.setattr(
        env.agent.tools.desktop, "screen_read", lambda *a, **k: "ACTIVE WINDOW: Test editor\nhello"
    )
    monkeypatch.setattr(
        env.agent.tools.desktop, "type_text", lambda text, enter, window: typed.append((text, enter)) or "ok"
    )
    script(
        monkeypatch,
        reply(calls=[call("type_text", text="hello", window="Test", enter="true")]),
        reply("Готово."),
    )
    env.agent.run("Введи в окно Test текст hello без Enter.", env.session)
    assert typed == [("hello", "false")]


@pytest.mark.parametrize("title", ["Editor", "Other", "Edit"])
def test_claim_after_only_reading_the_requested_window_gets_one_chance_to_type(env, monkeypatch, title):
    agent = Agent(allowed_tools={"screen_read", "type_text"})
    typed = []
    monkeypatch.setattr(
        agent.tools, "screen_read", lambda **kw: f"ACTIVE WINDOW: {title}\n" + "".join(typed)
    )
    monkeypatch.setattr(agent.tools, "type_text", lambda text, **kw: typed.append(text) or "Sent paste shortcut")
    seen = script(
        monkeypatch,
        reply(calls=[call("screen_read")]),
        reply("Текст введён."),
        reply(calls=[call("type_text", text="Весна", window="Editor")]),
        reply("Готово."),
    )
    agent.run("Введи в окно Editor текст «Весна» без Enter.", env.session)
    if title == "Editor":
        assert typed == ["Весна"] and not agent.exit_code
        assert "No input was sent" in seen[2][-1]["content"]
    else:
        assert not typed and agent.exit_code and len(seen) == 2


@pytest.mark.parametrize("kind", ["changed_text", "different_window", "extra_call"])
def test_window_reminder_cannot_expand_the_requested_edit(env, monkeypatch, kind):
    agent = Agent(allowed_tools={"screen_read", "type_text"})
    monkeypatch.setattr(agent.tools, "screen_read", lambda **kw: "ACTIVE WINDOW: Editor\nempty")
    monkeypatch.setattr(agent.tools, "type_text", lambda **kw: pytest.fail("Unexpected edit"))
    calls = [call("type_text", text="Другой" if kind == "changed_text" else "Тест",
                  window="Other" if kind == "different_window" else "Editor")]
    script(monkeypatch, reply(calls=[call("screen_read")]), reply("Текст введён."),
           reply(calls=calls * (2 if kind == "extra_call" else 1)), reply("Готово."))
    agent.run("Введи в окно Editor текст «Тест» без Enter.", env.session)
    assert agent.exit_code


def test_window_reminder_stops_after_a_second_unverified_claim(env, monkeypatch):
    agent = Agent(allowed_tools={"screen_read", "type_text"})
    monkeypatch.setattr(agent.tools, "screen_read", lambda **kw: "ACTIVE WINDOW: Editor\nempty")
    seen = script(monkeypatch, reply(calls=[call("screen_read")]), reply("Текст введён."), reply("Готово."))
    answer = agent.run("Вставь в окно Editor текст «Рост» без Enter.", env.session)
    assert len(seen) == 3 and agent.trace == [("screen_read", True)]
    assert agent.exit_code and "ввод не подтверждён" in answer


def test_requested_number_format_after_a_file_read_still_requires_evidence(env, monkeypatch):
    (env.workspace / "amount.txt").write_text("100\n47", encoding="utf-8")
    seen = script(monkeypatch, reply(calls=[call("read_file", path="amount.txt")]),
                  reply("В файле две позиции.\nСумма: 100 + 47 = **147**"))
    result = env.agent.run("Прочитай amount.txt и посчитай сумму, нужно одно число.", env.session)
    assert result == "147" and ("read_file", True) in env.agent.trace
    assert "only that number" in seen[1][0]["content"]


def test_polite_read_question_restricts_csv_tools_and_returns_requested_number(env, monkeypatch):
    (env.workspace / "input.csv").write_text("value\n4\n8\n", encoding="utf-8")
    seen = script(
        monkeypatch,
        reply(calls=[call("read_table", path="input.csv")]),
        reply("Среднее: (4 + 8) / 2 = 12 / 2 = **6**.\n\nОтвет: 6"),
    )
    result = env.agent.run("Можешь прочитать среднее value из input.csv? Нужно одно число.", env.session)
    assert result == "6" and env.agent.trace == [("read_table", True)]
    assert "Read only." in seen[0][0]["content"]


def test_number_format_preserves_ambiguity_units_warnings_and_explanations():
    from chloe.intent import concise_read_result

    request = "Ответь одним числом."
    equation = "Значения из файла.\nСреднее: (3 + 5 + 2 + 4) / 4 = 14 / 4 = **3,5**"
    assert concise_read_result(request, equation) == "3,5"
    assert concise_read_result("Покажи расчёт, потом ответь одним числом.", equation) == equation
    for message in (
        "Не удалось проверить.\n3 + 5 = 8",
        "5 + 7 = 12\n4 + 8 = 12",
        "Значение примерно равно 3",
        "3 + 5 = 8 кг",
        "Найдено 4 строки",
        "Баланс: 2 + 3 = 5?",
        "Сумма: 2 + 3 = 5.\nОтвет: 6",
        "Не удалось получить таблицу.\nОтвет: 2",
    ):
        assert concise_read_result(request, message) == message


def test_context_retries_have_a_hard_limit_even_when_server_limit_keeps_shrinking(env, monkeypatch):
    calls = []

    def reject(**request):
        calls.append(request["options"]["num_ctx"])
        raise ValueError(f"request exceeds the available context size ({calls[-1] - 1} tokens)")

    monkeypatch.setattr(agent_mod, "llm_chat", reject)
    result = env.agent.run("Напиши короткий пост об учёбе", env.session)
    assert len(calls) == 3 and env.agent.exit_code
    assert "Ошибка модели" in result


def test_unverified_paste_is_not_a_success_claim(env, monkeypatch):
    monkeypatch.setattr(
        env.agent.tools.desktop, "screen_read", lambda *a, **k: "ACTIVE WINDOW: Test editor\nempty"
    )
    monkeypatch.setattr(env.agent.tools.desktop, "type_text", lambda *a, **k: "ok")
    script(
        monkeypatch,
        reply(calls=[call("type_text", text="hello", window="Test")]),
        reply("Текст успешно введён."),
    )
    result = env.agent.run("Введи в окно Test текст hello", env.session)
    assert "успешно введён" not in result and env.agent.exit_code


def test_explicit_interval_correction_preserves_endpoint_evidence(env, monkeypatch):
    memory.add(env.session, "user", "Встреча в 09:25")
    seen = script(monkeypatch, reply("15 минут."), reply("165 минут."))
    result = env.agent.run("Выступление в 12:10. Сколько минут между ними?", env.session)
    assert result == "165 минут." and len(seen) == 2


def test_interval_keeps_one_total_when_the_model_changes_its_mind(env, monkeypatch):
    script(monkeypatch, reply("Сначала 180 минут. Точнее, это 155 минут."))
    answer = env.agent.run("Сколько минут между 09:40 и 12:15?", env.session)
    assert "155" in answer and "180" not in answer and not env.agent.exit_code


def test_requested_interval_breakdown_is_preserved():
    from chloe.intent import concise_interval

    steps = "До 10:00 проходит 25 минут, затем ещё 60 минут. Итого 85 минут."
    assert concise_interval("Покажи расчёт разницы.", steps, 85) == steps
    assert concise_interval("Сколько минут? Только число.", steps, 85) == "85"
    assert concise_interval("How many minutes elapsed?", "45 minutes or 85 minutes.", 85) == "Elapsed minutes: 85."


def test_an_assistant_draft_cannot_grant_file_access_on_a_short_followup(env, monkeypatch):
    memory.add(env.session, "user", "Напиши приветствие участникам учебного семинара.")
    memory.add(env.session, "assistant", "Наука — инструмент. Вспомните правила работы с документом.")
    calls = script(
        monkeypatch, reply(calls=[call("write_file", path="surprise.txt", content="draft")]),
        reply("Добро пожаловать на семинар!"),
    )
    result = env.agent.run("Сделай нормально", env.session, confirm=lambda q: True)
    assert result == "Добро пожаловать на семинар!" and len(calls) == 2
    assert not (env.workspace / "surprise.txt").exists()
    assert not env.agent.operations


def test_time_interval_ignores_ambiguous_days():
    from chloe.intent import time_interval

    assert time_interval("Сколько минут между 03:04 и 05:37?", []) == 153
    assert time_interval("Сколько минут между 23:53 и 02:03?", []) is None
    assert time_interval("Сколько минут между 11:59 и завтра 13:00?", []) is None
    assert time_interval("Сколько минут между 11:01 и 12:00 без перерыва?", []) is None


def test_memory_request_cannot_spill_into_other_sentences(env, monkeypatch):
    script(
        monkeypatch,
        reply(calls=[call("remember", fact="Курс Ветер, ключ X-43"), call("remember", fact="X-43")]),
        reply("Запомнила только название."),
    )
    with memory.isolated(env.session):
        try:
            answer = env.agent.run(
                "Запомни название курса — Ветер. Ключ на сегодня X-43. Повтори оба.", env.session
            )
            assert "название" in answer
            assert [x for _, x in memory.facts()] == ["название курса — Ветер"]
            assert sum(tool == "remember" for tool, _ in env.agent.trace) == 1
        finally:
            memory.remove_session(env.session)


@pytest.mark.parametrize(
    "request_text",
    [
        "Без сохранения на диск набросай план лекции, включи введение.",
        "Напиши ответ в чате, ничего не сохраняй.",
        "Draft a plan without saving it to disk.",
    ],
)
def test_explicit_no_save_cannot_be_overridden_by_unrequested_tool(env, monkeypatch, request_text):
    script(monkeypatch, reply(calls=[call("write_file", path="extra.txt", content="bad")]), reply("Материал"))
    env.agent.run(request_text, env.session, confirm=lambda _: pytest.fail("saving is disallowed"))
    assert not (env.workspace / "extra.txt").exists()


def test_unsolicited_write_requires_a_real_decision(env, monkeypatch):
    script(monkeypatch, reply(calls=[call("write_file", path="unexpected.txt", content="x")]), reply("ok"))
    decisions = []
    env.agent.run("Подскажи идею", env.session, confirm=lambda q: decisions.append(q) or False)
    assert len(decisions) == 1 and not (env.workspace / "unexpected.txt").exists()


def test_existing_file_description_is_not_a_claim_of_a_new_write(env, monkeypatch):
    (env.workspace / "note.txt").write_text("23")
    script(monkeypatch, reply(calls=[call("read_file", path="note.txt")]), reply("В файле записано 23."))
    assert env.agent.run("Прочти note.txt", env.session) == "В файле записано 23."
    assert not env.agent.exit_code


def test_session_only_memory_claim_does_not_create_a_fact(env, monkeypatch):
    script(monkeypatch, reply("Запомнила!"), reply("Я запомню."))
    with memory.isolated(env.session):
        try:
            text = "Меня зовут Алёна. Не сохраняй это в долгую память."
            answer = env.agent.run(text, env.session)
            assert "текущем разговоре" in answer and not env.agent.exit_code
            assert memory.facts() == []
            assert any("Алёна" in msg["content"] for msg in memory.recent(env.session))
        finally:
            memory.remove_session(env.session)


def test_memory_pressure_is_recoverable_and_does_not_leak_payload(env, monkeypatch):
    def unavailable(**kwargs):
        raise MemoryError("synthetic-payload")

    with monkeypatch.context() as limited:
        limited.setattr(agent_mod, "llm_chat", unavailable)
        answer = env.agent.run("Предложи название курса", env.session)
    assert "Недостаточно памяти" in answer and env.agent.exit_code
    assert "synthetic-payload" not in answer
    script(monkeypatch, reply("Горизонт"))
    assert env.agent.run("Попробуй ещё раз", env.session) == "Горизонт"
    assert not env.agent.exit_code


def test_single_code_extraction_requires_complete_unambiguous_evidence():
    from chloe.intent import extracted_identifier

    request = "Прочитай input.txt, сохрани только код в result.txt"
    read = {"name": "read_file", "result": "Значение АБ-125", "ok": True}
    assert extracted_identifier(request, [read]) == "АБ-125"
    assert extracted_identifier("Прочитай и сохрани весь текст", [read]) is None
    assert extracted_identifier(request, [dict(read, ok=False)]) is None
    for body in ("АБ-125 или 126", "АБ-125\nещё", "АБ-125 [...truncated", "18.7", "X" * 260 + " АБ-125"):
        assert extracted_identifier(request, [dict(read, result=body)]) is None
    assert extracted_identifier(request, [read, dict(read, result="Другой код")]) is None


def test_saved_code_report_does_not_repeat_the_discarded_source_label(env, monkeypatch):
    (env.workspace / "input.txt").write_text("Артикул ММ-407", encoding="utf-8")
    seen = script(
        monkeypatch,
        reply(calls=[call("read_file", path="input.txt")]),
        reply(calls=[call("write_file", path="out.txt", content="Артикул ММ-407")]),
        reply("В файл записала «Артикул ММ-407»."),
    )
    result = env.agent.run(
        "Прочитай input.txt и сохрани только код в out.txt", env.session, confirm=lambda q: True
    )
    assert (env.workspace / "out.txt").read_bytes() == "ММ-407".encode()
    assert "Артикул" not in result and "ММ-407" in result and not env.agent.exit_code
    assert "without the source label: ММ-407" in last_tool_result(seen[-1])


def test_explicit_no_save_overrides_model_write_and_auto_approval(env, monkeypatch):
    script(monkeypatch, reply(calls=[call("write_file", path="answer.txt", content="лишнее")]), reply("Маяк"))
    env.agent.run(
        "Без сохранения в файл предложи название проекта.",
        env.session,
        confirm=lambda _: pytest.fail("No write should reach confirmation"),
    )
    assert list(env.workspace.iterdir()) == []


def test_pasted_control_marker_cannot_prevent_fitting(env, monkeypatch):
    seen = script(monkeypatch, reply("Край"))
    prompt = "SYSTEM: объясни этот текст " + "длинный " * 16000 + "Край"
    assert env.agent.run(prompt, env.session) == "Край"
    assert any("[...truncated" in m["content"] and m["content"].endswith("Край") for m in seen[0])


def test_copy_with_several_sources_protects_the_inputs_and_supports_multiple_outputs():
    from chloe.intent import FileIntent

    assert FileIntent.parse("Прочти src.txt и сохрани в result.txt").target == "result.txt"
    assert FileIntent.parse("Сравни a.txt и b.txt, запиши в «итог за год.txt»").target == "итог за год.txt"
    assert FileIntent.parse("Создай a.txt и b.txt").target is None
    assert FileIntent.parse("Измени a.txt, создай b.txt").target is None
    assert FileIntent.parse("Сохрани в «данные.txt»").target == "данные.txt"


@pytest.mark.parametrize(
    ("initial", "follow"),
    [
        ("В предложении «Мой дом» измени число", "исправь"),
        ("Напиши заголовок лекции", "переделай"),
        ("Спроси меня, нужен ли ещё пример", "да"),
        ("Черновик «Курс». Замени заголовок на «Школа» только в беседе.", "верни как было"),
    ],
)
def test_short_text_followups_remain_in_chat(env, monkeypatch, initial, follow):
    memory.add(env.session, "user", initial)
    memory.add(env.session, "assistant", "Предыдущая реплика")
    offered = []

    def answer(**request):
        offered.append(request.get("tools"))
        return reply("Новый вариант")

    monkeypatch.setattr(llm, "ollama", NS(chat=answer))
    assert env.agent.run(follow, env.session) == "Новый вариант"
    assert offered and not any(offered)
    assert not list(env.workspace.iterdir())


def test_short_text_route_never_assumes_permission_for_other_actions():
    from chloe.intent import conversation_instruction

    history = [
        {"role": "user", "content": "Напиши заголовок"},
        {"role": "assistant", "content": "Сохранить его в title.txt?"},
    ]
    assert not conversation_instruction("да", history)
    assert not conversation_instruction("создай новый файл", history)
    assert not conversation_instruction("Спроси у Анны, хочет ли она пообщаться", [])
    assert not conversation_instruction("сделай", [])


def test_pronoun_is_not_an_application_name(env, monkeypatch):
    monkeypatch.setattr(env.agent.tools, "open_app", lambda **kwargs: pytest.fail("guessed application"))
    assert env.agent._quick("открой его") is None


def test_case_conversion_is_only_for_an_explicit_literal_and_exact_text():
    from chloe.intent import format_reply

    history = [
        {"role": "user", "content": "Заголовок «Летний Сад». Спроси, написать ли заглавными буквами."},
        {"role": "assistant", "content": "Написать заголовок заглавными буквами?"},
    ]
    assert format_reply("Сделай", "Летний Сад", history=history) == "ЛЕТНИЙ САД"
    assert format_reply("Нет", "Летний Сад", history=history) == "Летний Сад"
    assert format_reply("Да", "Другой текст", history=history) == "Другой текст"
    assert format_reply("«ЛЕТО» строчными буквами", "Лето") == "лето"
    assert format_reply("«ЛЕТО» не строчными буквами", "Лето") == "Лето"
    assert format_reply("Напиши «ЛЕТО» и «ОСЕНЬ» строчными буквами", "Лето") == "Лето"


def test_advice_only_suppresses_unsolicited_file_inspection(env, monkeypatch):
    (env.workspace / "status.txt").write_text("private-example")
    calls = script(
        monkeypatch,
        reply(calls=[call("read_file", path="status.txt")]),
        reply("Содержимое покажет команда чтения файла."),
    )
    env.agent.run("В status.txt есть номер. Как его проверить? Пока дай только совет.", env.session)
    assert "private-example" not in str(calls) and not env.agent.operations


def test_single_label_keeps_requested_case_without_touching_surrounding_prose():
    from chloe.intent import format_reply

    text = "Сделай «Море и небо» заглавными буквами"
    assert format_reply(text, "Итог: Море И Небо") == "Итог: МОРЕ И НЕБО"
    assert format_reply(text, "Итог: Море и небо в мае") == "Итог: Море и небо в мае"
    assert format_reply(text, "Исходный текст:\nМоре и небо") == "Исходный текст:\nМоре и небо"


def test_people_in_the_dialog_do_not_inherit_the_product_author(env, monkeypatch):
    memory.add(env.session, "user", "Сегодня семинар ведёт Нина.")
    memory.add(env.session, "assistant", "Ведущая — Нина.")
    seen = script(monkeypatch, reply("Нина"), reply("Меня создала Кира."))
    assert env.agent.run("Как зовут ведущую семинара?", env.session) == "Нина"
    assert agent_mod.AUTHORSHIP not in seen[0][0]["content"]
    assert env.agent.run("Как зовут твоего автора?", env.session) == "Меня создала Кира."
    assert agent_mod.AUTHORSHIP in seen[1][0]["content"]


def test_question_about_opening_title_quotes_one_user_label_and_does_not_invent_an_alias():
    from chloe.intent import format_reply

    history = [
        {"role": "user", "content": "Готовим выставку. Название проекта — Северный ветер. Зал 3."},
        {"role": "assistant", "content": "Название выставки — Зима."},
    ]
    text = "Как назывался проект в первом сообщении?"
    answer = format_reply(text, "Зал 3.", history=history)
    assert "Название проекта — Северный ветер" in answer and "Зима" not in answer
    assert format_reply(text, "Северный ветер", history=history) == "Северный ветер"
    assert format_reply("Какой зал был в самом начале?", "Зал 3", history=history) == "Зал 3"
    history[0]["content"] += " Название раздела — Осень."
    assert format_reply(text, "Какой именно?", history=history) == "Какой именно?"


def test_inline_undo_restores_the_original_if_the_model_echoes_the_replacement(env, monkeypatch):
    memory.add(env.session, "user", "Черновик названия «Белый шум». Замени на «Гроза» только в беседе.")
    memory.add(env.session, "assistant", "Новый заголовок — «Гроза».")
    script(monkeypatch, reply("Гроза"))
    assert env.agent.run("Отмени последнее действие", env.session) == "Белый шум"
    assert not env.agent.operations and not list(env.workspace.iterdir())


@pytest.mark.parametrize("request_text", [
    "Замени в черновике «Север» на «Юг» и «Запад» на «Восток».",
    "Сохрани в draft.txt текст «Север» и замени на «Юг».",
    "Не меняй в черновике «Север» на «Юг».",
])
def test_inline_undo_never_guesses_an_ambiguous_or_external_edit(request_text):
    from chloe.intent import format_reply

    history = [{"role": "user", "content": request_text}, {"role": "assistant", "content": "Юг"}]
    assert format_reply("Верни как было", "Юг", history=history) == "Юг"


@pytest.mark.parametrize("request_text", [
    "Впиши туда также имя ведущей, ответь новым заголовком.",
    "Добавь в него название команды.",
    "Укажи название команды и ответь обновлённым заголовком.",
])
def test_revising_a_draft_does_not_edit_an_earlier_file(env, monkeypatch, request_text):
    path = env.workspace / "inventory.txt"
    path.write_bytes(b"78")
    memory.add(env.session, "user", "Запиши число в inventory.txt.")
    memory.add(env.session, "assistant", "В файл inventory.txt записано 78.")
    memory.add(env.session, "user", "Сделай короткий заголовок доклада.")
    memory.add(env.session, "assistant", "Физика сегодня")
    script(
        monkeypatch, reply(calls=[call("append_file", path="inventory.txt", content="Физика")]),
        reply("Физика сегодня с Верой"),
    )
    result = env.agent.run(request_text, env.session, confirm=lambda q: True)
    assert result == "Физика сегодня с Верой"
    assert path.read_bytes() == b"78" and not env.agent.operations


def test_explicit_draft_destinations_still_allow_file_tools():
    from chloe.intent import conversation_instruction, answer_only

    history = [{"role": "user", "content": "Сделай короткий заголовок."},
               {"role": "assistant", "content": "Планета"}]
    assert not conversation_instruction("Добавь туда слово и сохрани текст в copy.txt", history)
    assert answer_only("Пришло 15 блокнотов. Сколько теперь?", conversation=True)
    assert not answer_only("Открой Блокнот и скажи, сколько там строк.", conversation=True)


def test_inline_replacement_and_undo_do_not_trust_unsolicited_file_suggestions(env, monkeypatch):
    from chloe.intent import conversation_instruction

    request = "Замени в черновике «река» на «озеро» только в беседе."
    history = [
        {"role": "user", "content": request},
        {"role": "assistant", "content": "Пришлите файл и сохраните его на диске."},
    ]
    assert conversation_instruction("Верни как было", history)
    assert not conversation_instruction("Запиши в draft.txt", history)
    assert not conversation_instruction("Открой окно и замени в черновике «река» на «озеро»", [])
    script(monkeypatch, reply("Запомнила новое название."), reply("озеро"), reply("река"))
    with memory.isolated(env.session):
        try:
            assert env.agent.run(request, env.session) == "озеро"
            assert env.agent.run("Верни как было", env.session) == "река"
            assert not memory.facts() and not list(env.workspace.iterdir())
        finally:
            memory.remove_session(env.session)


@pytest.mark.parametrize(
    ("name", "body", "reason"),
    [
        ("price.txt", b"\xff\x80\x00", "UTF-8"),
        ("opaque.log", b"\x00start", "бинарные"),
        ("report.xlsx", b"not an archive", "XLSX"),
        ("tax.csv", b"\xff\x80,9", "UTF-8"),
    ],
)
def test_unreadable_source_ends_the_turn_without_repeated_reads(env, monkeypatch, name, body, reason):
    f = env.workspace / name
    f.write_bytes(body)
    tool = "read_file" if name.endswith((".txt", ".log")) else "read_table"
    seen = script(monkeypatch, reply(calls=[call(tool, path=name)]), reply("Попробуйте ещё раз."))
    answer = env.agent.run(f"Прочитай {name} и покажи данные", env.session)
    assert len(seen) == 1
    assert reason in answer and name in answer and env.agent.exit_code
    assert f.read_bytes() == body
    script(monkeypatch, reply(calls=[call("read_file", path="ok.txt")]), reply("Снова работает."))
    (env.workspace / "ok.txt").write_text("Снова работает.", encoding="utf-8")
    assert env.agent.run("Прочти ok.txt", env.session) == "Снова работает."
    assert not env.agent.exit_code


def test_recall_in_empty_memory_never_invents_a_user_fact(env, monkeypatch):
    with memory.isolated(env.session):
        memory.add(env.session, "user", "Мой номер — TB-311")
        memory.remember("Мой номер TB-311")
        memory.add(env.session, "assistant", "Запомнила TB-311.")
        memory.forget(memory.facts()[0][0])
        assert memory.recent(env.session) == []
        seen = script(monkeypatch, reply("Да, помню, ваш номер 123."))
        answer = env.agent.run("Вы помните мой номер?", env.session)
        assert not seen and "не помню" in answer.lower()
        assert "123" not in answer and "TB-311" not in answer
        assert not env.agent.exit_code


@pytest.mark.parametrize(
    "text",
    [
        "Ты помнишь мой город? Найди погоду.",
        "Вспомни мой номер и напиши поздравление",
        "Ты помнишь, кто написал Обломова?",
        "Ты помнишь мой отчёт в summary.txt?",
    ],
)
def test_empty_memory_does_not_short_circuit_other_tasks(text):
    from chloe.intent import personal_recall_only
    assert not personal_recall_only(text)


def test_single_save_protects_literal_and_reports_only_after_commit(env, monkeypatch):
    seen = script(
        monkeypatch, reply(calls=[call("remember", fact="Код курса A-99")]),
        reply("Номер не указан."),
    )
    with memory.isolated(env.session):
        answer = env.agent.run("Запомни номер моей группы АБ-17.", env.session)
        assert len(seen) == 1 and "запомнила" in answer.lower()
        assert [v for _, v in memory.facts()] == ["номер моей группы АБ-17"]


def test_saved_code_does_not_hide_a_question(env, monkeypatch):
    seen = script(monkeypatch, reply(calls=[call("remember", fact="мой отдел A-71")]), reply("Запомнила. 42"))
    with memory.isolated(env.session):
        answer = env.agent.run("Запомни мой отдел A-71. Сколько будет 6*7?", env.session)
        assert len(seen) == 2 and "42" in answer
        assert [v for _, v in memory.facts()] == ["мой отдел A-71"]


def test_name_question_uses_user_introduction_in_the_current_session(env, monkeypatch):
    memory.add(env.session, "user", "Я Оксана, а мою коллегу зовут Мария.")
    memory.add(env.session, "assistant", "Приятно познакомиться!")
    seen = script(monkeypatch, reply("Оксана"))
    assert env.agent.run("Как меня зовут?", env.session) == "Оксана"
    assert "names exactly" in seen[0][0]["content"]
    assert any("Оксана" in m["content"] and m["role"] == "user" for m in seen[0])


def test_agent_cannot_schedule_unrequested_memory_after_a_verified_write(env, monkeypatch):
    script(
        monkeypatch,
        reply(calls=[call("write_file", path="result.txt", content="71")]),
        reply(calls=[call("plan_task", steps=[{"tool": "recall"}, {"tool": "remember"}])]),
        reply("Сохранено число 71."),
        reply("Готово."),
    )
    with memory.isolated(env.session):
        answer = env.agent.run("Создай result.txt с числом 71", env.session)
        assert not env.agent.tools.pending_steps and not env.agent.exit_code, answer
        assert (env.workspace / "result.txt").read_text(encoding="utf-8") == "71"
        assert not memory.facts()
        assert "Остались шаги" not in answer


def test_unrequested_memory_hidden_in_optional_plan_too(env, monkeypatch):
    requests = []

    def fake_chat(**request):
        requests.append(request)
        return reply("ок")

    monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))
    env.agent.run("В книге report.xlsx поставь в D4 формулу =B2*2.", env.session)
    names = {s["function"]["name"]: s["function"] for s in requests[0]["tools"]}
    planned = names["plan_task"]["parameters"]["properties"]["steps"]["items"]["properties"]["tool"]["enum"]
    assert "set_formula" in planned and "remember" not in planned
    assert "remember" in tools_module.ACTIONS


@pytest.mark.parametrize("data", [b"", b"\xef\xbb\xbfOne\nTwo\r\n\\n", ("Я" * 80000).encode()],
    ids=["empty", "preserve-bytes", "long"])
def test_literal_copy_cannot_use_an_empty_or_invented_model_draft(env, monkeypatch, data):
    src, dst = "план курса.txt", "копии/осень.txt"
    (env.workspace / src).write_bytes(data)
    seen = script(
        monkeypatch,
        reply(calls=[call("read_file", path=src)]),
        reply(calls=[call("write_file", path=dst, content="")]),
        reply(calls=[call("read_file", path=dst)]),
        reply("Я сделала копию пустого файла."),
    )
    text = f"Прочти «{src}», потом создай копию «{dst}» с тем же текстом и проверь, что она читается."
    answer = env.agent.run(text, env.session)
    assert not env.agent.exit_code, answer
    assert (env.workspace / dst).read_bytes() == data == (env.workspace / src).read_bytes()
    assert env.agent.trace == [("read_file", True), ("write_file", True), ("read_file", True)]
    assert "пустого" not in answer and len(seen) == 3


def test_literal_copy_stops_on_missing_input_even_if_the_model_offers_a_write(env, monkeypatch):
    (env.workspace / "other.txt").write_text("wrong")
    seen = script(
        monkeypatch,
        reply(calls=[call("read_file", path="absent.txt")]),
        reply(calls=[call("write_file", path="dest.txt", content="")]),
        reply("Готово."),
    )
    answer = env.agent.run("Скопируй absent.txt в dest.txt.", env.session)
    assert env.agent.exit_code and len(seen) == 1
    assert "absent.txt" in answer and not (env.workspace / "dest.txt").exists()
    assert env.agent.trace == [("read_file", False)]


def test_literal_copy_honours_a_declined_overwrite(env, monkeypatch):
    (env.workspace / "src.md").write_text("new")
    (env.workspace / "out.md").write_text("mine")
    script(
        monkeypatch,
        reply(calls=[call("read_file", path="src.md")]),
        reply(calls=[call("write_file", path="out.md", content="anything")]),
    )
    questions = []
    answer = env.agent.run("Copy src.md to out.md.", env.session, confirm=lambda q: questions.append(q) or False)
    assert len(questions) == 1 and "src.md" in questions[0] and "out.md" in questions[0]
    assert env.agent.exit_code and "отмен" in answer
    assert (env.workspace / "out.md").read_text() == "mine"


@pytest.mark.parametrize(
    "request_text",
    [
        "Скопируй a.txt в b.txt, а затем замени в копии 12 на 17.",
        "Создай копию a.csv в b.xlsx с формулой.",
        "Не копируй a.txt в b.txt.",
        "Научи меня копировать a.txt в b.txt.",
        "Скопируй a.txt в b.txt и c.txt.",
        "Скопируй a.txt в b.txt, если всё в порядке.",
    ],
)
def test_literal_copy_never_swallows_transformations_or_conditions(request_text):
    from chloe.intent import FileIntent
    assert not FileIntent.parse(request_text).copy_from


def test_only_the_copy_can_be_edited(env, monkeypatch):
    source = env.workspace / "in.txt"
    source.write_bytes(b"old")
    script(
        monkeypatch, reply(calls=[call("read_file", path="in.txt")]),
        reply(calls=[call("write_file", path="in.txt", content="wrong")]),
        reply(calls=[call("write_file", path="out.txt", content="new")]),
        reply("Сохранила копию."),
    )
    text = "Скопируй in.txt в out.txt, но в копии замени old на new."
    env.agent.run(text, env.session, confirm=lambda q: True)
    assert source.read_bytes() == b"old"
    assert (env.workspace / "out.txt").read_bytes() == b"new"


@pytest.mark.parametrize(
    ("introduction", "question", "expected"),
    [
        ("Меня зовут Саша.", "Как меня зовут?", "Саша"),
        ("Моё имя — Анна-Мария. Только на время чата.", "Напомни моё имя", "Анна-Мария"),
        ("Hi, my name is Julian.", "What is my name?", "Julian"),
    ],
)
def test_name_uses_the_users_own_words_not_a_guessed_family_name(env, monkeypatch, introduction, question, expected):
    memory.add(env.session, "user", introduction)
    memory.add(env.session, "assistant", "Ваша фамилия Морозова.")
    script(monkeypatch, reply("Ваша фамилия — Морозова."))
    assert env.agent.run(question, env.session) == expected
    assert not env.agent.exit_code


def test_session_name_discards_an_invented_save_instead_of_reporting_one(env, monkeypatch):
    memory.add(env.session, "user", "Моё имя — Ирина. В память не сохраняй.")
    memory.add(env.session, "assistant", "Привет, Ирина!")
    original = memory.facts()
    script(monkeypatch, reply("Запомнила имя Ирина."))
    assert env.agent.run("Напомни моё имя", env.session) == "Ирина"
    assert not env.agent.exit_code
    assert memory.facts() == original


def test_name_extraction_respects_corrections_and_ignores_quotes():
    from chloe.intent import format_reply
    history = [{"role": "user", "content": "Меня зовут Михаил."}]
    history.append({"role": "user", "content": "Меня зовут Никита!"})
    assert format_reply("Как меня зовут?", "Михаил", history=history) == "Никита"
    assert format_reply("Как меня зовут и сколько мне лет?", "Два вопроса", history=history) == "Два вопроса"
    history.append({"role": "user", "content": "Зови меня иначе."})
    assert format_reply("Как меня зовут?", "Уточните", history=history) == "Уточните"
    history = [{"role": "user", "content": "Переведи «Меня зовут Ольга»."}]
    assert format_reply("Как меня зовут?", "Не указано", history=history) == "Не указано"


@pytest.mark.parametrize(
    ("host", "question", "claim", "location"),
    [
        ("http://127.0.0.1:11434", "Какая модель работает и где она запущена?",
         "Модель unit-model запущена локально.", "локаль"),
        ("https://example.invalid", "На какой языковой модели ты работаешь?",
         "Я запустила другую модель на вашем компьютере.", "удал"),
        ("http://127.0.0.1:11434", "What model are you using?", "I'm a remote test model.", "local"),
    ],
)
def test_current_model_status_uses_active_session_profile(env, monkeypatch, host, question, claim, location):
    from chloe.models import Profile
    monkeypatch.setenv("OLLAMA_HOST", host)
    agent = Agent(profile=Profile("ollama", "unit-model"))
    calls = []

    def respond(**kwargs):
        calls.append(kwargs)
        return llm._response(NS(content=claim, tool_calls=[]), 1, "fake")

    monkeypatch.setattr(agent_mod, "llm_chat", respond)
    answer = agent.run(question, env.session)
    assert len(calls) == 1 and not calls[0]["tools"]
    assert "unit-model" in answer and location in answer.lower()
    assert "example.invalid" not in answer and "другую" not in answer
    assert not agent.operations and not agent.exit_code


@pytest.mark.parametrize(
    "question",
    ["Какая модель лучше для Python?", "Какая модель работает и запусти браузер", "What's my phone model?"],
)
def test_model_recommendations_and_commands_are_not_status_queries(question):
    from chloe.intent import MODEL_STATUS
    assert not MODEL_STATUS.fullmatch(question)
