import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from chloe import llm, memory
from chloe.coding.project import Project
from chloe.coding.runtime import CodingRun
from chloe.models import Profile


def backend(monkeypatch, *actions):
    queue = iter(actions)
    calls = []

    def chat(messages, tools, options, profile):
        calls.append((messages, tools, options, profile))
        action = next(queue)
        if isinstance(action, BaseException):
            raise action
        response = SimpleNamespace(content=action if isinstance(action, str) else "", tool_calls=[])
        if isinstance(action, tuple):
            name, args = action
            response.tool_calls = [
                SimpleNamespace(
                    id=f"call_{len(calls)}", function=SimpleNamespace(name=name, arguments=json.dumps(args))
                )
            ]
        return llm._response(response, len(messages), "fake")

    monkeypatch.setattr(llm, "chat", chat)
    return calls


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "app.py").write_bytes(b"x=1\n")
    (root / "test_app.py").write_bytes(b"from app import x\ndef test_x(): assert x==3\n")
    with Project(root, mode="build", apply=True, allow_tests=True, model="ollama/fake") as project:
        yield project


def edit(old="1", new="3"):
    return "edit_code", dict(path="app.py", old=old, new=new)


@pytest.mark.parametrize("mode", ["plan", "review", "debug"])
@pytest.mark.parametrize("name", ["edit_code", "apply_patch", "terminal"])
def test_readonly_modes_block_write_tools(project, mode, name):
    project.set_mode(mode)
    run = CodingRun(project, mode, Profile("ollama", "fake"))
    with pytest.raises(PermissionError):
        run.perform(name, {})
    for command in (
        "/patch bad",
        "/checkpoint",
        "/rollback",
        "/start p echo",
        "/switch main",
        "/branch task",
    ):
        assert "запрещает" in project.command(command)
    if mode != "debug":
        assert "запрещает" in project.command("/test")
    assert project.workspace.read("app.py") == "x=1\n"


def test_build_repairs_until_green_and_rolls_back(project, monkeypatch):
    calls = backend(monkeypatch, edit(new="2"), "Готово", edit(old="2"), "Исправил")
    report = project.ask("Исправь app.py")
    assert any("FAILED" in str(item[0]) for item in calls)
    assert "exit=0" in report and project.exit_code == 0
    assert not memory.tasks(project.session)
    assert project.workspace.read("app.py") == "x=3\n"
    project.confirm = lambda _: True
    assert "Восстановлен" in project.command("/rollback")
    assert project.workspace.read("app.py") == "x=1\n"


def test_reject_false_success_and_wrong_mode_recovery(project, monkeypatch):
    backend(monkeypatch, "Исправил", "Готово", "Тесты прошли")
    report = project.ask("Исправь app.py")
    assert "не завершено" in report and project.exit_code
    assert "Тесты прошли" not in report
    assert "Исправь" in project.command("/tasks")
    project.command("/plan")
    assert "/build" in project.command("/resume")
    n = memory.tasks(project.session)[0][0]
    assert "убрана" in project.command(f"/discard {n}")


def test_approval_refusal_aborts_without_other_calls(project, monkeypatch):
    project.apply = False
    seen = []
    project.confirm = lambda q: seen.append(q) or False
    backend(monkeypatch, edit())
    result = project.ask("Исправь app.py")
    assert "отклонена" in result
    assert len(seen) == 1 and "-x=1" in seen[0] and "+x=3" in seen[0]
    assert project.workspace.read("app.py") == "x=1\n"


def test_interrupted_build_can_resume_after_restart(project, monkeypatch):
    backend(monkeypatch, edit(), KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        project.ask("Исправь app.py")
    assert project.workspace.read("app.py") == "x=3\n"
    backend(monkeypatch, "Изменения внесены")
    with Project(project.workspace.root, mode="build", allow_tests=True, model="ollama/fake") as reopened:
        assert "exit=0" in reopened.command("/resume")
        assert not memory.tasks(project.session)
        assert len(reopened.store.entries(1)) == 1


def test_interrupted_build_rejects_external_edits(project, monkeypatch):
    backend(monkeypatch, edit(), ConnectionError("offline"))
    assert "Ollama недоступен" in project.ask("Исправь app.py")
    (project.workspace.root / "app.py").write_text("user edit")
    assert "изменён извне" in project.command("/resume")
    assert project.workspace.read("app.py") == "user edit"


def test_rules_and_read_before_edit(project, monkeypatch):
    root = project.workspace.root
    (root / "AGENTS.md").write_text("Use poetry")
    (root / "lib").mkdir()
    (root / "lib/AGENTS.md").write_text("Only dataclasses")
    (root / "lib/notes.txt").write_text("test")
    calls = backend(monkeypatch, ("read_code", {"path": "lib/notes.txt"}), "Plan")
    project.command("/plan Analyze package")
    assert "Use poetry" in calls[0][0][0]["content"]
    assert "Only dataclasses" in calls[1][0][0]["content"]
    project.set_mode("build")
    run = CodingRun(project, "build", Profile("ollama", "fake"))
    run.rules = project.workspace.rules()
    with pytest.raises(ValueError, match="read_code"):
        run.perform(*edit())
    run._read("app.py")
    (root / "app.py").write_text("y=1")
    with pytest.raises(ValueError, match="read_code"):
        run.perform(*edit())


def test_delegate_context_is_separate_and_readonly(project, monkeypatch):
    calls = backend(monkeypatch, ("delegate", {"task": "Look for x"}), "x in app.py", edit(), "Done")
    report = project.ask("Fix bug")
    assert "exit=0" in report
    tools = {schema["function"]["name"] for schema in calls[1][1]}
    assert not tools.intersection({"delegate", "edit_code", "terminal", "run_tests"})
    assert "Fix bug" not in str(calls[1][0])
    assert "x in app.py" in str(calls[2][0])


def test_shell_and_git_not_delegated_without_approval(project):
    assert "отклонена" in project.command("/start hello python")
    assert "отклонена" in project.command("/branch branch")
    assert "отклонена" in project.command("/test echo yes")
    assert not project.terminals.sessions


def test_cli_project_entry_and_exit(project, tmp_path):
    env = {
        **os.environ,
        "CHLOE_HOME": str(tmp_path / "home"),
        "CHLOE_WORKDIR": str(tmp_path / "work"),
        "PYTHONUTF8": "1",
    }
    root = str(project.workspace.root)

    def cli(args, text=""):
        return subprocess.run(
            [sys.executable, "-m", "chloe", *args],
            input=text,
            capture_output=True,
            encoding="utf8",
            env=env,
            timeout=30,
        )

    result = cli(["code", root, "--task", "/symbols x"])
    assert result.returncode == 0, result.stderr
    result = cli(["code", root, "--task", "/read ../bad"])
    assert result.returncode == 1 and "Ошибка" in result.stdout
    result = cli([], f'/project "{root}"\n/read app.py\n/close\n/quit\n')
    assert result.returncode == 0 and "x=1" in result.stdout

    # Exercise the actual front end over multiple invocations. Unanswered
    # approvals must default to "no", including for one-shot tasks.
    patch = project.workspace.root / "my fix.diff"
    patch.write_bytes(
        b"--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x=1\n+x=3\n"
        b"--- /dev/null\n+++ b/src/new.py\n@@ -0,0 +1 @@\n+other=4\n"
    )
    build = ["code", root, "--mode", "build", "--task"]
    result = cli([*build, '/patch "my fix.diff"'])
    assert result.returncode == 1 and "отклонена" in result.stdout
    assert project.workspace.read("app.py") == "x=1\n"
    result = cli([*build, '/patch "my fix.diff"'], "да\n")
    assert result.returncode == 0 and "Снимок #1" in result.stdout
    assert project.workspace.read("src/new.py") == "other=4\n"
    result = cli([*build, "/test", "--allow-tests"])
    assert result.returncode == 0 and "1 passed" in result.stdout
    result = cli([*build, "/rollback 1"], "yes\n")
    assert result.returncode == 0 and "Восстановлен" in result.stdout
    assert project.workspace.read("app.py") == "x=1\n"
    assert not (project.workspace.root / "src").exists()


def test_profile_and_project_memory_isolation(project, monkeypatch, tmp_path):
    backend(monkeypatch, "Plan")
    assert project.command("/plan anything") == "Plan"
    with Project(tmp_path, model="ollama/other") as separate:
        assert not memory.recent(separate.session)
        assert separate.session != project.session
    assert project.command("/model ollama/small").startswith("ollama/small")
    with Project(project.workspace.root) as reopened:
        assert reopened.model == "ollama/small"


def test_telegram_project_private_and_opt_in(project, monkeypatch):
    from chloe import telegram_bot as bot

    def send(text, chat=43):
        return bot.dispatch(text, chat, "text", lambda _: False)

    monkeypatch.setattr(bot, "TELEGRAM_ALLOWED_ID", 43)
    monkeypatch.setattr(bot, "TELEGRAM_PROJECT", "")
    assert "CHLOE_TELEGRAM_PROJECT" in send("/project")
    monkeypatch.setattr(bot, "TELEGRAM_PROJECT", ".")
    assert "абсолютный" in send("/project")
    monkeypatch.setattr(bot, "TELEGRAM_PROJECT", str(project.workspace.root))
    assert "CHLOE_TELEGRAM_PROJECT" in send("/project", -43)
    assert "только настроенный" in send("/project ../")
    assert "plan" in send("/project")
    assert "x=1" in send("/read app.py")
    assert "запрещает" in send("/test")
    assert "закрыт" in send("/close")
    assert 43 not in bot.projects


def test_multifile_patch_with_read_scope_and_undo(project, monkeypatch):
    patch = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x=1\n+x=3\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+z=0\n"
    backend(monkeypatch, ("apply_patch", {"patch": patch}), "Готово")
    assert "exit=0" in project.ask("Измени app.py и создай new.py")
    assert project.workspace.read("new.py") == "z=0\n"
    project.confirm = lambda _: True
    assert "Восстановлен" in project.command("/rollback")
    assert not (project.workspace.root / "new.py").exists()
    assert project.workspace.read("app.py") == "x=1\n"


def test_passing_baseline_without_requested_edit_is_not_success(project, monkeypatch):
    (project.workspace.root / "app.py").write_text("x=3")
    backend(monkeypatch, ("run_tests", {}), "OK", "OK", "OK")
    reply = project.ask("Добавь функцию factorial")
    assert "exit=0" in reply and "не подтверждены" in reply and project.exit_code == 1


def test_net_zero_edit_is_not_success(project, monkeypatch):
    (project.workspace.root / "app.py").write_text("x=3")
    backend(monkeypatch, edit("3", "2"), edit("2", "3"), ("run_tests", {}), "OK", "OK", "OK")
    assert "не завершено" in project.ask("Исправь расчёт")
    assert project.exit_code == 1


def test_resume_during_write_is_blocked(project, monkeypatch):
    import chloe.coding.checkpoints as storage

    real_write = storage.atomic_write

    def interrupted(workspace, change):
        real_write(workspace, change)
        if change.after == b"x=3\n":
            raise KeyboardInterrupt

    monkeypatch.setattr(storage, "atomic_write", interrupted)
    backend(monkeypatch, edit())
    with pytest.raises(KeyboardInterrupt):
        project.ask("Измени x")
    assert project.workspace.read("app.py") == "x=1\n"
    assert "Автоповтор заблокирован" in project.command("/resume")


def test_traceback_context_with_absolute_and_external_paths(project, tmp_path):
    from chloe.coding.intelligence import trace_context

    private = tmp_path / "private.py"
    private.write_text("protected")
    app = project.workspace.root / "app.py"
    trace = f'  File "{private}", line 1, in foo\n  File "{app}", line 1, in main\n ../private.py:1'
    result = trace_context(project.workspace, trace)
    assert "app.py:1" in result and "x=1" in result and "protected" not in result


def test_model_call_can_never_elevate_from_review(project, monkeypatch):
    project.set_mode("review")
    backend(monkeypatch, edit(), "Reviewed")
    assert "Недоступный инструмент" in project.ask("run")
    assert project.workspace.read("app.py") == "x=1\n"


def test_external_provider_requires_permission_before_sending(project, monkeypatch):
    project.model = "zai"

    def do_not_send(*args, **kwargs):
        pytest.fail("Cloud request sent")

    monkeypatch.setattr(llm, "chat", do_not_send)
    assert "отклонена" in project.command("/plan test")


def test_uncovered_syntax_error_cannot_pass_build(project, monkeypatch):
    (project.workspace.root / "app.py").write_text("x=3")
    backend(
        monkeypatch,
        ("edit_code", dict(path="other.py", old="", new="def bad(:")),
        ("run_tests", {}),
        "Готово",
        "Готово",
        "Готово",
    )
    reply = project.ask("Создай other.py")
    assert "exit=0" in reply and "other.py:1" in reply and "не завершено" in reply
    assert project.exit_code == 1


def test_small_context_fits_essential_tools_and_original_goal(project, monkeypatch):
    from chloe import context

    task = "Создай отчёт об ошибке в app.py. Сохрани все комментарии."
    calls = backend(monkeypatch, edit(), "Изменил код")
    run = CodingRun(project, "build", Profile("ollama", "fake", ctx=2048, predict=512))
    assert "exit=0" in run.run(task)
    for messages, tools, options, _ in calls:
        assert any(task in msg["content"] for msg in messages)
        assert context.estimate(messages, tools) + options["num_predict"] <= 2048
        assert {"read_code", "edit_code", "run_tests"} <= {t["function"]["name"] for t in tools}


def test_unresolved_second_edit_is_not_masked_by_green_tests(project, monkeypatch):
    (project.workspace.root / "other.py").write_text("y=1")
    backend(
        monkeypatch,
        edit(),
        ("edit_code", dict(path="other.py", old="y=missing", new="y=3")),
        ("run_tests", {}),
        "ok",
        "ok",
        "ok",
    )
    report = project.ask("Измени app.py и other.py")
    assert project.exit_code and "не завершено" in report and "other.py" in report
    assert project.workspace.read("other.py") == "y=1"


def test_edit_requires_fresh_read_after_concurrent_update(project, monkeypatch):
    def confirm(_):
        (project.workspace.root / "app.py").write_text("user edit")
        return True

    project.apply = False
    project.confirm = confirm
    backend(monkeypatch, edit(), "OK", "OK", "OK")
    assert "не завершено" in project.ask("Исправь app.py")
    assert project.workspace.read("app.py") == "user edit"


def test_repeated_search_has_hard_stop(project, monkeypatch):
    executed = []
    project.notify = executed.append
    calls = backend(monkeypatch, *[("search_code", {"query": "xyz"})] * 8)
    reply = project.command("/plan найди xyz")
    assert "повторяющийся вызов" in reply and len(calls) == 4
    assert len(executed) == 1 and not calls[-1][1]


def test_delegate_propagates_failure_without_polluting_project_history(project, monkeypatch):
    backend(monkeypatch, RuntimeError("backend unavailable"))
    reply = project.command("/delegate Locate x")
    assert project.exit_code == 1 and "Ошибка модели" in reply and "backend unavailable" not in reply
    assert not memory.tasks(project.session)
    assert not memory.recent(project.session)


def test_run_tests_is_synchronous_and_final(project, monkeypatch):
    calls = backend(monkeypatch, edit(), ("run_tests", {}), "Исправил значение x")
    report = project.ask("Исправь app.py и проверь тестами")
    assert not project.exit_code and "exit=0" in report
    messages = calls[-1][0]
    assert "по-русски" in messages[0]["content"]
    assert "Tests finished successfully" in messages[-1]["content"]


def test_new_rules_must_reach_the_model_before_writing(project, monkeypatch):
    root = project.workspace.root
    (root / "lib").mkdir()
    (root / "lib/AGENTS.md").write_text("Use integers")
    (root / "lib/example.py").write_text("y = 1")
    run = CodingRun(project, "build", Profile("ollama", "fake"))
    run.goal = "Update lib"
    calls = backend(monkeypatch, "first", "second")
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": run.goal}]
    run._chat(messages, run.tools)
    run._read("lib/example.py")
    change = ("edit_code", dict(path="lib/example.py", old="1", new="2"))
    with pytest.raises(ValueError, match="AGENTS.md"):
        run.perform(*change)
    assert project.workspace.read("lib/example.py") == "y = 1"
    run._chat(messages, run.tools)
    assert "Use integers" in calls[1][0][0]["content"]
    run.perform(*change)
    assert project.workspace.read("lib/example.py") == "y = 2"


def test_rules_changed_during_confirmation_block_the_write(project, monkeypatch):
    def approve(_):
        (project.workspace.root / "AGENTS.md").write_text("Do not change app.py")
        return True

    project.apply = False
    project.confirm = approve
    calls = backend(monkeypatch, edit(), "Stop", "Stop", "Stop")
    report = project.command("Исправь app.py")
    assert "AGENTS.md" in str(calls[1][0]) and project.exit_code
    assert "не завершено" in report and project.workspace.read("app.py") == "x=1\n"
    assert "Снимков нет" in project.command("/checkpoints")


@pytest.mark.parametrize("patch", ["bad", "--- a/other.py\n+++ b/other.py\n@@ -1 +1 @@\n-x\n+y\n"])
def test_failed_patch_is_not_masked_by_later_test(project, monkeypatch, patch):
    (project.workspace.root / "other.py").write_text("value = 0")
    backend(monkeypatch, edit(), ("apply_patch", {"patch": patch}), ("run_tests", {}), "ok", "ok", "ok")
    report = project.command("Измени app.py и other.py")
    assert project.exit_code and "Не подтверждены правки" in report and "exit=0" in report
    assert project.workspace.read("other.py") == "value = 0"


def test_locked_checkpoint_store_blocks_file_edits(project, monkeypatch):
    import sqlite3

    def locked():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(project.store, "connect", locked)
    backend(monkeypatch, edit())
    reply = project.command("Исправь app.py")
    assert project.exit_code and "database is locked" in reply
    assert project.workspace.read("app.py") == "x=1\n"
    assert memory.tasks(project.session)


@pytest.mark.parametrize("limit, expected", [(16384, 16384), (262144, 131072), (None, 131072)])
def test_project_uses_active_llama_context(project, monkeypatch, limit, expected):
    from contextlib import nullcontext
    from chloe import models

    profile = Profile("llama", "occ-ai/OCC-4B-GGUF:Q5_K_M", ctx=131072)
    monkeypatch.setattr(models, "resolve", lambda key: profile)
    model = SimpleNamespace(id=profile.model, meta={"n_ctx": limit, "n_ctx_train": 262144})
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: [SimpleNamespace(id="other"), model]))
    monkeypatch.setattr(llm, "OpenAI", lambda **kwargs: nullcontext(client))
    calls = backend(monkeypatch, "Описание проекта")
    project.command("/plan о чем проект")
    assert calls[0][2]["num_ctx"] == expected
    assert calls[0][3].ctx == expected


def test_independent_review_and_followup(project, monkeypatch):
    memory.add(project.session, "user", "Старое задание 380–510")
    memory.add(project.session, "assistant", "Старый результат")
    calls = backend(monkeypatch, "Первый ответ", "Подробности", "Новый ответ")
    project.command("/review Объясни app.py")
    assert "Старое задание" not in str(calls[0][0])
    project.ask("Объясни подробнее предыдущий ответ")
    assert "Первый ответ" in str(calls[1][0])
    project.ask("Объясни код. Не используй предыдущие ответы как источник информации.")
    assert "Первый ответ" not in str(calls[2][0])


def read_range(**kwargs):
    return "read_code", dict(path="app.py", **kwargs)


def test_explicit_single_read_and_empty_response(project, monkeypatch):
    calls = backend(monkeypatch, read_range(), "Итог")
    assert project.command("/review Вызови read_code ровно один раз") == "Итог"
    assert not calls[1][1]
    calls = backend(monkeypatch, read_range(), "", "Ответ")
    assert project.ask("Разбери app.py") == "Ответ"
    assert not calls[2][1]


def test_visible_reads_and_tool_replies(project, monkeypatch):
    (project.workspace.root / "app.py").write_text("a\nb\nc\n")
    done = []
    project.notify = done.append
    calls = backend(monkeypatch, read_range(), read_range(start=1, end=160),
                    read_range(start=2, end=2), "Ответ")
    assert project.command("/review Объясни код") == "Ответ"
    assert done == ["read_code app.py"]
    assert not calls[-1][1]
    assert [m["tool_call_id"] for m in calls[-1][0] if m["role"] == "tool"] == [
        "call_1", "call_2", "call_3"
    ]


def test_read_again_after_error_or_change(project, monkeypatch):
    path = project.workspace.root / "app.py"
    run = CodingRun(project, "review", Profile("ollama", "fake"))
    path.unlink()
    calls = backend(monkeypatch, read_range(), read_range(), read_range(), "Ответ")
    original = llm.chat

    def update(*args, **kwargs):
        if len(calls) in (1, 2):
            path.write_text(f"x={len(calls)}")
        return original(*args, **kwargs)

    monkeypatch.setattr(llm, "chat", update)
    assert run.run("Объясни код") == "Ответ"
    assert calls[1][0][-1]["content"].startswith("Error:")
    assert calls[2][0][-1]["content"] == "1: x=1"
    assert calls[3][0][-1]["content"] == "1: x=2"


def test_read_cut_middle_and_new_lines(project, monkeypatch):
    (project.workspace.root / "app.py").write_text(("x" * 90 + "\n") * 170)
    calls = backend(monkeypatch, read_range(), read_range(start=80, end=81),
                    read_range(start=160, end=161), "Ответ")
    assert project.command("/review Разбери код") == "Ответ"
    assert "80: " not in calls[1][0][-1]["content"]
    assert "80: " in calls[2][0][-1]["content"]
    assert "161: " in calls[3][0][-1]["content"]


def test_sliding_windows_stop(project, monkeypatch):
    (project.workspace.root / "app.py").write_text("x\n" * 80)
    calls = backend(monkeypatch, *(read_range(start=i, end=i+49) for i in range(1, 4)), "Ответ")
    assert project.command("/review Разбери код") == "Ответ"
    assert not calls[-1][1]


def test_xml_retry_and_example(project, monkeypatch):
    xml = "<tool_call>\n<function=read_code>\n</function>\n</tool_call>"
    calls = backend(monkeypatch, xml, xml)
    assert "разметку" in project.command("/review Разбери код")
    assert project.exit_code == 1 and not calls[1][1]
    example = "Пример разметки " + xml
    backend(monkeypatch, xml, example)
    assert project.ask("Объясни XML") == example
    assert project.exit_code == 0


def test_single_read_needs_evidence_and_recovers_from_markup(project, monkeypatch):
    calls = backend(monkeypatch, "Без чтения", read_range(), "<tool_call>bad</tool_call>", "Ответ")
    assert project.command("/review Вызови read_code ровно один раз") == "Ответ"
    assert [t["function"]["name"] for t in calls[0][1]] == ["read_code"]
    assert not calls[-1][1] and not calls[-2][1]


def test_read_progress_forgets_compacted_lines(project):
    run = CodingRun(project, "review", Profile("ollama", "fake"))
    args = {"path": "app.py"}
    run.reads.record("one", "app.py", run.digest("app.py"), "1: x=1")
    assert run.reads.duplicate(project.workspace, args)
    run.reads.observe([dict(role="tool", name="read_code", tool_call_id="one",
                            content="1: x\n[...truncated]")])
    assert not run.reads.duplicate(project.workspace, args)


def test_single_read_batch_preserves_call_ids(project, monkeypatch):
    messages_sent = []
    performed = []
    project.notify = performed.append

    def chat(messages, tools, options, profile):
        messages_sent.append(messages)
        raw = SimpleNamespace(content="Ответ", tool_calls=[])
        if tools:
            for index, action in enumerate([read_range(), read_range(start=1)]):
                name, args = action
                fn = SimpleNamespace(name=name, arguments=json.dumps(args))
                raw.tool_calls.append(SimpleNamespace(id=str(index), function=fn))
        return llm._response(raw, len(messages), "fake")

    monkeypatch.setattr(llm, "chat", chat)
    assert project.command("/review Вызови read_code один раз") == "Ответ"
    assert performed == ["read_code app.py"]
    assert [m["tool_call_id"] for m in messages_sent[-1] if m["role"] == "tool"] == ["0", "1"]


def test_single_read_requires_correct_file_and_range(project, monkeypatch):
    (project.workspace.root / "app.py").write_text("x=1\n# unrelated tail\n")
    performed = []
    project.notify = performed.append
    calls = backend(monkeypatch, read_range(start=1, end=20), read_range(start=1, end=1), "Ответ")
    assert project.command("/review Вызови read_code ровно один раз для app.py со строк 1 по 1") == "Ответ"
    assert performed == ["read_code app.py"]
    assert "unrelated tail" not in str(calls)
    assert calls[-1][2]["temperature"] == 0.0
    assert "Запрошен app.py" in calls[1][0][-1]["content"]
    assert calls[2][0][-2]["content"] == "1: x=1"


def test_failed_single_read_does_not_repeat(project, monkeypatch):
    calls = backend(monkeypatch, ("read_code", {"path": "missing.py", "end": 5}))
    reply = project.command("/review Вызови read_code ровно один раз для missing.py со строк 1 по 5")
    assert "Файл не найден" in reply and project.exit_code == 1
    assert len(calls) == 1


def test_alternating_search_and_read_repeated_evidence(project, monkeypatch):
    calls = backend(monkeypatch, read_range(), ("search_code", {"query": "absent1"}),
                    read_range(), ("search_code", {"query": "absent2"}), "Итог")
    assert project.command("/review Проверь код") == "Итог"
    assert not calls[-1][1]


def test_skipped_duplicate_does_not_hide_error(project, monkeypatch):
    backend(monkeypatch, read_range(), ("read_code", {"path": "missing.py"}), read_range(), "Итог")
    assert "missing.py" in project.command("/review Проверь код")
    assert project.exit_code == 1


def test_fenced_tool_call_is_not_a_success(project, monkeypatch):
    markup = "```xml\n<tool_call>bad</tool_call>\n```"
    backend(monkeypatch, markup, markup)
    assert "разметку" in project.command("/review Проверь код")
    assert project.exit_code == 1


def test_batch_failure_only_skips_remainder_and_later_success_clears_block(project, monkeypatch):
    recorded = []
    sent = []
    project.notify = recorded.append
    batches = iter([
        [("read_code", {"path": "missing.py"}), read_range()],
        [read_range()],
        [],
    ])

    def chat(messages, tools, options, profile):
        sent.append(messages)
        raw = SimpleNamespace(content="Ответ", tool_calls=[])
        for index, (name, args) in enumerate(next(batches)):
            fn = SimpleNamespace(name=name, arguments=json.dumps(args))
            raw.tool_calls.append(SimpleNamespace(id=f"{len(sent)}-{index}", function=fn))
        return llm._response(raw, len(messages), "fake")

    monkeypatch.setattr(llm, "chat", chat)
    assert project.command("/review Объясни код") == "Ответ"
    assert recorded == ["read_code missing.py", "read_code app.py"]
    assert "Предыдущий вызов" in sent[1][-1]["content"]
    assert sent[2][-1]["content"] == "1: x=1"


def test_repeat_limits_distinguish_reads_tests_and_applied_edits(project):
    from chloe.coding.project import Declined

    run = CodingRun(project, "build", Profile("ollama", "fake"))
    read = ("read_code", "{}")
    tests = ("run_tests", "{}")
    edit_key = ("edit_code", "{}")
    run.calls[read] = 10
    assert not run._check_repeat(read)
    run.calls[edit_key] = 3
    with pytest.raises(ValueError, match="Повтор без прогресса"):
        run._check_repeat(edit_key)
    run.applied.add(edit_key)
    assert run._check_repeat(edit_key)
    run.test_count = 1
    run.calls[tests] = 5
    assert not run._check_repeat(tests)
    run.calls[tests] += 1
    with pytest.raises(Declined):
        run._check_repeat(tests)


def test_review_can_quote_creation_fields_without_claiming_a_write(project, monkeypatch):
    sql = "created REAL NOT NULL, updated REAL NOT NULL"
    (project.workspace.root / "schema.sql").write_text(sql)
    answer = "SQLite. Поля `created` и `updated`:\n```sql\n" + sql + "\n```"
    calls = backend(monkeypatch, ("read_code", {"path": "schema.sql"}), answer)
    assert project.command("/review Покажи схему из schema.sql") == answer
    assert not project.exit_code and len(calls) == 2


@pytest.mark.parametrize(
    "answer,reason",
    [
        ("", "пустой ответ"),
        ("I created a file.", "изменения файлов"),
        ("```py\nI created a file.\n```", "изменения файлов"),
        ("Тесты прошли", "запуск тестов"),
    ],
)
def test_reason_for_rejected_review_answer(project, monkeypatch, answer, reason):
    backend(monkeypatch, read_range(end=1), answer)
    report = project.command("/review Вызови read_code один раз для app.py со строк 1 по 1")
    assert project.exit_code and reason in report


def test_empty_api_answer_suggests_local_mode(project, monkeypatch):
    monkeypatch.setattr(project, "profile", lambda: Profile("zai", "fake"))
    backend(monkeypatch, read_range(end=1), "")
    report = project.command("/review Вызови read_code один раз для app.py со строк 1 по 1")
    assert project.exit_code and "/local" in report and "/api" not in report


def test_repeated_search_skips_only_visible_unchanged_scope(project, monkeypatch):
    done = []
    project.notify = done.append
    search = ("search_code", {"query": "x=1"})
    alternate = ("search_code", {"query": "X=1", "folder": "."})
    calls = backend(monkeypatch, search, alternate, search, "Нашёл в app.py.")
    assert project.command("/review Найди x=1") == "Нашёл в app.py."
    assert len(done) == 1 and "x=1" in done[0] and not calls[-1][1]


def test_changed_search_scope_is_not_a_duplicate(project, monkeypatch):
    done = []
    project.notify = done.append
    search = ("search_code", {"query": "xyz"})

    def steps():
        yield search
        (project.workspace.root / "new.py").write_text("xyz = 1")
        yield search
        yield "Есть совпадения."

    stream = steps()

    def chat(messages, tools, options, profile):
        action = next(stream)
        if isinstance(action, str):
            assert "new.py:1:xyz" in str(messages)
            return llm._response(SimpleNamespace(content=action), len(messages), "fake")
        name, args = action
        fn = SimpleNamespace(name=name, arguments=json.dumps(args))
        return llm._response(
            SimpleNamespace(content="", tool_calls=[SimpleNamespace(function=fn)]), len(messages), "fake"
        )

    monkeypatch.setattr(llm, "chat", chat)
    assert project.command("/review Найди xyz") == "Есть совпадения."
    assert len(done) == 2


def test_agent_sees_verification_tool_without_receiving_the_local_command(project, monkeypatch):
    project.test_command = [sys.executable, "-c", "print('private-fake-command')"]
    calls = backend(monkeypatch, edit(), ("run_tests", {}), "Проверила")
    report = project.ask("Исправь app.py")
    assert not project.exit_code and "exit=0" in report
    edit_report = calls[1][0][-1]["content"]
    assert "run_tests" in edit_report and "private-fake-command" not in edit_report
