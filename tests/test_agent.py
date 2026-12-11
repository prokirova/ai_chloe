"""Agent loop tests with a scripted fake model (no Ollama needed)."""
import inspect
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import dave.agent as agent_mod
import dave.llm as llm
import dave.tools as tools_module
from dave.agent import NUDGE, SYSTEM, Agent
from dave import apps
from dave.tools import SCHEMAS, Tools


def call(name, **args):
    return NS(function=NS(name=name, arguments=args))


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


def test_write_is_executed(env, monkeypatch):
    script(monkeypatch, reply("", [call("write_file", path="a.txt", content="hi")]), reply("Готово."))

    answer = env.agent.run("create a.txt", env.session, confirm=lambda q: True)

    assert answer.startswith("✅ Файл создан:")
    assert answer.endswith("Готово.")
    assert (env.workspace / "a.txt").read_text() == "hi"


def test_declined_write_changes_nothing(env, monkeypatch):
    seen = script(monkeypatch, reply("", [call("write_file", path="a.txt", content="hi")]), reply("Отменено."))

    env.agent.run("create a.txt", env.session, confirm=lambda q: False)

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
