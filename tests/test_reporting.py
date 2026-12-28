from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import chloe.llm as llm
import chloe.tools as tools_module
from chloe import memory
from chloe.agent import Agent
from chloe.reporting import classify, compose
from chloe.tools import Tools


@pytest.fixture
def real_tools(tmp_path, monkeypatch):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", workspace)
    tools = Tools()
    tools.confirm = lambda q: True
    return tools, workspace


# --- classify() must stay in sync with the REAL tool messages ---------------------------------

def test_classify_matches_real_tool_results(real_tools):
    tools, ws = real_tools

    assert classify(tools.write_file("a.txt", "x")) == ("created", str(ws / "a.txt"))
    assert classify(tools.write_file("a.txt", "y")) == ("overwritten", str(ws / "a.txt"))
    assert classify(tools.append_file("a.txt", "z")) == ("appended", str(ws / "a.txt"))

    tools.require_confirmation = True
    tools.confirm = lambda q: False
    assert classify(tools.write_file("b.txt", "x")) == ("declined", str(ws / "b.txt"))
    assert classify(tools.append_file("a.txt", "x")) == ("declined", str(ws / "a.txt"))

    tools.confirm = lambda q: True
    status, detail = classify(tools.append_file("missing.txt", "x"))
    assert status == "error" and "does not exist" in detail


def test_unknown_result_is_treated_as_error():
    assert classify("something unexpected")[0] == "error"


# --- compose() --------------------------------------------------------------------------------

def test_no_file_ops_leaves_reply_untouched():
    assert compose("Привет!", []) == "Привет!"


def test_success_report_comes_first_then_model_text():
    out = compose("Сохранил для вас.", [("created", "/w/a.txt")])
    assert out.splitlines()[0] == "✅ Файл создан: /w/a.txt"
    assert out.endswith("Сохранил для вас.")


def test_declined_report_replaces_a_lying_model():
    out = compose("Файл успешно создан!", [("declined", "/w/a.txt")])
    assert "Запись отменена" in out
    assert "успешно" not in out


def test_error_report_replaces_a_lying_model():
    out = compose("Готово, всё записано.", [("error", "file does not exist")])
    assert out.startswith("❌")
    assert "Готово" not in out


def test_harmless_model_text_is_kept_after_a_refusal():
    out = compose("Хотите, чтобы я попробовал другой путь?", [("declined", "/w/a.txt")])
    assert "Запись отменена" in out
    assert "другой путь" in out


# --- end to end through the agent -------------------------------------------------------------

def call(name, **args):
    return NS(function=NS(name=name, arguments=args))


def reply(content="", calls=None):
    return NS(message=NS(content=content, tool_calls=calls))


@pytest.fixture
def env(real_tools, tmp_path, monkeypatch):
    tools, ws = real_tools
    agent = Agent()
    return NS(agent=agent, ws=ws, session=tmp_path.name, monkeypatch=monkeypatch)


def script(monkeypatch, *replies):
    it = iter(replies)
    monkeypatch.setattr(llm, "ollama", NS(chat=lambda **kw: next(it)))


def test_model_lies_after_declined_write(env):
    script(env.monkeypatch, reply("", [call("write_file", path="a.txt", content="hi")]), reply("Файл создан!"))

    answer = env.agent.run("Create a.txt, but ask for permission first", env.session, confirm=lambda q: False)

    assert "Запись отменена" in answer
    assert "Файл создан!" not in answer
    assert not (env.ws / "a.txt").exists()
    assert memory.recent(env.session)[-1]["content"] == answer  # history keeps the truth, not the lie


def test_error_is_reported_even_if_model_says_done(env):
    script(env.monkeypatch, reply("", [call("append_file", path="nope.txt", content="x")]), reply("Готово, дописал."))

    answer = env.agent.run("append", env.session, confirm=lambda q: True)

    assert answer.startswith("❌")
    assert "Готово" not in answer


@pytest.mark.parametrize("explicit, allowed", [(False, False), (True, True), (True, False)])
def test_excel_cell_edit_reports_actual_outcome(env, explicit, allowed):
    from openpyxl import Workbook, load_workbook

    path = env.ws / "budget.xlsx"
    workbook = Workbook()
    workbook.active["A1"] = "keep"
    sheet = workbook.create_sheet("Budget")
    sheet["B2"] = 10
    sheet["C2"] = "=B2*2"
    workbook.save(path)
    workbook.close()
    original = path.read_bytes()

    script(
        env.monkeypatch,
        reply("", [call("write_cell", path=path.name, cell="B2", value=42, sheet="Budget")]),
        reply("Я изменил ячейку."),
    )
    prompts = []
    request = "Поставь 42 в Budget!B2 в budget.xlsx"
    if explicit:
        request += ". Сначала спроси моего разрешения."

    def confirm(question):
        prompts.append(question)
        return allowed

    answer = env.agent.run(request, env.session, confirm=confirm)

    assert len(prompts) == int(explicit)
    assert str(path) in answer
    if allowed or not explicit:
        assert answer.startswith("✅ Ячейка обновлена")
        workbook = load_workbook(path)
        try:
            assert workbook["Budget"]["B2"].value == 42
            assert workbook["Budget"]["C2"].value == "=B2*2"
            assert workbook.active["A1"].value == "keep"
        finally:
            workbook.close()
    else:
        assert answer.startswith("⛔ Запись отменена")
        assert "Я изменил" not in answer
        assert path.read_bytes() == original


def test_read_only_request_is_untouched(env):
    (env.ws / "n.txt").write_text("hello")
    script(env.monkeypatch, reply("", [call("read_file", path="n.txt")]), reply("В файле написано: hello"))

    assert env.agent.run("read n.txt", env.session) == "В файле написано: hello"


def test_step_limit_still_reports_real_writes(env):
    endless = reply("", [call("write_file", path="a.txt", content="hi")])
    script(env.monkeypatch, *([endless] * 30))

    answer = env.agent.run("loop", env.session, confirm=lambda q: True)

    assert "лимит шагов" in answer
    assert "✅" in answer


def test_verified_report_already_contains_a_bare_write_acknowledgement():
    from chloe.reporting import compose

    ops = [("created", "test.txt")]
    assert compose("Сохранил.", ops) == compose("", ops)
    assert "Я сохранила два раздела." in compose("Я сохранила два раздела.", ops)
    assert compose("Он сохранил файл.", []) == "Он сохранил файл."
