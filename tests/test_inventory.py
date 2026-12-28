"""An inventory must not invent authorship or file creation dates."""

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from openpyxl import load_workbook

from chloe import agent, config, inventory, llm, memory, tools
from chloe.agent import Agent

REQUEST = (
    "Найди в рабочей папке созданные тобой тестовые файлы, составь таблицу с их названиями "
    "и назначением и сохрани её в inventory.xlsx. Ничего не удаляй."
)
ALL = "Составь таблицу всех файлов в рабочей папке и сохрани её в inventory.xlsx."


@pytest.fixture
def work(tmp_path, monkeypatch):
    root = tmp_path / "work"
    root.mkdir()
    monkeypatch.setattr(tools, "WORKDIR", root)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: pytest.fail("Inventory must run offline"))
    return root


def values(path):
    book = load_workbook(path, read_only=True)
    try:
        return list(book.active.values)
    finally:
        book.close()


def test_inventory_verifies_authorship_dates_and_test_purpose(work):
    t = tools.Tools()
    t.session = "mine"
    t.test_file = True
    t.write_file("demo.txt", "sample")
    t.append_file("demo.txt", " checked")
    t.write_table("demo.xlsx", ["Title"], [["example"]])
    t.write_cell("demo.xlsx", "A2", "modified")
    t.test_file = False
    t.write_file("ordinary.md", "notes")
    (work / "unknown.xlsx").write_text("foreign")
    (work / ".env").write_text("secret")
    t.session = "other"
    t.test_file = True
    t.write_file("unrelated.txt", "not this session")
    spy = Agent()
    result = spy.run(REQUEST, "mine")
    assert not spy.exit_code and "Строк с данными — 2." in result
    data = values(work / "inventory.xlsx")
    assert [r[0] for r in data[1:]] == ["demo.txt", "demo.xlsx"]
    for name, _, purpose, created, author in data[1:]:
        stamp = getattr((work / name).stat(), "st_birthtime", None)
        expected = (
            datetime.fromtimestamp(stamp, config.local_now().tzinfo).date().isoformat()
            if stamp
            else "Неизвестна"
        )
        assert expected == created
        assert "Тестов" in purpose and "Chloe" in author
    assert spy.trace == [("list_dir", True), ("write_table", True)]
    assert not memory.tasks("mine")


def test_inventory_from_unknown_legacy_files_never_fabricates_rows(work):
    (work / "budget_tracker.xlsx").write_bytes(b"old")
    (work / "chloe_tasks.xlsx").write_bytes(b"old")
    (work / "inventory.xlsx").write_bytes(b"previous")
    result = Agent().run(REQUEST, "no-legacy")
    assert "не записана" in result and "авторство" in result
    assert (work / "inventory.xlsx").read_bytes() == b"previous"
    assert "бюджет" not in result.lower()


def test_changed_and_overwritten_foreign_files_remain_unverified(work):
    t = tools.Tools()
    t.session = "replaced"
    t.confirm = lambda _: True
    t.test_file = True
    t.write_file("a.txt", "test")
    assert json.loads(t.file_info("a.txt"))["creator"]
    (work / "a.txt").write_text("changed by owner")
    assert json.loads(t.file_info("a.txt"))["creator"] is None
    t.write_file("a.txt", "replacement")
    assert json.loads(t.file_info("a.txt"))["creator"] is None
    assert "не записана" in Agent().run(REQUEST, t.session)
    assert not (work / "inventory.xlsx").exists()


def test_all_files_excludes_sensitive_paths_and_handles_unknown_dates(work, monkeypatch):
    (work / "notes.md").write_text("notes")
    (work / ".hidden").write_text("secret")
    (work / "archive.env").write_text("secret")
    (work / "=1+2.txt").write_text("text")
    (work / "sub").mkdir()
    original = tools.Tools.file_info

    def no_birth(self, path):
        return json.dumps({**json.loads(original(self, path)), "created": None})

    monkeypatch.setattr(tools.Tools, "file_info", no_birth)
    report = Agent().run(ALL, "all-files")
    assert "Строк с данными — 2." in report
    rows = values(work / "inventory.xlsx")[1:]
    assert {r[0] for r in rows} == {"notes.md", "'=1+2.txt"}
    assert all(r[-2:] == ("Неизвестна", "Не подтверждено") for r in rows)
    again = Agent().run(ALL, "all-files", lambda _: False)
    assert "отменена" in again and values(work / "inventory.xlsx")[1:] == rows


def test_explicit_test_file_survives_agent_restart(work, monkeypatch):
    def fake(**kw):
        if any(m["role"] == "tool" for m in kw["messages"]):
            return llm._response(NS(content="OK"), 2, "fake")
        fn = NS(name="write_file", arguments='{"path":"abc.txt","content":"1"}')
        return llm._response(NS(content="", tool_calls=[NS(function=fn)]), 1, "fake")

    monkeypatch.setattr(agent, "llm_chat", fake)
    sid = "agent-created"
    Agent().run("Создай тестовый файл abc.txt с числом 1", sid)
    memory.model(sid, "zai")
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: pytest.fail("no model calls"))
    assert "Строк с данными — 1." in Agent().run(REQUEST, sid)
    assert values(work / "inventory.xlsx")[1][0] == "abc.txt"
    memory.remove_session(sid)
    assert "не записана" in Agent().run(REQUEST, sid)


@pytest.mark.parametrize(
    "text",
    [
        "Не сохраняй таблицу файлов рабочей папки в demo.xlsx",
        "Прочитай список файлов рабочей папки в inventory.xlsx",
        "Что будет, если я попрошу создать таблицу файлов в рабочей папке и сохранить её в demo.xlsx?",
        "Составь таблицу файлов в рабочей папке и сохрани её в ../demo.xlsx",
        "Переведи: «Найди все файлы в рабочей папке, составь таблицу и сохрани её в inventory.xlsx».",
    ],
)
def test_inventory_needs_unambiguous_save_request(text):
    assert inventory.parse(text) is None
