
from pathlib import Path

import dave.tools as tools_module
from dave.tools import Tools


def make_tools(tmp_path, monkeypatch):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", workspace)

    tools = Tools()
    tools.confirm = lambda question: True

    return tools, workspace


def test_read_file_reports_truncation_and_reads_unicode_tail(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "long.txt"
    path.write_text("Длинная строка\n" * 900 + "Код проверки: CHLOE-4827\n", encoding="utf-8-sig")

    assert "tail_lines" in tools.read_file(path.name)
    assert tools.read_file(path.name, tail_lines=1) == "Код проверки: CHLOE-4827\n"
    assert tools.read_file(path.name, tail_lines=0).startswith("Error:")
    long_tail = tools.read_file(path.name, tail_lines=2)
    assert long_tail == "Длинная строка\nКод проверки: CHLOE-4827\n"


def test_write_file_creates_file(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)

    result = tools.write_file("notes.txt", "Hello")

    assert (workspace / "notes.txt").read_text() == "Hello"
    assert "created" in result.lower()


def test_write_file_overwrites_only_after_confirmation(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "notes.txt"
    path.write_text("Old text")

    tools.confirm = lambda question: False
    result = tools.write_file("notes.txt", "New text")

    assert path.read_text() == "Old text"
    assert "declined" in result.lower()


def test_append_file_preserves_previous_content(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "notes.txt"
    path.write_text("First line\n")

    result = tools.append_file("notes.txt", "Second line\n")

    assert path.read_text() == "First line\nSecond line\n"
    assert "appended" in result.lower()


def test_append_file_does_not_create_missing_file(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)

    result = tools.append_file("missing.txt", "Hello")

    assert not (workspace / "missing.txt").exists()
    assert "does not exist" in result.lower()


def test_append_file_respects_confirmation(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "notes.txt"
    path.write_text("Original")

    tools.confirm = lambda question: False
    tools.require_confirmation = True
    result = tools.append_file("notes.txt", " extra")

    assert path.read_text() == "Original"
    assert "declined" in result.lower()
