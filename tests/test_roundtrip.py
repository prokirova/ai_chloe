"""The scenario from the roadmap: create event_loop.md, read it back, verify the content."""
from pathlib import Path

import chloe.tools as tools_module
from chloe.reporting import classify
from chloe.tools import Tools

CONTENT = "# Event loop\n\nThe event loop runs asynchronous tasks and callbacks.\n"


def make(tmp_path, monkeypatch):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", workspace)
    tools = Tools()
    tools.confirm = lambda q: True
    return tools, workspace


def test_create_list_read_back_and_verify(tmp_path, monkeypatch):
    tools, ws = make(tmp_path, monkeypatch)

    status, path = classify(tools.write_file("event_loop.md", CONTENT))

    assert status == "created"
    assert Path(path) == ws / "event_loop.md"
    assert "event_loop.md" in tools.list_dir(".")
    assert tools.read_file("event_loop.md") == CONTENT          # byte-for-byte what was requested
    assert (ws / "event_loop.md").read_text(encoding="utf-8") == CONTENT


def test_unicode_survives_the_roundtrip(tmp_path, monkeypatch):
    tools, _ = make(tmp_path, monkeypatch)
    text = "Привет, мир! 🌍\n"

    tools.write_file("ru.txt", text)

    assert tools.read_file("ru.txt") == text


def test_append_then_read_shows_both_parts(tmp_path, monkeypatch):
    tools, _ = make(tmp_path, monkeypatch)
    tools.write_file("n.md", "one\n")

    tools.append_file("n.md", "two\n")

    assert tools.read_file("n.md") == "one\ntwo\n"
