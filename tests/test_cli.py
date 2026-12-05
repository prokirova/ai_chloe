import builtins

import pytest

import dave.cli as cli


class FakeAgent:
    def __init__(self):
        self.requests = []

    def run(self, text, session, confirm):
        self.requests.append(text)
        return "ok"


def run_cli(monkeypatch, lines):
    agent = FakeAgent()
    monkeypatch.setattr(cli, "Agent", lambda: agent)
    it = iter(lines)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(it))
    cli.main()
    return agent.requests


def test_multi_collects_lines_into_one_request(monkeypatch):
    requests = run_cli(monkeypatch, [
        "/multi", "Открой документацию.", "Найди определение.", "Сохрани в a.md.", "/send", "/quit",
    ])

    assert requests == ["Открой документацию.\nНайди определение.\nСохрани в a.md."]


def test_multi_can_be_cancelled(monkeypatch):
    assert run_cli(monkeypatch, ["/multi", "что-то", "/cancel", "/quit"]) == []


def test_single_line_still_works(monkeypatch):
    assert run_cli(monkeypatch, ["привет", "/quit"]) == ["привет"]
