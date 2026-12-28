import builtins

import pytest

import chloe.cli as cli


class FakeAgent:
    def __init__(self):
        self.requests = []

    def close(self):
        self.closed = True

    def run(self, text, session, confirm):
        self.requests.append(text)
        return "ok"


def run_cli(monkeypatch, lines):
    agent = FakeAgent()
    monkeypatch.setattr(cli, "Agent", lambda: agent)
    it = iter(lines)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(it))
    cli.main()
    assert agent.closed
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


def test_ctrl_c_at_prompt_cancels_input_and_stays_in_chat(monkeypatch):
    agent = FakeAgent()
    monkeypatch.setattr(cli, "Agent", lambda: agent)
    commands = iter([None, "привет", "/quit"])

    def read(prompt):
        command = next(commands)
        if command is None:
            raise KeyboardInterrupt
        return command

    monkeypatch.setattr(builtins, "input", read)
    cli.main()
    assert agent.requests == ["привет"]


@pytest.mark.parametrize("lines", [["quit"], [" /QUIT "], ["/multi", "x", "quit"]])
def test_quit_first_time(monkeypatch, lines):
    assert run_cli(monkeypatch, lines) == []


def test_quit_during_confirmation(monkeypatch):
    monkeypatch.setattr(FakeAgent, "run", lambda self, text, session, confirm: confirm("overwrite?"))
    assert run_cli(monkeypatch, ["request", "/quit"]) == []
