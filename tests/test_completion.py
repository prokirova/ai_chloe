"""Multi-step requests: 'save the result to X' must really end with a write attempt for X."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import dave.agent as agent_mod
import dave.llm as llm
import dave.tools as tools_module
from dave.agent import Agent
from dave.reporting import attempted, requested_files


@pytest.mark.parametrize("text, expected", [
    ("Сохрани результат в event_loop.md.", ["event_loop.md"]),
    ("Найди определение. Сохрани результат в event_loop.md", ["event_loop.md"]),
    ("save the answer to notes.txt please", ["notes.txt"]),
    ("запиши итог в ~/Desktop/report.json", ["report.json"]),
    ("Создай файл a.md и сохрани копию в b.txt", ["a.md", "b.txt"]),
    ("прочитай notes.md и расскажи, что там", []),          # reading is not saving
    ("что такое .md файл?", []),
    ("создай файл с заметками", []),                        # no file name given
    ("", []),
])
def test_requested_files(text, expected):
    assert requested_files(text) == expected


def test_attempted_matches_by_file_name_even_when_declined():
    assert attempted("event_loop.md", [("declined", "/home/k/DaveWorkspace/event_loop.md")])
    assert attempted("event_loop.md", [("created", "/w/Event_Loop.md")])
    assert not attempted("event_loop.md", [("created", "/w/other.md")])
    assert not attempted("event_loop.md", [])


def call(name, **args):
    return NS(function=NS(name=name, arguments=args))


def reply(content="", calls=None):
    return NS(message=NS(content=content, tool_calls=calls))


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = home / "workspace"
    ws.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", ws)
    return NS(agent=Agent(), ws=ws, session=tmp_path.name, monkeypatch=monkeypatch, seen=[])


def script(env, *replies):
    it = iter(replies)

    def fake_chat(**kw):
        env.seen.append(kw)
        return next(it)

    env.monkeypatch.setattr(llm, "ollama", NS(chat=fake_chat))


TASK = "Объясни, что такое event loop одним предложением. Сохрани результат в event_loop.md."


def test_skipped_save_step_is_noticed_and_completed(env):
    script(
        env,
        reply("Event loop управляет асинхронными задачами."),             # answers, "forgets" to save (the real log)
        reply("", [call("write_file", path="event_loop.md", content="Event loop управляет задачами.")]),
        reply("Готово."),
    )

    answer = env.agent.run(TASK, env.session, confirm=lambda q: True)

    assert (env.ws / "event_loop.md").read_text(encoding="utf-8") == "Event loop управляет задачами."
    assert "✅ Файл создан" in answer
    assert "⚠️" not in answer


def test_save_step_that_never_happens_is_flagged(env):
    script(env, *[reply("Event loop управляет асинхронными задачами.")] * 3)

    answer = env.agent.run(TASK, env.session, confirm=lambda q: True)

    assert "Файл не был сохранён: event_loop.md" in answer
    assert not (env.ws / "event_loop.md").exists()


def test_declined_save_is_not_nagged_again(env):
    script(
        env,
        reply("", [call("write_file", path="event_loop.md", content="x")]),
        reply("Не сохранил, вы отказали."),
    )

    answer = env.agent.run(TASK + " Сначала попроси подтверждение.", env.session, confirm=lambda q: False)

    assert "Запись отменена" in answer
    assert len(env.seen) == 2          # no extra nudge round after an explicit refusal


def test_request_without_a_file_name_is_untouched(env):
    script(env, reply("Event loop управляет задачами."))

    assert env.agent.run("Что такое event loop?", env.session) == "Event loop управляет задачами."


def test_thinking_gets_a_bigger_answer_budget(env):
    script(env, reply("ok"), reply("ok"))

    env.monkeypatch.setattr(agent_mod, "THINK", False)
    env.agent.run("привет", env.session)
    env.monkeypatch.setattr(agent_mod, "THINK", True)
    env.agent.run("привет", env.session)

    no_think, think = env.seen[0]["options"]["num_predict"], env.seen[1]["options"]["num_predict"]
    assert think >= 2048 and think > no_think
