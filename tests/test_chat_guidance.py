"""Ordinary CLI and Telegram turns must distinguish advice from an action report."""

from types import SimpleNamespace as NS

import pytest

from dave import agent, cli, llm, memory, telegram_bot


@pytest.fixture(params=["cli", "telegram"])
def chat(request, monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    session = "cli" if request.param == "cli" else "tg617"
    memory.remove_session(session)
    instance = agent.Agent()
    monkeypatch.setattr(cli, "Agent", lambda: instance)
    monkeypatch.setattr(telegram_bot, "agent", instance)
    monkeypatch.setattr(telegram_bot, "remote", None)
    monkeypatch.setattr(telegram_bot, "projects", {})
    monkeypatch.setattr(instance, "_look_first", lambda *_: pytest.fail("unexpected screen read"))
    calls = []

    def ask(text, *answers):
        def fake(**kwargs):
            calls.append(kwargs)
            if len(calls) > len(answers):
                pytest.fail("unexpected retry")
            answer = answers[len(calls) - 1]
            return llm._response(NS(content=answer), len(calls), "fake")

        monkeypatch.setattr(agent, "llm_chat", fake)
        if request.param == "cli":
            lines = iter([text, "/quit"])
            monkeypatch.setattr("builtins.input", lambda _: next(lines))
            cli.main()
            reply = capsys.readouterr().out.split("Chloe > ")[-1].strip()
        else:
            reply = telegram_bot.dispatch(text, 617, "text", lambda _: pytest.fail("unexpected approval"))
        assert memory.recent(session) == [
            {"role": "user", "content": text},
            {"role": "assistant", "content": reply},
        ]
        assert not instance.operations
        return reply

    yield NS(ask=ask, calls=calls, agent=instance)
    memory.remove_session(session)


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "как поменять id бота в телеграмме",
            "ID назначается при создании бота. Уточните, вы хотите изменить имя или @username?",
        ),
        (
            "Как поменять ID бота в Telegram?",
            "Если бот уже создан, уточните, что вы хотите изменить. Откройте настройки и подтвердите выбор.",
        ),
        (
            "Подскажи, как поменять имя в приложении?",
            "Укажите новое имя и подтвердите изменение. Настройки будут сохранены.",
        ),
        ("Как сохранить файл notes.txt?", "Выберите «Сохранить как» и подтвердите выбор."),
        ("How do I change the bot name?", "Once you have created a bot, select it and confirm the new name."),
    ],
    ids=["bot-id", "condition", "desktop", "save-file", "english"],
)
def test_instructions_reach_chat_unchanged(chat, question, answer):
    assert chat.ask(question, answer) == answer
    assert len(chat.calls) == 1 and not chat.agent.exit_code
    assert not chat.calls[0]["tools"]


def test_ambiguous_bot_id_needs_clarification_first(chat):
    reply = chat.ask("поменять id бота в телеграмме")
    assert "?" in reply and "ID" in reply and "username" in reply
    assert not chat.calls and not chat.agent.exit_code


@pytest.mark.parametrize(
    "question",
    [
        "как поменять id бота в телеграмме",
        "Измени настройки",
        "Что с настройками?",
    ],
)
def test_unverified_change_is_never_reported_as_done(chat, question):
    claim = "Я уже изменил настройки."
    reply = chat.ask(question, claim, claim, claim)
    assert "Инструмент не вызывался" in reply and claim not in reply
    assert chat.agent.exit_code and len(chat.calls) == 3


def test_instructions_cannot_hide_a_later_false_claim(chat):
    question = "Как поменять ID бота?"
    claim = "Если бот уже создан, откройте настройки. Я уже поменял ваш ID."
    correction = "Я не менял настройки. Уточните, нужен числовой ID или имя?"
    assert chat.ask(question, claim, correction) == correction
    assert len(chat.calls) == 2 and not chat.agent.exit_code
    assert all(not call["tools"] for call in chat.calls)


@pytest.mark.parametrize(
    "reply",
    [
        "Для подтверждения нажмите «Готово».",
        "Нажмите **«Готово»**. Настройки пока не **изменены**.",
        "ID нельзя изменить после того, как бот создан.",
        "Настройки не изменены.",
        "Вы уже создали бота? Тогда выберите его в списке.",
        "The numeric ID cannot be changed after the bot is created.",
    ],
)
def test_non_assertions_reach_the_user(reply):
    assert not agent.claims_action(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Настройки изменены.",
        "Я уже сменила имя.",
        "Я уже _изменил_ настройки.",
        "ID обновлён.",
        "Я не открыл окно, но я уже изменил настройки.",
        "Если вы про настройки — я уже изменил их.",
        "I have already changed your settings.",
    ],
)
def test_completed_actions_still_require_evidence(reply):
    assert agent.claims_action(reply)


def test_unsolicited_tool_during_how_to_is_never_run(monkeypatch):
    instance = agent.Agent()
    monkeypatch.setattr(instance.tools, "write_file", lambda **kw: pytest.fail("unexpected write"))
    call = NS(function=NS(name="write_file", arguments={"path": "notes.txt", "content": "data"}))
    replies = iter([NS(content="", tool_calls=[call]), NS(content="Откройте редактор.")])
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: llm._response(next(replies), 1, "fake"))
    assert instance.run("Как сохранить файл notes.txt?", "advice-call") == "Откройте редактор."
    assert not instance.operations


def test_server_permission_policy_does_not_turn_advice_into_approval(monkeypatch, tmp_path):
    from dave.platform.service import Platform

    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    answer = "Имя выбирают при создании бота. Проверьте его и подтвердите выбор."
    monkeypatch.setattr(agent, "llm_chat", lambda **kw: llm._response(NS(content=answer), 1, "fake"))
    with Platform(path=tmp_path / "platform") as server:
        sid = server.create(model="ollama/local")["id"]
        job = server.submit(sid, text="Как поменять имя бота в приложении?")
        with server.changed:
            assert server.changed.wait_for(
                lambda: server.job(job["id"])["status"] in {"succeeded", "failed", "waiting_approval"}, 5
            )
        assert server.job(job["id"])["result"] == answer
        events, _ = server.events(jid=job["id"])
        assert sum(event["type"] == "model.started" for event in events) == 1
        assert not any(event["type"] == "tool.started" for event in events)
