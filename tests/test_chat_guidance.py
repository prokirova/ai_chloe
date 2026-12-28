"""Ordinary CLI and Telegram turns must distinguish advice from an action report."""

from types import SimpleNamespace as NS

import pytest

from chloe import agent, cli, llm, memory, telegram_bot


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
    from chloe.platform.service import Platform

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


@pytest.mark.parametrize(
    "reply",
    [
        "Меня зовут Chloe. Кира создала меня.",
        "Я Хлоя. Я была создана Кирой.",
        "Меня создала Кира.",
        "I'm Chloe. I was created by Kira.",
    ],
)
def test_author_attribution_is_not_a_completed_action(chat, reply):
    assert chat.ask("Как тебя зовут и кто тебя создал?", reply) == reply
    assert len(chat.calls) == 1 and not chat.agent.exit_code


@pytest.mark.parametrize(
    "reply",
    [
        "Кира создала меня. Я записала данные.",
        "Я была создана Кирой, а копия создана в каталоге.",
        "I was created by Kira. File created by Kira.",
        "Меня создала Кира. Каталог удалён.",
    ],
)
def test_author_attribution_does_not_hide_unverified_work(reply):
    assert agent.claims_action(reply)


def test_author_question_distinguishes_the_developer_from_the_user(chat):
    result = chat.ask("Кто тебя разработал?", "Мой автор — Кира.")
    assert result == "Мой автор — Кира."
    assert "developer's role and name" in chat.calls[0]["messages"][0]["content"]


def test_retry_for_a_chat_answer_does_not_turn_it_into_instructions(chat):
    result = chat.ask("Как тебя зовут?", "Я открыла файл.", "Меня зовут Хлоя.")
    assert result == "Меня зовут Хлоя."
    assert len(chat.calls) == 2 and not any(item["tools"] for item in chat.calls)
    assert "asked for instructions" not in chat.calls[-1]["messages"][-1]["content"]


def test_teaching_prompt_describes_the_concept_before_the_example(chat):
    answer = "Медиана — центральное значение упорядоченного ряда. Для 3, 5, 9 это 5."
    assert chat.ask("Объясни медиану на примере чисел 3, 5, 9.", answer) == answer
    request = chat.calls[0]
    assert not request["tools"]
    assert "definition" in request["messages"][0]["content"]


def test_draft_starts_with_requested_content_without_executing_tools(chat):
    answer = "День 1. Циклы. День 2. Практика."
    assert chat.ask("Набросай план изучения циклов на два дня.", answer) == answer
    request = chat.calls[0]
    assert not request["tools"]
    assert "requested draft" in request["messages"][0]["content"]
    assert "рада знакомству" not in request["messages"][0]["content"].lower()


def test_draft_plus_external_action_does_not_force_chat():
    from chloe.intent import conversation_instruction
    assert not conversation_instruction("Составь план и сохрани его в мой план.txt", [])


def test_request_for_a_saved_example_still_allows_tools():
    from chloe.intent import conversation_instruction
    assert not conversation_instruction("Объясни цикл на примере и запиши ответ в cycle.md", [])


@pytest.mark.parametrize("partial", ["Меня зовут Хлоя.", "I'm Chloe."])
def test_name_request_in_two_languages_keeps_both_spellings(chat, partial):
    answer = chat.ask("Как тебя зовут на русском и на английском?", partial)
    assert "Хлоя" in answer and "Chloe" in answer and not chat.agent.exit_code


def test_translating_another_persons_name_never_inserts_the_assistants_name():
    from chloe.intent import format_reply
    text = "Как пишется по-русски и на английском имя Анна?"
    assert format_reply(text, "Анна / Anna") == "Анна / Anna"


def test_greeting_agrees_with_chloe_in_saved_dialog(chat):
    reply = chat.ask("Меня зовут Вера. В память не сохраняй.", "Привет, Вера! Рад знакомству.")
    assert reply == "Привет, Вера! Рада знакомству."


def test_introduction_does_not_override_translations_quotes_or_actions():
    from chloe.intent import conversation_instruction, format_reply

    assert "English" in conversation_instruction("Hello, my name is Jeremy. Don't save this.", [])
    assert not conversation_instruction("Меня зовут Павел. Создай файл notes.txt", [])
    assert format_reply("Привет", "Я готов помочь") == "Я готова помочь"
    assert format_reply("Привет", "«Рад знакомству»") == "«Рад знакомству»"
    assert format_reply("Я переводчик. Переведи I am happy to help.", "Рад помочь") == "Рад помочь"
    assert format_reply("Моё имя Лев. Напиши от моего лица.", "Рад знакомству") == "Рад знакомству"
