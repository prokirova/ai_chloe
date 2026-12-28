"""Model context must respect corrections, removals and server session boundaries."""

import json
import os
import subprocess
import sys
import uuid

import pytest

from chloe import memory
from chloe.agent import Agent
from chloe.tools import Tools


@pytest.fixture
def session():
    sid = "api:" + uuid.uuid4().hex
    with memory.isolated(sid):
        yield sid
    memory.remove_session(sid)


def test_forget_hides_source_and_echo_without_rewriting_history(session):
    memory.add(session, "user", "Отдельный проект Маяк")
    mid = memory.add(session, "user", "Запомни мой курс GK-743")
    memory.remember("Название курса в университете — GK-743", message_id=mid)
    memory.add(session, "assistant", "Запомнила значение GK-743.")
    memory.add(session, "user", "Другой вопрос")
    memory.add(session, "assistant", "Продолжим работу")
    history = memory.history(session)
    assert memory.forget(memory.facts()[0][0])
    assert not memory.facts() and memory.history(session) == history
    assert "GK-743" not in str(memory.recent(session))
    assert "Маяк" in str(memory.recent(session))
    assert not memory.search("GK-743", session)
    assert "GK-743" not in Agent()._system("курс")
    memory.reset(session)
    memory.add(session, "user", "Новое сообщение")
    assert memory.recent(session)[0]["content"] == "Новое сообщение"


def test_repeated_fact_is_deduplicated_and_explicit_change_replaces_only_its_subject(session):
    memory.remember("Мой любимый цвет — синий.")
    memory.remember("  МОЙ   любимый цвет — синий! ")
    memory.remember("Любимый цвет друга — красный")
    memory.remember("Любимый фильм — Дюна")
    assert len(memory.facts()) == 3
    tool = Tools()
    tool.session = session
    tool.message_id = memory.add(session, "user", "Обнови факт, мой любимый цвет теперь зелёный.")
    assert tool.remember("Мой любимый цвет — зелёный") == "Saved."
    assert len(memory.facts()) == 3
    assert "зелёный" in str(memory.facts())
    assert "Дюна" in str(memory.facts()) and "красный" in str(memory.facts())
    assert not memory.search("синий", session)
    assert memory.search("зеленый")[0][0] == "fact"


def test_new_fact_cannot_displace_unrelated_information(session):
    memory.remember("У меня два питомца")
    mid = memory.add(session, "user", "Запомни, теперь я занимаюсь танцами")
    memory.remember("Занимаюсь танцами", message_id=mid)
    assert len(memory.facts()) == 2
    assert memory.search("питомца", session)
    with pytest.raises(ValueError):
        memory.remember("   ")


def test_old_messages_with_same_value_in_other_session_stay_visible(session):
    memory.add(session, "user", "Код LAB-723")
    memory.remember("Код LAB-723")
    number = memory.facts()[0][0]
    with memory.isolated("api:other-lab"):
        memory.add("api:other-lab", "user", "Код LAB-723")
        assert not memory.forget(number)
    try:
        assert memory.forget(number)
        assert not memory.search("LAB-723", session)
        with memory.isolated("api:other-lab"):
            assert memory.search("LAB-723", "api:other-lab")
    finally:
        memory.remove_session("api:other-lab")


def test_memory_reopens_after_process_restart(tmp_path):
    env = dict(
        os.environ,
        CHLOE_HOME=str(tmp_path / "data"),
        CHLOE_WORKDIR=str(tmp_path / "work"),
        PYTHON_DOTENV_DISABLED="1",
        PYTHONIOENCODING="utf-8",
    )

    def run(body):
        return subprocess.check_output(
            [sys.executable, "-c", "from chloe import memory; " + body], env=env, encoding="utf-8", timeout=15
        ).strip()

    run("memory.add('cli','user','курс А-444');memory.remember('курс А-444')")
    assert "А-444" in run("print(memory.facts())")
    assert run("print(memory.forget(1))") == "True"
    result = run(
        "import json;print(json.dumps([memory.facts(),memory.search('А-444','cli'),memory.recent('cli')]))"
    )
    assert json.loads(result) == [[], [], []]


def test_natural_forget_never_deletes_without_confirm_or_while_ambiguous(session):
    from chloe.core import respond

    agent = Agent()
    memory.remember("Я учусь в техническом университете.")
    question = "Забудь информацию об университете"
    respond(agent, question, session, lambda _: False)
    assert agent.exit_code and memory.facts()
    memory.remember("Университет рядом с парком.")
    result = respond(agent, question, session, lambda _: pytest.fail("ambiguous"))
    assert "/forget" in result and len(memory.facts()) == 2
    memory.forget(memory.facts()[-1][0])
    assert "удалён" in respond(agent, question, session, lambda _: True)
    assert not agent.exit_code and not memory.facts()


def test_outdated_forget_confirmation_cannot_remove_another_fact(session):
    memory.remember("Гамма")
    number, value = memory.facts()[0]
    assert memory.forget(number)
    memory.remember("Сигма")
    assert not memory.forget(number, expected=value)
    assert memory.facts()[0][1] == "Сигма"


def test_forget_blocks_later_repetition_of_private_identifier(session):
    memory.remember("Номер пропуска пользователя KP-408")
    memory.add(session, "user", "Напомни номер")
    memory.add(session, "assistant", "KP-408")
    assert memory.forget(memory.facts()[0][0])
    assert not memory.search("KP-408", session)
    assert "KP-408" not in str(memory.recent(session, include_start=True))


@pytest.mark.parametrize(
    ("invalid", "expected"),
    [
        ("\ud800", "�"),
        ("Речь \udfff", "Речь �"),
        ("\ud83d\ude80", "🚀"),
        ("\udcd1\udc91", "ё"),
    ],
)
def test_invalid_terminal_text_does_not_break_sqlite(session, invalid, expected):
    assert memory.clean(invalid) == expected
    memory.add(session, "user", invalid)
    assert memory.recent(session)[-1]["content"] == expected
