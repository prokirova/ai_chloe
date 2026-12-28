"""Conversation entry point used by CLI, Telegram and background workers."""

import re

from . import memory, models

COMMANDS = models.COMMANDS | {"/tasks", "/resume", "/discard", "/hardware", "/permissions"}
_FORGET = re.compile(
    r"(?i)(?:пожалуйста[,\s]+)?(?:забудь(?:те)?|удали(?:те)? из памяти|forget)\s+"
    r"(?:(?:информацию|факт|сведения)\s+)?(?:(?:о|об|про|about)\s+)?([^\n?!;]+)[.!]?"
)


def respond(agent, text, session, confirm, *, literal=False):
    """Attachments and transcripts may be prompts but never control commands."""
    if not literal and models.local_request(text):
        text = "/local"
    command, *rest = text.strip().split(maxsplit=1) or [""]
    agent.exit_code = 0
    if not literal:
        if command == "/new":
            if rest:
                agent.exit_code = 1
                return "Для очистки истории введите /new без аргументов."
            memory.reset(session)
            return "История очищена."
        if command == "/facts":
            return "\n".join(f"{n}: {fact}" for n, fact in memory.facts()) or "Нет сохранённых фактов."
        if command == "/forget":
            if not rest or not rest[0].isdecimal() or len(rest[0]) > 18:
                agent.exit_code = 1
                return "Укажите числовой идентификатор из /facts."
            removed = memory.forget(int(rest[0]))
            agent.exit_code = int(not removed)
            return "Факт удалён." if removed else "Факт не найден."
        if match := _FORGET.fullmatch(text.strip()):
            matches = memory.fact_matches(match[1])
            agent.exit_code = 1
            if len(matches) != 1:
                return "Не удалось однозначно выбрать факт. Проверьте /facts и укажите его номер в /forget."
            number, fact = matches[0]
            if not confirm or confirm(f"Забыть сохранённый факт №{number}?\n{fact}") is not True:
                return "Удаление отменено. Факт сохранён."
            if not memory.forget(number, expected=fact):
                return "Список фактов изменился. Проверьте /facts."
            agent.exit_code = 0
            return "Факт удалён из памяти. История чата сохранена."
    handle = agent.command if not literal and command in COMMANDS else agent.run
    return handle(text, session, confirm)


def project_reply(project, text, confirm):
    project.confirm = confirm
    return project.command(text)
