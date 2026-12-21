"""Conversation entry point used by CLI, Telegram and background workers."""

from . import memory, models

COMMANDS = models.COMMANDS | {"/tasks", "/resume", "/discard", "/hardware", "/permissions"}


def respond(agent, text, session, confirm, *, literal=False):
    """Attachments and transcripts may be prompts but never control commands."""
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
    handle = agent.command if not literal and command in COMMANDS else agent.run
    return handle(text, session, confirm)


def project_reply(project, text, confirm):
    project.confirm = confirm
    return project.command(text)
