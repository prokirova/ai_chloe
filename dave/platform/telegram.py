"""Bind the authorized private Telegram chat to two dedicated server sessions."""

from pathlib import Path


class TelegramClient:
    def __init__(self, client, owner, project):
        self.client = client
        self.owner = owner
        self.project = project
        self.in_project = False
        self.sessions = {}

    def session(self):
        key = "project" if self.in_project else "chat"
        if key not in self.sessions:
            response = self.client.create(
                title=f"Telegram · {key}", project=self.project if self.in_project else None
            )
            self.sessions[key] = response["id"]
        return self.sessions[key]

    def dispatch(self, text, chat, kind, confirm):
        if chat != self.owner:
            return "Сервер доступен только в личном чате."
        cmd, *rest = text.strip().split(maxsplit=1) or [""]
        if kind == "text" and cmd == "/project":
            if rest or not self.project or not Path(self.project).is_absolute():
                return "Используйте /project без пути. Нужен абсолютный DAVE_TELEGRAM_PROJECT."
            self.in_project = True
            try:
                self.session()
            except Exception:
                self.in_project = False
                raise
        elif kind == "text" and cmd == "/close":
            self.in_project = False
            return "Проект закрыт."
        if self.in_project and kind != "text":
            return "В режиме проекта доступны текстовые команды."
        sid = self.session()
        if kind == "text":
            reply = self.client.action(sid, text, confirm)
            if reply is not None:
                return reply
            if cmd == "/background" and rest:
                job = self.client.submit(sid, rest[0])
                return f"Задание {job['id']} · /follow {job['id']}"
        job = self.client.submit(sid, text, literal=kind != "text")
        result = self.client.follow(job["id"], confirm)
        return result["result"] or result["status"]
