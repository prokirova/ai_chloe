"""Bind the authorized private Telegram chat to two dedicated server sessions."""

from pathlib import Path

import httpx

from .client import UNAVAILABLE, ChloeError, Client


class TelegramClient:
    def __init__(self, client, owner, project, *, port=8765):
        self.client = client
        self.port = port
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
        # A fresh installation may not have a token until serve starts.
        if self.client is None:
            try:
                self.client = Client(self.port)
            except (ValueError, OSError):
                return UNAVAILABLE + " Проверьте также CHLOE_HOME и токен сервера."
        try:
            return self._dispatch(text, kind, confirm)
        except httpx.HTTPError:
            return UNAVAILABLE
        except ChloeError as exc:
            return str(exc)

    def _dispatch(self, text, kind, confirm):
        cmd, *rest = text.strip().split(maxsplit=1) or [""]
        if kind == "text" and cmd == "/project":
            if rest or not self.project or not Path(self.project).is_absolute():
                return "Используйте /project без пути. Нужен абсолютный CHLOE_TELEGRAM_PROJECT."
            previous = self.in_project
            self.in_project = True
            try:
                self.session()
            except Exception:
                self.in_project = previous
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
