"""Small loopback client shared by interactive and messaging adapters."""

import json
import time
from pathlib import Path
from uuid import uuid4

import httpx

from .auth import credential, validate_token
from .store import FINAL

TRANSIENT = (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError)
UNAVAILABLE = "Сервер Chloe недоступен. Проверьте, запущен ли python -m chloe serve на том же порту."


class ChloeError(RuntimeError):
    """Local client error safe to display without echoing HTTP bodies or credentials."""


def loopback(port):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Недопустимый порт.")
    return f"http://127.0.0.1:{port}/v1/"


class Client:
    def __init__(self, port=8765, token=None, *, transport=None):
        self.http = httpx.Client(
            base_url=loopback(port),
            headers={"Authorization": "Bearer " + validate_token(token or credential())},
            trust_env=False,
            follow_redirects=False,
            timeout=30,
            transport=transport,
        )

    def close(self):
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def _check(response):
        if not response.is_success:
            status = response.status_code
            detail = {
                401: "Проверьте токен сервера и CHLOE_HOME.",
                403: "Нет доступа. Проверьте разрешённые проекты и адрес подключения.",
                404: "Сессия или задание не найдены.",
                409: "Операция недоступна в текущем состоянии. Проверьте /jobs.",
                413: "Слишком большой запрос.",
                422: "Проверьте параметры команды.",
            }.get(status, UNAVAILABLE if status >= 500 else "Сервер отклонил запрос.")
            raise ChloeError(f"Chloe HTTP {status} · {detail}")

    def request(self, method, path, **kwargs):
        # Never forward the bearer token to a URL supplied by the user or model.
        if not path or path.startswith(("/", "\\")) or ".." in path or ":" in path or "\\" in path:
            raise ValueError("Ожидается относительный путь API.")
        response = self.http.request(method, path, **kwargs)
        self._check(response)
        try:
            return response.json() if response.content else None
        except ValueError:
            raise ChloeError("Некорректный ответ сервера Chloe. Проверьте порт подключения.") from None

    def create(self, *, project=None, **settings):
        if project:
            project = str(Path(project).expanduser().resolve(strict=True))
        return self.request("POST", "sessions", json=dict(settings, project=project))

    def submit(self, sid, text, *, literal=False, request_id=None):
        body = {"request_id": request_id or uuid4().hex}
        if not literal and text.split(maxsplit=1)[:1] == ["/tool"]:
            parts = text.split(maxsplit=2)
            if len(parts) < 2:
                raise ValueError('/tool имя {"аргумент": "значение"}')
            body.update(tool=parts[1], arguments=json.loads(parts[2]) if len(parts) > 2 else {})
        else:
            body.update(text=text, literal=literal)
        # The response can be lost after the server commits. Retry only the
        # idempotent submission, always with the original request_id.
        for attempt in range(3):
            try:
                return self.request("POST", f"sessions/{sid}/jobs", json=body)
            except TRANSIENT:
                if attempt == 2:
                    raise
                time.sleep(0.2 * (attempt + 1))

    def events(self, jid, after=0):
        with self.http.stream("GET", f"jobs/{jid}/events", headers={"Last-Event-ID": str(after)}) as response:
            self._check(response)
            for line in response.iter_lines():
                if line.startswith("data: "):
                    try:
                        event = json.loads(line[6:])
                    except json.JSONDecodeError as exc:
                        raise httpx.RemoteProtocolError("Неполное событие SSE.") from exc
                    yield event

    def follow(self, jid, confirm, notify=None):
        cursor = notified = 0
        decision = None
        for delay in (0, 0.2, 0.6, 1.5):
            if delay:
                time.sleep(delay)
            try:
                for event in self.events(jid, cursor):
                    if notify and event["id"] > notified:
                        notify(event)
                        notified = event["id"]
                    if event["type"] == "job.waiting_approval":
                        pending = self.request("GET", f"jobs/{jid}")["approval"]
                        if pending and pending["id"] == event["data"]["approval_id"]:
                            # Recheck the live question on reconnect. Never ask
                            # twice or transfer a decision to another action.
                            if not decision or decision["approval_id"] != pending["id"]:
                                decision = {
                                    "approval_id": pending["id"],
                                    "allow": confirm is not None and confirm(pending["question"]) is True,
                                }
                            try:
                                self.request("POST", f"jobs/{jid}/approval", json=decision)
                            except RuntimeError:
                                # A second client, cancellation or timeout may have settled it.
                                if self.request("GET", f"jobs/{jid}")["approval"] == pending:
                                    raise
                    cursor = event["id"]
                job = self.request("GET", f"jobs/{jid}")
                if job["status"] in FINAL:
                    return job
            except TRANSIENT:
                continue
        raise ChloeError(f"Сервер Chloe недоступен. После восстановления связи используйте /follow {jid}.")

    def action(self, sid, text, confirm, notify=None):
        """Handle controls locally without feeding them to a model. None means a normal turn."""
        cmd, *args = text.split(maxsplit=1) or [""]
        if cmd in {"/jobs", "/tasks"}:
            jobs = self.request("GET", f"sessions/{sid}/jobs")
            return (
                "\n".join(f"{j['id']} · {j['status']} · {(j['text'] or j['tool'])[:80]}" for j in jobs)
                or "Нет заданий."
            )
        if cmd in {"/pause", "/cancel", "/resume", "/follow"}:
            if not args or len(args[0]) != 32 or not all(c in "0123456789abcdef" for c in args[0]):
                raise ValueError(f"{cmd} <id из /jobs>")
            jid = args[0]
            if self.request("GET", f"jobs/{jid}")["session_id"] != sid:
                raise ValueError("Задание относится к другой сессии.")
            if cmd != "/follow":
                job = self.request("POST", f"jobs/{jid}{cmd}")
                if cmd != "/resume":
                    return job["status"]
            job = self.follow(jid, confirm, notify)
            if job["status"] != "succeeded":
                raise RuntimeError(job["result"] or job["status"])
            return job["result"]
        if cmd == "/new":
            if args:
                raise ValueError("Для очистки истории введите /new без аргументов.")
            self.request("DELETE", f"sessions/{sid}/history")
            return "История и задания сессии очищены."
        if cmd == "/history":
            rows = self.request("GET", f"sessions/{sid}/history")
            return "\n".join(f"{row['role']} · {row['content']}" for row in rows) or "История пуста."
        if cmd == "/tools":
            return "\n".join(t["name"] for t in self.request("GET", f"sessions/{sid}/tools"))
        return None
