"""Durable job queue for the local operator. No HTTP or client UI dependencies."""

import json
import logging
import threading
import time
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from .. import config, execution, memory, models
from . import views
from .engine import Engine, session_key
from .store import FINAL, Conflict, Store, encode

log = logging.getLogger(__name__)


@dataclass
class Running:
    session: dict
    stop: threading.Event = field(default_factory=threading.Event)
    approval: dict | None = None
    decision: bool | None = None
    preview: str = ""
    preview_at: float = 0
    previewing: bool = False


class Platform:
    def __init__(
        self,
        *,
        path=None,
        projects=(),
        registry=None,
        groups=(),
        managed=False,
        workers=4,
        approval_timeout=300,
        max_queue=128,
    ):
        if not 1 <= workers <= 16 or approval_timeout <= 0 or max_queue < 1:
            raise ValueError("Проверьте число обработчиков, размер очереди и время подтверждения.")
        self.engine = Engine(projects, registry, groups, managed=managed)
        self.store = Store(path or config.HOME / "platform.sqlite3")
        self.db = self.store.db
        self.changed = threading.Condition()
        self.running = {}
        self.approval_timeout = approval_timeout
        self.max_queue = max_queue
        self.closing = False
        self.draining = False
        self._model_slot = threading.Semaphore(1)
        self._threads = [
            threading.Thread(target=self._worker, daemon=True, name=f"chloe-{i}") for i in range(workers)
        ]
        for thread in self._threads:
            thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def _write(self):
        with self.changed:
            if self.closing or self.draining:
                raise Conflict("Сервер завершает работу.")
            with self.db:
                yield
            self.changed.notify_all()

    def create(self, *, title="Chloe", project=None, mode=None, model=None, extensions=()):
        sid = uuid4().hex
        with self._write():
            session = dict(
                id=sid,
                title=title,
                project=project,
                mode=mode or ("plan" if project else "chat"),
                model=model or config.LLM_PROVIDER,
                extensions=list(dict.fromkeys(extensions)),
                created=time.time(),
            )
            self.engine.validate(session)
            self.db.execute(
                "INSERT INTO sessions VALUES(:id,:title,:project,:mode,:model,:extensions,:created)",
                dict(session, extensions=encode(session["extensions"])),
            )
            self.store.event(sid, "session.created", {})
            return session

    def sessions(self):
        with self.changed:
            return [
                dict(row, extensions=json.loads(row["extensions"]))
                for row in self.db.execute("SELECT * FROM sessions ORDER BY created DESC")
            ]

    def session(self, sid):
        with self.changed:
            return self.store.session(sid)

    def _idle(self, sid):
        session = self.store.session(sid)
        if self.db.execute(
            "SELECT 1 FROM jobs WHERE session_id=? AND status IN "
            "('queued','running','waiting_approval','cancelling','pausing')",
            (sid,),
        ).fetchone():
            raise Conflict("Дождитесь завершения активных заданий в этой сессии.")
        return session

    def update(self, sid, **changes):
        with self._write():
            if not changes or changes.keys() - {"title", "mode", "model", "extensions"}:
                raise ValueError("Недопустимые настройки сессии.")
            session = self._idle(sid)
            previous = session["model"]
            session.update(changes)
            session["extensions"] = list(dict.fromkeys(session["extensions"]))
            self.engine.validate(session)
            project = self.engine.open_projects.get(sid)
            if project:
                project.set_mode(session["mode"])
            if previous != session["model"]:
                # PATCH, /local and /api share the same per-session preferences.
                choices = []
                for key in (previous, session["model"]):
                    try:
                        choices.append((models.resolve(key).kind, key))
                    except ValueError:
                        continue
                memory.model(session_key(session), session["model"], choices=choices)
            self._save_settings(session, changes)
            return session

    def _save_settings(self, session, fields):
        self.db.execute(
            "UPDATE sessions SET title=:title,mode=:mode,model=:model,extensions=:extensions " "WHERE id=:id",
            dict(session, extensions=encode(session["extensions"])),
        )
        self.store.event(session["id"], "session.updated", {"fields": sorted(fields)})

    def clear(self, sid, *, delete=False):
        with self._write():
            key = session_key(self._idle(sid))
            if delete:
                self.engine.close(sid)
                memory.remove_session(key)
                self.db.execute("DELETE FROM sessions WHERE id=?", (sid,))
            else:
                memory.reset(key)
                self.db.execute("DELETE FROM jobs WHERE session_id=?", (sid,))
                self.store.event(sid, "session.cleared", {})

    def history(self, sid, limit=50, before=None):
        with self.changed:
            return memory.history(session_key(self.store.session(sid)), limit, before)

    def submit(self, sid, *, text=None, tool=None, arguments=None, literal=False, request_id=None,
               attachments=None, progress=False):
        if tool is not None:
            if text is not None or literal or attachments or not isinstance(arguments, dict):
                raise ValueError("Для вызова расширения укажите tool и arguments.")
            request = {"tool": tool, "arguments": arguments}
        else:
            if not isinstance(text, str) or not text.strip() or arguments is not None:
                raise ValueError("Введите текст задания.")
            if not literal and text.strip().split(maxsplit=1)[0].lower() in {"/new", "/discard", "/resume"}:
                raise ValueError("Используйте управление сессией и заданиями API.")
            request = {"text": text, "literal": literal}
            if attachments:
                # File names and contents must never become slash commands.
                request.update(attachments=attachments, literal=True)
        if progress:
            request["progress"] = True
        encoded = encode(request)
        if len(encoded.encode()) > 128000:
            raise ValueError("Слишком большой запрос.")
        with self._write():
            session = self.store.session(sid)
            if request_id:
                existing = self.db.execute(
                    "SELECT * FROM jobs WHERE session_id=? AND request_id=?", (sid, request_id)
                ).fetchone()
                if existing:
                    if existing["request"] != encoded:
                        raise Conflict("Этот request_id уже использован для другого запроса.")
                    return self._view(existing)
            if tool is not None and (
                tool not in session["extensions"] or session["mode"] not in {"chat", "build"}
            ):
                raise PermissionError("Расширение недоступно в этой сессии.")
            if (
                self.db.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0]
                >= self.max_queue
            ):
                raise Conflict("Очередь заполнена.")
            jid = uuid4().hex
            now = time.time()
            self.db.execute(
                "INSERT INTO jobs(id,session_id,request_id,request,status,created,updated) "
                "VALUES(?,?,?,?,'queued',?,?)",
                (jid, sid, request_id, encoded, now, now),
            )
            self.store.event(sid, "job.queued", {}, jid)
            return self._view(self.store.job(jid))

    def _view(self, row):
        data = dict(row)
        request = json.loads(data.pop("request"))
        data["tool"] = request.get("tool")
        data["text"] = request.get("text")
        data["attachments"] = [item["path"] for item in request.get("attachments", [])]
        live = self.running.get(row["id"])
        data["approval"] = live.approval.copy() if live and live.approval else None
        data["preview"] = live.preview if live and live.previewing else ""
        return data

    def job(self, jid):
        with self.changed:
            return self._view(self.store.job(jid))

    def jobs(self, sid, limit=50, before=None):
        with self.changed:
            self.store.session(sid)
            cursor = ""
            params = [sid]
            if before:
                if self.store.job(before)["session_id"] != sid:
                    raise ValueError("Задание относится к другой сессии.")
                cursor = " AND (created,rowid)<(SELECT created,rowid FROM jobs WHERE id=?)"
                params.append(before)
            return [
                self._view(row)
                for row in self.db.execute(
                    "SELECT * FROM jobs WHERE session_id=?" + cursor + " ORDER BY created DESC,rowid DESC LIMIT ?",
                    (*params, limit),
                )
            ]

    def open_jobs(self):
        with self.changed:
            return [dict(row) for row in self.db.execute(
                "SELECT id,session_id,status,updated FROM jobs WHERE status NOT IN "
                "('succeeded','failed','cancelled') ORDER BY updated DESC"
            )]

    def drain_if_idle(self):
        """Only for the optional Desktop-owned server. Lock out new submissions atomically."""
        with self.changed:
            if self.running or self.db.execute("SELECT 1 FROM jobs WHERE status='queued'").fetchone():
                return False
            if any(proc.process.poll() is None for project in self.engine.open_projects.values()
                   for proc in project.terminals.sessions.values()):
                return False
            self.draining = True
            return True

    def activity(self, jid, after=0):
        """Replay a page with opt-in tool evidence, separate from the metadata-only SSE channel."""
        with self.changed:
            job = self.store.job(jid)
            events = self.store.events(job["session_id"], jid, after)
            if events:
                outputs = {row["event_id"]: dict(row) for row in self.db.execute(
                    "SELECT o.* FROM job_outputs o JOIN events e ON e.id=o.event_id "
                    "WHERE e.job_id=? AND e.id>? AND e.id<=?", (jid, after, events[-1]["id"])
                )}
                for event in events:
                    if output := outputs.get(event["id"]):
                        event["output"] = output
            return events

    def events(self, *, sid=None, jid=None, after=0):
        with self.changed:
            if jid:
                job = self.store.job(jid)
                sid = job["session_id"]
            else:
                self.store.session(sid)
            batch = self.store.events(sid, jid, after)
            done = self.closing or self.draining or bool(jid and job["status"] in FINAL and len(batch) < 100)
            return batch, done

    def decide(self, jid, approval_id, allow):
        with self._write():
            job = self.store.job(jid)
            live = self.running.get(jid)
            if (
                type(allow) is not bool
                or job["status"] != "waiting_approval"
                or not live
                or not live.approval
                or approval_id != live.approval["id"]
                or time.time() >= live.approval["expires"]
            ):
                raise Conflict("Подтверждение недоступно или истекло.")
            live.decision = allow
            live.approval = None
            self.store.event(job["session_id"], "approval.decided", {"allow": allow}, jid)
            self.store.transition(job, "running")
            return self._view(self.store.job(jid))

    def stop(self, jid, *, pause=False):
        with self._write():
            job = self.store.job(jid)
            if job["status"] == "queued" or (not pause and job["status"] == "paused"):
                if not pause and job["task_id"]:
                    memory.discard(session_key(self.store.session(job["session_id"])), job["task_id"])
                self.store.transition(job, "paused" if pause else "cancelled")
            elif job["status"] in {"running", "waiting_approval"}:
                live = self.running[jid]
                if pause and not job["task_id"]:
                    raise Conflict("Операция ещё не имеет точки продолжения. Можно отменить задание.")
                live.approval = None
                live.stop.set()
                self.store.transition(job, "pausing" if pause else "cancelling")
            else:
                raise Conflict("Нельзя остановить задание в текущем состоянии.")
            return self._view(self.store.job(jid))

    def resume(self, jid):
        with self._write():
            job = self.store.job(jid)
            if job["status"] not in {"paused", "interrupted", "failed"}:
                raise Conflict("Задание не приостановлено.")
            session = self._idle(job["session_id"])
            if (
                self.db.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0]
                >= self.max_queue
            ):
                raise Conflict("Очередь заполнена.")
            if job["task_id"] is not None:
                state = next(
                    (s for n, _, s in memory.tasks(session_key(session)) if n == job["task_id"]), None
                )
                if state is None or state.get("inflight"):
                    raise Conflict("Нет безопасной точки продолжения. Проверьте фактические изменения.")
                if state.get("mode", session["mode"]) != session["mode"]:
                    raise Conflict("Верните исходный режим проекта перед продолжением.")
            elif job["attempt"]:
                raise Conflict("Нет точки продолжения. Автоповтор запрещён.")
            self.store.transition(job, "queued", resumed=True)
            return self._view(self.store.job(jid))

    def _confirm(self, jid, question):
        with self.changed:
            live = self.running[jid]
            execution.check()
            job = self.store.job(jid)
            attachments = json.loads(job["request"]).get("attachments")
            details = execution.approval_details().copy()
            if attachments and details.get("kind") == "cloud":
                root = Path(live.session["project"] or config.WORKDIR)
                details["paths"] = [str(root / item["path"]) for item in attachments]
                question += "\n" + "\n".join(item["path"] for item in attachments)
            if len(question) > 160000:
                raise ValueError("Запрос подтверждения слишком большой. Разбейте задачу.")
            live.approval = {
                **details,
                "id": uuid4().hex,
                "question": question,
                "expires": time.time() + self.approval_timeout,
            }
            live.decision = None
            with self.db:
                self.store.transition(job, "waiting_approval", approval_id=live.approval["id"])
            self.changed.notify_all()
            self.changed.wait_for(
                lambda: live.decision is not None or live.stop.is_set(), self.approval_timeout
            )
            execution.check()
            if live.decision is None:
                live.approval = None
                with self.db:
                    self.store.event(job["session_id"], "approval.expired", {}, jid)
                    self.store.transition(job, "running")
                return False
            return live.decision

    def _publish(self, job, kind, data):
        with self.changed, self.db:
            live = self.running.get(job["id"])
            if kind == "model.progress":
                # Inference may outlive cancellation, the job or even the store.
                if not live or live.stop.is_set() or not live.previewing:
                    return
                live.preview = (live.preview + data["text"])[:32000]
                now = time.monotonic()
                if now - live.preview_at < 0.18:
                    return
                live.preview_at = now
                data = {"length": len(live.preview)}
            elif kind in {"model.started", "model.finished"}:
                live.previewing = kind == "model.started"
                live.preview = ""
                live.preview_at = 0
            if kind == "turn.started":
                self.db.execute("UPDATE jobs SET task_id=? WHERE id=?", (data["task_id"], job["id"]))
            output, path = data.pop("_output", None), data.pop("_path", None)
            event_id = self.store.event(job["session_id"], kind, data, job["id"])
            if output is not None:
                self.db.execute("INSERT INTO job_outputs VALUES(?,?,?,?)", (
                    event_id, memory.clean(output[:12000]), memory.clean(path) if path else None,
                    len(output) > 12000,
                ))

    def _predict(self, call, stop):
        # A synchronous model server can keep generating after cancellation.
        # Only inference runs here, never tools. Drop late replies and bound outstanding calls.
        while not self._model_slot.acquire(timeout=0.1):
            execution.check()
        result = Future()

        def invoke():
            try:
                if stop.is_set():
                    raise execution.Stopped
                result.set_result(call())
            except BaseException as exc:
                result.set_exception(exc)
            finally:
                self._model_slot.release()

        threading.Thread(target=invoke, name="chloe-inference", daemon=True).start()
        # Wake immediately on completion. The timeout only bounds how long a
        # cancellation can wait while the provider is still inside a blocking call.
        while not stop.is_set():
            try:
                value = result.result(timeout=0.05)
            except TimeoutError:
                if not result.done():
                    continue
                # Distinguish a timeout raised by the provider itself.
                value = result.result()
            if not stop.is_set():
                return value
        raise execution.Stopped

    def _claim(self):
        with self.changed:
            while not self.closing:
                busy = {r.session["id"] for r in self.running.values()}
                roots = [Path(r.session["project"]) for r in self.running.values() if r.session["project"]]
                for job in self.db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY updated,rowid"):
                    sid = job["session_id"]
                    if sid in busy:
                        continue
                    session = self.store.session(sid)
                    if session["project"]:
                        root = Path(session["project"])
                        if any(root.is_relative_to(other) or other.is_relative_to(root) for other in roots):
                            continue
                    live = Running(session)
                    with self.db:
                        self.db.execute("UPDATE jobs SET attempt=attempt+1 WHERE id=?", (job["id"],))
                        self.store.transition(job, "running", attempt=job["attempt"] + 1)
                    self.running[job["id"]] = live
                    return job, live
                self.changed.wait()
        return None

    def _worker(self):
        while (work := self._claim()) is not None:
            job, live = work
            jid = job["id"]
            before = {k: live.session[k] for k in ("mode", "model")}
            request = json.loads(job["request"])
            turn = execution.Execution(
                live.stop, lambda kind, fields, row=job: self._publish(row, kind, fields), self._predict, jid,
                progress=request.get("progress", False),
            )
            try:
                with execution.attached(turn):
                    turn.references = views.references(self.engine, live.session, request.get("attachments"))
                    answer, ok = self.engine.run(
                        live.session,
                        request,
                        job["task_id"],
                        lambda question: self._confirm(jid, question),
                    )
                answer.encode("utf-8")
                status = "succeeded" if ok else "failed"
            except execution.Stopped:
                status, answer = "cancelled", "Остановлено. Уже выполненные действия не отменены."
            except UnicodeError:
                status, answer = (
                    "failed",
                    "Результат содержит некорректный текст. Проверьте выполненные действия.",
                )
            except (ValueError, PermissionError, RuntimeError) as exc:
                status, answer = "failed", str(exc).encode("utf-8", "replace").decode("utf-8")
            except BaseException as exc:
                # A plugin can raise SystemExit. Keep the worker alive and persist the failure.
                log.error("Job %s failed (%s)", jid, type(exc).__name__)
                status, answer = "failed", "Ошибка выполнения. Проверьте настройки и состояние задания."
            with self.changed:
                current = self.store.job(jid)
                if current["status"] == "cancelling" and status != "cancelled":
                    # A synchronous operation may complete between the accepted stop
                    # and this transaction. Keep its evidence without losing the stop.
                    status = "cancelled"
                    answer = "Задание отменено. Последняя операция могла завершиться.\n" + answer
                if status == "cancelled" and current["status"] == "pausing":
                    status = "paused" if current["task_id"] else "interrupted"
                if status == "cancelled" and current["task_id"]:
                    memory.discard(session_key(live.session), current["task_id"])
                if status == "paused":
                    state = next(
                        (s for n, _, s in memory.tasks(session_key(live.session)) if n == current["task_id"]),
                        None,
                    )
                    if state is None or state.get("inflight"):
                        status = "interrupted"
                        answer = "Неизвестен результат операции. Проверьте его вручную перед продолжением."
                if status == "paused":
                    answer = f"Задание приостановлено. /resume {jid}"
                with self.db:
                    changes = [k for k, value in before.items() if live.session[k] != value]
                    if changes:
                        self._save_settings(live.session, changes)
                    self.store.transition(job, status, answer)
                del self.running[jid]
                self.changed.notify_all()

    def close(self):
        with self.changed:
            if self.closing:
                return
            self.closing = True
            with self.db:
                for jid, live in self.running.items():
                    job = self.store.job(jid)
                    if job["status"] not in {"pausing", "cancelling"}:
                        self.store.transition(job, "pausing")
                    live.stop.set()
                for job in self.db.execute("SELECT * FROM jobs WHERE status='queued'").fetchall():
                    self.store.transition(job, "paused")
            self.changed.notify_all()
        for thread in self._threads:
            thread.join()
        for sid in list(self.engine.open_projects):
            self.engine.close(sid)
        self.store.close()
