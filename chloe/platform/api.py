"""Authenticated loopback REST API and resumable server-sent events."""

import asyncio
import re
import secrets
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Header, Query, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers

from .. import models, version
from . import views
from .auth import validate_token
from .service import Platform
from .store import Conflict, Missing, encode

VERSION = version()
Name = Annotated[str, Field(min_length=1, max_length=160)]
Mode = Literal["chat", "plan", "review", "build", "debug"]
Limit = Annotated[int, Query(ge=1, le=200)]
Cursor = Annotated[int, Query(ge=0, lt=2**63)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class CreateSession(Body):
    title: Name = "Chloe"
    project: str | None = None
    mode: Mode | None = None
    model: Name | None = None
    extensions: list[Name] = Field(default_factory=list, max_length=32)


class Settings(Body):
    title: Name | None = None
    mode: Mode | None = None
    model: Name | None = None
    extensions: list[Name] | None = Field(default=None, max_length=32)


class Attachment(Body):
    path: Annotated[str, Field(min_length=1, max_length=1024)]
    revision: Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


class Submit(Body):
    text: str | None = None
    literal: bool = False
    request_id: Name | None = None
    tool: Name | None = None
    arguments: dict | None = None
    progress: bool = False
    attachments: list[Attachment] = Field(default_factory=list, max_length=5)


class Decision(Body):
    approval_id: Name
    allow: bool


class EventStream(StreamingResponse):
    media_type = "text/event-stream"


class LocalOnly:
    """Check the peer, Host and credential before reading a request or opening SSE."""

    def __init__(self, app, token):
        self.app = app
        self.authorization = b"Bearer " + token.encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        peer = scope.get("client")
        if (
            not peer
            or peer[0] not in {"127.0.0.1", "::1"}
            or not re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?", headers.get("host", ""))
            or "origin" in headers
        ):
            response = JSONResponse({"detail": "Только локальные клиенты."}, 403)
        elif not secrets.compare_digest(
            headers.get("authorization", "").encode("latin1"), self.authorization
        ):
            response = JSONResponse(
                {"detail": "Нужен токен сервера."}, 401, headers={"WWW-Authenticate": "Bearer"}
            )
        elif (
            "transfer-encoding" in headers
            or not re.fullmatch(r"\d{1,8}", headers.get("content-length", "0"))
            or int(headers.get("content-length", "0")) > 131072
        ):
            response = JSONResponse({"detail": "Нужен Content-Length до 128 КиБ."}, 413)
        elif (
            int(headers.get("content-length", "0"))
            and headers.get("content-type", "").split(";")[0] != "application/json"
        ):
            response = JSONResponse({"detail": "Ожидается application/json."}, 415)
        else:

            async def no_cache(message):
                if message["type"] == "http.response.start":
                    message.setdefault("headers", []).append((b"cache-control", b"no-store"))
                await send(message)

            return await self.app(scope, receive, no_cache)
        await response(scope, receive, send)


def _stream(service, *, sid=None, jid=None, after=0, last=None, desktop=None):
    if last is not None:
        if not re.fullmatch("[0-9]{1,19}", last) or int(last) >= 2**63:
            raise ValueError("Некорректный Last-Event-ID.")
        after = max(after, int(last))
    initial = service.events(sid=sid, jid=jid, after=after)

    async def generate():
        cursor = after
        batch, done = initial
        ping = time.monotonic()
        while True:
            for event in batch:
                cursor = event["id"]
                yield f"id: {cursor}\nevent: {event['type']}\ndata: {encode(event)}\n\n"
            if done or service.closing:
                return
            if time.monotonic() - ping >= 10:
                # A minimized WebView may throttle JS timers. Its native SSE
                # subscription is still attached until the window goes away.
                if desktop is not None:
                    desktop.touch()
                yield ": heartbeat\n\n"
                ping = time.monotonic()
            if not batch:
                await asyncio.sleep(0.15)
            try:
                batch, done = service.events(sid=sid, jid=jid, after=cursor)
            except Missing:
                return

    return EventStream(generate(), headers={"X-Accel-Buffering": "no"})


def create_app(token, *, desktop=None, **options):
    """Create a server without starting workers until ASGI startup."""
    validate_token(token)

    @asynccontextmanager
    async def lifespan(app):
        with Platform(managed=desktop is not None, **options) as service:
            app.state.service = service
            yield

    app = FastAPI(title="Chloe", version=VERSION, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(LocalOnly, token=token)

    @app.exception_handler(RequestValidationError)
    async def invalid(_, exc):
        return JSONResponse(
            {
                "detail": "Неверные параметры.",
                "fields": [".".join(map(str, e["loc"])) for e in exc.errors()[:20]],
            },
            422,
        )

    @app.exception_handler(Missing)
    @app.exception_handler(ValueError)
    @app.exception_handler(PermissionError)
    @app.exception_handler(Conflict)
    async def error(_, exc):
        code = {Missing: 404, PermissionError: 403, Conflict: 409}.get(type(exc), 422)
        return JSONResponse({"detail": str(exc)}, code)

    @app.get("/v1/health")
    def health():
        if desktop is not None:
            desktop.touch()
            return {"status": "ok", "version": VERSION, "managed": True,
                    "canPickProject": desktop.can_pick_project}
        return {"status": "ok", "version": VERSION}

    if desktop is not None:
        @app.post("/v1/desktop/stop")
        def stop_desktop():
            if not app.state.service.drain_if_idle():
                raise Conflict("Сначала завершите задания и процессы проекта.")
            desktop.stop()
            return {"status": "stopping"}

    @app.get("/v1/models")
    def list_models():
        return [views.model_info(k, v) for k, v in models.profiles().items()]

    @app.get("/v1/models/status")
    def model_status(model: Name):
        return views.model_status(model)

    @app.get("/v1/projects")
    def projects():
        engine = app.state.service.engine
        if desktop is not None:
            # Reload only locally recorded choices. No HTTP parameter can add a root.
            from .desktop_projects import projects as desktop_projects

            engine.roots = desktop_projects()
        return sorted(engine.roots)

    @app.get("/v1/tools")
    def tools(mode: Mode = "chat"):
        engine = app.state.service.engine
        return engine.registry.catalog(
            mode, engine.allowed.union(engine.registry.names()) if mode == "chat" else None
        )

    @app.get("/v1/sessions")
    def sessions():
        return app.state.service.sessions()

    @app.post("/v1/sessions", status_code=201)
    def create_session(body: CreateSession):
        return app.state.service.create(**body.model_dump())

    @app.get("/v1/sessions/{sid}")
    def session(sid: str):
        return app.state.service.session(sid)

    @app.patch("/v1/sessions/{sid}")
    def update_session(sid: str, body: Settings):
        return app.state.service.update(sid, **body.model_dump(exclude_none=True))

    @app.delete("/v1/sessions/{sid}", status_code=204)
    def remove_session(sid: str):
        app.state.service.clear(sid, delete=True)
        return Response(status_code=204)

    @app.delete("/v1/sessions/{sid}/history", status_code=204)
    def reset_history(sid: str):
        app.state.service.clear(sid)
        return Response(status_code=204)

    @app.get("/v1/sessions/{sid}/history")
    def history(sid: str, limit: Limit = 50, before: Cursor | None = None):
        return app.state.service.history(sid, limit, before)

    @app.get("/v1/sessions/{sid}/tools")
    def session_tools(sid: str):
        service = app.state.service
        return service.engine.catalog(service.session(sid))

    @app.get("/v1/sessions/{sid}/files")
    def browse(sid: str, path: str = "", offset: Cursor = 0):
        service = app.state.service
        return views.browse(service.engine, service.session(sid), path, offset)

    @app.get("/v1/sessions/{sid}/jobs")
    def jobs(sid: str, limit: Limit = 50, before: str | None = None):
        return app.state.service.jobs(sid, limit, before)

    @app.post("/v1/sessions/{sid}/jobs", status_code=202)
    def submit(sid: str, body: Submit):
        return app.state.service.submit(sid, **body.model_dump())

    @app.get("/v1/jobs")
    def open_jobs():
        return app.state.service.open_jobs()

    @app.get("/v1/jobs/{jid}")
    def job(jid: str):
        return app.state.service.job(jid)

    @app.get("/v1/jobs/{jid}/activity")
    def activity(jid: str, after: Cursor = 0):
        return app.state.service.activity(jid, after)

    @app.post("/v1/jobs/{jid}/pause")
    def pause(jid: str):
        return app.state.service.stop(jid, pause=True)

    @app.post("/v1/jobs/{jid}/cancel")
    def cancel(jid: str):
        return app.state.service.stop(jid)

    @app.post("/v1/jobs/{jid}/resume", status_code=202)
    def resume(jid: str):
        return app.state.service.resume(jid)

    @app.post("/v1/jobs/{jid}/approval")
    def decide(jid: str, body: Decision):
        return app.state.service.decide(jid, body.approval_id, body.allow)

    @app.get("/v1/jobs/{jid}/events", response_class=EventStream)
    async def job_events(jid: str, after: Cursor = 0, last_event_id: str | None = Header(None)):
        return _stream(app.state.service, jid=jid, after=after, last=last_event_id)

    @app.get("/v1/sessions/{sid}/events", response_class=EventStream)
    async def session_events(sid: str, after: Cursor = 0, last_event_id: str | None = Header(None)):
        return _stream(app.state.service, sid=sid, after=after, last=last_event_id, desktop=desktop)

    # LocalOnly authenticates before FastAPI parses a request body, so the
    # generated schema cannot infer this requirement from route dependencies.
    schema = app.openapi()
    schema["components"].setdefault("securitySchemes", {})["localToken"] = {
        "type": "http",
        "scheme": "bearer",
    }
    schema["security"] = [{"localToken": []}]
    return app
