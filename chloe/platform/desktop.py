"""Private stdio adapter for the Tauri process. Never listen on a WebView-accessible port."""

import asyncio
import json
import os
import re
import subprocess
import sys
import time

import httpx

from .auth import credential
from .client import TRANSIENT, loopback

ID = re.compile("[a-f0-9]{32}")


class Failure(Exception):
    def __init__(self, code, detail=None):
        super().__init__(code)
        self.data = {"code": code}
        if detail:
            self.data["detail"] = detail


def identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise Failure("invalid")
    return value


def cursor(value):
    if type(value) is not int or not 0 <= value < 2**53:
        raise Failure("invalid")
    return value


def fields(data, *allowed):
    if set(data).difference(allowed):
        raise Failure("invalid")


def launch():
    args = [sys.executable]
    if not getattr(sys, "frozen", False):
        args += ["-m", "chloe.platform.desktop"]
    # No inherited pipes, console or renderer arguments. Window exit is a detach.
    return subprocess.Popen(
        [*args, "--serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=os.name != "nt",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class Bridge:
    def __init__(self, port, emit, *, transport=None):
        self.port = port
        self.emit = emit
        self.client = httpx.AsyncClient(
            base_url=loopback(port), trust_env=False, follow_redirects=False,
            transport=transport, timeout=httpx.Timeout(25, connect=2),
        )
        self.connecting = asyncio.Lock()
        self.subscriptions = asyncio.Lock()
        self.process = None
        self.watch = None
        self.subscription = None
        self.managed = False
        self.can_pick_project = False
        self.auth = None

    async def close(self):
        await self.unwatch()
        await self.client.aclose()

    async def probe(self):
        # Do not send a bearer credential to a port serving a web page or a redirect.
        response = await self.client.get("health", timeout=3)
        if response.status_code != 401 or response.headers.get("www-authenticate") != "Bearer":
            raise Failure("wrongServer")

    async def connect(self, start):
        async with self.connecting:
            try:
                await self.probe()
            except httpx.ConnectError:
                if not start:
                    raise Failure("offline")
                if not self.process or self.process.poll() is not None:
                    self.process = launch()
                deadline = time.monotonic() + 40
                while True:
                    await asyncio.sleep(0.2)
                    try:
                        await self.probe()
                        break
                    except httpx.ConnectError:
                        code = self.process.poll()
                        if code is not None:
                            raise Failure("configuration" if code == 3 else "startup", f"exit={code}")
                        if time.monotonic() >= deadline:
                            raise Failure("timeout")
            try:
                self.auth = {"Authorization": "Bearer " + credential()}
            except (ValueError, OSError):
                raise Failure("auth") from None
            health = await self.http("health")
            if not isinstance(health, dict) or health.get("status") != "ok":
                raise Failure("wrongServer")
            self.managed = health.get("managed") is True
            self.can_pick_project = (self.managed and health.get("canPickProject") is True
                                     and not os.getenv("CHLOE_DESKTOP_PROJECTS"))
            projects, models, overview = await asyncio.gather(
                self.http("projects"), self.http("models"), self.overview()
            )
            return dict(overview, port=self.port, managed=self.managed, version=health["version"],
                        canPickProject=self.can_pick_project,
                        projects=projects, models=models)

    async def http(self, route, method="GET", body=None, **params):
        if not self.auth:
            raise Failure("disconnected")
        response = await self.client.request(
            method, route, headers=self.auth, json=body,
            params={key: value for key, value in params.items() if value is not None},
        )
        if not response.is_success:
            code = response.status_code
            if code == 401:
                raise Failure("auth")
            detail = None
            if code in {403, 404, 409, 413, 422}:
                try:
                    value = response.json().get("detail")
                    if isinstance(value, str):
                        detail = value[:4096]
                except (ValueError, AttributeError):
                    pass
            raise Failure(f"http{code}", detail)
        try:
            return response.json()
        except ValueError:
            raise Failure("protocol") from None

    async def overview(self):
        sessions, jobs, _ = await asyncio.gather(self.http("sessions"), self.http("jobs"), self.http("health"))
        return {"sessions": sessions, "open": jobs}

    async def unwatch(self, subscription=None):
        async with self.subscriptions:
            if subscription is None or subscription == self.subscription:
                await self._end_stream()

    async def _end_stream(self):
        if self.watch:
            self.watch.cancel()
            await asyncio.gather(self.watch, return_exceptions=True)
            self.watch = None
            self.subscription = None

    async def stream(self, sid, subscription, after):
        # The renderer commits the cursor only after applying the event. An
        # interrupted record is discarded and replayed from that committed id.
        error = "disconnected"
        try:
            headers = dict(self.auth, **{"Last-Event-ID": str(after)})
            async with self.client.stream("GET", f"sessions/{sid}/events", headers=headers) as response:
                if response.status_code != 200:
                    error = "auth" if response.status_code == 401 else f"http{response.status_code}"
                elif not response.headers.get("content-type", "").startswith("text/event-stream"):
                    error = "protocol"
                else:
                    record = None
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            record = json.loads(line[6:])
                        elif line == "" and record is not None:
                            if record["session_id"] != sid or cursor(record["id"]) <= after:
                                raise Failure("protocol")
                            self.emit({"stream": {"subscription": subscription, "event": record}})
                            after = record["id"]
                            record = None
        except asyncio.CancelledError:
            return
        except (ValueError, KeyError, TypeError, Failure):
            error = "protocol"
        except httpx.HTTPError:
            pass
        self.emit({"stream": {"subscription": subscription, "error": error}})

    async def dispatch(self, op, data):
        if not isinstance(data, dict):
            raise Failure("invalid")
        if op == "connect":
            fields(data, "start")
            return await self.connect(data.get("start") is True)
        if op == "stopServer":
            fields(data)
            if not self.managed:
                raise Failure("external")
            result = await self.http("desktop/stop", "POST")
            await self.unwatch()
            return result
        if op == "overview":
            fields(data)
            return await self.overview()
        if op == "profile":
            fields(data, "model")
            return await self.http("models/status", model=data["model"])
        if op == "pickProject":
            fields(data, "path")
            if not self.can_pick_project or not self.auth:
                raise Failure("external")
            from .desktop_projects import remember_project

            try:
                project = remember_project(data["path"])
            except (ValueError, OSError, RuntimeError):
                raise Failure("projectFolder") from None
            roots = await self.http("projects")
            if project not in roots:
                raise Failure("projectFolder")
            return {"project": project, "projects": roots}
        if op == "create":
            fields(data, "title", "project", "model", "mode")
            return await self.http("sessions", "POST", data)
        if op == "unwatch":
            fields(data, "subscription")
            await self.unwatch(identifier(data["subscription"]))
            return None
        if op in {"job", "activity", "pause", "resume", "cancel", "approval"}:
            route = "jobs/" + identifier(data.get("jid"))
            if op == "activity":
                fields(data, "jid", "after")
                return await self.http(route + "/activity", after=cursor(data.get("after", 0)))
            if op == "approval":
                fields(data, "jid", "approval_id", "allow")
                return await self.http(route + "/approval", "POST", {
                    "approval_id": identifier(data.get("approval_id")), "allow": data["allow"],
                })
            fields(data, "jid")
            if op == "job":
                return await self.http(route)
            return await self.http(f"{route}/{op}", "POST")

        sid = identifier(data.get("sid"))
        route = f"sessions/{sid}"
        body = {k: v for k, v in data.items() if k != "sid"}
        if op == "watch":
            fields(body, "after", "subscription")
            after = cursor(body["after"])
            subscription = identifier(body["subscription"])
            async with self.subscriptions:
                await self._end_stream()
                self.subscription = subscription
                self.watch = asyncio.create_task(self.stream(sid, subscription, after))
            return None
        if op == "update":
            fields(body, "title", "model", "mode")
            return await self.http(route, "PATCH", body)
        if op in {"jobs", "history"}:
            fields(body, "before")
            if "before" in body:
                (identifier if op == "jobs" else cursor)(body["before"])
            return await self.http(f"{route}/{op}", **body)
        if op == "files":
            fields(body, "path", "offset")
            return await self.http(route + "/files", **body)
        if op == "submit":
            fields(body, "text", "request_id", "attachments")
            identifier(body.get("request_id"))
            body["progress"] = True
            # This is the only automatically retried mutation. SQLite checks both
            # request_id and content. Approvals and control actions are never retried.
            for attempt in range(2):
                try:
                    return await self.http(route + "/jobs", "POST", body)
                except TRANSIENT:
                    if attempt:
                        raise
                    await asyncio.sleep(0.2)
        raise Failure("invalid")


def write(value):
    sys.stdout.buffer.write(json.dumps(value, ensure_ascii=False, allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.flush()


async def run(port):
    bridge = Bridge(port, write)
    pending = set()

    async def answer(message):
        reply = {"id": message["id"]}
        try:
            reply["result"] = await bridge.dispatch(message["op"], message["data"])
        except Failure as exc:
            reply["error"] = exc.data
        except (KeyError, ValueError, TypeError):
            reply["error"] = {"code": "invalid"}
        except httpx.TimeoutException:
            reply["error"] = {"code": "timeout"}
        except httpx.HTTPError:
            reply["error"] = {"code": "offline"}
        # A sidecar fault must resolve its own IPC request. Do not reflect
        # exception messages that might contain credentials or request bodies.
        except Exception as exc:  # noqa: BLE001
            reply["error"] = {"code": "runtime", "detail": type(exc).__name__}
        write(reply)

    try:
        while line := await asyncio.to_thread(sys.stdin.buffer.readline):
            message = json.loads(line)
            if len(pending) >= 32:
                write({"id": message["id"], "error": {"code": "busy"}})
                continue
            task = asyncio.create_task(answer(message))
            pending.add(task)
            task.add_done_callback(pending.discard)
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await bridge.close()


def main():
    port = int(os.getenv("CHLOE_DESKTOP_PORT", "8765"))
    loopback(port)
    if sys.argv[1:] == ["--serve"]:
        from .desktop_server import ManagedServer

        try:
            server = ManagedServer(port)
        except (KeyError, ValueError, OSError, RuntimeError):
            return 3
        return asyncio.run(server.run())
    if sys.argv[1:]:
        return 2
    asyncio.run(run(port))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
