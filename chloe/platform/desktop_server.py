"""Lifecycle of a server started by Chloe Desktop, independent of the window."""

import asyncio
import json
import os
import time
from pathlib import Path

import uvicorn

from .. import config
from .api import create_app
from .auth import credential


def projects():
    """Only operator configuration can extend access, never a renderer request."""
    file = config.HOME / "desktop.json"
    values = os.getenv("CHLOE_DESKTOP_PROJECTS")
    if values:
        roots = json.loads(values)
    elif file.is_file():
        roots = json.loads(file.read_text("utf-8-sig"))["projects"]
    else:
        return []
    if not isinstance(roots, list) or not all(isinstance(p, str) and Path(p).is_absolute() for p in roots):
        raise ValueError("Invalid project roots")
    return roots


class ManagedServer:
    def __init__(self, port, *, grace=45):
        self.grace = grace
        self.touch()
        self.app = create_app(credential(create=True), desktop=self, projects=projects())
        self.server = uvicorn.Server(uvicorn.Config(
            self.app, host="127.0.0.1", port=port, proxy_headers=False, access_log=False,
            ws="none", timeout_graceful_shutdown=3, log_level="warning",
        ))

    def touch(self):
        self.last_window = time.monotonic()

    def stop(self):
        self.server.should_exit = True

    async def _idle(self):
        while not self.server.should_exit:
            await asyncio.sleep(1)
            if (self.server.started and time.monotonic() - self.last_window > self.grace
                    and self.app.state.service.drain_if_idle()):
                self.stop()

    async def run(self):
        guard = asyncio.create_task(self._idle())
        try:
            await self.server.serve()
        finally:
            guard.cancel()
        return 0 if self.server.started else 2
