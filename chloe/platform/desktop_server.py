"""Lifecycle of a server started by Chloe Desktop, independent of the window."""

import asyncio
import os
import time

import uvicorn

from .api import create_app
from .auth import credential
from .desktop_projects import projects


class ManagedServer:
    def __init__(self, port, *, grace=45):
        self.grace = grace
        self.can_pick_project = not os.getenv("CHLOE_DESKTOP_PROJECTS")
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
