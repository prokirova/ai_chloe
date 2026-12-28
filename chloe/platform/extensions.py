"""Explicit installation of trusted Python plugins and MCP tools.

A connector is opened only for discovery or a confirmed invocation. The API does
not accept server definitions, executable paths, import strings or credentials.
"""

import asyncio
import importlib
import os
import re
import sys
from contextlib import AsyncExitStack
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import anyio
import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .. import execution
from ..migration import LEGACY_PREFIX
from ..registry import ToolRegistry


class Server(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    url: str | None = None
    bearer_env: str | None = None
    env: list[str] = Field(default_factory=list)
    tools: list[str] = Field(min_length=1, max_length=64)
    timeout: int = Field(default=30, ge=1, le=300)

    @model_validator(mode="after")
    def validate_transport(self):
        if bool(self.command) == bool(self.url):
            raise ValueError("Выберите один транспорт MCP.")
        if self.url:
            u = urlsplit(self.url)
            if self.args or self.env or not u.hostname or u.username or u.password or u.fragment or u.query:
                raise ValueError("Неверная конфигурация HTTP MCP.")
            if u.scheme != "https" and not (
                u.scheme == "http" and u.hostname in {"127.0.0.1", "::1", "localhost"}
            ):
                raise ValueError("HTTP разрешён только для локального MCP.")
        elif self.bearer_env:
            raise ValueError("bearer_env применим только для HTTP.")
        if len(self.tools) != len(set(self.tools)):
            raise ValueError("Повтор имени MCP.")
        return self


class Extensions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    plugins: list[str] = Field(default_factory=list)
    mcp: dict[str, Server] = Field(default_factory=dict)


def _variable(name):
    if name.upper() in {"CHLOE_API_TOKEN", LEGACY_PREFIX + "API_TOKEN", "TELEGRAM_TOKEN"} or not os.getenv(name):
        raise ValueError(f"Переменная {name} недоступна для MCP.")
    return os.environ[name]


async def _exchange(server, folder, tool=None, arguments=None):
    async with AsyncExitStack() as stack:
        if server.command:
            params = StdioServerParameters(
                command=sys.executable if server.command == "$PYTHON" else server.command,
                args=server.args,
                env={key: _variable(key) for key in server.env},
                cwd=folder,
            )
            stream = await stack.enter_async_context(stdio_client(params))
        else:
            headers = {}
            if server.bearer_env:
                headers["Authorization"] = "Bearer " + _variable(server.bearer_env)
            http = await stack.enter_async_context(
                httpx.AsyncClient(
                    headers=headers,
                    follow_redirects=False,
                    trust_env=False,
                    timeout=server.timeout,
                )
            )
            stream = await stack.enter_async_context(streamable_http_client(server.url, http_client=http))
        session = await stack.enter_async_context(ClientSession(stream[0], stream[1]))
        await session.initialize()
        selected = {}
        cursor = None
        for _ in range(32):
            response = await session.list_tools(cursor=cursor)
            for item in response.tools:
                if item.name in server.tools:
                    if item.name in selected:
                        raise ValueError("Повтор имени инструмента MCP.")
                    selected[item.name] = item
            cursor = response.nextCursor
            if not cursor:
                break
        if set(selected) != set(server.tools) or cursor:
            raise ValueError("Список инструментов MCP не соответствует настройкам.")
        if tool is None:
            return selected
        current = selected[tool.name]
        if current.inputSchema != tool.inputSchema or current.description != tool.description:
            raise ValueError("Описание инструмента изменилось. Перезапустите Chloe.")
        result = await session.call_tool(tool.name, arguments)
        if result.isError:
            raise RuntimeError("Сервер MCP сообщил об ошибке.")
        if result.structuredContent is not None:
            return result.structuredContent
        texts = [block.text for block in result.content if block.type == "text"]
        if not texts:
            raise ValueError("MCP не вернул текст или структурированные данные.")
        return "\n".join(texts)


async def _bounded(server, folder, tool, arguments):
    # Keep the SDK's context managers in the same task for startup and teardown.
    async def watch():
        while True:
            await anyio.sleep(0.1)
            try:
                execution.check()
            except execution.Stopped:
                group.cancel_scope.cancel()
                return

    with anyio.fail_after(server.timeout):
        async with anyio.create_task_group() as group:
            group.start_soon(watch)
            try:
                result = await _exchange(server, folder, tool, arguments)
            finally:
                group.cancel_scope.cancel()
        execution.check()
        return result


def _request(alias, server, folder, tool=None, arguments=None):
    try:
        return asyncio.run(_bounded(server, folder, tool, arguments))
    except TimeoutError:
        raise RuntimeError(f"MCP {alias}: превышено время ожидания.") from None
    except Exception:
        # Transport exceptions can include secrets from headers or a service's response.
        raise RuntimeError(
            f"MCP {alias}: не удалось подтвердить результат. Проверьте сервер и список инструментов."
        ) from None


def load_registry(path=None):
    registry = ToolRegistry()
    if path is None:
        return registry
    path = Path(path).expanduser().resolve(strict=True)
    try:
        spec = Extensions.model_validate_json(path.read_text("utf-8-sig"))
    except ValidationError as exc:
        raise ValueError(
            "Неверный формат файла расширений: " + str(exc.errors(include_input=False)[0]["loc"])
        ) from None
    for module in spec.plugins:
        if not all(part.isidentifier() for part in module.split(".")):
            raise ValueError("Укажите имя установленного модуля Python.")
        importlib.import_module(module).register(registry)
    for alias, server in spec.mcp.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,23}", alias):
            raise ValueError("Недопустимый псевдоним сервера MCP.")
        tools = _request(alias, server, path.parent)
        for name, tool in tools.items():
            public_name = re.sub(r"[^A-Za-z0-9_-]", "_", f"mcp_{alias}_{name}")
            registry.register(
                public_name,
                tool.description or name,
                tool.inputSchema,
                partial(_request, alias, server, path.parent, tool),
                source=f"mcp:{alias}",
            )
    return registry
