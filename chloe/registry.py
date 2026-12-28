"""Tool discovery and dispatch. Only trusted local application code can register tools."""

import copy
import json
import re
from dataclasses import dataclass
from typing import Callable

from . import execution


class UncertainToolResult(RuntimeError):
    """The handler started but did not return usable evidence of its effects."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    source: str
    handler: Callable
    validator: object

    def schema(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.parameters),
            },
        }


def builtin_schemas(mode):
    if mode == "chat":
        from .tools import SCHEMAS

        return list(SCHEMAS)
    from .coding.runtime import CHECK, DELEGATE, EDIT, READ

    schemas = list(READ)
    if mode == "build":
        schemas.extend(EDIT)
    if mode in ("build", "debug"):
        schemas.extend(CHECK)
    return [*schemas, DELEGATE]


def _local_refs(value):
    if isinstance(value, list):
        for item in value:
            _local_refs(item)
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"$ref", "$dynamicRef", "$recursiveRef"} and not str(item).startswith("#"):
                raise ValueError("Внешние ссылки в схемах инструментов запрещены.")
            _local_refs(item)


class ToolRegistry:
    """Extensions augment built-ins without mutating global schemas or bypassing permission checks."""

    def __init__(self):
        self._tools = {}

    def register(self, name, description, parameters, handler, *, source="plugin"):
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError
        from referencing import Registry

        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}", name):
            raise ValueError(f"Недопустимое имя инструмента: {name}")
        if name in self._tools or any(
            item["function"]["name"] == name for mode in ("chat", "build") for item in builtin_schemas(mode)
        ):
            raise ValueError(f"Имя инструмента уже занято: {name}")
        if not callable(handler) or not isinstance(description, str) or not description.strip():
            raise ValueError("Нужны описание и обработчик инструмента.")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise ValueError("Инструменту нужна JSON Schema типа object.")
        if len(json.dumps(parameters, allow_nan=False)) > 32768:
            raise ValueError("Слишком большая схема инструмента.")
        schema = copy.deepcopy(parameters)
        _local_refs(schema)
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ValueError(f"Неверная схема инструмента {name}.") from exc
        validator = Draft202012Validator(schema, registry=Registry())
        self._tools[name] = Tool(name, description[:1200], schema, source, handler, validator)

    def __contains__(self, name):
        return name in self._tools

    def names(self):
        return list(self._tools)

    def select(self, names):
        result = ToolRegistry()
        for name in names:
            if name not in self:
                raise ValueError(f"Неизвестное расширение: {name}")
            result._tools[name] = self._tools[name]
        return result

    def schemas(self, mode, allowed=None):
        result = []
        for entry in self.catalog(mode, allowed):
            entry.pop("source")
            result.append({"type": "function", "function": entry})
        return result

    def catalog(self, mode, allowed=None):
        result = [
            {**copy.deepcopy(item["function"]), "source": "builtin"}
            for item in builtin_schemas(mode)
            if allowed is None or item["function"]["name"] in allowed
        ]
        if mode in {"chat", "build"}:
            result.extend(
                {**t.schema()["function"], "source": t.source}
                for t in self._tools.values()
                if allowed is None or t.name in allowed
            )
        if mode == "chat":
            from .tools import TOOL_GROUPS

            actions = {item["name"] for item in result} - {"plan_task", "select_tools"}
            for item in result:
                if item["name"] == "plan_task":
                    steps = item["parameters"]["properties"]["steps"]
                    steps["items"]["properties"]["tool"]["enum"] = sorted(actions)
                if item["name"] == "select_tools":
                    groups = sorted(k for k, v in TOOL_GROUPS.items() if v & actions)
                    item["parameters"]["properties"]["group"]["enum"] = groups
        return result

    def invoke(self, name, arguments, confirm, *, before=None):
        if name not in self:
            raise ValueError(f"Неизвестное расширение: {name}")
        tool = self._tools[name]
        encoded = json.dumps(arguments, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if len(encoded) > 16000 or not isinstance(arguments, dict):
            raise ValueError("Аргументы должны быть объектом JSON до 16000 символов.")
        try:
            error = next(tool.validator.iter_errors(arguments), None)
        except Exception as exc:
            raise ValueError("Не удалось проверить схему инструмента.") from exc
        if error:
            raise ValueError(f"Аргументы {name} не соответствуют схеме ({error.validator}).")
        execution.check()
        if not confirm(f"Вызвать расширение {name} ({tool.source}) с этими данными?\n{encoded}"):
            raise PermissionError("Вызов расширения отклонён.")
        execution.check()
        if before:
            before()
        try:
            result = tool.handler(json.loads(encoded))
            if not isinstance(result, str):
                result = json.dumps(result, ensure_ascii=False, allow_nan=False)
            if len(result) > 32000:
                result = result[:32000] + "\n[результат сокращён]"
            result.encode("utf-8")  # Check before clearing the durable in-flight marker.
            return result
        except Exception:
            # A failed response does not prove the extension had no side effects.
            # Do not pass private exception contents to the model or retry the action.
            raise UncertainToolResult(
                f"Результат расширения {name} неизвестен. Проверьте выполненные действия вручную."
            ) from None
