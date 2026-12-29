"""Source navigation using Tree-sitter and the Python Language Server."""

import ast
import importlib
import os
import re
import subprocess
import threading
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from .processes import environment, project_python, stop_process
from .workspace import shorten

GRAMMARS = {
    ".py": ("python", "language"),
    ".pyi": ("python", "language"),
    ".js": ("javascript", "language"),
    ".jsx": ("javascript", "language"),
    ".cjs": ("javascript", "language"),
    ".mjs": ("javascript", "language"),
    ".ts": ("typescript", "language_typescript"),
    ".tsx": ("typescript", "language_tsx"),
}
DECLARATIONS = {
    "function_definition",
    "class_definition",
    "function_declaration",
    "method_definition",
    "class_declaration",
    "generator_function_declaration",
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
    "abstract_class_declaration",
    "method_signature",
}


@lru_cache
def grammar(suffix):
    from tree_sitter import Language

    module, func = GRAMMARS[suffix]
    return Language(getattr(importlib.import_module("tree_sitter_" + module), func)())


def parse(suffix, text):
    from tree_sitter import Parser

    return Parser(grammar(suffix)).parse(text.encode()).root_node


def walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.named_children))


def symbols(workspace, query="", path="", limit=100):
    names = [path] if path and workspace.path(path).is_file() else workspace.files(path)
    hits = []
    for name in names:
        suffix = Path(name).suffix.lower()
        if suffix not in GRAMMARS:
            continue
        try:
            text = workspace.read(name)
        except (OSError, ValueError):
            if name == path:
                raise
            continue
        if query.casefold() not in text.casefold():
            continue
        for node in walk(parse(suffix, text)):
            if node.type == "assignment":
                # Module and class variables are useful in an overview. Local names only
                # belong in a targeted search. Do not mistake obj.attr or arr[i] for definitions.
                left = node.child_by_field_name("left")
                if not left or left.type != "identifier":
                    continue
                if not query and node.parent and node.parent.parent:
                    scope = node.parent.parent
                    if scope.type != "module" and not (
                        scope.parent and scope.parent.type == "class_definition"
                    ):
                        continue
                identifier = left
            elif node.type in DECLARATIONS or node.type == "variable_declarator":
                identifier = node.child_by_field_name("name")
            else:
                continue
            if not identifier or query.casefold() not in identifier.text.decode().casefold():
                continue
            hits.append(
                f"{name}:{node.start_point.row + 1}-{node.end_point.row + 1} {node.type} {identifier.text.decode()}"
            )
            if len(hits) >= limit:
                return "\n".join(hits) + "\n…"
    return "\n".join(hits) or "Определения не найдены."


def syntax_errors(name, text):
    suffix = Path(name).suffix.lower()
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        if line.startswith(("<<<<<<< ", ">>>>>>> ")):
            yield f"{name}:{i} — маркер конфликта Git"
    if suffix in (".py", ".pyi"):
        try:
            compile(text, name, "exec", dont_inherit=True)
        except (SyntaxError, RecursionError) as exc:
            yield f"{name}:{getattr(exc, 'lineno', 1)} — {exc}"
            return
    elif suffix in GRAMMARS:
        root = parse(suffix, text)
        if root.has_error:
            error = next((node for node in walk(root) if node.is_error or node.is_missing), root)
            yield f"{name}:{error.start_point.row + 1} — синтаксическая ошибка Tree-sitter"


def diagnostics(name, text):
    errors = list(syntax_errors(name, text))
    if errors:
        yield from errors
        return
    if Path(name).suffix.lower() in (".py", ".pyi"):
        for node in ast.walk(ast.parse(text, filename=name)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                last = node.body[-1]
                if isinstance(last, ast.Return) and isinstance(last.value, ast.Call):
                    func = last.value.func
                    if (
                        isinstance(func, ast.Name)
                        and func.id == node.name
                        and all(
                            isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                            for statement in node.body[:-1]
                        )
                    ):
                        yield f"{name}:{last.lineno} — прямой рекурсивный вызов {node.name} без условия выхода, возможен RecursionError"
                for default in node.args.defaults + node.args.kw_defaults:
                    if isinstance(default, (ast.Dict, ast.List, ast.Set)):
                        yield f"{name}:{default.lineno} — изменяемое значение по умолчанию у {node.name}"
            if isinstance(node, ast.ExceptHandler) and not node.type and isinstance(node.body[0], ast.Pass):
                yield f"{name}:{node.lineno} — подавляются все исключения"


def review(workspace, git, path=""):
    names = [path] if path else [name for _, name in git.changes()]
    notes = []
    for name in names:
        if workspace.path(name).is_file():
            notes.extend(diagnostics(name, workspace.read(name)))
    diff = git.diff(path) if git.available else ""
    return shorten(("\n".join(notes) or "Статические проверки не нашли замечаний.") + "\n" + diff, 24000)


def trace_context(workspace, text, limit=4):
    """Locate Python tracebacks and compiler/test file:line diagnostics inside the workspace."""
    matches = re.finditer(
        r'File "([^"\n]+)", line (\d+)|(?:^|[\s(])((?:[A-Za-z]:)?[\w./\\-]+\.\w+):(\d+)', text, re.M
    )
    excerpts = {}
    for match in matches:
        first, lineno, second, row = match.groups()
        try:
            path = Path(first or second)
            if path.is_absolute():
                path = path.relative_to(workspace.root)
            name = path.as_posix()
            line = int(lineno or row)
            excerpt = workspace.excerpt(name, max(1, line - 3), line + 3)
        except (ValueError, OSError):
            continue
        if excerpt != "(нет строк)":
            excerpts[(name, line)] = f"--- {name}:{line} ---\n{shorten(excerpt, 700)}"
        if len(excerpts) >= limit:
            break
    return "\n".join(excerpts.values())


def lsp(workspace, action, path, line, column):
    from pylsp_jsonrpc.endpoint import Endpoint
    from pylsp_jsonrpc.exceptions import JsonRpcException
    from pylsp_jsonrpc.streams import JsonRpcStreamReader, JsonRpcStreamWriter

    if action not in ("definition", "references", "hover") or Path(path).suffix not in (".py", ".pyi"):
        raise ValueError("LSP поддерживает definition, references и hover для Python.")
    source = workspace.read(path)
    lines = source.splitlines()
    line, column = int(line), int(column)
    if not (1 <= line <= len(lines) and 1 <= column <= len(lines[line - 1]) + 1):
        raise ValueError("Строка и столбец должны указывать на текст, начиная с 1.")
    uri = workspace.path(path).as_uri()
    # Code navigation is read-only. Only explicitly approved tests may run
    # the project's own virtual environment, never a background LSP lookup.
    python = project_python(workspace.root, allow_project=False)
    proc = subprocess.Popen(
        [python, "-I", "-B", "-m", "pylsp"],
        cwd=workspace.root,
        env=environment(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=os.name != "nt",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    reader = JsonRpcStreamReader(proc.stdout)
    writer = JsonRpcStreamWriter(proc.stdin)
    endpoint = Endpoint({}, writer.write)
    thread = threading.Thread(target=reader.listen, args=(endpoint.consume,), daemon=True)
    thread.start()
    try:
        endpoint.request(
            "initialize", {"processId": os.getpid(), "rootUri": workspace.root.as_uri(), "capabilities": {}}
        ).result(25)
        endpoint.notify("initialized", {})
        endpoint.notify(
            "textDocument/didOpen",
            {"textDocument": {"uri": uri, "languageId": "python", "version": 1, "text": source}},
        )
        request = {"textDocument": {"uri": uri}, "position": {"line": line - 1, "character": column - 1}}
        if action == "references":
            request["context"] = {"includeDeclaration": True}
        result = endpoint.request("textDocument/" + action, request).result(25)
        endpoint.request("shutdown").result(4)
        endpoint.notify("exit")
    except TimeoutError as exc:
        raise TimeoutError("Истекло время ожидания Python LSP.") from exc
    except JsonRpcException as exc:
        raise ValueError(f"Ошибка LSP — {exc}") from exc
    finally:
        writer.close()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            stop_process(proc)
        thread.join(timeout=1)
        reader.close()
        endpoint.shutdown()
    if action == "hover":
        content = (result or {}).get("contents", "")
        if not isinstance(content, list):
            content = [content]
        return (
            shorten(
                "\n".join(
                    item.get("value", "") if isinstance(item, dict) else str(item) for item in content
                )
            )
            or "Нет подсказки."
        )
    locations = []
    for item in result or []:
        address = urlparse(item["uri"])
        if address.scheme != "file" or address.netloc:
            continue
        try:
            relative = Path(url2pathname(address.path)).relative_to(workspace.root).as_posix()
            workspace.path(relative)
        except (OSError, ValueError):
            continue
        pos = item["range"]["start"]
        locations.append(f"{relative}:{pos['line'] + 1}:{pos['character'] + 1}")
    return "\n".join(locations[:100]) or "В проекте нет совпадений."
