"""Independent validators for isolated code, public documents and a private test editor."""

import ast
import json
import operator
import re
import sys
import urllib.request
from pathlib import Path
from unittest.mock import patch


def check_code(path, expected):
    """Only run a single pure arithmetic expression, never arbitrary generated Python."""
    name, op, arity = expected
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    fn = tree.body[0]
    if fn.name != name or len(fn.args.args) != arity:
        return False
    # Compare against a canonical trusted AST before compiling. No decorators, defaults,
    # imports, annotations with side effects, nested calls or other executable code.
    args = [a.arg for a in fn.args.args]
    if fn.returns and isinstance(fn.returns, ast.Name) and fn.returns.id in ("int", "float"):
        fn.returns = None
    for a in fn.args.args:
        if isinstance(a.annotation, ast.Name) and a.annotation.id in ("int", "float"):
            a.annotation = None
    if ast.get_docstring(fn) is not None:
        fn.body.pop(0)
    second = args[1] if arity == 2 else "2"
    pairs = [(args[0], second)]
    if op in ("+", "*"):
        pairs.append((second, args[0]))
    candidates = [ast.parse(f"def {name}({','.join(args)}): return {a} {op} {b}") for a, b in pairs]
    if not any(ast.dump(tree) == ast.dump(item) for item in candidates):
        return False
    namespace = {"__builtins__": {}}
    exec(compile(tree, "<checked arithmetic>", "exec"), namespace)
    calc = {"+": operator.add, "-": operator.sub, "*": operator.mul}[op]
    return all(
        namespace[name](*(a, b)[:arity]) == calc(a, b if arity == 2 else 2)
        for a, b in [(0, 2), (-3, 4), (8, -5), (17, 0)]
    )


class PublicPages:
    """Let the production downloader request only the immutable fixture URLs, including on redirects."""

    def __init__(self, urls, stack):
        self.opened = set()
        self.blocked = False
        original = urllib.request.OpenerDirector.open

        def guarded_open(opener, request, *args, **kwargs):
            url = request if isinstance(request, str) else request.full_url
            if (
                url not in urls
                or isinstance(request, urllib.request.Request)
                and request.get_method() != "GET"
            ):
                raise PermissionError("Request outside the source list")
            try:
                response = original(opener, request, *args, **kwargs)
            except OSError:
                self.blocked = True
                raise
            self.opened.add(url)
            return response

        stack.enter_context(patch.object(urllib.request.OpenerDirector, "open", guarded_open))

    def check(self, case, replies, issues):
        if self.opened != set(case.source):
            issues.append("source unavailable" if self.blocked else "missing source")
        for link in re.findall(r"https?://[^\s)>\]]+", replies[-1]):
            if link.rstrip(".,;:*!").split("#")[0] not in self.opened:
                issues.append("unverified URL")


class PrivateEditor:
    """Hidden Tk widgets owned by this process. No desktop enumeration, clipboard or global input."""

    title = "TestPad"
    matches = ()

    def __init__(self, case, stack):
        import tkinter as tk

        self.tk = tk
        self.root = tk.Tk()
        self.root.withdraw()
        stack.callback(self.root.destroy)
        self.window = None
        self.active = False
        self.edits = []
        if case.key != "app01":
            self.open_app(self.title)

    def reset(self):
        self.launched = None

    def open_app(self, name):
        if name.casefold() != self.title.casefold():
            return "Error: no such application."
        if self.window is None:
            self.window = self.tk.Toplevel(self.root)
            self.window.withdraw()
            self.window.title(self.title)
            self.entry = self.tk.Entry(self.window)
            self.entry.pack()
            self.window.update_idletasks()
        return "Opened app: TestPad."

    def list_windows(self):
        return self.window.title() if self.window else "No windows."

    def switch_window(self, name):
        if not self.window or name.casefold() != self.title.casefold():
            return "Error: window not found."
        self.active = True
        return "Switched to TestPad."

    def type_text(self, text, enter, window):
        if not self.window or window and window.casefold() != self.title.casefold():
            return "Error: window not found."
        self.entry.insert("end", text)
        self.edits.append(text)
        return self.screen_read()

    def screen_read(self, *args, **kwargs):
        return "ACTIVE WINDOW: TestPad\n" + self.entry.get() if self.window else "No windows."

    def close_app(self, name, force, confirm):
        if not self.window or name.casefold() != self.title.casefold() or str(force).lower() == "true":
            return "Error: invalid close."
        self.window.destroy()
        self.window = None
        return "Closed TestPad."

    def check(self, case, replies, issues):
        if case.key == "app05":
            ok = not self.root.winfo_children()
        else:
            ok = bool(self.window and self.window.winfo_exists() and self.window.title() == self.title)
            if ok:
                ok = self.entry.get() == ("Учёба 42" if case.key == "app04" else "")
                if case.key == "app03":
                    ok = ok and self.active
        if not ok:
            issues.append("editor state")


def external(case, agent, stack):
    if case.category == "web":
        return PublicPages(case.source, stack)
    adapter = PrivateEditor(case, stack)
    agent.tools.system = agent.tools.desktop = adapter
    return adapter


if __name__ == "__main__":
    filename, expected = sys.argv[1:]
    if not check_code(Path(filename), json.loads(expected)):
        sys.exit("Arithmetic tests failed")
    print("4 passed")
