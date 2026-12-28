"""Read-only Git operations for models. Branch mutations are user commands only."""

import os
import shutil
import subprocess

from .edits import Change
from .workspace import shorten


class Git:
    def __init__(self, workspace):
        self.workspace = workspace
        self.binary = shutil.which("git")

    @property
    def available(self):
        return self.binary and (self.workspace.root / ".git").exists()

    def _run(self, *args, check=True):
        if not self.available:
            raise ValueError("Требуется Git и корень репозитория с .git.")
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
        env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1")
        result = subprocess.run(
            [
                self.binary,
                "--no-pager",
                "--literal-pathspecs",
                "-c",
                "core.quotepath=false",
                "-c",
                "core.fsmonitor=false",
                "-c",
                f"core.hooksPath={os.devnull}",
                *args,
            ],
            cwd=self.workspace.root,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode and check:
            raise ValueError(shorten(result.stderr.decode("utf8", "replace"), 1000) or "Ошибка Git.")
        return result.stdout.decode("utf-8", "replace")

    def changes(self):
        rows = self._run("status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all").split(
            "\0"
        )
        for row in rows:
            if not row:
                continue
            name = row[3:]
            try:
                if self.workspace.path(name).is_dir():
                    continue
                self.workspace.raw(name, missing=True)
            except (OSError, ValueError):
                continue
            yield row[:2], name

    def status(self):
        head = (
            self._run("branch", "--show-current").strip()
            or self._run("rev-parse", "--short", "HEAD").strip()
        )
        lines = [f"{code} {name}" for code, name in self.changes()]
        return f"HEAD {head}\n" + ("\n".join(lines) or "Нет видимых изменений.")

    def log(self, count=12):
        return self._run("log", "--oneline", "--no-decorate", f"-{max(1, min(int(count), 100))}").strip()

    def branches(self):
        return self._run("branch", "--no-color", "--list").strip() or "Нет локальных веток."

    def switch(self, name, create=False):
        if not isinstance(name, str) or name.startswith("-") or name.startswith("@") or name == "HEAD":
            raise ValueError("Некорректное имя ветки.")
        self._run("check-ref-format", "--branch", name)
        if self._run("status", "--porcelain=v1", "--untracked-files=normal"):
            raise ValueError("Перед сменой ветки сохраните изменения в Git.")
        self._run("switch", "--no-guess", "--no-overwrite-ignore", *(["-c"] if create else []), name)
        return self.status()

    def diff(self, path="", scope="all", limit=48000):
        if scope not in {"all", "staged", "working"}:
            raise ValueError("Ожидается all, staged или working.")
        if path:
            path = self.workspace.path(path).relative_to(self.workspace.root).as_posix()
        changes = [
            (code, name)
            for code, name in self.changes()
            if not path or name == path or name.startswith(path + "/")
        ]
        base = self._run("rev-parse", "--verify", "HEAD", check=False).strip() if scope == "all" else ""
        chunks = []
        for code, name in changes:
            if code == "??" or (scope == "all" and not base):
                if scope == "staged":
                    continue
                data = self.workspace.raw(name, missing=True)
                chunk = Change(name, None, data).diff() if data is not None else ""
            else:
                ref = ["--cached"] if scope == "staged" else [base] if base else []
                chunk = self._run(
                    "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames", *ref, "--", name
                )
            if chunk:
                chunks.append(chunk)
                if sum(map(len, chunks)) > limit:
                    chunks.append("\n… [показана часть файлов]")
                    break
        return shorten("".join(chunks), limit) or "Нет видимых изменений."
