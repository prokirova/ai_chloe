"""Approved project processes, bounded output and test diagnostics."""

import codecs
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from .. import execution
from ..migration import LEGACY_PREFIX
from .workspace import shorten


def arguments(command):
    if isinstance(command, str):
        if command.lstrip().startswith("["):
            command = json.loads(command)
        else:
            lexer = shlex.shlex(command, posix=True)
            lexer.whitespace_split = True
            lexer.commenters = ""
            if os.name == "nt":
                lexer.escape = ""
            command = list(lexer)
    if (
        not isinstance(command, (list, tuple))
        or not command
        or not all(isinstance(x, str) and "\0" not in x for x in command)
        or not command[0]
    ):
        raise ValueError("Укажите программу и аргументы.")
    return list(command)


def environment():
    # Children still execute with the user's OS privileges. Never auto-approve arbitrary programs.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(LEGACY_PREFIX) and not re.search(
            r"^CHLOE_|^GIT_|^PYTHONPATH$|^PYTHONHOME$|TOKEN|PASSWORD|SECRET|API_KEY|PRIVATE_KEY|^TELEGRAM_",
            k,
            re.I,
        )
    }
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", GIT_TERMINAL_PROMPT="0")
    return env


def stop_process(process):
    if process.poll() is not None:
        return
    try:
        descendants = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        descendants = []
    try:
        if os.name == "nt":
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for child in descendants:
        try:
            child.terminate()
        except psutil.Error:
            pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    _, alive = psutil.wait_procs(descendants, timeout=1)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass


class Process:
    def __init__(self, root, command, interactive):
        self.argv = arguments(command)
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.writing = threading.Lock()
        self.output = ""
        self.total = 0
        self.process = subprocess.Popen(
            self.argv,
            cwd=root,
            stdin=subprocess.PIPE if interactive else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=environment(),
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        with self.process.stdout as stream:
            while True:
                data = stream.read1(8192)
                chunk = decoder.decode(data, final=not data)
                with self.lock:
                    self.total += len(chunk)
                    self.output = (self.output + chunk)[-128000:]
                if not data:
                    return

    def tail(self, limit=8000):
        if self.process.poll() is not None:
            self.reader.join(timeout=1)
        with self.lock:
            text = self.output[-limit:]
            prefix = "… [начало вывода опущено]\n" if self.total > len(text) else ""
        return prefix + re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text.replace("\r\n", "\n"))

    def status(self):
        code = self.process.poll()
        status = "running" if code is None else f"exit={code}"
        return f"pid={self.process.pid} {status}" + (
            " · ввод ожидает чтения" if self.writing.locked() else ""
        )

    def send(self, value):
        if self.process.poll() is not None or not isinstance(value, str) or len(value.encode()) > 2048:
            raise ValueError("Процесс завершён или ввод превышает 2048 байт.")
        if not self.writing.acquire(blocking=False):
            raise ValueError("Процесс ещё не прочитал предыдущий ввод.")

        def write():
            try:
                self.process.stdin.write((value + "\n").encode("utf8"))
                self.process.stdin.flush()
            except (OSError, ValueError):
                with self.lock:
                    self.output += "\n[Ввод не принят процессом]"
            finally:
                self.writing.release()

        # A subprocess which never drains stdin must not block /stop.
        sender = threading.Thread(target=write, daemon=True)
        sender.start()
        sender.join(timeout=0.3)

    def close(self):
        stop_process(self.process)
        if self.process.stdin:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        self.reader.join(timeout=1)


class Terminals:
    def __init__(self, root):
        self.root = root
        self.sessions = {}

    def close(self):
        for process in self.sessions.values():
            process.close()
        self.sessions.clear()

    def execute(self, action, name="", value=""):
        if action == "list":
            return (
                "\n".join(f"{key} · {p.status()}" for key, p in self.sessions.items()) or "Нет процессов."
            )
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", name):
            raise ValueError("Укажите короткое имя процесса без пробелов.")
        if action == "start":
            if name in self.sessions:
                raise ValueError("Имя занято. Освободите его через /stop.")
            if len(self.sessions) >= 8:
                raise ValueError("Уже открыто восемь терминалов.")
            self.sessions[name] = Process(self.root, value, True)
        if name not in self.sessions:
            raise ValueError("Нет процесса с таким именем.")
        proc = self.sessions[name]
        if action == "send":
            proc.send(value)
        elif action == "stop":
            proc.close()
            del self.sessions[name]
        elif action not in ("start", "output"):
            raise ValueError("Неизвестная операция терминала.")
        return f"{name} · {proc.status()}\n{proc.tail()}"


@dataclass(frozen=True)
class TestResult:
    argv: list
    code: int | None
    output: str
    seconds: float
    syntax_errors: tuple[str, ...] = ()

    @property
    def pytest_counts(self):
        if not any(
            Path(arg).stem.lower() in {"pytest", "py.test"} or arg == "py.test" for arg in self.argv
        ):
            return ""
        for line in reversed(self.output.splitlines()):
            counts = re.findall(
                r"\b\d+ (?:passed|failed|skipped|deselected|xfailed|xpassed|errors?)\b", line
            )
            if counts:
                return ", ".join(counts)
        return ""

    @property
    def ok(self):
        if (
            self.syntax_errors
            or self.code != 0
            or re.search(
                r"(?im)^(?:Ran 0 tests?\b|no tests (?:ran|found)|(?:[#ℹ] )?(?:tests|pass) 0\b|.*\b0 passing\b)",
                self.output,
            )
        ):
            return False
        counts = self.pytest_counts
        if counts:
            return bool(re.search(r"\b[1-9]\d* passed", counts)) and not re.search(
                r"\b[1-9]\d* (?:failed|errors?)", counts
            )
        return True

    def summary(self):
        status = "таймаут" if self.code is None else f"exit={self.code}"
        verdict = "пройдены" if self.ok else "не подтверждены"
        if self.syntax_errors:
            verdict = "не подтверждают исправность кода. Ошибок синтаксиса — " + str(
                len(self.syntax_errors)
            )
        counts = self.pytest_counts
        result = f"{counts} · " if counts else ""
        return f"Тесты {verdict} · {result}{status} · {self.seconds:.2f} с · {shlex.join(self.argv)}"

    def report(self):
        important = []
        for line in self.output.splitlines():
            if re.search(
                r"FAILED|ERROR|^\s*E\s+|(?:Error|Exception):|File \".+\", line \d+|\.\w+:\d+", line
            ):
                important.append(line[:350])
        diagnostics = "\n".join([*self.syntax_errors[:10], *important[-12:]])
        tail = shorten(self.output, 6000)
        return (
            self.summary()
            + "\n"
            + (diagnostics + "\n" if diagnostics and diagnostics not in tail else "")
            + tail
        )


def project_python(root, *, allow_project=True):
    """A frozen Desktop runtime is not an interpreter for pytest or pylsp."""
    venv = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if allow_project and venv.is_file():
        return str(venv)
    if not getattr(sys, "frozen", False):
        return sys.executable
    python = shutil.which("python" if os.name == "nt" else "python3")
    if python and not allow_project and Path(python).resolve().is_relative_to(root.resolve()):
        raise ValueError("Для навигации по коду нужен независимый от проекта Python с pylsp.")
    if not python:
        raise ValueError("Установите Python для проекта или создайте в нём .venv.")
    return python


def detect_tests(workspace):
    root = workspace.root

    def visible(name):
        try:
            return workspace.path(name).is_file()
        except (ValueError, OSError):
            return False

    def has_python_tests():
        if visible("pytest.ini") or visible(".pytest.ini"):
            return True
        if any(visible(p.name) for pattern in ("test*.py", "*_test.py") for p in root.glob(pattern)):
            return True
        for directory in ("tests", "test"):
            try:
                if workspace.path(directory).is_dir() and any(
                    f.endswith(".py") for f in workspace.files(directory)
                ):
                    return True
            except OSError:
                continue
        return False

    def pytest_command():
        python = project_python(root)
        return [python, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider"]

    if has_python_tests():
        return pytest_command()
    if visible("package.json"):
        spec = json.loads(workspace.read("package.json"))
        if isinstance(spec, dict) and isinstance(spec.get("scripts"), dict) and spec["scripts"].get("test"):
            scripts = spec["scripts"]
            npm = shutil.which("npm")
            if (
                not npm
                and scripts["test"] == "node --test"
                and not scripts.get("pretest")
                and not scripts.get("posttest")
            ):
                node = shutil.which("node")
                if node:
                    return [node, "--test"]
            return [npm or "npm", "test"]
    for name, command in (
        ("go.mod", ["go", "test", "./..."]),
        ("Cargo.toml", ["cargo", "test"]),
        ("pom.xml", ["mvn", "test"]),
        ("build.gradle", ["gradle", "test"]),
        ("build.gradle.kts", ["gradle", "test"]),
    ):
        if visible(name):
            return command
    if any(visible(p.name) for pattern in ("*.sln", "*.csproj") for p in root.glob(pattern)):
        return ["dotnet", "test"]
    if any(visible(name) for name in ("pyproject.toml", "setup.py", "setup.cfg", "tox.ini")):
        return pytest_command()
    return None


def run_tests(root, command, timeout=120):
    execution.check()
    proc = Process(root, command, False)
    try:
        deadline = time.monotonic() + timeout
        code = None
        while (remaining := deadline - time.monotonic()) > 0:
            execution.check()
            try:
                code = proc.process.wait(timeout=min(0.2, remaining))
                break
            except subprocess.TimeoutExpired:
                pass
    finally:
        proc.close()
    return TestResult(proc.argv, code, proc.tail(64000), time.monotonic() - proc.started)
