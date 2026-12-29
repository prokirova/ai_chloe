"""Project operations shared by the coding loop and user commands."""

import re
import shlex
import sqlite3
import subprocess

from .. import config, memory, models, execution
from ..registry import ToolRegistry
from . import intelligence
from .checkpoints import Checkpoints
from .edits import parse_patch
from .git import Git
from .processes import Terminals, arguments, detect_tests, run_tests
from .workspace import Workspace

MODES = ("plan", "build", "debug", "review")
HELP = """/mode plan|build|debug|review · /plan /build /debug /review [задание]
/tree [папка] · /read файл [начало конец] · /search текст · /symbols [имя]
/rules [путь] · /lsp definition|references|hover файл строка столбец
/status · /diff [путь] · /staged · /log · /branches · /branch имя · /switch имя
/patch файл.diff · /checkpoint [метка] · /checkpoints · /rollback [номер]
/test [команда] · /testcmd [команда|auto] · /inspect [файл] · /delegate задание
/start имя программа аргументы · /send имя текст · /output имя · /stop имя · /terminals
/model [имя] · /models · /api [модель] · /local [профиль] · /new · /project · /help · /close"""
LOCAL_TASKS = "/tasks · /resume [номер] · /discard номер"
SERVER_TASKS = "/jobs · /pause ID · /resume ID · /cancel ID · /follow ID · /history · /tools"


class Declined(Exception):
    """A refused operation ends this turn. The model may not route around a refusal."""


def number(value):
    if not value.isdecimal() or len(value) > 18 or int(value) <= 0:
        raise ValueError("Нужен положительный номер.")
    return int(value)


class Project:
    def __init__(
        self,
        root,
        *,
        session="cli",
        mode="plan",
        model=None,
        confirm=None,
        notify=None,
        apply=False,
        allow_tests=False,
        test_command=None,
        timeout=120,
        registry=None,
    ):
        self.workspace = Workspace(root)
        self.git = Git(self.workspace)
        self.store = Checkpoints(self.workspace)
        self.terminals = Terminals(self.workspace.root)
        self.session = f"coding:{session}:{self.workspace.identity}"
        self.confirm = confirm or (lambda question: False)
        self.notify = notify or (lambda message: None)
        self.apply = apply
        self.allow_tests = allow_tests
        self.test_command = arguments(test_command) if test_command else None
        self.timeout = int(timeout)
        self.registry = registry or ToolRegistry()
        if not 1 <= self.timeout <= 3600:
            raise ValueError("Таймаут тестов должен быть от 1 до 3600 секунд.")
        self.model = model or memory.model(self.session) or memory.model(session) or config.LLM_PROVIDER
        self.exit_code = 0
        self.set_mode(mode)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.terminals.close()

    def set_mode(self, mode):
        mode = mode.strip().lower()
        if mode not in MODES:
            raise ValueError("Выберите plan, build, debug или review.")
        if mode != "build" and self.terminals.sessions:
            raise ValueError("Сначала остановите процессы через /stop.")
        self.mode = mode
        return f"Режим {mode}"

    def require(self, *modes):
        if self.mode not in modes:
            raise PermissionError(f"Режим {self.mode} запрещает операцию. Доступно в {'/'.join(modes)}.")

    def approve(self, question, kind="action", **details):
        execution.check()
        if not execution.ask(self.confirm, question, kind, **details):
            raise Declined("Операция отклонена.")
        execution.check()

    def profile(self):
        from ..llm import validate_profile

        profile = models.resolve(self.model)
        if host := profile.remote_host:
            self.approve(
                f"Передать запрос, контекст проекта и результаты инструментов на {host} для этого задания?",
                "cloud", host=host,
            )
        return validate_profile(profile)

    def write(self, changes, label, checkpoint=None, *, before_write=None, rules=None):
        self.require("build")
        if not self.apply:
            preview = "".join(item.diff() for item in changes)
            self.approve(f"{preview}\nПрименить эти изменения в {self.workspace.root}?", "patch", preview=preview,
                         paths=[str(self.workspace.path(item.path)) for item in changes])
        if rules is not None and any(self.workspace.rules(path) != known for path, known in rules.items()):
            raise ValueError("За время подтверждения изменились AGENTS.md. Прочтите правила заново.")
        execution.check()
        number = self.store.apply(changes, label, checkpoint, before_write=before_write)
        execution.emit("checkpoint.saved", number=number)
        return number

    def tests(self, custom=None):
        self.require("build", "debug")
        argv = arguments(custom) if custom else self.test_command or detect_tests(self.workspace)
        if not argv:
            raise ValueError("Тесты не определены. Задайте команду через /testcmd.")
        if not self.allow_tests or custom:
            self.approve(
                f"Запустить тесты с правами пользователя в {self.workspace.root}?\n{shlex.join(argv)}",
                "tests", paths=[str(self.workspace.root)], preview=shlex.join(argv),
            )
        self.notify("Тесты · " + shlex.join(argv))
        with execution.operation("tests") as status:
            result = run_tests(self.workspace.root, argv, self.timeout)
            status.update(ok=result.ok, code=result.code, seconds=result.seconds)
            status.update(execution.evidence(result.report()))
            return result

    def terminal(self, action, name="", value=""):
        self.require("build")
        if action in ("start", "send", "stop"):
            self.approve(
                f"Терминал {name} · {action} · {self.workspace.root}\n{value}\nРазрешить с правами пользователя?",
                "command", paths=[str(self.workspace.root)], preview=f"/{action} {name}\n{value}",
            )
        return self.terminals.execute(action, name, value)

    def lsp(self, action, path, line, column):
        self.require("build", "debug")
        self.approve(f"Запустить локальный Python LSP для проекта {self.workspace.root}?")
        return intelligence.lsp(self.workspace, action, path, line, column)

    def ask(self, task, resume=None):
        from .runtime import CodingRun

        self.exit_code = 0
        return CodingRun(self, self.mode, self.profile()).run(task, resume)

    def command(self, text):
        self.exit_code = 0
        try:
            return self._dispatch(text.strip())
        except sqlite3.Error as exc:
            self.exit_code = 1
            return f"Ошибка локальной базы данных — {exc}. Перед повтором проверьте /checkpoints и /diff."
        except (ValueError, TypeError, OSError, RuntimeError, Declined, subprocess.SubprocessError) as exc:
            self.exit_code = 1
            return f"Ошибка — {exc}"

    def _dispatch(self, text):
        from .runtime import CodingRun

        if not text:
            return ""
        if models.local_request(text):
            text = "/local"
        if not text.startswith("/"):
            return self.ask(text)
        cmd, *rest = text.split(maxsplit=1)
        arg = rest[0] if rest else ""
        cmd = cmd[1:].lower()
        ws = self.workspace
        if cmd in MODES:
            result = self.set_mode(cmd)
            return self.ask(arg) if arg else result
        if cmd == "mode":
            return self.set_mode(arg) if arg else self.mode
        if cmd == "help":
            return HELP + "\n" + (SERVER_TASKS if execution.active() else LOCAL_TASKS)
        if cmd == "project":
            return f"{ws.root} · {self.mode} · {self.model}"
        if "/" + cmd in models.COMMANDS:
            self.model, reply = models.select(self.session, self.model, "/" + cmd, arg)
            return reply
        if cmd == "tree":
            return ws.overview(arg.strip('"'), 400)
        if cmd == "read":
            match = re.fullmatch(r"(.+?)(?:\s+(\d+)(?:\s+(\d+))?)?", arg)
            if not match:
                raise ValueError("/read файл [начало конец]")
            name, a, b = match.groups()
            return ws.excerpt(name.strip('"'), a or 1, b)
        if cmd == "search":
            return ws.search(arg)
        if cmd == "symbols":
            return intelligence.symbols(ws, arg)
        if cmd == "rules":
            return "\n".join(f"[{k}]\n{v}" for k, v in ws.rules(arg.strip('"')).items()) or "Нет AGENTS.md."
        if cmd == "lsp":
            action, location = arg.split(maxsplit=1)
            path, line, column = location.rsplit(maxsplit=2)
            return self.lsp(action, path.strip('"'), line, column)
        if cmd == "inspect":
            return intelligence.review(ws, self.git, arg.strip('"'))
        if cmd == "status":
            return self.git.status()
        if cmd in {"diff", "staged"}:
            return self.git.diff(arg.strip('"'), "staged" if cmd == "staged" else "all")
        if cmd == "log":
            return self.git.log()
        if cmd == "branches":
            return self.git.branches()
        if cmd in {"switch", "branch"}:
            self.require("build")
            if self.terminals.sessions:
                raise ValueError("Сначала остановите процессы через /stop.")
            self.approve(f"Git · {cmd} {arg} · {ws.root}?")
            return self.git.switch(arg, create=cmd == "branch")
        if cmd == "patch":
            self.require("build")
            changes = parse_patch(ws, ws.read(arg.strip('"')))
            return f"Патч применён. Снимок #{self.write(changes, arg)}."
        if cmd == "checkpoint":
            self.require("build")
            return f"Снимок #{self.store.snapshot(arg)}."
        if cmd == "checkpoints":
            return self.store.list()
        if cmd == "rollback":
            self.require("build")

            def preview(n, changes):
                diff = "".join(c.diff() for c in changes)
                return execution.ask(
                    self.confirm, diff + f"\nВосстановить снимок #{n}?", "restore",
                    preview=diff, checkpoint=n, paths=[str(ws.path(c.path)) for c in changes],
                )

            n = self.store.restore(number(arg) if arg else None, confirm=preview)
            return f"Восстановлен снимок #{n}."
        if cmd == "testcmd":
            if arg:
                self.require("build", "debug")
                self.test_command = None if arg == "auto" else arguments(arg)
            return shlex.join(self.test_command or detect_tests(ws) or []) or "Нет команды."
        if cmd == "test":
            result = self.tests(arg)
            self.exit_code = int(not result.ok)
            return result.report()
        if cmd == "terminals":
            return self.terminal("list")
        if cmd in ("start", "send", "stop", "output"):
            name, _, value = arg.partition(" ")
            return self.terminal(cmd, name, value)
        if cmd == "delegate":
            if not arg:
                raise ValueError("Укажите подзадачу для анализа.")
            return CodingRun(self, "plan", self.profile(), child=True).run(arg)
        if cmd == "new":
            if arg:
                raise ValueError("Для очистки истории введите /new без аргументов.")
            memory.reset(self.session)
            return "История проекта очищена. Снимки и файлы сохранены."
        if cmd == "tasks":
            return (
                "\n".join(
                    f"#{n} · {s.get('mode', '?')} · {goal}" for n, goal, s in memory.tasks(self.session)
                )
                or "Нет прерванных задач."
            )
        if cmd == "resume":
            return self.ask("", number(arg) if arg else 0)
        if cmd == "discard":
            if not memory.discard(self.session, number(arg)):
                self.exit_code = 1
                return "Задача недоступна."
            return "Задача убрана."
        raise ValueError("Неизвестная команда проекта. Список — /help.")
