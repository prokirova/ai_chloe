"""Bind durable session settings to the existing personal and coding engines."""

import os
import sys

from .. import core, execution, memory, models, tools
from ..agent import Agent
from ..coding.project import MODES, Project
from ..coding.workspace import Workspace, fingerprint
from ..registry import ToolRegistry


def session_key(session):
    key = "api:" + session["id"]
    if session["project"]:
        identity = fingerprint(os.path.normcase(session["project"]).encode())
        return f"coding:{key}:{identity}"
    return key


class Engine:
    def __init__(self, projects=(), registry=None, groups=(), *, managed=False):
        self.managed = managed
        self.registry = registry or ToolRegistry()
        self.roots = {str(Workspace(path).root) for path in projects}
        self.open_projects = {}
        self.allowed = {"plan_task", "select_tools"}
        for group in {"files", "tables", "memory", *groups}:
            self.allowed.update(tools.TOOL_GROUPS[group])
        # Never share an interactive browser, keyboard or screen between jobs.
        self.allowed = {name for name in self.allowed if not name.startswith("browser_")}
        if managed:
            self.allowed.update({"web_search", "fetch_url"})
            if sys.platform == "darwin":
                self.allowed.update({"open_app", "list_apps"})

    def validate_project(self, project):
        if project not in self.roots:
            raise PermissionError("Проект не разрешён при запуске сервера.")
        try:
            root = Workspace(project).root
        except (OSError, ValueError, RuntimeError) as exc:
            raise PermissionError("Разрешённый каталог проекта недоступен. Проверьте путь.") from exc
        if str(root) != project:
            raise PermissionError("Путь к проекту изменился. Проверьте разрешённые каталоги.")

    def validate(self, session):
        project = session["project"]
        if project is not None:
            self.validate_project(project)
            if session["mode"] not in MODES:
                raise ValueError("Недопустимый режим проекта.")
        elif session["mode"] != "chat":
            raise ValueError("Для режима программирования нужен проект.")
        models.resolve(session["model"])
        self.registry.select(session["extensions"])

    def close(self, sid):
        project = self.open_projects.pop(sid, None)
        if project:
            project.close()

    def catalog(self, session):
        registry = self.registry.select(session["extensions"])
        allowed = None if session["project"] else self.allowed.union(registry.names())
        return registry.catalog(session["mode"], allowed)

    def run(self, session, request, task_id, confirm):
        execution.check()
        self.validate(session)
        registry = self.registry.select(session["extensions"])
        key = session_key(session)
        with memory.isolated(key):
            if "tool" in request:
                if session["mode"] not in {"chat", "build"}:
                    raise PermissionError("Для расширений нужен режим chat или build.")
                name = request["tool"]
                with execution.operation("tool", name=name) as status:
                    result = registry.invoke(name, request["arguments"], confirm)
                    status.update(execution.evidence(result))
                return result, True
            text = request["text"]
            literal = request.get("literal", False)
            if session["project"]:
                project = self.open_projects.get(session["id"])
                if not project:
                    project = Project(
                        session["project"],
                        session="api:" + session["id"],
                        mode=session["mode"],
                        model=session["model"],
                    )
                    self.open_projects[session["id"]] = project
                project.registry = registry
                project.model = session["model"]
                project.set_mode(session["mode"])
                try:
                    if task_id is not None:
                        project.confirm = confirm
                        result = project.ask("", resume=task_id)
                    elif literal:
                        project.confirm = confirm
                        result = project.ask(text)
                    else:
                        result = core.project_reply(project, text, confirm)
                    return result, not project.exit_code
                finally:
                    session.update(mode=project.mode, model=project.model)
                    project.confirm = lambda _: False
            token = tools.workspace_only.set(True)
            try:
                agent = Agent(allowed_tools=self.allowed.union(registry.names()), registry=registry,
                              managed=self.managed)
                memory.model(key, session["model"])
                if task_id is not None:
                    result = agent.run("", key, confirm, resume=task_id)
                else:
                    result = core.respond(agent, text, key, confirm, literal=literal)
                session["model"] = memory.model(key)
                return result, not agent.exit_code
            finally:
                tools.workspace_only.reset(token)
