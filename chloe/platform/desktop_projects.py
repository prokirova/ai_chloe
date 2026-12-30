"""Project folders selected by a native Desktop dialog, outside the HTTP API."""

import json
import os
import tempfile
from pathlib import Path

from .. import config
from ..coding.workspace import Workspace, checked_stat


def _paths(values):
    if not isinstance(values, list) or not all(isinstance(p, str) and Path(p).is_absolute() for p in values):
        raise ValueError("Invalid project roots")
    return values


def _settings():
    path = config.HOME / "desktop.json"
    if checked_stat(path) is None:
        return {"projects": []}
    settings = json.loads(path.read_text("utf-8-sig"))
    if not isinstance(settings, dict):
        raise ValueError("Invalid desktop configuration")
    _paths(settings.get("projects", []))
    _paths(settings.get("selectedProjects", []))
    return settings


def projects():
    """An explicit operator allowlist remains authoritative."""
    override = os.getenv("CHLOE_DESKTOP_PROJECTS")
    if override:
        return {str(Workspace(p).root) for p in _paths(json.loads(override))}
    settings = _settings()
    roots = {str(Workspace(p).root) for p in settings.get("projects", [])}
    for saved in settings.get("selectedProjects", []):
        try:
            root = Workspace(saved).root
        except (OSError, ValueError, RuntimeError):
            # A disconnected disk or a removed folder must not prevent startup.
            continue
        if root == Path(saved):
            roots.add(str(root))
    return roots


def remember_project(path):
    """Called only on the private native adapter pipe, never with a WebView path."""
    if os.getenv("CHLOE_DESKTOP_PROJECTS"):
        raise PermissionError("Project selection is disabled by the server configuration.")
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError("Invalid folder")
    root = Workspace(path).root
    if Path(path).is_symlink() or not os.access(root, os.R_OK | os.X_OK):
        raise PermissionError("Inaccessible project folder")
    settings = _settings()
    selected = settings.setdefault("selectedProjects", [])
    if str(root) not in selected and str(root) not in settings.get("projects", []):
        selected.append(str(root))
        stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=config.HOME, delete=False)
        temp = Path(stream.name)
        try:
            with stream:
                json.dump(settings, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            temp.replace(config.HOME / "desktop.json")
        finally:
            temp.unlink(missing_ok=True)
    return str(root)
