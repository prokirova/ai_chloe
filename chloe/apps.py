"""Opening applications installed on the user's computer (Windows; macOS works too).

Only installed apps can be launched: Start menu entries (including Microsoft Store apps)
on Windows, /Applications on macOS, plus the short list of ALIASES below.
The model never gets to run an arbitrary command through this module.
"""
import difflib
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

SYSTEM = platform.system()  # "Windows", "Darwin", ...

# What the user might say -> app name to look for, or (Windows) a system command.
# Add your own here.
ALIASES = {
    "блокнот": "notepad.exe",
    "калькулятор": "calc.exe",
    "проводник": "explorer.exe",
    "paint": "mspaint.exe",
    "пэйнт": "mspaint.exe",
    "диспетчер задач": "taskmgr.exe",
    "командная строка": "cmd.exe",
    "панель управления": "control.exe",
    "параметры": "ms-settings:",
    "настройки": "ms-settings:",
    "chrome": "google chrome",
    "хром": "google chrome",
    "телеграм": "telegram",
    "телеграмм": "telegram",
    "ворд": "word",
    "эксель": "excel",
    "стим": "steam",
    "дискорд": "discord",
    "спотифай": "spotify",
    "вскод": "visual studio code",
}
if SYSTEM == "Darwin":
    ALIASES.update({"календарь": "calendar", "блокнот": "textedit", "калькулятор": "calculator", "проводник": "finder",
                    "настройки": "system settings", "параметры": "system settings", "терминал": "terminal",
                    "заметки": "notes", "почта": "mail", "карты": "maps", "напоминания": "reminders",
                    "сафари": "safari", "музыка": "music", "фото": "photos", "сообщения": "messages",
                    "часы": "clock", "контакты": "contacts", "файндер": "finder", "просмотр": "preview"})

_SKIP = ("uninstall", "удалить", "удаление", "readme", "help", "справка", "documentation", "release notes")
CACHE_SECONDS = 300
_cache = {"time": 0.0, "apps": {}}


def _norm(s: str) -> str:
    return " ".join((s or "").replace("ё", "е").casefold().split())


def _windows_apps() -> dict:
    """{display name: launch target}. Get-StartApps also covers Microsoft Store apps."""
    apps = {}
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
             "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        data = json.loads(r.stdout or "[]")
        for a in [data] if isinstance(data, dict) else data:
            name, app_id = (a.get("Name") or "").strip(), a.get("AppID")
            if name and app_id:
                apps.setdefault(name, "shell:AppsFolder\\" + app_id)
    except Exception as e:
        print(f"[apps] Get-StartApps failed: {e}", flush=True)
    # Fallback / extra: shortcuts in the Start menu folders
    for base in (
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / r"Microsoft\Windows\Start Menu\Programs",
        Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
    ):
        if base.is_dir():
            for lnk in base.rglob("*.lnk"):
                apps.setdefault(lnk.stem, str(lnk))
    return apps


def _mac_apps() -> dict:
    apps = {}
    for base in (Path("/Applications"), Path("/Applications/Utilities"), Path("/System/Applications"),
                 Path("/System/Applications/Utilities"), Path.home() / "Applications"):
        if base.is_dir():
            for app in base.glob("*.app"):
                if app.is_dir():
                    apps.setdefault(app.stem, str(app))
    finder = Path("/System/Library/CoreServices/Finder.app")
    if finder.is_dir():
        apps.setdefault("Finder", str(finder))
    return apps


def installed(refresh: bool = False) -> dict:
    if refresh or time.time() - _cache["time"] > CACHE_SECONDS or not _cache["apps"]:
        found = _windows_apps() if SYSTEM == "Windows" else _mac_apps() if SYSTEM == "Darwin" else {}
        _cache["apps"] = {n: t for n, t in found.items() if not any(w in n.casefold() for w in _SKIP)}
        _cache["time"] = time.time()
    return _cache["apps"]


def _launch(target: str) -> None:
    if SYSTEM == "Windows":
        if target.startswith("shell:") or target.endswith(":") or Path(target).exists():
            os.startfile(target)  # .exe, .lnk, Store apps, ms-settings: URIs
            return
        exe = shutil.which(target)
        if not exe:
            raise FileNotFoundError(target)
        subprocess.Popen([exe], close_fds=True,
                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    elif SYSTEM == "Darwin":
        from AppKit import NSRunningApplication
        from Foundation import NSBundle

        path = Path(target).resolve(strict=True)
        bundle = NSBundle.bundleWithPath_(str(path))
        identifier = bundle.bundleIdentifier() if bundle else None
        if not identifier or path.suffix.casefold() != ".app" or not path.is_dir():
            raise ValueError("Это не установленное приложение macOS.")
        result = subprocess.run(["/usr/bin/open", str(path)], capture_output=True, timeout=10)
        if result.returncode:
            raise OSError("macOS отклонила запуск приложения.")
        for _ in range(40):
            for app in NSRunningApplication.runningApplicationsWithBundleIdentifier_(identifier):
                url = app.bundleURL()
                if url and not app.isTerminated() and Path(url.path()).resolve() == path:
                    return
            time.sleep(0.1)
        raise OSError("macOS не подтвердила запуск приложения.")
    else:
        raise OSError(f"Opening apps is not supported on {SYSTEM}.")


def _match(query: str, names):
    """Best matching name and a few other candidates."""
    q = _norm(query)
    by_norm = {_norm(n): n for n in names}
    if q in by_norm:
        return by_norm[q], []
    hits = sorted((n for k, n in by_norm.items() if q in k), key=len)
    if not hits:
        hits = sorted((n for k, n in by_norm.items() if all(w in k for w in q.split())), key=len)
    if len(hits) == 1:
        return hits[0], []
    return None, hits[:5]


def matches_installed(query: str) -> bool:
    """Resolve a potential app name before interpreting words in it as commands."""
    return bool(query) and any(_match(ALIASES.get(_norm(query), query), installed()))


def open_app(name: str, *, authorize=None) -> str:
    query = (name or "").strip().strip("\"'«»\ufffd").strip()
    if not query:
        return "Error: open_app needs the application name."
    if query.lower().endswith((".exe", ".app")) and query.lower() not in ALIASES:
        query = query.rsplit(".", 1)[0]
    alias = ALIASES.get(_norm(query))
    search = alias or query

    apps = installed()
    best, others = _match(search.removesuffix(".exe"), apps)
    if best is None and not others:  # the app may have been installed a moment ago
        apps = installed(refresh=True)
        best, others = _match(search.removesuffix(".exe"), apps)

    try:
        if best:
            target = apps[best]
            if authorize is not None:
                selected = Path(target).resolve(strict=True)
                version = selected.stat()
                # Match the resolved bundle as well as its displayed name. macOS can
                # expose a system app through a link in /Applications.
                exact = (
                    _norm(search) == _norm(best) == _norm(selected.stem)
                    and sum(_norm(n) == _norm(best) for n in apps) == 1
                    and (selected == Path(target) or selected.is_relative_to("/System"))
                )
                if authorize(f"Открыть приложение «{best}»?\n{selected}", exact=exact) is not True:
                    return "User declined. App was not opened."
                if selected != Path(target).resolve(strict=True) or not os.path.samestat(version, selected.stat()):
                    raise ValueError("Путь к приложению изменился. Повторите запрос.")
                target = str(selected)
            _launch(target)
            return f"Opened app: {best}."
        if others:
            return f"Error: multiple apps match '{query}': {', '.join(others)}. Use the exact name."
        if SYSTEM == "Windows" and authorize is None:  # built-in tools not in the Start menu
            target = alias if alias and (alias.endswith(":") or shutil.which(alias)) else shutil.which(query + ".exe")
            if target:
                _launch(target)
                return f"Opened app: {query}."
    except Exception as e:
        return f"Error: could not open '{best or query}': {e}"

    similar = difflib.get_close_matches(_norm(query), [_norm(n) for n in apps], n=5, cutoff=0.4)
    hint = f" Similar names: {', '.join(similar)}." if similar else ""
    return f"Error: no installed app matches '{name}'.{hint} Call list_apps to see the exact names."


def list_apps(filter: str = "") -> str:
    names = sorted(installed(refresh=True), key=str.casefold)
    if filter:
        f = _norm(filter)
        names = [n for n in names if f in _norm(n)]
    if not names:
        return "No matching apps found."
    shown = names[:150]
    tail = f"\n... and {len(names) - len(shown)} more (use a filter)" if len(names) > len(shown) else ""
    return "\n".join(shown) + tail
