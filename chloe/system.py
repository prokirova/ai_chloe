"""Native system adapter and read-only diagnostics."""

import os
import platform
import shutil
import subprocess
from pathlib import Path

import psutil


def hardware():
    mem = psutil.virtual_memory()
    info = dict(
        os=platform.system(),
        ram_total=mem.total,
        ram_free=mem.available,
        vram_total=None,
        vram_free=None,
        shared=False,
    )
    if info["os"] == "Darwin" and platform.machine() == "arm64":
        info.update(shared=True)
        return info
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            rows = subprocess.check_output(
                [executable, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            ).splitlines()
            cards = [tuple(map(int, line.split(","))) for line in rows]
            total, free = max(cards, key=lambda pair: pair[1])
            info.update(vram_total=total * 2**20, vram_free=free * 2**20)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    return info


def describe():
    info = hardware()

    def capacity(key):
        total, free = info[key + "_total"], info[key + "_free"]
        if total is None:
            return "общая с RAM" if info["shared"] else "нет данных"
        return f"{free / 2**30:.2f} из {total / 2**30:.2f} ГиБ свободно"

    return f"{info['os']} · RAM {capacity('ram')} · VRAM {capacity('vram')}"


def desktop_path():
    """Use the OS desktop location, including redirected Windows folders."""
    if os.name == "nt":
        import winreg

        try:
            key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as folders:
                location, _ = winreg.QueryValueEx(folders, "Desktop")
            return Path(os.path.expandvars(location))
        except OSError:
            pass
    return Path.home() / "Desktop"


class SystemTools:
    """The same operations on macOS and Windows. Tools owns the approval policy."""

    def __init__(self):
        from .desktop import Desktop

        self.desktop = Desktop()

    def open_app(self, name, **options):
        from . import apps

        return apps.open_app(name, **options)

    def list_apps(self, query):
        from . import apps

        return apps.list_apps(query)

    def guess_window(self, text):
        from .desktop import guess_window

        return guess_window(text)

    def shell(self, command, folder):
        from . import execution
        if execution.active():
            from .coding.processes import run_tests
            shell = [os.getenv("COMSPEC", "cmd.exe"), "/d", "/c"] if os.name == "nt" else ["/bin/sh", "-c"]
            result = run_tests(folder, [*shell, command], timeout=90)
            if result.code is None:
                return "Unverified: command timed out after 90s."
            return f"exit={result.code}\n{result.output}"[:4000]
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=folder,
                capture_output=True,
                timeout=90,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            return "Unverified: command timed out after 90s."

        def decode(data):
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                return data.decode("oem" if os.name == "nt" else "utf-8", errors="replace")

        return f"exit={result.returncode}\n{decode(result.stdout)}\n{decode(result.stderr)}"[:4000]

    def permissions(self, folder):
        from importlib.util import find_spec

        missing = [name for name in ("mss", "pyperclip", "pyautogui", "PIL") if not find_spec(name)]
        lines = [
            f"Рабочая папка: {folder}",
            "Чтение: " + ("да" if os.access(folder, os.R_OK) else "нет"),
            "Запись: " + ("да" if os.access(folder, os.W_OK) else "нет"),
            "Команды оболочки требуют подтверждения.",
        ]
        if platform.system() == "Darwin":
            try:
                import ApplicationServices
                import Quartz

                lines.append(
                    "Универсальный доступ: " + ("да" if ApplicationServices.AXIsProcessTrusted() else "нет")
                )
                lines.append("Запись экрана: " + ("да" if Quartz.CGPreflightScreenCaptureAccess() else "нет"))
            except (ImportError, AttributeError):
                lines.append("Не удалось проверить разрешения macOS.")
        elif os.name == "nt":
            if not find_spec("pywinauto"):
                missing.append("pywinauto")
            from .desktop import user32

            lines.append("Активное окно: " + ("доступно" if user32.GetForegroundWindow() else "нет"))
        if missing:
            lines.append("Установите requirements-desktop.txt. Отсутствуют " + ", ".join(missing))
        return "\n".join(lines)
