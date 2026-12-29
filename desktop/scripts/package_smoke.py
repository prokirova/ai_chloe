"""Boot a packaged Chloe window on a disposable account and inspect its private server."""

import argparse
import json
import os
import plistlib
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from sample_project import fixture


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def release_boot(base, exe, close_window):
    """Launch the packaged window with a test profile and no WebView automation."""
    exe = exe.resolve()
    project, work, _ = fixture(base)
    home = base / "профиль"
    home.mkdir()
    (home / "desktop.json").write_text(json.dumps({"projects": [str(project)]}), "utf-8")
    (home / "desktop.env").write_text(
        f"CHLOE_PROVIDER=llama\nCHLOE_LLAMA_MODEL=Offline-test\nCHLOE_LLAMA_URL=http://127.0.0.1:{port()}/v1\n",
        "utf-8",
    )
    data_port = port()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CHLOE_", "PYTHON", "WEBVIEW2_", "VIRTUAL_ENV"))}
    env.update(CHLOE_HOME=str(home), CHLOE_WORKDIR=str(work), CHLOE_DESKTOP_PORT=str(data_port))
    flags = 0
    if sys.platform == "win32":
        env.update(WEBVIEW2_USER_DATA_FOLDER=str(base / "WebView2"),
                   PATH=str(Path(os.environ["SystemRoot"]) / "System32"))
        flags = subprocess.CREATE_NO_WINDOW
    elif sys.platform == "darwin":
        env.update(HOME=str(base), CFFIXED_USER_HOME=str(base), PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    else:
        raise RuntimeError("The package test supports Windows and macOS")
    proc = subprocess.Popen([exe], cwd=base, env=env, creationflags=flags)
    with httpx.Client(base_url=f"http://127.0.0.1:{data_port}/v1/", trust_env=False, timeout=2) as api:
        try:
            for _ in range(300):
                assert proc.poll() is None, proc.returncode
                try:
                    token = (home / "platform.token").read_text("ascii").strip()
                    if len(token) >= 32:
                        api.headers["Authorization"] = "Bearer " + token
                        sessions = api.get("sessions").raise_for_status().json()
                        if sessions:
                            break
                except (FileNotFoundError, httpx.ConnectError):
                    pass
                time.sleep(0.2)
            else:
                raise AssertionError("Packaged window did not create its initial session")
            assert len(sessions) == 1 and sessions[0]["model"] == "llama"
            assert api.get("health").raise_for_status().json()["managed"]
            # The server returns the canonical workspace path. Windows TEMP can
            # use a different letter case or a short name for the same folder.
            projects = api.get("projects").raise_for_status().json()
            expected = [str(project.resolve(strict=True))]
            assert projects == expected, (projects, expected)
            # llama.cpp validation uses a five-second connect timeout. Windows
            # may take several seconds to report a refused local connection.
            status = api.get("models/status", params={"model": "llama"}, timeout=12).raise_for_status().json()
            assert status["model"] == "Offline-test" and status["state"] == "unavailable", status
            preview = api.get(f"sessions/{sessions[0]['id']}/files", params={"path": "заказы.csv"})
            assert "Пермь" in preview.raise_for_status().json()["content"]
            print("Packaged window, private credential, desktop.env, desktop.json and CSV verified")
        finally:
            if proc.poll() is None:
                close_window(proc)
            if "Authorization" in api.headers:
                api.post("desktop/stop").raise_for_status()
                for _ in range(100):
                    try:
                        api.get("health")
                    except httpx.TransportError:
                        break
                    time.sleep(0.1)
                else:
                    raise AssertionError("Bundled server did not stop")
            assert proc.returncode == 0, proc.returncode


def quit_mac(proc):
    """Ask the instance started by this test to quit. Never target by application name."""
    from AppKit import NSRunningApplication

    try:
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(proc.pid)
        if app is None or not app.terminate():
            raise AssertionError("Could not request an orderly exit of the test app")
        proc.wait(15)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(10)


if __name__ == "__main__":
    if sys.platform != "darwin":
        raise SystemExit("Use windows_smoke.py --release on Windows")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path, help="Chloe.app from the test build")
    contents = parser.parse_args().app.resolve(strict=True) / "Contents"
    with (contents / "Info.plist").open("rb") as info:
        binary = plistlib.load(info)["CFBundleExecutable"]
    with tempfile.TemporaryDirectory(prefix="chloe-release-", ignore_cleanup_errors=True) as folder:
        release_boot(Path(folder), contents / "MacOS" / binary, quit_mac)
