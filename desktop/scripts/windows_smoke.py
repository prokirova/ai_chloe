"""Opt-in native WebView2 acceptance. All projects, databases and WebView data are disposable.

Use --live only with a dedicated llama.cpp fixture at 127.0.0.1:8080.
No external provider or installed Chloe profile is used by this test.
"""

import argparse
import ctypes
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import httpx
import psutil
from playwright.sync_api import expect, sync_playwright
from sample_project import fixture

ROOT = Path(__file__).resolve().parents[2]


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Provider(BaseHTTPRequestHandler):
    """A recording, in-process OpenAI protocol fixture, never an external API."""

    def do_POST(self):
        self.server.calls += 1
        payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path != "/v1/chat/completions" or not payload["stream"]:
            return self.send_error(400)
        self.server.received.append(payload["messages"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for content, finish in (("Loopback ", None), ("OK", "stop")):
                part = {"id": "fixture", "model": "test", "created": int(time.time()),
                        "object": "chat.completion.chunk", "choices": [
                            {"index": 0, "delta": {"content": content}, "finish_reason": finish}
                        ]}
                self.wfile.write(("data: " + json.dumps(part) + "\n\n").encode())
                self.wfile.flush()
                if not finish:
                    self.server.release.wait(15)
            self.wfile.write(b"data: [DONE]\n\n")
        except (ConnectionError, OSError):
            pass  # A cancellation closes the client half of the stream.

    def log_message(self, *_):
        pass


def close_window(proc):
    """Target only the native window of the process created by this test."""
    user32 = ctypes.windll.user32
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
    posted = []

    def visit(handle, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        if pid.value == proc.pid and user32.IsWindowVisible(handle):
            title = ctypes.create_unicode_buffer(100)
            user32.GetWindowTextW(handle, title, 100)
            if title.value == "Chloe":
                posted.append(user32.PostMessageW(handle, 0x0010, 0, 0))  # WM_CLOSE
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(visit), 0)
    print("Closing Chloe", posted, flush=True)
    try:
        proc.wait(8)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(10)
        raise AssertionError("The native window did not close")


@contextmanager
def window(pw, exe, env, shots):
    debug = port()
    process = subprocess.Popen(
        [exe], cwd=exe.parent, env=dict(env, CHLOE_TEST_WEBVIEW_PORT=str(debug)),
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    page = browser = None
    errors = []
    try:
        url = f"http://127.0.0.1:{debug}"
        with httpx.Client(trust_env=False) as probe:
            for _ in range(180):
                assert process.poll() is None, f"Native process exited with {process.returncode}"
                try:
                    if probe.get(url + "/json/list", timeout=0.5).json():
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            else:
                raise AssertionError("WebView2 did not start")
        print("WebView2 ready", flush=True)
        browser = pw.chromium.connect_over_cdp(url, timeout=10000)
        page = browser.contexts[0].pages[0]
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("console", lambda msg: print("WebView:", msg.text[:350]) if msg.type == "error" else None)
        page.set_default_timeout(18000)
        page.wait_for_url("**tauri.localhost/**")
        page.set_viewport_size({"width": 1330, "height": 850})
        expect(page.locator(".connection .dot.ready")).to_have_count(1, timeout=60000)
        yield page, process
        assert not errors, errors
    except BaseException:
        if page is not None and not page.is_closed():
            print(page.locator("body").inner_text()[:2500])
            print("Page errors", errors)
            page.screenshot(path=shots / "failure.png")
        raise
    finally:
        if browser:
            browser.close()
        if process.poll() is None:
            close_window(process)
        assert process.returncode == 0, process.returncode


def click(page, name):
    page.get_by_role("button", name=name, exact=True).last.click()


def disconnect_adapter(process):
    """Break the test window's stdio and SSE while leaving its separate server alive."""
    children = psutil.Process(process.pid).children(recursive=True)
    adapters = []
    for child in children:
        try:
            if child.name().lower() not in {"python.exe", "chloe-runtime.exe"}:
                continue
            argv = child.cmdline()
            if argv[-2:] == ["-m", "chloe.platform.desktop"] or (
                child.name().lower() == "chloe-runtime.exe" and len(argv) == 1
            ):
                adapters.append(child)
        except psutil.NoSuchProcess:
            pass
    # A venv on Windows can use a launcher process. Target the interpreter
    # behind it only. Neither the window nor the --serve process is signalled.
    owners = {child.ppid() for child in adapters}
    leaf, = [child for child in adapters if child.pid not in owners]
    print("Disconnecting the test adapter", leaf.name(), flush=True)
    leaf.terminate()
    leaf.wait(10)


def send(page, value):
    page.locator("textarea").fill(value)
    page.locator("textarea").press("Enter")
    expect(page.locator(".turn").last.locator(".question-text")).to_have_text(value)


def shot(page, folder, name):
    page.wait_for_timeout(220)
    assert page.locator("body").evaluate("(e) => e.scrollWidth <= e.clientWidth")
    assert page.locator(".dot").evaluate_all(
        "(items) => items.every(e => !e.offsetWidth || (e.offsetWidth === 8 && e.offsetHeight === 8))"
    ), "A status indicator inherited a message panel's padding"
    page.screenshot(path=folder / f"{name}.png")


def release_boot(base, exe):
    """Launch the actual bundled exe without any WebView automation or Python on PATH."""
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
    env.update(CHLOE_HOME=str(home), CHLOE_WORKDIR=str(work), CHLOE_DESKTOP_PORT=str(data_port),
               WEBVIEW2_USER_DATA_FOLDER=str(base / "WebView2"),
               PATH=str(Path(os.environ["SystemRoot"]) / "System32"))
    proc = subprocess.Popen([exe], cwd=base, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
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
            assert api.get("health").json()["managed"]
            assert api.get("projects").json() == [str(project)]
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


def exercise(args, pw, base, provider):
    project, work, source = fixture(base)
    shots = args.screens.resolve()
    shots.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    data_port = port()
    env = dict(os.environ,
               CHLOE_HOME=str(base / "home"), CHLOE_WORKDIR=str(work), PYTHON_DOTENV_DISABLED="1",
               CHLOE_API_TOKEN=token, CHLOE_PROVIDER="llama", CHLOE_MODEL_DIR=str(base / "models"),
               CHLOE_LLAMA_MODEL=args.live or "OCC-4B", CHLOE_THINK="0",
               CHLOE_LLAMA_URL=f"http://127.0.0.1:{8080 if args.live else port()}/v1",
               CHLOE_ZAI_URL=f"http://127.0.0.1:{provider.server_port}/v1", CHLOE_ZAI_KEY="test-only",
               CHLOE_DESKTOP_PORT=str(data_port), CHLOE_DESKTOP_PROJECTS=json.dumps([str(project)]),
               WEBVIEW2_USER_DATA_FOLDER=str(base / "WebView2"))
    env.pop("PYTHONPATH", None)
    exe = args.app.resolve()
    with httpx.Client(base_url=f"http://127.0.0.1:{data_port}/v1/",
                      headers={"Authorization": "Bearer " + token}, trust_env=False) as api:
        try:
            with window(pw, exe, env, shots) as (page, process):
                expect(page.locator("html")).to_have_attribute("lang", "ru")
                state = ".ready" if args.live else ".unavailable"
                expect(page.locator(".profile .dot" + state)).to_have_count(1, timeout=18000)
                expect(page.locator(".activity")).to_have_count(0)
                assert token not in page.evaluate("JSON.stringify(localStorage)")
                shot(page, shots, "ru-local" if args.live else "ru-offline-model")
                if args.live:
                    send(page, "Напиши текст приглашения на прогулку под звёздами. Два предложения, без даты и адреса.")
                    expect(page.locator(".turn .draft")).to_be_visible(timeout=210000)
                    shot(page, shots, "ru-generating")
                    expect(page.locator(".turn .markdown")).to_be_visible(timeout=210000)
                    shot(page, shots, "ru-chat")
                click(page, "Прикрепить файл")
                click(page, "заказы.csv")
                expect(page.locator(".preview")).to_contain_text("Пермь")
                shot(page, shots, "ru-table")
                click(page, "Прикрепить")
                click(page, "Облако")
                page.get_by_role("dialog").locator(".choice").filter(has_text="zai").first.click()
                expect(page.locator(".profile .dot.unverified")).to_be_visible()
                send(page, "Сравни заказы из таблицы.")
                expect(page.locator(".permission")).to_contain_text("заказы.csv", timeout=15000)
                assert provider.calls == 0
                click(page, "Настройки")
                click(page, "English")
                expect(page.locator("html")).to_have_attribute("lang", "en")
                page.get_by_role("switch").uncheck()
                click(page, "Done")
                expect(page.locator(".shell")).to_have_class(re.compile("no-motion"))
                shot(page, shots, "en-cloud-consent")
                click(page, "Decline")
                expect(page.locator(".turn").last.locator(".status.failed")).to_be_visible()
                assert provider.calls == 0
                send(page, "Проверка потокового ответа")
                expect(page.locator(".permission")).to_be_visible()
                assert provider.calls == 0
                click(page, "Allow for this task")
                expect(page.locator(".turn .draft")).to_contain_text("Loopback")
                assert provider.calls == 1 and "Проверка потокового ответа" in str(provider.received)
                provider.release.set()
                expect(page.locator(".turn").last.locator(".markdown")).to_have_text("Loopback OK")
                expect(page.locator(".profile .dot.ready")).to_be_visible()
                provider.release.clear()
                send(page, "Проверка отмены")
                expect(page.locator(".permission")).to_be_visible()
                assert provider.calls == 1
                click(page, "Allow for this task")
                expect(page.locator(".draft")).to_contain_text("Loopback")
                page.locator(".composer .send").click()
                expect(page.locator(".turn").last.locator(".status.cancelled")).to_be_visible()
                provider.release.set()
                assert provider.calls == 2
                click(page, "Projects")
                page.get_by_role("dialog").locator(".project-item .choice").click()
                page.get_by_label("Project mode").select_option("review")
                send(page, "/read README.md")
                expect(page.locator(".turn").last).to_contain_text("Стоимость доставки")
                assert "price - delivery" in source.read_text("utf8")
                page.get_by_label("Project mode").select_option("build")
                send(page, "/patch доставка.diff")
                expect(page.locator(".permission")).to_contain_text("+    return price + delivery")
                click(page, "Decline")
                expect(page.locator(".turn").last.locator(".status.failed")).to_be_visible()
                assert "price - delivery" in source.read_text("utf8")
                send(page, "/patch доставка.diff")
                expect(page.locator(".permission")).to_be_visible()
                project_id = page.evaluate("localStorage.getItem('chloe.session')")
                jobs = api.get(f"sessions/{project_id}/jobs").json()
                pending = jobs[0]
                assert pending["status"] == "waiting_approval"
                shot(page, shots, "en-approval")
                disconnect_adapter(process)
                expect(page.locator(".connection .dot.offline")).to_be_visible(timeout=5000)
                expect(page.locator(".connection .dot.ready")).to_be_visible(timeout=15000)
                expect(page.locator(".permission")).to_have_count(1)
                assert api.get(f"jobs/{pending['id']}").json()["approval"] == pending["approval"]
                assert len(api.get(f"sessions/{project_id}/jobs").json()) == len(jobs)
                print("Adapter reconnected without duplicate jobs", flush=True)
            with window(pw, exe, env, shots) as (page, _):
                expect(page.locator("html")).to_have_attribute("lang", "en")
                expect(page.locator(".shell.no-motion")).to_be_visible()
                expect(page.locator(".permission")).to_be_visible()
                assert page.evaluate("localStorage.getItem('chloe.session')") == project_id
                assert api.get(f"jobs/{pending['id']}").json()["approval"] == pending["approval"]
                click(page, "Settings")
                click(page, "Русский")
                page.get_by_role("switch").check()
                click(page, "Готово")
                shot(page, shots, "ru-approval")
                click(page, "Разрешить")
                expect(page.locator(".turn").last).to_contain_text("Патч применён")
                assert source.read_text("utf8").count("price + delivery") == 1
                assert len(api.get(f"sessions/{project_id}/jobs").json()) == len(jobs)
                click(page, "Изменения")
                expect(page.locator(".turn").last.locator(".diff")).to_contain_text("price + delivery")
                click(page, "Тесты")
                click(page, "Запустить тесты")
                expect(page.locator(".permission")).to_contain_text("pytest")
                click(page, "Разрешить")
                expect(page.locator(".turn").last.locator(".status.running")).to_be_visible()
                running = api.get(f"sessions/{project_id}/jobs").json()[0]
                assert running["status"] == "running"
                shot(page, shots, "ru-running")
            # Wait for completion with no window attached. Nothing is submitted on reopen.
            for _ in range(300):
                finished = api.get(f"jobs/{running['id']}").json()
                if finished["status"] != "running":
                    break
                time.sleep(0.1)
            assert finished["status"] == "succeeded", finished
            with window(pw, exe, env, shots) as (page, _):
                expect(page.locator(".turn").last).to_contain_text("1 passed", timeout=60000)
                assert (project / "runs.txt").read_text("ascii") == "1"
                assert len([job for job in api.get(f"sessions/{project_id}/jobs").json()
                            if job["text"] == "/test"]) == 1
                if not page.locator(".activity").count():
                    click(page, "Открыть панель действий")
                shot(page, shots, "ru-tests")
                click(page, "Файлы")
                click(page, "заказ.py")
                expect(page.locator(".preview")).to_contain_text("price + delivery")
                shot(page, shots, "ru-files")
                click(page, "Закрыть")
                click(page, "Свернуть панель")
                click(page, "Новый чат")
                expect(page.locator(".greeting")).to_be_visible()
                chat_id = page.evaluate("localStorage.getItem('chloe.session')")
                assert chat_id and chat_id != project_id
                click(page, "Настройки")
                click(page, "Остановить сервер")
                expect(page.locator(".connection .dot.stopped")).to_be_visible()
                for _ in range(60):
                    with socket.socket() as check:
                        check.settimeout(0.1)
                        if check.connect_ex(("127.0.0.1", data_port)) != 0:
                            break
                    time.sleep(0.1)
                else:
                    raise AssertionError("The window's Stop server action did not stop its server")
                page.get_by_role("dialog").get_by_role("button", name="Запустить сервер").click()
                expect(page.locator(".connection .dot.ready")).to_be_visible(timeout=60000)
                click(page, "Готово")
                expect(page.locator("textarea")).to_be_enabled()
                assert page.evaluate("localStorage.getItem('chloe.session')") == chat_id
                assert api.get(f"jobs/{running['id']}").json()["status"] == "succeeded"
                print("Window stopped and restarted its own server", flush=True)
                page.set_viewport_size({"width": 720, "height": 560})
                page.emulate_media(reduced_motion="reduce")
                assert not page.evaluate("document.getAnimations().some(a => a.playState === 'running')")
                shot(page, shots, "ru-small")
                assert provider.calls == 2
                print("Native acceptance passed", shots)
        finally:
            provider.release.set()
            try:
                for job in api.get("jobs", timeout=2).json():
                    if job["status"] in {"queued", "running", "waiting_approval"}:
                        api.post("jobs/" + job["id"] + "/cancel")
                for _ in range(20):
                    if api.post("desktop/stop").is_success:
                        break
                    time.sleep(0.2)
            except httpx.HTTPError:
                pass
            time.sleep(1)


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("Requires Windows and WebView2")
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true", help="Boot the actual package without development tools")
    parser.add_argument("--app", type=Path, help="Path to the application executable being tested")
    parser.add_argument("--screens", type=Path, default=ROOT / "build/screenshots")
    parser.add_argument("--live", help="Exact local model id for a dedicated server on port 8080")
    options = parser.parse_args()
    if not options.app:
        kind = "release" if options.release else "debug"
        options.app = ROOT / "desktop/src-tauri/target" / kind / "chloe-desktop.exe"
    if options.release:
        with tempfile.TemporaryDirectory(prefix="chloe-release-", ignore_cleanup_errors=True) as folder:
            release_boot(Path(folder), options.app)
        raise SystemExit(0)
    with tempfile.TemporaryDirectory(prefix="chloe-ui-", ignore_cleanup_errors=True) as folder, \
            ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server, sync_playwright() as playwright:
        server.calls = 0
        server.release = threading.Event()
        server.received = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            exercise(options, playwright, Path(folder), server)
        finally:
            server.shutdown()
