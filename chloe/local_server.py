"""A single optional llama.cpp child process, owned by this client."""

import atexit
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def gguf_path(filename):
    # A Hugging Face snapshot can point to a hash-named blob with no suffix.
    # Validate the selected file's name and let llama.cpp follow the link.
    path = Path(filename).expanduser().absolute()
    if path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError(f"Нет файла GGUF: {path}")
    return path


def executable():
    explicit = os.environ.get("CHLOE_LLAMA_SERVER")
    if explicit:
        return str(Path(explicit).expanduser())
    binary = shutil.which("llama-server")
    if binary:
        return binary
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        packages = Path(os.environ["LOCALAPPDATA"]) / "Microsoft/WinGet/Packages"
        for item in packages.glob("ggml.llamacpp_*/llama-server.exe"):
            return str(item)
    raise FileNotFoundError("Укажите путь к llama-server в CHLOE_LLAMA_SERVER.")


class LocalServer:
    def __init__(self):
        self.process = None
        self.profile = None
        self.lock = threading.RLock()

    def close(self):
        with self.lock:
            process = self.process
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self.process = self.profile = None

    def start(self, profile):
        with self.lock:
            if self.profile == profile and self.process and self.process.poll() is None:
                return self.url, self.key
            model = gguf_path(profile.gguf)
            binary = executable()
            self.close()
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            self.key = secrets.token_urlsafe(32)
            self.url = f"http://127.0.0.1:{port}/v1"
            args = [
                binary,
                "--model",
                str(model),
                "--alias",
                profile.model,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--api-key",
                self.key,
                "--ctx-size",
                str(profile.ctx),
                "--parallel",
                "1",
                "--cache-ram",
                "0",
                "--jinja",
                "--offline",
                "--no-webui",
                "--no-mmproj",
                "--no-repack",
                "--reasoning",
                "on" if profile.think else "off",
            ]
            with tempfile.TemporaryFile() as log:
                self.process = subprocess.Popen(
                    args,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    request = urllib.request.Request(
                        self.url.removesuffix("/v1") + "/health",
                        headers={"Authorization": "Bearer " + self.key},
                    )
                    until = time.monotonic() + 180
                    while time.monotonic() < until:
                        if self.process.poll() is not None:
                            log.seek(max(0, log.tell() - 900))
                            detail = log.read().decode("utf-8", errors="replace").replace(self.key, "***")
                            raise RuntimeError("llama-server завершился при запуске. " + detail)
                        try:
                            with opener.open(request, timeout=2) as response:
                                if response.status == 200:
                                    self.profile = profile
                                    return self.url, self.key
                        except (urllib.error.URLError, TimeoutError, ConnectionError):
                            pass
                        time.sleep(0.25)
                    raise TimeoutError("llama-server не загрузил модель за 180 с")
                except BaseException:
                    self.close()
                    raise


server = LocalServer()
atexit.register(server.close)
