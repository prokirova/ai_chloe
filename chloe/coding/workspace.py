"""A single boundary for all project reads, writes, indexes and rule discovery."""

import difflib
import hashlib
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path, PureWindowsPath

from pathspec import GitIgnoreSpec

from .. import config
from ..migration import LEGACY_DIR

MAX_FILE = 1024 * 1024
EXCLUDED = {
    ".git",
    ".svn",
    ".hg",
    ".ssh",
    ".aws",
    ".gnupg",
    ".chloe",
    LEGACY_DIR,
    ".codex",
    ".idea",
    ".stage3",
    ".stage4",
    ".venv",
    "venv",
    "node_modules",
    "target",
    "__pycache__",
    ".tox",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".nuxt",
    ".gradle",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".git-credentials",
    ".docker",
    "credentials.json",
    "secrets.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    ".ds_store",
}
PRIVATE = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks", ".kdbx", ".sqlite", ".sqlite3", ".db")
BINARY = (".png", ".gif", ".jpg", ".ico", ".pdf", ".zip", ".exe", ".dll", ".gguf", ".pyc", ".so", ".woff2")


def shorten(text, limit=6000):
    if len(text) <= limit:
        return text
    return text[: limit // 2] + "\n… [сокращено] …\n" + text[-limit // 2 :]


def fingerprint(data):
    return hashlib.sha256(data).hexdigest() if data is not None else None


def decode(data):
    if b"\0" in data or len(data) > MAX_FILE:
        raise ValueError("Требуется текстовый файл до 1 МиБ.")
    return data.decode("utf-8-sig").replace("\r\n", "\n")


def encode(text, original=b""):
    if not isinstance(text, str):
        raise ValueError("Нужна строка.")
    text = text.replace("\r\n", "\n")
    crlf = original.count(b"\r\n")
    if crlf and crlf == original.count(b"\n"):
        text = text.replace("\n", "\r\n")
    elif crlf:
        # A file edited on both Windows and macOS can contain both line endings.
        # Preserve the bytes of equal lines and the local convention on changed lines.
        source = original.decode("utf-8-sig").splitlines(keepends=True)
        normalized = [line.replace("\r\n", "\n") for line in source]
        output = text.splitlines(keepends=True)
        for kind, start, stop, first, last in difflib.SequenceMatcher(
            None, normalized, output
        ).get_opcodes():
            if kind == "equal":
                output[first:last] = source[start:stop]
                continue
            for i in range(first, last):
                near = min(start + i - first, max(start, stop - 1), len(source) - 1)
                if output[i].endswith("\n") and source[near].endswith("\r\n"):
                    output[i] = output[i][:-1] + "\r\n"
        text = "".join(output)
    data = text.encode("utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8")
    decode(data)
    return data


def safe_part(part):
    name = part.casefold()
    return (
        name not in EXCLUDED
        and name not in {"", ".", ".."}
        and not name.startswith((".env", ".chloe-", ".gitconfig"))
        and not name.endswith(PRIVATE + BINARY + (".", " "))
        and not re.search(r'[\x00-\x1f<>:"|?*\\]', name)
        and not PureWindowsPath(part).is_reserved()
    )


def checked_stat(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode))
        or stat.S_ISREG(info.st_mode)
        and info.st_nlink != 1
    ):
        raise PermissionError(f"Недоступная ссылка или специальный файл — {path.name}")
    return info


class Workspace:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve(strict=True)
        self.private = config.HOME.resolve()
        if (
            not self.root.is_dir()
            or self.root.parent == self.root
            or self.root == Path.home().resolve()
            or self.root.is_relative_to(self.private)
            or any(part.lower() in {".git", ".ssh", ".gnupg", ".aws", ".chloe", LEGACY_DIR}
                   or part.lower().startswith(".chloe-migration-") for part in self.root.parts)
        ):
            raise ValueError("Укажите отдельный каталог проекта.")
        self.identity = fingerprint(os.path.normcase(str(self.root)).encode())
        self._ignore = {}

    def _spec(self, directory):
        path = directory / ".gitignore"
        try:
            info = checked_stat(path)
        except PermissionError:
            return None
        if not info or not stat.S_ISREG(info.st_mode):
            return None
        key = (info.st_mtime_ns, info.st_size, info.st_ino)
        if self._ignore.get(path, (None,))[0] != key:
            if info.st_size > MAX_FILE:
                raise ValueError("Слишком большой .gitignore.")
            self._ignore[path] = key, GitIgnoreSpec.from_lines(path.read_text("utf-8-sig").splitlines())
        return self._ignore[path][1]

    def path(self, name, *, rules=False):
        if not isinstance(name, str):
            raise ValueError("Ожидается относительный путь.")
        name = name.replace("\\", "/").removeprefix("./")
        parts = name.split("/")
        if not all(safe_part(p) for p in parts):
            raise PermissionError(f"Недопустимый путь проекта — {name}")
        current = self.root
        specs = []
        for i, part in enumerate(parts):
            spec = self._spec(current)
            if spec:
                specs.append((i, spec))
            current = current / part
            info = checked_stat(current)
            folder = i < len(parts) - 1 or (info and stat.S_ISDIR(info.st_mode))
            if current.is_relative_to(self.private) or (folder and (current / ".git").exists()):
                raise PermissionError("Закрытый каталог или вложенный репозиторий.")
            if not (rules and part == "AGENTS.md"):
                ignored = None
                for start, matcher in specs:
                    match = matcher.check_file("/".join(parts[start : i + 1]) + ("/" if folder else ""))
                    if match.include is not None:
                        ignored = match.include
                if ignored:
                    raise PermissionError(f"Путь исключён через .gitignore — {name}")
        if not current.resolve().is_relative_to(self.root):
            raise PermissionError("Путь выходит за пределы проекта.")
        return current

    def raw(self, name, *, missing=False, rules=False):
        path = self.path(name, rules=rules)
        if missing and not path.exists():
            return None
        if not path.is_file():
            raise ValueError(f"Файл не найден — {name}")
        with path.open("rb") as stream:
            data = stream.read(MAX_FILE + 1)
        decode(data)
        return data

    def read(self, name):
        return decode(self.raw(name))

    def rules(self, name=None):
        folder = self.path(name) if name else self.root
        if name and not folder.is_dir():
            folder = folder.parent
        current = self.root
        instructions = {}
        for part in ("", *folder.relative_to(self.root).parts):
            current /= part
            relative = (current / "AGENTS.md").relative_to(self.root).as_posix()
            data = self.raw(relative, missing=True, rules=True)
            if data is not None:
                instructions[relative] = decode(data)
        return instructions

    def files(self, folder="", limit=20000):
        start = self.path(folder) if folder not in ("", ".") else self.root
        if not start.is_dir():
            raise ValueError("Ожидается каталог.")
        count = 0
        for base, directories, names in os.walk(start, followlinks=False):
            parent = Path(base).relative_to(self.root)
            keep = []
            for child in sorted(directories) + sorted(names):
                if not safe_part(child):
                    continue
                name = (parent / child).as_posix()
                try:
                    path = self.path(name)
                    if path.is_dir():
                        keep.append(child)
                    elif path.stat().st_size <= MAX_FILE:
                        count += 1
                        if count > limit:
                            raise ValueError(f"Слишком много файлов (>{limit}). Укажите подкаталог.")
                        yield name
                except OSError:
                    continue
            directories[:] = keep

    def overview(self, folder="", limit=120):
        from itertools import islice

        names = list(islice(self.files(folder), limit + 1))
        return "\n".join(names[:limit]) + ("\n…" if len(names) > limit else "") or "(пусто)"

    def excerpt(self, name, start=1, end=None):
        start = int(start)
        end = int(end) if end is not None else start + 159
        if start < 1 or end < start:
            raise ValueError("Строки нумеруются с 1.")
        lines = self.read(name).splitlines()
        return (
            shorten(
                "\n".join(
                    f"{i}: {line}" for i, line in enumerate(lines[start - 1 : min(end, start + 399)], start)
                ),
                12000,
            )
            or "(нет строк)"
        )

    def search(self, query, folder="", limit=60):
        if not isinstance(query, str) or not query or "\n" in query or len(query) > 500:
            raise ValueError("Нужна непустая строка поиска длиной до 500 символов.")
        binary = shutil.which("rg")
        hits = []
        batch = []
        for name in self.files(folder):
            batch.append(name)
            if len(batch) == 48 or sum(map(len, batch)) > 12000:
                hits.extend(self._matches(binary, batch, query, limit - len(hits)))
                batch.clear()
                if len(hits) >= limit:
                    break
        if batch:
            hits.extend(self._matches(binary, batch, query, limit - len(hits)))
        return "\n".join(hits) or "(совпадений нет)"

    def _matches(self, binary, paths, query, limit):
        if binary:
            try:
                result = subprocess.run(
                    [
                        binary,
                        "--no-config",
                        "-nHFi",
                        "--no-heading",
                        "--color=never",
                        "--max-columns=300",
                        "--max-columns-preview",
                        "--threads=1",
                        "-m",
                        str(limit),
                        "--",
                        query,
                        *("./" + p for p in paths),
                    ],
                    cwd=self.root,
                    capture_output=True,
                    check=False,
                    timeout=12,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if result.returncode in (0, 1):
                    return [
                        line.replace("\\", "/", 1).removeprefix("./")
                        if line.startswith(".\\")
                        else line.removeprefix("./")
                        for line in result.stdout.decode("utf-8", "replace").splitlines()[:limit]
                    ]
            except (OSError, subprocess.TimeoutExpired):
                pass
        hits = []
        for name in paths:
            try:
                lines = self.read(name).splitlines()
            except (ValueError, OSError):
                continue
            for i, line in enumerate(lines, 1):
                if query.casefold() in line.casefold():
                    hits.append(f"{name}:{i}:{line[:300]}")
                    if len(hits) >= limit:
                        return hits
        return hits
