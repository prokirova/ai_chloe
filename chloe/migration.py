"""Read the previous installation once, without modifying its files or merging two homes."""

import hashlib
import os
import shutil
import sqlite3
import stat
import tempfile
import time
from contextlib import closing
from pathlib import Path

LEGACY_PREFIX = "DAVE_"
LEGACY_DIR = ".dave"
LEGACY_WORK = "DaveWorkspace"


class MigrationError(RuntimeError):
    """Stop startup before opening an empty or partially migrated store."""


def load_environment(dotenv_path):
    from dotenv import load_dotenv

    if os.environ.get("PYTHON_DOTENV_DISABLED", "").casefold() not in {"1", "true", "t", "yes", "y"}:
        load_dotenv(dotenv_path, encoding="utf-8-sig")
    for key, value in tuple(os.environ.items()):
        if key.startswith(LEGACY_PREFIX):
            if key == LEGACY_PREFIX + "HOME" and Path(value).expanduser() == Path.home() / LEGACY_DIR:
                continue
            os.environ.setdefault("CHLOE_" + key[len(LEGACY_PREFIX) :], value)


def _entry(path):
    attrs = path.lstat()
    if (
        stat.S_ISLNK(attrs.st_mode)
        or getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise MigrationError(
            "В старом хранилище обнаружена ссылка. Закройте браузер и проверьте каталог данных."
        )
    if stat.S_ISREG(attrs.st_mode) and attrs.st_nlink > 1:
        raise MigrationError("В старом хранилище обнаружена жёсткая ссылка. Проверьте каталог данных.")
    if not (stat.S_ISDIR(attrs.st_mode) or stat.S_ISREG(attrs.st_mode)):
        raise MigrationError("В старом хранилище есть специальный файл. Проверьте каталог данных.")
    return attrs


def _snapshot(root):
    # Do not silently skip inaccessible directories or follow a junction out of the old home.
    entries = {}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            info = _entry(path)
            key = path.relative_to(root)
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
                entries[key] = None
            else:
                entries[key] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    return entries


def _copy_verified(src, dst):
    _entry(src)
    shutil.copyfile(src, dst)
    if _digest(src) != _digest(dst):
        raise MigrationError("Копия файла не прошла проверку целостности.")


def _database(source, dest, managed):
    # Even mode=ro creates WAL sidecars in a writable directory. Rebuild the index in a
    # private copy. Never copy a shared-memory index or open the original WAL database.
    with source.open("rb") as stream:
        wal_mode = stream.read(20)[18:20] == b"\x02\x02"
    wal = source.with_name(source.name + "-wal")
    if not wal_mode and not wal.exists():
        return _backup(source, dest, managed)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        snapshot = Path(tmp) / "snapshot.db"
        _copy_verified(source, snapshot)
        if wal.exists():
            _copy_verified(wal, snapshot.with_name("snapshot.db-wal"))
        _backup(snapshot, dest, managed)


def _backup(source, dest, managed):
    # SQLite's backup API includes committed WAL frames and ignores unfinished transactions.
    deadline = time.monotonic() + 30

    def progress(status, remaining, total):
        if time.monotonic() > deadline:
            raise MigrationError("База данных занята. Закройте старое приложение и повторите запуск.")

    with (
        closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=1)) as original,
        closing(sqlite3.connect(dest)) as copied,
    ):
        if managed and original.execute("PRAGMA user_version").fetchone()[0] > 0:
            raise MigrationError(
                "База данных создана более новой версией. Автоматический перенос остановлен."
            )
        original.backup(copied, pages=512, progress=progress)
        if copied.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise MigrationError("Копия базы данных не прошла проверку целостности.")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _managed(path):
    return path.as_posix() in {"memory.db", "platform.sqlite3"} or (
        path.parts[0] == "coding" and path.suffix == ".sqlite3"
    )


def _copy(source, stage):
    lock = source / "platform.sqlite3.lock"
    if lock.exists():
        _entry(lock)
        with closing(sqlite3.connect(lock.as_uri() + "?mode=ro", uri=True, timeout=0)) as owner:
            owner.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
    entries = _snapshot(source)
    databases = set()
    for rel, info in entries.items():
        if info is None:
            (stage / rel).mkdir(mode=0o700, parents=True, exist_ok=True)
            continue
        # Windows locks parts of a live shared-memory index. Never read its header.
        suffix = next((s for s in ("-shm", "-wal", "-journal") if rel.name.endswith(s)), None)
        if suffix and rel.name != suffix:
            base = rel.with_name(rel.name.removesuffix(suffix))
            main = entries.get(base)
            if suffix != "-shm" and info[2] and _managed(base) and (not main or not main[2]):
                raise MigrationError(
                    "Найден журнал без основной базы. Восстановите согласованную копию данных."
                )
            if main is not None:
                continue
        managed = _managed(rel)
        with (source / rel).open("rb") as stream:
            sqlite = stream.read(16) == b"SQLite format 3\x00"
        if managed and not sqlite and info[2]:
            raise MigrationError("Старая база данных повреждена. Исходные данные сохранены.")
        if sqlite:
            databases.add(rel)
    sidecars = {Path(str(rel) + ext) for rel in databases for ext in ("-shm", "-wal", "-journal")}
    for rel, info in entries.items():
        if info is None or rel in sidecars or rel.as_posix() == "platform.sqlite3.lock":
            continue
        src, dst = source / rel, stage / rel
        _entry(src)
        if rel in databases:
            _database(src, dst, _managed(rel))
        else:
            _copy_verified(src, dst)
        if os.name != "nt":
            dst.chmod(0o600 | (src.stat().st_mode & 0o100))

    if entries != _snapshot(source):
        raise MigrationError(
            "Во время переноса изменились исходные данные. Закройте приложение и повторите запуск."
        )


def migrate(home):
    """Publish a complete sibling directory atomically. A retry never appends rows."""
    source = home / LEGACY_DIR
    target = home / ".chloe"
    try:
        if os.path.lexists(target):
            return target
        try:
            old = _entry(source)
        except FileNotFoundError:
            return target
        if not stat.S_ISDIR(old.st_mode):
            raise MigrationError("Проверьте старый каталог данных.")
        with tempfile.TemporaryDirectory(prefix=".chloe-migration-", dir=home) as tmp:
            stage = Path(tmp) / "data"
            stage.mkdir(mode=0o700)
            _copy(source, stage)
            if not os.path.lexists(target):
                try:
                    stage.rename(target)
                except OSError:
                    # Another first launch may have published its complete copy first.
                    if not target.is_dir():
                        raise
        return target
    except (OSError, sqlite3.Error) as exc:
        raise MigrationError(
            "Не удалось перенести данные. Закройте прежнее приложение и проверьте каталог и свободное место."
        ) from exc


def directories(home):
    configured = os.environ.get("CHLOE_HOME")
    data = Path(configured).expanduser() if configured else home / ".chloe"
    if data == home / ".chloe":
        data = migrate(home)
    previous = home / LEGACY_WORK
    default = home / "ChloeWorkspace"
    if not default.exists() and previous.is_dir():
        default = previous
    work = Path(os.environ.get("CHLOE_WORKDIR") or default).expanduser()
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    return data, work
