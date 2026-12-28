"""Write-ahead snapshots outside the repository. Never reset a user's Git index."""

import os
import sqlite3
import stat
import tempfile
from contextlib import closing
from pathlib import Path

from .. import config
from .edits import Change
from .workspace import decode


def atomic_write(workspace, change):
    path = workspace.path(change.path)
    if workspace.raw(change.path, missing=True) != change.before:
        raise ValueError(f"{change.path} изменён другим процессом. Запись отменена.")
    if change.after is None:
        path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".chloe-", delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(change.after)
        mode = change.mode
        if mode is None and change.before is not None:
            mode = stat.S_IMODE(path.stat().st_mode)
        if mode is not None:
            temp.chmod(mode & 0o777)
        if workspace.raw(change.path, missing=True) != change.before:
            raise ValueError(f"Конфликт записи {change.path}.")
        if change.before is None:
            # Exclusive creation prevents overwriting a file that appeared during approval.
            os.link(temp, path)
        else:
            temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class Checkpoints:
    def __init__(self, workspace):
        self.workspace = workspace
        self.db = config.HOME / "coding" / (workspace.identity + ".sqlite3")
        self.db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS snapshots(
                    id INTEGER PRIMARY KEY, label TEXT, kind TEXT, state TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS entries(
                    id INTEGER, path TEXT, original BLOB, updated BLOB, mode INTEGER, PRIMARY KEY(id,path)
                );
                CREATE TABLE IF NOT EXISTS pending(
                    id INTEGER, path TEXT, previous BLOB, PRIMARY KEY(id,path)
                );
                CREATE TABLE IF NOT EXISTS folders(
                    id INTEGER, path TEXT, PRIMARY KEY(id,path)
                );
            """)
        if os.name != "nt":
            self.db.chmod(0o600)

    def connect(self):
        return sqlite3.connect(self.db, timeout=10)

    def list(self):
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT id,label,kind,state,created FROM snapshots
                             ORDER BY id DESC LIMIT 50""").fetchall()
        return (
            "\n".join(
                f"#{n} · {when} UTC · {kind} · {state} · {label}" for n, label, kind, state, when in rows
            )
            or "Снимков нет."
        )

    def entries(self, number):
        with closing(self.connect()) as db:
            return [
                Change(*row)
                for row in db.execute(
                    "SELECT path,original,updated,mode FROM entries WHERE id=? ORDER BY path", (number,)
                )
            ]

    def _record(self, changes, label, kind, number=None):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if number is None:
                number = db.execute(
                    "INSERT INTO snapshots(label,kind,state) VALUES(?,?,?)",
                    (label[:160].replace("\n", " "), kind, "ready" if kind == "manual" else "pending"),
                ).lastrowid
            else:
                if not db.execute(
                    """UPDATE snapshots SET state='pending'
                        WHERE id=? AND state='ready' AND kind='auto'""",
                    (number,),
                ).rowcount:
                    raise ValueError("Снимок закрыт или ожидает восстановления.")
            for item in changes:
                previous = db.execute(
                    "SELECT updated FROM entries WHERE id=? AND path=?", (number, item.path)
                ).fetchone()
                if previous and previous[0] != item.before:
                    raise ValueError(f"Внешняя правка {item.path}. Нужен новый снимок.")
                mode = (
                    stat.S_IMODE(self.workspace.path(item.path).stat().st_mode)
                    if item.before is not None
                    else None
                )
                if kind == "auto":
                    db.execute("INSERT INTO pending VALUES(?,?,?)", (number, item.path, item.before))
                    for folder in self.workspace.path(item.path).parents:
                        if folder.exists():
                            break
                        relative = folder.relative_to(self.workspace.root).as_posix()
                        db.execute("INSERT OR IGNORE INTO folders VALUES(?,?)", (number, relative))
                db.execute(
                    """INSERT INTO entries VALUES(?,?,?,?,?)
                    ON CONFLICT(id,path) DO UPDATE SET updated=excluded.updated""",
                    (number, item.path, item.before, item.after, mode),
                )
            return number

    def _state(self, number, state):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE snapshots SET state=? WHERE id=?", (state, number))
            if state in ("ready", "restored"):
                db.execute("DELETE FROM pending WHERE id=?", (number,))

    def snapshot(self, label=""):
        changes = []
        size = 0
        for path in self.workspace.files():
            if Path(path).name.casefold() in {".gitignore", "agents.md"}:
                continue
            try:
                data = self.workspace.raw(path)
            except (OSError, ValueError):
                continue
            size += len(data)
            if size > 32 * 1024**2:
                raise ValueError("Снимок превышает 32 МиБ. Автоснимки отдельных правок остаются доступны.")
            changes.append(Change(path, data, None))
        return self._record(changes, label, "manual")

    def apply(self, changes, label="patch", number=None, *, before_write=None):
        changes = list(changes)
        if not changes or len(changes) > 200:
            raise ValueError("Требуется от 1 до 200 правок.")
        paths = set()
        prepared = []
        for item in changes:
            path = self.workspace.path(item.path)
            if path.name.casefold() in {".gitignore", "agents.md"}:
                raise PermissionError("Правила и исключения проекта доступны только для чтения.")
            if (
                path in paths
                or any(p in paths for p in path.parents)
                or any(path in p.parents for p in paths)
            ):
                raise ValueError("Пути правок пересекаются.")
            paths.add(path)
            if self.workspace.raw(item.path, missing=True) != item.before:
                raise ValueError(f"Конфликт изменений {item.path}. Перечитайте файл.")
            if item.after is not None:
                decode(item.after)
            if item.before == item.after:
                raise ValueError("Пустое изменение.")
            prepared.append(
                Change(path.relative_to(self.workspace.root).as_posix(), item.before, item.after, item.mode)
            )
        number = self._record(prepared, label, "auto", number)
        try:
            if before_write:
                before_write()
            for item in prepared:
                atomic_write(self.workspace, item)
            for item in prepared:
                if self.workspace.raw(item.path, missing=True) != item.after:
                    raise ValueError(f"Не подтверждена запись {item.path}.")
        except BaseException as failure:
            # A pending journal is also recoverable after an abrupt process exit.
            try:
                self.restore(number)
            except Exception as exc:
                raise RuntimeError(f"Проверьте снимок #{number} перед восстановлением — {exc}") from failure
            raise
        self._state(number, "ready")
        return number

    def restoration(self, number=None):
        with closing(self.connect()) as db:
            row = db.execute(
                """SELECT id,kind,state FROM snapshots
                WHERE state IN ('pending','ready','restoring') AND (? IS NULL OR id=?)
                ORDER BY id DESC LIMIT 1""",
                (number, number),
            ).fetchone()
        if not row:
            raise ValueError("Доступный снимок не найден.")
        number, kind, state = row
        changes = []
        with closing(self.connect()) as db:
            pending = dict(db.execute("SELECT path,previous FROM pending WHERE id=?", (number,)))
        for item in self.entries(number):
            current = self.workspace.raw(item.path, missing=True)
            if current == item.before and (kind == "manual" or state != "ready" or current == item.after):
                continue
            if (
                kind == "auto"
                and current != item.after
                and not (item.path in pending and current == pending[item.path])
            ):
                raise ValueError(f"Откат заблокирован. После снимка изменился {item.path}.")
            if kind == "manual" and Path(item.path).name.casefold() in {"agents.md", ".gitignore"}:
                continue
            changes.append(Change(item.path, current, item.before, item.mode))
        if kind == "manual":
            # Only delete files that the journal proves Chloe created after this snapshot.
            created = {}
            with closing(self.connect()) as db:
                for path, before, after in db.execute(
                    """
                    SELECT e.path,e.original,e.updated FROM entries e JOIN snapshots s ON s.id=e.id
                    WHERE e.id>? AND s.kind='auto' AND s.state='ready'
                      AND e.path NOT IN (SELECT path FROM entries WHERE id=?)
                    ORDER BY e.id""",
                    (number, number),
                ):
                    if before is None or path in created:
                        created[path] = after
            for path, expected in created.items():
                current = self.workspace.raw(path, missing=True)
                if current is None:
                    continue
                if current != expected:
                    raise ValueError(f"После создания изменился {path}.")
                changes.append(Change(path, current, None))
        return number, changes

    def restore(self, number=None, *, confirm=None):
        number, changes = self.restoration(number)
        if confirm is not None and not confirm(number, changes):
            raise PermissionError("Откат отменён.")
        if self.restoration(number) != (number, changes):
            raise ValueError("После подтверждения файлы изменились.")
        self._state(number, "restoring")
        for item in changes:
            atomic_write(self.workspace, item)
            if self.workspace.raw(item.path, missing=True) != item.after:
                raise ValueError(f"Не удалось восстановить {item.path}.")
        with closing(self.connect()) as db:
            folders = db.execute(
                "SELECT path FROM folders WHERE id=? ORDER BY length(path) DESC", (number,)
            ).fetchall()
        for (folder,) in folders:
            try:
                self.workspace.path(folder).rmdir()
            except OSError:
                pass  # Never remove a non-empty directory.
        self._state(number, "restored")
        return number
