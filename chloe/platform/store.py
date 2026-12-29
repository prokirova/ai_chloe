"""The platform journal. Transitions and their SSE records commit together."""

import json
import os
import sqlite3
import time
from pathlib import Path

FINAL = frozenset({"succeeded", "failed", "cancelled", "interrupted", "paused"})
ACTIVE = frozenset({"running", "waiting_approval", "pausing", "cancelling"})


class Missing(LookupError):
    pass


class Conflict(RuntimeError):
    pass


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


class Store:
    """One owner per database. The service serializes transactions with its condition."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # A SQLite lock is released by the OS even if the owner was killed.
        self.owner = sqlite3.connect(str(path) + ".lock", timeout=0, check_same_thread=False)
        try:
            self.owner.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            self.owner.close()
            raise Conflict("Сервер уже запущен с этой базой.") from exc
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        try:
            if os.name != "nt":
                path.chmod(0o600)
            self.db.executescript("""
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS sessions(
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, project TEXT, mode TEXT NOT NULL,
                    model TEXT NOT NULL, extensions TEXT NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs(
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    request_id TEXT, request TEXT NOT NULL, status TEXT NOT NULL, result TEXT,
                    task_id INTEGER, attempt INTEGER DEFAULT 0, created REAL NOT NULL, updated REAL NOT NULL,
                    UNIQUE(session_id,request_id)
                );
                CREATE TABLE IF NOT EXISTS events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    job_id TEXT REFERENCES jobs(id) ON DELETE CASCADE, type TEXT NOT NULL,
                    time REAL NOT NULL, data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS by_session ON jobs(session_id,created);
                CREATE INDEX IF NOT EXISTS by_status ON jobs(status,created);
                CREATE INDEX IF NOT EXISTS session_events ON events(session_id,id);
                CREATE INDEX IF NOT EXISTS job_events ON events(job_id,id);
                CREATE TABLE IF NOT EXISTS job_outputs(
                    event_id INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
                    output TEXT NOT NULL, path TEXT, truncated INTEGER NOT NULL
                );
            """)
            with self.db:
                for row in self.db.execute(
                    "SELECT id,session_id,status FROM jobs WHERE status IN ('queued','running',"
                    "'waiting_approval','pausing','cancelling')"
                ).fetchall():
                    status = row["status"]
                    if status in ACTIVE or status == "queued":
                        state = {"queued": "paused", "cancelling": "cancelled"}.get(status, "interrupted")
                        self.transition(
                            row, state, "Сервер перезапущен. Проверьте результат перед продолжением."
                        )
        except BaseException:
            self.close()
            raise

    def close(self):
        self.db.close()
        self.owner.close()

    def session(self, sid):
        row = self.db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        if not row:
            raise Missing("Сессия не найдена.")
        return dict(row, extensions=json.loads(row["extensions"]))

    def job(self, jid):
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        if not row:
            raise Missing("Задание не найдено.")
        return row

    def event(self, sid, kind, data, jid=None):
        return self.db.execute(
            "INSERT INTO events(session_id,job_id,type,time,data) VALUES(?,?,?,?,?)",
            (sid, jid, kind, time.time(), encode(data)),
        ).lastrowid

    def transition(self, job, status, result=None, **fields):
        self.db.execute(
            "UPDATE jobs SET status=?,result=?,updated=? WHERE id=?", (status, result, time.time(), job["id"])
        )
        self.event(job["session_id"], "job." + status, fields, job["id"])

    def events(self, sid, jid, after, limit=100):
        if jid:
            rows = self.db.execute(
                "SELECT * FROM events WHERE job_id=? AND id>? ORDER BY id LIMIT ?", (jid, after, limit)
            )
        else:
            rows = self.db.execute(
                "SELECT * FROM events WHERE session_id=? AND id>? ORDER BY id LIMIT ?", (sid, after, limit)
            )
        return [dict(row, data=json.loads(row["data"])) for row in rows]
