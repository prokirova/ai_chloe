"""Local memory: chat history + remembered facts, in one SQLite file."""
import json
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from contextvars import ContextVar

import psutil

from .config import HOME

_db = sqlite3.connect(HOME / "memory.db", check_same_thread=False)
_lock = threading.Lock()
_scope = ContextVar("fact_scope", default=None)
_db.create_function("fold", 1, lambda text: (text or "").casefold(), deterministic=True)
_db.executescript("""
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, session TEXT, role TEXT, content TEXT);
CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, fact TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS session_facts(
 id INTEGER PRIMARY KEY, session TEXT NOT NULL, fact TEXT NOT NULL, UNIQUE(session,fact)
);
CREATE TABLE IF NOT EXISTS tasks(
 id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
 session TEXT NOT NULL, state TEXT NOT NULL, pid INTEGER, started REAL
);
CREATE TABLE IF NOT EXISTS models(session TEXT PRIMARY KEY, profile TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS model_choices(
 session TEXT NOT NULL, kind TEXT NOT NULL, profile TEXT NOT NULL, PRIMARY KEY(session,kind)
);
CREATE TABLE IF NOT EXISTS file_origins(
 session TEXT NOT NULL, path TEXT NOT NULL, version TEXT NOT NULL, test_file INTEGER NOT NULL,
 PRIMARY KEY(session,path)
);
CREATE INDEX IF NOT EXISTS messages_session_id ON messages(session,id);
""")


def clean(s):
    """Terminal input can contain stray surrogate bytes; turn them back into real text."""
    return (s or "").encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def add(session, role, content):
    with _lock:
        inserted = _db.execute("INSERT INTO messages(session,role,content) VALUES(?,?,?)", (session, role, clean(content)))
        _db.commit()
        return inserted.lastrowid


def recent(session, n=20, before=None):
    with _lock:
        rows = _db.execute(
            "SELECT role, content FROM messages WHERE session=? AND (? IS NULL OR id < ?) ORDER BY id DESC LIMIT ?", (session, before, before, n)
        ).fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


def reset(session):
    with _lock:
        _db.execute("DELETE FROM tasks WHERE session=?", (session,))
        _db.execute("DELETE FROM messages WHERE session=?", (session,))
        _db.commit()


@contextmanager
def isolated(session):
    """Server conversations never read or mutate the standalone user's global facts."""
    token = _scope.set(session)
    try:
        yield
    finally:
        _scope.reset(token)


def remove_session(session):
    with _lock, _db:
        for table in ("tasks", "messages", "models", "model_choices", "session_facts", "file_origins"):
            _db.execute(f"DELETE FROM {table} WHERE session=?", (session,))


def remember(fact):
    value = clean(fact).strip()
    with _lock, _db:
        if _scope.get() is None:
            _db.execute("INSERT OR IGNORE INTO facts(fact) VALUES(?)", (value,))
        else:
            _db.execute("INSERT OR IGNORE INTO session_facts(session,fact) VALUES(?,?)", (_scope.get(), value))


def forget(fact_id):
    with _lock, _db:
        if _scope.get() is None:
            return bool(_db.execute("DELETE FROM facts WHERE id=?", (fact_id,)).rowcount)
        return bool(_db.execute("DELETE FROM session_facts WHERE session=? AND id=?", (_scope.get(), fact_id)).rowcount)


def facts(limit=None):
    query, params = "SELECT id, fact FROM facts", ()
    if _scope.get() is not None:
        query, params = "SELECT id, fact FROM session_facts WHERE session=?", (_scope.get(),)
    with _lock:
        if limit is not None:
            return _db.execute(query + " ORDER BY id DESC LIMIT ?", (*params, limit)).fetchall()
        return _db.execute(query + " ORDER BY id", params).fetchall()


def search(query, session=None, limit=6, before=None):
    """Rank saved facts and, when requested, this session's messages by matching words."""
    words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))
    words = ([word for word in words if len(word) > 2 or word.isdigit()] or words)[:16]
    if not words:
        return []
    score = " + ".join(["(instr(fold(body), ?) > 0)"] * len(words))
    sources = "SELECT id, 'fact' AS kind, fact AS body FROM facts"
    params = list(words)
    if _scope.get() is not None:
        sources = "SELECT id, 'fact' AS kind, fact AS body FROM session_facts WHERE session=?"
        params.append(_scope.get())
    if session is not None:
        sources += " UNION ALL SELECT id, role, content FROM messages WHERE session=?"
        params.append(session)
        if before is not None:
            sources += " AND id < ?"
            params.append(before)
    with _lock:
        rows = _db.execute(
            f"SELECT kind, body, {score} AS score FROM ({sources}) "
            "WHERE score > 0 ORDER BY score DESC, kind='fact' DESC, id DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
    return [(kind, body) for kind, body, _ in rows]


def model(session, key=None, *, choices=()):
    with _lock, _db:
        if key is not None:
            _db.execute("INSERT OR REPLACE INTO models VALUES(?,?)", (session, key))
            _db.executemany("INSERT OR REPLACE INTO model_choices VALUES(?,?,?)",
                            [(session, kind, name) for kind, name in choices])
        row = _db.execute("SELECT profile FROM models WHERE session=?", (session,)).fetchone()
        return row[0] if row else None


def preferred_model(session, kind):
    with _lock:
        row = _db.execute("SELECT profile FROM model_choices WHERE session=? AND kind=?",
                          (session, kind)).fetchone()
    return row[0] if row else None


def record_file(session, path, previous, version, test_file):
    """An edit must never turn someone else's file into a Chloe creation."""
    with _lock, _db:
        if previous is None:
            _db.execute("INSERT OR REPLACE INTO file_origins VALUES(?,?,?,?)",
                        (session, str(path), json.dumps(version), int(test_file)))
        else:
            _db.execute("UPDATE file_origins SET version=? WHERE session=? AND path=? AND version=?",
                        (json.dumps(version), session, str(path), json.dumps(previous)))


def file_origin(session, path, version):
    with _lock:
        row = _db.execute("SELECT test_file FROM file_origins WHERE session=? AND path=? AND version=?",
                          (session, str(path), json.dumps(version))).fetchone()
    return {"test_file": bool(row[0])} if row else None


def tasks(session):
    with _lock:
        rows = _db.execute(
            "SELECT id,substr(content,1,100),state FROM tasks JOIN messages USING(id,session) "
            "WHERE session=? ORDER BY id DESC", (session,)).fetchall()
    return [(number, goal, json.loads(state)) for number, goal, state in rows]


def _running(pid, started):
    if not pid:
        return False
    try:
        return psutil.Process(pid).create_time() == started
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def discard(session, number):
    """Drop only the interrupted job, leaving its files and chat intact."""
    with _lock, _db:
        _db.execute("BEGIN IMMEDIATE")
        row = _db.execute("SELECT pid,started FROM tasks WHERE session=? AND id=?", (session, number)).fetchone()
        if not row or _running(*row):
            return False
        _db.execute("DELETE FROM tasks WHERE session=? AND id=?", (session, number))
        return True


def begin(session, text, resume=None):
    """Commit the user turn and claim the task together, including across processes."""
    pid, started = os.getpid(), psutil.Process().create_time()
    with _lock, _db:
        _db.execute("BEGIN IMMEDIATE")
        if resume is None:
            number = _db.execute("INSERT INTO messages(session,role,content) VALUES(?,'user',?)",
                                 (session, text)).lastrowid
            _db.execute("INSERT INTO tasks VALUES(?,?,?,?,?)", (number, session, "{}", pid, started))
            return number, text, {}
        row = _db.execute(
            "SELECT id,content,state,pid,started FROM tasks JOIN messages USING(id,session) "
            "WHERE session=? AND (?=0 OR id=?) ORDER BY id DESC LIMIT 1", (session, resume, resume)).fetchone()
        if not row:
            raise ValueError("Нет прерванной задачи с таким номером.")
        number, text, data, owner, since = row
        if _running(owner, since):
            raise ValueError("Задача уже выполняется.")
        state = json.loads(data)
        if state.get("inflight"):
            raise ValueError(f"Неизвестен результат {state['inflight']}. Проверьте его вручную. "
                             "Автоповтор заблокирован. После проверки задайте оставшиеся действия отдельно. "
                             f"Убрать запись из списка можно через /discard {number}.")
        _db.execute("UPDATE tasks SET pid=?,started=? WHERE id=?", (pid, started, number))
        return number, text, state


def checkpoint(number, state):
    with _lock, _db:
        updated = _db.execute("UPDATE tasks SET state=? WHERE id=? AND pid=?",
                              (json.dumps(state, ensure_ascii=False), number, os.getpid()))
        if not updated.rowcount:
            raise RuntimeError("Задача больше не активна.")


def finish(number, session, reply=None, *, keep=False):
    with _lock, _db:
        sql = "UPDATE tasks SET pid=NULL,started=NULL" if keep else "DELETE FROM tasks"
        updated = _db.execute(sql + " WHERE id=? AND session=? AND pid=?", (number, session, os.getpid()))
        if updated.rowcount and reply is not None:
            _db.execute("INSERT INTO messages(session,role,content) VALUES(?,'assistant',?)",
                        (session, clean(reply)))


def history(session, limit=50, before=None):
    """A stable backwards cursor for UI history pages, returned in reading order."""
    with _lock:
        rows = _db.execute(
            "SELECT id,role,content FROM messages WHERE session=? AND (? IS NULL OR id < ?) "
            "ORDER BY id DESC LIMIT ?", (session, before, before, limit),
        ).fetchall()
    return [dict(id=n, role=role, content=content) for n, role, content in reversed(rows)]
