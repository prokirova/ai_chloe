"""Local memory: chat history + remembered facts, in one SQLite file."""
import json
import os
import re
import sqlite3
import threading

import psutil

from .config import HOME

_db = sqlite3.connect(HOME / "memory.db", check_same_thread=False)
_lock = threading.Lock()
_db.create_function("fold", 1, lambda text: (text or "").casefold(), deterministic=True)
_db.executescript("""
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, session TEXT, role TEXT, content TEXT);
CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, fact TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS tasks(
 id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
 session TEXT NOT NULL, state TEXT NOT NULL, pid INTEGER, started REAL
);
CREATE TABLE IF NOT EXISTS models(session TEXT PRIMARY KEY, profile TEXT NOT NULL);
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


def remember(fact):
    with _lock:
        _db.execute("INSERT OR IGNORE INTO facts(fact) VALUES(?)", (clean(fact).strip(),))
        _db.commit()


def forget(fact_id):
    with _lock:
        _db.execute("DELETE FROM facts WHERE id=?", (fact_id,))
        _db.commit()


def facts(limit=None):
    with _lock:
        if limit is not None:
            return _db.execute("SELECT id, fact FROM facts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return _db.execute("SELECT id, fact FROM facts ORDER BY id").fetchall()


def search(query, session=None, limit=6, before=None):
    """Rank saved facts and, when requested, this session's messages by matching words."""
    words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))
    words = ([word for word in words if len(word) > 2 or word.isdigit()] or words)[:16]
    if not words:
        return []
    score = " + ".join(["(instr(fold(body), ?) > 0)"] * len(words))
    sources = "SELECT id, 'fact' AS kind, fact AS body FROM facts"
    params = list(words)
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


def model(session, key=None):
    with _lock, _db:
        if key is not None:
            _db.execute("INSERT OR REPLACE INTO models VALUES(?,?)", (session, key))
        row = _db.execute("SELECT profile FROM models WHERE session=?", (session,)).fetchone()
        return row[0] if row else None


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
