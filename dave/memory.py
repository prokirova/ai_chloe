"""Local memory: chat history + remembered facts, in one SQLite file."""
import sqlite3
import threading
from .config import HOME

_db = sqlite3.connect(HOME / "memory.db", check_same_thread=False)
_lock = threading.Lock()
_db.executescript("""
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, session TEXT, role TEXT, content TEXT);
CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, fact TEXT UNIQUE);
""")


def clean(s):
    """Terminal input can contain stray surrogate bytes; turn them back into real text."""
    return (s or "").encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def add(session, role, content):
    with _lock:
        _db.execute("INSERT INTO messages(session,role,content) VALUES(?,?,?)", (session, role, clean(content)))
        _db.commit()


def recent(session, n=20):
    with _lock:
        rows = _db.execute(
            "SELECT role, content FROM messages WHERE session=? ORDER BY id DESC LIMIT ?", (session, n)
        ).fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


def reset(session):
    with _lock:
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


def facts():
    with _lock:
        return _db.execute("SELECT id, fact FROM facts ORDER BY id").fetchall()