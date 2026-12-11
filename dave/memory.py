"""Local memory: chat history + remembered facts, in one SQLite file."""
import sqlite3
import threading
import re
from .config import HOME

_db = sqlite3.connect(HOME / "memory.db", check_same_thread=False)
_lock = threading.Lock()
_db.create_function("fold", 1, lambda text: (text or "").casefold(), deterministic=True)
_db.executescript("""
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, session TEXT, role TEXT, content TEXT);
CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, fact TEXT UNIQUE);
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
