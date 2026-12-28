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


def _score(body, terms):
    normalized = (body or "").casefold().replace("ё", "е")
    return sum(word in normalized for word in terms.split())


_db.create_function("word_score", 2, _score, deterministic=True)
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
CREATE TABLE IF NOT EXISTS fact_sources(
 scope TEXT NOT NULL, fact_id INTEGER NOT NULL, message_id INTEGER NOT NULL,
 PRIMARY KEY(scope, fact_id, message_id)
);
CREATE INDEX IF NOT EXISTS sources_message ON fact_sources(message_id);
CREATE TABLE IF NOT EXISTS context_exclusions(message_id INTEGER PRIMARY KEY);
CREATE TRIGGER IF NOT EXISTS remove_message_links AFTER DELETE ON messages BEGIN
 DELETE FROM fact_sources WHERE message_id=OLD.id;
 DELETE FROM context_exclusions WHERE message_id=OLD.id;
END;
""")


def clean(s):
    """Terminal input can contain stray surrogate bytes; turn them back into real text."""
    text = s or ""
    try:
        return text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    except UnicodeEncodeError:
        # UTF-16 clients may supply pairs or lone surrogates that are not escaped bytes.
        return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def add(session, role, content):
    with _lock:
        inserted = _db.execute(
            "INSERT INTO messages(session,role,content) VALUES(?,?,?)", (session, role, clean(content))
        )
        _db.commit()
        return inserted.lastrowid


def recent(session, n=20, before=None, *, include_start=False):
    with _lock:
        rows = _db.execute(
            "SELECT role, content FROM messages WHERE session=? AND (? IS NULL OR id < ?) "
            "AND id NOT IN context_exclusions ORDER BY id DESC LIMIT ?",
            (session, before, before, n),
        ).fetchall()
        if include_start and len(rows) == n:
            opening = _db.execute(
                "SELECT role,substr(content,1,700) FROM messages WHERE session=? "
                "AND (? IS NULL OR id < ?) AND id NOT IN context_exclusions ORDER BY id LIMIT 2",
                (session, before, before),
            ).fetchall()
            if opening and opening[0] not in rows:
                # Include the reply with the opening premise and limit unrelated middle turns.
                rows = rows[:4] + list(reversed(opening))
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


def _normalized(text):
    return " ".join(text.casefold().replace("ё", "е").strip(" .!?").split())


def _subject(text):
    """Only unambiguous single-valued attributes qualify for an explicit correction."""
    text = _normalized(text)
    if re.search(
        r"\b(?:друга|подруги|брата|сестры|коллеги|мамы|папы|their|his|her)\b|"
        r"\b(?:его|ее) (?:любим\w*|родной|город|имя|часовой)\b",
        text,
    ):
        return ""
    match = re.search(
        r"\b(?:любим\w* (?:цвет|блюдо|фильм|книга|игра|город|язык)|родной город|город проживания|"
        r"часовой пояс|мое имя|меня зовут|favorite (?:color|food|movie|book|game|city|language)|"
        r"home city|time zone|my name)\b",
        text,
    )
    return match[0] if match else ""


def _fact_rows():
    if _scope.get() is None:
        return _db.execute("SELECT id, fact FROM facts").fetchall()
    return _db.execute("SELECT id, fact FROM session_facts WHERE session=?", (_scope.get(),)).fetchall()


def _exclude(fact_id, value, *, before=None):
    """Retain the human-readable archive but withhold linked turns from recall and model input."""
    scope = _scope.get() or ""
    origins = {
        row[0]
        for row in _db.execute(
            "SELECT message_id FROM fact_sources WHERE scope=? AND fact_id=?", (scope, fact_id)
        )
    }
    terms = set(re.findall(r"[\w]+(?:-[\w]+)*", _normalized(value)))
    terms -= set(
        "я у в на это мой моя мое мои твой ваша пользователь пользователя код курса "
        "любимый цвет город имя есть the my your user is of a i in".split()
    )
    markers = {word for word in terms if len(word) >= 4 and re.search(r"\d", word)}
    normalized = _normalized(value)
    # Include previous mentions and assistant echoes, even for migrated facts with no provenance.
    sql = "SELECT id, session, role, content FROM messages WHERE (? IS NULL OR id < ?)"
    params = [before, before]
    if scope:
        sql += " AND session=?"
        params.append(scope)
    else:
        sql += " AND session NOT LIKE 'api:%' AND session NOT LIKE 'coding:api:%'"
    hide = []
    previous = set()
    for number, session, role, content in _db.execute(sql + " ORDER BY id", params):
        body = _normalized(content)
        words = set(re.findall(r"[\w]+(?:-[\w]+)*", body)) if terms else set()
        mentioned = bool(terms and terms <= words or markers & words) or normalized in body
        if number in origins or mentioned or (role == "assistant" and session in previous):
            hide.append((number,))
        previous.discard(session)
        if role == "user" and (number in origins or mentioned):
            previous.add(session)
    _db.executemany("INSERT OR IGNORE INTO context_exclusions VALUES(?)", hide)
    _db.execute("DELETE FROM fact_sources WHERE scope=? AND fact_id=?", (scope, fact_id))


def remember(fact, *, message_id=None):
    value = clean(fact).strip()
    if not value:
        raise ValueError("Укажите непустой факт.")
    with _lock, _db:
        _db.execute("BEGIN IMMEDIATE")
        source = _db.execute(
            "SELECT content FROM messages WHERE id=? AND role='user'", (message_id,)
        ).fetchone()
        prompt = source[0] if source else ""
        rows = _fact_rows()
        key = _normalized(value)
        scope = _scope.get()
        existing = next((i for i, body in rows if _normalized(body) == key), None)
        subject = _subject(value)
        correction = re.search(
            r"(?i)\b(?:теперь|вместо|замени|исправь|обнови|instead|replace|update)\b", prompt
        )
        alternatives = [(i, body) for i, body in rows if subject and _subject(body) == subject]
        if existing is not None:
            number = existing
        elif correction and subject == _subject(prompt) and len(alternatives) == 1:
            number, original = alternatives[0]
            _exclude(number, original, before=message_id)
            if scope is None:
                _db.execute("UPDATE facts SET fact=? WHERE id=?", (value, number))
            else:
                _db.execute(
                    "UPDATE session_facts SET fact=? WHERE id=? AND session=?", (value, number, scope)
                )
        elif scope is None:
            number = _db.execute("INSERT INTO facts(fact) VALUES(?)", (value,)).lastrowid
        else:
            number = _db.execute(
                "INSERT INTO session_facts(session,fact) VALUES(?,?)", (scope, value)
            ).lastrowid
        if source:
            _db.execute("INSERT OR IGNORE INTO fact_sources VALUES(?,?,?)", (scope or "", number, message_id))


def fact_matches(topic):
    """Find explicit subjects only. The caller must show the actual fact before deleting it."""
    terms = set(re.findall(r"[\w]+(?:-[\w]+)*", _normalized(topic)))
    terms -= {"мой", "моем", "мое", "моя", "мою", "моей", "что", "меня", "я", "про", "my", "the", "about"}
    if not terms:
        return []

    def relevant(value):
        body = _normalized(value)
        for word in terms:
            if word.startswith(("университет", "вуз")):
                if not re.search(r"\b(?:университет\w*|вуз\w*|учусь в|учится в|студент\w*)\b", body):
                    return False
            elif not re.search(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", body):
                return False
        return True

    return [(i, value) for i, value in facts() if relevant(value)]


def forget(fact_id, *, expected=None):
    with _lock, _db:
        _db.execute("BEGIN IMMEDIATE")
        item = next((value for i, value in _fact_rows() if i == fact_id), None)
        if item is None or expected is not None and item != expected:
            return False
        _exclude(fact_id, item)
        if _scope.get() is None:
            return bool(_db.execute("DELETE FROM facts WHERE id=?", (fact_id,)).rowcount)
        return bool(
            _db.execute(
                "DELETE FROM session_facts WHERE session=? AND id=?", (_scope.get(), fact_id)
            ).rowcount
        )


def facts(limit=None):
    query, params = "SELECT id, fact FROM facts", ()
    if _scope.get() is not None:
        query, params = "SELECT id, fact FROM session_facts WHERE session=?", (_scope.get(),)
    with _lock:
        if limit is not None:
            return _db.execute(query + " ORDER BY id DESC LIMIT ?", (*params, limit)).fetchall()
        return _db.execute(query + " ORDER BY id", params).fetchall()


def search(query, session=None, limit=6, before=None, *, include_recent=0):
    """Rank saved facts and, when requested, this session's messages by matching words."""
    words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold().replace("ё", "е"))))
    words = ([word for word in words if len(word) > 2 or word.isdigit()] or words)[:16]
    if not words and not include_recent:
        return []
    sources = "SELECT id, 'fact' AS kind, fact AS body FROM facts"
    params = [" ".join(words)]
    if _scope.get() is not None:
        sources = "SELECT id, 'fact' AS kind, fact AS body FROM session_facts WHERE session=?"
        params.append(_scope.get())
    if session is not None:
        sources += " UNION ALL SELECT id, role, content FROM messages WHERE session=? AND id NOT IN context_exclusions"
        params.append(session)
        if before is not None:
            sources += " AND id < ?"
            params.append(before)
    with _lock:
        rows = _db.execute(
            f"SELECT kind, body, word_score(body, ?) AS score FROM ({sources}) "
            "ORDER BY score DESC, kind='fact' DESC, id DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
    return [(kind, body) for index, (kind, body, score) in enumerate(rows) if score or index < include_recent]


def model(session, key=None, *, choices=()):
    with _lock, _db:
        if key is not None:
            _db.execute("INSERT OR REPLACE INTO models VALUES(?,?)", (session, key))
            _db.executemany(
                "INSERT OR REPLACE INTO model_choices VALUES(?,?,?)",
                [(session, kind, name) for kind, name in choices],
            )
        row = _db.execute("SELECT profile FROM models WHERE session=?", (session,)).fetchone()
        return row[0] if row else None


def preferred_model(session, kind):
    with _lock:
        row = _db.execute(
            "SELECT profile FROM model_choices WHERE session=? AND kind=?", (session, kind)
        ).fetchone()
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
