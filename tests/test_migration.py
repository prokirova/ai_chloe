"""Upgrades use synthetic homes exclusively, including process restarts and WAL files."""

import os
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from chloe import migration
from chloe.coding.processes import environment
from chloe.coding.workspace import EXCLUDED
from chloe.platform.extensions import _variable


def make_old(tmp_path):
    old = tmp_path / ".dave"
    old.mkdir()
    (old / "models.json").write_text('{"local":{"provider":"llama","model":"tiny"}}', encoding="utf-8")
    (old / "platform.token").write_text("x" * 44, encoding="ascii")
    (old / "coding").mkdir()
    with closing(sqlite3.connect(old / "coding" / "repo.sqlite3")) as db, db:
        db.execute("CREATE TABLE snapshots(data BLOB)")
        db.execute("INSERT INTO snapshots VALUES (?)", (b"\x00save",))
    return old


def test_snapshot_includes_committed_wal_and_saves_permissions(tmp_path):
    old = make_old(tmp_path)
    with closing(sqlite3.connect(old / "memory.db")) as source:
        source.execute("PRAGMA journal_mode=WAL")
        source.execute("PRAGMA wal_autocheckpoint=0")
        source.execute("CREATE TABLE facts(id INTEGER PRIMARY KEY, fact TEXT UNIQUE)")
        source.execute("INSERT INTO facts(fact) VALUES ('Курс')")
        source.commit()
        source.execute("INSERT INTO facts(fact) VALUES ('Uncommitted')")
        assert (old / "memory.db-wal").stat().st_size
        target = migration.migrate(tmp_path)
        assert target == tmp_path / ".chloe"
        assert (
            old.is_dir() and (old / "platform.token").read_bytes() == (target / "platform.token").read_bytes()
        )
        assert (target / "models.json").read_bytes() == (old / "models.json").read_bytes()
        assert not (target / "memory.db-wal").exists()
        with closing(sqlite3.connect(target / "memory.db")) as copied:
            assert copied.execute("SELECT * FROM facts").fetchall() == [(1, "Курс")]
        with closing(sqlite3.connect(target / "coding" / "repo.sqlite3")) as copied:
            assert copied.execute("SELECT * FROM snapshots").fetchall() == [(b"\x00save",)]
        if os.name != "nt":
            assert (target / "platform.token").stat().st_mode & 0o077 == 0
    (target / "models.json").write_bytes(b"new")
    assert migration.migrate(tmp_path) == target
    assert (target / "models.json").read_bytes() == b"new"


def test_existing_destination_is_untouched(tmp_path):
    make_old(tmp_path)
    current = tmp_path / ".chloe"
    current.mkdir()
    (current / "memory.db").write_bytes(b"existing")
    assert migration.migrate(tmp_path) == current
    assert [f.name for f in current.iterdir()] == ["memory.db"]
    assert (current / "memory.db").read_bytes() == b"existing"


@pytest.mark.parametrize("failure", ["corrupt", "newer", "interrupt", "race", "mismatch", "server"])
def test_failed_upgrade_leaves_no_partial_home_and_can_retry(tmp_path, monkeypatch, failure):
    old = make_old(tmp_path)
    path = old / "memory.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE example(x)")
        if failure == "newer":
            db.execute("PRAGMA user_version=9")
    original = path.read_bytes()
    if failure == "corrupt":
        path.write_bytes(b"not a database")
    copy = shutil.copyfile

    def replacement(src, dst):
        if failure == "interrupt":
            raise KeyboardInterrupt
        if failure == "race":
            (old / "appeared").write_bytes(b"changed")
        copy(src, dst)
        if failure == "mismatch":
            dst.write_bytes(b"damaged")

    with closing(sqlite3.connect(old / "platform.sqlite3.lock")) as lock, monkeypatch.context() as mp:
        if failure == "server":
            lock.execute("BEGIN EXCLUSIVE")
        mp.setattr(shutil, "copyfile", replacement)
        error = KeyboardInterrupt if failure == "interrupt" else migration.MigrationError
        with pytest.raises(error):
            migration.migrate(tmp_path)
    assert not (tmp_path / ".chloe").exists()
    assert not list(tmp_path.glob(".chloe-migration-*"))
    assert path.read_bytes() == (b"not a database" if failure == "corrupt" else original)
    if failure == "corrupt":
        path.write_bytes(original)
    if failure == "newer":
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA user_version=0")
    assert (migration.migrate(tmp_path) / "memory.db").is_file()


def test_link_outside_home_is_never_copied(tmp_path):
    old = make_old(tmp_path)
    private = tmp_path / "outside"
    private.write_bytes(b"external")
    os.link(private, old / "linked")
    with pytest.raises(migration.MigrationError):
        migration.migrate(tmp_path)
    assert not (tmp_path / ".chloe").exists()


def test_two_simultaneous_first_starts(tmp_path):
    make_old(tmp_path)
    with ThreadPoolExecutor(2) as workers:
        targets = list(workers.map(migration.migrate, [tmp_path, tmp_path]))
    assert targets[0] == targets[1]
    assert (targets[0] / "platform.token").read_bytes() == b"x" * 44


def test_configuration_precedence_and_secret_boundaries(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "DAVE_CTX=4096\nDAVE_ZAI_KEY=fake\nCHLOE_MODEL=new\nDAVE_MODEL=old\n", encoding="utf-8-sig"
    )
    with patch.object(os, "environ", {"CHLOE_CTX": "8192", "DAVE_API_TOKEN": "x" * 42}):
        migration.load_environment(dotenv)
        assert os.getenv("CHLOE_CTX") == "8192"
        assert os.getenv("CHLOE_MODEL") == "new"
        assert os.getenv("CHLOE_ZAI_KEY") == "fake"
        assert os.getenv("CHLOE_API_TOKEN") == "x" * 42
        assert not any(key.startswith(("DAVE_", "CHLOE_")) for key in environment())
        for key in ("DAVE_API_TOKEN", "CHLOE_API_TOKEN"):
            with pytest.raises(ValueError):
                _variable(key)
    assert {".chloe", ".dave"} <= EXCLUDED


def test_custom_locations_precede_automatic_migration(tmp_path):
    make_old(tmp_path)
    with patch.object(
        os,
        "environ",
        {
            "USERPROFILE": str(tmp_path),
            "HOME": str(tmp_path),
            "DAVE_HOME": str(tmp_path / "custom"),
            "DAVE_WORKDIR": str(tmp_path / "work"),
        },
    ):
        migration.load_environment(tmp_path / ".env")
        assert migration.directories(tmp_path) == (tmp_path / "custom", tmp_path / "work")
        assert not (tmp_path / ".chloe").exists()


@pytest.mark.parametrize("upgrade", [False, True])
def test_real_cli_in_clean_copy_restarts_with_same_data(tmp_path, upgrade):
    root, home = tmp_path / "app", tmp_path / "home"
    home.mkdir()
    pkg = Path(migration.__file__).parent
    shutil.copytree(pkg, root / "chloe", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(pkg.parent / "VERSION", root / "VERSION")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DAVE_", "CHLOE_", "TELEGRAM_"))}
    env.pop("PYTHON_DOTENV_DISABLED", None)
    env.update(HOME=str(home), USERPROFILE=str(home), PYTHONPATH=str(root), PYTHONIOENCODING="utf-8")
    if upgrade:
        old = make_old(home)
        (home / "DaveWorkspace").mkdir()
        (root / ".env").write_text("DAVE_PROVIDER=ollama\nDAVE_MODEL=synthetic\n")
        with closing(sqlite3.connect(old / "memory.db")) as db, db:
            db.executescript("""
                CREATE TABLE facts(id INTEGER PRIMARY KEY, fact TEXT UNIQUE);
                INSERT INTO facts(fact) VALUES ('Synthetic fact');
                CREATE TABLE messages(id INTEGER PRIMARY KEY, session TEXT, role TEXT, content TEXT);
                INSERT INTO messages VALUES (1,'cli','user','original');
                CREATE TABLE models(session TEXT PRIMARY KEY, profile TEXT NOT NULL);
                INSERT INTO models VALUES ('cli','ollama/saved');
            """)
        from chloe.platform.store import Store
        from chloe.platform.service import Platform

        with Platform(path=old / "platform.sqlite3") as server:
            sid = server.create(model="ollama/local")["id"]
            job = server.submit(sid, text="/models")
            with server.changed:
                assert server.changed.wait_for(lambda: server.job(job["id"])["status"] == "succeeded", 5)

    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-m", "chloe"],
            cwd=tmp_path,
            env=env,
            input="/facts\n/quit\n",
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=30,
            check=True,
        )
        assert "Chloe >" in result.stdout
        if upgrade:
            assert "Synthetic fact" in result.stdout and "ollama/saved" in result.stdout
        else:
            assert "Synthetic fact" not in result.stdout
    current = home / ".chloe"
    assert (home / ("DaveWorkspace" if upgrade else "ChloeWorkspace")).is_dir()
    with closing(sqlite3.connect(current / "memory.db")) as db:
        assert db.execute("SELECT content FROM messages").fetchall() == ([("original",)] if upgrade else [])
    if upgrade:
        with closing(Store(current / "platform.sqlite3")) as store:
            assert store.session(sid)["model"] == "ollama/local"
            assert store.job(job["id"])["status"] == "succeeded"
        assert (old / "memory.db").exists()


def test_explicit_default_home_still_upgrades_existing_installation(tmp_path, monkeypatch):
    old = make_old(tmp_path)
    monkeypatch.setenv("CHLOE_HOME", str(tmp_path / ".chloe"))
    monkeypatch.setenv("CHLOE_WORKDIR", str(tmp_path / "work"))
    target, _ = migration.directories(tmp_path)
    assert (target / "models.json").read_bytes() == (old / "models.json").read_bytes()


def test_isolated_process_can_disable_dotenv_on_older_loaders(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    with patch("dotenv.load_dotenv", side_effect=AssertionError("unexpected dotenv access")):
        migration.load_environment(tmp_path / ".env")


@pytest.mark.parametrize("with_frames", [False, True])
def test_wal_upgrade_never_creates_sidecars_in_the_old_profile(tmp_path, with_frames):
    """SQLite mode=ro may still create a WAL and its shared-memory index."""
    old = make_old(tmp_path)
    source = old / "memory.db"
    with closing(sqlite3.connect(source)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE state(value TEXT)")
        db.execute("INSERT INTO state VALUES ('first')")
        db.commit()
        if with_frames:
            # Simulate the last checkpoint and a committed transaction after a crash.
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("INSERT INTO state VALUES ('last')")
            db.commit()
            checkpoint = source.read_bytes()
            frames = (old / "memory.db-wal").read_bytes()
    if with_frames:
        source.write_bytes(checkpoint)
        (old / "memory.db-wal").write_bytes(frames)

    def contents():
        return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in old.iterdir() if p.is_file()}

    before = contents()
    assert "memory.db-shm" not in before
    assert ("memory.db-wal" in before) is with_frames
    target = migration.migrate(tmp_path)
    assert contents() == before
    assert not list(target.glob("memory.db-*"))
    with closing(sqlite3.connect(target / source.name)) as copied:
        assert copied.execute("SELECT value FROM state ORDER BY rowid").fetchall() == (
            [("first",), ("last",)] if with_frames else [("first",)]
        )


@pytest.mark.parametrize("filename", ["memory.db-wal", "platform.sqlite3-journal", "coding/test.sqlite3-wal"])
def test_missing_database_with_a_nonempty_journal_stops_publication(tmp_path, filename):
    old = make_old(tmp_path)
    pending = old / filename
    pending.write_bytes(b"only remaining copy of a transaction")
    with pytest.raises(migration.MigrationError, match="журнал"):
        migration.migrate(tmp_path)
    assert not (tmp_path / ".chloe").exists()
    assert pending.read_bytes() == b"only remaining copy of a transaction"
