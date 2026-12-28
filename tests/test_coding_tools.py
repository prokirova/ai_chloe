import shutil
import subprocess
import sys
import time

import pytest

from chloe.coding import checkpoints, intelligence
from chloe.coding.checkpoints import Checkpoints
from chloe.coding.edits import Change, parse_patch, replacement
from chloe.coding.git import Git
from chloe.coding.processes import Terminals, detect_tests, run_tests
from chloe.coding.workspace import Workspace


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "мой проект"
    root.mkdir()
    return Workspace(root)


@pytest.mark.parametrize(
    "name",
    [
        "../sibling",
        "/tmp/read",
        "C:/Users/x",
        r"..\out",
        "a/../b",
        ".ENV.local",
        ".git/config",
        "x/.ssh/pub",
        "private.pem",
        "log.txt:stream",
        "nul",
        "node_modules/a",
    ],
)
def test_restricted_names(ws, name):
    with pytest.raises(PermissionError):
        ws.path(name)


def test_alias_and_ignore_rules(ws, tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("content")
    (ws.root / "alias").hardlink_to(outside)
    with pytest.raises(PermissionError):
        ws.read("alias")
    (ws.root / "src").mkdir()
    (ws.root / ".gitignore").write_text("*.log\n!ok.log\n")
    (ws.root / "src/.gitignore").write_text("notes\n")
    for name in ("bad.log", "ok.log", "src/notes", "src/good.py", ".env"):
        (ws.root / name).write_text("content")
    assert set(ws.files()) == {".gitignore", "src/.gitignore", "src/good.py", "ok.log"}
    with pytest.raises(PermissionError):
        ws.read("src/notes")
    (ws.root / "AGENTS.md").write_text("root")
    (ws.root / "src/AGENTS.md").write_text("src")
    assert ws.rules("src/new.py") == {"AGENTS.md": "root", "src/AGENTS.md": "src"}
    assert ws.rules() == {"AGENTS.md": "root"}


def test_search_rg_and_fallback(ws, monkeypatch):
    (ws.root / "a.txt").write_text("1\nПривет", encoding="utf8")
    (ws.root / ".env").write_text("Привет", encoding="utf8")
    assert ws.search("привет") == "a.txt:2:Привет"
    monkeypatch.setattr("chloe.coding.workspace.shutil.which", lambda _: None)
    assert ws.search("привет") == "a.txt:2:Привет"


@pytest.mark.parametrize(
    "name,source,symbol",
    [
        ("widget.py", "class Widget:\n    def act(self): pass\n", "act"),
        ("widget.ts", "interface Product { id: number }", "Product"),
        ("widget.tsx", "const Card = () => <div/>", "Card"),
        ("widget.js", "export function myFunc() {}", "myFunc"),
    ],
)
def test_tree_sitter(ws, name, source, symbol):
    (ws.root / name).write_text(source)
    assert symbol in intelligence.symbols(ws, symbol)
    assert not list(intelligence.diagnostics(name, source))


def test_python_symbol_search_includes_constants_and_targeted_locals(ws):
    (ws.root / "settings.py").write_text(
        "TIMEOUT: int = 10\nclass Config:\n    count = 2\n    def read(self):\n"
        "        temporary = self.count\n        self.saved = temporary\n"
    )
    overview = intelligence.symbols(ws)
    assert "TIMEOUT" in overview and "count" in overview
    assert "temporary" not in overview and "saved" not in overview
    assert "settings.py:5" in intelligence.symbols(ws, "temporary")
    assert "settings.py" not in intelligence.symbols(ws, "saved")


def test_lsp_integration(ws):
    (ws.root / "app.py").write_text("def answer():\n    return 42\n\nprint(answer())\n")
    assert "app.py:1:5" in intelligence.lsp(ws, "definition", "app.py", 4, 8)
    assert "app.py:4:7" in intelligence.lsp(ws, "references", "app.py", 1, 6)
    assert "answer" in intelligence.lsp(ws, "hover", "app.py", 4, 8)


def test_patch_roundtrip_including_no_newline(ws):
    files = [
        Change("a.txt", b"a\r\nb\r\nc", b"one\r\nb\r\nthree"),
        Change("d/new.py", None, b"x=1\n"),
        Change("deleted", b"remove", None),
        Change("d/empty.txt", None, b""),
        Change("empty-deleted", b"", None),
    ]
    for item in files:
        if item.before is not None:
            (ws.root / item.path).write_bytes(item.before)
    patch = "".join(item.diff() for item in files)
    assert parse_patch(ws, patch) == files
    store = Checkpoints(ws)
    number = store.apply(files)
    assert ws.read("a.txt") == "one\nb\nthree"
    assert ws.read("d/new.py") == "x=1\n"
    assert not (ws.root / "deleted").exists()
    Checkpoints(ws).restore(number)
    assert not (ws.root / "d").exists()
    for item in files:
        assert ws.raw(item.path, missing=True) == item.before


def test_mixed_line_endings_survive_patches_and_rollback(ws):
    path = ws.root / "mixed.txt"
    original = b"\xef\xbb\xbfheader\r\nalpha\nbeta\r\nend\n"
    path.write_bytes(original)
    change = replacement(ws, path.name, "alpha\nbeta", "changed first\nchanged second")
    assert change.after == b"\xef\xbb\xbfheader\r\nchanged first\nchanged second\r\nend\n"
    assert parse_patch(ws, change.diff()) == [change]
    store = Checkpoints(ws)
    number = store.apply([change])
    assert path.read_bytes() == change.after
    store.restore(number)
    assert path.read_bytes() == original


def test_multihunk_patch(ws):
    data = b"".join(f"{i}\n".encode() for i in range(30))
    (ws.root / "a.txt").write_bytes(data)
    after = data.replace(b"0\n", b"0\nnew\n")
    edit = Change("a.txt", data, after)
    assert parse_patch(ws, edit.diff()) == [edit]
    for broken in (
        edit.diff().replace("-1,", "-3,"),
        edit.diff().replace(" 1\n", " wrong\n"),
        edit.diff().replace("b/a.txt", "b/x"),
        "+++",
        edit.diff() + "junk\n",
    ):
        with pytest.raises(ValueError):
            parse_patch(ws, broken)


def test_grouping_and_user_conflict(ws):
    file = ws.root / "a.txt"
    file.write_bytes(b"\xef\xbb\xbfmine\r\n")
    store = Checkpoints(ws)
    n = store.apply([replacement(ws, "a.txt", "mine", "one")])
    store.apply([replacement(ws, "a.txt", "one", "two")], number=n)
    assert file.read_bytes() == b"\xef\xbb\xbftwo\r\n"
    file.write_bytes(b"external")
    with pytest.raises(ValueError, match="изменился"):
        store.restore(n)
    assert file.read_bytes() == b"external"
    file.write_bytes(b"\xef\xbb\xbftwo\r\n")
    store.restore(n)
    assert file.read_bytes() == b"\xef\xbb\xbfmine\r\n"


def test_confirmation_race(ws):
    store = Checkpoints(ws)
    file = ws.root / "a.txt"
    file.write_bytes(b"old")
    edit = replacement(ws, "a.txt", "old", "new")
    file.write_bytes(b"user")
    with pytest.raises(ValueError):
        store.apply([edit])
    assert file.read_bytes() == b"user"


def test_batch_write_reverts_partial_changes(ws, monkeypatch):
    real = checkpoints.atomic_write

    def fail(workspace, item):
        if item.path == "b":
            raise OSError("disk full")
        real(workspace, item)

    monkeypatch.setattr(checkpoints, "atomic_write", fail)
    with pytest.raises(OSError):
        Checkpoints(ws).apply([Change("a", None, b"a"), Change("b", None, b"b")])
    assert not (ws.root / "a").exists()


def test_manual_snapshot(ws):
    store = Checkpoints(ws)
    file = ws.root / "original"
    file.write_bytes(b"user")
    n = store.snapshot("before")
    file.unlink()
    (ws.root / "extra").write_bytes(b"new")
    store.apply([Change("agent.txt", None, b"created")])
    with pytest.raises(PermissionError):
        store.restore(n, confirm=lambda *_: False)
    store.restore(n)
    assert ws.read("original") == "user"
    assert ws.read("extra") == "new"
    assert not (ws.root / "agent.txt").exists()


def test_pending_same_file_restores_after_restart(ws):
    (ws.root / "a").write_bytes(b"original")
    store = Checkpoints(ws)
    n = store.apply([Change("a", b"original", b"one")])
    store._record([Change("a", b"one", b"two")], "test", "auto", n)
    Checkpoints(ws).restore(n)
    assert ws.read("a") == "original"


def test_changed_file_during_restore_confirmation(ws):
    store = Checkpoints(ws)
    n = store.apply([Change("a", None, b"a"), Change("b", None, b"b")])

    def modify(*_):
        (ws.root / "b").write_bytes(b"external")
        return True

    with pytest.raises(ValueError):
        store.restore(n, confirm=modify)
    assert ws.read("a") == "a"
    assert ws.read("b") == "external"


def test_child_rules_for_new_directory_and_restricted_git(ws):
    (ws.root / "src").mkdir()
    (ws.root / "src/AGENTS.md").write_text("nested")
    assert ws.rules("src/package/new.py") == {"src/AGENTS.md": "nested"}
    (ws.root / "src/.git").mkdir()
    assert not list(ws.files())
    with pytest.raises(PermissionError):
        ws.path("src/package/new.py")


def test_diagnostics_line_numbers():
    text = "def f(arg):\n    return f(arg)\n"
    assert "demo.py:2" in next(intelligence.diagnostics("demo.py", text))
    assert "demo.ts:1" in next(intelligence.diagnostics("demo.ts", "const broken = ;"))
    assert "demo.py:1" in next(intelligence.diagnostics("demo.py", "return 1"))


def test_git_and_review(ws):
    def git(*args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Tester",
                "-c",
                "user.email=t@example.org",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=ws.root,
        )

    git("init", "-b", "main")
    app = ws.root / "app.py"
    app.write_bytes(b"x=1\n")
    git("add", "app.py")
    git("commit", "-m", "initial")
    repo = Git(ws)
    assert "initial" in repo.log()
    assert "main" in repo.branches()
    assert "feat/new" in repo.switch("feat/new", create=True)
    assert "HEAD main" in repo.switch("main")
    app.write_bytes(b"x=2\n")
    git("add", "app.py")
    app.write_bytes(b"def bad(data=[]): pass\n")
    (ws.root / ".env").write_text("secret")
    (ws.root / "new file").write_bytes(b"a")
    assert "+x=2" in repo.diff(scope="staged")
    assert "-x=2" in repo.diff(scope="working")
    assert "-x=1" in repo.diff()
    assert "+a" in repo.diff()
    assert "app.py:1" in intelligence.review(ws, repo)
    assert ".env" not in repo.status() and "secret" not in repo.diff()
    with pytest.raises(ValueError):
        repo.switch("feat/new")
    store = Checkpoints(ws)
    n = store.apply([replacement(ws, "app.py", "=[]", "=None")])
    store.restore(n)
    assert git("show", ":app.py") == b"x=2\n"
    assert ws.read("app.py") == "def bad(data=[]): pass\n"


def test_terminal_lifetime(ws):
    sessions = Terminals(ws.root)
    try:
        assert "running" in sessions.execute(
            "start", "one", [sys.executable, "-u", "-c", "print(input().upper()); input()"]
        )
        sessions.execute("send", "one", "hello")
        deadline = time.monotonic() + 8
        while "HELLO" not in sessions.execute("output", "one"):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert "exit=" in sessions.execute("stop", "one")
        assert not sessions.sessions
    finally:
        sessions.close()


def test_real_test_runner(ws):
    path = ws.root / "test_project.py"
    path.write_text("def test_add(): assert 1==2")
    cmd = detect_tests(ws)
    failed = run_tests(ws.root, cmd)
    assert not failed.ok and "test_project.py:1" in failed.report()
    path.write_text("def test_add(): assert 1==1")
    result = run_tests(ws.root, cmd)
    assert result.ok and "1 passed" in result.summary()
    assert not run_tests(ws.root, [sys.executable, "-c", "import time;time.sleep(10)"], timeout=0.25).ok


def test_test_discovery_respects_exclusions_and_mixed_projects(ws):
    (ws.root / "tests").mkdir()
    (ws.root / "tests/test_one.py").write_text("pass")
    (ws.root / ".gitignore").write_text("tests/\n")
    assert detect_tests(ws) is None
    (ws.root / "pyproject.toml").write_text("[tool.ruff]\n")
    (ws.root / "package.json").write_text('{"scripts":{"test":"vitest run"}}')
    assert detect_tests(ws)[1:] == ["test"]
    (ws.root / "widget_test.py").write_text("pass")
    assert "pytest" in detect_tests(ws)


def test_native_node_tests_without_npm(ws, monkeypatch):
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 20:
        pytest.skip("Node.js 20+ unavailable")
    monkeypatch.setattr(shutil, "which", lambda name: node if name == "node" else None)
    package = ws.root / "package.json"
    package.write_text('{"scripts":{"test":"node --test"}}')
    cmd = detect_tests(ws)
    assert cmd == [node, "--test"]
    assert not run_tests(ws.root, cmd).ok
    test = ws.root / "example.test.cjs"
    test.write_text("const test = require('node:test'); test('value', () => {throw Error('bad')})")
    failure = run_tests(ws.root, cmd)
    assert not failure.ok and "bad" in failure.report()
    test.write_text("const test = require('node:test'); test('value', () => {})")
    assert run_tests(ws.root, cmd).ok
    package.write_text('{"scripts":{"pretest":"node setup.js","test":"node --test"}}')
    assert detect_tests(ws) == ["npm", "test"]


@pytest.mark.parametrize(
    "output,ok",
    [
        ("2 skipped in 0.01s", False),
        ("1 xfailed, 1 deselected in 1.0s", False),
        ("1 failed, 2 passed in 3.0s", False),
        ("1 passed, 1 skipped in 1.0s", True),
        ("no tests ran in 0.01s", False),
    ],
)
def test_pytest_exit_zero_does_not_guarantee_a_pass(output, ok):
    from chloe.coding.processes import TestResult

    assert TestResult(["pytest.exe"], 0, output, 1).ok is ok
