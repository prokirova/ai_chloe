
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import chloe.tools as tools_module
from chloe.tools import Tools


def make_tools(tmp_path, monkeypatch):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", workspace)

    tools = Tools()
    tools.confirm = lambda question: True

    return tools, workspace


def test_read_file_reports_truncation_and_reads_unicode_tail(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "long.txt"
    path.write_text("Длинная строка\n" * 900 + "Код проверки: CHLOE-4827\n", encoding="utf-8-sig")

    assert "tail_lines" in tools.read_file(path.name)
    assert tools.read_file(path.name, tail_lines=1) == "Код проверки: CHLOE-4827\n"
    assert tools.read_file(path.name, tail_lines=0).startswith("Error:")
    long_tail = tools.read_file(path.name, tail_lines=2)
    assert long_tail == "Длинная строка\nКод проверки: CHLOE-4827\n"


def test_write_file_creates_file(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)

    result = tools.write_file("notes.txt", "Hello")

    assert (workspace / "notes.txt").read_text() == "Hello"
    assert "created" in result.lower()


def test_write_file_overwrites_only_after_confirmation(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "notes.txt"
    path.write_text("Old text")

    tools.confirm = lambda question: False
    result = tools.write_file("notes.txt", "New text")

    assert path.read_text() == "Old text"
    assert "declined" in result.lower()


def test_append_file_preserves_previous_content(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "notes.txt"
    path.write_text("First line\n")

    result = tools.append_file("notes.txt", "Second line\n")

    assert path.read_text() == "First line\nSecond line\n"
    assert "appended" in result.lower()


def test_version_uses_consistent_timestamps_on_windows(monkeypatch):
    stat = {"st_dev": 1, "st_ino": 2, "st_size": 3, "st_mtime_ns": 4, "st_birthtime_ns": 5}
    path_info = SimpleNamespace(**stat, st_ctime_ns=5)
    fd_info = SimpleNamespace(**stat, st_ctime_ns=6)
    monkeypatch.setattr(tools_module, "os", SimpleNamespace(name="nt"))
    assert tools_module._version(path_info) == tools_module._version(fd_info)
    monkeypatch.setattr(tools_module, "os", SimpleNamespace(name="posix"))
    assert tools_module._version(path_info) != tools_module._version(fd_info)


@pytest.mark.parametrize("change", ["replace", "grow", "rewrite"])
def test_append_rechecks_file_between_validation_and_open(tmp_path, monkeypatch, change):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "race.txt"
    path.write_bytes(b"first")
    original = path.stat()
    real_open = os.open

    def competing_open(target, flags, *args, **kwargs):
        if target == path and flags & os.O_APPEND:
            if change == "replace":
                other = workspace / "replacement.txt"
                other.write_bytes(b"other")
                os.utime(other, ns=(original.st_atime_ns, original.st_mtime_ns))
                other.replace(path)  # Same length and mtime, different file identity.
            elif change == "rewrite":
                path.write_bytes(b"other")
                os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns - 2_000_000_000))
            else:
                with path.open("ab") as stream:
                    stream.write(b"more")
        return real_open(target, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", competing_open)
    with pytest.raises(ValueError, match="изменился"):
        tools.append_file(path.name, "unexpected")
    assert path.read_bytes() == (b"firstmore" if change == "grow" else b"other")


def test_append_checks_open_descriptor_even_if_path_is_unchanged(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    target, other = workspace / "file.txt", workspace / "other.txt"
    target.write_bytes(b"first")
    other.write_bytes(b"other")
    original = target.stat()
    os.utime(other, ns=(original.st_atime_ns, original.st_mtime_ns))
    real_open = os.open

    def switched_file(path, flags, *args, **kwargs):
        return real_open(other if path == target else path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", switched_file)
    with pytest.raises(ValueError, match="изменился"):
        tools.append_file(target.name, "unexpected")
    assert target.read_bytes() == b"first" and other.read_bytes() == b"other"


def test_append_file_does_not_create_missing_file(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)

    result = tools.append_file("missing.txt", "Hello")

    assert not (workspace / "missing.txt").exists()
    assert "does not exist" in result.lower()


def test_append_file_respects_confirmation(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    path = workspace / "notes.txt"
    path.write_text("Original")

    tools.confirm = lambda question: False
    tools.require_confirmation = True
    result = tools.append_file("notes.txt", " extra")

    assert path.read_text() == "Original"
    assert "declined" in result.lower()


@pytest.mark.parametrize("start,added,expected",[
    ("A","B","A\nB"), ("A\n","B","A\nB"), ("","B","B"), ("A","\nB","A\nB"),
])
def test_explicit_append_on_a_new_line(tmp_path,monkeypatch,start,added,expected):
    tools,workspace=make_tools(tmp_path,monkeypatch)
    path=workspace/"schedule.txt"
    path.write_text(start)
    tools.append_new_line=True
    assert tools.append_file(path.name,added).startswith("Text appended")
    assert path.read_text()==expected


def test_tail_handles_long_lines_crlf_and_incomplete_utf8_boundary(tmp_path,monkeypatch):
    tools,workspace=make_tools(tmp_path,monkeypatch)
    path=workspace/"log.txt"
    path.write_bytes(("🙂"*35000+"\r\nКод Я-19\r\n").encode("utf-8"))
    assert tools.read_file(path.name,tail_lines=1)=="Код Я-19\n"
    excerpt=tools.read_file(path.name,tail_lines=2)
    assert len(excerpt)<=8000 and excerpt.endswith("🙂\nКод Я-19\n") and "\ufffd" not in excerpt
    path.write_bytes(b"\xff\x00\x1b")
    assert tools.read_file(path.name).startswith("Error:")
    assert tools.read_file(path.name,tail_lines=1).startswith("Error:")


def test_default_data_stays_private_with_a_custom_home(tmp_path,monkeypatch):
    tools,workspace=make_tools(tmp_path,monkeypatch)
    private=workspace.parent/".chloe"
    private.mkdir()
    (private/"models.json").write_text("fixture")
    with pytest.raises(PermissionError):
        tools.read_file(str(private/"models.json"))


@pytest.mark.skipif(os.name != "nt", reason="Uses Windows file sharing flags")
def test_exclusive_handle_preserves_the_original_until_it_is_released(tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes

    tools, work = make_tools(tmp_path, monkeypatch)
    target = work / "занято.txt"
    target.write_bytes(b"original")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = create(str(target), 0x80000000, 0, None, 3, 0, None)
    assert handle != wintypes.HANDLE(-1).value
    try:
        with pytest.raises(PermissionError):
            tools.write_file(target.name, "replacement")
    finally:
        assert close(handle)
    assert target.read_bytes() == b"original"
    assert list(work.iterdir()) == [target]
    assert "overwritten" in tools.write_file(target.name, "replacement")
    assert target.read_text() == "replacement"


def test_copy_stops_if_the_source_changed_during_confirmation(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    src, dst = workspace / "from.txt", workspace / "to.txt"
    src.write_bytes(b"old")
    dst.write_bytes(b"preserve")

    def confirm(_):
        src.write_bytes(b"replaced by another writer")
        return True

    tools.confirm = confirm
    with pytest.raises(ValueError, match="изменился"):
        tools._copy_text(src, dst)
    assert dst.read_bytes() == b"preserve"
    assert src.read_bytes() == b"replaced by another writer"


@pytest.mark.parametrize("tail", [b"\x00", b"\xff", b"\xd0"])
def test_validation_covers_every_byte_of_a_copy(tmp_path, monkeypatch, tail):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    (workspace / "original.txt").write_bytes(b"*" * 70000 + tail)
    (workspace / "existing.txt").write_bytes(b"previous")
    with pytest.raises(ValueError):
        tools._copy_text("original.txt", "existing.txt")
    assert (workspace / "existing.txt").read_bytes() == b"previous"
    assert {f.name for f in workspace.iterdir()} == {"original.txt", "existing.txt"}


def test_literal_copy_cannot_target_the_input_or_an_outside_file(tmp_path, monkeypatch):
    tools, workspace = make_tools(tmp_path, monkeypatch)
    (workspace / "src.md").write_bytes(b"source")
    assert tools._copy_text("src.md", "./src.md").startswith("Error:")
    with pytest.raises(PermissionError):
        tools._copy_text("src.md", tmp_path / "outside.md")
    assert not (tmp_path / "outside.md").exists()
    assert (workspace / "src.md").read_bytes() == b"source"
