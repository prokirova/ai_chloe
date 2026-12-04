
from pathlib import Path

import pytest

from dave.answers import is_yes, is_no
from dave.attachments import safe_attachment_path


@pytest.mark.parametrize(
    "answer",
    ["да", "yes", "y", "ок", "ага", "конечно"],
)
def test_explicit_yes(answer):
    assert is_yes(answer)


@pytest.mark.parametrize(
    "answer",
    ["н", "у", "нет", "no", "n", "", "maybe"],
)
def test_ambiguous_or_negative_answer_is_not_yes(answer):
    assert not is_yes(answer)


@pytest.mark.parametrize("answer", ["нет", "no", "n", "отмена"])
def test_explicit_no(answer):
    assert is_no(answer)


def test_attachment_stays_inside_inbox(tmp_path):
    inbox = tmp_path / "inbox"

    result = safe_attachment_path("../../outside.txt", inbox)

    assert result.parent == inbox.resolve()
    assert result.name.endswith(".txt")


def test_attachment_does_not_overwrite(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    first = safe_attachment_path("notes.txt", inbox)
    second = safe_attachment_path("notes.txt", inbox)

    assert first != second


def test_windows_path_is_sanitized(tmp_path):
    inbox = tmp_path / "inbox"

    result = safe_attachment_path(
        r"..\..\secret\document.txt",
        inbox,
    )

    assert result.parent == inbox.resolve()
    assert result.suffix == ".txt"


def test_hidden_attachment_name_is_not_hidden(tmp_path):
    result = safe_attachment_path(".bashrc", tmp_path / "inbox")

    assert not result.name.startswith(".")


def test_yes_survives_broken_terminal_encoding():
    # "да" delivered as raw UTF-8 bytes wrapped in surrogates, as a mis-set locale does
    assert is_yes("да".encode("utf-8").decode("utf-8", "surrogateescape"))
    assert is_yes("y\udcd1")  # stray byte after a plain "y"
