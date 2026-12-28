"""Safe yes/no parsing for user confirmations."""

import re
import unicodedata


YES = {
    "yes",
    "y",
    "да",
    "ага",
    "ок",
    "окей",
    "okay",
    "ok",
    "sure",
    "конечно",
}

NO = {
    "no",
    "n",
    "нет",
    "не",
    "отмена",
    "отказываюсь",
}


def normalize_answer(answer: str) -> str:
    """Normalize user input without interpreting keyboard-layout mistakes."""
    value = answer or ""
    try:  # a terminal with a wrong locale hands over raw bytes as lone surrogates: restore real text
        value = value.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    except UnicodeEncodeError:
        value = value.encode("utf-8", "replace").decode("utf-8")
    value = unicodedata.normalize("NFKC", value)
    value = value.lower().strip()
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def is_yes(answer: str) -> bool:
    """Return True only for an explicit affirmative answer."""
    return normalize_answer(answer) in YES


def is_no(answer: str) -> bool:
    """Return True only for an explicit negative answer."""
    return normalize_answer(answer) in NO