"""Console output and opt-in approvals for local and connected clients."""

import re

from .answers import is_yes


def safe_print(value):
    print(re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "�", str(value)), flush=True)


def confirm(question):
    safe_print(question)
    try:
        return is_yes(input("Разрешить? [y/N] "))
    except EOFError:
        return False
