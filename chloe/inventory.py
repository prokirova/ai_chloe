"""Workspace inventory built from file metadata, independent of model guesses."""

import json
import re
from dataclasses import dataclass

from . import execution, tools

TEST_FILE = re.compile(
    r"(?i)\bтестов\w*\s+(?:файл|документ|таблиц|книг|отч[её]т|xlsx|csv|excel)\w*\b"
    r"|\btest\s+(?:files?|workbooks?|tables?|documents?)\b"
)
_COMMAND = re.compile(
    r"(?i)^(?:пожалуйста[, ]+|please )?(?:найди|собери|создай|составь|подготовь|сделай|сохрани|"
    r"find|collect|create|list|save|make)\b"
)
_WORKSPACE = re.compile(r"(?i)рабоч\w+ (?:папк|каталог|директор)\w*|\bworkspace\b")
_OWN = re.compile(r"(?i)создан\w* (?:ранее )?(?:тобой|хлоей|chloe)|ты создал[аи]?|created by (?:you|chloe)")
_SAVE = re.compile(
    r"(?i)\b(?:сохрани|запиши|создай|save|write|create)\s+"
    r"(?:(?:е[её]|его|таблицу|отч[её]т|список|файл|в|как|под именем|it|as|to|in)\s+)*"
    r"[«\"']?([\w-][\w.-]*\.(?:xlsx|csv))[»\"']?(?=$|[\s.,!])"
)
COLUMNS = ["Название файла", "Тип", "Назначение", "Дата создания", "Авторство"]


@dataclass(frozen=True)
class Request:
    path: str
    own: bool
    testing: bool


def parse(text):
    """Recognize a single explicit save in the workspace, never a quoted command or a negative request."""
    if not (
        _COMMAND.match(text.strip()) and _WORKSPACE.search(text) and re.search(r"(?i)файл|\bfiles?\b", text)
    ):
        return None
    if not re.search(r"(?i)таблиц|реестр|инвентар|список|inventory|table", text):
        return None
    plain = re.sub(r"(?i)ничего не удаляй[.!]?", "", text).strip()
    if re.search(
        r"(?i)\b(?:не|нет|без|если|потом|затем|кроме|или|отправь|удали|don't|not|never|if|then|except|send|delete)\b|[?/\n\\]",
        plain,
    ):
        return None
    saves = _SAVE.findall(plain)
    if len(saves) != 1 or len(re.findall(r"(?i)\.(?:csv|xlsx)\b", plain)) != 1:
        return None
    return Request(saves[0], bool(_OWN.search(plain)), bool(TEST_FILE.search(plain.replace(saves[0], ""))))


def collect(handler, request):
    root = tools._safe_path(".")
    destination = tools._safe_path(request.path)
    if destination != root / request.path:
        raise ValueError("Выберите имя таблицы в рабочей папке без ссылок.")
    rows = []
    unknown = 0
    for path in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
        execution.check()
        if (
            path == destination
            or path.name.startswith((".", "~$"))
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        try:
            info = json.loads(handler.file_info(str(path)))
        except (PermissionError, FileNotFoundError):
            continue
        if (request.own and not info["creator"]) or (request.testing and not info["test_request"]):
            unknown += 1
            continue
        name = info["name"]
        # Filenames are data, including names starting with spreadsheet operators.
        if name.lstrip().startswith(("=", "+", "-", "@")):
            name = "'" + name
        purpose = "Тестовый файл" if info["test_request"] else "Не установлено"
        rows.append(
            [
                name,
                path.suffix[1:].upper() or "Без расширения",
                purpose,
                info["created"][:10] if info["created"] else "Неизвестна",
                "Chloe в этой сессии" if info["creator"] else "Не подтверждено",
            ]
        )
        if len(rows) > 10000:
            raise ValueError("В папке больше 10 000 файлов. Разделите список на части.")
    return rows, unknown
