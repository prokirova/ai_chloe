"""Strict contextual patches. Parsing and validation finish before any file is touched."""

import difflib
import re
from dataclasses import dataclass

from .workspace import decode, encode


@dataclass(frozen=True)
class Change:
    path: str
    before: bytes | None
    after: bytes | None
    mode: int | None = None

    def diff(self):
        old = decode(self.before or b"").splitlines(keepends=True)
        new = decode(self.after or b"").splitlines(keepends=True)
        source = "a/" + self.path if self.before is not None else "/dev/null"
        target = "b/" + self.path if self.after is not None else "/dev/null"
        if not old and not new and (self.before is None) != (self.after is None):
            return f"--- {source}\n+++ {target}\n@@ -0,0 +0,0 @@\n"
        lines = difflib.unified_diff(
            old,
            new,
            fromfile=source,
            tofile=target,
        )
        return (
            "".join(
                line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines
            )
            or f"{self.path} (пустой файл или изменение формата)\n"
        )


def replacement(workspace, path, old, new):
    if not isinstance(old, str) or not isinstance(new, str):
        raise ValueError("old и new должны быть строками.")
    data = workspace.raw(path, missing=True)
    if data is None:
        if old:
            raise ValueError(f"Нет исходного файла {path}.")
        return Change(path, None, encode(new))
    text = decode(data)
    old = old.replace("\r\n", "\n")
    if not old and text:
        raise ValueError("Файл уже существует. Укажите точный исходный фрагмент old.")
    if text.count(old) != 1:
        raise ValueError(
            f"В {path} нужно одно точное совпадение old. Найдено {text.count(old)}. Перечитайте файл."
        )
    result = encode(text.replace(old, new, 1), data)
    if result == data:
        raise ValueError("Файл уже содержит такой текст.")
    return Change(path, data, result)


HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*")


def parse_patch(workspace, patch):
    if not isinstance(patch, str) or len(patch) > 2_000_000:
        raise ValueError("Нужен unified diff до 2 МБ.")
    lines = patch.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    index = 0

    def take(prefix):
        nonlocal index
        if index >= len(lines) or not lines[index].startswith(prefix):
            raise ValueError(f"Строка {index + 1} — ожидалось {prefix!r}.")
        value = lines[index][len(prefix) :]
        index += 1
        return value

    def header(prefix, side):
        value = take(prefix).split("\t")[0]
        if value == "/dev/null":
            return None
        return value.removeprefix(side + "/")

    changes = []
    while index < len(lines):
        if lines[index].startswith("diff --git "):
            index += 1
            while index < len(lines) and lines[index].startswith(
                ("index ", "new file mode ", "deleted file mode ")
            ):
                index += 1
        source = header("--- ", "a")
        target = header("+++ ", "b")
        name = source or target
        if not name or (source and target and source != target):
            raise ValueError("Нельзя переименовать файл через заголовок патча.")
        data = workspace.raw(name, missing=True)
        if (source is None) != (data is None):
            raise ValueError(f"Исходное состояние {name} не совпало с патчем.")
        original = decode(data or b"").splitlines(keepends=True)
        output = []
        cursor = 0
        hunks = 0
        while index < len(lines) and lines[index].startswith("@@"):
            match = HUNK.fullmatch(take(""))
            if not match:
                raise ValueError("Неверный заголовок @@.")
            a, b, c, d = match.groups()
            minus, plus = int(b or 1), int(d or 1)
            pos = int(a) - bool(minus)
            if not cursor <= pos <= len(original):
                raise ValueError("Смещение или порядок фрагментов не совпадает.")
            output.extend(original[cursor:pos])
            cursor = pos
            if len(output) != int(c) - bool(plus):
                raise ValueError("Неверное смещение результата.")
            hunks += 1
            while minus or plus:
                line = take("")
                if not line or line[0] not in " +-":
                    raise ValueError("Строка патча должна начинаться с пробела, + или -.")
                piece = line[1:] + "\n"
                if index < len(lines) and lines[index] == "\\ No newline at end of file":
                    piece = piece[:-1]
                    index += 1
                if line[0] != "+":
                    if minus <= 0 or cursor >= len(original) or original[cursor] != piece:
                        raise ValueError(f"Контекст не совпал — {name}, строка {cursor + 1}.")
                    minus -= 1
                    cursor += 1
                if line[0] != "-":
                    if plus <= 0:
                        raise ValueError("Лишняя строка результата.")
                    plus -= 1
                    output.append(piece)
        if not hunks:
            raise ValueError("В патче нет фрагментов @@.")
        output.extend(original[cursor:])
        if target is None and output:
            raise ValueError("Удаление требует полного исходного текста.")
        result = None if target is None else encode("".join(output), data or b"")
        if result == data:
            raise ValueError("Нет изменений.")
        changes.append(Change(name, data, result))
    if not changes:
        raise ValueError("Пустой патч.")
    return changes
