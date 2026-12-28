"""Authoritative reporting of file operations.

The model's own words about "what I did" are not trusted. After write_file / append_file
the user is told what the TOOL reported, and the model's text may not contradict it.
"""
import re

FILE_TOOLS = {"write_file", "append_file", "write_table", "write_cell", "set_formula", "fill_formula"}

# Exact prefixes produced by chloe.tools (a test keeps these in sync with the real tools).
_SUCCESS = (
    ("File created: ", "created"),
    ("File overwritten: ", "overwritten"),
    ("Text appended to: ", "appended"),
    ("Table created: ", "table"),
    ("Cell updated successfully.", "cell"),
    ("Formula saved.", "formula"),
    ("Formula filled successfully.", "formula"),
)

# Words that make the model's text sound like "it worked".
SUCCESS_CLAIM = re.compile(
    r"создан|создал|записан|записал|сохран|обновл|изменил|изменен|изменён|дописан|добавлен|перезапис|успешно|готово|"
    r"created|saved|written|wrote|appended|updated|overwr|success|done",
    re.I,
)


def unreadable_file(path: str, result: str) -> str | None:
    """Explain a deterministic format failure without asking the model to retry the same file."""
    if result.startswith("Error: BadZipFile:") and path.lower().endswith(".xlsx"):
        return f"Не удалось открыть «{path}». Проверьте формат XLSX или восстановите книгу из копии."
    if result.startswith(("Error: UnicodeDecodeError:", "Error: файл не удалось прочитать в UTF-8")):
        return f"Не удалось прочитать «{path}» в UTF-8. Уточните кодировку или сохраните копию в UTF-8."
    if result.startswith("Error: файл содержит бинарные данные"):
        return f"«{path}» содержит бинарные данные. Для чтения нужен исходный формат файла."
    return None


def _file_line(result: str) -> str:
    """The path from a multi-line tool result that has a 'File: <path>' line."""
    for line in result.splitlines():
        if line.startswith("File: "):
            return line[6:].strip()
    return ""


def classify(result: str):
    """Turn a tool's result string into (status, detail). Anything unrecognised counts as an error."""
    r = (result or "").strip()
    for prefix, status in _SUCCESS:
        if r.startswith(prefix):
            if status in ("cell", "formula"):
                return status, _file_line(r)
            return status, r[len(prefix):].strip().splitlines()[0]
    if r.startswith("User declined"):
        return "declined", r.split("changed:", 1)[1].strip() if "changed:" in r else ""
    return "error", r[7:].strip() if r.startswith("Error:") else r


def format_line(status: str, detail: str) -> str:
    if status == "created":
        return f"✅ Файл создан: {detail}"
    if status == "overwritten":
        return f"✅ Файл перезаписан: {detail}"
    if status == "appended":
        return f"✅ Текст добавлен в файл: {detail}"
    if status == "table":
        return f"✅ Таблица записана: {detail}"
    if status == "cell":
        return f"✅ Ячейка обновлена: {detail}"
    if status == "formula":
        return f"✅ Формулы записаны: {detail}"
    if status == "declined":
        return "⛔ Запись отменена, файл не изменён" + (f": {detail}" if detail else "")
    return f"❌ Не удалось записать: {detail}"


def compose(reply: str, ops) -> str:
    """Final answer = what the tools really did, then the model's text (unless it contradicts)."""
    if not ops:
        return reply
    report = "\n".join(format_line(s, d) for s, d in ops[-5:])
    text = (reply or "").strip()
    failed = any(s in ("declined", "error") for s, _ in ops)
    if not failed and re.fullmatch(
        r"(?i)(?:я\s+)?(?:сохранил|записал|добавил|создал|обновил|изменил|проверил)а?[.!]?", text
    ):
        return report
    if failed and (not text or SUCCESS_CLAIM.search(text)):
        return report  # the model may claim success after a refusal or error: drop its text
    return f"{report}\n\n{text}" if text else report


_SAVE = re.compile(
    r"(?<!не )(?<!not )\b(?:сохрани\w*|запиши\w*|записать|создай\w*|save|create|write|store)\b[^.\n]{0,80}?"
    r"([\w\-./~]+\.(?:md|txt|json|csv|xlsx|py|html|yaml|yml|log))(?![\w])",
    re.I,
)


def requested_files(text: str):
    """File names the user explicitly asked to save/create, e.g. 'Сохрани результат в event_loop.md'."""
    names = []
    for m in _SAVE.finditer(text or ""):
        name = m.group(1).replace("\\", "/").rsplit("/", 1)[-1]
        if name and name not in names:
            names.append(name)
    return names


def attempted(name: str, ops) -> bool:
    """Did a write_file/append_file call for this file happen (even if the user declined)?"""
    return any(name.casefold() == (detail or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()
               for _status, detail in ops)
