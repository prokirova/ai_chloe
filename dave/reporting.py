"""Authoritative reporting of file operations.

The model's own words about "what I did" are not trusted. After write_file / append_file
the user is told what the TOOL reported, and the model's text may not contradict it.
"""
import re

FILE_TOOLS = {"write_file", "append_file"}

# Exact prefixes produced by dave.tools (a test keeps these in sync with the real tools).
_SUCCESS = (
    ("File created: ", "created"),
    ("File overwritten: ", "overwritten"),
    ("Text appended to: ", "appended"),
)

# Words that make the model's text sound like "it worked".
SUCCESS_CLAIM = re.compile(
    r"создан|создал|записан|записал|сохран|обновл|дописан|добавлен|перезапис|успешно|готово|"
    r"created|saved|written|wrote|appended|updated|overwr|success|done",
    re.I,
)


def classify(result: str):
    """Turn a tool's result string into (status, detail). Anything unrecognised counts as an error."""
    r = (result or "").strip()
    for prefix, status in _SUCCESS:
        if r.startswith(prefix):
            return status, r[len(prefix):].strip()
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
    if failed and (not text or SUCCESS_CLAIM.search(text)):
        return report  # the model may claim success after a refusal or error: drop its text
    return f"{report}\n\n{text}" if text else report
