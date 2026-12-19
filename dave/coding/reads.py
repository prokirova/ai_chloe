"""Track evidence still visible to the model during a single coding task."""

import re

from .workspace import decode, fingerprint


FOLLOW_UP = re.compile(
    r"(?i)\b(?:продолж\w*|предыдущ\w*|прошл(?:ый|ого|ом|ую|ой)|по этому плану|"
    r"сделай это|объясни подробнее|теперь реализуй|continue|previous|follow[- ]up|that plan)\b"
)
IGNORE_HISTORY = re.compile(
    r"(?i)\b(?:не используй|не учитывай|игнорируй|без|ignore|do not use|without)\s+"
    r"(?:(?:the|мои|наши|свои)\s+)?(?:предыдущ|истори|прошл|previous|history)"
)
SINGLE_READ = re.compile(
    r"(?i)\bread_code\b.{0,50}?\b(?:(?:ровно |только )?(?:один|1) раз|(?:exactly )?once)\b"
)
READ_TARGET = re.compile(
    r"(?i)\bread_code\b[^\n]{0,80}?\b(?:для|for)\s+[`\"]?([\w./-]+)[`\"]?[, ]+"
    r"(?:(?:со?\s+)?строк(?:и)?|lines?)\s+(\d+)\s*(?:по|до|to|through|[-–])\s*(\d+)\b"
)
TOOL_MARKUP = re.compile(r"(?is)^\s*(?:```(?:xml)?\s*)?<\s*(?:tool_call\b|function\s*=)")


def needs_history(goal):
    return FOLLOW_UP.search(goal) and not IGNORE_HISTORY.search(goal)


class ReadProgress:
    def __init__(self):
        self.sources = {}
        self.visible = {}
        self.stalls = 0
        self.results = set()

    def other_result(self, name, content):
        # Alternating searches and reads can repeat the same evidence even
        # when every query string is different.
        if name in {"search_code", "find_symbol", "list_files", "git_info"}:
            key = (name, fingerprint(content.encode()))
            if key in self.results:
                self.stalls += 1
                return
            self.results.add(key)
        else:
            self.results.clear()
        self.stalls = 0

    def observe(self, fitted):
        # Rebuild from the actual prompt. Compaction can drop a result or cut
        # out its middle, so the requested range alone is not evidence.
        self.visible.clear()
        for message in fitted:
            if message.get("role") != "tool" or message.get("name") != "read_code":
                continue
            source = self.sources.get(message["tool_call_id"])
            if source:
                self.visible.setdefault(source, set()).update(message["content"].splitlines())

    def duplicate(self, workspace, args):
        path = args.get("path")
        start = args.get("start", 1)
        end = args.get("end")
        if (
            not isinstance(path, str) or type(start) is not int or start < 1
            or ("end" in args and (type(end) is not int or end < start))
            or args.keys() - {"path", "start", "end"}
        ):
            return False  # Let the normal validator report malformed arguments.
        if not any(name == path for name, _ in self.visible):
            return False
        data = workspace.raw(path)
        visible = self.visible.get((path, fingerprint(data)))
        if not visible:
            return False
        stop = min(end if end is not None else start + 159, start + 399)
        lines = decode(data).splitlines()[start - 1:stop]
        return bool(lines) and all(f"{i}: {line}" in visible for i, line in enumerate(lines, start))

    def record(self, call_id, path, digest, content):
        source = (path, digest)
        self.sources[call_id] = source
        visible = self.visible.setdefault(source, set())
        lines = {line for line in content.splitlines() if re.match(r"^\d+: ", line)}
        fresh = len(lines - visible)
        # Catch sliding windows with almost no new evidence, but allow small
        # targeted reads and disjoint ranges.
        stalled = not lines or fresh * 10 < len(lines)
        self.stalls = self.stalls + 1 if stalled else 0
        visible.update(lines)
