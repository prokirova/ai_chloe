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


def claim_text(text, messages):
    """Exclude verified code excerpts, never blanket-ignore fenced model output."""
    evidence = set()
    for message in messages:
        if message["role"] != "tool" or message.get("name") not in {"read_code", "search_code"}:
            continue
        for line in message["content"].splitlines():
            match = re.match(r"^(?:[^:]+:)?\d+:\s*(.+)$", line)
            if match:
                evidence.add(match[1].strip())
    if not evidence:
        return text
    source = "\n".join(evidence)

    def quoted(match):
        snippet = match[1].strip()
        return " " if snippet and snippet in source else match[0]

    result = []
    for line in text.splitlines():
        exact = re.sub(r"^\s*(?:>\s*)?(?:\d+:\s*)?", "", line).strip()
        if exact in evidence and re.search(r"[()=,;:.{}\[\]]", exact):
            continue
        result.append(re.sub(r"`([^`\n]+)`", quoted, line))
    return "\n".join(result)


class ReadProgress:
    def __init__(self):
        self.sources = {}
        self.visible = {}
        self.stalls = 0
        self.results = set()
        self.searches = {}

    @staticmethod
    def search_key(workspace, args):
        """Avoid reusing results after edits, newly created files or scope changes."""
        if not isinstance(args, dict) or args.keys() - {"query", "folder"}:
            return None
        query, folder = args.get("query"), args.get("folder", "")
        if not isinstance(query, str) or not query or not isinstance(folder, str):
            return None
        versions = []
        try:
            for name in workspace.files(folder):
                info = (workspace.root / name).lstat()
                versions.append((name, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        except (OSError, ValueError):
            return None  # Let the real tool report path and access errors.
        return (
            query.lower() if query.isascii() else query,
            folder or ".",
            fingerprint(repr(versions).encode()),
        )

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
            self.searches.clear()
        self.stalls = 0

    def observe(self, fitted):
        # Rebuild from the actual prompt. Compaction can drop a result or cut
        # out its middle, so the requested range alone is not evidence.
        self.visible.clear()
        visible_searches = set()
        for message in fitted:
            if message.get("role") == "tool" and message.get("name") == "search_code":
                visible_searches.add((message["tool_call_id"], message["content"]))
            if message.get("role") != "tool" or message.get("name") != "read_code":
                continue
            source = self.sources.get(message["tool_call_id"])
            if source:
                self.visible.setdefault(source, set()).update(message["content"].splitlines())
        self.searches = {k: v for k, v in self.searches.items() if v in visible_searches}

    def duplicate(self, workspace, args):
        path = args.get("path")
        start = args.get("start", 1)
        end = args.get("end")
        if (
            not isinstance(path, str)
            or type(start) is not int
            or start < 1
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
        lines = decode(data).splitlines()[start - 1 : stop]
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
