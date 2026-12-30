"""Validate claims against retrieved material rather than search previews."""
import json
import re
import unicodedata

# Tools whose output counts as evidence in source-only mode.
EVIDENCE_TOOLS = ("browser_open", "browser_text", "browser_click", "fetch_url", "web_search", "read_file")

SOURCE_MARKERS = (
    "только извлеченный текст",
    "только текст страницы",
    "только официальную документацию",
    "только из документации",
    "не отвечай из памяти",
    "не отвечать из памяти",
    "не используй знания из памяти",
    "запрещено отвечать из памяти",
    "если текст статьи не получен",
    "если текст не получен",
    "не используй собственные знания",
    "do not use your own knowledge",
    "use only retrieved text",
)

SOURCE_PATTERNS = [re.compile(p) for p in (
    r"только\s+(этот|эту|эта|данн\w+)\s+(страниц\w*|сайт\w*|источник\w*|документ\w*|файл\w*)",
    r"только\s+(информаци\w+|данн\w+|текст)\s+(с|из|со)\s+(эт\w+\s+)?(страниц\w*|сайт\w*|источник\w*|документаци\w*|файл\w*)",
    r"только\s+(полученн\w+|найденн\w+)\s+(текст|информаци\w+|данн\w+)",
    r"(не\s+(отвечай|отвечать|используй|использовать)|без)\s+(свои\w*|собственн\w+)\s+знани\w+",
    r"не\s+(отвечай|отвечать)\s+по\s+памяти",
    r"use\s+only\s+(this|the)\s+(page|source|text|document|file)",
    r"(do\s+not|don'?t)\s+(answer|respond)\s+from\s+(memory|your\s+knowledge)",
    r"only\s+(from\s+)?(the\s+)?retrieved\s+(text|information|content)",
)]

_BAD_START = ("error", "unknown tool", "search failed", "page extraction error", "user declined")
_BAD_ANYWHERE = ("could not read page content", "article text was not extracted")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").replace("ё", "е")
    return re.sub(r"\s+", " ", s).casefold().strip(" .,;:!?…-\u2013\u2014\"'«»“”")


def is_source_only(text: str) -> bool:
    t = (text or "").casefold().replace("ё", "е")
    return any(m in t for m in SOURCE_MARKERS) or any(p.search(t) for p in SOURCE_PATTERNS)


def usable_evidence(evidence, min_chars: int = 300):
    """Keep only tool outputs that look like real retrieved text (not errors, not stubs)."""
    good = []
    for e in evidence:
        e = (e or "").strip()
        low = e.lower()
        if len(e) < min_chars or low.startswith(_BAD_START) or any(b in low[:800] for b in _BAD_ANYWHERE):
            continue
        good.append(e)
    return good


def opened_pages(events):
    """Keep provenance through retries and resume. Links, previews and failures are not page text."""
    pages = {}
    for event in events:
        if event["name"] != "fetch_url" or not event["ok"]:
            continue
        url = json.loads(event["arguments"]).get("url")
        if not url:
            continue
        text = event["result"].removeprefix(f"Source URL: {url}\n").split("LINKS ON THIS PAGE", 1)[0].strip()
        if usable_evidence([text], min_chars=1):
            pages[url] = text
    return pages


def unsupported_numbers(answer, source):
    """Compare numeric claims after the caller has checked dates, clocks and links."""
    def values(text):
        text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
        text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)", "", text)
        return {value.replace(",", ".") for value in re.findall(r"(?<!\w)[−-]?\d+(?:[.,]\d+)?%?(?!\w)", text)}

    return values(answer) - values(source)


_QUOTE = re.compile(r"«([^»]+)»|“([^”]+)”|\"([^\"\n]+)\"")


def unverified_quotes(answer: str, evidence, min_len: int = 15):
    """Quoted spans in `answer` (long enough to be claims) that do not appear in the retrieved text."""
    haystack = _norm(" ".join(evidence))
    missing = []
    for m in _QUOTE.finditer(answer or ""):
        quote = next(g for g in m.groups() if g)
        if len(quote.strip()) >= min_len and _norm(quote) not in haystack:
            missing.append(quote.strip())
    return missing


# ---------------------------------------------------------------- definitions

_TERM = [
    re.compile(r"определени[еяюи]\s+(?:термина\s+|понятия\s+|слова\s+)?([^.\n?!;,:]{2,60})", re.I),
    re.compile(r"definition\s+of\s+(?:the\s+|an?\s+)?([^.\n?!;,:]{2,60})", re.I),
]


def definition_term(request: str):
    """'Найди определение event loop.' -> 'event loop'.  None if the request is not about a definition."""
    for pattern in _TERM:
        m = pattern.search(request or "")
        if m:
            term = m.group(1).strip().strip("\"'«»“”`").strip()
            return term or None
    return None


def is_definition(quote: str, term: str) -> bool:
    """A definition says what the term IS ('The event loop is ...'); merely mentioning it in a list does not."""
    words = [re.escape(w) for w in term.split()]
    if not words:
        return False
    words[-1] += r"s?"
    t = r"\s+".join(words)
    return bool(re.search(
        rf"\b{t}\s+(is|are|means|refers\s+to|represents|denotes)\b|\b{t}\s*[—–:-]\s+\w|\b{t}\s*[—–-]\s*это\b",
        quote, re.I,
    ))


NOT_FOUND = re.compile(
    r"не\s+найден|не\s+подтвержден|не\s+удалось\s+найти|отсутствует\s+в|"
    r"not\s+found|not\s+verified|no\s+definition|does\s+not\s+(contain|define)",
    re.I,
)


def _quotes(text: str, min_len: int = 15):
    return [next(g for g in m.groups() if g).strip() for m in _QUOTE.finditer(text or "")
            if len(next(g for g in m.groups() if g).strip()) >= min_len]


def grounding_problems(content: str, evidence, term=None):
    """Why this text may not be written/shown in source-only mode ([] = fine)."""
    problems = []
    bad = unverified_quotes(content, evidence)
    if bad:
        problems.append("these quotations are NOT in the retrieved text: " + "; ".join(f"'{b}'" for b in bad))
    if term and not NOT_FOUND.search(content or ""):
        verbatim = [q for q in _quotes(content) if q not in bad]
        if not any(is_definition(q, term) for q in verbatim):
            problems.append(
                f"no quotation actually DEFINES '{term}' (a definition says what it is, e.g. 'The {term} is ...'; "
                "a sentence that only mentions it is not a definition)"
            )
    return problems


_LINK_LINE = re.compile(r"^- (.+?) -> (https?://\S+)$", re.M)


def suggest_links(evidence, term: str, limit: int = 3):
    """URLs from fetch_url's 'LINKS ON THIS PAGE' whose label or address mentions the term."""
    key = re.sub(r"\W", "", (term or "").lower())
    found = []
    for text in evidence:
        for label, url in _LINK_LINE.findall(text):
            if key and key in re.sub(r"\W", "", (label + url).lower()):
                base = url.split("#")[0]
                if base not in found:
                    found.append(base)
    return found[:limit]


def written_text(args: dict):
    """The text a write_file/append_file call is about to write (models use various argument names)."""
    for key in ("content", "text", "contents", "data", "body"):
        if isinstance(args.get(key), str):
            return args[key]
    return None
