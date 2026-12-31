"""Tools the agent can call. Anything risky asks for confirmation first."""
import datetime as dt
from contextvars import ContextVar
from contextlib import contextmanager
import json
import logging
import sqlite3
import os
import re
import shutil
import stat
import tempfile
import threading
import unicodedata
from itertools import zip_longest
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from . import execution, memory
from .system import SystemTools, desktop_path as desktop_path
from .config import local_now, BLOCKED, HOME, MAX_TOOL_CHARS, WEB_BLOCKED_DOMAINS, WORKDIR

RISKY_CLICK = re.compile(
    r"\b(buy|order|pay|purchase|checkout|submit|send|confirm|book|reserve|delete|apply)\b"
    r"|\b(?:купить|оплатить|отправить|подтвердить|удалить|оформить)\b",
    re.I,
)


def _ssl_context():
    """TLS context that trusts what the OS (and the browser) trusts.

    Plain Python often fails on sites like cbr.ru with CERTIFICATE_VERIFY_FAILED ('unable to get local issuer
    certificate'): the server omits an intermediate certificate, browsers fetch it, Python does not.
    The `truststore` package uses the operating system's verifier (pip install truststore).
    Verification is never switched off."""
    import ssl
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return ssl.create_default_context()


def _decode(body: bytes, header_charset=None) -> str:
    """Text of a downloaded page: HTTP header charset, else the XML declaration / <meta charset>, else UTF-8."""
    charset = header_charset
    if not charset:
        m = re.search(rb"""(?:<\?xml[^>]*encoding|<meta[^>]*charset)\s*=?\s*["']?([\w-]+)""", body[:2000], re.I)
        charset = m.group(1).decode("ascii", "ignore") if m else "utf-8"
    try:
        return body.decode(charset, "replace")
    except LookupError:
        return body.decode("utf-8", "replace")


def _ascii_domain(domain):
    return domain.strip(".").encode("idna").decode("ascii").lower()


_BLOCKED_WEB_HOSTS = tuple(_ascii_domain(domain) for domain in WEB_BLOCKED_DOMAINS)


def _web_url_blocked(url):
    try:
        host = _ascii_domain(urlsplit(url).hostname or "")
    except (ValueError, UnicodeError):
        return True
    return any(host == domain or host.endswith("." + domain) for domain in _BLOCKED_WEB_HOSTS)


def _http_get(url: str, timeout: int = 15, limit: int = 1_500_000):
    """Download a URL. Returns (final_url, content_type_charset, raw_bytes)."""
    import urllib.request

    class AllowedRedirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if _web_url_blocked(newurl):
                raise PermissionError("Website blocked by the domain filter.")
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    if _web_url_blocked(url):
        raise PermissionError("Website blocked by the domain filter.")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh) ChloeLocal"})
    opener = urllib.request.build_opener(AllowedRedirects(), urllib.request.HTTPSHandler(context=_ssl_context()))
    with opener.open(req, timeout=timeout) as r:
        return r.geturl(), r.headers.get_content_charset(), r.read(limit)


_BLOCK_END = r"</(?:p|div|li|ul|ol|section|table|h\d|blockquote|pre|dd|dt|caption|article|main)\s*>"


def _table_row(match):
    cells = re.findall(r"(?is)<t[dh]\b[^>]*>(.*?)</t[dh]\s*>", match.group(1))
    values = [" ".join(re.sub(r"(?s)<[^>]+>", " ", cell).split()) for cell in cells]
    return "\n" + " | ".join(values) + "\n"


def _structured_dates(raw_html):
    for script in re.findall(
        r"""(?is)<script\b[^>]*\btype\s*=\s*["']application/ld\+json["'][^>]*>(.*?)</script>""", raw_html
    ):
        try:
            data = json.loads(script)
        except ValueError:
            continue
        nodes = data if isinstance(data, list) else [data]
        if isinstance(data, dict) and isinstance(data.get("@graph"), list):
            nodes += data["@graph"]
        for record in nodes:
            if not isinstance(record, dict):
                continue
            name, start = record.get("name"), record.get("startDate")
            if isinstance(name, str) and isinstance(start, str) and re.match(r"\d{4}-\d{2}-\d{2}", start):
                if str(record.get("eventStatus", "")).split("/")[-1] not in {"EventCancelled", "EventPostponed"}:
                    yield " ".join(name[:180].split()), start[:40]


def _page_text(raw_html: str, limit: int = 6500) -> str:
    """Readable text of a web page: the content, with tables kept as 'a | b | c' rows and menus/footers dropped.

    Plain tag stripping puts a site's whole navigation first, and the 6500-character limit then cuts off the data.
    """
    import html as _html
    structured = []
    events = set(_structured_dates(raw_html))
    if events:
        # Associate visible clocks backed by Unix timestamps with date-only JSON-LD.
        # Discard placeholders and ambiguous dates instead of guessing a time zone.
        now = local_now()
        clocks = {}
        for stamp, clock in re.findall(
            r"""data-(?:[\w-]*-)?(?:time|timestamp|date|start|kickoff)=["'](\d{13})["'][^>]*>\s*([012]\d:[0-5]\d)\s*<""", raw_html, re.I
        ):
            instant = dt.datetime.fromtimestamp(int(stamp) / 1000, dt.timezone.utc)
            h, m = map(int, clock.split(":"))
            offset = h * 60 + m - instant.hour * 60 - instant.minute
            if h < 24 and -720 <= offset <= 840 and offset % 15 == 0:
                clocks.setdefault(instant.date().isoformat(), set()).add(instant)
        from collections import Counter
        counts = Counter(start[:10] for _, start in events)
        today = now.date().isoformat()
        for name, start in sorted(events, key=lambda item: (item[1][:10] < today, item[1], item[0])):
            line = f"{name} | startDate: {start}"
            options = clocks.get(start, set())
            if len(options) == 1 and counts[start] == 1:
                local = next(iter(options)).astimezone(now.tzinfo)
                line += f" | {local:%Y-%m-%d %H:%M} {now.tzinfo}"
            structured.append(line)
    h = re.sub(r"(?is)<(script|style|noscript|svg|iframe|template)\b.*?</\1>|<!--.*?-->", " ", raw_html)
    # Rich pages embed markup in quoted attributes. Leave only the visible content.
    h = re.sub(r"""(?is)<([a-z][\w:-]*)\s+(?:[^>'"]|"[^"]*"|'[^']*')*>""",
               lambda m: m[0] if m[1].lower() == "time" else f"<{m[1]}>", h)
    if "<html" not in h[:3000].lower() and "<body" not in h[:3000].lower():
        return re.sub(r"\s+", " ", _html.unescape(re.sub(r"(?s)<[^>]+>", " ", h))).strip()  # XML and other non-pages
    m = re.search(r"(?is)<(main|article)\b[^>]*>(.*)</\1>", h)
    if m and len(re.sub(r"<[^>]+>", "", m.group(2))) > 500:
        h = re.sub(r"(?is)<(nav|aside|form)\b.*?</\1>", " ", m.group(2))
    else:
        h = re.sub(r"(?is)<(nav|header|footer|aside|form)\b.*?</\1>", " ", h)
    h = re.sub(
        r"""(?is)<time\b[^>]*\bdatetime\s*=\s*["']([^"']+)["'][^>]*>(.*?)</time>""",
        r"\2 (\1)", h,
    )
    # Highlighted source is split across spans. Keep a whole block out of menu filtering,
    # whitespace normalization and line deduplication. Decode escaped markup exactly once.
    blocks = {}

    def preformatted(match):
        source = re.sub(r"(?i)<br\s*/?>", "\n", match[1])
        source = _html.unescape(re.sub(r"(?s)<[^>]+>", "", source)).strip("\r\n")
        key = f"\x00pre{len(blocks)}\x00"
        blocks[key] = source
        return "\n" + key + "\n"

    h = re.sub(r"(?is)<pre\b[^>]*>(.*?)</pre\s*>", preformatted, h.replace("\x00", ""))
    h = re.sub(r"(?is)<h([1-6])\b[^>]*>(.*?)</h\1>",
               lambda x: "\n## " + re.sub(r"<[^>]+>", " ", x.group(2)) + "\n", h)
    h = re.sub(r"(?is)<tr\b[^>]*>(.*?)</tr\s*>", _table_row, h)
    h = re.sub(r"(?is)</t[dh]\s*>", " | ", h)
    h = re.sub(r"(?is)</tr\s*>", "\n", h)
    h = re.sub(rf"(?is)<br\s*/?>|{_BLOCK_END}", "\n", h)
    text = _html.unescape(re.sub(r"(?s)<[^>]+>", " ", h))
    text = re.sub(
        r"\b(1[0-2]|0?[1-9])[:.]([0-5]\d)\s*([ap])\.?m\.?\b",
        lambda m: f"{m[0]} ({int(m[1]) % 12 + (12 if m[3].lower() == 'p' else 0):02d}:{m[2]})",
        text, flags=re.I,
    )
    lines, seen = [], set()
    for line in text.split("\n"):
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        line = re.sub(r"(?:\|\s*)+$", "", re.sub(r"(\|\s*){2,}", "| ", line)).strip()
        if line and line not in seen:  # repeated lines are noise
            seen.add(line)
            lines.append(line)
    if sum(len(blocks.get(line, line)) + 1 for line in lines) > limit + 1:
        lines = [ln for ln in lines if ln in blocks or ln.startswith("## ") or "|" in ln
                 or re.search(r"\d", ln) or len(ln) >= 25]
    if structured:
        lines.insert(0, "Structured dates from the page:\n" + "\n".join(dict.fromkeys(structured))[:1600])
    return "\n".join(blocks.get(line, line) for line in lines)


_NUMBER = re.compile(r"^[-+]?(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)(?:[.,]\d+)?$")


def _cell(value):
    """Numbers that a small model wrote as text ('83.79', '1 234,5') become real numbers in XLSX."""
    if isinstance(value, str):
        v = value.strip()
        if _NUMBER.match(v) and not (len(v) > 1 and v[0] == "0" and v[1].isdigit()):  # keep '007', phone-like codes
            num = float(re.sub(r"[ \u00a0]", "", v).replace(",", "."))
            return int(num) if num.is_integer() and not re.search(r"[.,]", v) else num
    return value


def normalize_url(raw: str) -> str:
    """Clean up URLs as models and chats write them: markdown links, <angle brackets>, quotes, trailing dots."""
    u = (raw or "").strip().strip("`'\"")
    m = re.search(r"\]\(\s*<?(https?://[^)\s>]+)", u)  # [text](https://...)  ->  https://...
    if m:
        u = m.group(1)
    u = u.strip("<>").strip().lstrip("(")
    u = u.rstrip(".,;:!?'\"")
    while u.endswith(")") and u.count(")") > u.count("("):  # keep Wikipedia-style Foo_(bar) intact
        u = u[:-1]
    if u and not re.match(r"^https?://", u, re.I):
        u = "https://" + u
    return u


def _links_section(raw_html: str, base_url: str, limit: int = 25, max_chars: int = 1500) -> str:
    """Links from the page body (after the first <h1>, to skip site navigation), so the model never has to guess URLs."""
    import html as _html
    from urllib.parse import urljoin
    h1 = re.search(r"(?i)<h1\b", raw_html)
    body = raw_html[h1.start():] if h1 else raw_html
    seen, lines, size = set(), [], 0
    for href, label in re.findall(r'(?is)<a\b[^>]*?href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', body):
        href = _html.unescape(href).strip()
        link = urljoin(base_url, href)
        if href.startswith("#") or link.split("#")[0] == base_url.split("#")[0]:
            continue  # same-page anchors are not new pages
        label = re.sub(r"\s+", " ", _html.unescape(re.sub(r"<[^>]+>", " ", label))).strip(" ¶")[:60]
        if not label or not link.startswith("http") or link in seen or _web_url_blocked(link):
            continue
        seen.add(link)
        line = f"- {label} -> {link}"
        if size + len(line) > max_chars or len(lines) >= limit:
            break
        lines.append(line)
        size += len(line) + 1
    return "\n\nLINKS ON THIS PAGE (use these exact URLs, never guess):\n" + "\n".join(lines) if lines else ""


def fix_escaped_newlines(text: str) -> str:
    """Small models sometimes send line breaks as the two characters backslash+n. Turn them into real ones."""
    if "\\n" in text and "\n" not in text:
        return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    return text


def file_path(value, base=None):
    """Resolve relative tool arguments and plan constraints against the same folder."""
    path = Path(value)
    if path.parts and path.parts[0] == "~":
        path = Path.home().joinpath(*path.parts[1:])
    if path.is_absolute():
        return path
    base = base or WORKDIR
    if path.parts and ".." not in path.parts and path.parts[0] in {base.name, WORKDIR.name}:
        path = Path(*path.parts[1:])
    return base / path


# Benchmarks can narrow access to a disposable workspace for this context.
workspace_only = ContextVar("workspace_only", default=False)


def file_identity(value, base=None):
    """Compare equivalent paths without accessing network shares or opening the file."""
    path = file_path(value, base)
    return os.path.normcase(os.path.normpath(str(path)))


def _safe_path(p: str) -> Path:
    raw = file_path(p)
    if os.name == "nt" and (raw.drive.startswith("\\\\") or any(":" in part for part in raw.parts[1:])):
        raise PermissionError("Network paths and alternate data streams are not allowed.")
    path = raw.resolve()
    root = (WORKDIR if workspace_only.get() else Path.home()).resolve()
    if not path.is_relative_to(root):
        if workspace_only.get():
            raise PermissionError(f"Доступ ограничен рабочей папкой «{root}».")
        raise PermissionError("Only paths inside your home folder are allowed.")
    for candidate in (raw, path):
        normalized = candidate.as_posix().casefold()
        if any(b.casefold() in normalized for b in BLOCKED):
            raise PermissionError("That path is blocked for safety.")
    if path.is_file() and path.stat().st_nlink > 1:
        raise PermissionError("Files with multiple hard links are blocked for safety.")
    if path.is_relative_to(HOME.resolve()) or path.is_relative_to((Path.home()/".chloe").resolve()):
        raise PermissionError("Private assistant data is blocked for safety.")
    return path


# Do not serialize the approval dialog or workbook generation. Only the
# destination check and publication must be indivisible between server threads.
_publish_lock = threading.Lock()


def _version(info):
    # On Windows 3.12 stat and fstat may report different meanings of ctime
    # (creation vs. metadata change). Both expose the same explicit birth time.
    stamp = info.st_birthtime_ns if os.name == "nt" and hasattr(info, "st_birthtime_ns") else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, stamp


def directory_target(value):
    """Resolve a user-supplied directory without guessing a home-relative shell command."""
    raw = Path(value)
    if not raw.name or ".." in raw.parts or not value.isprintable() or any(c in value for c in "*?"):
        raise ValueError("Укажите один точный путь к папке. Путь с пробелами заключите в кавычки.")
    home, work = Path.home().resolve(), WORKDIR.resolve()
    if raw.parts[0] == "~":
        candidates = [home.joinpath(*raw.parts[1:])]
    elif raw.is_absolute():
        candidates = [raw]
    elif raw.anchor:
        raise ValueError("Укажите полный путь с диском.")
    elif value.rstrip("/\\" if os.name == "nt" else "/") == raw.name:
        roots = [work]
        if not workspace_only.get():
            roots.extend([home, desktop_path(), home / "Documents", home / "Downloads"])
        candidates = [root / value for root in dict.fromkeys(roots) if root.is_relative_to(home) or root == work]
    else:
        candidates = [work / raw]

    matches = {}
    for candidate in candidates:
        path = _safe_path(candidate)
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        if path != candidate or stat.S_ISLNK(info.st_mode) or candidate.is_junction():
            raise ValueError("Укажите прямой путь к папке без ссылок.")
        if stat.S_ISDIR(info.st_mode):
            matches[path] = _version(info)
    if not matches:
        raise ValueError(f"Папка «{value}» не найдена. Уточните полный путь.")
    if len(matches) > 1:
        raise ValueError("Найдено несколько папок. Уточните полный путь:\n" + "\n".join(map(str, matches)))
    path, version = next(iter(matches.items()))
    # On a case-insensitive Mac, resolve() preserves the input spelling of .CHLOE.
    # Fold only for protection checks, never for selecting or removing a directory.
    def key(folder):
        return Path(unicodedata.normalize("NFC", str(folder)).casefold())

    target = key(path)
    private = (key(HOME.resolve()), key(home / ".chloe"))
    protected = (*private, key(home), key(work), key(Path.cwd()), key(home / "Library"))
    if (path.is_mount() or any(root.is_relative_to(target) for root in protected)
            or any(target.is_relative_to(root) for root in private)):
        raise ValueError(f"Удаление защищённого или активного каталога запрещено — {path}")
    return path, version


def remove_directory(value, selected):
    """Recheck the selection after approval, then require absence of the exact entry."""
    path, _ = selected
    if directory_target(value) != selected:
        raise ValueError("Папка изменилась во время подтверждения. Проверьте путь.")
    execution.check()
    shutil.rmtree(path)
    try:
        path.lstat()
    except FileNotFoundError:
        return
    raise OSError(f"После операции путь всё ещё существует — {path}")


def _file_version(path):
    try:
        return _version(path.stat())
    except FileNotFoundError:
        return None


def _check_destination(path, original):
    execution.check()
    if _safe_path(path) != path or (original and _file_version(path) != original):
        raise ValueError(f"Файл изменился во время операции. Проверьте его перед повтором — {path}")


@contextmanager
def _staged_file(path, original, owner=None):
    """Replace only the version seen before loading the file or asking for consent."""
    _check_destination(path, original)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        staged = Path(temp.name)
    try:
        yield staged
        with _publish_lock:
            _check_destination(path, original)
            if original:
                staged.chmod(path.stat().st_mode & 0o777)
                staged.replace(path)
            elif os.name == "nt":
                staged.rename(path)  # Windows rename fails if the destination already exists.
            else:
                os.link(staged, path)
                staged.unlink()  # Capture the version after the temporary hard link is gone.
            if owner is not None:
                owner._published(path, original)
    finally:
        staged.unlink(missing_ok=True)


def _save_workbook(workbook, path, sheet, bounds, original, owner):
    """Verify the edited range in a staged workbook before replacing the file."""
    from openpyxl import load_workbook
    from math import isclose

    with _staged_file(path, original, owner) as staged:
        workbook.save(staged)
        check = load_workbook(staged, read_only=True)
        try:
            expected = sheet.iter_rows(**bounds, values_only=True)
            saved = check[sheet.title].iter_rows(**bounds, values_only=True)
            for original, actual in zip_longest(expected, saved):
                if original is None or actual is None:
                    raise ValueError("Saved range has a different number of rows")
                for value, stored in zip(original, actual, strict=True):
                    if value == stored or (value == "" and stored is None):
                        continue
                    if isinstance(value, float) and isinstance(stored, (int, float)) and isclose(value, stored, rel_tol=1e-15):
                        continue
                    raise ValueError("Saved cell differs from the requested value")
        finally:
            check.close()


class Browser:
    """Its own Chrome profile: your normal tabs and passwords are never visible to it."""

    def __init__(self):
        self.pw = self.ctx = self.page = None

    def close(self):
        """Close the assistant's own context and driver, including after a lost page."""
        context, driver = self.ctx, self.pw
        self.ctx = self.page = self.pw = None
        if not context and not driver:
            return
        from playwright.sync_api import Error as BrowserError

        for resource, operation in ((context, "close"), (driver, "stop")):
            if resource is None:
                continue
            try:
                getattr(resource, operation)()
            except (BrowserError, RuntimeError, OSError) as exc:
                logging.getLogger(__name__).warning("Browser %s: %s", operation, type(exc).__name__)

    def _ensure(self):
        if self.page and not self.page.is_closed():
            return
        self.close()
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        try:
            rules = ", ".join(
                f"MAP {pattern} ~NOTFOUND"
                for domain in _BLOCKED_WEB_HOSTS for pattern in (domain, f"*.{domain}", f"*.{domain}.")
            )
            self.ctx = self.pw.chromium.launch_persistent_context(
                str(HOME / "browser-profile"), headless=False, viewport={"width": 1280, "height": 800},
                service_workers="block", args=[f"--host-resolver-rules={rules}"],
            )
        except Exception as e:
            self.close()
            raise RuntimeError(
                "The agent's browser is not installed. Tell the user to run in Terminal: "
                "python -m playwright install chromium  (then restart). Meanwhile use fetch_url instead. "
                f"Details: {str(e)[:120]}"
            ) from e
        try:
            self.ctx.route("**/*", lambda route: route.abort() if _web_url_blocked(route.request.url) else route.continue_())
            self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        except BaseException:
            self.close()
            raise

    def open(self, url):
        url = normalize_url(url)
        if _web_url_blocked(url):
            return "Error: website blocked by the domain filter."
        self._ensure()

        response = self.page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=30000
        )
        if response is not None and response.status >= 400:
            return f"Error: browser received HTTP {response.status} for {self.page.url}"

        title = self.page.title()

        try:
            main = self.page.locator("main, [role=main]").first
            content = main.inner_text(timeout=5000).strip() if main.count() else ""
            if len(content) < 500:
                content = self.page.locator("body").inner_text(timeout=5000)
            content = content[:6000]
        except Exception as e:
            content = f"Could not read page content: {e}"

        return (
            f"Opened: {self.page.url}\n"
            f"Title: {title}\n\n"
            f"PAGE CONTENT:\n{content}"
        )

    def text(self):
        self._ensure()

        try:
            self.page.locator("body").wait_for(
                state="visible",
                timeout=10000,
            )

            selectors = [
                "main",
                "article",
                "div.body",
                "div.document",
                "section",
                "body",
            ]

            for selector in selectors:
                try:
                    locator = self.page.locator(selector).first
                    if not locator.count():
                        continue
                    content = locator.inner_text(timeout=5000).strip()

                    if len(content) > 1000 or (selector == "body" and content):
                        print(
                            f"[browser] extracted {len(content)} chars "
                            f"from {selector}",
                            flush=True,
                        )
                        return content[:15000]

                except Exception:
                    continue

        except Exception as e:
            return f"Page extraction error: {e}"

        return "ERROR: Page opened, but article text was not extracted."

    def elements(self):
        self._ensure()
        items = self.page.evaluate(
            """() => [...document.querySelectorAll('a,button,input,textarea,select')].slice(0,60)
            .map(e => e.tagName.toLowerCase()+' | '+(e.innerText||e.value||e.placeholder||e.name||e.getAttribute('aria-label')||'').trim().slice(0,80))"""
        )
        return "\n".join(items)

    def click(self, target):
        self._ensure()

        try:
            self.page.locator(target).first.click(timeout=5000)
        except Exception:
            self.page.get_by_text(
                target,
                exact=True
            ).first.click(timeout=5000)

        try:
            self.page.wait_for_load_state(
                "domcontentloaded",
                timeout=5000
            )
        except Exception:
            pass

        content = self.text()
        if content.startswith(("Page extraction error:", "ERROR:")):
            return f"Unverified: clicked {target}, but the page could not be inspected. {content}"
        return (
            f"Clicked: {target}\n"
            f"Current URL: {self.page.url}\n"
            f"PAGE CONTENT:\n{content}"
        )

    def fill(self, target, value):
        self._ensure()
        for loc in (
            self.page.locator(target),
            self.page.get_by_label(target),
            self.page.get_by_placeholder(target),
        ):
            try:
                loc.first.fill(value, timeout=3000)
            except Exception:
                continue
            try:
                actual = loc.first.evaluate("el => el.isContentEditable ? el.innerText : el.value")
            except Exception:
                return "Unverified: field could not be inspected after filling."
            if actual != value:
                return "Unverified: field value differs after filling."
            return f"Filled '{target}'"
        return f"Could not find a field matching '{target}'"

    def current(self):
        return self.page.url if self.page else "(no page open)"


TOOL_GROUPS = {
    "files": {"list_dir", "file_info", "read_file", "write_file", "append_file"},
    "tables": {"read_table", "write_table", "write_cell", "read_formulas", "set_formula", "fill_formula"},
    "web": {"web_search", "fetch_url", "browser_open", "browser_text", "browser_elements", "browser_click", "browser_fill"},
    "desktop": {"open_app", "list_apps", "close_app", "list_windows", "switch_window", "screen_read",
                "click", "type_text", "press_keys", "scroll"},
    "shell": {"run_shell"},
    "memory": {"recall", "remember"},
}

FILE_ARGUMENTS = {"filename": "path", "file_path": "path", "file": "path", "name": "path",
                  "text": "content", "contents": "content", "data": "content", "body": "content"}


def normalize_arguments(name, arguments):
    if name not in TOOL_GROUPS["files"] and name not in TOOL_GROUPS["tables"]:
        return arguments
    args = arguments.copy()
    for alias, canonical in FILE_ARGUMENTS.items():
        if alias in args and canonical in PARAMETERS[name]["properties"]:
            args.setdefault(canonical, args.pop(alias))
    return args


_BINARY_DOCUMENTS = {".xlsx", ".xlsm", ".xls", ".docx", ".pptx", ".pdf", ".ods"}


def _missing_sheet(book, name):
    names = ", ".join(book.sheetnames[:20])
    if len(book.sheetnames) > 20:
        names += ", …"
    return f"Error: sheet not found: {name}. Доступные листы: {names}."


class FileContent(str):
    """Distinguish successful reads of arbitrary text from tool status messages."""


class Tools:
    def __init__(self, system=None, *, managed=False):
        self.managed = managed
        self.session = "cli"
        self.message_id = None
        self.test_file = False
        self.append_new_line = False
        self.selected_group = None
        self.groups = set()
        self.pending_steps = []
        self.parameters = PARAMETERS
        self.actions = ACTIONS
        self.tool_groups = TOOL_GROUPS
        self.confirm = lambda q: False
        self.require_confirmation = False
        self.sending = False
        self.browser = Browser()
        self.system = system or SystemTools()
        self.desktop = self.system.desktop

    def _published(self, path, previous):
        # Recording provenance must never turn a committed write into a retry.
        try:
            version = _file_version(path)
            if version is not None:
                memory.record_file(self.session, path, previous, version, self.test_file)
        except (OSError, sqlite3.Error):
            logging.getLogger(__name__).warning("Не удалось сохранить сведения о происхождении файла.")

    # ---- files ----
    def file_info(self, path):
        p = _safe_path(path)
        if not p.is_file():
            raise ValueError("Укажите существующий обычный файл.")
        info = p.stat()
        origin = memory.file_origin(self.session, p, _version(info))
        birth = getattr(info, "st_birthtime", None)
        zone = local_now().tzinfo
        return json.dumps({
            "name": p.name,
            "bytes": info.st_size,
            "created": dt.datetime.fromtimestamp(birth, zone).isoformat() if birth is not None else None,
            "modified": dt.datetime.fromtimestamp(info.st_mtime, zone).isoformat(),
            "creator": "Chloe (current session)" if origin else None,
            "test_request": origin["test_file"] if origin else None,
        }, ensure_ascii=False)

    def _directory_entries(self, path="."):
        if not path or path.strip().lower() in ("workspace", "workdir", "working folder", "work folder"):
            path = "."
        p = _safe_path(path)
        return p, sorted(x.name + ("/" if not x.is_symlink() and x.is_dir() else "") for x in p.iterdir())

    def list_dir(self, path=".", **kw):
        try:
            p, entries = self._directory_entries(path)
        except FileNotFoundError as exc:
            return f"Error: {exc.filename} does not exist. The working folder is {WORKDIR}."
        listing = "\n".join(entries[:200]) or "(empty)"
        if len(entries) > 200:
            listing += f"\n[showing 200 of {len(entries)} entries]"
        return f"Directory: {p}\n{listing}"

    def read_file(self, path, tail_lines=None):
        file = _safe_path(path)
        if file.suffix.lower() == ".xlsx":
            return self.read_table(path)
        if tail_lines is not None and (type(tail_lines) is not int or not 1 <= tail_lines <= 200):
            return "Error: tail_lines must be an integer from 1 to 200."
        try:
            if tail_lines is not None:
                limit = max(1, min(8000, MAX_TOOL_CHARS))
                # UTF-8 needs at most four bytes per character. Avoid walking a whole
                # log or materialising one arbitrarily large unterminated line.
                window = 4 * (limit + 2)
                with file.open("rb") as stream:
                    offset = max(0, stream.seek(0, os.SEEK_END) - window)
                    stream.seek(offset)
                    data = stream.read(window)
                if offset:
                    for _ in range(3):
                        if not data or data[0] & 0xC0 != 0x80:
                            break
                        data = data[1:]
                text = data.decode("utf-8" if offset else "utf-8-sig").replace("\r\n","\n").replace("\r","\n")
                tail = "".join(text.splitlines(keepends=True)[-tail_lines:])
                if "\x00" in tail:
                    return "Error: файл содержит бинарные данные вместо текста UTF-8."
                if len(tail) > limit:
                    marker = "[...truncated at the start]\n"
                    keep = limit - len(marker)
                    return FileContent(marker + tail[-keep:] if keep > 0 else tail[-limit:])
                return FileContent(tail)
            with file.open(encoding="utf-8-sig") as stream:
                preview = stream.read(8001)
        except UnicodeDecodeError:
            return "Error: файл не удалось прочитать в UTF-8. Уточните исходную кодировку."
        if "\x00" in preview:
            return "Error: файл содержит бинарные данные вместо текста UTF-8."
        if len(preview) > 8000:
            return FileContent(preview[:8000] + "\n[...truncated, use read_file with tail_lines to read the end]")
        return FileContent(preview)

    # ---- tables ----

    def read_table(self, path, limit=20, sheet=None, **kw):
        """Read CSV/XLSX and return columns and the first N data rows."""
        p = _safe_path(path)

        if not p.exists() or not p.is_file():
            return f"Error: table file does not exist: {p}"
        return self._table(p, limit, sheet)

    @staticmethod
    def _table(p, limit, sheet, *, data=None):
        import csv
        import io

        limit = max(1, min(int(limit), 100))

        if p.suffix.lower() == ".csv":
            stream = io.BytesIO(data) if data is not None else p.open("rb")
            with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                headers = next(reader, [])
                rows = []
                total = 0

                for row in reader:
                    total += 1
                    if len(rows) < limit:
                        rows.append(row)

            sheet = None

        elif p.suffix.lower() == ".xlsx":
            try:
                from openpyxl import load_workbook
            except ImportError:
                return "Error: openpyxl is not installed."

            workbook = load_workbook(
                io.BytesIO(data) if data is not None else p,
                read_only=True,
                data_only=False,
            )

            try:
                if sheet and sheet not in workbook.sheetnames:
                    return _missing_sheet(workbook, sheet)
                worksheet = workbook[sheet] if sheet else workbook.active
                iterator = worksheet.iter_rows(values_only=True)
                headers = list(next(iterator, ()))
                rows = []
                total = 0

                for row in iterator:
                    total += 1
                    if len(rows) < limit:
                        rows.append(list(row))

                sheet = worksheet.title
            finally:
                workbook.close()

        else:
            return "Error: supported formats are CSV and XLSX."

        result = {
            "file": p.name,
            "sheet": sheet,
            "columns": headers,
            "total_rows": total,
            "returned_rows": len(rows),
            "rows": rows,
        }

        return json.dumps(result, ensure_ascii=False, default=str)

    def write_table(self, path, columns, rows, **kw):
        """Create a CSV/XLSX table or replace one after confirmation."""
        import csv

        p = _safe_path(path)

        if p.suffix.lower() not in (".csv", ".xlsx"):
            return "Error: supported formats are CSV and XLSX."

        if not isinstance(columns, list) or not columns:
            return "Error: columns must be a non-empty list."

        if not all(isinstance(c, str) for c in columns):
            return "Error: every column name must be a string."

        if not isinstance(rows, list):
            return "Error: rows must be a list."

        if len(rows) > 10000:
            return "Error: maximum 10000 rows per operation."

        for index, row in enumerate(rows):
            if not isinstance(row, (list, tuple)):
                return f"Error: row {index + 1} must be a list."

            if len(row) != len(columns):
                return (
                    f"Error: row {index + 1} has {len(row)} values; "
                    f"expected {len(columns)}."
                )

        preview_rows = rows[:5]
        preview = (
            f"Columns: {columns}\n"
            f"First rows: {preview_rows}"
        )

        original = _file_version(p)
        exists = original is not None
        action = "OVERWRITE existing table" if exists else "CREATE new table"
        question = (
            f"{action}:\n{p}\n"
            f"{len(rows)} rows, {len(columns)} columns\n"
            f"---\n{preview[:1000]}"
        )

        if (exists or self.require_confirmation) and not self.confirm(question):
            return f"User declined. Table was not changed: {p}"

        p.parent.mkdir(parents=True, exist_ok=True)

        if p.suffix.lower() == ".csv":
            with _staged_file(p, original, self) as staged:
                with staged.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(columns)
                    writer.writerows(rows)
                with staged.open(encoding="utf-8-sig", newline="") as f:
                    for expected, actual in zip_longest([columns, *rows], csv.reader(f)):
                        if expected is None or actual != ["" if value is None else str(value) for value in expected]:
                            raise ValueError("Saved CSV differs from the requested table.")

        else:
            try:
                from openpyxl import Workbook
            except ImportError:
                return "Error: openpyxl is not installed."

            workbook = Workbook()
            worksheet = workbook.active
            from openpyxl.styles import Font, PatternFill, Alignment
            from openpyxl.utils import get_column_letter
            worksheet.append(columns)
            worksheet.freeze_panes = "A2"
            for cell in worksheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="234565")
            for i, title in enumerate(columns, 1):
                width = max([len(title), *(len(str(row[i-1])) for row in rows[:200])])
                worksheet.column_dimensions[get_column_letter(i)].width = min(65, max(14, width + 4))

            for row in rows:
                worksheet.append([_cell(v) for v in row])

            worksheet.auto_filter.ref = worksheet.dimensions
            alignment = Alignment(vertical="center", wrap_text=True)
            for row in worksheet:
                for cell in row:
                    cell.alignment = alignment
            _save_workbook(workbook, p, worksheet, dict(min_row=1, max_row=len(rows) + 1,
                                                        min_col=1, max_col=len(columns)), original, self)
            workbook.close()

        return (
            f"Table created: {p}\n"
            f"Rows: {len(rows)}\n"
            f"Columns: {len(columns)}"
        )


    def write_cell(self, path, cell, value, sheet=None, **kw):
        """Write a value into one XLSX cell."""
        from openpyxl import load_workbook
        from openpyxl.utils.cell import coordinate_from_string
        from openpyxl.utils.exceptions import CellCoordinatesException

        p = _safe_path(path)

        if p.suffix.lower() != ".xlsx":
            return "Error: write_cell supports only XLSX files."

        if not p.is_file():
            return f"Error: workbook does not exist: {p}"

        try:
            coordinate_from_string(cell)
        except (TypeError, ValueError, CellCoordinatesException):
            return f"Error: invalid cell address: {cell}"

        if not isinstance(value, (str, int, float, bool, type(None))):
            return "Error: value must be text, number, boolean or null."

        wb = None
        try:
            original = _file_version(p)
            wb = load_workbook(p)
            if sheet:
                if sheet not in wb.sheetnames:
                    return _missing_sheet(wb, sheet)
                ws = wb[sheet]
            else:
                ws = wb.active

            question = (
                f"WRITE CELL in {p}\n"
                f"Sheet: {ws.title}\n"
                f"Cell: {cell}\n"
                f"Current value: {ws[cell].value!r}\n"
                f"Value: {value!r}"
            )

            if self.require_confirmation and not self.confirm(question):
                return f"User declined. Workbook was not changed: {p}"

            ws[cell] = value

            if isinstance(value, str) and value.startswith("="):
                wb.calculation.fullCalcOnLoad = True
                wb.calculation.forceFullCalc = True
                wb.calculation.calcMode = "auto"

            sheet_name = ws.title
            edited = ws[cell]
            _save_workbook(wb, p, ws, dict(min_row=edited.row, max_row=edited.row, min_col=edited.column, max_col=edited.column), original, self)

            return (
                f"Cell updated successfully.\n"
                f"File: {p}\n"
                f"Sheet: {sheet_name}\n"
                f"Cell: {cell}\n"
                f"Value: {value!r}"
            )

        except Exception as e:
            return f"Error writing cell: {e}"

        finally:
            if wb is not None:
                wb.close()


    def set_formula(self, path, cell, formula, sheet=None, **kw):
        """Write an Excel formula into one cell."""
        from openpyxl import load_workbook
        from openpyxl.utils.cell import coordinate_from_string
        from openpyxl.utils.exceptions import CellCoordinatesException

        p = _safe_path(path)

        if p.suffix.lower() != ".xlsx":
            return "Error: formulas are supported only in XLSX files."
        if not p.is_file():
            return f"Error: file does not exist: {p}"
        if not isinstance(formula, str) or not formula.startswith("="):
            return "Error: formula must be a string starting with =."
        if len(formula) > 8192:
            return "Error: formula is too long."
        try:
            coordinate_from_string(cell)
        except (TypeError, ValueError, CellCoordinatesException):
            return f"Error: invalid cell address: {cell}"

        wb = None
        try:
            original = _file_version(p)
            wb = load_workbook(p)
            if sheet and sheet not in wb.sheetnames:
                return _missing_sheet(wb, sheet)
            ws = wb[sheet] if sheet else wb.active

            question = (
                f"WRITE FORMULA in {p}\n"
                f"Sheet: {ws.title}\n"
                f"Cell: {cell}\n"
                f"Formula: {formula}"
            )

            if self.require_confirmation and not self.confirm(question):
                return "User declined. Workbook was not changed."

            ws[cell] = formula

            # Ask Excel/LibreOffice to recalculate on next opening.
            wb.calculation.fullCalcOnLoad = True
            wb.calculation.forceFullCalc = True
            wb.calculation.calcMode = "auto"

            edited = ws[cell]
            _save_workbook(wb, p, ws, dict(min_row=edited.row, max_row=edited.row, min_col=edited.column, max_col=edited.column), original, self)
            return (
                f"Formula saved.\n"
                f"File: {p}\n"
                f"Sheet: {ws.title}\n"
                f"Cell: {cell}\n"
                f"Formula: {formula}\n"
                f"Note: Excel will calculate the result when the workbook is opened."
            )
        except Exception as e:
            return f"Error writing formula: {e}"
        finally:
            if wb is not None:
                wb.close()

    def fill_formula(self, path, source_cell, target_range, sheet=None, **kw):
        """Copy a formula across a range, adjusting relative cell references."""
        from openpyxl import load_workbook
        from openpyxl.formula.translate import Translator
        from openpyxl.utils.exceptions import CellCoordinatesException
        from openpyxl.utils.cell import (
            coordinate_from_string,
            range_boundaries,
        )

        p = _safe_path(path)

        if p.suffix.lower() != ".xlsx":
            return "Error: formulas are supported only in XLSX files."
        if not p.is_file():
            return f"Error: file does not exist: {p}"

        try:
            coordinate_from_string(source_cell)
            min_col, min_row, max_col, max_row = range_boundaries(target_range)
        except (TypeError, ValueError, CellCoordinatesException):
            return "Error: invalid source cell or target range."

        if not all((min_col, min_row, max_col, max_row)):
            return "Error: target_range must be a bounded range, e.g. E2:E100."

        cell_count = (max_col - min_col + 1) * (max_row - min_row + 1)
        if cell_count > 5000:
            return "Error: maximum 5000 cells per operation."

        # The source formula must be inside the target range.
        from openpyxl.utils.cell import coordinate_to_tuple
        source_row, source_col = coordinate_to_tuple(source_cell)

        if not (
            min_row <= source_row <= max_row
            and min_col <= source_col <= max_col
        ):
            return "Error: source_cell must be inside target_range."

        wb = None
        try:
            original = _file_version(p)
            wb = load_workbook(p)
            if sheet and sheet not in wb.sheetnames:
                return _missing_sheet(wb, sheet)
            ws = wb[sheet] if sheet else wb.active

            formula = ws[source_cell].value

            if not isinstance(formula, str) or not formula.startswith("="):
                return f"Error: {source_cell} does not contain a formula."

            preview = (
                f"Source: {source_cell}\n"
                f"Formula: {formula}\n"
                f"Target: {target_range}\n"
                f"Cells to fill: {cell_count}"
            )

            if self.require_confirmation and not self.confirm(
                f"FILL FORMULA in {p}\nSheet: {ws.title}\n{preview}"
            ):
                return "User declined. Workbook was not changed."

            for row in ws.iter_rows(
                min_row=min_row,
                max_row=max_row,
                min_col=min_col,
                max_col=max_col,
            ):
                for cell in row:
                    cell.value = Translator(
                        formula,
                        origin=source_cell,
                    ).translate_formula(cell.coordinate)

            wb.calculation.fullCalcOnLoad = True
            wb.calculation.forceFullCalc = True
            wb.calculation.calcMode = "auto"

            _save_workbook(wb, p, ws, dict(min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col), original, self)
            return (
                f"Formula filled successfully.\n"
                f"File: {p}\n"
                f"Sheet: {ws.title}\n"
                f"Range: {target_range}\n"
                f"Cells updated: {cell_count}"
            )
        except Exception as e:
            return f"Error filling formulas: {e}"
        finally:
            if wb is not None:
                wb.close()

    def read_formulas(
        self, path, cell_range="A1:Z30", sheet=None, **kw
    ):
        """Read formulas and cached results from an XLSX range."""
        import json
        from openpyxl import load_workbook
        from openpyxl.utils.cell import get_column_letter, range_boundaries
        from openpyxl.utils.exceptions import CellCoordinatesException

        p = _safe_path(path)

        if p.suffix.lower() != ".xlsx":
            return "Error: formulas are supported only in XLSX files."
        if not p.is_file():
            return f"Error: file does not exist: {p}"

        try:
            min_col, min_row, max_col, max_row = range_boundaries(
                cell_range
            )
        except (TypeError, ValueError, CellCoordinatesException):
            return "Error: invalid cell range."

        if not all((min_col, min_row, max_col, max_row)):
            return "Error: provide a bounded range, e.g. A1:D20."

        cell_count = (max_col - min_col + 1) * (max_row - min_row + 1)
        if cell_count > 1000:
            return "Error: maximum 1000 cells per read."

        formulas_wb = values_wb = None

        try:
            formulas_wb = load_workbook(p, data_only=False, read_only=True)
            values_wb = load_workbook(p, data_only=True, read_only=True)

            sheet_name = sheet or formulas_wb.active.title

            if sheet_name not in formulas_wb.sheetnames:
                return _missing_sheet(formulas_wb, sheet_name)

            formula_ws = formulas_wb[sheet_name]
            values_ws = values_wb[sheet_name]

            result = []

            bounds = dict(min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col, values_only=True)
            formula_rows = formula_ws.iter_rows(**bounds)
            value_rows = values_ws.iter_rows(**bounds)
            for row_number, (formulas, values) in enumerate(zip(formula_rows, value_rows, strict=True), start=min_row):
                row_result = []
                for column, (formula, value) in enumerate(zip(formulas, values, strict=True), start=min_col):
                    row_result.append({
                        "cell": f"{get_column_letter(column)}{row_number}",
                        "formula": (
                            formula
                            if isinstance(formula, str)
                            and formula.startswith("=")
                            else None
                        ),
                        "value": value,
                    })

                result.append(row_result)

            return json.dumps(
                {
                    "file": p.name,
                    "sheet": sheet_name,
                    "range": cell_range,
                    "cells": result,
                    "note": (
                        "Cached values may be empty if the workbook "
                        "has not yet been recalculated by Excel or LibreOffice."
                    ),
                },
                ensure_ascii=False,
                default=str,
            )
        except Exception as e:
            return f"Error reading formulas: {e}"
        finally:
            if formulas_wb:
                formulas_wb.close()
            if values_wb:
                values_wb.close()


    def _copy_text(self, source, path):
        """Use the verified source bytes for an exact write instead of a generated transcription."""
        import codecs
        import hashlib

        src, dst = _safe_path(source), _safe_path(path)
        if src == dst or (dst.exists() and src.samefile(dst)):
            return "Error: исходник и копия указывают на один файл."
        if not src.is_file() or src.suffix.lower() in _BINARY_DOCUMENTS:
            return "Error: нужен обычный текстовый файл."
        source_version, original = _file_version(src), _file_version(dst)
        if not source_version or (original and not dst.is_file()) or dst.suffix.lower() in _BINARY_DOCUMENTS:
            return "Error: проверьте пути исходного и целевого файлов."
        action = "OVERWRITE existing file" if original else "CREATE new file"
        if (original or self.require_confirmation) and not self.confirm(
            f"{action}:\n{dst}\nCopy from: {src}\n({source_version[2]} bytes)"
        ):
            return f"User declined. File was not changed: {dst}"

        _check_destination(src, source_version)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with _staged_file(dst, original, self) as staged:
            decoder = codecs.getincrementaldecoder("utf-8-sig")()
            expected = hashlib.sha256()
            with src.open("rb") as reader, staged.open("wb") as writer:
                if _version(os.fstat(reader.fileno())) != source_version:
                    raise ValueError("Исходный файл изменился перед копированием.")
                while chunk := reader.read(65536):
                    execution.check()
                    if b"\x00" in chunk:
                        raise ValueError("Файл содержит бинарные данные вместо текста UTF-8.")
                    decoder.decode(chunk)
                    expected.update(chunk)
                    writer.write(chunk)
                decoder.decode(b"", final=True)
            with staged.open("rb") as check:
                if hashlib.file_digest(check, "sha256").digest() != expected.digest():
                    raise ValueError("Содержимое копии отличается от исходного файла.")
            _check_destination(src, source_version)
        return f"File {'overwritten' if original else 'created'}: {dst}"

    def write_file(self, path=None, content=None, **kw):
        """Create a file or replace one after confirmation."""
        path = path or kw.get("filename") or kw.get("file_path") or kw.get("file") or kw.get("name")

        if content is None:
            content = kw.get("text") or kw.get("contents") or kw.get("data") or kw.get("body")

        if not path:
            return "Error: write_file needs 'path'."

        if content is None:
            return "Error: write_file needs 'content'."

        if not isinstance(content, str):
            import json
            content = json.dumps(content, ensure_ascii=False, indent=2)
        content = fix_escaped_newlines(content)

        p = _safe_path(path)

        if p.exists() and p.is_dir():
            return f"Error: {p} is a directory."

        if p.suffix.lower() in _BINARY_DOCUMENTS:
            return "Error: write_file writes plain text only. Use table tools for XLSX."

        original = _file_version(p)
        exists = original is not None
        action = "OVERWRITE existing file" if exists else "CREATE new file"

        preview = content[:300] + ("..." if len(content) > 300 else "")
        question = (
            f"{action}:\n{p}\n"
            f"({len(content)} chars)\n---\n{preview}"
        )

        if (exists or self.require_confirmation) and not self.confirm(question):
            return f"User declined. File was not changed: {p}"

        p.parent.mkdir(parents=True, exist_ok=True)
        data = content.replace("\r\n", "\n").replace("\n", os.linesep).encode("utf-8")
        with _staged_file(p, original, self) as staged:
            staged.write_bytes(data)
            if staged.read_bytes() != data:
                raise ValueError("Saved file content differs from the requested text.")

        return f"File {'overwritten' if exists else 'created'}: {p}"


    def append_file(self, path=None, content=None, **kw):
        """Append text to an existing file."""
        path = path or kw.get("filename") or kw.get("file_path") or kw.get("file")

        if content is None:
            content = kw.get("text") or kw.get("contents") or kw.get("body")

        if not path:
            return "Error: append_file needs 'path'."

        if content is None:
            return "Error: append_file needs 'content'."

        if not isinstance(content, str):
            return "Error: append_file content must be a string."
        content = fix_escaped_newlines(content)

        p = _safe_path(path)

        if not p.exists():
            return f"Error: file does not exist: {p}. Use write_file to create it."

        if not p.is_file():
            return f"Error: not a regular file: {p}"

        if p.suffix.lower() in _BINARY_DOCUMENTS:
            return "Error: append_file cannot append text to a binary document. Use table tools for XLSX."
        original = _version(p.stat())
        if self.append_new_line and content and not content.startswith(("\n", "\r")):
            with p.open("rb") as source:
                if source.seek(0, os.SEEK_END):
                    source.seek(-1, os.SEEK_END)
                    if source.read(1) not in (b"\n", b"\r"):
                        content = "\n" + content
        preview = content[:300] + ("..." if len(content) > 300 else "")
        question = (
            f"APPEND to existing file:\n{p}\n"
            f"({len(content)} chars)\n---\n{preview}"
        )

        if self.require_confirmation and not self.confirm(question):
            return f"User declined. File was not changed: {p}"

        data = content.replace("\r\n", "\n").replace("\n", os.linesep).encode("utf-8")
        try:
            flags = os.O_RDWR | os.O_APPEND | getattr(os, "O_BINARY", 0)
            with _publish_lock:
                _check_destination(p, original)
                flags |= getattr(os, "O_NOFOLLOW", 0)
                with os.fdopen(os.open(p, flags), "r+b") as file:
                    start = file.seek(0, os.SEEK_END)
                    _check_destination(p, original)
                    if _version(os.fstat(file.fileno())) != original:
                        raise ValueError("Файл изменился перед добавлением текста.")
                    file.write(data)
                    file.seek(start)
                    if file.read(len(data)) != data:
                        return "Unverified: appended content differs from the requested text."
                self._published(p, original)
        except OSError as exc:
            return f"Unverified: check the file before retrying the append. {exc}"

        return f"Text appended to: {p}"


    # ---- shell ----
    def run_shell(self, command):
        # A forced recursive command can return 0 for a missing or guessed path.
        if re.search(
            r"(?i)(?:^|[;&|\n])\s*(?:sudo\s+)?(?:(?:/usr)?/bin/)?"
            r"(?:rm\s+(?:-\w+\s+)*-(?:\w*r\w*|-recursive)\b|"
            r"(?:rd|rmdir)\b[^;&|\n]*\s/s\b|remove-item\b[^;&|\n]*\s-recurse\b)", command
        ):
            return "Error: для удаления папки укажите её явно в чате: «удали папку <путь>»."
        if not self.confirm(f"Run shell command in {WORKDIR}:\n$ {command}"):
            return "User declined."
        return self.system.shell(command, WORKDIR)

    # ---- web ----
    def web_search(self, query=None, **kw):
        query = query or kw.get("q") or kw.get("text")
        if not isinstance(query, str) or not query.strip():
            return "Error: web_search needs 'query'."
        from lxml import html

        if self.managed:
            query = " ".join(query.split())
            if not query.isprintable() or len(query) > 1024:
                return "Error: укажите короткий поисковый запрос без управляющих символов."
            if re.search(r"(?i)(?:~/|/Users/|/home/|[a-z]:\\|\S+@\S+\.\S+|"
                         r"\b(?:password|пароль|api[_ -]?key|token|токен)\s*[:=]|"
                         r"\b(?:bearer\s+|sk-)[\w-]{12,})", query):
                return "Error: запрос содержит локальный путь или личные данные."
        for backend in (("lite", "html") if self.managed else ("duckduckgo,brave", "lite")):
            execution.check()
            try:
                if backend in {"lite", "html"}:
                    url = f"https://{backend}.duckduckgo.com/{backend}/?" + urlencode({"q": query})
                    if self.managed:
                        from . import web_reader
                        if _web_url_blocked(url):
                            detail = "website blocked by the domain filter"
                            continue
                        raw = web_reader.search_html(url, timeout=6)
                    else:
                        _, charset, body = _http_get(url, timeout=5)
                        raw = _decode(body, charset)
                    page = html.fromstring(raw)
                    res = []
                    for link in page.xpath('//a[@href and (@class="result-link" or @class="result__a")]'):
                        snippet = [] if self.managed else link.xpath('following::td[@class="result-snippet"][1]')
                        res.append({"title": link.text_content(), "href": link.get("href"),
                                    "body": snippet[0].text_content() if snippet else ""})
                else:
                    from ddgs import DDGS
                    res = DDGS(timeout=4).text(query, max_results=10, backend=backend)
            except Exception as exc:
                detail = type(exc).__name__
                continue
            results = []
            for result in res or []:
                url = result.get("href") or ""
                if re.match(r"^(?:(?:https?:)?//(?:\w+\.)?duckduckgo\.com)?/l/\?", url, re.I):
                    url = parse_qs(urlsplit(url).query).get("uddg", [""])[0]
                if re.fullmatch(r"https?://[^/\s?#]+[^\s]*", url, re.I) and not _web_url_blocked(url):
                    title = " ".join((result.get("title") or url).split())
                    snippet = " ".join((result.get("body") or "").split())
                    results.append(f"{title}\n{url}" + ("" if self.managed else f"\n{snippet[:500]}"))
            if results:
                return "\n\n".join(results[:6])
            detail = "no permitted results"
        if self.managed:
            return f"SEARCH FAILED ({detail}). Try a shorter query. Never invent a URL or answer from memory."
        return (
            f"SEARCH FAILED ({detail}). Use a known official source URL if available. Do not guess a path. "
            "Report missing evidence instead of answering from memory."
        )

    def fetch_url(self, url=None, *, timeout=15, **kw):
        """Download a web page and return its plain text plus its links (no browser needed)."""
        from urllib.error import HTTPError
        url = url or kw.get("link") or kw.get("page")
        if not url:
            return "Error: fetch_url needs 'url'."
        url = normalize_url(url)
        if _web_url_blocked(url):
            return "Error: website blocked by the domain filter."
        if self.managed:
            from . import web_reader
            if not url.isprintable() or len(url) > 4096:
                return "Error: некорректный адрес страницы."
            final_url = url
            raw = web_reader.read(url, timeout=15)
        else:
            try:
                final_url, charset, body = _http_get(url, timeout=timeout)
            except HTTPError as exc:
                if exc.code != 403:
                    raise
                return (
                    f"Error: HTTP 403 Forbidden for {url}. "
                    "If browser access is allowed for this task, use browser_open with the same URL."
                )
            raw = _decode(body, charset)
        text = _page_text(raw)[:6500]
        link_html = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
        return text + _links_section(link_html, final_url)

    def browser_open(self, url):
        return self.browser.open(url)

    def browser_text(self):
        return self.browser.text()

    def browser_elements(self):
        return self.browser.elements()

    def browser_click(self, target):
        if (RISKY_CLICK.search(target) or (self.require_confirmation and not self.sending)) and not self.confirm(
            f"About to click '{target}' on {self.browser.current()}. Allow?"
        ):
            return "User declined."
        return self.browser.click(target)

    def browser_fill(self, target, value):
        return self.browser.fill(target, value)

    # ---- apps ----
    def _confirm_desktop(self):
        # Server approvals apply to every action, including preparation for sending.
        return execution.active() or (self.require_confirmation and not self.sending)

    def open_app(self, name=None, **kw):
        name = name or kw.get("app") or kw.get("app_name") or kw.get("application") or kw.get("program")
        if self.managed:
            # A tool invocation by a model always needs permission, even for an exact name.
            result = self.system.open_app(name, authorize=lambda question, *, exact: self.confirm(question))
        elif name and self._confirm_desktop() and not self.confirm(f"Open '{name}'?"):
            return "User declined. App was not opened."
        else:
            result = self.system.open_app(name)
        if result.startswith("Opened app:"):
            self.desktop.reset()
            self.desktop.launched = result.removeprefix("Opened app:").strip().rstrip(".")
        return result

    def list_apps(self, filter="", **kw):
        if self.managed and not self.confirm("Показать список установленных приложений?"):
            return "User declined."
        return self.system.list_apps(filter or kw.get("query") or kw.get("name") or "")

    # ---- desktop ----
    def screen_read(self, window="", question="", **kw):
        return self.desktop.screen_read(window or kw.get("name") or kw.get("app") or "", question)

    def list_windows(self, **kw):
        return self.desktop.list_windows()

    def switch_window(self, name=None, **kw):
        name = name or kw.get("window") or kw.get("app") or kw.get("title")
        if not name:
            return "Error: switch_window needs 'name'."
        if self._confirm_desktop() and not self.confirm(f"Switch to '{name}'?"):
            return "User declined. Window was not switched."
        return self.desktop.switch_window(name)

    def close_app(self, name=None, force="false", **kw):
        name = name or kw.get("app") or kw.get("window") or kw.get("app_name")
        if not name:
            return "Error: close_app needs 'name'."
        return self.desktop.close_app(name, force, confirm=self.confirm)

    def click(self, target=None, button="left", double="false", **kw):
        target = target if target is not None else kw.get("item") or kw.get("text") or kw.get("number")
        return self.desktop.click(
            target, button, double, confirm=self.confirm,
            require_confirmation=self._confirm_desktop(),
        )

    def type_text(self, text=None, enter="false", window="", **kw):
        text = text if text is not None else kw.get("content") or kw.get("value")
        enter = kw.get("press_enter", enter)
        presses_enter = str(enter).lower() in ("true", "1", "yes", "да")
        if (self.sending and presses_enter) or self._confirm_desktop():
            action = "Type text and press Enter" if presses_enter else "Type text"
            question = f"{action} in '{window or 'active window'}'?"
            if execution.active():
                question += f"\n{text}"
            if not self.confirm(question):
                return "User declined. No text was entered."
        return self.desktop.type_text(text, enter, window)

    def press_keys(self, keys=None, window="", **kw):
        keys = keys or kw.get("key") or kw.get("hotkey") or kw.get("combo")
        submits = self.sending and re.search(r"\b(?:enter|return|ввод)\b", str(keys), re.I)
        if submits or self._confirm_desktop():
            if not self.confirm(f"Press '{keys}' in '{window or 'active window'}'?"):
                return "User declined. No keys were sent."
        return self.desktop.press_keys(keys, window)

    def scroll(self, direction="down", amount="5", window="", **kw):
        if execution.active() and not self.confirm(f"Scroll {direction} {amount} in '{window or 'active window'}'?"):
            return "User declined."
        return self.desktop.scroll(direction, amount, window)

    # ---- memory ----
    def select_tools(self, group):
        if not isinstance(group, str) or group not in self.tool_groups:
            return "Error: choose a group from " + ", ".join(self.tool_groups)
        self.groups.add(group)
        self.selected_group = group
        return "Available tools: " + ", ".join(sorted(self.tool_groups[group]))

    def plan_task(self, steps):
        """Record an ordered plan; the runner advances it using actual tool results."""
        if not isinstance(steps, list) or not 1 <= len(steps) <= 12:
            return "Error: provide 1-12 ordered steps."
        plan = []
        for step in steps:
            if (not isinstance(step, dict) or not isinstance(step.get("tool"), str)
                    or step["tool"] not in self.actions or not isinstance(step.get("args", {}), dict)
                    or not isinstance(step.get("expect", ""), str)):
                return "Error: each step needs a known tool, optional args object and optional expected text."
            if "args" in step:
                name = step["tool"]
                args = normalize_arguments(name, step["args"])
                fields = self.parameters[name].get("properties", {})
                if args.keys() - fields.keys():
                    return f"Error: invalid arguments in plan for {name}. Use only {', '.join(fields)} or omit args."
                step = {**step, "args": args}
            plan.append(step)
        self.pending_steps = plan
        self.groups.update(group for group, names in TOOL_GROUPS.items() if any(s["tool"] in names for s in steps))
        return f"Plan recorded. Next: {steps[0]['tool']}"

    def recall(self, query):
        if not isinstance(query, str) or not query.strip():
            return "Error: recall needs search words."
        rows = memory.search(query, self.session, before=self.message_id)
        results = []
        terms = sorted(re.findall(r"[^\W_]+", query.casefold()), key=len, reverse=True)
        for kind, body in rows:
            if len(body) > 650:
                folded = body.casefold()
                match = next((folded.index(term) for term in terms if term in folded), 0)
                start = max(0, min(match - 200, len(body) - 650))
                body = ("…" if start else "") + body[start:start + 650] + ("…" if start + 650 < len(body) else "")
            results.append(f"[{kind}] {body}")
        return "\n".join(results) or "No matching memories."

    def remember(self, fact):
        if not isinstance(fact, str) or not fact.strip():
            return "Error: remember needs a non-empty fact."
        if self.require_confirmation and not self.confirm(f"Remember this fact?\n{fact}"):
            return "User declined."
        memory.remember(fact, message_id=self.message_id)
        return "Saved."


def _t(name, desc, props=None, required=None):
    properties = {}

    for key, value in (props or {}).items():
        if isinstance(value, dict):
            properties[key] = value
        else:
            properties[key] = {
                "type": "string",
                "description": value,
            }

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required if required is not None else list((props or {}).keys()),
            },
        },
    }



ACTIONS = sorted(set().union(*TOOL_GROUPS.values()))
SCHEMAS = [
    _t("select_tools", "Enable tools for another part of this request.", {
        "group": {"type": "string", "enum": list(TOOL_GROUPS)}
    }),
    _t("plan_task", "List remaining tools in order. Use only tool names. Execute each action separately.", {"steps": {
           "type": "array", "minItems": 1, "maxItems": 12,
           "items": {"type": "object", "properties": {
               "tool": {"type": "string", "enum": ACTIONS},
           }, "required": ["tool"], "additionalProperties": False},
       }}),
    _t("recall", "Search saved facts and earlier messages from this conversation.", {"query": "Search words"}),
    _t("file_info", "Verified creation and modification times, size and known origin. Null means unknown.", {"path": "File path"}),
    _t("list_dir", "List names only. Use file_info to check dates and origin.", {"path": "Folder path. Leave empty or use . for the working folder"}, []),
    _t("read_file", "Read the start or end of a text file. For the last lines, set tail_lines. No shell needed.",
       {"path": "File path", "tail_lines": {"type": "integer", "description": "Read the last 1-200 lines."}},
       ["path"]),

    _t(
        "read_table",
        "Read a CSV or XLSX table. Return column names, total row count, "
        "and the first N data rows. Use this instead of read_file for spreadsheets.",
        {
            "path": "Path to CSV or XLSX file",
            "sheet": "Optional worksheet name for XLSX",
            "limit": {
                "type": "integer",
                "description": "Maximum number of data rows to return (1-100). Default 20.",
            },
        },
        ["path"],
    ),
    _t(
        "write_table",
        "Create or overwrite a CSV or XLSX table. Overwriting requires confirmation. "
        "Pass columns as a list of strings and rows as a list of lists. "
        "XLSX headers are automatically bold. Include formulas directly in rows e.g. =B2*C2. Every row must contain exactly one value per column.",
        {
            "path": "Output CSV or XLSX file path",
            "columns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Column names",
            },
            "rows": {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {
                        "type": ["string", "number", "integer", "boolean", "null"]
                    },
                },
                "description": "Table data. Each row is a list of cell values.",
            },
        },
        ["path", "columns", "rows"],
    ),

    _t("write_file", "Create a NEW file, or replace the ENTIRE contents of an existing one (replacement requires confirmation).", {"path": "File path", "content": "Full file content"}),

    _t(
        "write_cell",
        "Write a text value or number into one cell of an existing XLSX workbook. "
        "Preserves other cells. "
        "For formulas, prefer set_formula.",
        {
            "path": "Path to existing XLSX workbook",
            "cell": "Target cell, e.g. A1",
            "value": {
                "type": ["string", "number", "integer", "boolean", "null"],
                "description": "Value to write into the cell"
            },
            "sheet": "Optional worksheet name"
        },
        ["path", "cell", "value"],
    ),

    _t(
        "set_formula",
        "Write an Excel formula into one XLSX cell. "
        "Formula must start with =.",
        {
            "path": "Path to XLSX workbook",
            "cell": "Target cell, e.g. E2",
            "formula": "Excel formula, e.g. =SUM(B2:B10)",
            "sheet": "Optional worksheet name",
        },
        ["path", "cell", "formula"],
    ),
    _t(
        "fill_formula",
        "Fill a formula across an XLSX range. "
        "Automatically adjusts relative cell references. "
        "Source cell must be inside target range.",
        {
            "path": "Path to XLSX workbook",
            "source_cell": "Cell containing the original formula, e.g. E2",
            "target_range": "Target range including source cell, e.g. E2:E100",
            "sheet": "Optional worksheet name",
        },
        ["path", "source_cell", "target_range"],
    ),
    _t(
        "read_formulas",
        "Read exact XLSX cell addresses and values from a named sheet and range. Also returns formulas.",
        {
            "path": "Path to XLSX workbook",
            "cell_range": "Range to inspect, e.g. A1:E20. Default A1:Z30.",
            "sheet": "Optional worksheet name",
        },
        ["path"],
    ),

    _t("append_file", "Add text to the END of an existing file, keeping what is already there.", {"path": "Existing file path", "content": "Text to append"}),
    _t("run_shell", "Run a shell command on the user's computer (asks the user).", {"command": "Command to run"}),
    _t(
        "open_app",
        "Open an installed application on macOS or Windows. Use the exact or commonly known app name.",
        {"name": "Application name, in English or Russian"},
    ),
    _t("list_apps", "List installed applications that open_app can launch. Use it when open_app did not find an app.",
       {"filter": "Optional part of the name, e.g. 'office'"}, []),
    _t("screen_read", "Read the target window and its visible numbered text and controls. "
       "Use to find a visual target or verify a change in the view.",
       {"window": "Optional window/app name, e.g. 'steam'. Empty = the app the user is looking at",
        "question": "Optional question about the screen"}, []),
    _t("list_windows", "List the open windows on the computer.", {}, []),
    _t("switch_window", "Bring an open window to the front.", {"name": "Window title or app name"}),
    _t("close_app", "Close a program (like pressing its X). force=true quits it completely (asks the user).",
       {"name": "App or window name", "force": "true or false (default false)"}, ["name"]),
    _t("click", "Click on the screen in the current app window.",
       {"target": "Visible item ID like '[7]', exact label like 'Library' or 'text:7', or 'x,y'",
        "button": "left (default) or right", "double": "true for double-click"}, ["target"]),
    _t("type_text", "Paste literal text into the focused field in the target window. Returns the resulting screen.",
       {"text": "Text to type", "enter": "true to press Enter after typing",
        "window": "Optional window/app name"}, ["text"]),
    _t("press_keys", "Send key sequences like 'tab 123 enter' or shortcuts like 'cmd+a'. Use type_text for literal text.",
       {"keys": "Keys", "window": "Optional window/app name"}, ["keys"]),
    _t("scroll", "Scroll the current app window.", {"direction": "up or down", "amount": "Wheel steps, default 5",
       "window": "Optional window/app name"}, []),
    _t("web_search", "Search the web.", {"query": "Search query"}),
    _t("fetch_url", "Download a web page and read its text (works without the browser; good for official sites).", {"url": "Page URL"}),
_t(
    "browser_open",
    "Open a website and return its visible page text, including table data. "
    "Use that text directly if it contains the requested information.",
    {"url": "URL"},
),

_t(
    "browser_text",
    "Read visible text from the current page. "
    "Use when the previous browser result did not include the needed text.",
    {},
    []
),

_t(
    "browser_elements",
    "Inspect links, buttons and inputs on the current page. "
    "Use this to find navigation elements.",
    {},
    []
),
    _t("browser_click", "Click an element by CSS selector or visible text.", {"target": "Selector or text"}),
    _t("browser_fill", "Type into a field by selector, label or placeholder.", {"target": "Field", "value": "Text"}),
    _t("remember", "Save a lasting fact about the user.", {"fact": "The fact"}),

]
PARAMETERS = {schema["function"]["name"]: schema["function"]["parameters"] for schema in SCHEMAS}
