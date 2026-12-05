"""Tools the agent can call. Anything risky asks for confirmation first."""
import re
import subprocess
from pathlib import Path

from . import apps, memory
from .desktop import Desktop
from .config import BLOCKED, HOME, WORKDIR

RISKY_CLICK = re.compile(r"\b(buy|order|pay|purchase|checkout|submit|send|confirm|book|reserve|delete|apply)\b", re.I)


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
        if not label or not link.startswith("http") or link in seen:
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


def _safe_path(p: str) -> Path:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = WORKDIR / path
    path = path.resolve()
    if Path.home() not in path.parents and path != Path.home():
        raise PermissionError("Only paths inside your home folder are allowed.")
    s = str(path)
    if any(b in s for b in BLOCKED):
        raise PermissionError("That path is blocked for safety.")
    return path


class Browser:
    """Its own Chrome profile: your normal tabs and passwords are never visible to it."""

    def __init__(self):
        self.pw = self.ctx = self.page = None

    def _ensure(self):
        if self.page:
            return
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        try:
            self.ctx = self.pw.chromium.launch_persistent_context(
                str(HOME / "browser-profile"), headless=False, viewport={"width": 1280, "height": 800}
            )
        except Exception as e:
            self.pw.stop()
            self.pw = None
            raise RuntimeError(
                "The agent's browser is not installed. Tell the user to run in Terminal: "
                "python -m playwright install chromium  (then restart). Meanwhile use fetch_url instead. "
                f"Details: {str(e)[:120]}"
            )
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()

    def open(self, url):
        self._ensure()

        url = normalize_url(url)

        self.page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=30000
        )

        try:
            self.page.wait_for_load_state(
                "networkidle",
                timeout=5000
            )
        except Exception:
            pass

        title = self.page.title()

        try:
            content = self.page.locator("body").inner_text(
                timeout=5000
            )[:6000]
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

            self.page.wait_for_timeout(1500)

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
                    content = locator.inner_text(timeout=5000).strip()

                    if len(content) > 1000:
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

        return (
            f"Clicked: {target}\n"
            f"Current URL: {self.page.url}\n"
            f"PAGE CONTENT:\n{self.text()}"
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
                return f"Filled '{target}'"
            except Exception:
                continue
        return f"Could not find a field matching '{target}'"

    def current(self):
        return self.page.url if self.page else "(no page open)"


class Tools:
    def __init__(self):
        self.confirm = lambda q: False
        self.browser = Browser()
        self.desktop = Desktop()

    # ---- files ----
    def list_dir(self, path=".", **kw):
        if not path or path.strip().lower() in ("workspace", "workdir", "working folder", "work folder"):
            path = "."
        p = _safe_path(path)
        if not p.exists():
            return f"Error: {p} does not exist. The working folder is {WORKDIR}."
        return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())[:200]) or "(empty)"

    def read_file(self, path):
        return _safe_path(path).read_text(errors="replace")[:8000]


    def write_file(self, path=None, content=None, **kw):
        """Create or overwrite a file after explicit confirmation."""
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

        exists = p.exists()
        action = "OVERWRITE existing file" if exists else "CREATE new file"

        preview = content[:300] + ("..." if len(content) > 300 else "")
        question = (
            f"{action}:\n{p}\n"
            f"({len(content)} chars)\n---\n{preview}"
        )

        if not self.confirm(question):
            return f"User declined. File was not changed: {p}"

        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

        return f"File {'overwritten' if exists else 'created'}: {p}"


    def append_file(self, path=None, content=None, **kw):
        """Append text to an existing file after explicit confirmation."""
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

        preview = content[:300] + ("..." if len(content) > 300 else "")

        question = (
            f"APPEND to existing file:\n{p}\n"
            f"({len(content)} chars)\n---\n{preview}"
        )

        if not self.confirm(question):
            return f"User declined. File was not changed: {p}"

        with p.open("a", encoding="utf-8") as file:
            file.write(content)

        return f"Text appended to: {p}"


    # ---- shell ----
    def run_shell(self, command):
        if not self.confirm(f"Run shell command in {WORKDIR}:\n$ {command}"):
            return "User declined."
        try:
            r = subprocess.run(command, shell=True, cwd=WORKDIR, capture_output=True, text=True, timeout=90)
        except subprocess.TimeoutExpired:
            return "Command timed out after 90s."
        return (f"exit={r.returncode}\n{r.stdout}\n{r.stderr}")[:4000]

    # ---- web ----
    def web_search(self, query=None, **kw):
        query = query or kw.get("q") or kw.get("text")
        if not query:
            return "Error: web_search needs 'query'."
        from ddgs import DDGS
        errors = []
        for backend in ("auto", "duckduckgo", "bing", "brave"):
            try:
                res = DDGS(timeout=8).text(query, max_results=6, backend=backend)
                if res:
                    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in res)
            except Exception as e:
                errors.append(f"{backend}: {str(e)[:70]}")
        return (
            "SEARCH FAILED (" + "; ".join(errors) + "). Tell the user web search is unavailable right now "
            "(a VPN or network problem is likely). Do NOT answer current facts from memory. "
            "You may try fetch_url on an official site instead."
        )

    def fetch_url(self, url=None, **kw):
        """Download a web page and return its plain text plus its links (no browser needed)."""
        import html as _html
        import urllib.request
        from urllib.parse import urljoin
        url = url or kw.get("link") or kw.get("page")
        if not url:
            return "Error: fetch_url needs 'url'."
        url = normalize_url(url)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh) DaveLocal"})
        with urllib.request.urlopen(req, timeout=15) as r:
            charset = r.headers.get_content_charset() or "utf-8"
            final_url = r.geturl()
            raw = r.read(1_500_000).decode(charset, "replace")
        raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
        text = _html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))
        text = re.sub(r"\s+", " ", text).strip()[:6500]
        return text + _links_section(raw, final_url)

    def browser_open(self, url):
        return self.browser.open(url)

    def browser_text(self):
        return self.browser.text()

    def browser_elements(self):
        return self.browser.elements()

    def browser_click(self, target):
        if RISKY_CLICK.search(target) and not self.confirm(
            f"About to click '{target}' on {self.browser.current()}. Allow?"
        ):
            return "User declined."
        return self.browser.click(target)

    def browser_fill(self, target, value):
        return self.browser.fill(target, value)

    # ---- apps ----
    def open_app(self, name=None, **kw):
        name = name or kw.get("app") or kw.get("app_name") or kw.get("application") or kw.get("program")
        return apps.open_app(name)

    def list_apps(self, filter="", **kw):
        return apps.list_apps(filter or kw.get("query") or kw.get("name") or "")

    # ---- desktop (Windows) ----
    def screen_read(self, window="", question="", **kw):
        return self.desktop.screen_read(window or kw.get("name") or kw.get("app") or "", question)

    def list_windows(self, **kw):
        return self.desktop.list_windows()

    def switch_window(self, name=None, **kw):
        name = name or kw.get("window") or kw.get("app") or kw.get("title")
        if not name:
            return "Error: switch_window needs 'name'."
        return self.desktop.switch_window(name)

    def close_app(self, name=None, force="false", **kw):
        name = name or kw.get("app") or kw.get("window") or kw.get("app_name")
        if not name:
            return "Error: close_app needs 'name'."
        return self.desktop.close_app(name, force, confirm=self.confirm)

    def click(self, target=None, button="left", double="false", **kw):
        target = target if target is not None else kw.get("item") or kw.get("text") or kw.get("number")
        return self.desktop.click(target, button, double, confirm=self.confirm)

    def type_text(self, text=None, enter="false", window="", **kw):
        text = text if text is not None else kw.get("content") or kw.get("value")
        return self.desktop.type_text(text, kw.get("press_enter", enter), window)

    def press_keys(self, keys=None, window="", **kw):
        return self.desktop.press_keys(keys or kw.get("key") or kw.get("hotkey") or kw.get("combo"), window)

    def scroll(self, direction="down", amount="5", window="", **kw):
        return self.desktop.scroll(direction, amount, window)

    # ---- memory ----
    def remember(self, fact):
        memory.remember(fact)
        return "Saved."


def _t(name, desc, props=None, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in (props or {}).items()},
                "required": required or list((props or {}).keys()),
            },
        },
    }


SCHEMAS = [
    _t("list_dir", "List files in a folder.", {"path": "Folder path. Leave empty or use . for the working folder"}, []),
    _t("read_file", "Read a text file.", {"path": "File path"}),
    _t("write_file", "Create a NEW file, or replace the ENTIRE contents of an existing one (asks the user).", {"path": "File path", "content": "Full file content"}),
    _t("append_file", "Add text to the END of an existing file, keeping what is already there (asks the user).", {"path": "Existing file path", "content": "Text to append"}),
    _t("run_shell", "Run a shell command on the user's computer (asks the user).", {"command": "Command to run"}),
    _t("open_app", "Open (launch) an application installed on the user's computer, e.g. 'notepad', 'chrome', 'telegram', 'блокнот'.",
       {"name": "Application name as the user said it"}),
    _t("list_apps", "List installed applications that open_app can launch. Use it when open_app did not find an app.",
       {"filter": "Optional part of the name, e.g. 'office'"}, []),
    _t("screen_read", "LOOK at the computer screen: brings the app window to the front and returns its title and the "
       "numbered text/buttons visible in it. Call it before acting in any app and after every click/typing.",
       {"window": "Optional window/app name, e.g. 'steam'. Empty = the app the user is looking at",
        "question": "Optional question about the screen"}, []),
    _t("list_windows", "List the open windows on the computer.", {}, []),
    _t("switch_window", "Bring an open window to the front.", {"name": "Window title or app name"}),
    _t("close_app", "Close a program (like pressing its X). force=true quits it completely (asks the user).",
       {"name": "App or window name", "force": "true or false (default false)"}, ["name"]),
    _t("click", "Click on the screen in the current app window.",
       {"target": "Item number from screen_read (e.g. '7'), the visible text (e.g. 'Library'), or 'x,y'",
        "button": "left (default) or right", "double": "true for double-click"}, ["target"]),
    _t("type_text", "Type text into the focused field of the current app window (click the field first).",
       {"text": "Text to type", "enter": "true to press Enter after typing",
        "window": "Optional window/app name"}, ["text"]),
    _t("press_keys", "Press keys or shortcuts in the current app window, e.g. 'ctrl+t', 'alt+f4', 'enter', 'tab tab enter'.",
       {"keys": "Keys", "window": "Optional window/app name"}, ["keys"]),
    _t("scroll", "Scroll the current app window.", {"direction": "up or down", "amount": "Wheel steps, default 5",
       "window": "Optional window/app name"}, []),
    _t("web_search", "Search the web.", {"query": "Search query"}),
    _t("fetch_url", "Download a web page and read its text (works without the browser; good for official sites).", {"url": "Page URL"}),
_t(
    "browser_open",
    "Open a website and return its visible page content. "
    "Opening a page is not enough if the user requested information extraction.",
    {"url": "URL"},
),

_t(
    "browser_text",
    "Read visible text from the current page. "
    "Use this to extract information after opening a website or navigating.",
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