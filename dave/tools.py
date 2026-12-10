"""Tools the agent can call. Anything risky asks for confirmation first."""
import re
import subprocess
from pathlib import Path

from . import apps, memory
from .desktop import Desktop
from .config import BLOCKED, HOME, WORKDIR

RISKY_CLICK = re.compile(r"\b(buy|order|pay|purchase|checkout|submit|send|confirm|book|reserve|delete|apply)\b", re.I)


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


def _http_get(url: str, timeout: int = 15, limit: int = 1_500_000):
    """Download a URL. Returns (final_url, content_type_charset, raw_bytes)."""
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh) DaveLocal"})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as r:
        return r.geturl(), r.headers.get_content_charset(), r.read(limit)


_BLOCK_END = r"</(?:p|div|li|ul|ol|section|table|h\d|blockquote|pre|dd|dt|caption|article|main)\s*>"


def _table_row(match):
    cells = re.findall(r"(?is)<t[dh]\b[^>]*>(.*?)</t[dh]\s*>", match.group(1))
    values = [" ".join(re.sub(r"(?s)<[^>]+>", " ", cell).split()) for cell in cells]
    return "\n" + " | ".join(values) + "\n"


def _page_text(raw_html: str, limit: int = 6500) -> str:
    """Readable text of a web page: the content, with tables kept as 'a | b | c' rows and menus/footers dropped.

    Plain tag stripping puts a site's whole navigation first, and the 6500-character limit then cuts off the data.
    """
    import html as _html
    h = re.sub(r"(?is)<(script|style|noscript|svg|iframe|template)\b.*?</\1>|<!--.*?-->", " ", raw_html)
    if "<html" not in h[:3000].lower() and "<body" not in h[:3000].lower():
        return re.sub(r"\s+", " ", _html.unescape(re.sub(r"(?s)<[^>]+>", " ", h))).strip()  # XML and other non-pages
    m = re.search(r"(?is)<(main|article)\b[^>]*>(.*)</\1>", h)
    if m and len(re.sub(r"<[^>]+>", "", m.group(2))) > 500:
        h = re.sub(r"(?is)<(nav|aside|form)\b.*?</\1>", " ", m.group(2))
    else:
        h = re.sub(r"(?is)<(nav|header|footer|aside|form)\b.*?</\1>", " ", h)
    h = re.sub(r"(?is)<h([1-6])\b[^>]*>(.*?)</h\1>",
               lambda x: "\n## " + re.sub(r"<[^>]+>", " ", x.group(2)) + "\n", h)
    h = re.sub(r"(?is)<tr\b[^>]*>(.*?)</tr\s*>", _table_row, h)
    h = re.sub(r"(?is)</t[dh]\s*>", " | ", h)
    h = re.sub(r"(?is)</tr\s*>", "\n", h)
    h = re.sub(rf"(?is)<br\s*/?>|{_BLOCK_END}", "\n", h)
    text = _html.unescape(re.sub(r"(?s)<[^>]+>", " ", h))
    lines, seen = [], set()
    for line in text.split("\n"):
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        line = re.sub(r"(?:\|\s*)+$", "", re.sub(r"(\|\s*){2,}", "| ", line)).strip()
        if line and line not in seen:  # repeated lines are noise
            seen.add(line)
            lines.append(line)
    if len("\n".join(lines)) > limit:  # does not fit: drop menu-like lines (short, no digits, not a heading/table row)
        lines = [ln for ln in lines if ln.startswith("## ") or "|" in ln or re.search(r"\d", ln) or len(ln) >= 25]
    return "\n".join(lines)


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

        response = self.page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=30000
        )
        if response is not None and response.status >= 400:
            return f"Error: browser received HTTP {response.status} for {self.page.url}"

        try:
            self.page.wait_for_load_state(
                "networkidle",
                timeout=5000
            )
        except Exception:
            pass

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
        file = _safe_path(path)
        try:
            return file.read_text(encoding="utf-8-sig")[:8000]
        except UnicodeDecodeError:
            return file.read_text(errors="replace")[:8000]

    # ---- tables ----

    def read_table(self, path, limit=20, **kw):
        """Read CSV/XLSX and return columns and the first N data rows."""
        import csv
        import json

        p = _safe_path(path)

        if not p.exists() or not p.is_file():
            return f"Error: table file does not exist: {p}"

        limit = max(1, min(int(limit), 100))

        if p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8-sig", newline="") as f:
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
                p,
                read_only=True,
                data_only=True,
            )

            try:
                worksheet = workbook.active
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
        """Create or overwrite a CSV/XLSX table after confirmation."""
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

        action = "OVERWRITE existing table" if p.exists() else "CREATE new table"
        question = (
            f"{action}:\n{p}\n"
            f"{len(rows)} rows, {len(columns)} columns\n"
            f"---\n{preview[:1000]}"
        )

        if not self.confirm(question):
            return f"User declined. Table was not changed: {p}"

        p.parent.mkdir(parents=True, exist_ok=True)

        if p.suffix.lower() == ".csv":
            with p.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                writer.writerows(rows)

        else:
            try:
                from openpyxl import Workbook
            except ImportError:
                return "Error: openpyxl is not installed."

            workbook = Workbook()
            worksheet = workbook.active
            worksheet.append(columns)

            for row in rows:
                worksheet.append([_cell(v) for v in row])

            workbook.save(p)
            workbook.close()

        return (
            f"Table created: {p}\n"
            f"Rows: {len(rows)}\n"
            f"Columns: {len(columns)}"
        )


    def write_cell(self, path, cell, value, sheet=None, **kw):
        """Write a value into one XLSX cell after confirmation."""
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
            wb = load_workbook(p)
            if sheet:
                if sheet not in wb.sheetnames:
                    return f"Error: sheet not found: {sheet}"
                ws = wb[sheet]
            else:
                ws = wb.active

            question = (
                f"WRITE CELL in {p}\n"
                f"Sheet: {ws.title}\n"
                f"Cell: {cell}\n"
                f"Value: {value!r}"
            )

            if not self.confirm(question):
                return f"User declined. Workbook was not changed: {p}"

            ws[cell] = value

            if isinstance(value, str) and value.startswith("="):
                wb.calculation.fullCalcOnLoad = True
                wb.calculation.forceFullCalc = True
                wb.calculation.calcMode = "auto"

            sheet_name = ws.title
            wb.save(p)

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
        """Write an Excel formula into one cell after confirmation."""
        import json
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

        try:
            wb = load_workbook(p)
            ws = wb[sheet] if sheet else wb.active

            question = (
                f"WRITE FORMULA in {p}\n"
                f"Sheet: {ws.title}\n"
                f"Cell: {cell}\n"
                f"Formula: {formula}"
            )

            if not self.confirm(question):
                wb.close()
                return "User declined. Workbook was not changed."

            ws[cell] = formula

            # Ask Excel/LibreOffice to recalculate on next opening.
            wb.calculation.fullCalcOnLoad = True
            wb.calculation.forceFullCalc = True
            wb.calculation.calcMode = "auto"

            wb.save(p)
            wb.close()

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

        try:
            wb = load_workbook(p)
            ws = wb[sheet] if sheet else wb.active

            formula = ws[source_cell].value

            if not isinstance(formula, str) or not formula.startswith("="):
                wb.close()
                return f"Error: {source_cell} does not contain a formula."

            preview = (
                f"Source: {source_cell}\n"
                f"Formula: {formula}\n"
                f"Target: {target_range}\n"
                f"Cells to fill: {cell_count}"
            )

            if not self.confirm(
                f"FILL FORMULA in {p}\nSheet: {ws.title}\n{preview}"
            ):
                wb.close()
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

            wb.save(p)
            wb.close()

            return (
                f"Formula filled successfully.\n"
                f"File: {p}\n"
                f"Sheet: {ws.title}\n"
                f"Range: {target_range}\n"
                f"Cells updated: {cell_count}"
            )
        except Exception as e:
            return f"Error filling formulas: {e}"

    def read_formulas(
        self, path, cell_range="A1:Z30", sheet=None, **kw
    ):
        """Read formulas and cached results from an XLSX range."""
        import json
        from openpyxl import load_workbook
        from openpyxl.utils.cell import range_boundaries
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
                return f"Error: sheet not found: {sheet_name}"

            formula_ws = formulas_wb[sheet_name]
            values_ws = values_wb[sheet_name]

            result = []

            for row in formula_ws[cell_range]:
                row_result = []

                for formula_cell in row:
                    value_cell = values_ws[formula_cell.coordinate]
                    formula = formula_cell.value

                    row_result.append({
                        "cell": formula_cell.coordinate,
                        "formula": (
                            formula
                            if isinstance(formula, str)
                            and formula.startswith("=")
                            else None
                        ),
                        "value": value_cell.value,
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
                results = [
                    f"{r['title']}\n{r['href']}\n{r['body']}"
                    for r in res or []
                    if re.match(r"https?://[^/\s?#]+", r.get("href") or "", re.I)
                ]
                if results:
                    return "\n\n".join(results)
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
        from urllib.error import HTTPError
        from urllib.parse import urljoin
        url = url or kw.get("link") or kw.get("page")
        if not url:
            return "Error: fetch_url needs 'url'."
        url = normalize_url(url)
        try:
            final_url, charset, body = _http_get(url)
        except HTTPError as exc:
            if exc.code != 403:
                raise
            return (
                f"Error: HTTP 403 Forbidden for {url}. "
                "If browser access is allowed for this task, use browser_open with the same URL."
            )
        raw = _decode(body, charset)
        raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
        text = _page_text(raw)[:6500]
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



SCHEMAS = [
    _t("list_dir", "List files in a folder.", {"path": "Folder path. Leave empty or use . for the working folder"}, []),
    _t("read_file", "Read a text file.", {"path": "File path"}),

    _t(
        "read_table",
        "Read a CSV or XLSX table. Return column names, total row count, "
        "and the first N data rows. Use this instead of read_file for spreadsheets.",
        {
            "path": "Path to CSV or XLSX file",
            "limit": {
                "type": "integer",
                "description": "Maximum number of data rows to return (1-100). Default 20.",
            },
        },
        ["path"],
    ),
    _t(
        "write_table",
        "Create or overwrite a CSV or XLSX table. Requires user confirmation. "
        "Pass columns as a list of strings and rows as a list of lists. "
        "Every row must contain exactly one value per column.",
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

    _t("write_file", "Create a NEW file, or replace the ENTIRE contents of an existing one (asks the user).", {"path": "File path", "content": "Full file content"}),

    _t(
        "write_cell",
        "Write a text value or number into one cell of an existing XLSX workbook. "
        "Preserves other cells and requires user confirmation. "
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
        "Requires user confirmation. Formula must start with =.",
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
        "Requires user confirmation. Source cell must be inside target range.",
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
        "Read formulas and cached results from an XLSX cell range.",
        {
            "path": "Path to XLSX workbook",
            "cell_range": "Range to inspect, e.g. A1:E20. Default A1:Z30.",
            "sheet": "Optional worksheet name",
        },
        ["path"],
    ),

    _t("append_file", "Add text to the END of an existing file, keeping what is already there (asks the user).", {"path": "Existing file path", "content": "Text to append"}),
    _t("run_shell", "Run a shell command on the user's computer (asks the user).", {"command": "Command to run"}),
    _t(
        "open_app",
        "Open an installed application on macOS or Windows. Use the exact or commonly known app name.",
        {"name": "Application name, in English or Russian"},
    ),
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
