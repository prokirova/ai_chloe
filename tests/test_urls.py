import http.server
import threading

import pytest

from chloe.tools import Tools, normalize_url


@pytest.mark.parametrize("raw, expected", [
    ("[https://docs.python.org/3/library/asyncio.html](https://docs.python.org/3/library/asyncio.html)",
     "https://docs.python.org/3/library/asyncio.html"),
    ("[Python docs](https://docs.python.org/3/)", "https://docs.python.org/3/"),
    ("<https://example.com/x>", "https://example.com/x"),
    ("`https://example.com/x`", "https://example.com/x"),
    ('"https://example.com/x"', "https://example.com/x"),
    ("https://example.com/x.", "https://example.com/x"),
    ("(https://example.com/x)", "https://example.com/x"),
    ("https://en.wikipedia.org/wiki/Python_(programming_language)",
     "https://en.wikipedia.org/wiki/Python_(programming_language)"),
    ("docs.python.org/3/", "https://docs.python.org/3/"),
    ("  http://example.com  ", "http://example.com"),
    ("", ""),
])
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected


def test_blocked_sites_are_filtered_before_search_or_navigation(monkeypatch):
    import ddgs

    class Search:
        def __init__(self, **kwargs):
            pass

        def text(self, *args, **kwargs):
            return [
                {"href": "https://ua.tribuna.com/football/", "title": "Blocked", "body": "Do not return"},
                {"href": "https://example.org/", "title": "Allowed", "body": "Return"},
            ]

    monkeypatch.setattr(ddgs, "DDGS", Search)
    tools = Tools()
    monkeypatch.setattr(tools.browser, "_ensure", lambda: pytest.fail("Blocked URL launched browser"))
    assert "example.org" in tools.web_search("schedule")
    assert "ua.tribuna.com" not in tools.web_search("schedule")
    for url in ("https://news.example.ua./", "https://ua.tribuna.com/", "https://site.укр/"):
        assert "blocked" in tools.fetch_url(url)
        assert "blocked" in tools.browser_open(url)


def test_search_fallback_decodes_and_filters_redirected_results(monkeypatch):
    import ddgs
    import chloe.tools as tools_module

    def timeout(**kwargs):
        raise TimeoutError()

    html = """<html><body><table>
        <tr><td><a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fnews.example.ua">Blocked</a></td></tr>
        <tr><td class="result-snippet">Ignore this.</td></tr>
        <tr><td><a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Ftest&amp;rut=123">Title</a></td></tr>
        <tr><td class="result-snippet">Строка <b>выдачи</b></td></tr>
        </table></body></html>"""
    monkeypatch.setattr(ddgs, "DDGS", timeout)
    monkeypatch.setattr(tools_module, "_http_get", lambda url, timeout: (url, "utf-8", html.encode()))
    assert Tools().web_search("query") == "Title\nhttps://example.org/test\nСтрока выдачи"


class _Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"<html><body><h1>asyncio</h1><p>asyncio is a library to write concurrent code.</p></body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_fetch_url_accepts_a_markdown_link(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    server = http.server.HTTPServer(("127.0.0.1", 0), _Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        text = Tools().fetch_url(f"[{url}]({url})")
    finally:
        server.shutdown()

    assert "asyncio is a library to write concurrent code" in text


def test_fetch_url_does_not_follow_redirect_to_blocked_site(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class Redirect(_Page):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "https://ua.tribuna.com/")
            self.end_headers()

    with http.server.HTTPServer(("127.0.0.1", 0), Redirect) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with pytest.raises(PermissionError, match="blocked"):
                Tools().fetch_url(f"http://127.0.0.1:{server.server_port}/")
        finally:
            server.shutdown()


PAGE_WITH_LINKS = """<html><body>
<nav><a href="/nav-only">Navigation link</a></nav>
<h1>asyncio</h1>
<p>asyncio is a library. See <a href="asyncio-eventloop.html#loop">event loops</a> and
<a href="https://docs.python.org/3/library/asyncio-task.html">Tasks</a>,
<a href="javascript:void(0)">bad</a>, <a href="#top">top</a>, <a href="asyncio-eventloop.html#loop">event loops again</a>.</p>
</body></html>"""


class _LinkPage(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(PAGE_WITH_LINKS.encode())

    def log_message(self, *args):
        pass


def test_fetch_url_lists_real_absolute_links(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    server = http.server.HTTPServer(("127.0.0.1", 0), _LinkPage)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        out = Tools().fetch_url(base + "/library/asyncio.html")
    finally:
        server.shutdown()

    assert "asyncio is a library" in out
    assert "LINKS ON THIS PAGE" in out
    assert f"event loops -> {base}/library/asyncio-eventloop.html#loop" in out   # relative link made absolute
    assert "Tasks -> https://docs.python.org/3/library/asyncio-task.html" in out
    assert "nav-only" not in out                  # navigation before the <h1> is skipped
    assert "javascript:" not in out and "top ->" not in out
    assert out.count("asyncio-eventloop.html#loop") == 1   # no duplicates
