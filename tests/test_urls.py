import http.server
import threading

import pytest

from dave.tools import Tools, normalize_url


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
