"""Read public search results and isolated source pages without personal cookies."""

import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlsplit

from . import execution


def _check_destination(url):
    dest = urlsplit(url)
    if (dest.scheme not in {"https", "http"} or not dest.hostname or dest.username is not None
            or "\\" in url or not url.isprintable() or any(ch.isspace() for ch in url)):
        raise ValueError("Нужен адрес публичной веб-страницы.")
    addresses = socket.getaddrinfo(dest.hostname, dest.port or 443, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global for row in addresses):
        raise PermissionError("Адрес локальной сети недоступен для поиска.")


def search_html(url, timeout):
    """Fetch the search engine's static HTML without launching a browser."""
    import httpx

    execution.check()
    _check_destination(url)
    with httpx.stream("GET", url, headers={"User-Agent": "ChloeDesktop/0.6.0"},
                      timeout=timeout, trust_env=False, follow_redirects=False) as response:
        if response.status_code != 200:
            raise OSError(f"HTTP {response.status_code}")
        body = bytearray()
        for chunk in response.iter_bytes(65536):
            execution.check()
            body.extend(chunk)
            if len(body) >= 1_500_000:
                break
        return body.decode(response.encoding or "utf-8", errors="replace")


def read(url, timeout):
    """Run on the job's own thread. Never use a user's existing browser profile."""
    from playwright.sync_api import Error, sync_playwright

    execution.check()
    _check_destination(url)
    problem = ""
    requested = False
    try:
        with sync_playwright() as pw:
            channel = None if Path(pw.chromium.executable_path).exists() else "chrome"
            browser = pw.chromium.launch(headless=True, channel=channel, chromium_sandbox=True)
            try:
                context = browser.new_context(java_script_enabled=False, service_workers="block",
                                              accept_downloads=False)
                page = context.new_page()

                def navigate(route):
                    nonlocal requested, problem
                    if (requested or not route.request.is_navigation_request()
                            or route.request.frame != page.main_frame or route.request.method != "GET"):
                        return route.abort()
                    requested = True
                    try:
                        # Do not let the source redirect to an unchecked destination.
                        response = route.fetch(url=url, max_redirects=0, timeout=timeout * 1000)
                        if 300 <= response.status < 400:
                            problem = "Страница перенаправляет на другой адрес. Выберите другой источник."
                        elif not response.ok:
                            problem = f"HTTP {response.status}"
                        elif response.headers.get("content-disposition", "").lower().startswith("attachment"):
                            problem = "Скачивание файлов при поиске отключено."
                        else:
                            return route.fulfill(
                                body=response.body()[:1_500_000],
                                headers={"content-type": response.headers.get("content-type", "text/html"),
                                         "content-security-policy": "default-src 'none'; base-uri 'none'"},
                            )
                    except Error:
                        problem = "Не удалось получить страницу в браузере."
                    route.abort()

                context.route("**/*", navigate)
                page.goto(url, wait_until="domcontentloaded", timeout=(timeout + 2) * 1000)
                return page.content()
            finally:
                browser.close()
    except Error as exc:
        if "executable" in str(exc).casefold() or "not found" in str(exc).casefold():
            problem = "Не найден Chromium для Playwright или Google Chrome."
        raise OSError(problem or "Не удалось открыть страницу в браузере.") from None
