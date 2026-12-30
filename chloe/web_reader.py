"""One navigation in an isolated browser. No cookies, scripts or follow-up requests."""

import ipaddress
import socket
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from . import execution


def _check_destination(url):
    dest = urlsplit(url)
    if (dest.scheme not in {"https", "http"} or not dest.hostname or dest.username is not None
            or "\\" in url or not url.isprintable() or any(ch.isspace() for ch in url)):
        raise ValueError("Нужен адрес публичной веб-страницы.")
    addresses = socket.getaddrinfo(dest.hostname, dest.port or 443, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global for row in addresses):
        raise PermissionError("Адрес локальной сети недоступен для поиска.")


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
                        # Do not let a redirect, a refresh or an embedded resource
                        # silently spend approval for a different URL.
                        response = route.fetch(url=url, max_redirects=0, timeout=timeout * 1000)
                        if 300 <= response.status < 400:
                            location = urljoin(url, response.headers.get("location", ""))
                            problem = f"Переадресация требует отдельного разрешения — {location}"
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
