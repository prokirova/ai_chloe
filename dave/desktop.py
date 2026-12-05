"""Desktop control on Windows: see what is on screen, switch / close windows, click, type, press keys.

How the agent "sees": the text of the app window is read with Windows UI Automation (buttons, fields,
labels) and with the OCR built into Windows (any text drawn on screen, e.g. Steam or games).
Optionally a vision model in Ollama describes the screenshot (DAVE_VISION_MODEL=qwen2.5vl:7b).

Extra packages (Windows only):  pip install -r requirements-desktop.txt
Safety: move the mouse into a screen corner to abort a running action (pyautogui fail-safe).
"""
import asyncio
import ctypes
import difflib
import os
import platform
import re
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

from . import apps
from .config import HOME

IS_WIN = platform.system() == "Windows"
VISION_MODEL = os.getenv("DAVE_VISION_MODEL", "")
MAX_ITEMS = int(os.getenv("DAVE_SCREEN_ITEMS", "70"))  # how many screen elements the model is shown
SHOT = HOME / "screen.png"

# Clicking things with these words asks the user first (like browser_click does).
RISKY = re.compile(
    r"\b(buy|order|pay|purchase|checkout|submit|send|confirm|delete|remove|uninstall|book|reserve|"
    r"log ?out|sign ?out)\b|куп|оплат|заказ|отправ|подтвер|удал|оформ",
    re.I,
)
# Never force-kill these.
PROTECTED = {"explorer.exe", "csrss.exe", "winlogon.exe", "dwm.exe", "svchost.exe", "lsass.exe",
             "services.exe", "smss.exe", "wininit.exe", "system", "registry"}
KEEP_UIA = {"Button", "MenuItem", "Hyperlink", "TabItem", "ListItem", "Edit", "CheckBox", "RadioButton",
            "ComboBox", "TreeItem", "Text", "SplitButton", "MenuBar", "Menu"}
KEY_NAMES = {"control": "ctrl", "escape": "esc", "return": "enter", "windows": "win", "cmd": "win",
             "del": "delete", "pgup": "pageup", "pgdn": "pagedown", "ins": "insert", "spacebar": "space",
             "ентер": "enter", "энтер": "enter", "пробел": "space", "таб": "tab", "эскейп": "esc"}

Win = namedtuple("Win", "hwnd title proc pid minimized")
Item = namedtuple("Item", "kind text x y words")  # words: [(text, x, y, w, h)] for OCR lines

if IS_WIN:
    from ctypes import wintypes

    user32, kernel32, dwmapi = ctypes.windll.user32, ctypes.windll.kernel32, ctypes.windll.dwmapi
    try:  # real pixels everywhere, so screenshots and clicks use the same coordinates
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindow.restype = wintypes.HWND
    user32.GetWindow.argtypes = [wintypes.HWND, ctypes.c_uint]
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    for _f in ("IsWindowVisible", "IsIconic", "IsWindow", "SetForegroundWindow", "BringWindowToTop",
               "GetWindowTextLengthW"):
        getattr(user32, _f).argtypes = [wintypes.HWND]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.PostMessageW.argtypes = [wintypes.HWND, ctypes.c_uint, wintypes.WPARAM, wintypes.LPARAM]
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    _ENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def _need():
    if not IS_WIN:
        raise RuntimeError("Desktop control works only on Windows.")
    try:
        import mss  # noqa: F401
        import psutil  # noqa: F401
        import pyautogui
        import pyperclip  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            f"Desktop control needs extra packages (missing: {e.name}). "
            "Tell the user to run: pip install -r requirements-desktop.txt"
        )
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.05
    return pyautogui


_norm = apps._norm
_own = None


def _own_pids():
    """D.A.V.E.'s own process and its parents (the terminal it runs in): never targeted or killed."""
    global _own
    if _own is None:
        import psutil
        p = psutil.Process()
        _own = {p.pid} | {a.pid for a in p.parents()}
    return _own


def _proc_name(pid):
    import psutil
    try:
        return psutil.Process(pid).name()
    except Exception:
        return "?"


def _windows():
    """Visible top-level app windows, topmost first."""
    found = []

    def cb(h, _):
        try:
            if not h or not user32.IsWindowVisible(h) or user32.GetWindow(h, 4):  # 4 = GW_OWNER (dialogs, popups)
                return True
            if user32.GetWindowLongW(h, -20) & 0x80:  # WS_EX_TOOLWINDOW
                return True
            cloaked = ctypes.c_int(0)
            dwmapi.DwmGetWindowAttribute(h, 14, ctypes.byref(cloaked), 4)  # hidden UWP windows
            if cloaked.value:
                return True
            n = user32.GetWindowTextLengthW(h)
            if not n:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(h, buf, n + 1)
            title = buf.value.strip()
            if not title or title == "Program Manager":
                return True
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
            found.append(Win(h, title, _proc_name(pid.value), pid.value, bool(user32.IsIconic(h))))
        except Exception:
            pass
        return True

    user32.EnumWindows(_ENUM(cb), 0)
    return found


def _rect(hwnd):
    r = wintypes.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(r), ctypes.sizeof(r)) != 0:  # 9 = real frame bounds
        user32.GetWindowRect(hwnd, ctypes.byref(r))
    # keep inside the virtual screen (all monitors)
    vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
    vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
    left, top = max(r.left, vx), max(r.top, vy)
    right, bottom = min(r.right, vx + vw), min(r.bottom, vy + vh)
    return left, top, max(0, right - left), max(0, bottom - top)


def _focus(hwnd):
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    fg = user32.GetForegroundWindow()
    if fg == hwnd:
        return True
    cur = kernel32.GetCurrentThreadId()
    fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    if fg_thread:
        user32.AttachThreadInput(fg_thread, cur, True)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    if fg_thread:
        user32.AttachThreadInput(fg_thread, cur, False)
    time.sleep(0.25)
    if user32.GetForegroundWindow() != hwnd:  # Windows refused: the Alt-key trick unlocks it
        user32.keybd_event(0x12, 0, 0, 0)
        user32.keybd_event(0x12, 0, 2, 0)
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.25)
    return user32.GetForegroundWindow() == hwnd


def _score(query, w: Win):
    title, proc = _norm(w.title), _norm(w.proc).removesuffix(".exe")
    best = 0
    keys = {_norm(query).removesuffix(".exe")}
    alias = apps.ALIASES.get(_norm(query))
    if alias and not alias.endswith(":"):
        keys.add(_norm(alias).removesuffix(".exe"))
    for k in keys:
        if not k:
            continue
        if k in (title, proc):
            s = 100
        elif proc.startswith(k) or title.startswith(k):
            s = 85
        elif k in proc or k in title:
            s = 70
        else:
            s = int(50 * max(difflib.SequenceMatcher(None, k, proc).ratio(),
                             difflib.SequenceMatcher(None, k, title).ratio()))
        best = max(best, s)
    return best


def _find(query, wins):
    scored = [(_score(query, w), -i, w) for i, w in enumerate(wins)]
    scored = [s for s in scored if s[0] >= 40]
    return max(scored)[2] if scored else None


def _describe_windows(wins, limit=10):
    return "; ".join(f"'{w.title[:50]}' ({w.proc}{', minimized' if w.minimized else ''})" for w in wins[:limit])


# ---------------------------------------------------------------- reading the screen

def _uia_items(hwnd, box, budget=2.5):
    """Named controls of the window via UI Automation (optional: needs pywinauto)."""
    try:
        from pywinauto.uia_element_info import UIAElementInfo
    except ImportError:
        return []
    left, top, width, height = box
    out, deadline = [], time.time() + budget
    try:
        queue = [(UIAElementInfo(int(hwnd)), 0)]
    except Exception:
        return []
    while queue and time.time() < deadline and len(out) < 250:
        el, depth = queue.pop(0)
        try:
            kids = el.children()
        except Exception:
            continue
        for k in kids:
            if depth < 25:
                queue.append((k, depth + 1))
            try:
                ct, name = k.control_type, (k.name or "").strip()
                if ct not in KEEP_UIA or not name or len(name) > 120 or k._element.CurrentIsOffscreen:
                    continue
                r = k.rectangle
                cx, cy = (r.left + r.right) // 2, (r.top + r.bottom) // 2
                if r.right - r.left < 2 or not (left <= cx < left + width and top <= cy < top + height):
                    continue
                out.append(Item(ct.lower(), name, cx, cy, None))
            except Exception:
                continue
    return out


def _screenshot(box):
    """Grab the window area, save it for OCR/vision. Returns the scale used (OCR max size is limited)."""
    import mss
    from PIL import Image
    left, top, width, height = box
    with mss.mss() as s:
        raw = s.grab({"left": left, "top": top, "width": width, "height": height})
    img = Image.frombytes("RGB", raw.size, raw.rgb)
    scale = min(2.0, 2500 / max(width, height))  # small UI text is read better when enlarged
    if abs(scale - 1) > 0.05:
        img = img.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS)
    img.save(SHOT)
    return scale


async def _ocr_async(path):
    from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapDecoder, BitmapPixelFormat
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage import FileAccessMode, StorageFile
    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise RuntimeError("Windows OCR has no language installed")
    f = await StorageFile.get_file_from_path_async(path)
    stream = await f.open_async(FileAccessMode.READ)
    decoder = await BitmapDecoder.create_async(stream)
    bmp = await decoder.get_software_bitmap_async(BitmapPixelFormat.BGRA8, BitmapAlphaMode.PREMULTIPLIED)
    result = await engine.recognize_async(bmp)
    lines = []
    for line in result.lines:
        lines.append([(w.text, w.bounding_rect.x, w.bounding_rect.y, w.bounding_rect.width, w.bounding_rect.height)
                      for w in line.words])
    return lines


_ocr_pool = ThreadPoolExecutor(1)  # own thread: WinRT and UI Automation want different COM settings


def _ocr_items(box, scale):
    try:
        lines = _ocr_pool.submit(lambda: asyncio.run(_ocr_async(str(SHOT.resolve())))).result(timeout=30)
    except ImportError:
        return None
    except Exception as e:
        print(f"[desktop] OCR failed: {e}", flush=True)
        return None
    left, top = box[0], box[1]
    out = []
    for words in lines:
        if not words:
            continue
        abs_words = [(t, left + x / scale, top + y / scale, w / scale, h / scale) for t, x, y, w, h in words]
        text = " ".join(t for t, *_ in abs_words)
        x0 = min(x for _, x, _, _, _ in abs_words)
        x1 = max(x + w for _, x, _, w, _ in abs_words)
        y0 = min(y for _, _, y, _, _ in abs_words)
        y1 = max(y + h for _, _, y, _, h in abs_words)
        out.append(Item("text", text, int((x0 + x1) / 2), int((y0 + y1) / 2), abs_words))
    return out


def _vision(question):
    try:
        import ollama
        prompt = ("This is a screenshot of an app window on the user's PC. In 3-5 short sentences: which app and "
                  "which screen/page it is, whether the user is logged in, any dialog/error, the main buttons. ")
        if question:
            prompt += f"Also answer: {question}"
        r = ollama.chat(model=VISION_MODEL, messages=[{"role": "user", "content": prompt, "images": [str(SHOT)]}],
                        keep_alive="5m")
        return (r.message.content or "").strip()[:900]
    except Exception as e:
        return f"(vision model failed: {str(e)[:120]})"


def _merge(uia, ocr):
    items = list(uia)
    for o in ocr or []:
        n = _norm(o.text)
        if any(_norm(u.text) == n and abs(u.x - o.x) < 60 and abs(u.y - o.y) < 30 for u in uia):
            continue  # already known from UI Automation
        items.append(o)
    items.sort(key=lambda i: (i.y // 12, i.x))  # reading order: top to bottom, left to right
    return items[:MAX_ITEMS]


def _locate(query, items):
    """Find an item by its visible text; for OCR lines point at the matching words, not the line centre."""
    q = _norm(query)
    if not q:
        return None
    best = None
    for it in items:
        t = _norm(it.text)
        score = 100 if t == q else 80 if t.startswith(q) else 60 if q in t else 0
        if not score:
            continue
        x, y, label = it.x, it.y, it.text
        if it.words and t != q:
            ws = it.words
            run = next((ws[i:i + n] for n in range(1, len(ws) + 1) for i in range(len(ws) - n + 1)
                        if q in _norm(" ".join(w[0] for w in ws[i:i + n]))), None)  # shortest run of words
            if run:
                x = int((min(w[1] for w in run) + max(w[1] + w[3] for w in run)) / 2)
                y = int((min(w[2] for w in run) + max(w[2] + w[4] for w in run)) / 2)
                label = " ".join(w[0] for w in run)
        cand = (score, -len(t), it.kind != "text", x, y, label)
        if best is None or cand > best:
            best = cand
    return (best[3], best[4], best[5]) if best else None


def guess_window(text):
    """The open app window the user's request talks about ('зайди в мой профиль steam' -> Steam), or None."""
    if not IS_WIN:
        return None
    tokens = set()
    for t in re.findall(r"[\w+#]+", _norm(text)):
        if len(t) >= 3:
            tokens.add(t)
            alias = apps.ALIASES.get(t)
            if alias and not alias.endswith(":"):
                tokens.add(_norm(alias).removesuffix(".exe"))
    own = _own_pids()
    for w in _windows():  # topmost first
        if w.pid in own:
            continue
        title_words = set(re.findall(r"[\w+#]+", _norm(w.title)))
        proc = _norm(w.proc).removesuffix(".exe")
        if any(t in title_words or proc.startswith(t) for t in tokens):
            return w
    return None


# ---------------------------------------------------------------- the tools

class Desktop:
    def __init__(self):
        self.reset()

    def reset(self):
        """Called at the start of every user request: forget the previous target window."""
        self.target = None
        self.items = []

    # which window are we working with?
    def _target_window(self, name=""):
        wins = _windows()
        own = _own_pids()
        if name:
            w = _find(name, [w for w in wins if w.pid not in own])
            if not w:
                raise LookupError(f"No open window matches '{name}'. Open windows: {_describe_windows(wins)}. "
                                  "If the app is not running, use open_app.")
            return w
        if self.target and user32.IsWindow(self.target.hwnd):
            return self.target
        for w in wins:  # the app the user looks at: topmost window that is not D.A.V.E.'s own terminal
            if w.pid not in own and not w.minimized:
                return w
        raise LookupError("No app window is open.")

    def _activate(self, name=""):
        w = self._target_window(name)
        _focus(w.hwnd)
        self.target = w
        return w

    def list_windows(self):
        _need()
        own = _own_pids()
        wins = [w for w in _windows() if w.pid not in own]
        if not wins:
            return "No app windows are open."
        return "Open windows (topmost first):\n" + "\n".join(
            f"- '{w.title}' ({w.proc}{', minimized' if w.minimized else ''})" for w in wins[:30])

    def switch_window(self, name):
        _need()
        w = self._target_window(name)
        ok = _focus(w.hwnd)
        self.target = w
        return f"Switched to '{w.title}' ({w.proc})." + ("" if ok else " (Windows may have only flashed it in the taskbar.)")

    def screen_read(self, window="", question=""):
        _need()
        w = self._activate(window)
        time.sleep(0.2)
        box = _rect(w.hwnd)
        if box[2] < 20 or box[3] < 20:
            return f"Window '{w.title}' is not visible on screen."
        uia = _uia_items(w.hwnd, box)
        scale = _screenshot(box)
        ocr = _ocr_items(box, scale)
        self.items = _merge(uia, ocr)
        others = [x for x in _windows() if x.pid not in _own_pids() and x.hwnd != w.hwnd]
        out = [f"ACTIVE WINDOW: '{w.title}' ({w.proc})"]
        if others:
            out.append(f"Other windows: {_describe_windows(others, 6)}")
        if VISION_MODEL:
            out.append("WHAT IS SHOWN: " + _vision(question))
        if not self.items:
            hint = " (install the OCR packages from requirements-desktop.txt)" if ocr is None else ""
            out.append(f"No readable text found in the window{hint}.")
        else:
            out.append("ON SCREEN (click by number or by text):")
            for i, it in enumerate(self.items, 1):
                kind = "" if it.kind == "text" else f"{it.kind} "
                out.append(f"[{i}] {kind}'{it.text[:90]}'")
        text = "\n".join(out)[:3700]
        return text + ("\nNEXT: choose the item that leads to the user's goal and call click with its number "
                       "(menus are often behind the user's name or avatar). Do not ask the user for things you can find here.")

    def click(self, target, button="left", double="false", confirm=lambda q: False):
        pyautogui = _need()
        target = str(target or "").strip().strip("'\"«»")
        if not target:
            return "Error: click needs 'target' (a number from screen_read, visible text, or 'x,y')."
        w = self._activate()
        m_num = re.fullmatch(r"\[?(\d+)\]?", target)
        m_xy = re.fullmatch(r"(-?\d+)\s*[,; ]\s*(-?\d+)", target)
        if m_num and not m_xy:
            n = int(m_num.group(1))
            if not self.items:
                return "Error: call screen_read first, then click by the number it shows."
            if not 1 <= n <= len(self.items):
                return f"Error: there is no item [{n}]; the last screen_read had {len(self.items)} items."
            it = self.items[n - 1]
            x, y, label = it.x, it.y, it.text
        elif m_xy:
            x, y, label = int(m_xy.group(1)), int(m_xy.group(2)), f"point {m_xy.group(1)},{m_xy.group(2)}"
        else:
            hit = _locate(target, self.items)
            if not hit:  # the screen may have changed: look again
                self.screen_read()
                hit = _locate(target, self.items)
            if not hit:
                close = difflib.get_close_matches(_norm(target), [_norm(i.text) for i in self.items], n=5, cutoff=0.4)
                hint = f" Similar: {', '.join(close)}." if close else ""
                return f"Error: '{target}' is not visible in '{w.title}'.{hint} Call screen_read to see what is there."
            x, y, label = hit
        if RISKY.search(label) and not confirm(f"Click '{label}' in '{w.title}'?"):
            return "User declined."
        _focus(w.hwnd)
        clicks = 2 if str(double).lower() in ("true", "1", "yes", "да") else 1
        btn = "right" if str(button).lower() in ("right", "правая", "правой") else "left"
        pyautogui.click(x, y, clicks=clicks, button=btn)
        time.sleep(0.7)
        self.items = []  # the screen has probably changed
        return f"Clicked '{label}' in '{w.title}'. Call screen_read to see the result."

    def type_text(self, text, enter="false", window=""):
        pyautogui = _need()
        import pyperclip
        if text is None or text == "":
            return "Error: type_text needs 'text'."
        w = self._activate(window)
        try:
            old = pyperclip.paste()
        except Exception:
            old = None
        pyperclip.copy(str(text))  # paste instead of typing: works with any keyboard layout and Cyrillic
        time.sleep(0.05)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.2)
        if str(enter).lower() in ("true", "1", "yes", "да"):
            pyautogui.press("enter")
            time.sleep(0.4)
        if old is not None:
            try:
                pyperclip.copy(old)
            except Exception:
                pass
        self.items = []
        return f"Typed {len(str(text))} characters into '{w.title}'" + (" and pressed Enter." if str(enter).lower() in ("true", "1", "yes", "да") else ".")

    def press_keys(self, keys, window=""):
        pyautogui = _need()
        combos = [c for c in re.split(r"[\s,]+", (keys or "").strip().lower()) if c]
        if not combos:
            return "Error: press_keys needs 'keys', e.g. 'ctrl+t', 'alt+tab', 'enter', 'tab tab enter'."
        parsed = []
        for combo in combos:
            parts = [KEY_NAMES.get(p, p) for p in combo.split("+") if p]
            bad = [p for p in parts if p not in pyautogui.KEYBOARD_KEYS]
            if bad:
                return f"Error: unknown key(s) {bad}. Use names like ctrl, alt, shift, win, enter, esc, tab, f5, a."
            parsed.append(parts)
        w = self._activate(window)
        for parts in parsed:
            pyautogui.hotkey(*parts) if len(parts) > 1 else pyautogui.press(parts[0])
            time.sleep(0.15)
        time.sleep(0.4)
        self.items = []
        return f"Pressed {keys} in '{w.title}'."

    def scroll(self, direction="down", amount="5", window=""):
        pyautogui = _need()
        w = self._activate(window)
        left, top, width, height = _rect(w.hwnd)
        try:
            n = max(1, min(int(amount), 50))
        except (TypeError, ValueError):
            n = 5
        sign = 1 if str(direction).lower() in ("up", "вверх") else -1
        pyautogui.moveTo(left + width // 2, top + height // 2)
        pyautogui.scroll(sign * n * 120)  # one wheel notch = 120
        time.sleep(0.4)
        self.items = []
        return f"Scrolled {'up' if sign > 0 else 'down'} in '{w.title}'."

    def close_app(self, name, force="false", confirm=lambda q: False):
        _need()
        import psutil
        wins = _windows()
        own = _own_pids()
        w = _find(name, wins)
        if not w:
            return f"Error: no open window matches '{name}'. Open windows: {_describe_windows([x for x in wins if x.pid not in own])}."
        if w.pid in own:
            return "Error: that is the window D.A.V.E. itself runs in, it will not be closed."
        proc = w.proc
        if str(force).lower() in ("true", "1", "yes", "да"):
            if proc.lower() in PROTECTED:
                return f"Error: {proc} is a system process and will not be killed."
            if not confirm(f"Force-quit {proc} ('{w.title}')? Unsaved data in it will be lost."):
                return "User declined."
            try:
                p = psutil.Process(w.pid)
                for c in p.children(recursive=True):
                    c.kill()
                p.kill()
            except psutil.NoSuchProcess:
                pass
            except Exception as e:
                return f"Error: could not quit {proc}: {e}"
            return f"Quit {proc} completely."
        same = [x for x in wins if x.pid == w.pid]
        for x in same:
            user32.PostMessageW(x.hwnd, 0x0010, 0, 0)  # WM_CLOSE: like pressing the X button
        time.sleep(1.5)
        left = [x for x in _windows() if x.pid == w.pid]
        if left:
            return (f"Asked '{w.title}' ({proc}) to close, but a window is still open - probably a "
                    "'save changes?' dialog. Call screen_read to see it.")
        if psutil.pid_exists(w.pid):
            return (f"Closed the window of {proc}, but the program keeps running in the background "
                    "(tray icon). To quit it completely call close_app with force=true.")
        return f"Closed {proc}."