"""Cross-platform desktop control for D.A.V.E. (Windows and macOS).

Features:
- List and activate application windows.
- Read controls and text using Windows UI Automation + OCR,
  or macOS Accessibility + Vision.
- Take screenshots and optionally describe them with an Ollama vision model.
- Click, type, press keys, scroll and close applications.

Install dependencies:
    pip install -r requirements-desktop.txt

macOS permissions:
    System Settings -> Privacy & Security -> Screen & System Audio Recording
    System Settings -> Privacy & Security -> Accessibility

Safety:
    Move the mouse to a screen corner to abort a running action.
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
IS_MAC = platform.system() == "Darwin"

VISION_MODEL = os.getenv("DAVE_VISION_MODEL", "")
MAX_ITEMS = int(os.getenv("DAVE_SCREEN_ITEMS", "70"))
SHOT = HOME / "screen.png"

RISKY = re.compile(
    r"\b(buy|order|pay|purchase|checkout|submit|send|confirm|delete|remove|"
    r"uninstall|book|reserve|log ?out|sign ?out)\b|"
    r"куп|оплат|заказ|отправ|подтвер|удал|оформ",
    re.I,
)

PROTECTED = {
    "explorer.exe", "csrss.exe", "winlogon.exe", "dwm.exe", "svchost.exe",
    "lsass.exe", "services.exe", "smss.exe", "wininit.exe", "system",
    "registry", "windowserver", "loginwindow", "kernel_task",
}

KEEP_UIA = {
    "Button", "MenuItem", "Hyperlink", "TabItem", "ListItem", "Edit",
    "CheckBox", "RadioButton", "ComboBox", "TreeItem", "Text",
    "SplitButton", "MenuBar", "Menu",
}

KEY_NAMES = {
    "control": "ctrl",
    "escape": "esc",
    "return": "enter",
    "del": "delete",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "ins": "insert",
    "spacebar": "space",
    "ентер": "enter",
    "энтер": "enter",
    "пробел": "space",
    "таб": "tab",
    "эскейп": "esc",
}

Win = namedtuple("Win", "hwnd title proc pid minimized")
Item = namedtuple("Item", "kind text x y words")


# ---------------------------------------------------------------------------
# Platform-specific imports and Windows API setup
# ---------------------------------------------------------------------------

if IS_WIN:
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    dwmapi = ctypes.windll.dwmapi

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass

    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetKeyboardLayout.restype = wintypes.HANDLE
    user32.VkKeyScanExW.argtypes = [wintypes.WCHAR, wintypes.HANDLE]
    user32.VkKeyScanExW.restype = ctypes.c_short
    user32.GetWindow.restype = wintypes.HWND
    user32.GetWindow.argtypes = [wintypes.HWND, ctypes.c_uint]
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]

    for _name in (
        "IsWindowVisible", "IsIconic", "IsWindow",
        "SetForegroundWindow", "BringWindowToTop",
        "GetWindowTextLengthW",
    ):
        getattr(user32, _name).argtypes = [wintypes.HWND]

    user32.GetWindowTextW.argtypes = [
        wintypes.HWND, wintypes.LPWSTR, ctypes.c_int
    ]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
    ]
    user32.GetWindowRect.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.RECT)
    ]
    user32.PostMessageW.argtypes = [
        wintypes.HWND, ctypes.c_uint, wintypes.WPARAM, wintypes.LPARAM
    ]
    user32.AttachThreadInput.argtypes = [
        wintypes.DWORD, wintypes.DWORD, wintypes.BOOL
    ]
    dwmapi.DwmGetWindowAttribute.argtypes = [
        wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD
    ]
    _ENUM = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
    )


elif IS_MAC:
    import Quartz
    from AppKit import (
        NSRunningApplication,
        NSApplicationActivateIgnoringOtherApps,
    )


_norm = apps._norm
_own = None
_ocr_pool = ThreadPoolExecutor(1)


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------

def _need():
    """Check optional desktop dependencies and configure PyAutoGUI."""
    try:
        import mss  # noqa: F401 - dependency check
        import psutil  # noqa: F401 - dependency check
        import pyautogui
        import pyperclip  # noqa: F401 - dependency check
        from PIL import Image  # noqa: F401 - dependency check
    except ImportError as e:
        raise RuntimeError(
            f"Desktop control needs extra packages (missing: {e.name}). "
            "Run: pip install -r requirements-desktop.txt"
        ) from e

    if not (IS_WIN or IS_MAC):
        raise RuntimeError("Desktop control supports Windows and macOS only.")

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.05
    if IS_WIN:
        # VkKeyScan returns -1 for Latin letters on some non-Latin layouts.
        # Windows shortcuts use virtual key codes VK_A through VK_Z.
        mapping = pyautogui.platformModule.keyboardMapping
        for key in "abcdefghijklmnopqrstuvwxyz":
            if mapping.get(key) == -1:
                mapping[key] = ord(key.upper())
    return pyautogui


def _own_pids():
    """Return D.A.V.E.'s process and its parent processes."""
    global _own

    if _own is None:
        import psutil

        process = psutil.Process()
        _own = {process.pid}
        _own.update(parent.pid for parent in process.parents())

    return _own


def _proc_name(pid):
    import psutil

    try:
        return psutil.Process(pid).name()
    except Exception:
        return "?"


def _score(query, window):
    title = _norm(window.title)
    proc = _norm(window.proc).removesuffix(".exe")
    query = _norm(query).removesuffix(".exe")

    keys = {query}
    alias = apps.ALIASES.get(_norm(query))

    if alias and not alias.endswith(":"):
        keys.add(_norm(alias).removesuffix(".exe"))

    best = 0

    for key in keys:
        if not key:
            continue

        if key in (title, proc):
            score = 100
        elif proc.startswith(key) or title.startswith(key):
            score = 85
        elif key in proc or key in title:
            score = 70
        else:
            score = int(
                50 * max(
                    difflib.SequenceMatcher(None, key, proc).ratio(),
                    difflib.SequenceMatcher(None, key, title).ratio(),
                )
            )

        best = max(best, score)

    return best


def _find(query, windows):
    scored = [
        (_score(query, window), -index, window)
        for index, window in enumerate(windows)
    ]
    scored = [item for item in scored if item[0] >= 40]
    return max(scored)[2] if scored else None


def _describe_windows(windows, limit=10):
    return "; ".join(
        f"'{w.title[:50]}' ({w.proc}"
        f"{', minimized' if w.minimized else ''})"
        for w in windows[:limit]
    )


# ---------------------------------------------------------------------------
# Window discovery
# ---------------------------------------------------------------------------

def _mac_windows():
    """Return visible macOS application windows."""
    found = []

    options = (
        Quartz.kCGWindowListOptionOnScreenOnly
        | Quartz.kCGWindowListExcludeDesktopElements
    )

    own = _own_pids()
    window_list = Quartz.CGWindowListCopyWindowInfo(
        options, Quartz.kCGNullWindowID
    ) or []

    for item in window_list:
        try:
            pid = int(item.get("kCGWindowOwnerPID", 0))
            if not pid or pid in own:
                continue

            if int(item.get("kCGWindowLayer", 0)) != 0:
                continue

            proc = (item.get("kCGWindowOwnerName") or "").strip()
            if not proc:
                continue

            bounds = item.get("kCGWindowBounds") or {}
            width = int(bounds.get("Width", 0))
            height = int(bounds.get("Height", 0))

            if width < 20 or height < 20:
                continue

            hwnd = int(item.get("kCGWindowNumber", 0))
            title = (item.get("kCGWindowName") or "").strip() or proc

            found.append(Win(hwnd, title, proc, pid, False))

        except Exception:
            continue

    return found


def _windows():
    """Return visible top-level application windows."""
    if IS_MAC:
        return _mac_windows()

    found = []

    def callback(hwnd, _):
        try:
            if (
                not hwnd
                or not user32.IsWindowVisible(hwnd)
                or user32.GetWindow(hwnd, 4)
            ):
                return True

            if user32.GetWindowLongW(hwnd, -20) & 0x80:
                return True

            cloaked = ctypes.c_int(0)
            dwmapi.DwmGetWindowAttribute(
                hwnd, 14, ctypes.byref(cloaked), 4
            )

            if cloaked.value:
                return True

            length = user32.GetWindowTextLengthW(hwnd)
            if not length:
                return True

            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            title = buffer.value.strip()

            if not title or title == "Program Manager":
                return True

            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

            found.append(
                Win(
                    hwnd,
                    title,
                    _proc_name(pid.value),
                    pid.value,
                    bool(user32.IsIconic(hwnd)),
                )
            )

        except Exception:
            pass

        return True

    if not user32.EnumWindows(_ENUM(callback), 0):
        raise ctypes.WinError()
    return found


def _rect(hwnd):
    """Return window bounds as (left, top, width, height)."""
    if IS_MAC:
        options = (
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements
        )

        for item in Quartz.CGWindowListCopyWindowInfo(
            options, Quartz.kCGNullWindowID
        ) or []:
            if int(item.get("kCGWindowNumber", 0)) == int(hwnd):
                bounds = item.get("kCGWindowBounds") or {}
                return (
                    int(bounds.get("X", 0)),
                    int(bounds.get("Y", 0)),
                    int(bounds.get("Width", 0)),
                    int(bounds.get("Height", 0)),
                )

        return 0, 0, 0, 0

    rect = wintypes.RECT()

    result = dwmapi.DwmGetWindowAttribute(
        hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect)
    )

    if result != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(rect))

    virtual_x = user32.GetSystemMetrics(76)
    virtual_y = user32.GetSystemMetrics(77)
    virtual_width = user32.GetSystemMetrics(78)
    virtual_height = user32.GetSystemMetrics(79)

    left = max(rect.left, virtual_x)
    top = max(rect.top, virtual_y)
    right = min(rect.right, virtual_x + virtual_width)
    bottom = min(rect.bottom, virtual_y + virtual_height)

    return (
        left,
        top,
        max(0, right - left),
        max(0, bottom - top),
    )


def _focus(hwnd):
    """Bring a window's application to the foreground."""
    if IS_MAC:
        for window in _mac_windows():
            if window.hwnd != hwnd:
                continue

            app = NSRunningApplication.runningApplicationWithProcessIdentifier_(
                window.pid
            )

            if app is None:
                return False

            return bool(
                app.activateWithOptions_(
                    NSApplicationActivateIgnoringOtherApps
                )
            )

        return False

    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)

    foreground = user32.GetForegroundWindow()

    if foreground == hwnd:
        return True

    current_thread = kernel32.GetCurrentThreadId()
    foreground_thread = (
        user32.GetWindowThreadProcessId(foreground, None)
        if foreground else 0
    )

    if foreground_thread:
        user32.AttachThreadInput(
            foreground_thread, current_thread, True
        )

    try:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        if foreground_thread:
            user32.AttachThreadInput(foreground_thread, current_thread, False)

    time.sleep(0.25)

    if user32.GetForegroundWindow() != hwnd:
        user32.keybd_event(0x12, 0, 0, 0)
        user32.keybd_event(0x12, 0, 2, 0)
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.25)

    return user32.GetForegroundWindow() == hwnd


def guess_window(text):
    """Guess which open application window a user request refers to."""
    tokens = set()

    for token in re.findall(r"[\w+#]+", _norm(text)):
        if len(token) < 3:
            continue

        tokens.add(token)

        alias = apps.ALIASES.get(token)
        if alias and not alias.endswith(":"):
            tokens.add(_norm(alias).removesuffix(".exe"))

    own = _own_pids()

    for window in _windows():
        if window.pid in own:
            continue

        title_words = set(
            re.findall(r"[\w+#]+", _norm(window.title))
        )
        proc = _norm(window.proc).removesuffix(".exe")

        if any(
            token in title_words or proc.startswith(token)
            for token in tokens
        ):
            return window

    return None


# ---------------------------------------------------------------------------
# Screen reading: native controls
# ---------------------------------------------------------------------------

def _mac_items(pid, box, budget=2.5):
    """Read controls in the focused window, including labels too small for OCR."""
    output = []
    try:
        import ApplicationServices as ax
        import objc

        if not ax.AXIsProcessTrusted():
            return output

        def attribute(element, key):
            error, value = ax.AXUIElementCopyAttributeValue(element, key, None)
            return value if not error else None

        app = ax.AXUIElementCreateApplication(pid)
        window = attribute(app, "AXFocusedWindow")
        if window is None:
            return output

        # PyObjC has no AXValueGetValue wrapper. CGPoint and CGSize each contain two CGFloats.
        framework = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        unpack = framework.AXValueGetValue
        unpack.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p)
        unpack.restype = ctypes.c_bool
        position = (ctypes.c_double * 2)()
        size = (ctypes.c_double * 2)()
        left, top, width, height = box
        deadline = time.monotonic() + budget
        queue = [window]
        for element in queue:
            if time.monotonic() >= deadline or len(output) >= max(250, MAX_ITEMS):
                break
            role = attribute(element, "AXRole")
            if attribute(element, "AXSubrole") == "AXSecureTextField":
                continue
            if len(queue) < 500:
                children = attribute(element, "AXChildren") or []
                queue.extend(children[:500 - len(queue)])
            if role not in {"AXButton", "AXRadioButton", "AXCheckBox", "AXLink", "AXTextField",
                            "AXTextArea", "AXStaticText", "AXPopUpButton", "AXComboBox"}:
                continue
            label = attribute(element, "AXTitle") or attribute(element, "AXDescription")
            if role in {"AXStaticText", "AXTextArea", "AXTextField"}:
                label = attribute(element, "AXValue") or label
            if not label:
                continue
            origin = attribute(element, "AXPosition")
            extent = attribute(element, "AXSize")
            if origin is None or extent is None:
                continue
            if not unpack(objc.pyobjc_id(origin), ax.kAXValueCGPointType, position):
                continue
            if not unpack(objc.pyobjc_id(extent), ax.kAXValueCGSizeType, size):
                continue
            x, y = int(position[0] + size[0] / 2), int(position[1] + size[1] / 2)
            if min(size) > 0 and left <= x < left + width and top <= y < top + height:
                output.append(Item(role[2:].lower(), str(label)[:500], x, y, None))
    except ImportError:
        pass  # Vision remains available with older desktop installations.
    except Exception as exc:
        print(f"[desktop] macOS accessibility failed: {exc}", flush=True)
    return output


def _uia_items(hwnd, box, budget=2.5):
    """Read named UI controls using Windows UI Automation."""
    if not IS_WIN:
        return []

    try:
        from pywinauto.uia_element_info import UIAElementInfo
    except ImportError:
        return []

    left, top, width, height = box
    output = []
    deadline = time.time() + budget

    try:
        queue = [(UIAElementInfo(int(hwnd)), 0)]
    except Exception:
        return []

    while queue and time.time() < deadline and len(output) < 250:
        element, depth = queue.pop(0)

        try:
            children = element.children()
        except Exception:
            continue

        for child in children:
            if depth < 25:
                queue.append((child, depth + 1))

            try:
                control_type = child.control_type
                name = (child.name or "").strip()

                if (
                    control_type not in KEEP_UIA
                    or not name
                    or len(name) > 500
                    or child._element.CurrentIsOffscreen
                ):
                    continue

                rect = child.rectangle
                x = (rect.left + rect.right) // 2
                y = (rect.top + rect.bottom) // 2

                if (
                    rect.right - rect.left < 2
                    or not left <= x < left + width
                    or not top <= y < top + height
                ):
                    continue

                output.append(
                    Item(control_type.lower(), name, x, y, None)
                )

            except Exception:
                continue

    return output


# ---------------------------------------------------------------------------
# Screenshots and OCR
# ---------------------------------------------------------------------------

def _screenshot(box):
    """Capture a window and save it to SHOT."""
    import mss
    from PIL import Image

    left, top, width, height = box

    with mss.mss() as screen:
        raw = screen.grab({
            "left": left,
            "top": top,
            "width": width,
            "height": height,
        })

    image = Image.frombytes("RGB", raw.size, raw.rgb)

    scale = min(2.0, 2500 / max(width, height))

    if abs(scale - 1) > 0.05:
        image = image.resize(
            (
                max(1, int(width * scale)),
                max(1, int(height * scale)),
            ),
            Image.LANCZOS,
        )

    image.save(SHOT)
    return scale


async def _ocr_async(path):
    """Run the built-in Windows OCR engine."""
    from winrt.windows.graphics.imaging import (
        BitmapAlphaMode,
        BitmapDecoder,
        BitmapPixelFormat,
    )
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage import FileAccessMode, StorageFile

    engine = OcrEngine.try_create_from_user_profile_languages()

    if engine is None:
        raise RuntimeError("Windows OCR has no language installed.")

    file = await StorageFile.get_file_from_path_async(path)
    stream = await file.open_async(FileAccessMode.READ)
    decoder = await BitmapDecoder.create_async(stream)

    bitmap = await decoder.get_software_bitmap_async(
        BitmapPixelFormat.BGRA8,
        BitmapAlphaMode.PREMULTIPLIED,
    )

    lines = list((await engine.recognize_async(bitmap)).lines)
    # Localized windows often contain English controls and identifiers.
    primary = engine.recognizer_language.language_tag.split("-")[0]
    alternate = "ru" if primary == "en" else "en"
    language = next((lang for lang in OcrEngine.available_recognizer_languages
                     if lang.language_tag.split("-")[0] == alternate), None)
    if language is not None:
        second = OcrEngine.try_create_from_language(language)
        if second is not None:
            lines.extend((await second.recognize_async(bitmap)).lines)

    return [
        [
            (
                word.text,
                word.bounding_rect.x,
                word.bounding_rect.y,
                word.bounding_rect.width,
                word.bounding_rect.height,
            )
            for word in line.words
        ]
        for line in lines
    ]


def _mac_ocr_items(box):
    """Recognize text in the screenshot using Apple's Vision framework."""
    import Vision
    from Foundation import NSURL
    from Quartz import (
        CGImageSourceCreateWithURL,
        CGImageSourceCreateImageAtIndex,
    )

    url = NSURL.fileURLWithPath_(str(SHOT.resolve()))
    source = CGImageSourceCreateWithURL(url, None)

    if source is None:
        raise RuntimeError("Could not load screenshot for OCR.")

    image = CGImageSourceCreateImageAtIndex(source, 0, None)

    if image is None:
        raise RuntimeError("Could not decode screenshot for OCR.")

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setMinimumTextHeight_(0.008)
    request.setRecognitionLanguages_(["ru-RU", "en-US"])

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
        image, {}
    )

    success, error = handler.performRequests_error_([request], None)

    if not success:
        raise RuntimeError(str(error))

    left, top, width, height = box
    output = []

    for observation in request.results() or []:
        candidates = observation.topCandidates_(1)

        if not candidates:
            continue

        text = str(candidates[0].string())
        rect = observation.boundingBox()

        x = left + (
            rect.origin.x + rect.size.width / 2
        ) * width

        y = top + (
            1 - rect.origin.y - rect.size.height / 2
        ) * height

        output.append(
            Item("text", text, int(x), int(y), None)
        )

    return output


def _ocr_items(box, scale):
    """Read screenshot text using the operating system's OCR."""
    if IS_MAC:
        try:
            return _mac_ocr_items(box)
        except Exception as error:
            print(
                f"[desktop] macOS OCR failed: {error}",
                flush=True,
            )
            return None

    try:
        lines = _ocr_pool.submit(
            lambda: asyncio.run(_ocr_async(str(SHOT.resolve())))
        ).result(timeout=30)

    except ImportError:
        return None

    except Exception as error:
        print(
            f"[desktop] Windows OCR failed: {error}",
            flush=True,
        )
        return None

    left, top = box[0], box[1]
    output = []

    for words in lines:
        if not words:
            continue

        absolute_words = [
            (
                text,
                left + x / scale,
                top + y / scale,
                width / scale,
                height / scale,
            )
            for text, x, y, width, height in words
        ]

        text = " ".join(word[0] for word in absolute_words)

        x0 = min(word[1] for word in absolute_words)
        x1 = max(word[1] + word[3] for word in absolute_words)
        y0 = min(word[2] for word in absolute_words)
        y1 = max(word[2] + word[4] for word in absolute_words)

        output.append(
            Item(
                "text",
                text,
                int((x0 + x1) / 2),
                int((y0 + y1) / 2),
                absolute_words,
            )
        )

    return output


def _vision(question):
    """Optionally describe the screenshot using an Ollama vision model."""
    try:
        import ollama

        prompt = (
            "This is a screenshot of an app window on the user's computer. "
            "In 3-5 short sentences, identify the app and page, any dialog "
            "or error, and the main visible buttons. "
        )

        if question:
            prompt += f"Also answer: {question}"

        response = ollama.chat(
            model=VISION_MODEL,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [str(SHOT)],
            }],
            keep_alive="5m",
        )

        return (response.message.content or "").strip()[:900]

    except Exception as error:
        return f"(vision model failed: {str(error)[:120]})"


# ---------------------------------------------------------------------------
# Combining and locating screen elements
# ---------------------------------------------------------------------------

def _merge(uia, ocr, priority=None):
    items = list(uia)

    for element in ocr or []:
        normalized = _norm(element.text)

        duplicate = any(
            _norm(existing.text) == normalized
            and abs(existing.x - element.x) < 60
            and abs(existing.y - element.y) < 30
            for existing in items
        )

        if not duplicate:
            items.append(element)

    items.sort(key=lambda item: (item.y // 12, item.x))
    # Rank before applying the display budget. Keep click indices in displayed order.
    if priority:
        items.sort(key=lambda item: not priority(item.text))
    return items


def _locate(query, items):
    """Find a screen element by its visible text."""
    query = _norm(query)

    if not query:
        return None

    best = None

    for item in items:
        text = _norm(item.text)

        score = (
            100 if text == query
            else 0 if len(query) == 1
            else 80 if text.startswith(query)
            else 60 if query in text
            else 0
        )

        if not score:
            continue

        x, y, label = item.x, item.y, item.text

        if item.words and text != query:
            words = item.words
            matching_run = None

            for count in range(1, len(words) + 1):
                for start in range(len(words) - count + 1):
                    run = words[start:start + count]
                    combined = _norm(" ".join(word[0] for word in run))

                    if query in combined:
                        matching_run = run
                        break

                if matching_run:
                    break

            if matching_run:
                x = int(
                    (
                        min(word[1] for word in matching_run)
                        + max(word[1] + word[3] for word in matching_run)
                    ) / 2
                )

                y = int(
                    (
                        min(word[2] for word in matching_run)
                        + max(word[2] + word[4] for word in matching_run)
                    ) / 2
                )

                label = " ".join(word[0] for word in matching_run)

        candidate = (
            score,
            -len(text),
            item.kind != "text",
            x,
            y,
            label,
        )

        if best is None or candidate > best:
            best = candidate

    return (best[3], best[4], best[5]) if best else None


# ---------------------------------------------------------------------------
# Desktop tools
# ---------------------------------------------------------------------------

class Desktop:
    def __init__(self):
        self.priority = None
        self.reset()

    def reset(self):
        """Forget the previously selected window."""
        self.target = None
        self.launched = ""
        self.items = []
        self.last_key_count = 0
        self.matches = []

    def _target_window(self, name=""):
        windows = _windows()
        own = _own_pids()

        usable = [
            window for window in windows
            if window.pid not in own
        ]

        # Launch is asynchronous even when the caller explicitly names the new app.
        if self.launched and (not name or _norm(name) == _norm(self.launched)):
            name = self.launched
            process = _norm(name).removesuffix(".exe")
            for attempt in range(51):
                # A browser tab with the same title is not the newly launched process.
                for window in usable:
                    if _norm(window.proc).removesuffix(".exe") == process:
                        return window
                if not IS_MAC and _find(name, usable):
                    break
                if attempt == 50:
                    raise LookupError(f"No window for the launched app '{name}' appeared within 5 seconds.")
                time.sleep(0.1)
                usable = [w for w in _windows() if w.pid not in own]
        if name:
            window = _find(name, usable)

            if not window:
                raise LookupError(
                    f"No open window matches '{name}'. "
                    f"Open windows: {_describe_windows(usable)}. "
                    "If the app is not running, use open_app."
                )

            return window

        if self.target:
            if IS_MAC:
                if any(
                    window.hwnd == self.target.hwnd
                    for window in usable
                ):
                    return self.target

            elif user32.IsWindow(self.target.hwnd):
                return self.target

        for window in usable:
            if not window.minimized:
                return window

        raise LookupError(
            "No app window is open. Open an application and try again."
        )

    def _activate(self, name=""):
        window = self._target_window(name)
        if self.target and self.target.hwnd != window.hwnd:
            self.items = []
        _focus(window.hwnd)
        self.target = window
        self.launched = ""
        return window

    def _keyboard_window(self, name):
        selected = self._activate(name)
        if IS_MAC:
            app = NSRunningApplication.runningApplicationWithProcessIdentifier_(selected.pid)
            for _ in range(10):
                front = next((win for win in _mac_windows() if win.pid == selected.pid), None)
                if app is not None and app.isActive() and front and front.hwnd == selected.hwnd:
                    return selected
                time.sleep(0.05)
        elif user32.GetForegroundWindow() == selected.hwnd:
            return selected
        raise LookupError(f"Could not confirm keyboard focus in '{selected.title}'. No keys sent.")

    def list_windows(self):
        _need()

        own = _own_pids()
        windows = [
            window for window in _windows()
            if window.pid not in own
        ]

        if not windows:
            return (
                "No app windows are open. "
                "Open another application and try again."
            )

        return "Open windows (topmost first):\n" + "\n".join(
            f"- '{window.title}' ({window.proc}"
            f"{', minimized' if window.minimized else ''})"
            for window in windows[:30]
        )

    def switch_window(self, name):
        _need()

        window = self._target_window(name)
        success = _focus(window.hwnd)
        self.items = []
        self.target = window
        self.launched = ""

        if success:
            return f"Switched to '{window.title}' ({window.proc})."

        return (
            f"Requested activation of '{window.title}' ({window.proc}), "
            "but the operating system did not confirm focus."
        )

    def screen_read(self, window="", question=""):
        _need()

        self.matches = []
        selected = self._activate(window)
        time.sleep(0.2)

        box = _rect(selected.hwnd)

        if box[2] < 20 or box[3] < 20:
            return f"Window '{selected.title}' is not visible on screen."

        uia = _mac_items(selected.pid, box) if IS_MAC else _uia_items(selected.hwnd, box)
        # Keep complete native labels together. OCR often splits rows into unrelated words.
        if self.priority:
            self.matches = [i.text for i in sorted(uia, key=lambda i: (i.y, i.x)) if self.priority(i.text)]
        ocr = None
        if not self.matches or VISION_MODEL:
            scale = _screenshot(box)
            ocr = _ocr_items(box, scale)

        items = _merge(uia, ocr, self.priority)
        self.items = items[:MAX_ITEMS]

        others = [
            item for item in _windows()
            if item.pid not in _own_pids()
            and item.hwnd != selected.hwnd
        ]

        output = [
            f"ACTIVE WINDOW: '{selected.title}' ({selected.proc})"
        ]

        if others and not self.matches:
            output.append(
                f"Other windows: {_describe_windows(others, 6)}"
            )

        if VISION_MODEL:
            output.append("WHAT IS SHOWN: " + _vision(question))

        if not self.items:
            hint = (
                " (check screen recording permissions and OCR dependencies)"
                if ocr is None else ""
            )
            output.append(f"No readable text found in the window{hint}.")

        else:
            output.append("ON SCREEN ([index] is an item ID, not the key to type):")

            for index, item in enumerate(self.items, 1):
                kind = "" if item.kind == "text" else f"{item.kind} "
                output.append(
                    f"[{index}] {kind}'{item.text[:500]}'"
                )

        result = "\n".join(output)
        if len(items) > len(self.items) or len(result) > 3700:
            result = result[:3700].rsplit("\n", 1)[0] if len(result) > 3700 else result
            result += "\n[Partial view: some items omitted. Never infer absence or completeness.]"
        return result

    def click(
        self,
        target,
        button="left",
        double="false",
        confirm=lambda question: False,
        require_confirmation=False,
    ):
        pyautogui = _need()

        target = str(target or "").strip().strip("'\"«»")

        if not target:
            return (
                "Error: click needs 'target' "
                "(a number, visible text, or 'x,y')."
            )

        window = self._activate()

        if target.startswith("text:"):
            target = target[5:].strip()
            number_match = None
        else:
            number_match = re.fullmatch(r"\[?(\d+)\]?", target)
        coords_match = re.fullmatch(
            r"(-?\d+)\s*[,; ]\s*(-?\d+)", target
        )

        if number_match and not coords_match:
            number = int(number_match.group(1))

            if not self.items:
                return "Error: call screen_read first."

            if not 1 <= number <= len(self.items):
                return (
                    f"Error: there is no item [{number}]. "
                    f"The last screen_read had {len(self.items)} items. Use press_keys for keyboard input."
                )

            item = self.items[number - 1]
            x, y, label = item.x, item.y, item.text

        elif coords_match:
            x = int(coords_match.group(1))
            y = int(coords_match.group(2))
            label = f"point {x},{y}"

        else:
            hit = _locate(target, self.items)

            if not hit:
                self.screen_read()
                hit = _locate(target, self.items)

            if not hit:
                similar = difflib.get_close_matches(
                    _norm(target),
                    [_norm(item.text) for item in self.items],
                    n=5,
                    cutoff=0.4,
                )

                hint = f" Similar: {', '.join(similar)}." if similar else ""

                return (
                    f"Error: '{target}' is not visible in "
                    f"'{window.title}'.{hint} Use a known keyboard action or revise the plan."
                )

            x, y, label = hit

        if require_confirmation or RISKY.search(label):
            if not confirm(f"Click '{label}' in '{window.title}'?"):
                return "User declined."

        _focus(window.hwnd)

        clicks = (
            2 if str(double).lower() in ("true", "1", "yes", "да")
            else 1
        )

        mouse_button = (
            "right"
            if str(button).lower() in ("right", "правая", "правой")
            else "left"
        )

        pyautogui.click(
            x,
            y,
            clicks=clicks,
            button=mouse_button,
        )

        time.sleep(0.7)
        self.items = []

        return (
            f"Clicked '{label}' in '{window.title}'. "
            "Call screen_read to see the result."
        )

    def type_text(self, text, enter="false", window=""):
        pyautogui = _need()
        import pyperclip

        if text is None or text == "":
            return "Error: type_text needs 'text'."

        try:
            selected = self._keyboard_window(window)
        except LookupError as exc:
            return f"Error: {exc}"

        try:
            old_clipboard = pyperclip.paste()
        except Exception:
            old_clipboard = None

        pyperclip.copy(str(text))
        time.sleep(0.05)

        shortcut = ("command", "v") if IS_MAC else ("ctrl", "v")
        if IS_WIN:
            thread = user32.GetWindowThreadProcessId(selected.hwnd, None)
            if user32.VkKeyScanExW("v", user32.GetKeyboardLayout(thread)) == -1:
                shortcut = ("shift", "insert")
        pyautogui.hotkey(*shortcut)

        time.sleep(0.2)

        should_enter = str(enter).lower() in (
            "true", "1", "yes", "да"
        )

        if should_enter:
            pyautogui.press("enter")
            time.sleep(0.4)

        if old_clipboard is not None:
            try:
                pyperclip.copy(old_clipboard)
            except Exception:
                pass

        self.items = []

        suffix = " and pressed Enter." if should_enter else "."
        return (
            f"Sent paste shortcut for {len(str(text))} characters to "
            f"'{selected.title}'{suffix} Read the screen to verify the text."
        )

    def press_keys(self, keys, window=""):
        pyautogui = _need()

        combos = [
            combo
            for combo in re.split(r"[\s,]+", (keys or "").strip().lower())
            if combo
        ]

        if not combos:
            return (
                "Error: press_keys needs 'keys', "
                "e.g. 'ctrl+t', 'cmd+c', 'alt+tab', 'enter'."
            )

        parsed = []

        for combo in combos:
            if re.fullmatch(r"[\d.+*/=×÷−-]+", combo):
                sequence = combo.translate(str.maketrans("×÷−", "*/-"))
                parsed.extend([char] for char in sequence)
                continue
            parts = []

            for part in combo.split("+"):
                if not part:
                    continue

                key = KEY_NAMES.get(part, part)

                if IS_MAC:
                    if key in ("cmd", "win", "windows"):
                        key = "command"
                else:
                    if key == "cmd":
                        key = "win"

                parts.append(key)

            invalid = [
                key for key in parts
                if key not in pyautogui.KEYBOARD_KEYS
            ]

            if invalid or not parts:
                return (
                    f"Error: unknown key(s) {invalid}. "
                    "Examples: ctrl, cmd, alt, shift, enter, esc, tab, f5."
                )

            parsed.append(parts)

        try:
            selected = self._keyboard_window(window)
        except LookupError as exc:
            return f"Error: {exc}"

        # macOS keyboard layouts can turn Shift+8 into a literal 8.
        # Use layout-independent numeric keypad operators for arithmetic key sequences.
        keypad = {"*": 67, "+": 69, "/": 75, "-": 78, "=": 81}
        numeric_input = IS_MAC and any(len(c) == 1 and c[0].isdigit() for c in parsed) and hasattr(selected, "pid")
        for parts in parsed:
            if numeric_input and len(parts) == 1 and parts[0] in keypad:
                for down in (True, False):
                    event = Quartz.CGEventCreateKeyboardEvent(None, keypad[parts[0]], down)
                    Quartz.CGEventSetFlags(event, Quartz.kCGEventFlagMaskNumericPad)
                    Quartz.CGEventPostToPid(selected.pid, event)
            elif len(parts) > 1:
                pyautogui.hotkey(*parts)
            else:
                pyautogui.press(parts[0])

            time.sleep(0.15)

        time.sleep(0.4)
        self.items = []
        self.last_key_count = len(parsed)

        return f"Sent {keys} to '{selected.title}'."

    def scroll(self, direction="down", amount="5", window=""):
        pyautogui = _need()
        selected = self._activate(window)

        left, top, width, height = _rect(selected.hwnd)

        try:
            count = max(1, min(int(amount), 50))
        except (TypeError, ValueError):
            count = 5

        sign = (
            1 if str(direction).lower() in ("up", "вверх")
            else -1
        )

        pyautogui.moveTo(
            left + width // 2,
            top + height // 2,
        )

        pyautogui.scroll(sign * count)

        time.sleep(0.4)
        self.items = []

        return (
            f"Scrolled {'up' if sign > 0 else 'down'} "
            f"in '{selected.title}'."
        )

    def close_app(
        self,
        name,
        force="false",
        confirm=lambda question: False,
    ):
        _need()
        import psutil

        windows = _windows()
        own = _own_pids()

        usable = [
            window for window in windows
            if window.pid not in own
        ]

        selected = _find(name, usable)

        if not selected:
            return (
                f"Error: no open window matches '{name}'. "
                f"Open windows: {_describe_windows(usable)}."
            )

        if selected.pid in own:
            return (
                "Error: that is the window D.A.V.E. itself runs in; "
                "it will not be closed."
            )

        process_name = selected.proc
        force_quit = str(force).lower() in (
            "true", "1", "yes", "да"
        )

        if process_name.lower() in PROTECTED:
            return (
                f"Error: {process_name} is a protected system process."
            )

        if force_quit:
            if not confirm(
                f"Force-quit {process_name} ('{selected.title}')? "
                "Unsaved data may be lost."
            ):
                return "User declined."

            if IS_MAC:
                app = (
                    NSRunningApplication
                    .runningApplicationWithProcessIdentifier_(
                        selected.pid
                    )
                )

                if app is None:
                    return (
                        f"Error: application {process_name} "
                        "is no longer running."
                    )

                success = app.forceTerminate()

                return (
                    f"Force-quit requested for {process_name}."
                    if success
                    else f"Could not force-quit {process_name}."
                )

            try:
                process = psutil.Process(selected.pid)

                for child in process.children(recursive=True):
                    child.kill()

                process.kill()

            except psutil.NoSuchProcess:
                pass

            except Exception as error:
                return (
                    f"Error: could not quit {process_name}: {error}"
                )

            return f"Quit {process_name} completely."

        if not confirm(
            f"Close '{selected.title}' ({process_name})?"
        ):
            return "User declined."

        if IS_MAC:
            app = (
                NSRunningApplication
                .runningApplicationWithProcessIdentifier_(
                    selected.pid
                )
            )

            if app is None:
                return (
                    f"Error: application {process_name} "
                    "is no longer running."
                )

            success = app.terminate()

            return (
                f"Requested quit for {process_name}."
                if success
                else f"Could not request quit for {process_name}."
            )

        same_process = [
            window for window in windows
            if window.pid == selected.pid
        ]

        for window in same_process:
            user32.PostMessageW(
                window.hwnd,
                0x0010,
                0,
                0,
            )

        time.sleep(1.5)

        remaining = [
            window for window in _windows()
            if window.pid == selected.pid
        ]

        if remaining:
            return (
                f"Asked '{selected.title}' ({process_name}) to close, "
                "but a window is still open. It may be showing a "
                "save-changes dialog. Call screen_read."
            )

        if psutil.pid_exists(selected.pid):
            return (
                f"Closed the window of {process_name}, but the "
                "program is still running in the background."
            )

        return f"Closed {process_name}."
