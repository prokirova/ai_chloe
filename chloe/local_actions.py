"""Local Desktop actions with an explicit target supplied by the user."""

import json
import os
import re
import stat
import sys
from pathlib import Path
from zipfile import BadZipFile

from . import execution, tools
from .coding.workspace import MAX_FILE, checked_stat, decode, safe_part
from .intent import named_files


def _named_path(value):
    """Resolve an explicit folder label without searching any personal directory."""
    roots = {
        "Documents": ("документы", "документах", "документов", "documents"),
        "Downloads": ("загрузки", "загрузках", "загрузок", "downloads"),
        "Desktop": ("рабочий стол", "рабочего стола", "рабочем столе", "desktop"),
    }
    value = value.strip().strip("\"'«»")
    for folder, labels in roots.items():
        names = "(?:" + "|".join(labels) + ")"
        match = re.fullmatch(rf"(.+?)\s+(?:из|с|в|на|from|in|on)\s+(?:папки |the )?{names}", value, re.I)
        if not match:
            match = re.fullmatch(rf"(?:~/?|(?:из|с|в|на|from|in|on) )?{names}(?:/|\s+)(.+)", value, re.I)
        if match:
            name = Path(match[1].strip("\"'«»"))
            if name.is_absolute() or "~" in name.parts:
                raise ValueError("Укажите один путь к файлу.")
            return Path.home() / folder / name
    return tools.file_path(value)


def request(text):
    """Recognize a single resource, leaving edits, questions and compound tasks to the agent."""
    text = re.sub(r"(?i)^(?:пожалуйста[, ]+|please )", "", text.strip()).rstrip(" .!?")
    if re.fullmatch(
        r"(?i)(?:(?:покажи|скажи|перечисли|посмотри|проверь|выведи|list|show)\s+)?(?:мне\s+)?"
        r"(?:(?:что|какие файлы)(?: у меня)?(?: есть| находится| лежит)? в |(?:все )?файлы(?: в )?|"
        r"содержимое |список файлов(?: в )?|(?:my )?files(?: in )?|what(?:'s| is) in )"
        r"(?:(?:моей|мою|твоей|нашей|текущей|рабочей|этой|my|the|working)\s+)*"
        r"(?:папке|папки|каталоге|каталога|папке chloe|chloeworkspace|workspace|folder|directory)?", text
    ):
        return "list_dir", "."
    if re.fullmatch(
        r"(?i)(?:покажи|перечисли|какие|список|list|show) (?:список |у меня |мои |my |the )?"
        r"(?:установлены |установленные |installed )?(?:приложения|приложений|программы|apps|applications)", text
    ):
        return "list_apps", ""
    read = re.fullmatch(
        r"(?i)(?:прочти|прочитай(?:те)?|открой|покажи|выведи|что в|read|open|show)\s+"
        r"(?:мне |me )?(?:содержимое |текст |contents of )?(?:файл[ае]? |таблиц[уеы] |file )?(.+)", text
    )
    if read and not re.search(r"(?i)https?://|\b(?:сайт|страницу|website|site)\b|[,;]\s|\s(?:и|затем|потом|and|then)\s", read[1]):
        value = read[1]
        names = named_files(value)
        if len(names) == 1 and not value.strip("\"'«»").endswith(names[0]):
            if not re.search(r"(?i)\s(?:из|с|в|на|from|in|on)\s", value):
                return None
        if len(names) <= 1 and (names or "/" in value or re.match(
            r"(?i)(?:прочти|прочитай|открой|покажи|read|open|show)\s+(?:файл|file)\s", text
        )):
            return "read_file", value
    return None


def selected_paths(text):
    """Analysis can use explicit user paths as data, never paths proposed by a model."""
    paths = []
    for value in named_files(text):
        path = _named_path(value)
        if "/" not in value:
            tail = text.partition(value)[2].lstrip("\"'»")
            # A folder label belongs to this filename only when it immediately follows it.
            if location := re.match(r"(?i)\s+(?:из|с|в|на|from|in|on)\s+(?:папки |the )?"
                                    r"(?:рабоч(?:его стола|ем столе)|[\w]+)", tail):
                qualified = _named_path(value + location[0])
                if not qualified.is_relative_to(tools.WORKDIR):
                    path = qualified
        paths.append(path)
    return paths if any(not p.is_relative_to(tools.WORKDIR) for p in paths) else []


def _personal_file(path, confirm, destination=None):
    """Read one confirmed file through a checked descriptor. No grant survives the call."""
    home = Path.home()
    if sys.platform != "darwin" or not path.is_relative_to(home):
        raise PermissionError(f"Доступ ограничен рабочей папкой «{tools.WORKDIR}».")
    parts = path.relative_to(home).parts
    if (len(parts) < 2 or parts[0] not in {"Documents", "Downloads", "Desktop"}
            or not all(safe_part(p) and p.isprintable() and not p.startswith(".") for p in parts)
            or any(b.casefold() in path.as_posix().casefold() for b in tools.BLOCKED)
            or path.name.casefold().endswith(".token")
            or path.name.casefold().startswith(("platform.sqlite3", "memory.db"))
            or path.is_relative_to(tools.HOME.resolve())):
        raise PermissionError(f"Рабочая папка — «{tools.WORKDIR}». Вне неё укажите обычный файл "
                              "в Документах, Загрузках или на Рабочем столе.")
    current = home
    for part in parts:
        current /= part
        info = checked_stat(current)
        if info is None:
            raise FileNotFoundError(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Укажите один файл. Просмотр всей папки вне рабочей области недоступен.")
    if info.st_size > MAX_FILE:
        raise ValueError("Выберите файл до 1 МиБ.")
    purpose = destination or "показать содержимое в этом чате"
    if not confirm or confirm(f"Прочитать файл один раз и {purpose}?\n{path}") is not True:
        return "User declined."
    execution.check()
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW_ANY)
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(fd)
        if tools._version(opened) != tools._version(info) or opened.st_nlink != 1:
            raise PermissionError("Файл изменился во время подтверждения. Повторите запрос.")
        data = stream.read(MAX_FILE + 1)
        if len(data) > MAX_FILE or tools._version(os.fstat(fd)) != tools._version(opened):
            raise PermissionError("Файл изменился во время чтения. Повторите запрос.")
    if path.suffix.casefold() in {".csv", ".xlsx"}:
        return tools.Tools._table(path, 50, None, data=data)
    return tools.FileContent(decode(data))


def _literal(text):
    # Render filenames and file text verbatim, including Markdown links and fences.
    fence = "~" * max(3, 1 + max((len(s) for s in re.findall("~+", text)), default=0))
    return f"\n\n{fence}\n{text}\n{fence}"


def run(api, name, value, *, destination=None):
    """Return verified local output. Never pass the result to a model for rewriting."""
    try:
        if name == "open_app":
            result = api.system.open_app(value, authorize=api.confirm)
            if result.startswith("Opened app: "):
                return "Открыто приложение «" + result.removeprefix("Opened app: ").rstrip(".") + "».", True
        elif name == "list_apps":
            result = api.system.list_apps("")
            if not result.startswith("Error:"):
                return "Установленные приложения" + _literal(result), True
        elif name == "list_dir":
            root, entries = api._directory_entries(value)
            if not entries:
                return f"Рабочая папка «{root}» пуста.", True
            listing = _literal("\n".join(entries[:200]))
            if len(entries) > 200:
                listing += f"\n\nПоказано 200 из {len(entries)}."
            return f"Рабочая папка «{root}»" + listing, True
        elif name == "read_file":
            path = _named_path(value)
            if path.is_relative_to(tools.WORKDIR):
                result = api.read_table(str(path)) if path.suffix.casefold() == ".csv" else api.read_file(str(path))
            else:
                result = _personal_file(path, api.confirm, destination)
            if isinstance(result, tools.FileContent) or not result.startswith(("Error:", "User declined.")):
                if destination:
                    return result[:8000] + ("\n[preview truncated]" if len(result) > 8000 else ""), True
                if not isinstance(result, tools.FileContent) and len(result) <= 16000:
                    table = json.loads(result)
                    table["file"] = str(path)
                    return json.dumps(table, ensure_ascii=False), True
                report = f"Файл «{path}»" + _literal(result[:8000] or "(пустой файл)")
                return report + ("\n\nПоказаны первые 8000 символов." if len(result) > 8000 else ""), True
        else:
            raise ValueError("Действие недоступно.")
        if result.startswith("User declined."):
            return "Действие отменено.", False
        if result.startswith("Error:"):
            return "Не удалось выполнить запрос. " + result.removeprefix("Error: "), False
        return result, True
    except FileNotFoundError as exc:
        return f"Файл или папка не найдены — {exc.filename or exc}.", False
    except PermissionError as exc:
        if exc.errno and sys.platform == "darwin":
            return ("Нет доступа. Проверьте разрешение для Chloe в настройках macOS → "
                    "Конфиденциальность и безопасность → Файлы и папки."), False
        return f"Нет доступа. {exc}", False
    except UnicodeError:
        return "Не удалось прочитать файл как текст UTF-8.", False
    except (OSError, ValueError, BadZipFile, RuntimeError) as exc:
        return f"Не удалось выполнить запрос. {exc}", False
