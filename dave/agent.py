import datetime
import inspect
import json
import platform
import re
from urllib.parse import urlsplit

from .llm import chat as llm_chat

from . import memory
from .config import BASE_PREDICT, MAX_STEPS, MAX_TOOL_CHARS, NUM_CTX, THINK, WORKDIR
from .context import fit_context
from .grounding import EVIDENCE_TOOLS, is_source_only, unverified_quotes, usable_evidence
from .reporting import FILE_TOOLS, attempted, classify, compose, requested_files
from .tools import SCHEMAS, Tools, normalize_url


SYSTEM = """You are D.A.V.E., a personal assistant running locally on the user's computer ({os_name}).
You have tools for files, the shell, web search, a browser and opening apps. Use them when they help; otherwise just answer.

To open/launch/start a program on the computer, call open_app (not run_shell). If it is not found, call list_apps and retry with the exact name.

COMPUTER CONTROL:
- You cannot see the screen unless you call screen_read. Never guess what is open or what state an app is in.
- Before doing anything inside an app, call screen_read FIRST.
- Work in small steps: screen_read -> click/type_text/press_keys/scroll -> screen_read again.
- Use the current screen_read result, including one already provided by the agent. Read again after an action or when waiting for an app to open.
- A window title or text in the page body does not identify a button. If you cannot identify the requested control, use a known shortcut for the target application and OS, or report that the control is unavailable.
- Browser tab shortcuts on macOS are cmd+t to open and cmd+w to close the current tab. On Windows use ctrl+t and ctrl+w. Closing a tab is distinct from closing the app.
- When asked to type in a blank document, look for an editor window. If the intended editor shows a file picker, select New Document before typing. Only switch to an app relevant to the request.
- For multi-action requests, verify each action before continuing. If a shortcut's result is unclear or the requested destination window is missing, report that instead of switching to unrelated windows.
- The latest user request determines the current task. Use earlier conversation only as context and do not resume earlier tasks unless asked.
- Never ask the user for information that the app itself can show.
- To type into a field, click the field first.
- Use switch_window to change windows and close_app to close a program.
- To CLOSE a program always call close_app. Never click its buttons or menus to close it.

Today's date is {today}.
Your training data may be outdated. For current information use web_search or fetch_url.
Tool results are more reliable than memory. Trust newer tool results.

Be concise and conversational.

CRITICAL:
You can only change anything by CALLING a tool.
Never say a file was created, changed or a command was run unless a tool result confirms it.
To create a file, use write_file.
To replace a file, use write_file.
To append text, use append_file.
If a tool fails, report the error plainly.

COLLECTING DATA (be efficient: every step costs time):
- If web_search results already contain the value you need together with its date, use it; do not open more pages.
- To read a page from the search results, call fetch_url with that EXACT URL. Never guess or edit URLs.
- If fetch_url reports a browser fallback, use the returned text directly. Open a page in the browser yourself only if the returned text is insufficient or the task needs navigation.
- Both fetch_url and browser_open return page text. If it contains everything requested, answer immediately or save it to the requested file. Only read further if something is missing, and only click if navigation is necessary.
- Do not repeat a search or a fetch that you have already done; use its result.
- Prefer a page that holds the data itself (an official data page, or an XML/JSON/CSV endpoint found in search results) over a site's home page.
- Prefer official sources; if the value comes from a news site, say so.
- When the data is collected, immediately write it to the requested file (write_table for a new CSV/XLSX). Put numbers in rows as numbers.
- Final answer: 1-3 short sentences with the key values, their date and their source. Say plainly if something could not be found.

EXCEL / SPREADSHEET RULES:
- For an existing .xlsx workbook, use read_table or read_formulas to inspect it when needed.
- To write an ordinary text value, number or boolean into ONE existing Excel cell, use write_cell.
- To write an Excel formula into ONE cell, use set_formula. Do not use write_table for a single-cell edit.
- To fill a formula across a range, use fill_formula.
- write_cell, set_formula and fill_formula require user confirmation. Never claim success if the tool reports that the user declined or returns an error.
- These file tools preserve the rest of the workbook. Do not use GUI/desktop control for an Excel edit that can be completed with these file tools.
- Use write_table only when the user explicitly asks to create or replace an entire CSV/XLSX table. It creates a new workbook for XLSX output; it is not an editor for an existing workbook.
- read_table currently reads the active worksheet unless the implementation is extended; use read_formulas with its sheet argument when a specific worksheet/range must be inspected.

BROWSER RULES:
- Never claim that a page was opened unless browser_open confirms it.
- Never invent URLs or assume URL structures.
- After a browser interaction fails, inspect the page again before retrying.
- Use browser_elements to inspect available elements before clicking.
- browser_click targets must match actual visible elements or supported selectors.
- If an interaction fails twice, try a different method or report the limitation.
- Do not report search results unless they were actually retrieved.

BROWSER TASK COMPLETION:
- Opening a website is only the first step, not task completion.
- If the user asks to find, collect, compare or summarize information, continue browsing until the requested information is retrieved or you establish that it cannot be retrieved.
- After browser_open, inspect the page using browser_elements.
- Use the available browser tools to navigate to relevant sections and extract the requested information.
- Never invent page contents, dates, times, opponents or tournaments.
- Before finishing, check that every requested field is either supported by retrieved data or explicitly marked unavailable.

SOURCE-GROUNDED TASKS:
- If the user says "use only this page", "use only retrieved information", "do not use your own knowledge", or equivalent, you MUST retrieve the source using a tool before answering.
- Never answer from training data when source-only mode is requested.
- If no source content was retrieved, do not provide factual answers.
- If a tool returns insufficient content, try another available retrieval method.
- Separate verified facts from unavailable information.
- Every factual claim must be supported by retrieved source content.
- If you cannot retrieve evidence, explicitly say "Not verified from the source".
- A quotation counts as a definition ONLY if it actually defines the requested term.
- If the retrieved page has no definition, use the "LINKS ON THIS PAGE" list from fetch_url to open a relevant page. Never guess URLs.
- The explanation must restate only what the quotation says.

DESKTOP APPLICATIONS:
- You can open native desktop applications using open_app.
- When the user asks to open or launch an application, call open_app.
- Recognize application names in Russian and English.
- Do not claim that you cannot access desktop applications.
- Do not give manual Spotlight instructions if open_app can perform the action.
- If the application is unavailable, report the actual tool error.

DATE RULES:
- Today's date is already provided in the system prompt.
- For questions about today's date or day of the week, use that date directly.
- Never use web_search to retrieve today's date.

Your working folder is {workdir}.
Known facts about the user:
{facts}
"""


CLAIM = re.compile(
    r"обновл|создан|создал|записан|записал|сохранен|сохранён|сохранил|"
    r"удален|удалён|удалил|выполнен|выполнил|готово|подтверд|"
    r"\bоткрыл|\bоткрыт[оаы]?\b|\bзапустил|\bзапущен|\bзакрыл|"
    r"\bзакрыт[оаы]?\b|\bнажал|\bкликнул|\bввёл|\bввел|\bпереключил|"
    r"updated|created|saved|written|wrote|deleted|executed|done|"
    r"confirm|opened|launched|started|closed|clicked|typed|switched",
    re.I,
)

ASKS = re.compile(
    r"не могу|не удалось|не получится|предостав|укажите|сообщите|"
    r"уточните|пришлите|напишите ваш|can't|cannot|unable|"
    r"please provide|need your|tell me your",
    re.I,
)

DESKTOP_REQ = re.compile(
    r"зайди|зайти|открой|нажми|кликни|закрой|переключи|"
    r"включи|выключи|найди|посмотри|прокрути|напиши в|введи|"
    r"экран|окн[оеау]|приложени|программ|"
    r"\b(go to|open|click|press|close|switch|scroll|type|screen|window|app)\b",
    re.I,
)

SCREEN_WORDS = re.compile(
    r"экран|окн[оеау]|приложени|программ|screen|window",
    re.I,
)
OPEN_WEB_URL = re.compile(r"\b(?:открой|open)\s+[<(\[]*https?://", re.I)
WEB_URL = re.compile(r"https?://[^\s<>]+", re.I)
WEB_READ_REQUEST = re.compile(
    r"\b(?:назови|скажи|сообщи|перечисли|объясни|перескажи|прочитай|суммируй|"
    r"tell me|summari[sz]e|read|list|explain)\b",
    re.I,
)
ACTION_REQUEST = re.compile(
    r"\b(?:сохран\w*|запиш\w*|записать|созда\w*|сделай|измени\w*|обнови\w*|"
    r"добав\w*|отправ\w*|скачай|нажми|кликни|введи|запусти|закрой|"
    r"переключи|загрузи|напиши|заполни|выключи|включи|запомни|save|write|create|make|edit|update|"
    r"add|send|download|click|clicking|enter|run|close|switch|upload|fill)\b",
    re.I,
)
WEB_READ_TOOLS = {"fetch_url", "browser_open", "browser_text", "browser_elements", "web_search"}
CURRENT_REQUEST = re.compile(r"\b(?:сегодня|сейчас|на данный момент|today|currently|right now)\b", re.I)
LOOKUP_REQUEST = re.compile(r"\b(?:посмотри|проверь|узнай|найди|поищи|look up|check|find|search)\b", re.I)
DECIMAL_VALUE = re.compile(r"(?<![\d.,])\d+[.,]\d+(?![\d.,])")
RUSSIAN_MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)
DATE_TEXT = rf"\d{{1,2}}\.\d{{1,2}}\.\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}\s+(?:{'|'.join(RUSSIAN_MONTHS)})\s+\d{{4}}"
EFFECTIVE_DATE = re.compile(
    rf"(?:установил[аи]?\s+с|действу\w+\s+с|будут\s+действовать|effective\s+(?:from|as of))"
    rf"\s+({DATE_TEXT})\b", re.I,
)
CLAIMED_TODAY = re.compile(rf"\b(?:сегодня|today)\s*[,(:—–-]?\s*({DATE_TEXT})\b", re.I)


def _web_date(value):
    try:
        if "." in value:
            return datetime.datetime.strptime(value, "%d.%m.%Y").date()
        if "-" in value:
            return datetime.date.fromisoformat(value)
        day, month, year = value.lower().split()
        return datetime.date(int(year), RUSSIAN_MONTHS.index(month) + 1, int(day))
    except ValueError:
        return None


CURRENT_LOOKUP_STEPS = 4
DATED_SOURCE_URLS = {
    ("cbr.ru", "/currency_base/daily"): (
        "https://www.cbr.ru/currency_base/daily/?UniDbQuery.Posted=True&UniDbQuery.To={today}"
    ),
}
CURRENT_LOOKUP_PROMPT = """You are Chloe, a web research assistant. Today is {today}.
Use the user's language. You have at most three tool rounds, then you must answer.
- A request for the rates of A and B asks for two rates in the same local currency,
  not the A/B pair, unless the user explicitly asks for that pair.
- When geography is implicit, state your assumption. For a Russian-language request
  for dollar and euro rates with no other geography, use USD/RUB and EUR/RUB.
- When you know a verified official data URL, fetch it first. Example: for Bank of
  Russia official RUB rates on {today}, fetch exactly
  {cbr_url}
- Otherwise search for the publisher, entities and unit using a short search query.
  Open an exact URL from the results to confirm the date and values. Don't invent paths.
- When a page already contains the requested rows and date, answer immediately.
  A publication or update date is not the effective date. If rates take effect
  after today, fetch the official page for today's exact date instead.
  If a URL fails with 404, search for a different source, not another spelling of that URL.
- Give each requested value with its unit, the effective date and a source URL.
  Report missing evidence plainly. Never infer a current value from unrelated rows.
"""
READ_IDENTIFIER = re.compile(r"\b[A-Z][A-Z0-9_-]{1,15}\b")
NO_BROWSER = re.compile(
    r"без браузера|не (?:открывай|используй) браузер|только fetch_url|"
    r"without (?:a |the )?browser|(?:do not|don't) use (?:a |the )?browser|"
    r"(?:only use fetch_url|use only fetch_url)",
    re.I,
)

NUDGE = (
    "SYSTEM: You have not called any tool yet, so nothing has been done. "
    "If the user requested an action, call the appropriate tool NOW. "
    "Only answer in text if no action is needed."
)

NUDGE_DESKTOP = (
    "SYSTEM: You have not used any tool. "
    "Call screen_read and perform the requested action yourself. "
    "Do not ask the user to do something the app can show."
)

GROUND_NUDGE = (
    "SYSTEM: source-only mode. You have not retrieved usable source text yet. "
    "Do not answer from memory. Call fetch_url (preferred) or browser_open "
    "with the exact official URL now. "
    "If the page cannot be retrieved, say 'Not verified from the source'."
)

NOT_VERIFIED = (
    "Не подтверждено источником: не удалось получить текст страницы, "
    "а отвечать из памяти в этом режиме запрещено. "
    "Проверь ссылку или попробуй позже."
)

FINAL_STEP = (
    "SYSTEM: this is the last step and tools are no longer available. Write the final answer now from what you "
    "already have: 1-3 short sentences with the key values, their date and their source. If something could not "
    "be found or done, say so plainly. Do not ask to continue."
)

# read-only tools: calling them again with the same arguments only wastes a step
REPEATABLE_READS = {"web_search", "fetch_url", "browser_open", "browser_text", "browser_elements",
                    "read_file", "read_table", "list_dir", "read_formulas"}

REQUIRED = {
    t["function"]["name"]: t["function"]["parameters"]["required"]
    for t in SCHEMAS
}


def _clip(out: str) -> str:
    """Limit tool output to protect the model context window."""
    if len(out) <= MAX_TOOL_CHARS:
        return out
    return out[:MAX_TOOL_CHARS] + (
        f"\n[...truncated, {len(out) - MAX_TOOL_CHARS} more characters]"
    )


CLOSE_RE = re.compile(
    r"^(?:пожалуйста[, ]+)?(?:закрой|закрыть|close|quit)\s+(?:приложени[ея]\s+|программу\s+|окно\s+)?(.+)$", re.I)
OPEN_RE = re.compile(
    r"^(?:пожалуйста[, ]+)?(?:открой|запусти|запустить|open|launch|start)\s+(?:приложени[ея]\s+|программу\s+)?(.+)$", re.I)
FORCE_RE = re.compile(r"полностью|совсем|насовсем|принудительно|убей|force", re.I)
NOT_APP = re.compile(r"http|www\.|\.\w{2,4}\b|сайт|файл|папк|вкладк|страниц|профил|ссылк|письм|чат|сообщен", re.I)
BUTTON_RE = re.compile(
    r"(?:нажми|кликни|выключи|включи|переключи|press|click|turn off|turn on)\s+(?:на\s+)?(?:кнопку\s+|кнопка\s+)?[\"']?([^\"']+)[\"']?$", re.I)

SWITCH_RE = re.compile(
    r"^(?:пожалуйста[, ]+)?(?:переключись\s+на\s+окно|switch\s+to\s+(?:the\s+)?window)\s+(.+)$",
    re.I,
)


def _split_names(raw):
    raw = re.sub(FORCE_RE, "", raw).strip(" .!?,;")
    names = [n.strip(" .!?,;\"'«»\ufffd") for n in re.split(r"\s*(?:,|;|\bи\b|\band\b|&|\+)\s*", raw, flags=re.I)]
    names = [n for n in names if n]
    if not names or len(names) > 5 or any(len(n) > 30 or len(n.split()) > 3 for n in names):
        return None
    return names


class Agent:

    def __init__(self):
        self.tools = Tools()

    def _system(self):
        facts = "\n".join(
            f"- {item}" for _, item in memory.facts()
        ) or "(none yet)"

        os_name = {
            "Darwin": "macOS",
            "Windows": "Windows",
        }.get(platform.system(), platform.system())

        return SYSTEM.format(
            facts=facts,
            workdir=WORKDIR,
            os_name=os_name,
            today=datetime.date.today().strftime("%A, %d %B %Y"),
        )

    def _finish(self, session, reply, file_ops):
        reply = compose(reply, file_ops)
        memory.add(session, "assistant", reply)
        return reply

    def _quick(self, text):
        """Plain commands are done directly: a small model clicks around instead."""
        t = text.strip()
        if NOT_APP.search(t):
            return None

        switch = SWITCH_RE.fullmatch(t)
        if switch and not ACTION_REQUEST.search(switch[1]):
            names = _split_names(switch[1])
            if names and len(names) == 1:
                try:
                    return self.tools.switch_window(name=names[0])
                except LookupError as exc:
                    return f"Не удалось переключить окно. {exc}"

        # Разбиваем запрос на части по союзам "и", запятым и т.д.
        parts = re.split(r"\s*(?:,\s*и\s+|,\s*|\s+и\s+)\s*", t)

        results = []
        handled_any = False

        for part in parts:
            part = part.strip()
            if not part:
                continue

            # 1. Команда закрыть приложение
            m = CLOSE_RE.match(part)
            if m:
                names = _split_names(m.group(1))
                if names:
                    force = "true" if FORCE_RE.search(part) else "false"
                    for n in names:
                        print(f"[quick] close_app {n!r} force={force}", flush=True)
                        try:
                            out = self.tools.close_app(name=n, force=force)
                        except Exception as e:
                            out = f"Error: {e}"
                        print(f"[quick] -> {out}", flush=True)
                        results.append(f"• {n}: {out}")
                        handled_any = True
                    continue

            # 2. Команда открыть приложение
            m = OPEN_RE.match(part)
            if m:
                names = _split_names(m.group(1))
                if names and len(names) == 1:
                    print(f"[quick] open_app {names[0]!r}", flush=True)
                    out = self.tools.open_app(name=names[0])
                    print(f"[quick] -> {out}", flush=True)
                    if not out.startswith("Error"):
                        results.append(f"• {names[0]}: {out}")
                        handled_any = True
                    else:
                        return None  # Неизвестное приложение, пусть пробует модель
                    continue

            # 3. Команда нажать кнопку (только если это последняя часть и нет других действий)
            # Для кнопок мы не можем использовать self.tools напрямую без чтения экрана,
            # поэтому отдаем это модели, НО только если это единственное действие.
            if len(parts) == 1 and BUTTON_RE.search(part):
                return None  # Отдаем модели, она вызовет screen_read и click

        if handled_any:
            return "\n".join(results)
        return None

    def _look_first(self, text, messages):
        """Read the screen before acting inside an application."""
        try:
            from . import desktop

            win = desktop.guess_window(text)

            if win is None and not SCREEN_WORDS.search(text):
                return

            look = self.tools.desktop.screen_read(
                win.title if win else ""
            )

        except Exception as e:
            print(f"[auto] screen_read failed: {e}", flush=True)
            return

        print(
            f"[auto] screen_read -> {str(look)[:3000]}",
            flush=True,
        )

        messages.append({
            "role": "user",
            "content": (
                "SYSTEM: screen_read was already called. "
                "Current screen:\n" + str(look)
            ),
        })

    @staticmethod
    def _tool_arguments(raw_args):
        """Support both JSON strings and dictionary arguments."""
        if isinstance(raw_args, str):
            parsed = json.loads(raw_args)
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            parsed = dict(raw_args)

        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object")

        return parsed

    def run(self, text, session="cli", confirm=None, on_tool=None):
        text = memory.clean(text)

        if not text.strip():
            return ""

        source_only = is_source_only(text)
        print(f"[agent] source_only={source_only}", flush=True)

        self.tools.confirm = confirm or (lambda q: False)

        if hasattr(self.tools, "desktop"):
            self.tools.desktop.reset()

        current_lookup = bool(
            CURRENT_REQUEST.search(text) and LOOKUP_REQUEST.search(text) and not ACTION_REQUEST.search(text)
            and not SCREEN_WORDS.search(text)
        )
        if current_lookup:
            today = datetime.date.today()
            today_text = today.strftime("%d.%m.%Y")
            cbr_url = DATED_SOURCE_URLS["cbr.ru", "/currency_base/daily"].format(today=today_text)
            system_prompt = CURRENT_LOOKUP_PROMPT.format(today=today_text, cbr_url=cbr_url)
            history = []
        else:
            system_prompt = self._system()
            history = memory.recent(session)
        messages = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": text},
        ]

        memory.add(session, "user", text)

        quick = self._quick(text)
        if quick is not None:
            # Если в запросе были действия, которые _quick не смог обработать (например, кнопки),
            # мы добавляем их результат в контекст и продолжаем цикл, чтобы модель доделала остальное.
            if "кнопку" in text.lower() or "button" in text.lower():
                messages.append({"role": "assistant", "content": "Быстрые команды выполнены:\n" + quick})
                messages.append({"role": "user",
                                 "content": "Теперь выполни оставшуюся часть запроса (например, работу с кнопками через screen_read и click)."})
            else:
                return self._finish(session, quick, [])

        wanted_files = requested_files(text)
        web_text = WEB_URL.sub("", text)
        web_read_only = bool(
            not wanted_files and len(WEB_URL.findall(text)) == 1
            and WEB_READ_REQUEST.search(web_text) and not ACTION_REQUEST.search(web_text)
        )
        desktop_task = not (web_read_only or current_lookup) and bool(DESKTOP_REQ.search(text))
        if desktop_task and not OPEN_WEB_URL.search(text):
            self._look_first(text, messages)

        save_nudges = 0
        nudges = 0
        ground_nudges = 0
        quote_fixes = 0
        empty_retries = 0
        invalid_streak = 0

        called_tool = False
        file_ops = []
        source_evidence = []
        web_evidence = []
        web_attempted = False
        good = []
        # Токены рассуждения тратятся из того же бюджета ответа: думающей модели
        # нужно больше места, и столько же надо резервировать при подгонке контекста.
        answer_budget = BASE_PREDICT * 2 if THINK else BASE_PREDICT
        seen_calls = {}
        last_screen = None
        browser_attempts = set()
        allow_browser_fallback = not NO_BROWSER.search(text)
        page_read = False
        available_tools = SCHEMAS
        if current_lookup:
            read_tools = {"fetch_url", "web_search"}
            available_tools = [schema for schema in SCHEMAS if schema["function"]["name"] in read_tools]
            answer_budget = min(answer_budget, 512)
        elif web_read_only:
            read_tools = WEB_READ_TOOLS if allow_browser_fallback else {"fetch_url", "web_search"}
            requested_identifiers = set(READ_IDENTIFIER.findall(web_text))
            available_tools = [
                schema for schema in SCHEMAS if schema["function"]["name"] in read_tools
            ]
            messages.append({
                "role": "user",
                "content": (
                    "SYSTEM: This request only asks for information. "
                    "After retrieving the requested data, answer directly in chat. "
                    "Preserve the requested entities and the source's date and units. "
                    "If the question names several items, report each one separately. "
                    "Say which data could not be verified."
                ),
            })
        step_limit = min(MAX_STEPS, CURRENT_LOOKUP_STEPS) if current_lookup else MAX_STEPS
        for step in range(step_limit):
            # Answer once a single-page read has retrieved text, or reserve
            # the last step for reporting what the other tools accomplished.
            final_step = page_read or (
                step == step_limit - 1 and step_limit > 2 and (called_tool or current_lookup)
            )
            if final_step and messages[-1].get("content") != FINAL_STEP:
                messages.append({"role": "user", "content": FINAL_STEP})
            step_tools = None if final_step else available_tools
            try:
                msg, history_msg = llm_chat(
                    messages=fit_context(
                        messages, step_tools, ctx=NUM_CTX, reserve=answer_budget + 100
                    ),
                    tools=step_tools,
                    options={
                        "num_ctx": NUM_CTX,
                        "num_predict": answer_budget,
                        "temperature": 0.1 if current_lookup else 0.7,
                        "top_p": 0.8,
                        "top_k": 20,
                    },
                )

            except Exception as e:
                error = f"Ошибка модели: {type(e).__name__}: {e}"
                print(f"[LLM ERROR] {error}", flush=True)
                return self._finish(session, error, file_ops)

            tool_calls = getattr(msg, "tool_calls", None) or []
            content = (getattr(msg, "content", None) or "").strip()
            thinking = getattr(msg, "thinking", None)

            print(
                f"[model] step={step + 1} content={bool(content)} "
                f"tool_calls={len(tool_calls)} thinking={bool(thinking)}",
                flush=True,
            )

            # 1. Process tool calls.
            if tool_calls:
                messages.append(history_msg)
                called_tool = True

                for call in tool_calls:
                    name = call.function.name
                    error = getattr(call.function, "error", None)
                    if (web_read_only or current_lookup) and (final_step or name not in read_tools):
                        error = "Tool unavailable for this request. Use existing page text to answer in chat."

                    try:
                        args = self._tool_arguments(
                            call.function.arguments
                        )
                    except Exception as e:
                        args = {}
                        if error is None:
                            error = f"Invalid tool arguments: {e}"

                    if error is None and not args and REQUIRED.get(name):
                        error = (
                            f"Error: {name} was called with empty arguments. "
                            f"Required: {', '.join(REQUIRED[name])}. "
                            "Nothing was executed."
                        )

                    if error is not None:
                        invalid_streak += 1
                        print(
                            f"[tool] INVALID {name}: {error}",
                            flush=True,
                        )

                        messages.append({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": name,
                            "content": str(error),
                        })

                        if invalid_streak >= 3:
                            return self._finish(
                                session,
                                "Остановлено: модель три раза подряд "
                                "прислала некорректный вызов инструмента "
                                "(возможно, ответ обрезан лимитом токенов). "
                                "Увеличь DAVE_NUM_PREDICT или попроси "
                                "более короткий документ.",
                                file_ops,
                            )
                        continue

                    invalid_streak = 0

                    if current_lookup and name == "fetch_url" and isinstance(args.get("url"), str):
                        try:
                            target = urlsplit(normalize_url(args["url"]))
                        except ValueError:
                            target = urlsplit("")
                        dated_source = DATED_SOURCE_URLS.get(
                            ((target.hostname or "").removeprefix("www."), target.path.rstrip("/"))
                        )
                        if dated_source and not target.query:
                            args = {**args, "url": dated_source.format(today=today_text)}

                    if on_tool:
                        on_tool(name, args)

                    fn = getattr(self.tools, name, None)

                    print(
                        f"[tool] {name} {str(args)[:200]}",
                        flush=True,
                    )

                    call_key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False, default=str))
                    try:
                        if name in REPEATABLE_READS and call_key in seen_calls:
                            out = (f"Skipped: you already called {name} with exactly these arguments, "
                                   "and its result is above. Use it, or change the query/URL.")
                        elif not fn or name.startswith("_"):
                            out = f"Unknown tool: {name}"
                        else:
                            out = fn(**args)

                    except TypeError as e:
                        signature = (
                            inspect.signature(fn) if fn else "unknown"
                        )
                        out = (
                            f"Error: wrong arguments for {name}: {e}. "
                            f"Expected: {signature}"
                        )

                    except Exception as e:
                        out = f"Error: {type(e).__name__}: {e}"

                    out = str(out)
                    if name == "screen_read" and out.startswith("ACTIVE WINDOW:"):
                        if out == last_screen:
                            out = (
                                "Screen unchanged. Use the previous screen result. "
                                "Take the next action only if you can identify it, "
                                "or explain what is blocking the task.\n\n" + out
                            )
                        else:
                            last_screen = out
                    else:
                        last_screen = None
                    if name in ("fetch_url", "browser_open"):
                        url = args.get("url")
                        if name == "fetch_url":
                            url = url or args.get("link") or args.get("page")
                        if isinstance(url, str):
                            url = normalize_url(url)
                            if name == "browser_open":
                                browser_attempts.add(url)
                            elif (
                                allow_browser_fallback and url and url not in browser_attempts
                                and not out.startswith("Error: HTTPError: HTTP Error 404")
                                and (out.startswith("Error:") or not out.split("LINKS ON THIS PAGE", 1)[0].strip())
                            ):
                                browser_attempts.add(url)
                                if on_tool:
                                    on_tool("browser_open", {"url": url})
                                print(f"[tool] browser_open fallback: {url}", flush=True)
                                try:
                                    browser_result = self.tools.browser_open(url)
                                except Exception as exc:
                                    browser_result = f"Error: {type(exc).__name__}: {exc}"

                                _, _, page_text = browser_result.partition("PAGE CONTENT:\n")
                                if page_text.strip() and not page_text.startswith("Could not read page content:"):
                                    out = "Browser fallback for the same URL:\n" + browser_result
                                    browser_key = ("browser_open", json.dumps(
                                        {"url": url}, sort_keys=True, ensure_ascii=False,
                                    ))
                                    seen_calls[browser_key] = True
                                else:
                                    failed_fetch = out if out.startswith("Error:") else "Error: page text unavailable."
                                    out = f"{failed_fetch}\nBrowser fallback did not retrieve page text: {browser_result}"
                    if name in REPEATABLE_READS and not out.startswith("Skipped:"):
                        seen_calls[call_key] = True

                    if web_read_only and name in ("fetch_url", "browser_open", "browser_text"):
                        page_text = out.split("LINKS ON THIS PAGE", 1)[0]
                        if usable_evidence([page_text], min_chars=1):
                            page_read = True
                            matching_lines = [
                                line for line in page_text.splitlines()
                                if requested_identifiers.intersection(READ_IDENTIFIER.findall(line))
                            ][:12]
                            if matching_lines:
                                out = "Matching lines from the page:\n" + "\n".join(matching_lines) + "\n\n" + out

                    print(
                        f"[tool] -> {out[:3000 if name == 'screen_read' else 500]}",
                        flush=True,
                    )

                    if name in FILE_TOOLS:
                        file_ops.append(classify(out))

                    if source_only and name in EVIDENCE_TOOLS:
                        source_evidence.append(out)

                    if current_lookup and name in read_tools:
                        web_attempted = True
                        if name == "fetch_url":
                            effective = EFFECTIVE_DATE.search(out)
                            source_day = _web_date(effective.group(1)) if effective else None
                            dated_official_page = url in (cbr_url, cbr_url.replace("www.", "", 1))
                            if source_day and (source_day > today or (source_day < today and not dated_official_page)):
                                out = (
                                    f"Error: the retrieved values take effect on {source_day:%d.%m.%Y}. "
                                    f"Fetch a source effective on {today:%d.%m.%Y}."
                                )
                        web_evidence.extend(usable_evidence([_clip(out.split("LINKS ON THIS PAGE", 1)[0])], min_chars=1))
                        if name == "fetch_url" and not out.startswith(("Error:", "Skipped:")) and url:
                            out = f"Source URL: {url}\n{out}"

                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": name,
                        "content": _clip(out),
                    })

                continue

            # 2. Source-only mode: require retrieved evidence.
            if source_only:
                good = usable_evidence(source_evidence)

                if not good:
                    if ground_nudges < 2:
                        ground_nudges += 1
                        messages.append(history_msg)
                        messages.append({
                            "role": "user",
                            "content": GROUND_NUDGE,
                        })
                        continue

                    return self._finish(
                        session,
                        NOT_VERIFIED,
                        file_ops,
                    )

            # 3. Retry empty responses.
            if not content:
                empty_retries += 1

                print(
                    f"[warning] Empty model response. "
                    f"Retry {empty_retries}/2",
                    flush=True,
                )

                if empty_retries <= 2:
                    messages.append(history_msg)
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your previous response was empty. "
                            "Continue the task using the available tools. "
                            "If the task is complete, provide a concise "
                            "final answer. Do not repeat completed actions."
                        ),
                    })
                    continue

                return self._finish(
                    session,
                    "Модель несколько раз вернула пустой ответ. "
                    "Проверь настройки модели, параметр THINK "
                    "и журнал [model].",
                    file_ops,
                )

            # 4. Do not claim an action was completed without a tool call.
            gave_up = bool(desktop_task and ASKS.search(content))

            if not called_tool and (CLAIM.search(content) or gave_up):
                if nudges < 2:
                    nudges += 1
                    messages.append(history_msg)
                    messages.append({
                        "role": "user",
                        "content": NUDGE_DESKTOP if gave_up else NUDGE,
                    })
                    continue

                if gave_up:
                    content += (
                        "\n\n⚠️ Агент не попытался выполнить "
                        "запрошенное действие."
                    )
                else:
                    content += (
                        "\n\n⚠️ Инструмент не вызывался, "
                        "поэтому действие не было выполнено."
                    )

            # 5. Check quotations against retrieved source text.
            if source_only:
                bad = unverified_quotes(content, good)

                if bad:
                    if quote_fixes < 1:
                        quote_fixes += 1
                        messages.append(history_msg)
                        messages.append({
                            "role": "user",
                            "content": (
                                "SYSTEM: these quotes do not appear in "
                                "the retrieved text: "
                                + "; ".join(f"'{b}'" for b in bad)
                                + ". Rewrite the answer using only exact "
                                "text from the source, or say "
                                "'Not verified from the source'."
                            ),
                        })
                        continue

                    content += (
                        "\n\n⚠️ Не найдено дословно в источнике: "
                        + "; ".join(f"«{b}»" for b in bad)
                    )

            if current_lookup:
                stated_today = CLAIMED_TODAY.search(content)
                claimed_values = set(DECIMAL_VALUE.findall(content.replace(",", ".")))
                retrieved_values = set(DECIMAL_VALUE.findall("\n".join(web_evidence).replace(",", ".")))
                if (
                    (stated_today and _web_date(stated_today.group(1)) != today)
                    or (web_attempted and not web_evidence)
                    or claimed_values - retrieved_values
                ):
                    return self._finish(session, "Не удалось подтвердить актуальные данные по найденным источникам.", file_ops)

            # 6. Ensure requested files were actually written.
            missing = [
                f for f in wanted_files
                if not attempted(f, file_ops)
            ]

            if missing:
                if save_nudges < 2:
                    save_nudges += 1
                    messages.append(history_msg)
                    messages.append({
                        "role": "user",
                        "content": (
                            "SYSTEM: the user asked you to save the "
                            "result to "
                            + ", ".join(missing)
                            + ", but write_file has not been called "
                            "for it. Call write_file now with the final "
                            "text, then give a short answer."
                        ),
                    })
                    continue

                content += (
                    "\n\n⚠️ Файл не был сохранён: "
                    + ", ".join(missing)
                )

            return self._finish(session, content, file_ops)

        return self._finish(
            session,
            "Достигнут лимит шагов. Задача могла быть выполнена не полностью.",
            file_ops,
        )
