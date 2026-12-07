
import datetime
import inspect
import json
import platform
import re

from .llm import chat as llm_chat

from . import memory
from .config import MAX_STEPS, MAX_TOOL_CHARS, NUM_CTX, NUM_PREDICT, THINK, WORKDIR
from .grounding import EVIDENCE_TOOLS, is_source_only, unverified_quotes, usable_evidence
from .reporting import FILE_TOOLS, attempted, classify, compose, requested_files
from .tools import SCHEMAS, Tools


SYSTEM = """You are D.A.V.E., a personal assistant running locally on the user's computer ({os_name}).
You have tools for files, the shell, web search, a browser and opening apps. Use them when they help; otherwise just answer.

To open/launch/start a program on the computer, call open_app (not run_shell). If it is not found, call list_apps and retry with the exact name.

COMPUTER CONTROL:
- You cannot see the screen unless you call screen_read. Never guess what is open or what state an app is in.
- Before doing anything inside an app, call screen_read FIRST.
- Work in small steps: screen_read -> click/type_text/press_keys/scroll -> screen_read again.
- Never ask the user for information that the app itself can show.
- To type into a field, click the field first.
- Use switch_window to change windows and close_app to close a program.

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

        messages = [
            {"role": "system", "content": self._system()},
            *memory.recent(session),
            {"role": "user", "content": text},
        ]

        memory.add(session, "user", text)

        desktop_task = bool(DESKTOP_REQ.search(text))

        if desktop_task:
            self._look_first(text, messages)

        wanted_files = requested_files(text)

        save_nudges = 0
        nudges = 0
        ground_nudges = 0
        quote_fixes = 0
        empty_retries = 0
        invalid_streak = 0

        called_tool = False
        file_ops = []
        source_evidence = []
        good = []

        for step in range(MAX_STEPS):
            try:
                msg, history_msg = llm_chat(
                    messages=messages,
                    tools=SCHEMAS,
                    options={
                        "num_ctx": NUM_CTX,
                        "num_predict": NUM_PREDICT,
                        "temperature": 0.7,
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

                    if on_tool:
                        on_tool(name, args)

                    fn = getattr(self.tools, name, None)

                    print(
                        f"[tool] {name} {str(args)[:200]}",
                        flush=True,
                    )

                    try:
                        if not fn or name.startswith("_"):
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

                    print(
                        f"[tool] -> {out[:3000 if name == 'screen_read' else 500]}",
                        flush=True,
                    )

                    if name in FILE_TOOLS:
                        file_ops.append(classify(out))

                    if source_only and name in EVIDENCE_TOOLS:
                        source_evidence.append(out)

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
