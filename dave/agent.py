import datetime
import inspect
import re

import ollama
from .llm import chat as llm_chat

from . import memory
from .config import MAX_STEPS, MAX_TOOL_CHARS, MODEL, NUM_CTX, NUM_PREDICT, THINK, WORKDIR
from .grounding import EVIDENCE_TOOLS, is_source_only, unverified_quotes, usable_evidence
from .reporting import FILE_TOOLS, attempted, classify, compose, requested_files
from .tools import SCHEMAS, Tools

SYSTEM = """You are D.A.V.E., a personal assistant running locally on the user's Mac.
You have tools for files, the shell, web search and a browser. Use them when they help; otherwise just answer.
Today's date is {today}. Your own training data is OLD: you do not know what happened recently.
Tool results (web pages, search, files) are newer and more reliable than your memory. If a tool result contradicts what you remember, TRUST THE TOOL RESULT and report what it says, quoting the exact version/date from it. Do not call fetched data 'incorrect' just because it is newer than your knowledge.
Be concise and conversational.
CRITICAL: you can only change anything by CALLING a tool. Never say a file was created, changed or a command was run unless a tool result in this conversation confirms it. Do not ask the user to confirm in chat: the tool itself asks them, so just call the tool.
To create a new file, use write_file.
To replace the entire contents of an existing file, use write_file and clearly explain that it will overwrite the file.
To add text to an existing file without removing previous contents, use append_file.
Never claim a file was changed unless the tool confirms success.
The result of every file write is reported to the user automatically, so keep your own message short and do not repeat the path.
If a tool fails or the internet is unreachable, say so plainly. NEVER fill in current facts (software versions, prices, news, dates) from memory: your knowledge is outdated. For up-to-date facts use web_search, or fetch_url on an official page (for example python.org/downloads).
For anything involving payments, sending messages or deleting data, say what you will do first.
Your working folder is {workdir}. Relative paths and 'the folder' mean this folder.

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
- If the user asks to find, collect, compare or summarize information,
  continue browsing until the requested information is retrieved
  or you establish that it cannot be retrieved.
- After browser_open, inspect the page using browser_elements.
- Use the available browser tools to navigate to relevant sections
  and extract the requested information.
- Never ask the user what to do next when their request is already clear.
- Never invent page contents, match dates, times, opponents or tournaments.
- If the website cannot be accessed or the information cannot be found,
  explain exactly what failed.
- Before finishing, check that every requested field is either
  supported by retrieved data or explicitly marked unavailable.

SOURCE-GROUNDED TASKS:
- If the user says "use only this page", "use only retrieved information",
  "do not use your own knowledge", or equivalent:
  you MUST retrieve the source using a tool before answering.
- Never answer from training data when source-only mode is requested.
- If no source content was retrieved, do not provide factual answers.
- If a tool returns insufficient content, try another available retrieval method.
- Separate verified facts from unavailable information.
- Every factual claim must be supported by retrieved source content.
- If you cannot retrieve evidence, explicitly say "Not verified from the source".
- Do not pretend that a source confirms information you did not retrieve.
- A quotation counts as a definition ONLY if it actually defines the requested term. A sentence that merely mentions the term in a list is NOT a definition.
- If the retrieved page has no definition, say so, and use the "LINKS ON THIS PAGE" list from fetch_url to open the page that is likely to contain it. Never guess URLs.
- The explanation must restate only what the quotation says. Do not add facts from your own knowledge.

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

Known facts about the user:
{facts}"""

# replies that sound like "done" / "please confirm" without any tool having been called
CLAIM = re.compile(
    r"обновл|создан|создал|записан|записал|сохранен|сохранён|сохранил|удален|удалён|удалил|выполнен|выполнил|готово|подтверд|"
    r"updated|created|saved|written|wrote|deleted|executed|done|confirm",
    re.I,
)
NUDGE = (
    "SYSTEM: you have not called any tool yet, so nothing has been done. If the user asked for an action "
    "(write/create/change a file, run a command, search, open a page), call the right tool NOW. "
    "The tool asks the user for confirmation by itself. Only answer in text if no action is needed."
)

GROUND_NUDGE = (
    "SYSTEM: source-only mode. You have not retrieved usable source text yet. Do not answer from memory. "
    "Call fetch_url (preferred) or browser_open with the exact official URL now. "
    "If the page cannot be retrieved, say 'Not verified from the source'."
)
NOT_VERIFIED = (
    "Не подтверждено источником: не удалось получить текст страницы, а отвечать из памяти "
    "в этом режиме запрещено. Проверь ссылку или попробуй позже."
)

REQUIRED = {
    t["function"]["name"]: t["function"]["parameters"]["required"]
    for t in SCHEMAS
}


def _clip(out: str) -> str:
    """Keep a tool result inside the model's context window (Ollama silently drops what does not fit)."""
    if len(out) <= MAX_TOOL_CHARS:
        return out
    return out[:MAX_TOOL_CHARS] + f"\n[...truncated, {len(out) - MAX_TOOL_CHARS} more characters]"


class Agent:
    def __init__(self):
        self.tools = Tools()

    def _system(self):
        f = "\n".join(f"- {t}" for _, t in memory.facts()) or "(none yet)"
        return SYSTEM.format(facts=f, workdir=WORKDIR, today=datetime.date.today().strftime('%A, %d %B %Y'))

    def _finish(self, session, reply, file_ops):
        reply = compose(reply, file_ops)
        memory.add(session, "assistant", reply)
        return reply

    def run(self, text, session="cli", confirm=None, on_tool=None):
        text = memory.clean(text)
        if not text.strip():
            return ""

        source_only = is_source_only(text)
        print(f"[agent] source_only={source_only}", flush=True)

        self.tools.confirm = confirm or (lambda q: False)
        messages = [
            {"role": "system", "content": self._system()},
            *memory.recent(session),
            {"role": "user", "content": text},
        ]
        memory.add(session, "user", text)

        wanted_files = requested_files(text)
        save_nudges = 0
        called_tool = False
        nudges = ground_nudges = quote_fixes = empty_retries = 0
        invalid_streak = 0
        file_ops, source_evidence, good = [], [], []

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
            tool_calls = msg.tool_calls or []
            content = (msg.content or "").strip()
            thinking = getattr(msg, "thinking", None)
            print(
                f"[model] step={step + 1} content={bool(content)} "
                f"tool_calls={len(tool_calls)} thinking={bool(thinking)}",
                flush=True,
            )

            # 1) tool calls first
            if tool_calls:
                messages.append(history_msg)
                called_tool = True
                for call in tool_calls:
                    name = call.function.name
                    args = dict(call.function.arguments)
                    error = getattr(call.function, "error", None)

                    if error is None and not args and REQUIRED.get(name):
                        error = (
                            f"Error: {name} was called with empty arguments. "
                            f"Required: {', '.join(REQUIRED[name])}. "
                            "Nothing was executed."
                        )

                    if error is not None:
                        invalid_streak += 1
                        print(f"[tool] INVALID {name}: {error}", flush=True)
                        # every tool_call needs a tool reply with its id
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": name,
                            "content": error,
                        })
                        if invalid_streak >= 3:
                            return self._finish(
                                session,
                                "Остановлено: модель три раза подряд "
                                "прислала некорректный вызов инструмента "
                                "(вероятно, ответ обрезан лимитом токенов). "
                                "Увеличь DAVE_NUM_PREDICT или попроси "
                                "более короткий документ.",
                                file_ops,
                            )
                        continue

                    invalid_streak = 0
                    if on_tool:
                        on_tool(name, args)
                    fn = getattr(self.tools, name, None)
                    print(f"[tool] {name} {str(args)[:200]}", flush=True)
                    try:
                        if not fn or name.startswith("_"):
                            out = f"Unknown tool {name}"
                        else:
                            out = fn(**args)
                    except TypeError as e:
                        out = (
                            f"Error: wrong arguments for {name}: {e}. "
                            f"Expected: {inspect.signature(fn) if fn else 'unknown'}"
                        )
                    except Exception as e:
                        out = f"Error: {e}"
                    out = str(out)
                    print(f"[tool] -> {out[:500]}", flush=True)

                    if name in FILE_TOOLS:
                        file_ops.append(classify(out))
                    if source_only and name in EVIDENCE_TOOLS:
                        source_evidence.append(out)  # full text, for checking quotes later
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": name,
                        "content": out,
                    })
                continue

            # 2) source-only: no usable retrieved text -> no factual answer, whatever the model says
            if source_only:
                good = usable_evidence(source_evidence)
                if not good:
                    if ground_nudges < 2:
                        ground_nudges += 1
                        messages.append(history_msg)
                        messages.append({"role": "user", "content": GROUND_NUDGE})
                        continue
                    return self._finish(session, NOT_VERIFIED, file_ops)

            # 3) empty answer is not a finished task
            if not content:
                empty_retries += 1
                print(f"[warning] Empty model response. Retry {empty_retries}/2", flush=True)
                if empty_retries <= 2:
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your previous response was empty. "
                            "Continue the task using the available tools. "
                            "If the task is complete, provide a concise final answer. "
                            "Do not repeat completed actions."
                        ),
                    })
                    continue
                return self._finish(
                    session,
                    "Модель несколько раз вернула пустой ответ. "
                    "Проверь настройки Ollama, параметр THINK и журнал [model].",
                    file_ops,
                )

            # 4) "done" without any tool call
            if not called_tool and CLAIM.search(content):
                if nudges < 2:
                    nudges += 1
                    messages.append(msg)
                    messages.append({"role": "user", "content": NUDGE})
                    continue
                content += "\n\n⚠️ Инструмент не вызывался, поэтому действие не было выполнено."

            # 5) source-only: every long quotation must really be in the retrieved text
            if source_only:
                bad = unverified_quotes(content, good)
                if bad:
                    if quote_fixes < 1:
                        quote_fixes += 1
                        messages.append(history_msg)
                        messages.append({
                            "role": "user",
                            "content": (
                                    "SYSTEM: these quotes do not appear in the retrieved text: "
                                    + "; ".join(f"'{b}'" for b in bad)
                                    + ". Rewrite the answer using only exact text from the source, "
                                      "or say 'Not verified from the source'."
                            ),
                        })
                        continue
                    content += "\n\n⚠️ Не найдено дословно в источнике: " + "; ".join(f"«{b}»" for b in bad)

            # 6) the user asked to save the result to a named file: the task is not done until that was attempted
            missing = [f for f in wanted_files if not attempted(f, file_ops)]
            if missing:
                if save_nudges < 2:
                    save_nudges += 1
                    messages.append(history_msg)
                    messages.append({
                        "role": "user",
                        "content": (
                                "SYSTEM: the user asked you to save the result to "
                                + ", ".join(missing)
                                + ", but write_file has not been called for it. Call write_file now with the final text, "
                                  "then give a short answer."
                        ),
                    })
                    continue
                content += "\n\n⚠️ Файл не был сохранён: " + ", ".join(missing)

            return self._finish(session, content, file_ops)

        return self._finish(
            session,
            "Достигнут лимит шагов. Задача могла быть выполнена не полностью.",
            file_ops,
        )