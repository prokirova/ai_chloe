import datetime
import inspect
import re

import ollama

from . import memory
from .config import MAX_STEPS, MODEL, THINK, WORKDIR
from .reporting import FILE_TOOLS, classify, compose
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


class Agent:
    def __init__(self):
        self.tools = Tools()

    def _system(self):
        f = "\n".join(f"- {t}" for _, t in memory.facts()) or "(none yet)"
        return SYSTEM.format(facts=f, workdir=WORKDIR, today=datetime.date.today().strftime('%A, %d %B %Y'))

    def run(self, text, session="cli", confirm=None, on_tool=None):
        text = memory.clean(text)

        if not text.strip():
            return ""
        self.tools.confirm = confirm or (lambda q: False)
        messages = [{"role": "system", "content": self._system()}, *memory.recent(session), {"role": "user", "content": text}]
        memory.add(session, "user", text)
        called_tool, nudges = False, 0
        file_ops = []  # what write_file / append_file REALLY did, as reported by the tools
        for _ in range(MAX_STEPS):

            msg = ollama.chat(
                model=MODEL,
                messages=messages,
                tools=SCHEMAS,
                think=THINK,
                options={
                    "num_ctx": 4096,
                    "num_predict": 256,
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                },
                keep_alive="30m",
            ).message

            messages.append(msg)
            if not msg.tool_calls:
                reply = msg.content or "(no answer)"
                if not called_tool and CLAIM.search(reply):
                    if nudges < 2:  # the model talked about doing something without doing it: push it to act
                        nudges += 1
                        messages.append({"role": "user", "content": NUDGE})
                        continue
                    reply += "\n\n⚠️ No tool was actually called, so nothing was changed."
                reply = compose(reply, file_ops)
                memory.add(session, "assistant", reply)
                return reply
            called_tool = True
            for call in msg.tool_calls:
                name, args = call.function.name, dict(call.function.arguments)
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
                    out = f"Error: wrong arguments for {name}: {e}. Expected: {inspect.signature(fn)}"
                except Exception as e:  # report errors to the model so it can recover
                    out = f"Error: {e}"
                print(f"[tool] -> {str(out)[:200]}", flush=True)
                if name in FILE_TOOLS:
                    file_ops.append(classify(str(out)))
                messages.append({"role": "tool", "tool_name": name, "content": str(out)})
        return compose("I stopped after too many steps. Try a smaller request.", file_ops)