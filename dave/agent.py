import datetime
import inspect
import platform
import re

import ollama

from . import memory
from .config import MAX_STEPS, MAX_TOOL_CHARS, MODEL, NUM_CTX, THINK, WORKDIR
from .reporting import FILE_TOOLS, classify, compose
from .tools import SCHEMAS, Tools

SYSTEM = """You are D.A.V.E., a personal assistant running locally on the user's computer ({os_name}).
You have tools for files, the shell, web search, a browser and opening apps. Use them when they help; otherwise just answer.
To open/launch/start a program on the computer, call open_app (not run_shell). If it is not found, call list_apps and retry with the exact name.
COMPUTER CONTROL: you can NOT see the screen unless you call screen_read. Never guess what is open or what state an app is in.
- Before doing anything inside an app (or when the user says they are in some app), call screen_read FIRST and act on what it shows.
- Never ask the user to log in, open something or do a step themselves unless screen_read shows it is really needed (e.g. a login form is on screen).
- Work in small steps: screen_read -> click (by the number from screen_read) / type_text / press_keys / scroll -> screen_read again to check the result.
- NEVER ask the user for information that the app itself can show (their name, ID, profile, settings): navigate there by clicking. If the app is open, the user is normally logged in.
- If the needed button is not in the list, it is usually behind the user's name/avatar, a menu (☰, ..., ▼) or a tab: click that, then screen_read again. Keep going until the goal is on screen, then tell the user briefly what is shown.
- Example: "open my Steam profile" -> screen_read('steam') -> the top menu shows the user's NAME next to 'STORE', 'LIBRARY', 'COMMUNITY' (or the avatar in the top-right corner) -> click it -> screen_read -> if a menu opened, click 'Profile' / 'Профиль' -> screen_read to confirm.
- To type into a field, click the field first. Use switch_window to change windows and close_app to close a program.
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
Known facts about the user:
{facts}"""


# replies that sound like "done" / "please confirm" without any tool having been called
CLAIM = re.compile(
    r"обновл|создан|создал|записан|записал|сохранен|сохранён|сохранил|удален|удалён|удалил|выполнен|выполнил|готово|подтверд|"
    r"\bоткрыл|\bоткрыт[оаы]?\b|\bзапустил|\bзапущен|\bзакрыл|\bзакрыт[оаы]?\b|\bнажал|\bкликнул|\bввёл|\bввел|\bпереключил|"
    r"updated|created|saved|written|wrote|deleted|executed|done|confirm|opened|launched|started|closed|clicked|typed|switched",
    re.I,
)
# the model refuses or asks the user for something instead of acting
ASKS = re.compile(
    r"не могу|не удалось|не получится|предостав|укажите|сообщите|уточните|пришлите|напишите ваш|"
    r"can'?t|cannot|unable|please provide|need your|tell me your",
    re.I,
)
# requests about apps / the screen: D.A.V.E. looks at the screen before the model answers
DESKTOP_REQ = re.compile(
    r"зайди|зайти|открой|нажми|кликни|закрой|переключи|включи|выключи|найди|посмотри|прокрути|напиши в|введи|"
    r"экран|окн[оеау]|приложени|программ|"
    r"\b(go to|open|click|press|close|switch|scroll|type|screen|window|app)\b",
    re.I,
)
SCREEN_WORDS = re.compile(r"экран|окн[оеау]|приложени|программ|screen|window", re.I)
NUDGE_DESKTOP = (
    "SYSTEM: you did not use any tool. You CAN see and control the user's computer: the screen is shown above "
    "(or call screen_read). Do the task yourself: pick the right item and call click, then screen_read again. "
    "Do NOT ask the user for an ID, login or other data that the open app can show."
)
NUDGE = (
    "SYSTEM: you have not called any tool yet, so nothing has been done. If the user asked for an action "
    "(write/create/change a file, run a command, search, open a page, open/close an app, look at the screen, click, type), "
    "call the right tool NOW. "
    "The tool asks the user for confirmation by itself. Only answer in text if no action is needed."
)


class Agent:
    def __init__(self):
        self.tools = Tools()

    def _system(self):
        f = "\n".join(f"- {t}" for _, t in memory.facts()) or "(none yet)"
        os_name = {"Darwin": "macOS"}.get(platform.system(), platform.system())
        return SYSTEM.format(facts=f, workdir=WORKDIR, os_name=os_name,
                             today=datetime.date.today().strftime('%A, %d %B %Y'))

    def _look_first(self, text, messages):
        """If the request is about an open app (or the screen), read the screen now so the model sees it."""
        from . import desktop
        try:
            win = desktop.guess_window(text)
            if win is None and not SCREEN_WORDS.search(text):
                return
            look = self.tools.desktop.screen_read(win.title if win else "")
        except Exception as e:
            print(f"[auto] screen_read failed: {e}", flush=True)
            return
        print(f"[auto] screen_read -> {look[:3000]}", flush=True)
        messages.append({"role": "user", "content":
                         "SYSTEM: screen_read was already called for this request. The screen right now:\n" + look})

    def run(self, text, session="cli", confirm=None, on_tool=None):
        text = memory.clean(text)
        self.tools.confirm = confirm or (lambda q: False)
        self.tools.desktop.reset()  # each request starts from the window the user is looking at now
        messages = [{"role": "system", "content": self._system()}, *memory.recent(session), {"role": "user", "content": text}]
        memory.add(session, "user", text)
        desktop_task = bool(DESKTOP_REQ.search(text))
        if desktop_task:
            self._look_first(text, messages)
        called_tool, nudges = False, 0
        file_ops = []  # what write_file / append_file REALLY did, as reported by the tools
        for _ in range(MAX_STEPS):
            msg = ollama.chat(model=MODEL, messages=messages, tools=SCHEMAS, think=THINK,
                              options={"num_ctx": NUM_CTX}).message
            messages.append(msg)
            if not msg.tool_calls:
                reply = msg.content or "(no answer)"
                gave_up = desktop_task and ASKS.search(reply)
                if not called_tool and (CLAIM.search(reply) or gave_up):
                    if nudges < 2:  # the model talked about doing something without doing it: push it to act
                        nudges += 1
                        messages.append({"role": "user", "content": NUDGE_DESKTOP if gave_up else NUDGE})
                        continue
                if gave_up and not called_tool:
                    reply += "\n\n⚠️ The agent did not try to do it on screen. Try /new and ask again."
                    memory.add(session, "assistant", reply)
                    return reply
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
                print(f"[tool] -> {str(out)[:3000 if name == 'screen_read' else 200]}", flush=True)
                if name in FILE_TOOLS:
                    file_ops.append(classify(str(out)))
                out = str(out)
                if len(out) > MAX_TOOL_CHARS:
                    out = out[:MAX_TOOL_CHARS] + "\n... (cut)"
                messages.append({"role": "tool", "tool_name": name, "content": out})
        return compose("I stopped after too many steps. Try a smaller request.", file_ops)