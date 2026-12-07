
import datetime
import inspect
import json
import platform
import re

from .llm import chat as llm_chat

from . import memory
from .config import MAX_STEPS, MAX_TOOL_CHARS, NUM_CTX, THINK, WORKDIR
from .reporting import FILE_TOOLS, classify, compose
from .tools import SCHEMAS, Tools


SYSTEM = """You are D.A.V.E., a personal assistant running locally on the user's computer ({os_name}).
You have tools for files, the shell, web search, a browser and opening apps. Use them when they help; otherwise just answer.

To open/launch/start a program on the computer, call open_app (not run_shell). If it is not found, call list_apps and retry with the exact name.

COMPUTER CONTROL:
You cannot see the screen unless you call screen_read. Never guess what is open or what state an app is in.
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

NUDGE_DESKTOP = (
    "SYSTEM: You have not used any tool. "
    "Call screen_read and perform the requested action yourself. "
    "Do not ask the user to do something the app can show."
)

NUDGE = (
    "SYSTEM: You have not called any tool yet, so nothing has been done. "
    "If the user requested an action, call the appropriate tool NOW. "
    "Only answer in text if no action is needed."
)


class Agent:

    def __init__(self):
        self.tools = Tools()

    def _system(self):
        facts = "\n".join(
            f"- {item}" for _, item in memory.facts()
        ) or "(none yet)"

        os_name = {
            "Darwin": "macOS"
        }.get(platform.system(), platform.system())

        return SYSTEM.format(
            facts=facts,
            workdir=WORKDIR,
            os_name=os_name,
            today=datetime.date.today().strftime("%A, %d %B %Y"),
        )

    def _look_first(self, text, messages):
        """Read the screen before acting inside an application."""

        from . import desktop

        try:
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
            f"[auto] screen_read -> {look[:3000]}",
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
        """Support both OpenAI JSON strings and dictionary arguments."""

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

        self.tools.confirm = confirm or (lambda q: False)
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

        called_tool = False
        nudges = 0
        file_ops = []

        for step in range(MAX_STEPS):

            try:
                print(
                    f"[LLM] Request step={step + 1}",
                    flush=True,
                )

                msg, history_msg = llm_chat(
                    messages=messages,
                    tools=SCHEMAS,
                    options={
                        "num_ctx": NUM_CTX,
                        "num_predict": max(2048, 512) if THINK else 512,
                        "temperature": 0.7,
                        "top_p": 0.8,
                        "top_k": 20,
                    },
                )

            except Exception as e:
                error = f"Model connection error: {type(e).__name__}: {e}"
                print(f"[LLM ERROR] {error}", flush=True)
                memory.add(session, "assistant", error)
                return error

            # Add provider-specific assistant history.
            # The adapter must return a message compatible with its provider.
            messages.append(history_msg)

            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:

                reply = getattr(msg, "content", None) or "(no answer)"

                gave_up = bool(
                    desktop_task and ASKS.search(reply)
                )

                if not called_tool and (
                    CLAIM.search(reply) or gave_up
                ):
                    if nudges < 2:
                        nudges += 1
                        messages.append({
                            "role": "user",
                            "content": (
                                NUDGE_DESKTOP if gave_up else NUDGE
                            ),
                        })
                        continue

                    if gave_up:
                        reply += (
                            "\n\n⚠️ The agent did not try to perform "
                            "the requested action."
                        )

                    else:
                        reply += (
                            "\n\n⚠️ No tool was called, "
                            "so no changes were made."
                        )

                reply = compose(reply, file_ops)
                memory.add(session, "assistant", reply)
                return reply

            called_tool = True

            for call in tool_calls:

                try:
                    name = call.function.name
                    args = self._tool_arguments(
                        call.function.arguments
                    )

                except Exception as e:
                    print(
                        f"[TOOL ERROR] Invalid tool call: {e}",
                        flush=True,
                    )
                    continue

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

                print(
                    f"[tool] -> {str(out)[:3000 if name == 'screen_read' else 200]}",
                    flush=True,
                )

                if name in FILE_TOOLS:
                    file_ops.append(classify(str(out)))

                out = str(out)

                if len(out) > MAX_TOOL_CHARS:
                    out = out[:MAX_TOOL_CHARS] + "\n... (cut)"

                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": out,
                })

        reply = compose(
            "I stopped after too many steps. Try a smaller request.",
            file_ops,
        )

        memory.add(session, "assistant", reply)
        return reply
