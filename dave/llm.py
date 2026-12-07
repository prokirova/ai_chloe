
import json
from types import SimpleNamespace

import ollama
from openai import OpenAI

from .config import (
    LLM_PROVIDER,
    MODEL,
    THINK,
    LLAMA_BASE_URL,
    LLAMA_MODEL,
)

_client = None


def _parse_arguments(arguments):
    if isinstance(arguments, str):
        result = json.loads(arguments or "{}")
    elif isinstance(arguments, dict):
        result = arguments
    else:
        result = dict(arguments or {})

    if not isinstance(result, dict):
        raise ValueError("Tool arguments must be a JSON object")

    return result


def _ollama_messages(messages):
    result = []
    tool_names = {}

    for message in messages:
        role = message["role"]

        if role == "assistant" and message.get("tool_calls"):
            calls = []

            for call in message["tool_calls"]:
                function = call["function"]
                tool_names[call["id"]] = function["name"]

                calls.append({
                    "function": {
                        "name": function["name"],
                        "arguments": _parse_arguments(
                            function["arguments"]
                        ),
                    }
                })

            result.append({
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": calls,
            })

        elif role == "tool":
            result.append({
                "role": "tool",
                "tool_name": (
                    message.get("name")
                    or message.get("tool_name")
                    or tool_names.get(
                        message.get("tool_call_id"), ""
                    )
                ),
                "content": message.get("content") or "",
            })

        else:
            result.append({
                "role": role,
                "content": message.get("content") or "",
            })

    return result


def _openai_messages(messages):
    result = []

    for message in messages:
        role = message["role"]

        if role == "tool":
            result.append({
                "role": "tool",
                "tool_call_id": message["tool_call_id"],
                "content": message.get("content") or "",
            })

        elif role == "assistant" and message.get("tool_calls"):
            result.append({
                "role": "assistant",
                "content": message.get("content") or None,
                "tool_calls": message["tool_calls"],
            })

        else:
            result.append({
                "role": role,
                "content": message.get("content") or "",
            })

    return result


def chat(messages, tools, options):
    global _client

    if LLM_PROVIDER == "ollama":
        response = ollama.chat(
            model=MODEL,
            messages=_ollama_messages(messages),
            tools=tools,
            think=THINK,
            options=options,
            keep_alive="30m",
        )

        raw = response.message
        calls = []
        history_calls = []

        for i, call in enumerate(raw.tool_calls or []):
            name = call.function.name
            arguments = _parse_arguments(
                call.function.arguments
            )
            call_id = f"ollama-{len(messages)}-{i}"

            calls.append(SimpleNamespace(
                id=call_id,
                function=SimpleNamespace(
                    name=name,
                    arguments=arguments,
                ),
            ))

            history_calls.append({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(
                        arguments,
                        ensure_ascii=False,
                    ),
                },
            })

        history = {
            "role": "assistant",
            "content": raw.content or "",
        }

        if history_calls:
            history["tool_calls"] = history_calls

        return SimpleNamespace(
            content=raw.content or "",
            tool_calls=calls,
            thinking=getattr(raw, "thinking", None),
        ), history

    if LLM_PROVIDER == "llama":
        if _client is None:
            _client = OpenAI(
                base_url=LLAMA_BASE_URL,
                api_key="local",
                timeout=120.0,
            )

        print(
            f"[LLM] Provider=llama | Model={LLAMA_MODEL} "
            f"| URL={LLAMA_BASE_URL}",
            flush=True,
        )

        response = _client.chat.completions.create(
            model=LLAMA_MODEL,
            messages=_openai_messages(messages),
            tools=tools,
            temperature=options.get("temperature", 0.7),
            top_p=options.get("top_p", 0.8),
            max_tokens=options.get("num_predict", 512),
        )

        raw = response.choices[0].message
        calls = []
        history_calls = []

        for call in raw.tool_calls or []:
            name = call.function.name
            arguments = _parse_arguments(
                call.function.arguments
            )

            calls.append(SimpleNamespace(
                id=call.id,
                function=SimpleNamespace(
                    name=name,
                    arguments=arguments,
                ),
            ))

            history_calls.append({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(
                        arguments,
                        ensure_ascii=False,
                    ),
                },
            })

        history = {
            "role": "assistant",
            "content": raw.content or "",
        }

        if history_calls:
            history["tool_calls"] = history_calls

        return SimpleNamespace(
            content=raw.content or "",
            tool_calls=calls,
            thinking=getattr(raw, "reasoning_content", None),
        ), history

    raise ValueError(
        f"Unknown DAVE_PROVIDER: {LLM_PROVIDER}"
    )
