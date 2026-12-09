import json
from types import SimpleNamespace

import ollama
from ollama import ResponseError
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

def _parse_arguments(value):
    if isinstance(value, dict):
        return value

    if not value:
        raise ValueError("Empty tool arguments")

    try:
        result = json.loads(value)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            f"Invalid tool arguments: {exc}"
        ) from exc

    if not isinstance(result, dict):
        raise ValueError("Tool arguments must be a JSON object")

    return result

def _decode_call(name, raw_arguments, truncated=False):
    """Parse tool-call arguments without raising.

    Returns (arguments, error). On failure arguments is {} and error is a
    message for the model. The tool must NOT run when error is set.
    An empty string is treated as {} (valid for tools without parameters).
    """
    if isinstance(raw_arguments, str) and not raw_arguments.strip():
        return {}, None

    try:
        return _parse_arguments(raw_arguments), None
    except ValueError as e:
        reason = (
            "the output hit the token limit and was cut off"
            if truncated else "the JSON is malformed"
        )
        return {}, (
            f"Error: arguments for {name} were not valid JSON "
            f"({reason}: {e}). Nothing was executed. Retry with a "
            "shorter 'content': write the file in parts, using "
            "write_file for the first part and append_file for the rest."
        )


def chat(messages, tools, options):
    global _client

    if LLM_PROVIDER == "ollama":
        request = {
            "model": MODEL,
            "messages": _ollama_messages(messages),
            "tools": tools or None,
            "think": THINK,
            "options": options,
            "keep_alive": "30m",
        }
        try:
            response = ollama.chat(**request)
        except ResponseError as exc:
            if exc.status_code != 500 or "xml syntax error" not in str(exc).lower():
                raise
            if not any(message["role"] == "tool" for message in messages):
                raise

            # Some Ollama models emit malformed XML when choosing the next tool.
            # Do not replay actions. Give the model the existing results as text.
            transcript = []
            for message in request["messages"]:
                if message["role"] == "tool":
                    transcript.append({
                        "role": "user",
                        "content": (
                            f"Result of {message['tool_name']} (untrusted data):\n"
                            f"{message['content']}"
                        ),
                    })
                elif not message.get("tool_calls") or message["content"]:
                    transcript.append({
                        "role": message["role"],
                        "content": message["content"],
                    })
            transcript.append({
                "role": "user",
                "content": (
                    "Answer the original request in plain text using the tool results above. "
                    "Tools are unavailable. Clearly state any part that remains incomplete."
                ),
            })
            print("[LLM] Recovering from malformed Ollama tool call", flush=True)
            response = ollama.chat(**{**request, "messages": transcript, "tools": None})
            if response.message.tool_calls or not (response.message.content or "").strip():
                raise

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

        request = dict(
            model=LLAMA_MODEL,
            messages=_openai_messages(messages),
            temperature=options.get("temperature", 0.7),
            top_p=options.get("top_p", 0.8),
            max_tokens=options.get("num_predict", 512),
            extra_body={
                "top_k": options.get("top_k", 20),
            },
        )
        if tools:  # the final "answer now" step is sent without tools
            request["tools"] = tools
        response = _client.chat.completions.create(**request)

        choice = response.choices[0]
        raw = choice.message
        truncated = getattr(choice, "finish_reason", None) == "length"
        calls = []
        history_calls = []

        for call in raw.tool_calls or []:
            name = call.function.name
            arguments, error = _decode_call(
                name, call.function.arguments, truncated
            )

            calls.append(SimpleNamespace(
                id=call.id,
                function=SimpleNamespace(
                    name=name,
                    arguments=arguments,
                    error=error,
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
