"""Model backends: local Ollama and OpenAI-compatible HTTP providers."""

import json
import time
from types import SimpleNamespace

import ollama
from ollama import ResponseError
from openai import OpenAI, RateLimitError

from .config import LLM_PROVIDER, MODEL, THINK, PROVIDERS


_client = None
_client_key = None


# ---------------------------------------------------------------------------
# Message conversion
# ---------------------------------------------------------------------------

def _parse_arguments(value):
    """Turn tool arguments into a dict, or raise ValueError."""
    if isinstance(value, dict):
        return value

    if not value:
        raise ValueError("Empty tool arguments")

    try:
        result = json.loads(value)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid tool arguments: {exc}") from exc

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
                        "arguments": _parse_arguments(function["arguments"]),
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
                    or tool_names.get(message.get("tool_call_id"), "")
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


def _history_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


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
    except ValueError as exc:
        reason = (
            "the output hit the token limit and was cut off"
            if truncated else "the JSON is malformed"
        )
        return {}, (
            f"Error: arguments for {name} were not valid JSON "
            f"({reason}: {exc}). Nothing was executed. Retry with a "
            "shorter 'content': write the file in parts, using "
            "write_file for the first part and append_file for the rest."
        )


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

def _ollama_recovery(messages, exc):
    """Answer from existing tool results when Ollama emits malformed XML.

    Some models produce broken XML while choosing the next tool. Actions must
    not be replayed, so the tool results are handed over as plain text.

    Returns the replacement message list, or None if the error is unrelated.
    """
    if exc.status_code != 500 or "xml syntax error" not in str(exc).lower():
        return None

    if not any(message["role"] == "tool" for message in messages):
        return None

    transcript = []

    for message in _ollama_messages(messages):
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

    return transcript


def _chat_ollama(messages, tools, options):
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
        transcript = _ollama_recovery(messages, exc)
        if transcript is None:
            raise

        print("[LLM] Recovering from malformed Ollama tool call", flush=True)
        response = ollama.chat(**{**request, "messages": transcript, "tools": None})

        if response.message.tool_calls or not (response.message.content or "").strip():
            raise

    raw = response.message
    calls = []
    history_calls = []

    for index, call in enumerate(raw.tool_calls or []):
        name = call.function.name
        arguments = _parse_arguments(call.function.arguments or "{}")
        call_id = f"ollama-{len(messages)}-{index}"

        calls.append(SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name=name, arguments=arguments),
        ))
        history_calls.append(_history_call(call_id, name, arguments))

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


# ---------------------------------------------------------------------------
# OpenAI-compatible providers (llama, zai, kimi, ...)
# ---------------------------------------------------------------------------

def _complete_zai(create, request):
    for delay in (2, 5, None):
        try:
            return create(**request)
        except RateLimitError as exc:
            code = str(exc.code or "")
            if not code and isinstance(exc.body, dict):
                error = exc.body.get("error", {})
                if isinstance(error, dict):
                    code = str(error.get("code") or "")
            if code and code not in {"1302", "1305", "429"}:
                raise RuntimeError(f"Z.ai отклонил запрос (HTTP 429, код {code}): {exc.message}") from exc

            wait = delay
            try:
                if delay is not None:
                    wait = max(delay, float(exc.response.headers.get("retry-after", "")))
            except ValueError:
                pass
            if wait is None or wait > 15:
                overloaded = code == "1305" or "overloaded" in exc.message.lower()
                reason = "временно перегружен" if overloaded else "временно ограничивает запросы"
                raise RuntimeError(f"Z.ai {reason} (HTTP 429). Повтори запрос позже.") from exc
            print(f"[LLM] Z.ai HTTP 429, retry in {wait:g}s", flush=True)
            time.sleep(wait)


def _chat_openai_compatible(messages, tools, options):
    global _client, _client_key

    spec = PROVIDERS.get(LLM_PROVIDER)
    if spec is None:
        raise ValueError(f"Unknown DAVE_PROVIDER: {LLM_PROVIDER}")

    if not spec["api_key"]:
        raise ValueError(
            f"DAVE_{LLM_PROVIDER.upper()}_KEY is empty: add the API key to .env"
        )

    # The client caches its base_url, so a provider switch needs a new one.
    client_key = (spec["base_url"], spec["api_key"])
    if _client is None or _client_key != client_key:
        _client = OpenAI(
            base_url=spec["base_url"],
            api_key=spec["api_key"],
            timeout=180.0,
            **({"max_retries": 0} if LLM_PROVIDER == "zai" else {}),
        )
        _client_key = client_key

    print(
        f"[LLM] Provider={LLM_PROVIDER} | Model={spec['model']} "
        f"| URL={spec['base_url']}",
        flush=True,
    )

    out_messages = _openai_messages(messages)
    if spec["normalize_content"]:
        # Some OpenAI-compatible APIs reject content=None.
        for message in out_messages:
            if message.get("content") is None:
                message["content"] = ""

    temperature = min(
        float(options.get("temperature", 0.7)),
        spec["max_temperature"],
    )

    request = {
        "model": spec["model"],
        "messages": out_messages,
        "temperature": temperature,
        "top_p": float(options.get("top_p", 0.8)),
        "max_tokens": int(options.get("num_predict", 512)),
    }

    extra = {key: options[key] for key in spec["extra_keys"] if key in options}
    extra.update(spec["extra_body"])
    for key in spec["drop"]:
        extra.pop(key, None)
    if extra:
        request["extra_body"] = extra

    if tools and spec["max_tools"] and len(tools) > spec["max_tools"]:
        print(
            f"[LLM] {LLM_PROVIDER} accepts {spec['max_tools']} tools max, "
            f"sending the first {spec['max_tools']} of {len(tools)}",
            flush=True,
        )
        tools = tools[: spec["max_tools"]]

    if tools:  # the final "answer now" step is sent without tools
        request["tools"] = tools

    create = _client.chat.completions.create
    response = _complete_zai(create, request) if LLM_PROVIDER == "zai" else create(**request)

    choice = response.choices[0]
    raw = choice.message
    truncated = getattr(choice, "finish_reason", None) == "length"
    calls = []
    history_calls = []

    for call in raw.tool_calls or []:
        name = call.function.name
        arguments, error = _decode_call(name, call.function.arguments, truncated)

        calls.append(SimpleNamespace(
            id=call.id,
            function=SimpleNamespace(
                name=name,
                arguments=arguments,
                error=error,
            ),
        ))
        history_calls.append(_history_call(call.id, name, arguments))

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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def chat(messages, tools, options):
    if LLM_PROVIDER == "ollama":
        return _chat_ollama(messages, tools, options)

    return _chat_openai_compatible(messages, tools, options)
