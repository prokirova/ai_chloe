"""Model backends: local Ollama and OpenAI-compatible HTTP providers."""

import json
import time
from dataclasses import replace
from threading import Lock
from types import SimpleNamespace

import httpx
import ollama
from ollama import ResponseError
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

from . import execution
from .config import LLM_PROVIDER, MODEL, PROVIDERS, THINK
from .local_server import server
from .models import LOCAL_HOSTS

_client_lock = Lock()
_client = None
_client_key = None


class ModelError(RuntimeError):
    """A message prepared for the user, without provider payloads or credentials."""


class ModelNotFound(ValueError):
    """The provider answered but does not serve the selected model."""


class ModelServerUnavailable(ValueError):
    """The configured server is offline or still loading the model."""


def model_error(exc, profile=None):
    """Never put an SDK error, prompt, or provider response into chat history."""
    if isinstance(exc, ModelError):
        return str(exc)
    if isinstance(exc, MemoryError):
        return "Недостаточно памяти для ответа. Освободите память или сократите запрос и повторите попытку."
    provider = profile.provider if profile else LLM_PROVIDER
    name = {"llama": "llama.cpp", "ollama": "Ollama", "zai": "Z.ai"}.get(provider, "модели")
    if isinstance(exc, (APIStatusError, ResponseError)):
        status = getattr(exc, "status_code", None)
        code = f" (HTTP {status})" if type(status) is int and 100 <= status <= 599 else ""
        return f"Сервер {name} отклонил запрос{code}. Проверьте /model и настройки провайдера."
    if isinstance(exc, (APIConnectionError, httpx.HTTPError, ConnectionError, TimeoutError)):
        return f"Сервер {name} недоступен. Проверьте подключение и /model."
    return f"Не удалось получить ответ от {name}. Проверьте настройки модели и размер запроса."


def _http_client(url):
    # Keep loopback traffic local. Never redirect a request carrying authorization or chat data.
    return httpx.Client(trust_env=httpx.URL(url).host not in LOCAL_HOSTS, follow_redirects=False)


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
    if not truncated and isinstance(raw_arguments, str) and not raw_arguments.strip():
        return {}, None

    try:
        if truncated:
            raise ValueError("Incomplete model response")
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


def _ollama_complete(request):
    preview = execution.preview()
    if not preview:
        return ollama.chat(**request)
    text, calls = [], []
    with ollama.Client(follow_redirects=False, trust_env=False, timeout=180) as client:
        for part in client.chat(**request, stream=True):
            message = part.message
            calls.extend(message.tool_calls or [])
            if message.content:
                text.append(message.content)
                if not calls:
                    preview(message.content)
            if part.done:
                return SimpleNamespace(
                    message=SimpleNamespace(content="".join(text), tool_calls=calls),
                    done_reason=part.done_reason,
                )
    raise ModelError("Неполный ответ Ollama. Вызовы не выполнены.")


def _chat_ollama(messages, tools, options, profile=None):
    request = {
        "model": profile.model if profile else MODEL,
        "messages": _ollama_messages(messages),
        "tools": tools or None,
        "think": profile.think if profile else THINK,
        "options": options,
        "keep_alive": "30m",
    }

    try:
        response = _ollama_complete(request)
    except ResponseError as exc:
        transcript = _ollama_recovery(messages, exc)
        if transcript is None:
            raise

        print("[LLM] Recovering from malformed Ollama tool call", flush=True)
        response = _ollama_complete({**request, "messages": transcript, "tools": None})

        if response.message.tool_calls or not (response.message.content or "").strip():
            raise

    raw = response.message
    return _response(raw, len(messages), "ollama", getattr(response, "done_reason", "") == "length")


def _response(raw, turn, provider, truncated=False):
    """Accept structured calls only. Never execute markup in user-visible text."""
    calls, history_calls = [], []
    incoming = getattr(raw, "tool_calls", None) or []
    legacy = getattr(raw, "function_call", None)
    if legacy and not incoming:
        incoming = [SimpleNamespace(function=legacy)]
    ids = set()
    for index, call in enumerate(incoming):
        function = call.function
        name = function.name
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Missing tool name")
        arguments, error = _decode_call(name, function.arguments, truncated)
        call_id = getattr(call, "id", None)
        if not isinstance(call_id, str) or not call_id or call_id in ids:
            call_id = f"{provider}-{turn}-{index}"
            while call_id in ids:
                call_id += "_"
        ids.add(call_id)
        calls.append(SimpleNamespace(id=call_id, function=SimpleNamespace(
            name=name, arguments=arguments, error=error)))
        history_calls.append(_history_call(call_id, name, arguments))
    content = raw.content or ""
    history = {"role": "assistant", "content": content}
    if history_calls:
        history["tool_calls"] = history_calls
    return SimpleNamespace(content=content, tool_calls=calls, truncated=truncated,
                           thinking=getattr(raw, "thinking", None) or getattr(raw, "reasoning_content", None)), history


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
                detail = f", код {code}" if code.isdecimal() and len(code) <= 8 else ""
                raise ModelError(f"Z.ai отклонил запрос (HTTP 429{detail}). Проверьте лимиты API.") from exc

            wait = delay
            try:
                if delay is not None:
                    wait = max(delay, float(exc.response.headers.get("retry-after", "")))
            except ValueError:
                pass
            if wait is None or wait > 15:
                overloaded = code == "1305" or "overloaded" in exc.message.lower()
                reason = "временно перегружен" if overloaded else "временно ограничивает запросы"
                raise ModelError(f"Z.ai {reason} (HTTP 429). Повтори запрос позже.") from exc
            print(f"[LLM] Z.ai HTTP 429, retry in {wait:g}s", flush=True)
            time.sleep(wait)


def _local_stream(create, request, turn, provider="llama"):
    """Read OpenAI-compatible inference, releasing no calls until a complete finish event."""
    text = []
    parts = {}
    finish = None
    preview = execution.preview()
    request = dict(request, stream=True)
    stream = _complete_zai(create, request) if provider == "zai" else create(**request)
    try:
        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if delta and delta.content:
                text.append(delta.content)
                if preview and not parts:
                    preview(delta.content)
            for call in getattr(delta, "tool_calls", None) or ():
                if not isinstance(call.index, int) or not 0 <= call.index < 64:
                    raise ValueError("Неверный индекс функции в потоке.")
                item = parts.setdefault(call.index, SimpleNamespace(
                    id=None, function=SimpleNamespace(name="", arguments="")))
                if call.id:
                    if item.id and item.id != call.id:
                        raise ValueError("Идентификатор вызова изменился во время генерации.")
                    item.id = call.id
                if call.function:
                    item.function.name += call.function.name or ""
                    item.function.arguments += call.function.arguments or ""
            if choice.finish_reason:
                finish = choice.finish_reason
                break
    finally:
        stream.close()
    if finish not in {"stop", "tool_calls", "length"} or set(parts) != set(range(len(parts))):
        raise ValueError(f"Получен неполный ответ {provider}. Вызовы не выполнены.")
    raw = SimpleNamespace(content="".join(text), tool_calls=[parts[i] for i in range(len(parts))])
    return _response(raw, turn, provider, finish == "length")


def _chat_openai_compatible(messages, tools, options, profile=None):
    global _client, _client_key

    provider = profile.provider if profile else LLM_PROVIDER
    spec = PROVIDERS.get(provider)
    if spec is None:
        raise ValueError(f"Unknown CHLOE_PROVIDER: {provider}")

    if not spec["api_key"]:
        raise ValueError(
            f"CHLOE_{provider.upper()}_KEY is empty: add the API key to .env"
        )

    if profile:
        spec = {**spec, "model": profile.model}
        if profile.gguf:
            spec["base_url"], spec["api_key"] = server.start(profile)

    # The client caches its base_url, so a provider switch needs a new one.
    client_key = (spec["base_url"], spec["api_key"])
    with _client_lock:
        if _client is None or _client_key != client_key:
            if _client is not None and hasattr(_client, "close"):
                _client.close()
            _client = OpenAI(
                base_url=spec["base_url"],
                api_key=spec["api_key"],
                timeout=180.0,
                max_retries=0,
                http_client=_http_client(spec["base_url"]),
            )
            _client_key = client_key
        client = _client

    print(f"[LLM] Provider={provider}", flush=True)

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
    if provider == "llama":
        extra["chat_template_kwargs"] = {"enable_thinking": profile.think if profile else THINK}
    if profile and provider == "zai":
        extra["thinking"] = {"type": "enabled" if profile.think else "disabled"}
    if extra:
        request["extra_body"] = extra

    if tools and spec["max_tools"] and len(tools) > spec["max_tools"]:
        print(
            f"[LLM] {provider} accepts {spec['max_tools']} tools max, "
            f"sending the first {spec['max_tools']} of {len(tools)}",
            flush=True,
        )
        tools = tools[: spec["max_tools"]]

    if tools:  # the final "answer now" step is sent without tools
        request["tools"] = tools

    create = client.chat.completions.create
    try:
        if execution.preview() or (profile and profile.gguf and options.get("stream_local")):
            return _local_stream(create, request, len(messages), provider)
        response = _complete_zai(create, request) if provider == "zai" else create(**request)
    except (APIStatusError, APIConnectionError) as exc:
        if provider == "llama":
            raise  # The local runtime also parses the server's context limit.
        # A remote error body can echo credentials or part of the user's prompt.
        status = getattr(exc, "status_code", None)
        reason = {
            400: "Проверьте параметры модели и размер запроса.",
            401: "Проверьте ключ API в .env.",
            403: "Проверьте доступ к выбранной модели.",
            404: "Проверьте адрес API и название модели.",
        }.get(status, "Проверьте подключение и доступность провайдера.")
        if isinstance(exc, APITimeoutError):
            reason = "Истекло время ожидания ответа."
        code = f" (HTTP {status})" if status else ""
        raise ModelError(f"{provider}/{spec['model']}{code}. {reason} Вернуться к локальной модели — /local.") from None

    if not response.choices:
        raise ValueError("Провайдер вернул пустой набор ответов.")
    choice = response.choices[0]
    raw = choice.message
    return _response(raw, len(messages), provider, getattr(choice, "finish_reason", None) == "length")


def validate_profile(profile):
    """Validate the model and cap its context at the server's active window."""
    profile.check_settings()
    if profile.gguf:
        from .local_server import executable, gguf_path
        gguf_path(profile.gguf)
        executable()
    elif profile.provider == "llama":
        spec = PROVIDERS["llama"]
        unavailable = "Сервер модели llama.cpp недоступен. Проверьте CHLOE_LLAMA_URL и запуск llama-server."
        try:
            with _http_client(spec["base_url"]) as http, OpenAI(
                base_url=spec["base_url"], api_key=spec["api_key"], timeout=5, max_retries=0, http_client=http,
            ) as client:
                available = {item.id: item for item in client.models.list()}
        except (APIConnectionError, httpx.TransportError, OSError):
            raise ModelServerUnavailable(unavailable) from None
        except APIStatusError as exc:
            if exc.status_code == 503:
                raise ModelServerUnavailable("Сервер llama.cpp пока не готов. Проверьте /model после загрузки.") from None
            raise ValueError(unavailable) from None
        except (OpenAIError, httpx.HTTPError, httpx.InvalidURL, ValueError, AttributeError, TypeError):
            raise ValueError(unavailable) from None
        if profile.model not in available:
            raise ModelNotFound(f"Модель {profile.model} недоступна. Сервер llama.cpp предлагает {list(available)[:5]}.")
        meta = getattr(available[profile.model], "meta", None)
        limit = meta.get("n_ctx") if isinstance(meta, dict) else None
        if type(limit) is int and 0 < limit < profile.ctx:
            return replace(profile, ctx=limit)
    return profile


def chat(messages, tools, options, profile=None):
    provider = profile.provider if profile else LLM_PROVIDER
    backend = _chat_ollama if provider == "ollama" else _chat_openai_compatible
    with server.lock:
        if server.process and not (profile and profile.gguf):
            server.close()
        return backend(messages, tools, options, profile)
