"""Keep the request inside the model's context window.

fit_context(messages, tools, ctx, reserve) returns a copy of `messages` that fits:
1. old tool results are shortened (the newest ones keep more text),
2. if that is not enough, the oldest conversation turns are dropped (tool calls together with their results).
The system prompt and the latest user request are never touched.
"""
import json

CHARS_PER_TOKEN = 2.5  # Russian text + JSON: pessimistic on purpose, an overflow is worse than a trim


def _tokens(text) -> int:
    return int(len(text or "") / CHARS_PER_TOKEN) + 4


def _msg_tokens(m) -> int:
    n = _tokens(m.get("content"))
    if m.get("tool_calls"):
        n += _tokens(json.dumps(m["tool_calls"], ensure_ascii=False, default=str))
    return n


def estimate(messages, tools=None) -> int:
    total = sum(_msg_tokens(m) for m in messages)
    if tools:
        total += _tokens(json.dumps(tools, ensure_ascii=False, default=str))
    return total


def _shorten(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... (shortened, {len(text) - limit} chars removed to fit the context)"


def fit_context(messages, tools=None, ctx=8192, reserve=600):
    """messages: list of dicts (role/content/tool_calls). Returns a new list; the input is not modified."""
    budget = ctx - reserve
    msgs = [dict(m) for m in messages]
    if estimate(msgs, tools) <= budget:
        return msgs

    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=len(msgs) - 1)
    tool_idx = [i for i, m in enumerate(msgs) if m.get("role") == "tool"]

    # 1) shorten tool results, oldest first, in growing steps
    for limit in (3000, 1500, 700, 300):
        for pos, i in enumerate(tool_idx):
            newest = pos >= len(tool_idx) - 1  # the latest result is what the model is working on
            msgs[i]["content"] = _shorten(msgs[i].get("content") or "", limit * 2 if newest else limit)
            if estimate(msgs, tools) <= budget:
                return msgs

    # 2) drop the oldest turns after the system prompt (never the last user request)
    i = 1 if msgs and msgs[0].get("role") == "system" else 0
    while estimate(msgs, tools) > budget and i < last_user:
        j = i + 1
        if msgs[i].get("role") == "assistant" and msgs[i].get("tool_calls"):
            while j < len(msgs) and msgs[j].get("role") == "tool":  # keep call and result together
                j += 1
        del msgs[i:j]
        last_user -= j - i

    # 3) last resort: shorten what is left of the system prompt facts / current results hard
    for m in msgs:
        if estimate(msgs, tools) <= budget:
            break
        if m.get("role") == "tool":
            m["content"] = _shorten(m.get("content") or "", 200)
    return msgs