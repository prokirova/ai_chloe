"""Keep the request inside the model's context window.

`fit_context(messages, tools, ctx, reserve)` returns a copy of `messages` that
aims to fit into `ctx - reserve` tokens:

1. long tool results are shortened (the newest one keeps more text);
2. older messages are reduced to excerpts relevant to the request, then the oldest turns are dropped
   (a tool call is always dropped together with its results);
3. complete tool exchanges in long tasks become short result summaries;
4. as a last resort the latest real user request is shortened from the middle,
   because a pasted document can be larger than the whole window.

Some messages are never rewritten:

* the system prompt (the agent's rules must stay intact);
* synthetic control messages injected by the agent (`"SYSTEM: ..."` nudges).

Every cut is marked with `[...truncated, ...]` so the model (and the tests)
can tell a shortened result from a complete one.

If the fixed overhead (system prompt + tool schemas) alone is larger than the
budget, no safe trimming can help: the caller should raise `DAVE_CTX` or lower
`DAVE_NUM_PREDICT`. In that case the messages are returned unchanged instead of
being mangled.

The estimate is deliberately pessimistic: an overflow is worse than a trim.
"""

import json
import re

CHARS_PER_TOKEN = 2.2  # Russian text + JSON tokenizes worse than English prose
MESSAGE_OVERHEAD = 8  # chat-template tokens per message (role markers, separators)
SAFETY_RATIO = 0.03  # extra headroom on top of `reserve`
SYNTHETIC_PREFIX = "SYSTEM:"  # nudges injected by the agent, not real user input
MIN_BUDGET = 128
SHORT_TOOL_CHARS = 400


def _tokens(text) -> int:
    return int(len(text or "") / CHARS_PER_TOKEN) + 4


def _msg_tokens(m) -> int:
    n = _tokens(m.get("content")) + MESSAGE_OVERHEAD
    if m.get("tool_calls"):
        n += _tokens(json.dumps(m["tool_calls"], ensure_ascii=False, default=str))
    if m.get("name") or m.get("tool_name"):
        n += _tokens(m.get("name") or m.get("tool_name"))
    return n


def estimate(messages, tools=None) -> int:
    total = sum(_msg_tokens(m) for m in messages)
    if tools:
        total += _tokens(json.dumps(tools, ensure_ascii=False, default=str))
    return total


def budget_for(ctx, reserve=600) -> int:
    """Tokens the prompt may take. Reserve some of the window for the answer."""
    try:
        ctx = int(ctx)
    except (TypeError, ValueError):
        ctx = 8192
    try:
        reserve = int(reserve)
    except (TypeError, ValueError):
        reserve = 600
    ctx = max(ctx, 256)
    reserve = max(reserve, 0)
    # A reserve that eats the whole window would leave nothing for the request.
    reserve = min(reserve, max(int(ctx * 0.75), 64))
    return max(int(ctx * (1 - SAFETY_RATIO)) - reserve, MIN_BUDGET)


def _is_control(m) -> bool:
    """True for nudges the agent injects as a "user" message."""
    return m.get("role") == "user" and (m.get("content") or "").lstrip().startswith(SYNTHETIC_PREFIX)


def _marker(removed, middle=False):
    """Cut marker. Starts with `[...truncated` like the agent's own clipper."""
    mark = f"[...truncated, shortened by {removed} chars to fit the context]"
    return f"\n{mark} ...\n" if middle else f"\n{mark}"


def _shorten(text, limit):
    text = text or ""
    if len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    return text[:limit] + _marker(len(text) - limit)


def _middle_out(text, limit):
    """Keep the head and the tail of a long text (a pasted document)."""
    text = text or ""
    if len(text) <= limit:
        return text
    if limit <= 160:
        return _shorten(text, limit)
    # Reserve exactly the room the marker itself needs.
    room = max(limit - len(_marker(len(text), middle=True)), 1)
    head = int(room * 0.6)
    tail = room - head
    removed = len(text) - head - tail
    mark = _marker(removed, middle=True)
    if len(mark) > limit - head - tail:
        room -= len(mark) - (limit - head - tail)
        head = int(max(room, 1) * 0.6)
        tail = max(room - head, 0)
        removed = len(text) - head - tail
        mark = _marker(removed, middle=True)
    return text[:head] + mark + text[-tail:] if tail else text[:head] + mark


def _last_real_user(msgs):
    """Index of the user request; agent nudges ("SYSTEM: ...") do not count."""
    for i in range(len(msgs) - 1, -1, -1):
        m = msgs[i]
        if m.get("role") != "user" or _is_control(m):
            continue
        return i
    return None


def _drop_old_turns(msgs, tools, budget, protected):
    """Delete the oldest turns after the system prompt, never the request."""
    i = 1 if msgs and msgs[0].get("role") == "system" else 0
    total = estimate(msgs, tools)
    while total > budget and i < protected:
        j = i + 1
        if msgs[i].get("role") == "assistant" and msgs[i].get("tool_calls"):
            while j < len(msgs) and msgs[j].get("role") == "tool":
                j += 1  # keep the call and its results together
        j = min(j, protected)
        if j <= i:
            break
        total -= estimate(msgs[i:j])
        del msgs[i:j]
        protected -= j - i
        # A dropped call must not leave an orphaned result at the top.
        while i < len(msgs) and msgs[i].get("role") == "tool":
            total -= _msg_tokens(msgs[i])
            del msgs[i]
            protected -= 1
    return protected


def _trim_request(msgs, tools, budget, protected):
    """Last resort: the request itself is longer than the whole window."""
    if protected is None or protected >= len(msgs):
        return
    content = msgs[protected].get("content") or ""
    excess = estimate(msgs, tools) - budget
    if excess > 0:
        limit = max(1, int(len(content) - excess * CHARS_PER_TOKEN))
        msgs[protected]["content"] = _middle_out(content, limit)[:limit]


def fit_context(messages, tools=None, ctx=8192, reserve=600):
    """Return a copy of `messages` that aims to fit into `ctx - reserve` tokens.

    The input list and its dicts are not modified.
    """
    budget = budget_for(ctx, reserve)
    msgs = [dict(m) for m in messages]
    if estimate(msgs, tools) <= budget:
        return msgs

    fixed = [m for m in msgs if m["role"] == "system" or _is_control(m)]
    if estimate(fixed, tools) >= budget:
        return msgs

    protected = _last_real_user(msgs)

    # 1) shorten long tool results, oldest first, in growing steps
    tool_idx = [
        i
        for i, m in enumerate(msgs)
        if m.get("role") == "tool"
        and len(m.get("content") or "") > SHORT_TOOL_CHARS
    ]
    for limit in (3000, 1500, 700, SHORT_TOOL_CHARS):
        for pos, i in enumerate(tool_idx):
            newest = pos >= len(tool_idx) - 1  # the model is working on this one
            msgs[i]["content"] = _shorten(
                msgs[i].get("content") or "", limit * 2 if newest else limit
            )
        if estimate(msgs, tools) <= budget:
            return msgs

    # 2) drop the oldest turns, keeping the request and the system prompt
    if protected is None:
        protected = max(len(msgs) - 1, 0)
    # Keep the parts of old conversation turns that relate to the current request.
    words = set(re.findall(r"\w{3,}", (msgs[protected].get("content") or "").casefold())) if msgs else set()
    for msg in msgs[:protected]:
        body = msg.get("content") or ""
        if msg["role"] not in ("user", "assistant") or msg.get("tool_calls") or _is_control(msg) or len(body) < 700:
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n+", body)
        relevant = [s for s in sentences if words.intersection(re.findall(r"\w{3,}", s.casefold()))]
        excerpt = " … ".join(dict.fromkeys([*relevant, sentences[0], sentences[-1]]))
        msg["content"] = "[Earlier excerpt] " + _middle_out(excerpt, 550)
        if estimate(msgs, tools) <= budget:
            return msgs
    protected = _drop_old_turns(msgs, tools, budget, protected)
    if estimate(msgs, tools) <= budget:
        return msgs

    # A single task may itself span many tool rounds. Compact complete exchanges
    # together so providers never receive a tool result without its call.
    total = estimate(msgs, tools)
    i = protected + 1
    summaries = []
    while i < len(msgs) and total > budget:
        if not msgs[i].get("tool_calls"):
            i += 1
            continue
        end = i + 1
        snippets = []
        while end < len(msgs) and msgs[end]["role"] == "tool":
            result = msgs[end]
            snippets.append(f"{result.get('name', 'tool')}: " + _middle_out(result.get("content") or "", 240))
            end += 1
        if not snippets:
            i += 1
            continue
        if not any(m.get("tool_calls") for m in msgs[end:]):
            while summaries and total > budget:
                index = summaries.pop(0)
                total -= _msg_tokens(msgs[index])
                msgs[index] = None
            if total <= budget:
                break
        summary = {"role": "assistant", "content": "[Earlier tool results]\n" + "\n".join(snippets)}
        total += _msg_tokens(summary) - estimate(msgs[i:end])
        msgs[i:end] = [summary]
        summaries.append(i)
        i += 1
    msgs = [msg for msg in msgs if msg is not None]
    _trim_request(msgs, tools, budget, protected)
    return msgs
