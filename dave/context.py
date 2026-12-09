"""Keep the request inside the model's context window.

`fit_context(messages, tools, ctx, reserve)` returns a copy of `messages` that
aims to fit into `ctx - reserve` tokens:

1. long tool results are shortened (the newest one keeps more text);
2. if that is not enough, the oldest conversation turns are dropped
   (a tool call is always dropped together with its results);
3. as a last resort the latest real user request is shortened from the middle,
   because a pasted document can be larger than the whole window.

Some messages are never rewritten:

* the system prompt (the agent's rules must stay intact);
* synthetic control messages injected by the agent (`"SYSTEM: ..."` nudges);
* short tool results, including error messages - cutting them can silently
  remove the part the model needs ("the output hit the token limit").

Every cut is marked with `[...truncated, ...]` so the model (and the tests)
can tell a shortened result from a complete one.

If the fixed overhead (system prompt + tool schemas) alone is larger than the
budget, no safe trimming can help: the caller should raise `DAVE_CTX` or lower
`DAVE_NUM_PREDICT`. In that case the messages are returned unchanged instead of
being mangled.

The estimate is deliberately pessimistic: an overflow is worse than a trim.
"""

import json

CHARS_PER_TOKEN = 2.2  # Russian text + JSON tokenizes worse than English prose
MESSAGE_OVERHEAD = 8  # chat-template tokens per message (role markers, separators)
SAFETY_RATIO = 0.03  # extra headroom on top of `reserve`
SYNTHETIC_PREFIX = "SYSTEM:"  # nudges injected by the agent, not real user input
MIN_BUDGET = 128
SHORT_TOOL_CHARS = 400  # tool results this short are never cut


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
    return (m.get("content") or "").lstrip().startswith(SYNTHETIC_PREFIX)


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
    while estimate(msgs, tools) > budget and i < protected:
        j = i + 1
        if msgs[i].get("role") == "assistant" and msgs[i].get("tool_calls"):
            while j < len(msgs) and msgs[j].get("role") == "tool":
                j += 1  # keep the call and its results together
        j = min(j, protected)
        if j <= i:
            break
        del msgs[i:j]
        protected -= j - i
        # A dropped call must not leave an orphaned result at the top.
        while i < len(msgs) and msgs[i].get("role") == "tool":
            del msgs[i]
            protected -= 1
    return protected


def _trim_request(msgs, tools, budget, protected):
    """Last resort: the request itself is longer than the whole window."""
    if protected is None or protected >= len(msgs):
        return
    content = msgs[protected].get("content") or ""
    limit = len(content)
    while estimate(msgs, tools) > budget and limit > 240:
        limit = int(limit * 0.6)
        msgs[protected]["content"] = _middle_out(content, limit)
    if estimate(msgs, tools) > budget:
        msgs[protected]["content"] = _shorten(content, 240)


def fit_context(messages, tools=None, ctx=8192, reserve=600):
    """Return a copy of `messages` that aims to fit into `ctx - reserve` tokens.

    The input list and its dicts are not modified. The system prompt, synthetic
    control messages and short tool results stay byte-for-byte intact.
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
        and not _is_control(m)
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
    protected = _drop_old_turns(msgs, tools, budget, protected)
    if estimate(msgs, tools) <= budget:
        return msgs

    # 3) the request itself can still be larger than the whole window
    _trim_request(msgs, tools, budget, protected)
    return msgs
