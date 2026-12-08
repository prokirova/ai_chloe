"""Tests for the context-window fitter (overflow protection, DAVE_CTX)."""

from dave.context import (
    budget_for,
    estimate,
    fit_context,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


def _conversation(turns, tool_chars=0, request="Сделай отчёт"):
    msgs = [{"role": "system", "content": "S" * 2000}]
    for n in range(turns):
        msgs.append({"role": "user", "content": f"вопрос {n}"})
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{n}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{n}", "name": "read_file",
                     "content": "x" * tool_chars})
        msgs.append({"role": "assistant", "content": f"ответ {n}"})
    msgs.append({"role": "user", "content": request})
    return msgs


def test_short_conversation_is_untouched():
    msgs = _conversation(2)
    out = fit_context(msgs, TOOLS, ctx=8192, reserve=2148)
    assert out == msgs
    assert out is not msgs


def test_input_is_not_mutated():
    msgs = _conversation(6, tool_chars=20000)
    before = [dict(m) for m in msgs]
    fit_context(msgs, TOOLS, ctx=8192, reserve=2148)
    assert [dict(m) for m in msgs] == before


def test_long_tool_results_are_shortened_and_fit():
    msgs = _conversation(6, tool_chars=20000)
    out = fit_context(msgs, TOOLS, ctx=8192, reserve=2148)
    budget = budget_for(8192, 2148)
    assert estimate(out, TOOLS) <= budget
    assert out[0]["content"] == msgs[0]["content"]  # system prompt intact
    assert out[-1]["content"] == "Сделай отчёт"


def test_old_turns_are_dropped_and_request_survives():
    msgs = _conversation(40, tool_chars=3000)
    out = fit_context(msgs, TOOLS, ctx=4096, reserve=2048)
    budget = budget_for(4096, 2048)
    assert estimate(out, TOOLS) <= budget
    assert len(out) < len(msgs)
    assert out[0]["role"] == "system"
    assert out[-1] == {"role": "user", "content": "Сделай отчёт"}


def test_request_is_not_dropped_when_a_nudge_follows_it():
    msgs = _conversation(30, tool_chars=3000)
    msgs.append({"role": "user", "content": "SYSTEM: you have not called any tool yet."})
    out = fit_context(msgs, TOOLS, ctx=4096, reserve=2048)
    texts = [m.get("content") for m in out]
    assert "Сделай отчёт" in texts


def test_no_orphan_tool_result_after_dropping():
    msgs = _conversation(40, tool_chars=3000)
    out = fit_context(msgs, TOOLS, ctx=4096, reserve=2048)
    first = 1 if out and out[0]["role"] == "system" else 0
    assert out[first]["role"] != "tool"
    for i, m in enumerate(out):
        if m.get("role") == "tool":
            assert i > 0 and out[i - 1].get("role") in {"assistant", "tool"}


def test_huge_request_is_trimmed_to_the_window():
    msgs = [
        {"role": "system", "content": "s" * 4000},
        {"role": "user", "content": "документ " + "я" * 120000},
    ]
    out = fit_context(msgs, TOOLS, ctx=8192, reserve=2148)
    assert estimate(out, TOOLS) <= budget_for(8192, 2148)
    assert len(out) == 2
    assert out[-1]["content"].startswith("документ")
    assert "shortened" in out[-1]["content"]


def test_estimate_is_pessimistic():
    text = "я" * 5000
    assert estimate([{"role": "user", "content": text}]) > 5000 / 3
    assert estimate([{"role": "user", "content": text}]) >= len(text) / 2.2


def test_budget_is_sane_for_bad_values():
    assert budget_for(8192, 2048) > 0
    assert budget_for(0, 0) > 0
    assert budget_for(1000, 100000) >= 128
    assert budget_for("bad", "worse") == budget_for(8192, 600)


def test_tiny_window_does_not_crash():
    msgs = _conversation(10, tool_chars=5000)
    out = fit_context(msgs, TOOLS, ctx=600, reserve=250)
    assert out
    assert out[-1]["role"] in {"user", "assistant", "tool"}
