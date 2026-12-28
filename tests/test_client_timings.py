import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest

from benchmarks import clients
from chloe import agent, config, execution, llm, memory, telegram_bot


def test_worker_timing_isolated_from_tools_and_prompts(monkeypatch):
    now = 0.0
    monkeypatch.setattr(execution, "perf_counter", lambda: now)

    def speech():
        nonlocal now
        now += 0.25
        return "private transcript"

    def run():
        assert not execution.active()
        execution.predict(lambda: "private answer")
        execution.emit("tool.skipped", name="private tool")
        execution.predict(lambda: None)
        with execution.operation("tool", name="read_file"):
            pass
        execution.predict(lambda: None)

    with ThreadPoolExecutor(1) as pool:
        with execution.measure() as stats:
            work = execution.queued(speech, speech=True)
            now += 0.125
            assert pool.submit(work).result() == "private transcript"
            pool.submit(execution.queued(run)).result()
        pool.submit(run).result()  # No lingering counters on the shared worker.
    assert asdict(stats) == {
        "elapsed_ms": 375,
        "queue_ms": 125,
        "speech_ms": 250,
        "model_calls": 3,
        "retries": 1,
        "tool_calls": 1,
    }


def test_comparison_uses_fresh_sessions_and_excludes_warmup(tmp_path, monkeypatch, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "app.py").write_text("CODE = 92746\n")
    monkeypatch.setattr(config, "LLM_PROVIDER", "llama")
    monkeypatch.setitem(config.PROVIDERS["llama"], "base_url", "http://127.0.0.1:8080/v1")
    monkeypatch.setattr(llm, "validate_profile", lambda profile: profile)
    monkeypatch.setattr(agent, "validate_profile", lambda profile: profile)
    monkeypatch.setattr(telegram_bot, "TELEGRAM_ALLOWED_ID", clients.OWNER)
    monkeypatch.setattr(telegram_bot, "TELEGRAM_PROJECT", str(root))
    monkeypatch.setattr(telegram_bot, "projects", {})
    monkeypatch.setattr(telegram_bot, "agent", None)
    monkeypatch.setattr(telegram_bot, "remote", None)
    calls = []

    def predict(messages, tools, options, profile):
        assert profile.provider == "llama"
        calls.append(profile.model)
        if messages[-1]["content"] == clients.CHAT:
            assert not any(m["role"] == "assistant" for m in messages)
            return llm._response(NS(content="41"), 1, "fake")
        if any(m["role"] == "tool" for m in messages):
            return llm._response(NS(content="92746"), 2, "fake")
        call = NS(function=NS(name="read_code", arguments='{"path":"app.py","start":1,"end":1}'))
        return llm._response(NS(content="", tool_calls=[call]), 1, "fake")

    monkeypatch.setattr(agent, "llm_chat", predict)
    monkeypatch.setattr(llm, "chat", predict)
    try:
        report = asyncio.run(clients.compare(root, 2))
        assert len(calls) == 18 and len(set(calls)) == 1
        for mode, tools in [("chat", 0), ("review", 1)]:
            for name in ["cli", "telegram"]:
                row = report[mode][name]
                assert row["runs"] == len(row["samples"]) == 2
                assert row["median"]["model_calls"] == tools + 1
                assert row["median"]["tool_calls"] == tools
                assert row["median"]["retries"] == 0
                assert row["median"]["queue_ms"] >= 0
        output = json.dumps(report, ensure_ascii=False) + capsys.readouterr().out
        assert all(fragment not in output for fragment in (clients.CHAT, "app.py", "CODE =", "tg617"))
    finally:
        for project in telegram_bot.projects.values():
            project.close()
        memory.remove_session("cli")
        memory.remove_session(f"tg{clients.OWNER}")


def test_medians_use_all_samples():
    report = clients.summary([{"queue_ms": v} for v in (1, 200, 2, 0, 3)])
    assert report["median"]["queue_ms"] == pytest.approx(2)
