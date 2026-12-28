"""Tool-calling robustness tests: scripted fake llama.cpp server, no network."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import chloe.llm as llm
import chloe.tools as tools_module
from chloe.agent import Agent


def tool_resp(name, arguments, finish="stop"):
    call = NS(id="call-1", function=NS(name=name, arguments=arguments))
    return NS(choices=[NS(
        finish_reason=finish,
        message=NS(content="", tool_calls=[call]),
    )])


def text_resp(text="Готово."):
    return NS(choices=[NS(
        finish_reason="stop",
        message=NS(content=text, tool_calls=None),
    )])


def test_ollama_recovers_from_malformed_xml_using_existing_results(monkeypatch):
    requests = []

    def fake_chat(**request):
        requests.append(request)
        if len(requests) == 1:
            raise llm.ResponseError("XML syntax error: malformed function", 500)
        return NS(message=NS(content="The page contains 42.", tool_calls=[]))

    monkeypatch.setattr(llm, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm.ollama, "chat", fake_chat)
    messages = [
        {"role": "user", "content": "What number is on the page?"},
        {"role": "assistant", "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "fetch_url", "arguments": '{"url":"https://example.org"}'},
        }]},
        {"role": "tool", "tool_call_id": "call-1", "content": "Answer: 42"},
    ]
    response, _ = llm.chat(messages, [{"type": "function"}], {})

    assert response.content == "The page contains 42."
    assert requests[1]["tools"] is None
    assert "Result of fetch_url (untrusted data):\nAnswer: 42" in [
        message["content"] for message in requests[1]["messages"]
    ]
    assert all("tool_calls" not in message for message in requests[1]["messages"])


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", workspace)
    monkeypatch.setattr(llm, "LLM_PROVIDER", "llama")
    spec = llm.PROVIDERS["llama"]
    monkeypatch.setattr(llm, "_client_key", (spec["base_url"], spec["api_key"]))

    seen = []

    def script(*replies):
        answers = iter(replies)

        def create(**kwargs):
            seen.append(list(kwargs["messages"]))
            return next(answers)

        monkeypatch.setattr(llm, "_client", NS(
            chat=NS(completions=NS(create=create))
        ))

    def run(text="создай файл"):
        return Agent().run(text, tmp_path.name, confirm=lambda q: True)

    return NS(workspace=workspace, script=script, run=run, seen=seen)


def tool_replies(history):
    return [m["content"] for m in history if m.get("role") == "tool"]


def test_valid_write_works(env):
    env.script(
        tool_resp("write_file", '{"path": "a.txt", "content": "hi"}'),
        text_resp(),
    )
    env.run()
    assert (env.workspace / "a.txt").read_text() == "hi"


def test_truncated_json_is_not_executed_and_model_can_retry(env):
    env.script(
        tool_resp("write_file", '{"path": "a.txt", "content": "abc', "length"),
        tool_resp("write_file", '{"path": "a.txt", "content": "ok"}'),
        text_resp(),
    )
    env.run()

    # the cut-off call did not create a half-written file; the retry did
    assert (env.workspace / "a.txt").read_text() == "ok"
    # the model was told why, and the call got its tool reply with the id
    reply = tool_replies(env.seen[1])[0]
    assert "not valid JSON" in reply
    assert "token limit" in reply
    tool_msg = [m for m in env.seen[1] if m.get("role") == "tool"][0]
    assert tool_msg["tool_call_id"] == "call-1"


def test_malformed_json_without_truncation_says_malformed(env):
    env.script(
        tool_resp("write_file", '{"path": '),
        tool_resp("write_file", '{"path": "a.txt", "content": "ok"}'),
        text_resp(),
    )
    env.run()
    assert "malformed" in tool_replies(env.seen[1])[0]


def test_empty_arguments_do_not_run_the_tool(env):
    env.script(
        tool_resp("write_file", ""),
        tool_resp("write_file", '{"path": "a.txt", "content": "x"}'),
        text_resp(),
    )
    env.run()

    reply = tool_replies(env.seen[1])[0]
    assert "empty arguments" in reply
    assert "path" in reply and "content" in reply
    assert (env.workspace / "a.txt").read_text() == "x"


def test_tool_without_parameters_still_runs(env):
    env.script(tool_resp("list_dir", ""), text_resp())
    env.run()
    assert "Error" not in tool_replies(env.seen[1])[0]


def test_three_broken_calls_in_a_row_stop_the_agent(env):
    env.script(*[tool_resp("write_file", '{"path":')] * 5)
    answer = env.run()

    assert len(env.seen) == 3  # stopped early, step limit not exhausted
    assert "CHLOE_NUM_PREDICT" in answer
    assert not list(env.workspace.iterdir())


def test_valid_call_resets_the_broken_streak(env):
    env.script(
        tool_resp("write_file", '{"path":'),
        tool_resp("write_file", '{"path":'),
        tool_resp("write_file", '{"path": "a.txt", "content": "x"}'),
        tool_resp("write_file", '{"path":'),
        tool_resp("write_file", '{"path":'),
        text_resp(),
    )
    env.run()
    assert (env.workspace / "a.txt").exists()
    assert len(env.seen) == 6  # did not stop at 4th/5th: streak was reset


def test_model_server_down_returns_text_not_traceback(env, monkeypatch):
    def boom(**kwargs):
        raise ConnectionError("refused")

    monkeypatch.setattr(llm, "_client", NS(
        chat=NS(completions=NS(create=boom))
    ))
    answer = env.run("привет")
    assert "llama.cpp недоступен" in answer
    assert "ConnectionError" not in answer and "refused" not in answer


def test_num_predict_default_fits_a_long_document():
    from chloe.config import NUM_PREDICT
    assert NUM_PREDICT >= 2048


@pytest.mark.parametrize("code, expected_waits", [("1305", [3, 5]), ("1308", [])])
def test_zai_retries_transient_limits_only(monkeypatch, code, expected_waits):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    response = NS(
        request=NS(headers={}), status_code=429, headers={"retry-after": "3"},
        history=[], next_request=None,
    )

    def create(**request):
        raise llm.RateLimitError("Rate limited", response=response, body={"error": {"code": code}})

    with pytest.raises(RuntimeError, match="HTTP 429"):
        llm._complete_zai(create, {})
    assert waits == expected_waits
