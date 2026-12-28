"""Stage 3 regression and native integration tests."""

import json
import platform
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from chloe import config, llm, memory, models, system, tools
from chloe.agent import Agent
from chloe.benchmark import summarize
from chloe.reporting import attempted


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    folder = tmp_path / "работа"
    folder.mkdir()
    monkeypatch.setattr(tools, "WORKDIR", folder)
    return folder


def call(tool, **args):
    return NS(message=NS(content="", tool_calls=[NS(function=NS(name=tool, arguments=args))]))


def answer(text):
    return NS(message=NS(content=text, tool_calls=[]))


def script(monkeypatch, *actions):
    actions = iter(actions)
    seen = []

    def chat(**kwargs):
        seen.append(kwargs)
        msg = next(actions)
        if isinstance(msg, BaseException):
            raise msg
        return msg

    monkeypatch.setattr(llm.ollama, "chat", chat)
    return seen


def test_profile_persists_with_history_and_isolation(workspace, monkeypatch):
    monkeypatch.setattr(config, "HOME", workspace)
    (workspace / "models.json").write_text(
        json.dumps(
            {"fast": {"provider": "ollama", "model": "tiny", "ctx": 6144, "predict": 500, "think": True}}
        )
    )
    seen = script(monkeypatch, answer("Первый ответ"), answer("Второй ответ"))
    agent = Agent()
    session = "switch"
    agent.run("привет", session)
    assert "tiny" in agent.command("/model fast", session)
    assert "Неизвестный" in agent.command("/model missing", session)
    Agent().run("продолжи", session)
    assert seen[1]["model"] == "tiny" and seen[1]["think"]
    assert seen[1]["options"]["num_ctx"] == 6144
    assert seen[1]["options"]["num_predict"] == 1000
    assert any(m["content"] == "Первый ответ" for m in seen[1]["messages"])
    assert memory.model("other-chat") is None


def test_interrupted_batch_is_not_reexecuted(workspace, monkeypatch):
    file = workspace / "a.txt"
    file.write_text("one")
    plan = call("plan_task", steps=[{"tool": "append_file"}, {"tool": "read_file"}])
    append = call("append_file", path="a.txt", content="two")
    script(monkeypatch, plan, append, KeyboardInterrupt())
    session = "recover"
    with pytest.raises(KeyboardInterrupt):
        Agent().run("Сначала допиши two в a.txt, затем прочитай его", session)
    assert file.read_text() == "onetwo"
    number, _, state = memory.tasks(session)[0]
    assert state["pending"] == [{"tool": "read_file"}]
    assert "Нет прерванной" in Agent().command(f"/resume {number}", "other-chat")
    seen = script(monkeypatch, append, call("read_file", path="a.txt"), answer("onetwo"))
    assert "onetwo" in Agent().command("/resume", session)
    assert file.read_text() == "onetwo"
    assert any("Text appended" in m["content"] for m in seen[0]["messages"])
    assert len([m for m in memory.recent(session) if m["role"] == "user"]) == 1
    assert not memory.tasks(session)


def test_crash_during_mutation_is_not_retried(workspace, monkeypatch):
    agent = Agent()

    def interrupted(**kwargs):
        (workspace / "effect.txt").write_text("committed")
        raise KeyboardInterrupt

    monkeypatch.setattr(agent.tools, "write_file", interrupted)
    script(monkeypatch, call("write_file", path="effect.txt", content="foo"))
    with pytest.raises(KeyboardInterrupt):
        agent.run("создай effect.txt", "uncertain")
    assert "Автоповтор заблокирован" in Agent().command("/resume", "uncertain")
    assert (workspace / "effect.txt").read_text() == "committed"
    memory.reset("uncertain")
    assert not memory.tasks("uncertain")


def test_provider_outage_and_resume(workspace, monkeypatch):
    script(monkeypatch, ConnectionError("offline"))
    reply = Agent().run("привет", "outage")
    assert "Ollama недоступен" in reply and "ConnectionError" not in reply
    script(monkeypatch, answer("Привет"))
    assert Agent().command("/resume", "outage") == "Привет"
    assert not memory.tasks("outage")


def test_concurrent_claim_rejected():
    number, _, _ = memory.begin("race", "text")
    try:
        with pytest.raises(ValueError, match="выполняется"):
            memory.begin("race", "", number)
    finally:
        memory.finish(number, "race")


def test_repeated_change_is_blocked_after_resume(workspace, monkeypatch):
    path = workspace / "log.txt"
    path.write_text("a")
    append = call("append_file", path="log.txt", content="b")
    script(monkeypatch, append, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        Agent().run("допиши b в log.txt", "repeated")
    seen = script(monkeypatch, append, answer("В файле ab"))
    Agent().command("/resume", "repeated")
    assert "before interruption" in str(seen[-1]) and path.read_text() == "ab"


def test_function_formats_and_ids():
    fn = NS(name="list_dir", arguments="{}")
    message, hist = llm._response(NS(content=None, function_call=fn), 2, "llama")
    assert message.tool_calls[0].function.arguments == {}
    assert hist["tool_calls"][0]["id"] == message.tool_calls[0].id
    dup = NS(id="same", function=fn)
    message, _ = llm._response(NS(content="", tool_calls=[dup, dup]), 2, "llama")
    assert len({call.id for call in message.tool_calls}) == 2


@pytest.mark.parametrize("ctx,think", [(0, True), ("4096", False), (4096, "off")])
def test_invalid_profiles(ctx, think):
    with pytest.raises(ValueError):
        models.Profile("llama", "test", ctx=ctx, think=think)


@pytest.mark.parametrize("path", [".ENV", ".SsH/id", ".AWS/config", "Library/KEYCHAINS/private"])
def test_private_paths(workspace, path):
    with pytest.raises(PermissionError):
        tools.Tools().write_file(path, "x")


def test_workspace_boundary(workspace):
    token = tools.workspace_only.set(True)
    try:
        with pytest.raises(PermissionError):
            tools.Tools().write_file("../outside.txt", "x")
        assert not (workspace.parent / "outside.txt").exists()
    finally:
        tools.workspace_only.reset(token)


def test_isolated_agent_cannot_use_other_tools(workspace, monkeypatch):
    agent = Agent(allowed_tools={"read_file"})
    script(monkeypatch, call("write_file", path="bad.txt", content="x"), answer("Не удалось"))
    agent.run("создай bad.txt", "restrict")
    assert not (workspace / "bad.txt").exists()
    assert agent.trace == [("write_file", False)]


def test_chat_without_tools_does_not_advertise_actions(workspace, monkeypatch):
    agent = Agent(allowed_tools=set())
    seen = script(monkeypatch, answer("Нет доступа к файлам."))
    agent.run("Сначала прочитай файл, затем покажи его", "chat-only")
    assert len(seen) == 1 and not seen[0]["tools"]
    messages = seen[0]["messages"]
    assert "No tools are available" in messages[0]["content"]
    assert not any(name in message["content"] for message in messages for name in (
        "plan_task", "select_tools", "read_file", "write_file"
    ))
    assert not agent.operations


def test_exact_file_identity():
    assert not attempted("a.txt", [("created", "beta.txt")])


def test_no_false_success_in_history(workspace, monkeypatch):
    script(monkeypatch, *[answer("Готово!")] * 3)
    reply = Agent().run("создай a.txt", "no-effect")
    assert "Готово!" not in reply and reply == memory.recent("no-effect")[-1]["content"]


def test_native_file_permissions_and_unicode(workspace):
    api = tools.Tools()
    path = "каталог с пробелом/данные.txt"
    assert api.write_file(path, "ёж\nлампа").startswith("File created")
    assert api.write_file(path, "overwritten").startswith("User declined")
    assert "ёж\nлампа" in api.read_file(path)


def test_resource_detection(monkeypatch):
    monkeypatch.setattr(system.platform, "system", lambda: "Windows")
    monkeypatch.setattr(system.shutil, "which", lambda name: name)
    monkeypatch.setattr(system.subprocess, "check_output", lambda *a, **k: "8192, 2000\n4096, 3200")
    assert system.hardware()["vram_free"] == 3200 * 2**20
    monkeypatch.setattr(system.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(system.platform, "machine", lambda: "arm64")
    assert system.hardware()["shared"]


@pytest.mark.skipif(platform.system() not in {"Darwin", "Windows"}, reason="target OS only")
def test_native_diagnostics():
    data = system.hardware()
    assert data["ram_total"] >= data["ram_free"] > 0
    assert tools.desktop_path().is_absolute()


def test_benchmark_rejects_incomplete_or_false_results():
    rows = [dict(ok=True, calls=[("read_file", True)], false_success=False, group="simple", seconds=1)]
    assert not summarize(rows)["passed"]
    rows.append(dict(rows[0], group="multi"))
    assert summarize(rows)["passed"]
    rows[0]["false_success"] = True
    assert not summarize(rows)["passed"]


def test_system_adapter_permissions_and_shell(workspace):
    api = tools.Tools()
    assert "Команды оболочки требуют подтверждения" in api.system.permissions(workspace)
    assert api.run_shell("echo chloe").startswith("User declined")
    api.confirm = lambda question: True
    result = api.run_shell("echo chloe")
    assert result.startswith("exit=0\n") and "chloe" in result


def test_native_window_discovery_is_read_only():
    from chloe import desktop

    if platform.system() in {"Windows", "Darwin"}:
        assert isinstance(desktop._windows(), list)


def test_native_desktop_permission_check_on_mac(monkeypatch, workspace):
    import sys

    monkeypatch.setattr(system.platform, "system", lambda: "Darwin")
    monkeypatch.setitem(sys.modules, "ApplicationServices", NS(AXIsProcessTrusted=lambda: False))
    monkeypatch.setitem(sys.modules, "Quartz", NS(CGPreflightScreenCaptureAccess=lambda: True))
    result = tools.Tools().system.permissions(workspace)
    assert "Универсальный доступ: нет" in result and "Запись экрана: да" in result


def test_gguf_auto_discovery_and_profile_switch(workspace, monkeypatch):
    monkeypatch.setenv("CHLOE_MODEL_DIR", str(workspace))
    gguf = workspace / "Ornith-1.5-9B.gguf"
    gguf.touch()
    assert models.resolve("Ornith-1.5-9B").gguf == str(gguf)
    assert models.resolve("llama/something-else").gguf is None


def test_gguf_snapshot_preserves_link_name(tmp_path, monkeypatch):
    from chloe import local_server

    blob = tmp_path / "abc123"
    blob.write_bytes(b"GGUF")
    chosen = tmp_path / "snapshot.gguf"
    try:
        chosen.symlink_to(blob)
    except OSError:
        # On Windows without Developer Mode, emulate suffix loss during resolve.
        chosen.write_bytes(blob.read_bytes())
        original = type(chosen).resolve
        monkeypatch.setattr(type(chosen), "resolve",
                            lambda path, **kw: blob if path == chosen else original(path, **kw))
    assert local_server.gguf_path(chosen) == chosen
    with pytest.raises(ValueError, match="GGUF"):
        local_server.gguf_path(blob)
    with pytest.raises(ValueError, match="GGUF"):
        local_server.gguf_path(tmp_path / "missing.gguf")


def test_model_failure_does_not_change_other_sessions(workspace, monkeypatch):
    monkeypatch.setattr(config, "HOME", workspace)
    (workspace / "models.json").write_text("[]")
    assert "Ошибка" in Agent().command("/model nope", "bad-profile")
    assert memory.model("bad-profile") is None


def test_model_switch_cloud_request(monkeypatch):
    requests = []

    def create(**request):
        requests.append(request)
        return NS(choices=[NS(message=NS(content="hi", tool_calls=[]))])

    monkeypatch.setattr(llm, "_client", NS(chat=NS(completions=NS(create=create))))
    monkeypatch.setattr(llm, "_client_key", (config.LLAMA_BASE_URL, "local"))
    llm.chat([], [], {}, models.Profile("llama", "test", think=False))
    assert requests[0]["model"] == "test"
    assert not requests[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"]


def test_resume_detects_a_changed_output(workspace, monkeypatch):
    script(monkeypatch, call("write_file", path="a.txt", content="first"), KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        Agent().run("создай a.txt", "stale")
    (workspace / "a.txt").write_text("someone else")
    assert "изменились" in Agent().command("/resume", "stale")
    assert (workspace / "a.txt").read_text() == "someone else"
    memory.reset("stale")


def test_stale_file_at_finish_is_not_reported_successful(workspace, monkeypatch):
    def chat(**kw):
        if any(m["role"] == "tool" for m in kw["messages"]):
            (workspace / "a.txt").unlink()
            return answer("Готово!")
        return call("write_file", path="a.txt", content="value")

    monkeypatch.setattr(llm.ollama, "chat", chat)
    result = Agent().run("создай a.txt", "stale-finish")
    assert "Не удалось подтвердить" in result and "✅" not in result and "Готово!" not in result


def test_unrelated_read_is_insufficient_for_success(workspace, monkeypatch):
    script(monkeypatch, call("list_dir"), answer("Готово!"), answer("Готово!"))
    result = Agent().run("Создай файл с примером", "unrelated")
    assert "Выполнение не подтверждено" in result and "Готово" not in result


def test_cancelled_confirmation_can_be_asked_again(workspace, monkeypatch):
    file = workspace / "safe.txt"
    file.write_text("a")
    action = call("write_file", path="safe.txt", content="b")
    script(monkeypatch, action, action, answer("Готово"))

    def interrupt(prompt):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Agent().run("перезапиши safe.txt", "interrupted-prompt", interrupt)
    assert file.read_text() == "a"
    asked = []
    Agent().command("/resume", "interrupted-prompt", lambda q: asked.append(q) or True)
    assert len(asked) == 1 and file.read_text() == "b"


def test_identical_shell_is_not_executed_twice(workspace, monkeypatch):
    agent = Agent()
    runs = []
    monkeypatch.setattr(agent.tools, "run_shell", lambda command: runs.append(command) or "exit=0\nok")
    act = call("run_shell", command="example")
    script(monkeypatch, act, act, answer("ok"))
    agent.run("выполни команду example", "once")
    assert runs == ["example"]


def test_workspace_path_escape_via_alias(workspace, monkeypatch):
    real = workspace.parent / "outside.txt"
    real.write_text("unchanged")
    original = Path.resolve
    monkeypatch.setattr(
        Path, "resolve", lambda path, **kw: real if path.name == "link" else original(path, **kw)
    )
    token = tools.workspace_only.set(True)
    try:
        with pytest.raises(PermissionError):
            tools.Tools().append_file("link", "change")
        assert real.read_text() == "unchanged"
    finally:
        tools.workspace_only.reset(token)


def test_discard_is_session_scoped_and_keeps_history():
    number, _, _ = memory.begin("discard", "test request")
    assert not memory.discard("discard", number)
    memory.finish(number, "discard", keep=True)
    assert not memory.discard("other", number)
    assert "история сохранены" in Agent().command(f"/discard {number}", "discard")
    assert not memory.tasks("discard")
    assert memory.recent("discard")[0]["content"] == "test request"


def test_process_exit_leaves_recoverable_task(workspace, monkeypatch):
    import os
    import subprocess
    import sys

    code = """
import os
from chloe import memory
task, _, _ = memory.begin("abrupt", "resume after restart")
memory.checkpoint(task, {"events": [], "revision": 2})
os._exit(0)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        timeout=30,
        env={**os.environ, "CHLOE_HOME": str(memory.HOME), "CHLOE_WORKDIR": str(workspace)},
    )
    assert memory.tasks("abrupt")[0][2]["revision"] == 2
    script(monkeypatch, answer("back"))
    assert Agent().command("/resume", "abrupt") == "back"
    assert not memory.tasks("abrupt")


def test_write_failure_preserves_original(workspace, monkeypatch):
    file = workspace / "file.txt"
    file.write_text("original")
    api = tools.Tools()
    api.confirm = lambda _: True

    def failed_write(staged, value):
        raise OSError("no space")

    monkeypatch.setattr(Path, "write_bytes", failed_write)
    with pytest.raises(OSError, match="no space"):
        api.write_file("file.txt", "partial")
    assert file.read_text() == "original"
    assert list(workspace.iterdir()) == [file]


def test_no_overwrite_race_on_create(workspace):
    file = workspace / "new.txt"
    with pytest.raises(FileExistsError):
        with tools._staged_file(file, False) as temp:
            temp.write_text("new")
            file.write_text("created by another process")
    assert file.read_text() == "created by another process"


def test_no_tool_call_even_if_truncated_arguments_parse():
    fn = NS(name="write_file", arguments='{"path":"t.txt","content":"a"}')
    result, _ = llm._response(NS(tool_calls=[NS(function=fn)], content=""), 0, "llama", True)
    assert "token limit" in result.tool_calls[0].function.error


def test_mismatched_llama_server_keeps_current_model(monkeypatch):
    from contextlib import nullcontext

    client = NS(models=NS(list=lambda: [NS(id="actual")]))
    monkeypatch.setattr(llm, "OpenAI", lambda **kw: nullcontext(client))
    memory.model("wrong-server", "ollama")
    assert "actual" in Agent().command("/model llama/missing", "wrong-server")
    assert memory.model("wrong-server") == "ollama"


def test_switch_provider_with_real_http_history(monkeypatch):
    import http.server
    import threading

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send({"object": "list", "data": [{"id": "chat", "object": "model"}]})

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send(
                {
                    "id": "123",
                    "object": "chat.completion",
                    "model": "chat",
                    "created": 1,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "hello"},
                        }
                    ],
                }
            )

        def send(self, body):
            payload = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setitem(
                config.PROVIDERS["llama"], "base_url", f"http://127.0.0.1:{server.server_port}/v1"
            )
            script(monkeypatch, answer("Маркер-245"))
            agent = Agent()
            agent.run("привет", "provider-http")
            assert "llama/chat" in agent.command("/model llama/chat", "provider-http")
            assert agent.run("hello", "provider-http") == "hello"
            assert "Маркер-245" in str(seen[0]["messages"])
            assert seen[0]["model"] == "chat"
        finally:
            server.shutdown()
            thread.join()


def test_explicit_dependency_repairs_incorrect_plan_before_a_write(workspace, monkeypatch):
    plan = call("plan_task", steps=[{"tool": "append_file"}, {"tool": "append_file"}])
    seen = script(monkeypatch, plan, call("write_file", path="example.txt", content="A"),
                  call("append_file", path="example.txt", content="B"), answer("Готово"))
    agent = Agent()
    agent.run("Создай файл example.txt с текстом A, затем допиши B", "ordered")
    assert [t["function"]["name"] for t in seen[1]["tools"]] == ["write_file"]
    assert (workspace / "example.txt").read_text() == "AB"
    assert all(ok for name, ok in agent.trace)


def test_conditional_tasks_keep_their_constraints():
    from chloe.runtime import ordered_file_actions
    assert ordered_file_actions("Прочитай a.txt, затем если разрешено, создай b.txt") == []
    assert ordered_file_actions("Прочитай a.csv, затем сохрани результат в b.txt") == [
        "read_table", "write_file"
    ]


def test_request_approval_after_an_inspection(workspace, monkeypatch):
    path = workspace / "existing.txt"
    path.write_text("original")
    script(monkeypatch, call("read_file", path=path.name), answer("Нужно разрешение на перезапись файла."),
           call("write_file", path=path.name, content="new"))
    prompts = []
    result = Agent().run("Перезапиши existing.txt. Сначала спроси разрешения.", "ask-after-read",
                         confirm=prompts.append)
    assert len(prompts) == 1 and "отменена" in result
    assert path.read_text() == "original"
