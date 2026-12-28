"""Durability of the real-model runner, using an isolated test backend."""

import json
from types import SimpleNamespace

import pytest

from chloe import benchmark, tools


def options(tmp_path):
    return SimpleNamespace(
        model="ollama/test",
        ctx=8192,
        predict=1024,
        think=False,
        server_pid=None,
        out=tmp_path / "results.json",
        resume=False,
        repeat=1,
    )


def test_benchmark_continues_after_interruption(tmp_path, monkeypatch):
    from chloe import system

    args = options(tmp_path)
    original = tools.WORKDIR
    completed = []

    def evaluate(case, agent, work):
        assert tools.workspace_only.get() and tools.WORKDIR == work
        if len(completed) == 6 and not args.resume:
            raise KeyboardInterrupt
        completed.append(case.name)
        return dict(
            name=case.name,
            ok=True,
            group=case.group,
            calls=[["read_file", True]],
            seconds=1.0,
            false_success=False,
        )

    monkeypatch.setattr(benchmark, "evaluate", evaluate)
    monkeypatch.setattr(
        system, "hardware", lambda: dict(ram_free=10, ram_total=20, vram_free=None, vram_total=None)
    )
    first = tmp_path / "first"
    first.mkdir()
    with pytest.raises(KeyboardInterrupt):
        benchmark.run(args, first)
    assert tools.WORKDIR == original and not tools.workspace_only.get()
    partial = benchmark.progress_path(args.out)
    report = json.loads(partial.read_text(encoding="utf-8"))
    assert len(report["results"]) == 6
    assert not report["summary"]["passed"]
    with pytest.raises(ValueError, match="Неполный"):
        benchmark.compare([partial])
    second = tmp_path / "second"
    second.mkdir()
    args.resume = True
    report = benchmark.run(args, second)
    assert len(completed) == len(set(completed)) == 12
    assert report["summary"]["passed"]
    benchmark.save_report(args.out, report)
    assert "100.00%" in benchmark.compare([args.out])
    # Re-publishing the final checkpoint should also work offline.
    monkeypatch.setattr("chloe.llm.validate_profile", lambda _: pytest.fail("model was contacted"))
    assert benchmark.run(args, tmp_path)["summary"] == report["summary"]
    assert len(completed) == 12


def test_checkpoint_mismatch_or_corruption(tmp_path):
    file = tmp_path / "partial.json"
    profile = {"model": "one"}
    first = dict(name="write", group="simple")
    report = dict(suite=1, profile=profile, repetitions=1, peak_bytes={}, results=[first])
    benchmark.save_report(file, report)
    with pytest.raises(ValueError, match="Профиль"):
        benchmark.load_report(file, profile={"model": "two"}, repetitions=1)
    with pytest.raises(ValueError, match="Профиль"):
        benchmark.load_report(file, profile=profile, repetitions=2)
    with pytest.raises(ValueError, match="порядок"):
        benchmark.load_report(file, profile=profile, repetitions=1)
    first.update(name="read")
    benchmark.save_report(file, report)
    with pytest.raises(ValueError, match="Повреждены"):
        benchmark.load_report(file, profile=profile, repetitions=1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("calls", [["read_file", "false"]]),
        ("ok", 2),
        ("group", "invalid"),
        ("false_success", -1),
        ("seconds", float("nan")),
        ("seconds", -2),
        ("system_ram", "100"),
    ],
)
def test_corrupt_measurements_cannot_pass_comparison(tmp_path, field, value):
    path = tmp_path / "corrupt.json"
    data = [
        dict(name=name, group=group, ok=True, calls=[["read_file", True]], seconds=1, false_success=False)
        for name, group in benchmark.SUITE
    ]
    peaks = dict.fromkeys(benchmark.METRICS)
    if field in peaks:
        peaks[field] = value
    else:
        data[0][field] = value
    profile = {"model": "test"}
    benchmark.save_report(path, dict(suite=1, profile=profile, repetitions=1, results=data, peak_bytes=peaks))
    with pytest.raises(ValueError):
        benchmark.compare([path])
    with pytest.raises(ValueError):
        benchmark.load_report(path, profile=profile, repetitions=1)


def test_failed_publish_preserves_previous_checkpoint(tmp_path, monkeypatch):
    from pathlib import Path

    file = tmp_path / "result.json"
    file.write_text("original")

    def fail(*_):
        raise PermissionError("busy")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(PermissionError):
        benchmark.save_report(file, {"report": "new"})
    assert list(tmp_path.iterdir()) == [file]
    assert file.read_text() == "original"


def test_custom_profile_survives_benchmark_isolation(tmp_path, monkeypatch):
    from chloe import config, system

    profile_file = tmp_path / "models.json"
    profile_file.write_text('{"custom":{"provider":"ollama","model":"my-model","ctx":4096}}')
    args = options(tmp_path)
    args.model = "custom"
    args.ctx = None

    def check(case, agent, work):
        assert agent.profile.model == "my-model"
        assert agent.profile.ctx == 4096
        assert config.HOME != profile_file.parent
        assert work.is_relative_to(tmp_path / "isolated")
        raise KeyboardInterrupt

    root = tmp_path / "isolated"
    root.mkdir()
    monkeypatch.setattr(benchmark, "evaluate", check)
    monkeypatch.setattr(
        system, "hardware", lambda: dict(ram_free=10, ram_total=20, vram_free=None, vram_total=None)
    )
    with pytest.raises(KeyboardInterrupt):
        benchmark.run(args, root, profile_file=profile_file)
    assert not (profile_file.parent / "memory.db").exists()
