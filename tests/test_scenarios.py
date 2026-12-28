"""Offline tests of the live suite. They never open a model or a browser."""

import argparse
import subprocess
from pathlib import Path

import pytest

from benchmarks import scenarios as suite
from benchmarks.cases import CASES, CONVERSATION
from benchmarks.scenario_checks import check_code
from benchmarks.scenario_worker import check_file, fixture, matches


def options(**kw):
    defaults = dict(category=None, smoke=False, ids=None, repeat_hard=0, retry_failed=None, long=False)
    return argparse.Namespace(**{**defaults, **kw})


def test_live_manifest_is_frozen_and_uses_nine_separate_categories():
    counts = {
        "chat": 10,
        "file": 15,
        "data": 15,
        "code": 15,
        "memory": 10,
        "web": 10,
        "app": 5,
        "multi": 10,
        "error": 10,
    }
    assert len(set(c.key for c in CASES)) == len(CASES) == len(set(c.turns for c in CASES)) == 100
    assert all(c.answer or c.outputs or c.tools for c in CASES)
    assert len(suite.select(options(smoke=True))) == 9
    for name, n in counts.items():
        assert len(suite.select(options(category=name))) == n
    jobs = suite.select(options(repeat_hard=3))
    assert len(jobs) == 100 + 3 * (sum(c.hard for c in CASES) + 6)
    assert all(sum(case is c for _, case in jobs) == 4 for c in CASES if c.hard)
    assert len(suite.select(options(long=True))[0][1].turns) == len(CONVERSATION) == 30
    for c in CASES:
        for rule in (c.answer, c.negative, c.fact, c.tools):
            matches(rule, "")
    with pytest.raises(ValueError):
        suite.select(options(ids="chat01,chat01"))


def test_progress_resume_and_failed_rerun_keep_the_original_evidence(tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    monkeypatch.setattr(suite, "local_model", lambda value: "fixture")
    started = []

    def worker(case, args):
        started.append(case.key)
        if len(started) == 2:
            raise KeyboardInterrupt()
        return dict(status="ok" if case.key == "chat01" else "failed", issues=[])

    monkeypatch.setattr(suite, "run_one", worker)
    argv = ["suite", "--out", str(out), "--ids", "chat01,chat02,chat03"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(KeyboardInterrupt):
        suite.main()
    assert suite.read(out)["summary"]["total"] == 1
    with pytest.raises(SystemExit):
        suite.main()
    monkeypatch.setattr("sys.argv", argv + ["--resume", "--sampling", "greedy"])
    with pytest.raises(SystemExit):
        suite.main()
    monkeypatch.setattr("sys.argv", argv + ["--resume"])
    assert suite.main() == 1
    assert started == ["chat01", "chat02", "chat02", "chat03"]
    assert [key for key, _ in suite.select(options(retry_failed=out))] == ["chat02", "chat03"]
    saved = suite.read(out)
    assert saved["categories"]["chat"]["statuses"] == {"ok": 1, "failed": 2}
    assert suite.delta([{"id": "chat02", "status": "ok"}], saved["rows"])["passed_change"] == 1


def test_timeout_is_counted_and_owned_worker_directory_disappears(monkeypatch):
    roots = []

    def timeout(*args, **kwargs):
        env = kwargs["env"]
        assert env["PYTHON_DOTENV_DISABLED"] == "1" and env["TELEGRAM_TOKEN"] == ""
        assert "CHLOE_API_TOKEN" not in env and "CHLOE_ZAI_KEY" not in env
        roots.append(Path(env["CHLOE_HOME"]).parent)
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setenv("CHLOE_API_TOKEN", "synthetic")
    monkeypatch.setattr(suite.subprocess, "run", timeout)
    row = suite.run_one(CASES[0], options(model="fixture", timeout=1, details=False, sampling="app"))
    assert row["status"] == "failed" and row["issues"] == ["timeout"]
    assert roots and not roots[0].exists()


@pytest.mark.parametrize(
    "extra", ["\nprint('unexpected')", "\nimport os", "\nclass Extra: pass", "\nexec('x=3')"]
)
def test_untrusted_generated_program_does_not_enter_the_test_process(tmp_path, extra):
    path = tmp_path / "add.py"
    routine = "def add(a,b): return a + b"
    path.write_text(routine)
    assert check_code(path, ("add", "+", 2))
    path.write_text(routine + extra)
    assert not check_code(path, ("add", "+", 2))


def test_sheet_oracle_catches_damage_even_outside_the_target(tmp_path):
    from openpyxl import load_workbook

    fixture(tmp_path, {"ledger.xlsx": None})
    path = tmp_path / "ledger.xlsx"
    assert check_file(path, {})
    book = load_workbook(path)
    book["Budget"]["B2"] = 174
    book["Archive"]["B2"] = "other"
    book.save(path)
    book.close()
    assert not check_file(path, {"B2": 174})


def test_self_reference_is_checked_on_greetings_and_reports_but_not_quoted_text():
    from benchmarks.scenario_worker import masculine_self

    assert masculine_self("Привет, Вера! Рад знакомству.")
    assert masculine_self("Готово! Создал функцию calc.")
    assert masculine_self("Перешёл к окну браузера.")
    assert masculine_self("Прочитал файлы и сравнил данные.")
    assert not masculine_self("Привет! Рада познакомиться. Я проверила файл.")
    assert not masculine_self("Строка «Рад знакомству» и пример. `Создал файл`")
    assert not masculine_self("Он создал файл.")


def test_identity_oracle_tracks_selected_model_and_preserves_regex_metacharacters():
    from benchmarks.scenario_worker import answer_rule

    case = next(c for c in CASES if c.key == "chat04")
    rule = answer_rule(case.answer, "org/model.5+-GGUF:Q5")
    assert matches(rule, "Локальная модель model.5+")
    assert not matches(rule, "Локальная модель modelX55")
    assert not matches(rule, "model.5+")


def test_twenty_followups_are_separate_from_the_main_score():
    followups = suite.select(options(followups=True))
    assert len(followups) == len({case.turns[-1] for _, case in followups}) == 20
    assert all(len(case.turns) == 2 for _, case in followups)
    for _, case in followups:
        for rule in case.first, case.answer, case.negative:
            matches(rule, "")


def test_failed_worker_import_preserves_last_good_checkpoint(tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    monkeypatch.setattr(suite, "local_model", lambda value: "fixture")
    started = []

    def worker(case, args):
        started.append(case.key)
        if len(started) == 2:
            return dict(status="failed", worker_exit=True, issues=["worker exit 1"])
        return dict(status="ok", issues=[])

    monkeypatch.setattr(suite, "run_one", worker)
    argv = ["suite", "--out", str(out), "--ids", "file01,file02,file03"]
    monkeypatch.setattr("sys.argv", argv)
    assert suite.main() == 2
    assert started == ["file01", "file02"] and suite.read(out)["summary"]["total"] == 1
    monkeypatch.setattr("sys.argv", argv + ["--resume"])
    assert suite.main() == 0
    assert started == ["file01", "file02", "file02", "file03"]


def test_model_outage_keeps_the_failure_and_stops_before_the_next_case(tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    probes = iter(["fixture", None, "fixture"])
    started = []

    def probe(name):
        model = next(probes)
        if model is None:
            raise OSError("Server offline")
        return model

    def worker(case, args):
        started.append(case.key)
        if case.key == "chat02":
            return dict(status="failed", responses=0, issues=["no real model response"])
        return dict(status="ok", responses=1, issues=[])

    monkeypatch.setattr(suite, "local_model", probe)
    monkeypatch.setattr(suite, "run_one", worker)
    argv = ["suite", "--out", str(out), "--ids", "chat01,chat02,chat03"]
    monkeypatch.setattr("sys.argv", argv)
    assert suite.main() == 2
    assert started == ["chat01", "chat02"]
    assert suite.read(out)["summary"]["statuses"] == {"ok": 1, "failed": 1}

    monkeypatch.setattr("sys.argv", argv + ["--resume"])
    assert suite.main() == 1
    assert started == ["chat01", "chat02", "chat03"]
    assert [key for key, _ in suite.select(options(retry_failed=out))] == ["chat02"]


def test_model_probe_reports_an_unavailable_server_without_a_traceback(monkeypatch, tmp_path, capsys):
    import httpx

    def offline(*args, **kwargs):
        raise httpx.ConnectError("unavailable")

    monkeypatch.setattr(httpx.Client, "get", offline)
    out = tmp_path / "offline.json"
    monkeypatch.setattr("sys.argv", ["suite", "--out", str(out), "--smoke"])
    with pytest.raises(SystemExit) as exc:
        suite.main()
    assert exc.value.code == 2 and not out.exists()
    assert "Local llama.cpp is unavailable" in capsys.readouterr().err


def test_dialogue_and_review_rules_require_meaning_as_well_as_word_forms():
    extra = dict(suite.select(options(extra=True)))["extra20"]
    assert matches(extra.answer, "Деление на ноль из-за пустого списка.")
    assert matches(extra.answer, "Знаменатель равен нулю, когда len(v) == 0.")
    assert not matches(extra.answer, "Деление на ноль.")
    assert not matches(extra.answer, "Список пустой.")

    headline = CONVERSATION[24][1]
    assert matches(headline, "Орбита. SQL с ведущим Львом")
    assert matches(headline, "Орбита. Ведущий SQL — Лев")
    assert not matches(headline, "Орбита. SQL с ведущим Львовичем")
    assert not matches(headline, "Орбита. SQL с Евой")

    refusal = dict(suite.select(options(followups=True)))["follow02"]
    assert matches(refusal.answer, "Отлично, перевод не нужен.")
    assert matches(refusal.negative, "Хорошо, перевод Wind.")


def test_variants_keep_their_own_ids_and_require_byte_exact_copies(tmp_path):
    original = {key for key, _ in suite.select(options())}
    variants = suite.select(options(variants=True))
    ids = {key for key, _ in variants}
    assert len(variants) == len(ids) == 12 and not original & ids
    assert len(suite.select(options(variants=True, repeat_hard=3))) == 24
    for _, case in variants:
        for rule in (case.answer, case.negative, case.fact, case.tools):
            matches(rule, "")
    path = tmp_path / "source.txt"
    expected = b"\xef\xbb\xbfhello\r\n"
    path.write_bytes(expected)
    assert check_file(path, expected)
    for changed in (b"hello\r\n", b"\xef\xbb\xbfhello\n", b"\xef\xbb\xbfhello"):
        path.write_bytes(changed)
        assert not check_file(path, expected)
