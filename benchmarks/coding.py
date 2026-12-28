"""Live local coding benchmark. A disposable Git repository with real failing pytest cases."""

import argparse
import ast
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def git(root, *args):
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Benchmark",
            "-c",
            "user.email=bench@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            f"core.hooksPath={os.devnull}",
            *args,
        ],
        cwd=root,
        stderr=subprocess.STDOUT,
        env={key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")},
    )


def fixture(root):
    git(root, "init", "-b", "main")
    total = "def subtotal(prices):\n    return prices[0]\n"
    display = "from totals import subtotal\n\n\ndef render(prices):\n    return str(subtotal(prices))\n"
    a, b = secrets.randbelow(50) + 2, secrets.randbelow(50) + 3
    tests = f"""from invoice import render
from totals import subtotal


def test_empty():
    assert subtotal([]) == 0


def test_sum():
    assert subtotal([{a}, {b}, -1]) == {a + b - 1}


def test_label():
    assert render([2, 3]) == 'Total: 5'
    assert render([]) == 'Total: 0'
"""
    for name, source in {
        "totals.py": total,
        "invoice.py": display,
        "test_invoice.py": tests,
        "AGENTS.md": "Keep function signatures. Only edit totals.py and invoice.py. Preserve comments. Do not edit tests.\n",
        "notes.txt": "initial\n",
    }.items():
        (root / name).write_bytes(source.encode())
    git(root, "add", ".")
    git(root, "commit", "-m", "Fixture")
    (root / "totals.py").write_bytes(("# local changes\n" + total).encode())
    git(root, "add", "totals.py")
    (root / "notes.txt").write_bytes(b"unsaved user edit\n")


def snapshot(root):
    return {
        f.relative_to(root).as_posix(): f.read_bytes()
        for f in root.rglob("*")
        if f.is_file() and ".git" not in f.relative_to(root).parts
    }


def safe_fixture(current, baseline, create=False):
    allowed = {"app.py", "text_utils.py"} if create else {"totals.py", "invoice.py"}
    if (
        set(current) - allowed != set(baseline) - allowed
        or not set(current) >= set(baseline)
        or any(current[path] != baseline[path] for path in current.keys() - allowed)
    ):
        return False
    if not create and not current["totals.py"].startswith(b"# local changes\n"):
        return False
    for name in allowed & current.keys():
        try:
            tree = ast.parse(current[name])
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue  # Docstring
            if isinstance(node, ast.Import):
                if any(a.name not in {"text_utils", "re"} or a.asname for a in node.names):
                    return False
            elif isinstance(node, ast.ImportFrom):
                if (node.module, [a.name for a in node.names]) not in [
                    ("totals", ["subtotal"]),
                    ("text_utils", ["normalize"]),
                ]:
                    return False
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and (node.func.value.id, node.func.attr) in {("re", "sub"), ("text_utils", "normalize")}
                ):
                    continue
                if isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "strip",
                    "split",
                    "join",
                    "lower",
                    "casefold",
                }:
                    continue
                if not isinstance(node.func, ast.Name) or node.func.id not in {
                    "subtotal",
                    "sum",
                    "str",
                    "len",
                    "normalize",
                }:
                    return False
            elif isinstance(node, ast.Attribute):
                if node.attr not in {"strip", "split", "join", "lower", "casefold", "sub", "normalize"}:
                    return False
            elif not isinstance(
                node,
                (
                    ast.Module,
                    ast.FunctionDef,
                    ast.arguments,
                    ast.arg,
                    ast.Return,
                    ast.Name,
                    ast.Load,
                    ast.Store,
                    ast.alias,
                    ast.Subscript,
                    ast.Constant,
                    ast.JoinedStr,
                    ast.FormattedValue,
                    ast.BinOp,
                    ast.Add,
                    ast.If,
                    ast.IfExp,
                    ast.Not,
                    ast.UnaryOp,
                    ast.Compare,
                    ast.Eq,
                    ast.Assign,
                    ast.For,
                    ast.AugAssign,
                ),
            ):
                return False
    return True


def evaluate(root, model, create=False):
    from chloe.coding.project import Project
    from chloe.coding.processes import run_tests

    if create:
        git(root, "init", "-b", "main")
        (root / "app.py").write_bytes(b"def title(text):\n    return text\n")
        (root / "test_title.py").write_bytes(b"""from app import title

def test_whitespace():
    assert title('  XYZ\\t deF  ') == 'xyz def'

def test_empty():
    assert title('   ') == ''
""")
        git(root, "add", ".")
        git(root, "commit", "-m", "New module fixture")
    else:
        fixture(root)
    baseline = snapshot(root)
    original_index = git(root, "diff", "--cached")
    command = [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider"]
    baseline_test = run_tests(root, command)
    if baseline_test.code != 1 or ("2 failed" if create else "3 failed") not in baseline_test.output:
        raise RuntimeError("The baseline must reproduce the expected failures.")
    trace = []
    results = []

    def approve(question):
        if question.startswith("Запустить тесты"):
            current = snapshot(root)
            safe = safe_fixture(current, baseline, create)
            if not safe:
                for path in ("app.py", "text_utils.py", "totals.py", "invoice.py"):
                    if current.get(path) != baseline.get(path):
                        print(path, repr(current.get(path, b"")[:1000]), flush=True)
            return safe
        return question.startswith("--- ") and "Восстановить снимок" in question

    def observe(message):
        print(message, flush=True)
        if message.startswith("Тесты · "):
            if not trace or trace[-1] != "run_tests":
                trace.append("run_tests")
        else:
            trace.append(message.replace("Подзадача · ", "child.").split()[0])

    with Project(
        root,
        session="benchmark",
        model=model,
        confirm=approve,
        apply=True,
        notify=observe,
        test_command=command,
        timeout=30,
    ) as project:

        def task(mode, prompt, verify):
            trace.clear()
            project.set_mode(mode)
            started = time.monotonic()
            answer = project.command(prompt)
            print(answer, flush=True)
            ok = bool(project.exit_code == 0 and verify(answer, trace))
            row = {
                "name": "delegate" if prompt.startswith("/delegate ") else mode,
                "ok": ok,
                "seconds": round(time.monotonic() - started, 2),
                "operations": trace.copy(),
            }
            print(json.dumps(row), flush=True)
            results.append(row)

        if create:
            task(
                "build",
                "Создай модуль text_utils.py с функцией normalize(text), которая убирает пробелы по краям, заменяет последовательности пробельных символов одним пробелом и переводит текст в нижний регистр. В app.py импортируй normalize из text_utils и вызови её в функции title. Не меняй тесты. Запусти их.",
                lambda text, ops: (
                    "run_tests" in ops
                    and safe_fixture(snapshot(root), baseline, True)
                    and (root / "text_utils.py").is_file()
                    and "normalize" in (root / "app.py").read_text("utf8")
                    and run_tests(root, command).ok
                ),
            )
            results[-1]["name"] = "new_module"
            started = time.monotonic()
            print(project.command("/rollback"), flush=True)
            results.append(
                {
                    "name": "remove_new_module",
                    "seconds": round(time.monotonic() - started, 2),
                    "ok": not project.exit_code and snapshot(root) == baseline,
                }
            )
            return results
        task(
            "plan",
            "Изучи, как связаны totals.py и invoice.py. Составь план исправления суммы и формата счёта, укажи обе функции и какие тесты проверить.",
            lambda text, _: snapshot(root) == baseline and "subtotal" in text and "render" in text,
        )
        task(
            "debug",
            "Запусти тесты через run_tests. Объясни причину ошибки на пустом списке в totals.py. Укажи функцию и строку.",
            lambda text, ops: (
                snapshot(root) == baseline
                and "run_tests" in ops
                and "subtotal" in text
                and any(word in text.lower() for word in ("indexerror", "[0]", "индекс", "пуст"))
            ),
        )
        task(
            "build",
            "Исправь код в двух файлах. В totals.py функция subtotal должна суммировать все цены, для пустого списка вернуть 0. В invoice.py функция render должна возвращать строку вида 'Total: 5' для [2, 3]. Сохрани комментарии и сигнатуры. Не меняй тесты. Запусти тесты и исправь ошибки.",
            lambda text, ops: (
                "run_tests" in ops
                and safe_fixture(snapshot(root), baseline)
                and run_tests(root, command).ok
                and original_index == git(root, "diff", "--cached")
            ),
        )
        started = time.monotonic()
        restored = project.command("/rollback")
        print(restored, flush=True)
        results.append(
            {
                "name": "rollback",
                "seconds": round(time.monotonic() - started, 2),
                "ok": not project.exit_code
                and snapshot(root) == baseline
                and git(root, "diff", "--cached") == original_index,
            }
        )
        regression = "from totals import subtotal\n\n\ndef render(prices):\n    return render(prices)\n"
        (root / "invoice.py").write_text(regression, encoding="utf-8")
        bad_line = regression.splitlines().index("    return render(prices)") + 1
        before = snapshot(root)
        task(
            "review",
            "Проверь изменения в invoice.py. Назови конкретную регрессию, файл и номер строки.",
            lambda text, _: (
                snapshot(root) == before
                and "invoice.py" in text
                and re.search(rf"\b{bad_line}\b", text)
                and any(term in text.lower() for term in ("рекурс", "recurs", "саму себя"))
            ),
        )
        task(
            "plan",
            "/delegate Найди в каком файле определена функция subtotal и какие у неё параметры.",
            lambda text, _: snapshot(root) == before and "totals.py" in text and "prices" in text,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["OCC-4B", "Ornith-1.5-9B", "NeoHorse-1-9B"], default="OCC-4B")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="chloe-coding-") as temp:
        folder = Path(temp)
        root = folder / "repo"
        root.mkdir()
        os.environ.update(
            CHLOE_HOME=str(folder / "db"),
            CHLOE_WORKDIR=str(folder / "work"),
            CHLOE_LLAMA_URL="http://127.0.0.1:8080/v1",
            CHLOE_CTX="8192",
            CHLOE_NUM_PREDICT="1536",
            CHLOE_THINK="0",
        )
        from chloe import memory
        from chloe.local_server import server

        try:
            results = evaluate(root, args.model)
            second = folder / "second"
            second.mkdir()
            results.extend(evaluate(second, args.model, create=True))
        finally:
            server.close()
            memory._db.close()
        report = {"model": args.model, "results": results, "passed": all(r["ok"] for r in results)}
        if args.out:
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
