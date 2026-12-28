"""Table tools (CSV/XLSX) and how their results are reported."""
import json
from pathlib import Path

import pytest

import chloe.tools as tools_module
from chloe.reporting import FILE_TOOLS, classify, compose
from chloe.tools import SCHEMAS, Tools


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(tools_module, "WORKDIR", workspace)
    tools = Tools()
    tools.confirm = lambda q: True
    return tools, workspace


COLS = ["name", "qty"]
ROWS = [["apple", 3], ["pear", 5]]


@pytest.mark.parametrize("name", ["t.csv", "t.xlsx"])
def test_write_then_read_roundtrip(env, name):
    tools, ws = env
    assert tools.write_table(name, COLS, ROWS).startswith("Table created: ")

    data = json.loads(tools.read_table(name))
    assert data["columns"] == COLS
    assert data["total_rows"] == 2
    assert [r[0] for r in data["rows"]] == ["apple", "pear"]


def test_read_table_limit_and_total(env):
    tools, _ = env
    tools.write_table("t.csv", COLS, [[str(i), i] for i in range(50)])
    data = json.loads(tools.read_table("t.csv", limit=5))
    assert data["returned_rows"] == 5 and data["total_rows"] == 50


@pytest.mark.parametrize("args, fragment", [
    (("t.txt", COLS, ROWS), "CSV and XLSX"),
    (("t.csv", [], ROWS), "non-empty"),
    (("t.csv", [1, 2], ROWS), "string"),
    (("t.csv", COLS, "x"), "must be a list"),
    (("t.csv", COLS, [["only one"]]), "expected 2"),
])
def test_write_table_validation(env, args, fragment):
    tools, ws = env
    result = tools.write_table(*args)
    assert result.startswith("Error:") and fragment in result
    assert not list(ws.iterdir())


def test_declined_write_changes_nothing(env):
    tools, ws = env
    tools.require_confirmation = True
    tools.confirm = lambda q: False
    result = tools.write_table("t.csv", COLS, ROWS)
    assert result.startswith("User declined")
    assert not (ws / "t.csv").exists()


def test_table_outside_home_is_refused(env):
    tools, _ = env
    with pytest.raises(PermissionError):
        tools.write_table("/etc/t.csv", COLS, ROWS)


def test_formulas_set_fill_and_read(env):
    tools, ws = env
    tools.write_table("t.xlsx", ["a", "b"], [[1, 2], [3, 4], [5, 6]])

    assert tools.set_formula("t.xlsx", "C1", "=A1+B1").startswith("Formula saved.")
    assert tools.fill_formula("t.xlsx", "C1", "C1:C3").startswith("Formula filled")

    from openpyxl import load_workbook
    ws_ = load_workbook(ws / "t.xlsx").active
    assert ws_["C3"].value == "=A3+B3"  # relative references were shifted


def test_formula_rejected_for_csv_and_bad_input(env):
    tools, _ = env
    tools.write_table("t.csv", COLS, ROWS)
    assert "only in XLSX" in tools.set_formula("t.csv", "C1", "=1")
    tools.write_table("t.xlsx", COLS, ROWS)
    assert "must be a string starting with =" in tools.set_formula("t.xlsx", "C1", "1+1")
    assert "invalid cell" in tools.set_formula("t.xlsx", "!!", "=1")
    assert "invalid source" in tools.fill_formula("t.xlsx", "!!", "A1:A3")
    assert "invalid cell range" in tools.read_formulas("t.xlsx", "??")


# --- the reply must be built from the tool result, like for write_file ----------------------

def test_table_tools_are_tracked_as_file_operations():
    assert {"write_table", "set_formula", "fill_formula"} <= FILE_TOOLS


def test_classify_matches_real_table_results(env):
    tools, ws = env

    assert classify(tools.write_table("t.xlsx", ["a", "b"], [[1, 2], [3, 4]])) == (
        "table", str(ws / "t.xlsx"))
    assert classify(tools.set_formula("t.xlsx", "C1", "=A1+B1")) == (
        "formula", str(ws / "t.xlsx"))
    assert classify(tools.fill_formula("t.xlsx", "C1", "C1:C2")) == (
        "formula", str(ws / "t.xlsx"))

    tools.require_confirmation = True
    tools.confirm = lambda q: False
    assert classify(tools.write_table("n.csv", COLS, ROWS))[0] == "declined"
    assert classify(tools.set_formula("t.xlsx", "C1", "=1"))[0] == "declined"

    tools.confirm = lambda q: True
    assert classify(tools.write_table("n.txt", COLS, ROWS))[0] == "error"


def test_failed_table_write_overrides_a_false_success_claim():
    out = compose("Таблица успешно создана!", [("error", "Error: rows must be a list.")])
    assert "❌" in out and "успешно" not in out.splitlines()[0]


def test_table_tools_are_visible_to_the_model():
    names = {s["function"]["name"] for s in SCHEMAS}
    assert {"read_table", "write_table", "set_formula", "fill_formula", "read_formulas"} <= names


def test_workspace_prefix_and_formulas(env):
    from openpyxl import load_workbook
    tools, ws = env
    rows = [[i, 2, f"=A{i}*B{i}"] for i in range(2, 22)]
    tools.write_table(f"{ws.name}/products.xlsx", ["A", "B", "Total"], rows)
    assert not (ws / ws.name).exists()
    assert json.loads(tools.read_table("products.xlsx"))["rows"] == rows
    assert json.loads(tools.read_file("products.xlsx"))["rows"] == rows
    book = load_workbook(ws / "products.xlsx")
    assert all(c.font.bold for c in book.active[1])
    book.close()


def test_named_sheets_and_missing_sheet_leave_all_data_untouched(env):
    from openpyxl import Workbook

    tools, work = env
    path = work / "book.xlsx"
    wb = Workbook()
    wb.active.title = "North"
    wb.active["A1"] = "label"
    wb.active["A2"] = "first"
    dest = wb.create_sheet("South")
    dest["A1"] = "label"
    dest["A2"] = "second"
    wb.save(path)
    wb.close()
    original = path.read_bytes()
    assert json.loads(tools.read_table(path.name, sheet="South"))["rows"] == [["second"]]
    for method, args in [
        (tools.read_table, ()),
        (tools.read_formulas, ()),
        (tools.write_cell, ("A2", 5)),
        (tools.set_formula, ("A2", "=2+2")),
        (tools.fill_formula, ("A2", "A2:A3")),
    ]:
        result = method(path.name, *args, sheet="Unknown")
        assert result.startswith("Error: sheet not found:") and "North, South" in result
        assert path.read_bytes() == original


@pytest.mark.parametrize("extension", ["xlsx", "docx", "pdf"])
def test_text_writes_never_replace_a_binary_document(env, extension):
    tools, workspace = env
    path = workspace / f"report.{extension}"
    original = b"synthetic\x00document"
    path.write_bytes(original)
    for operation in (tools.write_file, tools.append_file):
        assert operation(path.name, "plain text").startswith("Error:")
        assert path.read_bytes() == original


def test_missing_workbook_dependency_does_not_leave_an_empty_file(env, monkeypatch):
    import sys

    tools, workspace = env
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    assert "openpyxl is not installed" in tools.write_table("untouched.xlsx", COLS, ROWS)
    assert not (workspace / "untouched.xlsx").exists()
