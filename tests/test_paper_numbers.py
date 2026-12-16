"""Every number quoted in the paper matches the frozen result files."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("paper_numbers", ROOT / "paper" / "check_numbers.py")
numbers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(numbers)
PAPER = (ROOT / "paper" / "main.tex").read_text()


def _check_modified(tmp_path, old: str, new: str) -> list[str]:
    assert PAPER.count(old) == 1, old
    path = tmp_path / "main.tex"
    path.write_text(PAPER.replace(old, new))
    failures, _ = numbers.run_checks(path)
    return failures


def test_paper_numbers_match_results():
    failures, counts = numbers.run_checks()
    assert failures == []
    assert counts["table"] == 5 and counts["claim"] > 50 and counts["fact"] > 50


def test_a_changed_text_number_fails(tmp_path):
    failures = _check_modified(tmp_path, "58.4\\% (known parameters)", "58.5\\% (known parameters)")
    assert any(f.startswith("claim E1 accuracies") for f in failures)


def test_a_changed_table_cell_fails(tmp_path):
    failures = _check_modified(tmp_path, "none & 1.60 & 8,834.1", "none & 1.60 & 8,834.2")
    assert any(f.startswith("table tab:e9") for f in failures)


def test_an_unchecked_number_fails(tmp_path):
    failures = _check_modified(tmp_path, "\\section{Limitations}",
                               "\\section{Limitations} We also ran 7 extra trials.")
    assert any("uncovered number '7'" in f for f in failures)


def test_rounding_is_half_up():
    assert numbers.r(2.25, 1) == "2.3" and numbers.pct(0.58405, 2) == "58.41"
    assert numbers.comma(8834.05) == "8,834.1" and numbers.signed(0.1, 2) == "+0.10"


def test_changed_e5b_gate_cell_fails(tmp_path):
    failures = _check_modified(tmp_path, "$-393.7$ $[-541.3, -255.7]$",
                               "$-394.7$ $[-541.3, -255.7]$")
    assert any(f.startswith("table tab:e5b-gate") for f in failures)


def test_changed_e5b_claim_fails(tmp_path):
    failures = _check_modified(tmp_path, "backlog falls by 393.7 task-ticks",
                               "backlog falls by 394.7 task-ticks")
    assert any(f.startswith("claim E5b ES backlog gains") for f in failures)
