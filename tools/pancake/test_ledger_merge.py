"""Tests of ledger_merge.py: row parsing, edit-versus-collision rule, spec numbers (no git needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger_merge as L  # noqa: E402

A = "| T-1 | 2026-12-01 | Item one | cmd | hw | tier | numbers | exact | PASS | - |"
A_EDIT = "| T-1 | 2026-12-01 | Item one | cmd | hw | tier | numbers corrected | exact | PASS | - |"
B = "| T-1 | 2026-12-02 | Another test | cmd | hw | tier | n | exact | BAD | - |"


def test_rows_and_duplicates():
    text = "head\n" + A + "\n" + B + "\n"
    assert list(L.ledger_rows(text)) == ["T-1"]
    assert L.dup_ids(text) == ["T-1"]
    assert L.dup_ids(A + "\n") == []


def test_same_test_is_an_edit_not_a_collision():
    assert L.same_test(A, A_EDIT)
    assert not L.same_test(A, B)


def test_content_key_ignores_the_id():
    assert L.content_key(A) == L.content_key(A.replace("| T-1 |", "| T-9 |"))


def test_spec_number_keeps_the_letter():
    assert L.spec_number("bench/specs/354b-v0223-x.json") == "354b"
    assert L.spec_number("bench/specs/520-a.json") == "520"
    assert L.spec_number("bench/specs/notes.json") == ""
