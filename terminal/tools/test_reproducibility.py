"""Offline fixtures for the existing logit and batch-interleave dump formats."""
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

_path = sys.path[:]
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import batch_interleave_test as batch
    import logits_dump as logits
finally:
    sys.path[:] = _path


def dump(path, *rows, start=100):
    with path.open("wb") as f:
        for rec, row in enumerate(rows):
            f.write(logits.HEADER.pack(logits.MAGIC, 1, len(row), rec, start + rec))
            f.write(struct.pack(f"<{len(row)}I", *row))
    return path


def test_signed_zero_is_zero_ulp_but_not_bit_exact(tmp_path, capsys):
    a = dump(tmp_path / "a", [0])
    b = dump(tmp_path / "b", [0x80000000])
    assert logits.compare(a, a)["bit_exact"]
    assert logits.main([str(a), "--compare", str(b)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["bit_exact"] and report["max_ulp"] == 0
    assert report["bit_mismatched_values"] == 1


@pytest.mark.parametrize("x,y,distance", [
    (0x3f800000, 0x3f800001, 1),
    (0xbf800001, 0xbf800000, 1),
    (0x80000001, 1, 2),
    (0x007fffff, 0x00800000, 1),
])
def test_float_steps_and_first_difference(tmp_path, x, y, distance):
    a = dump(tmp_path / "a", [0, 1], [0, x])
    b = dump(tmp_path / "b", [0, 1], [0, y])
    for left, right in ((a, b), (b, a)):
        report = logits.compare(left, right)
        assert report["max_ulp"] == distance
        assert report["first_difference"] == {"record": 1, "row": 0, "position": 101, "token": 1}
        assert report["values"] == 4 and report["rows"] == 2


def test_invalid_logit_evidence(tmp_path):
    a = dump(tmp_path / "a", [0])
    b = tmp_path / "b"
    for rows in ([], [[0, 1]], [[0], [1]], [[0x7fc00000]], [[0xff800000]]):
        with pytest.raises(ValueError):
            logits.compare(a, dump(b, *rows))
    with pytest.raises(ValueError, match="unaligned"):
        logits.compare(a, dump(b, [0], start=2))
    with pytest.raises(ValueError, match="no logit rows"):
        logits.compare(dump(a), dump(b))


def test_repeatable_batch_drift_and_nonrepeatable_solo(tmp_path, monkeypatch, capsys):
    run = {"solo": {"A": [1], "F2": []}, "slots": {"A": [1, 2], "A_slot_then_solo": [1], "F2": []}}
    path = tmp_path / "tokens.json"
    path.write_text(json.dumps(run))
    monkeypatch.setattr(sys, "argv", ["batch_interleave_test", "--compare-dumps", str(path), str(path)])
    assert batch.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["batch_mismatches"] == {"first": ["A"], "repeat": ["A"]}
    assert report["repeat_mismatches"] == {"solo": [], "slots": []}
    repeat = {"solo": {"A": [1, 2]}, "slots": {"A": [1, 2], "A_slot_then_solo": [1]}}
    report = batch.compare_dumps(run, repeat)
    assert report["batch_mismatches"]["repeat"] == ["A_slot_then_solo"]
    assert report["repeat_mismatches"] == {"solo": ["A"], "slots": []}


def test_incomplete_or_invalid_token_evidence():
    a = {"solo": {"A": [1]}, "slots": {"A": [1]}}
    for invalid in (None, {}, [], [True], [1.2], [-1], "1"):
        with pytest.raises(ValueError):
            batch.compare_dumps(a, {"solo": {"A": invalid}, "slots": {"A": invalid}})
    with pytest.raises(ValueError):
        batch.compare_dumps(a, {"solo": {"B": [1]}, "slots": {"B": [1]}})
    with pytest.raises(ValueError):
        batch.compare_dumps(a, {"solo": {"F2": []}, "slots": {"F2": []}})


def test_multiple_rows_and_invalid_dimensions(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for path, value in [(a, 1), (b, 2)]:
        path.write_bytes(logits.HEADER.pack(logits.MAGIC, 2, 2, 0, 9) + struct.pack("<4I", 0, 1, value, 4))
    assert logits.compare(a, b)["first_difference"] == {"record": 0, "row": 1, "position": 10, "token": 0}
    for invalid in ([], [0x7fc00000], [0x7f800000]):
        with pytest.raises(ValueError):
            logits.compare(dump(a, invalid), dump(b, invalid))


def test_cli_distinguishes_token_drift_from_bad_input(tmp_path):
    path = tmp_path / "tokens.json"
    command = [sys.executable, batch.__file__, "--compare-dumps", str(path), str(path)]
    for emitted, expected in (([1], 0), ([2], 1), ([], 2)):
        path.write_text(json.dumps({"solo": {"A": [1]}, "slots": {"A": emitted}}))
        assert subprocess.run(command, capture_output=True).returncode == expected
