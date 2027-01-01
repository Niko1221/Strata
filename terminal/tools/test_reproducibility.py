"""Offline fixtures for the existing logit (LOGS / LGB1) and batch-interleave dump formats."""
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


def dump_lgb1(path, records):
    """Write LGB1 records: each item is (slot, ordinal, position, token, u32_words)."""
    with path.open("wb") as f:
        for slot, ordinal, position, token, words in records:
            f.write(logits.LGB1_HEADER.pack(logits.LGB1_MAGIC, slot, ordinal, position, token, len(words)))
            f.write(struct.pack(f"<{len(words)}I", *words))
    return path


def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def test_signed_zero_is_zero_ulp_but_not_bit_exact(tmp_path, capsys):
    a = dump(tmp_path / "a", [0])
    b = dump(tmp_path / "b", [0x80000000])
    assert logits.compare(a, a)["bit_exact"]
    assert logits.main([str(a), "--compare", str(a)]) == 0
    capsys.readouterr()
    # Default contract is C1 bitwise: +0.0 vs -0.0 must exit 1 and report signed_zero_mismatches.
    assert logits.main([str(a), "--compare", str(b)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["bit_exact"] and report["max_ulp"] == 0
    assert report["bit_mismatched_values"] == 1
    assert report["signed_zero_mismatches"] == 1
    assert report["ulp_mismatched_values"] == 0
    assert report["max_abs"] == 0.0 and report["max_rel"] == 0.0
    assert report["argmax_mismatches"] == 0
    assert report["contract"] == {"mode": "bitwise", "passed": False}
    # Under C2 ULP with max_ulp=0, +0.0 vs -0.0 passes while still reporting bit_exact=False.
    assert logits.main([str(a), "--compare", str(b), "--contract", "ulp", "--max-ulp", "0"]) == 0
    report_ulp = json.loads(capsys.readouterr().out)
    assert not report_ulp["bit_exact"] and report_ulp["signed_zero_mismatches"] == 1
    assert report_ulp["contract"]["passed"] is True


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
        assert report["ulp_mismatched_values"] == 1
        assert report["signed_zero_mismatches"] == 0
        assert report["first_difference"] == {"record": 1, "row": 0, "position": 101, "token": 1}
        assert report["values"] == 4 and report["rows"] == 2


def test_invalid_logit_evidence(tmp_path):
    a = dump(tmp_path / "a", [0])
    b = tmp_path / "b"
    # Includes qNaN, sNaN, +Inf, -Inf (and paired NaN == NaN must also fail).
    for rows in ([], [[0, 1]], [[0], [1]], [[0x7fc00000]], [[0x7f800001]], [[0x7f800000]], [[0xff800000]]):
        with pytest.raises(ValueError):
            logits.compare(a, dump(b, *rows))
    for nonfinite in ([0x7fc00000], [0x7f800001], [0x7f800000], [0xff800000]):
        with pytest.raises(ValueError, match="non-finite"):
            logits.compare(dump(a, nonfinite), dump(b, nonfinite))
    with pytest.raises(ValueError, match="unaligned"):
        logits.compare(a, dump(b, [0], start=2))
    with pytest.raises(ValueError, match="no logit rows"):
        logits.compare(dump(a), dump(b))
    with pytest.raises(ValueError, match="rel_floor"):
        logits.compare(dump(a, [0]), dump(b, [0]), rel_floor=0.0)


def test_logit_divergence_masked_by_identical_argmax(tmp_path, capsys):
    # Runner-up shifts by +0.50 while top-1 token 0 stays argmax (mirrors replay.json M-3 trap).
    a = dump(tmp_path / "a", [f32_bits(5.0), f32_bits(1.0), f32_bits(0.0)])
    b = dump(tmp_path / "b", [f32_bits(5.0), f32_bits(1.5), f32_bits(0.0)])
    # Strict bitwise fails with exit code 1, exposing exact max_abs/max_rel/max_ulp despite 0 argmax flips.
    assert logits.main([str(a), "--compare", str(b)]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["argmax_mismatches"] == 0
    assert rep["first_argmax_difference"] is None
    assert not rep["bit_exact"]
    assert rep["max_ulp"] > 0
    assert rep["max_abs"] == pytest.approx(0.5, abs=1e-6)
    assert rep["max_rel"] == pytest.approx(0.5, abs=1e-6)
    assert rep["contract"]["passed"] is False
    # Abs/rel contract with tight bound fails; greedy contract passes while still reporting full drift.
    assert logits.main([str(a), "--compare", str(b), "--contract", "absrel", "--max-abs", "0.1", "--max-rel", "0.1"]) == 1
    capsys.readouterr()
    assert logits.main([str(a), "--compare", str(b), "--contract", "greedy"]) == 0
    rep_g = json.loads(capsys.readouterr().out)
    assert rep_g["contract"] == {"mode": "greedy", "passed": True}
    assert rep_g["max_abs"] == pytest.approx(0.5, abs=1e-6)


def test_lowest_id_argmax_tie_breaking_and_flip(tmp_path, capsys):
    # Equal top scores at indices 1 and 2 must pick lowest ID (1); shifting index 2 by +1 ULP flips to 2.
    one = f32_bits(2.0)
    a = dump(tmp_path / "a", [f32_bits(1.0), one, one])
    b = dump(tmp_path / "b", [f32_bits(1.0), one, one + 1])
    assert logits.main([str(a), "--compare", str(b), "--contract", "greedy"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["argmax_mismatches"] == 1
    assert rep["first_argmax_difference"]["ref_argmax"] == 1
    assert rep["first_argmax_difference"]["cand_argmax"] == 2
    assert rep["first_argmax_difference"]["ref_top1_margin"] == 0.0
    assert rep["contract"] == {"mode": "greedy", "passed": False}


def test_lgb1_schedule_reordered_and_first_divergence(tmp_path, capsys):
    # Different emission order in file (schedule A vs B) aligns by (slot, ordinal).
    # Slot 22 ordinal 0 matches bit-for-bit; ordinal 1 diverges in logits with same argmax;
    # ordinal 2 flips argmax from token 1 to token 2.
    s22_0 = [f32_bits(3.0), f32_bits(1.0), f32_bits(0.5)]
    s8_0 = [f32_bits(0.2), f32_bits(4.0), f32_bits(0.1)]
    s22_1_ref = [f32_bits(2.0), f32_bits(5.0), f32_bits(1.0)]
    s22_1_cand = [f32_bits(2.0), f32_bits(5.0), f32_bits(1.25)]
    s22_2_ref = [f32_bits(0.0), f32_bits(4.0), f32_bits(3.9)]
    s22_2_cand = [f32_bits(0.0), f32_bits(3.8), f32_bits(4.1)]

    a = dump_lgb1(tmp_path / "a.lgb1", [
        (22, 0, 384, 0, s22_0),
        (22, 1, 385, 1, s22_1_ref),
        (22, 2, 386, 1, s22_2_ref),
        (8, 0, 1024, 1, s8_0),
    ])
    # Schedule B emits slot 8 first, then slot 22.
    b = dump_lgb1(tmp_path / "b.lgb1", [
        (8, 0, 1024, 1, s8_0),
        (22, 0, 384, 0, s22_0),
        (22, 1, 385, 1, s22_1_cand),
        (22, 2, 386, 2, s22_2_cand),
    ])
    assert logits.detect_format(a) == "LGB1"
    # Inspection mode works on LGB1 without crashing.
    assert logits.main([str(a), "--slot", "22"]) == 0
    out_inspect = capsys.readouterr().out
    assert "slot 22 ordinal 0" in out_inspect and "slot 8 " not in out_inspect

    # Slot 8 alone is bit-exact despite appearing at a completely different offset in the file.
    assert logits.main([str(a), "--compare", str(b), "--slot", "8"]) == 0
    rep8 = json.loads(capsys.readouterr().out)
    assert rep8["format"] == "LGB1" and rep8["bit_exact"] and rep8["rows"] == 1

    # Full comparison detects first logit divergence at (slot=22, ordinal=1) BEFORE argmax flips at ordinal=2!
    assert logits.main([str(a), "--compare", str(b)]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["format"] == "LGB1"
    assert rep["rows"] == 4 and rep["values"] == 12
    assert rep["first_difference"] == {"slot": 22, "ordinal": 1, "position": 385, "token": 2}
    assert rep["argmax_mismatches"] == 1
    assert rep["emitted_token_mismatches"] == 1
    assert rep["first_argmax_difference"]["slot"] == 22
    assert rep["first_argmax_difference"]["ordinal"] == 2
    assert rep["first_argmax_difference"]["ref_argmax"] == 1
    assert rep["first_argmax_difference"]["cand_argmax"] == 2
    assert rep["max_abs"] == pytest.approx(0.25, abs=1e-6)


def test_lgb1_invalid_and_format_mismatch(tmp_path):
    logs_file = dump(tmp_path / "solo.bin", [f32_bits(1.0), f32_bits(2.0)])
    lgb1_a = dump_lgb1(tmp_path / "a.lgb1", [(0, 0, 10, 1, [f32_bits(1.0), f32_bits(2.0)])])
    lgb1_dup = dump_lgb1(tmp_path / "dup.lgb1", [
        (0, 0, 10, 1, [f32_bits(1.0), f32_bits(2.0)]),
        (0, 0, 10, 1, [f32_bits(1.0), f32_bits(2.0)]),
    ])
    lgb1_pos = dump_lgb1(tmp_path / "pos.lgb1", [(0, 0, 11, 1, [f32_bits(1.0), f32_bits(2.0)])])
    lgb1_nan = dump_lgb1(tmp_path / "nan.lgb1", [(0, 0, 10, 1, [0x7fc00000, f32_bits(2.0)])])
    with pytest.raises(ValueError, match="format mismatch"):
        logits.compare(logs_file, lgb1_a)
    with pytest.raises(ValueError, match="duplicate"):
        logits.compare(lgb1_dup, lgb1_a)
    with pytest.raises(ValueError, match="unaligned"):
        logits.compare(lgb1_a, lgb1_pos)
    with pytest.raises(ValueError, match="non-finite"):
        logits.compare(lgb1_a, lgb1_nan)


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


def test_cli_logits_exit_codes_0_1_2(tmp_path):
    a = dump(tmp_path / "a", [f32_bits(1.0), f32_bits(2.0)])
    b_same = dump(tmp_path / "b_same", [f32_bits(1.0), f32_bits(2.0)])
    b_drift = dump(tmp_path / "b_drift", [f32_bits(1.0), f32_bits(2.5)])
    b_nan = dump(tmp_path / "b_nan", [0x7fc00000, f32_bits(2.0)])
    for cand, expected in ((b_same, 0), (b_drift, 1), (b_nan, 2)):
        cmd = [sys.executable, logits.__file__, str(a), "--compare", str(cand)]
        assert subprocess.run(cmd, capture_output=True).returncode == expected


def test_numpy_and_stdlib_row_paths_match():
    if logits._np is None:
        return
    import array as _array
    x = _array.array("f", struct.unpack("<6f", struct.pack("<6I", 0x00000000, 0x80000001, f32_bits(-2.0), f32_bits(3.0), f32_bits(3.0), f32_bits(1.0))))
    y = _array.array("f", struct.unpack("<6f", struct.pack("<6I", 0x80000000, 0x00000001, f32_bits(-2.5), f32_bits(3.0), f32_bits(3.0), f32_bits(1.25))))
    assert logits._compare_row_py(x, y, 1e-6, "parity") == logits._compare_row_np(x, y, 1e-6, "parity")


def test_lgb1_greedy_rejects_emitted_and_header_argmax_mismatch(tmp_path, capsys):
    # L1 regression: identical logits (argmax=1) where header emitted token differs or disagrees with argmax.
    scores = [f32_bits(0.5), f32_bits(4.0), f32_bits(1.0)]
    a = dump_lgb1(tmp_path / "a.lgb1", [(0, 0, 10, 1, scores)])
    b = dump_lgb1(tmp_path / "b.lgb1", [(0, 0, 10, 2, scores)])
    assert logits.main([str(a), "--compare", str(b), "--contract", "greedy"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["bit_exact"] is True
    assert rep["argmax_mismatches"] == 0
    assert rep["emitted_token_mismatches"] == 1
    assert rep["header_argmax_mismatches"] == 1
    assert rep["first_header_argmax_mismatch"]["cand_emitted"] == 2
    assert rep["first_header_argmax_mismatch"]["cand_argmax"] == 1
    assert rep["contract"] == {"mode": "greedy", "passed": False}
    # Even if both headers match each other at token=2, greedy contract rejects because argmax is 1.
    assert logits.main([str(b), "--compare", str(b), "--contract", "greedy"]) == 1
    rep_both = json.loads(capsys.readouterr().out)
    assert rep_both["emitted_token_mismatches"] == 0
    assert rep_both["header_argmax_mismatches"] == 1
    assert rep_both["contract"] == {"mode": "greedy", "passed": False}
