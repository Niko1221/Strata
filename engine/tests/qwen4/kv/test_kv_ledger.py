"""Offline checks for ledger coverage and imported evidence."""
import json
from itertools import product

import pytest

import kv_ledger as ledger


def test_inventory():
    assert [len(list(ledger.candidates(b))) for b in ledger.BUILD] == [7, 17, 28, 49]
    assert "kvarn6/kvarn4" in ledger.candidates("matrix")
    assert "kvarn4/kvarn6" not in ledger.candidates("matrix")
    assert "kvarn4/kvarn6" in ledger.candidates("all-pairs")
    cases = list(ledger.inventory())
    ids = {ledger.identifier("baseline", "kvarn4", c) for c in cases}
    assert len(ids) == len(cases)
    placements = [("", 1, 1), ("", 2, 1), ("", 4, 1), ("22", 1, 1),
                  ("22", 2, 1), ("22", 4, 1), ("22", 2, 2), ("22", 4, 2)]
    windows = [(w, None) for w in (0, 32768, 196608, 20480, 8192, 4096)]
    windows.extend(("auto", w) for w in (20480, 8192, 4096))
    assert {((c["split"], c["slots"], c["groups"]), c["mtp"], c["route"],
             (c["resident"], c["retry"])) for c in cases} == set(
        product(placements, (True, False), ledger.ROUTES, windows))
    release = [c for c in cases if c["route"] == "native" and c["context"] == 524288
               and c["slots"] == 4 and c["groups"] == 2 and c["mtp"]]
    assert {(c["prompt"], c["mode"], c["arrival"]) for c in release} == set(product(
        [8192, 196480, 196608, 196736, 524032], ["cold", "warm", "reuse"],
        ["simultaneous", "staggered"]))


def test_overlap_uses_admission_only():
    rows = [dict(slot=i, dispatch=0, admit=i, end=4 + i) for i in range(4)]
    measured = ledger.observation({"rows": rows}, 4)
    assert measured["peak"] == 4
    assert measured["timeline"][3] == [3, [0, 1, 2, 3]]
    rows[0]["end"] = 1
    assert ledger.observation({"rows": rows}, 4)["peak"] == 3
    del rows[1]["admit"]
    assert ledger.observation({"rows": rows}, 4)["peak"] is None
    assert ledger.observation({"rows": rows[1:]}, 4)["timeline"] == []
    solo = ledger.observation({"rows": [dict(slot=0, dispatch=0, end=2)]}, 1)
    assert solo["clock"] == "dispatch" and solo["peak"] == 1


def write(path, *entries):
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


@pytest.fixture()
def case(monkeypatch):
    example = next(c for c in ledger.inventory() if c["prompt"] == 524032 and
                   c["slots"] == 4 and c["groups"] == 2 and c["mtp"])
    monkeypatch.setattr(ledger, "inventory", lambda: [example])
    return example


def test_notes_and_unrun(case, tmp_path):
    key = ledger.identifier("baseline", "kvarn4", case)
    note = dict(case_id=key, owner="api", evidence="probe.log:1", status="skipped")
    notes = write(tmp_path / "notes.jsonl", note, dict(note, status="failed"),
                  dict(note, status="observed", info={"kv_resident": "8192"}))
    path = tmp_path / "ledger.jsonl"
    ledger.main([str(path), "--notes", str(notes)])
    entries = [entry for _, entry in ledger.read_jsonl(path)]
    assert len(entries) == 7
    assert sum(e["result"] == "unrun" for e in entries) == 6
    row = next(e for e in entries if e["case_id"] == key)
    assert row["result"] == "failed"
    assert row["requested"]["resident"] == 196608
    assert row["attempts"][2]["effective"] == {"kv_resident": "8192"}
    assert row["attempts"][0]["status"] == "skipped"
    with pytest.raises(FileExistsError):
        ledger.main([str(path)])


def test_na_requires_both_references(case, tmp_path):
    key = ledger.identifier("baseline", "kvarn4", case)
    note = dict(case_id=key, owner="launch", evidence="refusal.log", status="na",
                negative_test="test_negative.py:4", standard_restriction="engine.cpp:12")
    assert ledger.manual(note, 4)["status"] == "na"
    for field in ("negative_test", "standard_restriction"):
        with pytest.raises(ValueError):
            ledger.manual(dict(note, **{field: " "}), 4)
    notes = write(tmp_path / "notes.jsonl", note, dict(note, status="failed"))
    with pytest.raises(ValueError, match="conflicting"):
        list(ledger.ledger("baseline", [], [notes], "test"))
    write(notes, dict(note, case_id="unknown"))
    with pytest.raises(ValueError, match="unknown case_id"):
        list(ledger.ledger("baseline", [], [notes], "test"))


def test_timing_import(case, tmp_path):
    header = {"case": dict(case, candidate="kvarn4", rounds=1, corpus="private")}
    records = [dict(kv=fmt, round=0, status="measured", info=dict(kv=fmt, unknown="private"),
                    rows=[dict(slot=i, admit=i, end=i + 5, prompt=524032, tokens=[987654321],
                               reused=0, fresh=524032) for i in range(4)])
               for fmt in ("kvarn4", "int8", "q4_0", "fp8", "k8v4")]
    timing = write(tmp_path / "raw.jsonl", header, *records, {"status": "smoke"})
    row = next(r for r in ledger.ledger("baseline", [timing], [], "test") if r["attempts"])
    assert row["planned"] and row["result"] == "observed"
    attempt, = row["attempts"]
    assert attempt["report"] == {"status": "smoke", "evidence": "raw.jsonl:7"}
    assert attempt["counts"]["fp16"] == 0
    assert attempt["records"][0]["peak"] == 4
    assert attempt["records"][0]["inputs"][0]["output"] == 1
    assert "private" not in json.dumps(row) and "987654321" not in json.dumps(row)
    for footer, result in [([], "incomplete"), ([{"status": "fail"}], "failed"),
                           ([{"status": "pass"}], "incomplete")]:
        write(timing, header, *records[:-1], *footer)
        assert ledger.timing(timing, "baseline", "test")[2]["status"] == result
    header["case"]["prompt"] = 4096
    write(timing, header, {"round": 0, "kv": "int8", "status": "error"})
    rows = list(ledger.ledger("baseline", [timing], [], "test"))
    assert rows[-1]["result"] == "failed" and not rows[-1]["planned"]
    assert all(row["result"] == "unrun" for row in rows[:-1])
