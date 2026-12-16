"""Offline transcripts for kv_slots. No service, model or GPU is required."""
from types import SimpleNamespace

import pytest

import kv_slots as slots


class Transcript:
    def __init__(self, lines):
        self.lines = iter(lines)
        self.commands = []

    def begin(self):
        pass

    def read(self):
        return 0, next(self.lines).split()

    def send(self, cmd):
        self.commands.append(cmd)


JOBS = [("1,2,3", 5), ("4,5", 4), ("6", 3)]
ANSWERS = [[10, 11, 12, 13, 14], [20, 21, 22, 23], [30, 31, 32]]
CANCEL = """T 20
DONE 1 2 10 2 length
BADM 0 1
BT 0 21
T 10
DONE 1 3 10 2 length
BADM 1 1
BT 1 11
BT 0 22
BT 1 12
BDONE 1 3 cancel 7 drafts=1:0
T 30
DONE 1 1 10 2 length
BADM 1 1
BT 1 31
BT 0 23
BDONE 0 4 length 5 drafts=2:1
BT 1 32
BDONE 1 3 length 4 drafts=1:1"""


def test_inputs():
    case = SimpleNamespace(prompt=512, slots=4, decode=128, mode="cold")
    jobs = slots.workload(case)
    assert jobs == slots.workload(case)
    assert [len(ids.split(",")) for ids, _ in jobs] == [512, 511, 510, 509, 508]
    assert [n for _, n in jobs] == [128, 127, 126, 125, 124]
    assert len({ids.split(",")[0] for ids, _ in jobs}) == 5


def test_reference():
    engine = Transcript(["T 10", "T 11", "DONE 2 1 1 1 length 0 0",
                         "T 20", "T 21", "DONE 2 2 1 1 length 0 0"])
    assert slots.reference(engine, [("3", 2), ("4,5", 2)], False) == [[10, 11], [20, 21]]
    assert engine.commands == ["GEN 2 3", "GEN 2 4,5"]


def test_overlapping_admissions():
    engine = Transcript(["T 10", "DONE 1 1 10 2 length", "BADM 0 1", "T 20", "BT 0 11",
                         "DONE 1 2 10 2 length", "BADM 1 1", "BT 1 21",
                         "BDONE 1 2 length 5", "BDONE 0 2 length 6"])
    rows = slots.wave(engine, [("3", 2), ("4,5", 2), ("6", 2)], ANSWERS, False, False)
    assert [row["slot"] for row in rows] == [1, 0]
    assert engine.commands == ["BGEN 0 2 3", "BGEN 1 2 4,5"]


def test_stagger_and_cancel():
    engine = Transcript(CANCEL.splitlines())
    rows = slots.wave(engine, JOBS, ANSWERS, True, True)
    assert [(r["slot"], r["client"], r["finish"]) for r in rows] == [
        (1, 0, "cancel"), (0, 1, "length"), (1, 2, "length")]
    assert engine.commands == ["BGEN 0 4 4,5", "BGEN 1 5 1,2,3", "BSTOP 1", "BGEN 1 3 6"]


@pytest.mark.parametrize("old,new,match", [
    ("BT 1 12", "BT 1 22", "diverged"),
    ("T 30", "T 10", "diverged"),
    ("BT 1 31", "BT 1 13", "diverged"),
    ("BADM 1 1", "BADM 0 1", "bad admission"),
    ("BDONE 1 3 cancel", "BDONE 1 3 length", "missed cancellation"),
    ("BDONE 1 3 cancel", "BDONE 1 2 cancel", "count mismatch"),
    ("BDONE 1 3 cancel 7 drafts=1:0", "BDONE 1 3 cancel 7 drafts=1:0\nBT 1 13", "orphan"),
    ("drafts=2:1", "drafts=0:0", "draft activity"),
    ("BDONE 0 4 length", "BDONE 0 4 stop", "truncated"),
])
def test_slot_contract(old, new, match):
    engine = Transcript(CANCEL.replace(old, new, 1).splitlines())
    with pytest.raises(slots.kv.Invalid, match=match):
        slots.wave(engine, JOBS, ANSWERS, True, True)
