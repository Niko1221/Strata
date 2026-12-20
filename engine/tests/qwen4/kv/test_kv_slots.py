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


@pytest.mark.parametrize("counts", ["0 0 0 0 0 0 3", "2 0 0 0 0 0 1"])
def test_repeat_prompt(counts):
    lines = ["T 10", f"DONE 1 3 10 2 length 0 0 {counts}", "BADM 0 1", "T 20",
             "DONE 1 2 10 2 length 0 0 0 0 0 0 0 0 2", "BADM 1 1",
             "BT 1 21", "BDONE 1 2 length 5", "BT 0 11", "BDONE 0 2 length 6"]
    jobs = [("1,2,3", 2), ("4,5", 2), JOBS[2]]
    rows = slots.wave(Transcript(lines), jobs, ANSWERS, False, False, repeat=True)
    assert [(r["slot"], r["reused"], r["fresh"]) for r in rows] == [
        (1, 0, 2), (0, int(counts.split()[0]), int(counts.split()[-1]))]


@pytest.mark.parametrize("counts", ["", "1 0 0 0 0 0 3", "-1 0 0 0 0 0 4"])
def test_repeat_rejects_bad_accounting(counts):
    engine = Transcript(["T 10", f"DONE 1 3 10 2 length 0 0 {counts}"])
    with pytest.raises(slots.kv.Invalid, match="repeat prompt accounting"):
        slots.wave(engine, JOBS, ANSWERS, False, False, repeat=True)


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


def rejection(monkeypatch, lines, errors, route="piped", before=False):
    from queue import Queue

    def init(self, exe, argv, env, timeout):
        self.lines = Queue()
        self.timeout = timeout
        self.begin()
        self.logs = []
        self.p = SimpleNamespace(stdout=lines, stderr=errors)
        self.switches = env
        self.drain(self.p.stdout)
        self.drain(self.p.stderr)

    monkeypatch.setattr(slots.kv.Engine, "__init__", init)
    case = SimpleNamespace(groups=2 if route == "piped" else 1,
                           inject="before-queue" if before else "rollback", exe=None, timeout=5)
    return slots.RejectionProbe(case, [], {})


@pytest.mark.parametrize("route", ["serial", "piped"])
@pytest.mark.parametrize("before", [False, True])
def test_injected_rollback(monkeypatch, route, before):
    marker = f"strata verify: injected stage 1 rejection; rolled back 2 {route} rows on 2 stages"
    if before:
        marker += " (before queue)"
    output = CANCEL.replace("BT 0 21", f"KV_REJECT {route} 2\nBT 0 21")
    engine = rejection(monkeypatch, output.splitlines(), [marker + "\n"], route, before)
    assert engine.switches["STRATA_KV_BENCH"] == engine.switches["STRATA_KV_FAIL_STAGE"] == "1"
    assert engine.switches.get("STRATA_KV_FAIL_BEFORE_QUEUE") == ("1" if before else None)
    engine.send = lambda cmd: None
    slots.wave(engine, JOBS, ANSWERS, True, True)
    assert engine.verify() == dict(stage=1, route=route, rows=2, before_queue=before)


@pytest.mark.parametrize("lines", [
    ["BT 0 21", "KV_REJECT piped 2"],
    ["BT 0 21"],
    ["KV_REJECT serial 2", "BT 0 21"],
    ["KV_REJECT piped 0", "BT 0 21"],
    ["KV_REJECT piped 2", "KV_REJECT piped 2", "BT 0 21"],
])
def test_reject_early_or_invalid_ack(monkeypatch, lines):
    with pytest.raises(slots.kv.Invalid, match="before injected rollback|unexpected rejection"):
        rejection(monkeypatch, lines, []).read()


ROLLBACK = "strata verify: injected stage 1 rejection; rolled back 2 piped rows on 2 stages"


@pytest.mark.parametrize("errors", [
    [], [ROLLBACK, ROLLBACK], [ROLLBACK.replace("stage 1", "stage 0")],
    [ROLLBACK + " (before queue)"], [ROLLBACK.replace("2 piped", "3 piped")],
    [ROLLBACK.replace("piped", "serial")], [ROLLBACK.replace("2 stages", "1 stages")],
])
def test_reject_missing_or_inconsistent_stderr(monkeypatch, errors):
    engine = rejection(monkeypatch, ["KV_REJECT piped 2", "BT 0 21"], errors)
    engine.read()
    with pytest.raises(slots.kv.Invalid, match="missing or inconsistent"):
        engine.verify()
