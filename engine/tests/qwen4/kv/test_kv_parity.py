"""Offline protocol and statistics checks. No GPU or model required."""
import json
import sys
import time
from copy import deepcopy

import pytest

import kv_parity as bench


def case(*args):
    c = bench.parse_args([sys.executable, "profile.json", "out", "--prompt", "512",
                          "--decode", "3", "--rounds", "40", *args])
    if c.prefill is None:
        c.prefill = 256
    return c


def profile():
    return dict(args=["--pack", "demo/pack", "--native", "demo/native", "--native-dense-gguf", "demo/trunk",
                      "--ple-gguf", "demo/ple", "--expert-profile", "demo/experts", "--kv", "int8",
                      "--spec", "2", "--kv-resident", "196608", "--batch-mtp", "--batch-groups", "2",
                      "--prefill", "256", "--max-context", "524288", "--vision"],
                user_args=["--kv-resident", "196608"], qwen4_mtp="demo/mtp")


def test_profile_and_pair():
    cmd, env, public = bench.command(profile(), case(), "int8")
    assert cmd[0] == "--serve"
    assert cmd.count("--kv-resident") == cmd.count("--spec") == 1
    assert public["--layer-split"] == "22" and public["--batch"] == "4"
    assert public["--pack"] == "pack" and public["--mtp"] == "mtp"
    assert public["--native"] == "native" and "demo/" not in str(public)
    assert env["STRATA_PIPED_MTP"] == "1" and env["STRATA_BATCH_MTP"] == "0"
    single = case("--gpus", "1", "--split", "none", "--groups", "1", "--slots", "1",
                  "--no-mtp", "--resident", "0", "--tail", "0")
    cmd, env, public = bench.command(profile(), single, "kvarn6/kvarn4")
    assert not {"--batch", "--kv", "--layer-split", "--mtp", "--spec-min-p", "--batch-mtp"}.intersection(cmd)
    assert cmd.count("--spec") == 1 and public["--spec"] == "2"
    assert (public["--k"], public["--v"], public["--kv-tail"]) == ("kvarn6", "kvarn4", "0")
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    with pytest.raises(bench.Invalid):
        bench.command(dict(profile(), user_args=["--batch", "1"]), single, "int8")


def test_no_downgrades():
    c = case()
    info = bench.fields(("context=524288 kv=kvarn4 kv_extended=kvarn4 T=128 kv_resident=196608 "
                         "prefill_stages=2 prefill_cap=256 batch_slots=4 batch_groups=2 spec=2").split())
    logs = ("CUDA1 holds its weights, session [22, 40)\n--batch-mtp: 4 slot drafters on CUDA1\n"
            "STRATA_PIPED_MTP: 2 pipelined groups of 2 slots draft up to 1 MTP proposal per slot each window")
    bench.check_info(c, "kvarn4", info, logs)
    bench.check_info(c, "kvarn4", dict(info, spec="4", mtp_max="2", lookup="3"), logs)
    with pytest.raises(bench.Invalid, match="MTP window"):
        bench.check_info(c, "kvarn4", dict(info, spec="4", mtp_max="3", lookup="3"), logs)
    for key in info:
        with pytest.raises(bench.Invalid):
            bench.check_info(c, "kvarn4", {**info, key: "0"}, logs)
    with pytest.raises(bench.Invalid):
        bench.check_info(c, "kvarn4", info, logs.replace("22", "19"))
    with pytest.raises(bench.Invalid, match="piped MTP"):
        bench.check_info(c, "kvarn4", info, logs.replace("1 MTP proposal", "2 MTP proposals"))


@pytest.mark.parametrize("kv", ["int8", "q4_0", "k8v4", "fp8", "fp16", "kvarn4",
                                "kvarn6/kvarn4", "kvarn4/kvarn6"])
@pytest.mark.parametrize("topology", [(), ("--slots", "1", "--groups", "1", "--split", "none", "--gpus", "0")])
def test_drafts_off(kv, topology):
    c = case("--no-mtp", *topology)
    cmd, env, public = bench.command(profile(), c, kv)
    for key, value in (("--spec", "2"), ("--suffix-draft", "0"), ("--lookup-max-t", "0")):
        assert cmd.count(key) == 1 and cmd[cmd.index(key) + 1] == public[key] == value
    assert not {"--mtp", "--batch-mtp", "--spec-min-p"}.intersection(cmd)
    assert env["STRATA_BATCH_MTP"] == env["STRATA_PIPED_MTP"] == "0"
    info = dict(context="524288", kv=kv, kv_resident="196608", prefill_stages=str(len(c.gpus)),
                prefill_cap="256", spec="2", mtp_max="0", lookup="0")
    logs = ""
    if c.slots > 1:
        info.update(batch_slots="4", batch_groups="2")
        logs = "CUDA1 holds its weights, session [22, 40)"
    if kv.startswith("kvarn"):
        info.update(kv_extended=kv, T="128")
    bench.check_info(c, kv, info, logs)
    for key in ("spec", "mtp_max", "lookup"):
        with pytest.raises(bench.Invalid, match=key):
            bench.check_info(c, kv, {**info, key: "3"}, logs)
        with pytest.raises(bench.Invalid, match=key):
            bench.check_info(c, kv, {k: v for k, v in info.items() if k != key}, logs)
    with pytest.raises(bench.Invalid, match="unexpected MTP"):
        bench.check_info(c, kv, info, logs + "strata mtp: draft layer loaded")
    on, _, _ = bench.command(profile(), case(*topology), kv)
    assert on.count("--spec") == on.count("--mtp") == 1
    assert not {"--lookup-max-t", "--suffix-draft"}.intersection(on)


@pytest.mark.parametrize("prompt", ["200000", "196608", "196607", "196605"])
def test_misses_must_be_measured_after_warmup(prompt):
    c = case("--prompt", prompt)
    before = {(i, j): dict(reads=100, misses=10, bytes=20480, overflow=0, fallback=0,
                           evictions=0, resident=196608, kv="int8", layers=5)
              for i in range(2) for j in range(-1, 4)}
    after = {owner: dict(row, reads=200, misses=11, bytes=24576) for owner, row in before.items()}
    delta = bench.check_stats(c, "int8", before, after)
    assert len(delta) == 10 and delta[0]["bytes"] == 4096
    after[1, 3]["misses"] = 10
    with pytest.raises(bench.Invalid, match="RAM refill on stage 1 slot 3"):
        bench.check_stats(c, "int8", before, after)
    for slot in range(4):
        after[1, slot]["misses"] = 10
    with pytest.raises(bench.Invalid, match="RAM refill on stage 1 slot 0"):
        bench.check_stats(c, "int8", before, after)
    for slot in range(-1, 4):
        for snap in (before, after):
            snap[1, slot].update(layers=0, resident=0, reads=0, misses=0, bytes=0)
    assert bench.check_stats(c, "int8", before, after)[-1]["layers"] == 0
    after[1, 0]["layers"] = 1
    with pytest.raises(bench.Invalid, match="ownership"):
        bench.check_stats(c, "int8", before, after)
    del after[1, 0]
    with pytest.raises(bench.Invalid, match="owner"):
        bench.check_stats(c, "int8", before, after)


def activity_samples():
    before = {}
    after = {}
    for stage in range(2):
        for slot in range(-1, 4):
            row = dict.fromkeys((*bench.COUNTERS, *bench.BACKING_GAUGES), "0")
            row.update(kv="int8", layers="5", resident="196608", target_cells="196608",
                       target_streamed="5", target_allocated="3", target_registered="2",
                       target_fallback="1", draft_mode="-1")
            if stage == 1:
                row.update(draft_cells="32768", draft_mode="2", draft_allocated="1")
            if slot == -1:
                row.update(dict.fromkeys(bench.PREFILL_COUNTERS, "10"))
            before[stage, slot] = row
            timed = after[stage, slot] = dict(row, reads="11")
            if slot == -1:
                timed.update(dict.fromkeys(bench.PREFILL_COUNTERS, str(12 + stage)))
    return before, after


def test_stage_prefill_deltas_and_owner_gauges():
    rows = bench.check_stats(case(), "int8", *activity_samples())
    assert len(bench.PREFILL_COUNTERS) == 20
    for key in bench.PREFILL_COUNTERS:
        assert [row[key] for row in rows if key in row] == [2, 3]
    for row in rows:
        assert (row["target_allocated"], row["target_registered"], row["target_fallback"]) == (3, 2, 1)
        assert row["draft_mode"] == (2 if row["stage"] else -1)
        assert row["draft_cells"] == (32768 if row["stage"] else 0)


@pytest.mark.parametrize("owner,key,value,both", [
    ((1, -1), "pf_hand_host", None, True),
    ((1, -1), "pf_rows", None, False),
    ((0, 2), "pf_chunks", "0", True),
    ((1, -1), "pf_ring_copies", "9", False),
    ((0, -1), "pf_dma_writes", "-1", True),
    ((0, 3), "target_registered", None, True),
    ((1, 1), "draft_mode", None, False),
    ((1, 2), "draft_cells", "8192", False),
    ((0, 0), "target_allocated", "-1", True),
    ((1, 3), "draft_retry", "2", True),
    ((0, 0), "draft_allocated", "1", True),
    ((0, 0), "draft_registered", "1", True),
    ((0, 0), "draft_retry", "1", True),
    ((0, 0), "draft_cells", "4096", True),
    ((1, 1), "target_fallback", "6", True),
])
def test_invalid_activity(owner, key, value, both):
    before, after = activity_samples()
    for snap in ((before, after) if both else (after,)):
        if value is None:
            del snap[owner][key]
        else:
            snap[owner][key] = value
    with pytest.raises(bench.Invalid):
        bench.check_stats(case(), "int8", before, after)


def test_old_transfer_counters_and_mapped_reads():
    # Real split KVarN4 capture, 6144-token prompt, 4096-cell window.
    line = ("KV_BENCH stage=0 slot=-1 reads=157753 misses=13775 bytes=29655040 "
            "evictions=8655 overflow=0 fallback=0 kv=kvarn4 resident=4096 layers=5 "
            "staged_bytes=189593600 affine_bytes=1443840")
    after = bench.fields(line.split()[1:])
    before = {key: "0" for key in after}
    old = bench.counter_delta(before, after)
    assert old["bytes"] == 29655040 and old["affine_bytes"] == 1443840
    assert old["staged_bytes"] == 189593600
    assert old["direct_bytes"] is old["provisional_bytes"] is None
    assert old["writeback_bytes"] is old["kernel_writeback_bytes"] is old["prefetches"] is None

    # Synthetic mapped reads, including a nonzero snapshot before the timed call.
    before.update(bytes=1000, affine_bytes=300, staged_bytes=100,
                  direct_bytes=4000, provisional_bytes=3000, fallback=2,
                  writeback_bytes=71680, kernel_writeback_bytes=143360, prefetches=10)
    after.update(direct_bytes=9200, provisional_bytes=5400, fallback=5,
                 writeback_bytes=215040, kernel_writeback_bytes=215040, prefetches=14)
    delta = bench.counter_delta(before, after)
    assert delta["bytes"] == 29654040 and delta["affine_bytes"] == 1443540
    assert delta["staged_bytes"] == 189593500
    assert delta["direct_bytes"] == 5200 and delta["provisional_bytes"] == 2400
    assert delta["fallback"] == 3
    assert delta["writeback_bytes"] == 143360 and delta["kernel_writeback_bytes"] == 71680
    assert delta["prefetches"] == 4


@pytest.mark.parametrize("edit", [
    {"direct_bytes": 9}, {"provisional_bytes": 11}, {"staged_bytes": 1},
    {"bytes": 29}, {"affine_bytes": 20}, {"overflow": 1},
    {"writeback_bytes": 2}, {"kernel_writeback_bytes": 2}, {"prefetches": 2},
])
def test_invalid_transfer_counters(edit):
    before = dict.fromkeys((*bench.COUNTERS, *bench.TRANSFER_COUNTERS), 0)
    before.update(direct_bytes=10, provisional_bytes=2, staged_bytes=12, bytes=30, affine_bytes=1,
                  writeback_bytes=3, kernel_writeback_bytes=3, prefetches=3)
    after = dict(before, direct_bytes=18, provisional_bytes=3, staged_bytes=17, bytes=40, affine_bytes=4)
    with pytest.raises(bench.Invalid):
        bench.counter_delta(before, {**after, **edit})
    del before["direct_bytes"]
    with pytest.raises(bench.Invalid, match="schema"):
        bench.counter_delta(before, after)


class Stream:
    def __init__(self, lines):
        self.lines = iter(lines)
        self.commands = []

    def send(self, text):
        self.commands.append(text)

    def begin(self):
        self.deadline = time.monotonic() + 5

    def remaining(self):
        return self.deadline - time.monotonic()

    def read(self):
        return time.monotonic(), next(self.lines).split()


DONE = "DONE 1 512 772.6 14.0 length 0 0 0 0 0 0 0 0.0 512 0 chunk=256 experts_streamed=0"
REPLY = ["T 1", DONE, "BADM 0 1", "BT 0 2", "T 8", DONE, "BADM 1 1",
         "BT 1 5", "BT 1 9", "BDONE 1 3 length 20 drafts=2:1", "BT 0 6",
         "BDONE 0 3 length 25 drafts=2:0"]


def test_no_hidden_drafts_on_admission_or_completion():
    c = case("--no-mtp", "--slots", "2")
    clean = [line.split(" drafts=")[0] for line in REPLY]
    rows = []
    bench.requests(Stream(clean), c, ["1", "2"], 3, rows)
    bench.validate_rows(c, rows)
    with pytest.raises(bench.Invalid, match="batch drafts"):
        bench.requests(Stream(REPLY), c, ["1", "2"], 3, [])
    clean[1] = DONE.replace("length 0 0", "length 0 1")
    with pytest.raises(bench.Invalid, match="admission drafts"):
        bench.requests(Stream(clean), c, ["1", "2"], 3, [])


def test_extended_info_allocation(monkeypatch):
    c = case("--legacy", "--no-mtp", "--slots", "1", "--groups", "1", "--split", "none", "--gpus", "0")
    info = dict(context="524288", kv="kvarn4", kv_extended="kvarn4", T="128", kv_resident="196608",
                prefill_stages="1", prefill_cap="256", spec="2", mtp_max="0", lookup="0",
                kv_mapped_bytes="987654", kv_reserved_bytes="1234567", ring_cap="256", other="private")
    engine = Stream(["T 1", "T 2", "T 3", DONE.replace("DONE 1", "DONE 3")])
    engine.ready = lambda: info
    engine.close = lambda ok: None
    engine.logs = []
    monkeypatch.setattr(bench, "Engine", lambda *a: engine)
    record = dict(kv="kvarn4")
    bench.run(c, profile(), record, ["1,2"], None)
    assert record["info"]["kv_mapped_bytes"] == "987654"
    assert record["info"]["kv_reserved_bytes"] == "1234567"
    assert "other" not in record["info"]


@pytest.mark.parametrize("arrival", ["simultaneous", "staggered"])
def test_overlapping_admissions(arrival):
    c = case("--slots", "2", "--arrival", arrival, "--stagger", ".001")
    engine, rows = Stream(REPLY), []
    bench.requests(engine, c, ["1,2", "5,6"], 3, rows)
    bench.validate_rows(c, rows)
    assert engine.commands == ["BGEN 0 3 slot_read=1 1,2", "BGEN 1 3 slot_read=1 5,6"]
    assert rows[1]["accepted"] == 1 and rows[0]["accepted"] == 0
    assert rows[0]["decode_ms"] == 39 and rows[1]["decode_ms"] == 34
    assert rows[1]["end"] < rows[0]["end"]


def test_serial_and_false_overlap():
    engine = Stream(REPLY[:4] + REPLY[-2:] + REPLY[4:10])
    c = case("--slots", "2")
    with pytest.raises(bench.Invalid, match="active together"):
        bench.requests(engine, c, ["1", "2"], 3, [])
    c.arrival = "serial"
    rows = []
    bench.requests(Stream(REPLY[:4] + REPLY[-2:] + REPLY[4:10]), c, ["1", "2"], 3, rows)
    assert rows[0]["end"] <= rows[1]["dispatch"]


def test_slot_read_and_reuse():
    c = case("--slots", "2", "--mode", "reuse", "--suffix", "128")
    corpus = ["1", "2", "3"]
    warm = bench.prompts(c, corpus, 5, True)
    timed = bench.prompts(c, corpus, 5)
    assert warm[0] != warm[1]
    for t, w in zip(timed, warm):
        assert len(w.split(",")) == 386
        assert t.split(",")[:384] == w.split(",")[:384]
        assert t.split(",")[384] != w.split(",")[384]
    engine = Stream(REPLY)
    bench.requests(engine, c, warm, 3, [], pin=384)
    assert engine.commands[0] == f"BGEN 0 3 pin=384 {warm[0]}"
    lines = ["DONE 0 512 5.0 0.0 length 0 0 384 0 0 0 0 0.0 128 0", "BADM 0 1",
             "DONE 0 512 4.0 0.0 length 0 0 384 0 0 0 0 0.0 128 0", "BADM 1 1"]
    for j in (0, 1):
        lines += [f"BT {j} 4"] * 3 + [f"BDONE {j} 3 length 10 read=100 drafts=1:0"]
    rows = []
    bench.requests(Stream(lines), c, timed, 3, rows)
    bench.validate_rows(c, rows)
    assert rows[0]["prompt_ms"] == 105 and rows[0]["fresh"] == 128
    assert bench.metrics(rows)["slot0.prompt_tps"] == pytest.approx(128000/105)
    rows[1].update(reused=1, fresh=511)
    with pytest.raises(bench.Invalid, match="prefix reuse"):
        bench.validate_rows(c, rows)


def test_pipe_protocol_single_slot():
    script = """
import sys
print('INFO context=524288 kv=int8')
print('READY 524288 stop')
assert input() == 'KVSTATS'
print('KV_BENCH stage=0 slot=-1 reads=0')
print('KV_END')
assert input() == 'GEN 3 1,2'
for i in range(3):
    print('T', i)
print('DONE 3 512 10.5 5.5 length 2 2 0 0 0 0 0 0.0 512 0')
assert input() == 'QUIT'
"""
    e = bench.Engine(case().exe, ["-u", "-c", script], {}, 5)
    try:
        assert e.ready()["kv"] == "int8"
        assert e.stats()[0, -1]["reads"] == "0"
        c = case("--groups", "1", "--slots", "1")
        rows = []
        bench.requests(e, c, ["1,2"], 3, rows)
        bench.validate_rows(c, rows)
    finally:
        e.close(True)


@pytest.mark.parametrize("blocked_write", [True, False])
def test_deadline_includes_stalled_pipe_and_progress(blocked_write):
    script = """
import time
print('INFO context=524288 kv=int8')
print('READY 524288 stop')
for i in range(200):
    print('PP', i)
    time.sleep(.025)
"""
    e = bench.Engine(case().exe, ["-u", "-c", script], {}, 5)
    try:
        e.ready()
        e.timeout = .25
        c = case("--slots", "1", "--groups", "1")
        start = time.monotonic()
        with pytest.raises(bench.Invalid, match="deadline exceeded"):
            bench.requests(e, c, ["1," * (2000000 if blocked_write else 1) + "1"], 3, [])
    finally:
        e.close(False)
    assert time.monotonic() - start < 3
    assert e.p.poll() is not None


def test_solo_mtp_requires_non_lookup_drafts_for_timed_turn():
    logs = ("strata mtp: draft layer loaded (example)\n"
            "strata serve: prompt 12 tokens = 0 reused + 12 read, drafts accepted 2 of 2, 2 checkpoints\n"
            "strata serve: prompt 512 tokens = 0 reused + 512 read, drafts accepted 4 of 6, 2 checkpoints\n")
    row = dict(accepted=4, proposed=6)
    marker = "strata serve: suffix drafts: 3 windows, "
    with pytest.raises(bench.Invalid, match="unverified MTP"):
        bench.solo_drafts(row, logs + marker + "4 of 6 drafts accepted\n", True)
    with pytest.raises(bench.Invalid, match="ambiguous suffix count"):
        bench.solo_drafts(row, logs + marker, True)
    with pytest.raises(bench.Invalid, match="ambiguous MTP"):
        bench.solo_drafts(row, logs, False)
    with pytest.raises(bench.Invalid, match="no MTP layer"):
        bench.solo_drafts(row, logs.split("\n", 1)[1], True)
    bench.solo_drafts(row, logs + marker + "2 of 3 drafts accepted\n", True)
    assert (row["mtp_accepted"], row["mtp_proposed"]) == (2, 3)
    bench.solo_drafts(row, logs, True)
    assert (row["mtp_accepted"], row["mtp_proposed"]) == (4, 6)


def test_gate_checks_each_control_and_preserves_missing_rounds():
    c = case("--mode", "reuse", "--suffix", "128",
             "--slots", "1", "--groups", "1")
    row = dict(slot=0, prompt_ms=10, decode_ms=10, tokens=[1, 2, 3], fresh=128, reused=384,
               dispatch=0, end=4)
    records = {kv: [dict(status="measured", rows=[deepcopy(row)],
                         kv_delta=[dict.fromkeys(bench.TRANSFER_COUNTERS, 0) for _ in c.gpus])
                    for _ in range(c.rounds)]
               for kv in bench.formats_for(c)}
    for r in records["fp16"]:
        r["rows"][0]["decode_ms"] = 7
    report = bench.qualify(c, records)
    assert report["status"] == "pass"
    assert "fp16" not in report["comparisons"]
    assert report["reference"]["fp16"]["slot0.decode_tps.p50"]["ratio"] == pytest.approx(.7)
    last_stage = records["kvarn4"][-1]["kv_delta"][-1]
    for key in bench.TRANSFER_COUNTERS:
        last_stage[key] = None
        incomplete = bench.qualify(c, records)
        assert incomplete["status"] == "incomplete" and "missing KV transfer" in incomplete["error"]
        last_stage[key] = 0
    excluded = case("--exclude", "k8v4", "--exclude", "fp8", "--mode", "reuse", "--suffix", "128",
                    "--slots", "1", "--groups", "1")
    partial = {k: records[k] for k in bench.formats_for(excluded)}
    assert bench.qualify(excluded, partial)["status"] == "incomplete"
    for r in records["kvarn4"]:
        r["rows"][0].update(reused=1, fresh=511)
    assert bench.qualify(c, records)["status"] == "incomplete"
    for r in records["kvarn4"]:
        r["rows"][0].update(reused=384, fresh=128)
    for r in records["q4_0"]:
        r["rows"][0]["decode_ms"] = 8
    result = bench.qualify(c, records)
    assert result["status"] == "fail"
    assert result["comparisons"]["q4_0"]["slot0.decode_tps.p50"]["ratio"] == pytest.approx(.8)
    records["int8"].pop()
    assert bench.qualify(c, records)["status"] == "incomplete"


def test_sparse_and_truncated():
    c = case("--rounds", "1", "--prompt", "524032", "--slots", "1", "--groups", "1")
    records = {kv: [dict(status="measured")] for kv in bench.formats_for(c)}
    assert bench.qualify(c, records)["status"] == "smoke"
    del records["int8"]
    assert bench.qualify(c, records)["status"] == "incomplete"
    with pytest.raises(bench.Invalid, match="truncated"):
        bench.validate_rows(c, [dict(prompt=524032, fresh=524032, tokens=[1, 2])])
    with pytest.raises(bench.Invalid, match="prompt size"):
        bench.validate_rows(c, [dict(prompt=524031, fresh=524031, tokens=[1, 2, 3])])


@pytest.mark.parametrize("window,context,expected", [
    (0, 32768, 0), (1, 32768, 4096), (4097, 32768, 4100), (4097, 4100, 0),
    (4097, 4101, 4100), (1024, 4096, 0), (32768, 32768, 0)])
def test_effective_pages(window, context, expected):
    c = case("--resident", str(window), "--context", str(context))
    assert bench.effective_window(c) == expected


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    """Simulate two rounds of six formats without running a driver or engine."""
    c = case("--rounds", "2")
    c.exe = tmp_path / "engine"
    c.exe.write_bytes(b"build")
    for path in ("pack", "native", "trunk", "ple", "experts", "mtp"):
        (tmp_path / "demo").mkdir(exist_ok=True)
        (tmp_path / "demo" / path).write_bytes(b"fixture")
    c.output = tmp_path / "original.jsonl"
    c.profile = tmp_path / "profile.json"
    c.profile.write_text(json.dumps(profile()), encoding="utf8")
    runlist = []
    clock = [bench.datetime(2026, 12, 15, 12, tzinfo=bench.timezone.utc)]

    def fake_run(c, p, record, timed, prime):
        kv = record["kv"]
        runlist.append((record["round"], kv))
        clock[0] += bench.timedelta(seconds=10)
        _, switches, args = bench.command(p, c, kv)
        rows = [dict(slot=i, dispatch=0, tokens=[.5, 1, 2], end=3, admit=.6, finish="length",
                     prompt=c.prompt, fresh=c.prompt, reused=0, proposed=2, accepted=1,
                     prompt_ms=300, decode_ms=200) for i in range(c.slots)]
        record.update(args=args, switches=switches, rows=rows, status="measured")

    monkeypatch.setattr(bench, "parse_args", lambda: c)
    monkeypatch.setattr(bench, "run", fake_run)
    monkeypatch.setattr(bench, "utc", lambda: clock[0])
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: "GPU-private")
    return c, runlist, clock


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def checkpoint(c, lines):
    c.resume = c.output.with_name("prior.jsonl")
    c.resume.write_text("".join(json.dumps(row) + "\n" for row in lines), encoding="utf8")
    c.output = c.output.with_name("next.jsonl")


def test_restart_partial_round(campaign):
    c, runs, clock = campaign
    assert bench.main() == 0
    lines = read(c.output)
    assert "GPU-private" not in str(lines)
    assert lines[-1]["status"] == "smoke"
    checkpoint(c, lines[:9])  # full round and two arms of the next
    prior = c.resume.read_bytes()
    runs.clear()
    clock[0] += bench.timedelta(days=1)
    assert bench.main() == 0
    resumed = read(c.output)
    assert c.resume.read_bytes() == prior
    assert runs == [(1, kv) for kv in reversed(bench.formats_for(c))]
    assert resumed[0]["campaign"] == lines[0]["campaign"]
    assert resumed[0]["history"][0]["restarted_arms"] == 2
    assert [r["day"] for r in resumed[1:-1]] == ["2026-12-15"] * 6 + ["2026-12-16"] * 6
    assert resumed[-1]["status"] == "smoke"
    with pytest.raises(FileExistsError):
        bench.main()


@pytest.mark.parametrize("change", ["rounds", "build", "gpu", "profile", "settings", "control", "native",
                                   "removed", "duplicate", "timing", "other", "completed"])
def test_resume_rejects_mismatches(campaign, change, monkeypatch):
    c, runs, _ = campaign
    assert bench.main() == 0
    lines = read(c.output)
    if change != "completed":
        lines.pop()
    if change == "rounds":
        c.rounds = 40
    if change == "build":
        c.exe.write_bytes(b"other")
    if change == "gpu":
        monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: "other")
    if change == "profile":
        c.profile.write_text(c.profile.read_text() + "\n")
    if change == "native":
        (c.exe.parent / "demo" / "native").write_bytes(b"changed model")
    if change == "settings":
        c.stagger = .2
    if change == "control":
        c.exclude = ["fp16"]
    if change == "removed":
        del lines[3]
    if change == "duplicate":
        lines.insert(3, lines[2])
    if change == "timing":
        lines[2]["rows"][0]["tokens"][1] = 1.1
    if change == "other":
        c.output = c.output.with_name("other.jsonl")
        assert bench.main() == 0
        lines[-1] = read(c.output)[-2]
    checkpoint(c, lines)
    runs.clear()
    with pytest.raises(bench.Invalid):
        bench.main()
    assert not c.output.exists() and not runs


def test_day_boundary(campaign):
    c, runs, clock = campaign
    clock[0] = clock[0].replace(hour=23, minute=58)
    assert bench.main() == 2  # 60s left, budget 72s
    assert len(runs) == 6
    assert read(c.output)[-1]["reason"] == "day_boundary"
    c.resume = c.output
    c.output = c.output.with_name("next.jsonl")
    clock[0] += bench.timedelta(minutes=1)
    assert bench.main() == 0
    assert len(runs) == 12


def test_resume_checks_round_independently_of_checksum(campaign):
    c, runs, _ = campaign
    assert bench.main() == 0
    header, first, second = read(c.output)[:3]
    second.pop("checksum")
    second["round"] = 1
    second["checksum"] = bench.digest([first["checksum"], second])
    checkpoint(c, [header, first, second])
    runs.clear()
    with pytest.raises(bench.Invalid, match="format order or round"):
        bench.main()
    assert not runs
    c.resume.write_bytes(b"{")
    with pytest.raises(bench.Invalid, match="malformed"):
        bench.main()
    assert not c.output.exists()


def test_reject_crossing_midnight_and_failed_prefix(campaign):
    c, runs, clock = campaign
    clock[0] = clock[0].replace(hour=23, minute=59, second=45)
    c.round_seconds = 60
    assert bench.main() == 2
    assert not runs
    c.round_seconds = 0
    c.output = c.output.with_name("crossed.jsonl")
    assert bench.main() == 1
    lines = read(c.output)
    assert lines[-2]["status"] == "error" and "mixed-day" in lines[-2]["error"]
    checkpoint(c, lines[:-1])
    with pytest.raises(bench.Invalid, match="failed"):
        bench.main()


@pytest.mark.parametrize("key", sorted(bench.MODEL_PATHS))
def test_model_path_validation(campaign, key):
    c, _, _ = campaign
    p = profile()

    def set_path(value):
        if key == "--mtp":
            p["qwen4_mtp"] = value
        else:
            p["args"][p["args"].index(key) + 1] = value

    for value in (None, "", "--flag", "bad\npath"):
        set_path(value)
        with pytest.raises(bench.Invalid):
            bench.command(p, c, "int8")
    set_path("missing")
    with pytest.raises(bench.Invalid, match="missing or invalid"):
        bench.identity(c, p)


def exact_set(c):
    c.mode = "warm"
    c.prompt_set = c.exe.parent / "workshop.json"
    data = dict(timed=[[i, *([190007] * (c.prompt - 1))] for i in range(c.slots)],
                warmup=[[i, 5, 6, 7] for i in range(c.slots)], warmup_decode=2)
    c.prompt_set.write_text(json.dumps(data), encoding="utf8")
    return data


def test_exact_prompts_round_trip(campaign, monkeypatch):
    c, _, _ = campaign
    data = exact_set(c)
    c.arrival = "staggered"
    simulated = bench.run

    def verify(c, p, record, timed, prime):
        for role, prompts in (("timed", timed), ("warmup", prime)):
            assert [list(map(int, s.split(","))) for s in prompts] == data[role]
        assert c.warmup_decode == 2 and c.warmup_prompt == 4
        simulated(c, p, record, timed, prime)
        record["warmup"] = [dict(r, tokens=[.5, 1], prompt=4, fresh=4) for r in record["rows"]]

    monkeypatch.setattr(bench, "run", verify)
    assert bench.main() == 0
    result = read(c.output)
    assert result[-1]["status"] == "smoke"
    assert result[0]["case"]["warmup_decode"] == 2
    assert "190007" not in str(result[0]["case"])
    checkpoint(c, result[:-1])
    data["timed"][0][1] += 1
    c.prompt_set.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(bench.Invalid, match="changed campaign"):
        bench.main()


def test_reject_invalid_prompt_sets(campaign):
    c, _, _ = campaign
    for edit in ("duplicates", "unequal", "length", "wrong_slots", "not_id", "overflow"):
        data = exact_set(c)
        if edit == "duplicates":
            data["timed"][0] = data["timed"][1]
        elif edit == "unequal":
            data["warmup"][1].append(42)
        elif edit == "length":
            data["timed"] = [row[:-1] for row in data["timed"]]
        elif edit == "wrong_slots":
            data["warmup"].pop()
        elif edit == "not_id":
            data["timed"][0][1] = False
        else:
            data["warmup_decode"] = c.context
        c.prompt_set.write_text(json.dumps(data), encoding="utf8")
        with pytest.raises(bench.Invalid):
            bench.load_prompt_set(c)


def test_typed_admission_counters():
    rows = []
    messages = list(REPLY)
    messages[1] = ("DONE 1 512 772.6 14.0 length 0 0 0 10 22 3 4 1.5 512 7 "
                   "chunk=256 experts_streamed=9")
    bench.requests(Stream(messages), case("--slots", "2"), ["1", "2"], 3, rows)
    assert dict(expert_hits=10, expert_lookups=22, expert_ram_reads=3, expert_file_reads=4,
                expert_file_mb=1.5, expert_offload=7, chunk=256, experts_streamed=9).items() <= rows[0].items()
    assert rows[1]["expert_hits"] == rows[1]["experts_streamed"] == 0


def test_contention_is_explicit_and_shared():
    selected = ["--resident-experts", "--prefill-pipe", "1", "--switch", "STRATA_SPLIT_RING=128",
                "--switch", "STRATA_KV_HOST_DMA=0", "--switch", "STRATA_KV_HOST_REGISTER=1",
                "--switch", "STRATA_KV_PREFETCH=1", "--ple-io", "ram", "--expert-cache", "256"]
    c = case(*selected)
    preset = profile()
    preset["args"].extend(["--resident-experts", "--prefill-pipe", "1", "--ple-io", "direct",
                           "--mmap-experts", "--expert-cache", "auto"])
    original = deepcopy(preset)
    with pytest.raises(bench.Invalid):
        bench.command(preset, case(), "int8")
    for fmt in bench.formats_for(c):
        cmd, env, public = bench.command(preset, c, fmt)
        assert cmd.count("--resident-experts") == cmd.count("--prefill-pipe") == 1
        assert public["--ple-io"] == "ram" and public["--expert-cache"] == "256"
        assert all(env[k] == v for k, v in c.contention.items() if k.startswith("STRATA_"))
    assert preset == original
    with pytest.raises(bench.Invalid, match="conflicting"):
        bench.command(preset, case("--resident-experts", "--prefill-pipe", "0"), "kvarn4")


@pytest.mark.parametrize("args", [
    ("--switch", "STRATA_KV_MAIN_OFF=0"), ("--switch", "STRATA_KV_RING_OFF=0"),
    ("--switch", "STRATA_KV_HOST_DMA=1", "--switch", "STRATA_KV_HOST_DMA=0"),
    ("--switch", "STRATA_OTHER=1"), ("--switch", "STRATA_KV_PREFETCH=yes"),
    ("--switch", "STRATA_KV_HOST_DMA=0", "--resident", "0"),
    ("--switch", "STRATA_KV_MAIN_OFF=1", "--switch", "STRATA_KV_PREFETCH=1"),
    ("--switch", "STRATA_KV_RING_OFF=1", "--no-mtp"), ("--expert-cache", "-1"),
    ("--peer-device", "1"), ("--expert-cache-device1", "auto"),
    ("--split", "none", "--groups", "1", "--peer-device", "1", "--expert-cache-device1", "auto"),
    ("--split", "none", "--groups", "1", "--peer-device", "1", "--switch", "STRATA_SPLIT_RING=96"),
    ("--switch", "STRATA_HANDOFF_PIPE=17"), ("--switch", "STRATA_PEER_NO_P2P=1"),
    ("--switch", "STRATA_PREFILL_RING=96", "--switch", "STRATA_SPLIT_RING=96"),
    ("--expert-cache-device2", "auto", "--gpus", "0", "1", "2"),
])
def test_reject_unmatched_controls(args):
    with pytest.raises(SystemExit):
        case(*args)


@pytest.mark.parametrize("flag,value,log", [
    ("--peer-device", "1", "strata generate: peer GPU 1: 250 experts, 1.2 GiB"),
    ("--expert-cache-device1", "auto", "strata generate: CUDA1: 250 additional experts, 1.2 GiB")])
def test_non_stage_gpu(flag, value, log):
    c = case("--split", "none", "--groups", "1", flag, value)
    p = profile()
    p["args"] += [flag, value]
    cmd, env, _ = bench.command(p, c, "int8")
    assert cmd.count(flag) == 1 and env["CUDA_VISIBLE_DEVICES"] == "0,1"
    info = dict(context="524288", kv="int8", kv_resident="196608", prefill_stages="1",
                prefill_cap="256", spec="2", batch_slots="4", batch_groups="1")
    bench.check_info(c, "int8", info, "--batch-mtp: 4 slot drafters on CUDA0")
    record = dict(info=info, kv="int8", rows=[{}])
    bench.observe_contention(c, record, log)
    assert 250 in record["effective"].values()
    assert record["unverified"] == [flag]
    bench.observe_contention(c, record, log.replace("250", "0"))
    assert record["effective"] == {}
    assert record["unverified"] == [flag]
    with pytest.raises(bench.Invalid, match="prefill_stages"):
        bench.check_info(c, "int8", dict(info, prefill_stages="2"), log)


def test_split_helpers_and_isolation_controls():
    helper = ("--gpus", "2", "0", "1", "--expert-cache-device1", "auto")
    for groups in ("1", "2"):
        with pytest.raises(SystemExit):
            case(*helper, "--groups", groups)
        assert not case(*helper, "--groups", groups, "--no-mtp").mtp
    c = case(*helper, "--slots", "1", "--groups", "1", "--switch", "STRATA_KV_MAIN_OFF=1")
    assert bench.stages(c) == 2 and bench.effective_window(c) == 0
    record = dict(info={"kv_resident": "0"}, rows=[{}], kv="int8")
    bench.observe_contention(c, record, "CUDA2: 600 additional experts,")
    assert record["effective"]["--expert-cache-device1_slots"] == 600
    assert record["unverified"] == ["--expert-cache-device1", "STRATA_KV_MAIN_OFF"]
    ring = case("--switch", "STRATA_KV_RING_OFF=1")
    assert bench.effective_window(ring) == ring.resident
    bench.observe_contention(ring, record, "")
    assert record["unverified"] == ["STRATA_KV_RING_OFF"]


def test_contention_pending_native_proof():
    c = case("--prompt", "6144", "--prefill", "4096", "--prefill-pipe", "1")
    cmd, _, public = bench.command(profile(), c, "kvarn4")
    assert cmd.count("--prefill") == 1 and public["--prefill"] == "4096"
    with pytest.raises(SystemExit):
        case("--prefill", "0")
    record = dict(status="measured", effective=c.contention, unverified=[])
    records = {fmt: [record] * 40 for fmt in bench.formats_for(c)}
    result = bench.qualify(c, records)
    assert result["status"] == "incomplete" and "unverified" in result["error"]
    c.rounds = 1
    assert bench.qualify(c, {k: v[:1] for k, v in records.items()})["status"] == "smoke"


@pytest.mark.parametrize("name,mode,resident", [("STRATA_KV_MAIN_OFF", 2, "0"), ("STRATA_KV_RING_OFF", 0, "4096")])
def test_draft_modes_require_all_drafters_no_fallback(name, mode, resident):
    c = case("--switch", name + "=1", "--context", "65536", "--resident", "4096")
    record = dict(info=dict(kv_resident=resident), rows=[{}], kv="kvarn4")
    line = bench.diagnostic(f"strata mtp: target K/V kvarn4, draft K/V q4_0 (mode {mode})") + "\n"
    fallback = bench.diagnostic("strata mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM")
    bench.observe_contention(c, record, line * 5)
    assert record["unverified"] == []
    for logs in (line * 4, line * 5 + fallback):
        bench.observe_contention(c, record, logs)
        assert record["unverified"] == [name]
    c.context = 32768
    bench.observe_contention(c, record, line * 5)
    assert record["unverified"] == [name]


def test_contention_evidence_and_missing_gate():
    c = case("--switch", "STRATA_KV_PREFETCH=1", "--switch", "STRATA_KV_HOST_DMA=1",
             "--switch", "STRATA_KV_HOST_REGISTER=1", "--switch", "STRATA_PREFILL_STREAM_MIN=1",
             "--prefill-pipe", "1", "--ple-io", "ram", "--resident-experts")
    record = dict(info=dict(prefill_pipe="1", stream_all_min="1"), status="measured", kv="kvarn4",
                  rows=[dict(experts_streamed=10, expert_file_reads=0, expert_ram_reads=1)] * 4,
                  kv_delta=[dict(prefetches=1, writeback_bytes=256)])
    logs = ("strata generate: resident RAM mode: 2.00 GiB\nPLE table locked in RAM (--ple-io ram)\n"
            "strata: KV streaming: the host copy is pinned with cudaHostRegister")
    bench.observe_contention(c, record, logs)
    assert record["unverified"] == ["--prefill-pipe", "STRATA_KV_HOST_REGISTER", "STRATA_PREFILL_STREAM_MIN"]
    assert record["effective"]["host_register_seen"]
    assert record["effective"]["announced_stream_min"] == 1
    record["kv_delta"][0]["prefetches"] = 0
    bench.observe_contention(c, record, "resident mode does not fit")
    assert set(record["unverified"]) == {"STRATA_KV_HOST_REGISTER", "STRATA_KV_PREFETCH",
                                       "STRATA_PREFILL_STREAM_MIN",
                                       "--ple-io", "--resident-experts", "--prefill-pipe"}
    records = {fmt: [record] * 40 for fmt in bench.formats_for(c)}
    result = bench.qualify(c, records)
    assert result["status"] == "incomplete" and "unverified" in result["error"]
    assert bench.qualify(case("--rounds", "1", "--resident-experts"),
                         {k: v[:1] for k, v in records.items()})["status"] == "smoke"


PLAN = "strata prefill: 6144 tokens in 3072-token chunks over 2 stages (--prefill-pipe 1: today's chunk count, evened out)"


def test_pipe_requires_real_timed_chunks():
    c = case("--prompt", "6144", "--prefill", "4096", "--prefill-pipe", "1")
    cmd, _, public = bench.command(profile(), c, "kvarn4")
    assert cmd.count("--prefill") == 1 and public["--prefill"] == "4096"
    record = dict(info=dict(prefill_pipe="1", stream_all_min="2048"), kv="int8",
                  rows=[dict(chunk=3072, fresh=6144) for _ in range(4)])
    logs = (PLAN + "\n") * 4
    bench.observe_contention(c, record, logs)
    assert record["unverified"] == [] and record["effective"]["pipe_chunk"] == 3072
    for bad in ("", PLAN, logs.replace("2 stages", "1 stages"), logs.replace("3072", "2048")):
        bench.observe_contention(c, record, bad)
        assert record["unverified"] == ["--prefill-pipe"]
    record["rows"][3]["chunk"] = 4096
    bench.observe_contention(c, record, logs)
    assert record["unverified"] == ["--prefill-pipe"]
    record["rows"][3]["chunk"] = 3072
    record["warmup"] = deepcopy(record["rows"])
    bench.observe_contention(c, record, logs)
    assert record["unverified"] == ["--prefill-pipe"]
    bench.observe_contention(c, record, logs * 2)
    assert not record["unverified"]
    record["info"]["stream_all_min"] = "2049"
    bench.observe_contention(c, record, logs * 2)
    assert record["unverified"] == ["--prefill-pipe"]
    with pytest.raises(SystemExit):
        case("--prefill", "0")


def test_stderr_drain_keeps_only_evidence():
    lines = [
        PLAN + " private",
        "strata generate: peer GPU 1: 250 experts, 1.2 GiB",
        "strata generate: CUDA2: 190 additional experts, 1.2 GiB",
        "strata generate: resident RAM mode: 2.0 GiB",
        "strata generate: WARNING: the whole resident RAM mode does not fit (private)",
        "strata generate: PLE table locked in RAM (--ple-io ram) in 2.0 s",
        "strata serve: PLE table lock given back: private",
        "strata generate: PLE direct read probe: 123 rows/s (fine)",
        "strata generate: PLE on, table 123 rows of private",
        "strata generate: experts via mmap (private)",
        "strata serve: layer split: 99% of the experts resident, the prompt path's streamed ring 96 slots",
        "strata serve: layer split: layers 0-21 (CUDA0), 22-39 (CUDA1), one hand-off per window "
        "(overlapped: STRATA_SPLIT_OVERLAP=1)",
        "strata prefill: layer-major (layers 0..22): 512 tokens in 2 super-chunks",
        "strata prefill: layer-major off for this prompt: private",
        "strata: KV streaming: the host copy is pinned with cudaHostRegister",
        "strata mtp: draft layer loaded (private)",
        "strata serve: prompt 512 tokens = private, drafts accepted 4 of 6, 1 checkpoint",
        "strata serve: suffix drafts: 2 windows, 2 of 3 drafts accepted",
        "strata generate: layer split: CUDA1 holds its weights, session [22, 40) and the head",
        "strata generate: --batch-mtp: 4 slot drafters on CUDA1 (private)",
        "strata generate: STRATA_PIPED_MTP: 2 pipelined groups of 2 slots draft up to 1 MTP proposal per slot each window",
        "private error including strata generate: peer GPU 1: 500 experts, ignored",
    ]
    script = ("import sys\nfor line in " + repr(lines) + ": print(line,file=sys.stderr)\n"
              "print('INFO context=524288')\nprint('READY 524288 stop')\nassert input() == 'QUIT'\n")
    engine = bench.Engine(case().exe, ["-u", "-c", script], {}, 5)
    try:
        engine.ready()
    finally:
        engine.close(True)
    logs = "".join(engine.logs)
    assert len(engine.logs) == len(lines) - 1
    assert "private" not in logs and "500 experts" not in logs
    assert PLAN in logs
    row = dict(accepted=4, proposed=6)
    bench.solo_drafts(row, logs, False)
    assert row["mtp_proposed"] == 3
    info = dict(context="524288", kv="int8", kv_resident="196608", prefill_stages="2",
                prefill_cap="256", batch_slots="4", batch_groups="2", spec="2")
    bench.check_info(case(), "int8", info, logs)
    assert "whole resident RAM mode does not fit" in logs
    assert "peer GPU 1: 250 experts" in logs
    assert "CUDA2: 190 additional experts" in logs
    record = dict(kv="int8", info=info, rows=[dict(expert_file_reads=0, expert_ram_reads=10)] * 4)
    peer = case("--split", "none", "--groups", "1", "--peer-device", "1")
    bench.observe_contention(peer, record, logs)
    assert record["effective"]["peer_slots"] == 250 and record["unverified"] == ["--peer-device"]
    c = case("--resident-experts", "--ple-io", "ram", "--switch", "STRATA_SPLIT_OVERLAP=1",
             "--no-mtp", "--expert-cache-device1", "auto", "--gpus", "0", "1", "2")
    bench.observe_contention(c, record, logs)
    assert record["effective"]["--expert-cache-device1_slots"] == 190
    assert record["effective"]["resident_fallback"] and record["effective"]["announced_overlap"]
    assert record["unverified"] == ["--expert-cache-device1", "--ple-io", "--resident-experts", "STRATA_SPLIT_OVERLAP"]


def test_partial_residency_and_inactive_expert_tiers():
    c = case("--resident-experts")
    rows = [dict(expert_file_reads=0, expert_ram_reads=0) for _ in range(4)]
    record = dict(kv="kvarn4", info={}, rows=rows)
    mode = bench.diagnostic("strata generate: resident RAM mode: 2.0 GiB")
    bench.observe_contention(c, record, mode)
    assert record["unverified"] == ["--resident-experts"]
    rows[0]["expert_ram_reads"] = 5
    bench.observe_contention(c, record, mode)
    assert not record["unverified"]
    for qualifier in ("", "whole "):
        warning = bench.diagnostic(f"strata generate: WARNING: the {qualifier}resident RAM mode does not fit (private)")
        bench.observe_contention(c, record, warning + "\n" + mode)
        assert record["unverified"] == ["--resident-experts"]
    rows[1]["expert_file_reads"] = 1
    bench.observe_contention(c, record, mode)
    assert record["unverified"] == ["--resident-experts"]


@pytest.mark.parametrize("floor", ["1", "4096"])
def test_announced_ring_cannot_prove_streamed_walk(floor):
    c = case("--switch", "STRATA_SPLIT_RING=96", "--switch", "STRATA_PREFILL_STREAM_MIN=" + floor)
    record = dict(kv="kvarn4", info=dict(stream_all_min=floor), rows=[dict(experts_streamed=123, chunk=256)] * 4)
    bench.observe_contention(c, record, "streamed ring 96 slots")
    assert record["effective"]["announced_split_ring"] == 96
    assert record["unverified"] == ["STRATA_PREFILL_STREAM_MIN", "STRATA_SPLIT_RING"]


def test_contention_switches_are_campaign_identity(campaign):
    c, _, _ = campaign
    assert bench.main() == 0
    checkpoint(c, read(c.output)[:-1])
    c.contention = {"STRATA_KV_HOST_DMA": "0"}
    with pytest.raises(bench.Invalid, match="changed campaign"):
        bench.main()


def test_exact_prompt_cli():
    with pytest.raises(SystemExit):
        case("--prompt-set", "x")
    with pytest.raises(SystemExit):
        case("--mode", "warm", "--prompt-set", "x", "--corpus", "x")


@pytest.mark.parametrize("chosen", [0, 1])
def test_native_shard_identity(campaign, chosen):
    c, _, _ = campaign
    paths = [c.exe.parent / "demo" / f"model-{i:05d}-of-00002.gguf" for i in (1, 2)]
    p = profile()
    p["args"][p["args"].index("--native") + 1] = str(paths[chosen])
    paths[chosen].write_bytes(b"x")
    with pytest.raises(bench.Invalid, match="missing or unreadable --native shard"):
        bench.identity(c, p)
    sibling = paths[1 - chosen]
    sibling.write_bytes(b"x")
    assert list(bench.native_shards(paths[chosen])) == paths
    original = bench.identity(c, p)
    sibling.write_bytes(b"xy")
    assert bench.identity(c, p) != original


@pytest.mark.parametrize("name", ["model-1-of-2.gguf", "model-00000-of-00001.gguf",
                                  "model-00003-of-00002.gguf", "model-00001-of-00002.GGUF"])
def test_native_single_file_suffix(tmp_path, name):
    path = tmp_path / name
    assert list(bench.native_shards(path)) == [path]


def split_session(cut):
    return f"strata generate: layer split: CUDA1 holds its weights, session [{cut}, 40)"


def retry_signal(window):
    return (f"strata generate: short of GPU memory: the KV window is {window} cells a layer in VRAM "
            "instead of the whole context, the rest is read from RAM: the context (524288 tokens) is unchanged")


@pytest.mark.parametrize("window", [20480, 8192, 4096])
def test_auto_retry_requires_numeric_proof(window):
    c = case("--split", "auto", "--resident", "auto", "--expect-retry", str(window))
    _, _, args = bench.command(profile(), c, "kvarn4")
    assert args["--layer-split"] == "auto" and args["--kv-resident"] == "0"
    info = dict(kv_resident=str(window), prefill_stages="2")
    signal = retry_signal(window)
    assert bench.diagnostic(signal + " private") == signal
    logs = signal + "\n" + split_session(23)
    assert bench.placement(c, info, logs) == dict(cuts=[23], sessions=[[1, 23, 40]],
                                                  stages=2, window=window, retry=window)
    for bad in (signal, split_session(23), logs + logs, logs.replace("524288", "524289"),
                logs.replace("whole context", "anything"), logs.replace("CUDA1", "CUDA2"),
                logs.replace("40)", "39)"), logs.replace("23,", "0,")):
        with pytest.raises(bench.Invalid):
            bench.placement(c, info, bad)
    with pytest.raises(bench.Invalid):
        bench.placement(c, dict(info, kv_resident="0"), logs)
    with pytest.raises(bench.Invalid):
        bench.placement(c, dict(info, prefill_stages="1"), logs)
    c.expect_retry = 8192 if window != 8192 else 4096
    with pytest.raises(bench.Invalid):
        bench.placement(c, info, logs)


@pytest.mark.parametrize("args", [
    ["--resident", "auto"], ["--split", "auto", "--legacy"],
    ["--split", "auto", "--gpus", "0"], ["--split", "auto", "--expect-retry", "8192"],
    ["--split", "auto", "--resident", "auto", "--context", "8192", "--expect-retry", "8192"],
    ["--split", "auto", "--resident", "auto", "--switch", "STRATA_KV_MAIN_OFF=1"],
    ["--split", "auto", "--no-mtp", "--expert-cache-device1", "auto"],
])
def test_auto_invalid(args):
    with pytest.raises(SystemExit):
        case(*args)


def test_automatic_placement_is_fixed_across_arms():
    c = case("--split", "auto", "--rounds", "2")
    info = dict(kv_resident="196608", prefill_stages="2")
    selected = bench.placement(c, info, split_session(20))
    assert selected["retry"] is None
    rows = {kv: [dict(info=info, placement=selected, status="measured") for _ in range(2)]
            for kv in bench.formats_for(c)}
    assert bench.qualify(c, rows)["status"] == "smoke"
    rows["int8"][1]["placement"] = bench.placement(c, info, split_session(21))
    assert bench.qualify(c, rows)["status"] == "incomplete"
    rows["int8"][1].pop("placement")
    assert bench.qualify(c, rows)["status"] == "incomplete"
    with pytest.raises(bench.Invalid):
        bench.placement(c, info, retry_signal(8192) + split_session(20))


def test_auto_restart_checks_placement(campaign, monkeypatch):
    c, runs, clock = campaign
    c.split = c.resident = "auto"
    fake = bench.run

    def run(c, p, record, timed, prime):
        fake(c, p, record, timed, prime)
        info = dict(kv_resident="8192", prefill_stages="2")
        logs = retry_signal(8192) + "\n" + split_session(20)
        record.update(info=info, placement=bench.placement(c, info, logs))

    monkeypatch.setattr(bench, "run", run)
    assert bench.main() == 0
    lines = read(c.output)[:7]
    checkpoint(c, lines)
    assert bench.main() == 0
    lines[-1]["placement"].update(cuts=[19], sessions=[[1, 19, 40]])
    lines[-1].pop("checksum")
    lines[-1]["checksum"] = bench.digest([lines[-2]["checksum"], lines[-1]])
    checkpoint(c, lines)
    with pytest.raises(bench.Invalid, match="changed automatic placement"):
        bench.main()
