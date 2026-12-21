"""Offline miniature run78 receipts. No subprocess, model access or GPU needed."""
from copy import deepcopy
import json
from pathlib import Path
import struct
import sys

import pytest

# The command-line tools use sibling imports. Package-mode pytest omits
# this directory from the search path when collecting a single test file.
_saved_path = sys.path[:]
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import muse_evolve as ev
finally:
    sys.path[:] = _saved_path
    del _saved_path


@pytest.fixture(autouse=True)
def small_vocab(monkeypatch):
    monkeypatch.setattr(ev, "VOCAB", 256)
    monkeypatch.setattr(ev, "ENDPOINTS", (200, 201))


def dump(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def write_events(folder, events):
    (folder / "run.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def fixture(path, cfg, pp=2048, tg=620, *, dense=False, pci="0000:04:00.0,0000:01:00.0",
            split=19, engine="runner", change_input=False, change_output=False):
    path.mkdir()
    ctx = "1024"
    cmd = [engine, "--model", "dense.gguf" if dense else "moe.gguf", "--serve", "--ctx", ctx,
           "--gpus", pci, "--reserve-mib", "1536", "--ram-budget-mib", "512", "--qsa-index", "off",
           "--dump-logits", str(path / "prompts.f32")]
    a, b = pci.split(",")
    logs = [f"Muse: 52 layers, hidden 6656, 32 Q / 2 KV heads x 128, FFN {19968 if dense else 5120}, vocab {ev.VOCAB}",
            "Muse direct GGUF load, 4 MiB unbuffered transfer window",
            "Muse direct GGUF read: 567890 bytes, 4 MiB staging",
            f"CUDA 0 PCI {a}, CUDA 1 PCI {b}",
            f"CUDA 0 Test A layers [0,{split}), CUDA 1 Test B layers [{split},52)",
            "Muse transfer: Pseudo-P2P FP32 pinned ring x2, overlap=1"]
    for i in range(2):
        prefix = f"CUDA {i} Muse "
        logs.append(prefix + f"prefill batch {cfg.width}, causal KV")
        if cfg.qk:
            logs.append(prefix + "fused QK width 128")
        if cfg.graph:
            logs.append(prefix + "graph recordings=8 replays=20")
        if cfg.tail or cfg.input:
            logs.append(prefix + f"prompt tail={cfg.tail} graph input={cfg.input} packed IDs={cfg.input if i == 0 else 0}")
        if not dense:
            logs.append(prefix + f"paired gate/up for {split if i == 0 else 52 - split} layers")
    (path / "stderr.log").write_text("\n".join(logs) + "\n", encoding="utf-8")
    probe = [200] + [1 if change_input else 0] * 157 + [201]
    inputs = [probe] + [list(ev.BENCH)] * 4
    start = dict(event="start", cmd=cmd)
    events = [start, dict(event="spawn", pid=42), dict(event="ready")]
    requests, rows, logits = [], [], bytearray()
    protocol = ["READY 1024 stop"]
    for index, prompt in enumerate(inputs):
        n = len(prompt)
        limit = 32 if index else 8
        requests.append(f"GEN {limit} temperature=0 " + ",".join(map(str, prompt)))
        positions = list(range(cfg.width, n, cfg.width))
        if not cfg.tail and (not positions or positions[-1] < n - 1):
            positions.append(n - 1)
        for reached in positions + [n]:
            protocol.append(f"PP {reached} {n} 42 123.4")
        tokens = [15, 198] * 16 if index else [30, 199 if change_output else 200]
        protocol.extend("T " + str(t) for t in tokens)
        multiplier = (1, 0.01, 2, 1, 0.5)[index]
        row = dict(tokens=tokens, pp_ms=pp * multiplier, tg_ms=tg * multiplier)
        rows.append(row)
        done = f"DONE {len(tokens)} {n} {row['pp_ms']} {row['tg_ms']} " + ("length" if index else "stop")
        protocol.append(done)
        events.append(dict(event="result", index=index, ids=tokens, done=done))
        scores = [0.] * ev.VOCAB
        scores[tokens[0]] = 3.
        logits.extend(struct.pack("<" + str(ev.VOCAB) + "f", *scores))
    write_events(path, events + [dict(event="closed", code=0)])
    (path / "input").write_text("\n".join(requests) + "\n", encoding="utf-8")
    (path / "protocol").write_text("\n".join(protocol) + "\n", encoding="utf-8")
    (path / "prompts.f32").write_bytes(logits)
    dump(path / "summary.json", dict(rows=rows, rates=dict(prefill=512000 / pp, decode=31000 / tg),
                                     free_min_mib=12000, peak_mib=512))


def trial(label, cfg):
    return dict(id=label, env=cfg.env(), path=label)


@pytest.fixture
def baseline(tmp_path):
    fixture(tmp_path / "dense", ev.DEFAULT, dense=True, engine="oracle")
    fixture(tmp_path / "base", ev.DEFAULT)
    return {"dense": "dense", "arms": [trial("base", ev.DEFAULT)]}


def add_wide(manifest, root, **kwargs):
    fixture(root / "wide", ev.WIDE, **kwargs)
    manifest["arms"].append(trial("wide", ev.WIDE))


def replace_text(path, old, new):
    source = path.read_text(encoding="utf-8")
    assert old in source
    path.write_text(source.replace(old, new, 1), encoding="utf-8")


def test_two_initial_seeds_then_only_unseen_seed(baseline, tmp_path):
    result = ev.score({"arms": []})
    assert result["selected"] is None and result["status"] == "seeding"
    assert [p["id"] for p in result["next"]] == ["default8", "wide64"]
    assert result["next"][0]["env"] == {}
    assert result["next"][1]["env"] == {"STRATA_MUSE_PREFILL_ROWS": "64", "STRATA_MUSE_PP_TAIL": "1",
                                        "STRATA_MUSE_GRAPH_INPUT": "1"}
    assert ev.score(baseline, tmp_path)["next"] == result["next"][1:]


def test_measured_median_and_deterministic_offspring(baseline, tmp_path):
    add_wide(baseline, tmp_path, pp=1024, tg=310)
    result = ev.score(baseline, tmp_path)
    assert result["status"] == "exploring" and result["rejected"] == []
    assert result["selected"]["id"] == "wide"
    assert result["selected"]["rates"] == {"prefill": 500, "decode": 100}
    assert result["selected"]["relative_to_default"] == {"prefill": 2, "decode": 2}
    assert result["selected"]["absolute"] == {"prefill": False, "decode": False}
    assert result["bottleneck"] == "prefill"
    assert all(a["finite"] and a["exact_prompt_rows"] == 5 and a["max_kl"] == a["mean_kl"] == 0
               and a["same_ids"] and a["repeats"] == 3 and not a["dense_engine_same_path"] for a in result["accepted"])
    assert result["next"][0]["method"] == "crossover" and result["next"][0]["parents"] == ["wide", "base"]
    assert [ev.settings(p["env"]).width for p in result["next"][1:]] == [128, 32]
    baseline["arms"].reverse()
    assert ev.score(baseline, tmp_path) == result


def test_priority_switch_and_disabled_graph_variant(tmp_path):
    fixture(tmp_path / "d", ev.DEFAULT, dense=True)
    fixture(tmp_path / "a", ev.DEFAULT, pp=256, tg=310)
    fixture(tmp_path / "b", ev.WIDE, pp=200, tg=300)
    manifest = dict(dense="d", arms=[trial("a", ev.DEFAULT), trial("b", ev.WIDE)])
    result = ev.score(manifest, tmp_path, count=6)
    assert result["bottleneck"] == "decode"
    configs = [ev.settings(row["env"]) for row in result["next"]]
    assert any(not c.graph and not c.input for c in configs)
    assert len(set(configs)) == len(configs)
    off = ev.Settings(16, graph=0, qk=0)
    fixture(tmp_path / "off", off, pp=200, tg=250)
    manifest["arms"].append(trial("off", off))
    assert ev.score(manifest, tmp_path)["selected"]["id"] == "off"


@pytest.mark.parametrize("setting", [
    {"STRATA_MUSE_PREFILL_ROWS": "256"}, {"STRATA_MUSE_FUSED_QK": "yes"},
    {"STRATA_MUSE_GRAPH": "0", "STRATA_MUSE_GRAPH_INPUT": "1"},
    {"STRATA_MUSE_DIRECT_LOAD": "0"}, {"STRATA_MUSE_PREFILL_ROWS": 64},
    {"STRATA_MUSE_SERIAL_PREFILL": "1"},
])
def test_unsafe_unknown_or_ineffective_environments(setting):
    with pytest.raises(ValueError):
        ev.settings(setting)


def test_no_one_phase_regression_for_selection(baseline, tmp_path):
    add_wide(baseline, tmp_path, pp=100, tg=621)
    result = ev.score(baseline, tmp_path)
    assert len(result["accepted"]) == 2 and result["selected"]["id"] == "base"


@pytest.mark.parametrize("options", [
    {"pci": "0000:01:00.0,0000:04:00.0"}, {"split": 20}, {"engine": "unmatched"},
    {"change_input": True}, {"change_output": True},
])
def test_wrong_conditions_cannot_contribute_fast_times(baseline, tmp_path, options):
    add_wide(baseline, tmp_path, pp=1, tg=1, **options)
    result = ev.score(baseline, tmp_path)
    assert result["selected"]["id"] == "base" and len(result["accepted"]) == 1
    assert result["rejected"][0]["id"] == "wide" and "rates" not in result["rejected"][0]
    assert all(p["parents"] == ["base"] for p in result["next"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0., 1e-30])
def test_nonfinite_or_one_changed_bit_rejected(baseline, tmp_path, bad):
    add_wide(baseline, tmp_path, pp=100, tg=100)
    path = tmp_path / "wide" / "prompts.f32"
    buf = bytearray(path.read_bytes())
    struct.pack_into("<f", buf, 4, bad)
    path.write_bytes(buf)
    result = ev.score(baseline, tmp_path)
    assert result["rejected"] and result["selected"]["id"] == "base"


@pytest.mark.parametrize("filename,old,new", [
    ("input", "temperature=0", "temperature=0.1"), ("protocol", "T 30\n", "T 29\n"),
    ("protocol", "PP 64 159", "PP 32 159"), ("stderr.log", "replays=20", "replays=0"),
    ("stderr.log", "CUDA 1 Muse fused QK", "inert"), ("stderr.log", "packed IDs=1", "packed IDs=0"),
    ("run.jsonl", '"code": 0', '"code": 1'), ("run.jsonl", '"index": 4', '"index": 0'),
    ("summary.json", '"tg_ms": 620', '"tg_ms": 1'), ("summary.json", '"decode": 50.0', '"decode": 500.0'),
])
def test_conflicting_raw_evidence_is_rejected(baseline, tmp_path, filename, old, new):
    add_wide(baseline, tmp_path)
    replace_text(tmp_path / "wide" / filename, old, new)
    result = ev.score(baseline, tmp_path)
    assert len(result["rejected"]) == 1 and result["rejected"][0]["id"] == "wide"
    assert result["selected"]["id"] == "base"


def test_bad_baseline_blocks_progress(baseline, tmp_path):
    add_wide(baseline, tmp_path)
    (tmp_path / "base" / "prompts.f32").write_bytes(b"\0")
    result = ev.score(baseline, tmp_path)
    assert result["status"] == "blocked" and not result["next"] and result["selected"] is None


@pytest.mark.parametrize("filename,old,new", [
    ("run.jsonl", '"event": "result"', '"event": "reserve"'),
    ("summary.json", '"free_min_mib": 12000', '"free_min_mib": 3072'),
    ("stderr.log", "Muse direct GGUF load", "out of memory"),
])
def test_memory_stop_has_no_follow_on_trial(baseline, tmp_path, filename, old, new):
    add_wide(baseline, tmp_path)
    replace_text(tmp_path / "wide" / filename, old, new)
    result = ev.score(baseline, tmp_path)
    assert result["status"] == "safety_stop" and result["selected"] is None and result["next"] == []


def test_silently_reduced_width_limits_future_trials(baseline, tmp_path):
    fixture(tmp_path / "wide", ev.Settings(16, 1, 1), pp=20, tg=20)
    baseline["arms"].append(trial("wide", ev.WIDE))
    result = ev.score(baseline, tmp_path)
    assert result["width_ceiling"] == 16 and result["rejected"]
    assert all(ev.settings(p["env"]).width <= 16 for p in result["next"])


def test_duplicate_or_relabelled_receipt(baseline, tmp_path):
    duplicate = deepcopy(baseline["arms"][0])
    duplicate["id"] = "copied"
    duplicate["env"] = {}
    baseline["arms"].append(duplicate)
    with pytest.raises(ValueError, match="duplicate"):
        ev.score(baseline, tmp_path)


def test_different_paired_dense_reference_can_never_mask_error(baseline, tmp_path):
    add_wide(baseline, tmp_path, pp=5, tg=5, change_output=True)
    fixture(tmp_path / "second", ev.WIDE, engine="oracle", dense=True, change_output=True)
    baseline["arms"][-1]["dense"] = "second"
    result = ev.score(baseline, tmp_path)
    assert result["rejected"] and result["selected"]["id"] == "base"
