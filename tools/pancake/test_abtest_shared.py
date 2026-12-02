"""abtest.py "shared start" mode (arms that differ only in per-request knobs run as consecutive blocks inside ONE engine start): unit tests with a
fake world (no process, no HTTP, no GPU): abtest's start_server / request / log reading are replaced by a model that writes the engine's own log
line, so the real run_group / run_shared / main code runs.  The fake engine of tools/pancake/probes/fake_engine.py has the same per-request gain
(profile "tune_gain_pct") for the end-to-end test in test_abtest_e2e.py.

What is checked: arms group by the rendered server config (request_overrides do not count); the order inside a start (warm-up first, closing base
last, the rest A B C / C B A); each arm's requests carry exactly its strata_tune; no measured prompt is ever sent twice inside a start (no arm reads
another arm's cached conversation) while the probe prompt is the same in every arm (the exactness check); one engine start per group and round, the
record schema of any run plus engine_start_id / start_pos / share_group; the knob's effect lands in the arm that asked for it; validation of the
override keys; the regime canary redoes the whole start.

Run: python -m pytest tools/pancake/test_abtest_shared.py"""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "probes"))
if not hasattr(os, "sysconf"):   # abtest reads SC_CLK_TCK at import (Linux); the number is not used here
    os.sysconf = lambda name: 100  # type: ignore[attr-defined]
    os.sysconf_names = {"SC_CLK_TCK": 2}  # type: ignore[attr-defined]
import abtest as A  # noqa: E402
import fake_engine as F  # noqa: E402

GAIN = {"spec_min_p=0.35": 10.0, "spec_min_p=0.8": -10.0}   # the fake engine's true effect of a per-request knob, % of decode tok/s


class World:
    """The fake engine + machine: counts starts, writes engine log lines, remembers every request."""

    def __init__(self, tmp, monkeypatch, slow_first=False):
        self.log = tmp / "engine.log"
        self.log.write_text("")
        self.starts, self.requests, self.seen, self.slow_first = 0, [], {}, slow_first
        self.start_args = []
        m = monkeypatch
        m.setattr(A, "start_server", self.start_server)
        m.setattr(A, "stop_servers", lambda wait=120: None)
        m.setattr(A, "request", self.request)
        m.setattr(A, "token_check", lambda *a, **k: None)
        m.setattr(A, "busy_processes", lambda: [])
        m.setattr(A, "settle_after_long", lambda *a, **k: None)
        m.setattr(A, "preread_for_config", lambda *a, **k: None)
        m.setattr(A, "quiet_gate", lambda *a, **k: None)
        m.setattr(A, "big_free_gib", lambda: 100.0)
        m.setattr(A, "save_engine_log", lambda *a, **k: None)
        m.setattr(A, "regime_pause", lambda *a, **k: None)
        m.setattr(A, "NoiseMonitor", Mon)
        m.setattr(A, "SHARE_IDLE_S", 0.0)
        m.setenv("ABTEST_SHARE_IDLE_S", "0")
        m.setattr(A, "TUNE", {})
        m.setattr(A, "RECLAIM_MAX", A.RECLAIM_MAX)   # main() sets the module global from its flag: put it back after the test

    def start_server(self, cfg_path, log_out, port, ready_wait=None):
        self.starts += 1
        self.start_args.append(json.loads(Path(cfg_path).read_text())["args"])
        self.seen = {}   # a new engine: an empty conversation cache
        Path(log_out).write_text("ready: http\n")
        return SimpleNamespace(pid=os.getpid()), None

    def request(self, url, text, max_tokens=512, **kw):
        tune = dict(A.TUNE)
        self.requests.append((self.starts, tune, text))
        body_text = F.RUN_LINE.sub("", text)
        case = F.classify(body_text, max_tokens)
        again = self.seen.get(text, 0)
        self.seen[text] = again + 1
        dec = F.DEFAULTS["base_decode"].get(case, 100.0) * (1.35 if again else 1.0)   # the same prompt again: the conversation cache has it
        if self.slow_first and self.starts == 1:
            dec *= 0.5
        for k, v in tune.items():
            dec *= 1 + GAIN.get(f"{k}={v}", 0.0) / 100
        prompt = F.prompt_tokens(body_text)
        with open(self.log, "a") as f:
            f.write(F.log_line(prompt, 600.0 * (0.5 if self.slow_first and self.starts == 1 else 1.0), min(max_tokens, 512), dec, 0.8) + "\n")
        return F.fake_text(body_text, "", 0)


class Mon:
    reclaim = 0.0

    def __init__(self, pids):
        pass

    def start(self):
        pass

    def result(self):
        return 0.0, ""

    def gpu_summary(self):
        return {}


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def base_config(tmp, args=("--spec", "4")):
    p = tmp / "base.json"
    p.write_text(json.dumps({"exe": "x", "args": list(args), "env": {}, "log": str(tmp / "engine.log")}))
    return p


def write_spec(tmp, arms, **extra):
    p = tmp / "spec.json"
    p.write_text(json.dumps({"base": str(base_config(tmp)), "arms": arms, "cases": ["short", "edit"], "share_start": True, **extra}))
    return p


def run_main(tmp, monkeypatch, spec_path, *flags):
    out = tmp / "out.jsonl"
    monkeypatch.setattr(sys, "argv", ["abtest.py", str(spec_path), "--out", str(out), "--force-busy", "--foreign-cpu", "1000000", "--reclaim-max",
                                      "1000000", "--max-wait", "1", *flags])
    rc = A.main()
    recs = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    return rc, recs


# ---------------------------------------------------------------------------------------------------------------- units
def test_overrides_validation():
    assert A.validate_overrides({"spec_min_p": 0.35, "pcie_frac": 0, "prefill_pipe": 4096, "aux_cpus": 1}) == []
    assert any("not a per-request knob" in e for e in A.validate_overrides({"spec": 3}))
    assert any("outside" in e for e in A.validate_overrides({"spec_min_p": 1.5}))
    assert any("a number" in e for e in A.validate_overrides({"spec_min_p": "0.3"}))
    assert any("a number" in e for e in A.validate_overrides({"aux_cpus": True}))
    assert any("0 or 1" in e for e in A.validate_overrides({"aux_cpus": 2}))
    assert A.validate_overrides([1])


def test_groups_follow_the_rendered_config_not_the_overrides(tmp_path, monkeypatch):
    spec = {"base": str(base_config(tmp_path)), "arms": {
        "warmup": {}, "base": {}, "p35": {"request_overrides": {"spec_min_p": 0.35}}, "spec3": {"args": {"--spec": "3"}},
        "p80": {"request_overrides": {"spec_min_p": 0.8}}, "base-late": {}, "spec3b": {"args": {"--spec": "3"}, "request_overrides": {"spec_min_p": 0.35}}}}
    arms = list(spec["arms"])
    work = tmp_path / "w"
    work.mkdir()
    groups = A.share_groups(spec["base"], spec, arms, work)
    assert groups == [["warmup", "base", "p35", "p80", "base-late"], ["spec3", "spec3b"]]
    assert not list(work.glob("_key-*.json"))
    spec["arms"]["bad"] = {"request_overrides": {"spec": 3}}
    with pytest.raises(SystemExit):
        A.share_groups(spec["base"], spec, arms + ["bad"], work)


def test_order_is_balanced_warm_first_base_late_last():
    g = ["warmup", "base", "a", "b", "c", "base-late"]
    assert A.share_order(g, 0) == ["warmup", "base", "a", "b", "c", "base-late"]
    assert A.share_order(g, 1) == ["warmup", "c", "b", "a", "base", "base-late"]
    assert A.share_order(["a"], 3) == ["a"]


# ---------------------------------------------------------------------------------------------------- one start, several arms
def test_one_start_runs_every_arm_with_its_own_knob_and_never_repeats_a_prompt(world, tmp_path, monkeypatch):
    spec = write_spec(tmp_path, {"base": {}, "p35": {"request_overrides": {"spec_min_p": 0.35}}, "p80": {"request_overrides": {"spec_min_p": 0.8}},
                                 "base-late": {}}, reps=1)
    rc, recs = run_main(tmp_path, monkeypatch, spec, "--tier", "screen")
    assert rc is None or rc == 0
    assert world.starts == 1                                   # four arms, ONE engine start
    assert [r["arm"] for r in recs] == ["base", "p35", "p80", "base-late"]
    ids = {r["engine_start_id"] for r in recs}
    assert len(ids) == 1 and [r["start_pos"] for r in recs] == [0, 1, 2, 3] and recs[0]["share_group"] == ["base", "p35", "p80", "base-late"]
    # the schema of any run: rows with the engine's figures, texts per plain case, noise fields, opts
    for r in recs:
        assert {"t", "rep", "arm", "attempt", "clean", "rows", "texts", "noise", "noise_top", "reclaim", "gpu", "big_free_gib", "opts"} <= set(r)
        assert [x["case"] for x in r["rows"]] == ["short", "short", "edit", "edit"]      # screen tier: two requests per case, the probe dropped
        assert set(r["texts"]) == {"short", "edit"} and r["opts"]["share_start"] is True
    # the knob reached the engine in the right arm: every request of an arm carries exactly its strata_tune
    tunes = [t for _, t, _ in world.requests]
    assert tunes[0] == {} and {"spec_min_p": 0.35} in tunes and {"spec_min_p": 0.8} in tunes
    # no measured prompt is sent twice in a start; the probe (plain) prompt is the same for every arm
    texts = [t for _, _, t in world.requests[1:]]      # [0] is the start's warm-up
    plain = [t for t in texts if not F.RUN_LINE.match(t)]
    assert len(plain) == 2 * 4 and len(set(plain)) == 2   # the probe: one per plain case per arm, identical across arms
    measured = [t for t in texts if F.RUN_LINE.match(t)]
    assert len(measured) == len(set(measured)) == 4 * 4   # every measured prompt unique
    # exactness: the probe texts agree between arms
    assert all(r["texts"] == recs[0]["texts"] for r in recs)
    # the effect lands in the arm that asked: +10% / -10% on decode, the rest equal
    def mean(arm, case):
        xs = [x["decode_tps"] for r in recs if r["arm"] == arm for x in r["rows"] if x["case"] == case]
        return sum(xs) / len(xs)
    assert 1.08 < mean("p35", "short") / mean("base", "short") < 1.12
    assert 0.88 < mean("p80", "edit") / mean("base", "edit") < 0.92
    assert 0.98 < mean("base-late", "edit") / mean("base", "edit") < 1.02   # no cache contamination: the late base equals the early one


def test_a_second_round_reverses_the_order_and_starts_again(world, tmp_path, monkeypatch):
    spec = write_spec(tmp_path, {"base": {}, "p35": {"request_overrides": {"spec_min_p": 0.35}}, "p80": {"request_overrides": {"spec_min_p": 0.8}}}, reps=2)
    rc, recs = run_main(tmp_path, monkeypatch, spec, "--no-early-stop")
    assert world.starts == 2
    assert [(r["rep"], r["arm"]) for r in recs] == [(0, "base"), (0, "p35"), (0, "p80"), (1, "p80"), (1, "p35"), (1, "base")]   # A B C, C B A
    assert len({r["engine_start_id"] for r in recs if r["rep"] == 0}) == 1 and len({r["engine_start_id"] for r in recs}) == 2


def test_arms_with_another_engine_config_get_their_own_start(world, tmp_path, monkeypatch):
    spec = write_spec(tmp_path, {"base": {}, "p35": {"request_overrides": {"spec_min_p": 0.35}}, "spec3": {"args": {"--spec": "3"}},
                                 "base-late": {}}, reps=1)
    rc, recs = run_main(tmp_path, monkeypatch, spec, "--tier", "screen")
    assert world.starts == 2
    assert world.start_args[0] == ["--spec", "4"] and world.start_args[1] == ["--spec", "3"]
    ids = {r["arm"]: r["engine_start_id"] for r in recs}
    assert ids["base"] == ids["p35"] == ids["base-late"] != ids["spec3"]


def test_an_explicit_override_equal_to_the_default_is_a_control_and_the_summary_reports_every_arm(world, tmp_path, monkeypatch, capsys):
    spec = write_spec(tmp_path, {"base": {}, "ctl": {"request_overrides": {"spec_min_p": 0.5}}, "p35": {"request_overrides": {"spec_min_p": 0.35}}}, reps=1)
    rc, recs = run_main(tmp_path, monkeypatch, spec, "--tier", "screen")
    out = capsys.readouterr().out
    assert "shared start: 3 arms in 1 engine start(s)" in out
    for arm in ("base", "ctl", "p35"):
        assert arm in out
    assert "identical on every case -> exact" in out


def test_the_regime_canary_redoes_the_whole_start(world, tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, slow_first=True)
    spec = write_spec(tmp_path, {"base": {}, "p35": {"request_overrides": {"spec_min_p": 0.35}}}, cases=["short", "edit"], reps=1)
    # the canary needs a long row; use a case that is judged by prompt tok/s with the slow first start
    spec_data = json.loads(spec.read_text())
    spec_data["cases"] = ["short", "long1k"]
    spec.write_text(json.dumps(spec_data))
    monkeypatch.setattr(A, "regime_of", lambda res, out, mp, ml: (any(x["prompt_tps"] < 400 for x in res["rows"]), 250, 1.0))
    rc, recs = run_main(tmp_path, monkeypatch, spec, "--tier", "screen", "--regime-pause", "1", "--regime-all")
    assert w.starts == 2                                          # the slow start was discarded and the whole start ran again
    assert [r["regime"]["discarded"] for r in recs] == [True, True, False, False]
    assert len({r["engine_start_id"] for r in recs}) == 2


def test_a_bad_override_stops_before_any_start(world, tmp_path, monkeypatch):
    spec = write_spec(tmp_path, {"base": {}, "bad": {"request_overrides": {"spec": 3}}}, reps=1)
    with pytest.raises(SystemExit):
        run_main(tmp_path, monkeypatch, spec, "--tier", "screen")
    assert world.starts == 0


def test_without_share_start_every_arm_has_its_own_start_and_still_sends_its_knob(world, tmp_path, monkeypatch):
    spec = write_spec(tmp_path, {"base": {}, "p35": {"request_overrides": {"spec_min_p": 0.35}}}, reps=1, share_start=False)
    rc, recs = run_main(tmp_path, monkeypatch, spec, "--tier", "screen")
    assert world.starts == 2 and not any("engine_start_id" in r for r in recs)
    assert {"spec_min_p": 0.35} in [t for _, t, _ in world.requests] and not A.TUNE   # the knob rode on p35's requests only, and is cleared after
