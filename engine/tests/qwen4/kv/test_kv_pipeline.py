"""Synthetic protocol checks for kv_pipeline. No GPU required."""
from types import SimpleNamespace

import pytest

import kv_pipeline as probe


SERIAL = "strata trace: read 32 tokens (windows) in 1.2 ms\n"
PROMPT = ("strata serve: --pipeline-windows 1: two verifiers per stage, 2 stages overlap across windows\n"
          "strata pipeline: prompt 16 windows, 32 tokens\n" + SERIAL)
MISS = PROMPT.replace("windows 1:", "windows 2:") + """strata pipeline: verdict p=511 T=1 a=0 B launched (B front 0+, A com 1) out 8
strata pipeline: verdict p=512 T=2 a=1 B launched (B front 0+, A com 1) out 9 10
strata pipeline: verdict p=514 T=2 a=0 B none (B front 0, A com 0) out 11
strata pipeline: 3 windows in 10 ms (3.30 ms/window): 2 speculative, 0 on the path, 2 rolled back, 0 below the gate (theta 0.00); 3 chains, 3.00 outputs each; 0 lookup-run windows
"""
HIT = (MISS.replace("launched (", "launched ON (", 1)
       .replace("0 on the path, 2 rolled", "1 on the path, 1 rolled"))


def test_completed_work():
    assert probe.evidence(SERIAL, 0, 0, 512, 4)["prompt_windows"] == 0
    assert probe.evidence(PROMPT, 1, 0, 512, 4)["prompt_windows"] == 16
    assert probe.evidence(HIT, 2, 0, 512, 4)["hits"] == 1
    assert probe.evidence(MISS, 2, 1, 512, 4)["rolled_back"] == 2


@pytest.mark.parametrize("log,mode,miss,why", [
    (SERIAL, 1, 0, "startup"),
    (PROMPT.replace("prompt 16", "prompt 1"), 1, 0, "unproven"),
    (PROMPT.replace("32 tokens (windows)", "32 tokens (batched)"), 1, 0, "short read"),
    (MISS.replace("3 windows in", "3 windows skipped"), 2, 1, "summary"),
    (MISS.replace("2 speculative", "3 speculative"), 2, 1, "disagree"),
    (MISS.replace("p=514", "p=515"), 2, 1, "progression"),
    (MISS, 2, 0, "on-path"),
    (HIT, 2, 1, "forced seal rollback"),
    (MISS.replace("theta 0.00", "theta 0.20"), 2, 1, "summary"),
    (MISS, 1, 0, "startup"),
])
def test_incomplete(log, mode, miss, why):
    with pytest.raises(probe.kv.Invalid, match=why):
        probe.evidence(log, mode, miss, 512, 4)


def test_rollback_must_cross_seal():
    log = MISS.replace("p=511", "p=505").replace("p=512", "p=506").replace("p=514", "p=508")
    with pytest.raises(probe.kv.Invalid, match="forced seal rollback"):
        probe.evidence(log, 2, 1, 506, 4)


def test_rollback_starting_at_seal_does_not_cross_it():
    log = (MISS.replace("B launched (B front 0+, A com 1)", "B none (B front 0, A com 0)", 1)
           .replace("2 speculative", "1 speculative").replace("2 rolled back", "1 rolled back"))
    with pytest.raises(probe.kv.Invalid, match="forced seal rollback"):
        probe.evidence(log, 2, 1, 512, 4)


def test_must_cover_entire_decode():
    with pytest.raises(probe.kv.Invalid, match="incomplete pipeline decode"):
        probe.evidence(MISS, 2, 1, 512, 128)


def test_exact_tokens(monkeypatch):
    case = SimpleNamespace(exe=None, kv="kvarn4", timeout=60, prompt=512, decode=4)

    class Engine:
        logs = [MISS]

        def __init__(self, exe, args, env, timeout):
            assert args[args.index("--pipeline-windows") + 1] == "2"
            assert env["STRATA_PIPELINE_FORCE_MISS"] == env["STRATA_PIPELINE_DEBUG"] == "1"
            self.lines = iter(["T 8", "T 9", "T 10", "T 11", "DONE 4 512 10 2 length 1 2"])

        def send(self, cmd):
            assert cmd.startswith("GEN 4 pin=479 ")

        def read(self):
            return 0, next(self.lines).split()

        def close(self, success):
            assert success

        def ready(self):
            return {}

        stats = begin = ready

    monkeypatch.setattr(probe.kv, "command", lambda *_: (["--spec-min-p", "0.5"], {}, {}))
    monkeypatch.setattr(probe.kv, "check_info", lambda *_: None)
    monkeypatch.setattr(probe.kv, "check_stats", lambda *_: [])
    monkeypatch.setattr(probe, "PipelineEngine", Engine)
    with pytest.raises(probe.kv.Invalid, match="diverged at token 2"):
        probe.exercise(case, {}, ",".join(["5"] * 512), 2, 1, [8, 9, 1, 11])
