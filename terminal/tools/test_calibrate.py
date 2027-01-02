"""Tests for tools/calibrate.py and setup's use of it, without a GPU: a stand-in engine whose decode speed is a
function of the settings it runs with.

    python -m unittest tools.test_calibrate
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import calibrate as CAL  # noqa: E402


class FakeEngine:
    """Speed = f(pcie_frac, spec_min_p, workers): the GEN line's tune keys arrive as `strata_tune`.
    `dies`: setting values whose engine exits during its first generation (the #267 class, mid-measurement)."""

    def __init__(self, args, speed, info_workers=6, starts=None, adapt=None, read=None, reads=None, dies=(),
                 hit_pct=None, drafting="", info_pcie=0.55):
        self.args = list(args)
        self.read, self.reads = read, reads      # prompt read speed = read(prefill_pipe); the values it read with
        adapt_key = CAL.arg_value(args, "--adapt-swaps")
        if CAL.arg_value(args, "--adapt-every") == "0":
            adapt_key = "0"
        self.adapt_bonus = (adapt or {}).get(adapt_key, 1.0)
        w = CAL.arg_value(args, "--pool-workers")
        self.workers = int(w) if w else info_workers
        self.info = {"pool_workers": info_workers, "pcie_frac": info_pcie,
                     "spec_min_p": float(CAL.arg_value(args, "--spec-min-p") or 0),
                     "drafting": drafting}
        if hit_pct is not None and hit_pct >= 100.0:
            self.info.update(expert_slots=24576, experts=24576)
        self.speed = speed
        self.hit_pct = hit_pct
        self.last = {}
        self.proc = None
        self.dies = CAL.arg_value(args, "--adapt-swaps") in dies or CAL.arg_value(args, "--pool-workers") in dies
        self.dead = False
        if starts is not None:
            starts.append(list(args))

    def generate(self, ids, max_new, sampling, cancel):
        if self.dies and not self.dead:
            self.dead = True
            raise RuntimeError("the engine exited: ERR verify: the adaptive tier's copies for layer 47 never landed"
                               " (the copy stream itself is not drained); restart the engine")
        tune = sampling.get("strata_tune") or {}
        rate = self.speed(tune.get("pcie_frac", self.info["pcie_frac"]),
                          tune.get("spec_min_p", self.info["spec_min_p"]), self.workers)
        rate *= self.adapt_bonus
        for _ in range(max_new):
            yield 1
        self.last = {"generated": max_new, "decode_ms": max_new / rate * 1000.0}
        if self.hit_pct is not None:
            if self.hit_pct >= 100.0:
                self.last.update(hits=0, lookups=0)   # 100% resident: no cache lookups
            else:
                self.last.update(hits=int(round(self.hit_pct * 10)), lookups=1000)
        if "prefill_pipe" in tune and self.read is not None:
            n = len(ids)
            self.last.update(prompt_tokens=n, prompt_read=n, prompt_ms=n / self.read(tune["prefill_pipe"]) * 1000.0)
            if self.reads is not None:
                self.reads.append(tune["prefill_pipe"])


BASE = ["--pack", "p", "--spec", "4", "--spec-min-p", "0.5", "--max-context", "8192"]


class Calibrate(unittest.TestCase):
    def run_with(self, speed, workers=6, base=BASE, adapt=None, read=None, reads=None, dies=(),
                 extra_workers=(), hit_pct=None, drafting="", info_pcie=0.55,
                 no_spec=False, test_sh_stream=False, hip=False):
        starts = []
        res = CAL.measure(base, [[1, 2, 3]] * 2,
                          lambda a, env=None: FakeEngine(a, speed, workers, starts, adapt, read, reads, dies,
                                                         hit_pct=hit_pct, drafting=drafting, info_pcie=info_pcie),
                          say=lambda *_: None, extra_workers=extra_workers,
                          long_prompt=lambda i, n: [1] * n, hip=hip,
                          no_spec=no_spec, test_sh_stream=test_sh_stream)
        return res, starts

    def test_prefill_pipe_on_a_layer_split(self):
        # two stages that read fastest with b/a 1536: kept, and only one engine start measures it
        split = BASE + ["--layer-split", "auto"]
        reads = []
        res, _ = self.run_with(lambda f, p, w: 50.0, base=split, reads=reads,
                               read=lambda v: {1536: 600.0, 768: 560.0, 1: 520.0}.get(v, 500.0))
        self.assertEqual(res["settings"].get("--prefill-pipe"), "1536")
        self.assertEqual(sorted(set(reads)), sorted(set(CAL.PIPE_VALUES)))
        self.assertIn("pipe_sweep", res["report"])
        self.assertEqual(CAL.arg_value(CAL.apply(split, res["settings"]), "--prefill-pipe"), "1536")

    def test_prefill_pipe_prefers_smallest_chunk_within_tie_band(self):
        # 6144 is 0.4% faster than 768 (within 1.5% tie band): pick 768 so ~3k coding turns still pipeline
        split = BASE + ["--layer-split", "auto"]
        res, _ = self.run_with(lambda f, p, w: 50.0, base=split,
                               read=lambda v: {0: 500.0, 1: 520.0, 768: 600.0, 1536: 601.0, 3072: 601.5, 6144: 602.4}[v])
        self.assertEqual(res["settings"].get("--prefill-pipe"), "768")

    def test_prefill_pipe_noise_stays_off(self):
        # 2% faster evened out: below MIN_GAIN, so the engine default (off) stays
        res, _ = self.run_with(lambda f, p, w: 50.0, base=BASE + ["--layer-split", "auto"],
                               read=lambda v: 510.0 if v == 1 else 500.0)
        self.assertNotIn("--prefill-pipe", res["settings"])

    def test_prefill_pipe_must_win_every_round(self):
        # 1536 looks 12% faster in the sweep and the median, but one paired round reads slower: noise, it stays off
        calls = {}

        def read(v):
            calls[v] = calls.get(v, 0) + 1
            if v != 1536:
                return 500.0
            return [560.0, 560.0, 560.0, 480.0, 560.0, 560.0][min(calls[v], 6) - 1]
        res, _ = self.run_with(lambda f, p, w: 50.0, base=BASE + ["--layer-split", "auto"], read=read)
        self.assertNotIn("--prefill-pipe", res["settings"])
        self.assertEqual(len(res["report"]["pipe_confirm"]["1536"]), 3)

    def test_prefill_pipe_reads_the_same_text(self):
        # every read: the same stretch of text after a header of its own (only the chunks differ between values)
        tok = type("T", (), {"encode": lambda s, t, **k: [ord(c) for c in t]})()
        make = CAL.doc_prompt(tok)
        a, b = make(1, 300), make(2, 300)
        self.assertNotEqual(a[:40], b[:40])
        self.assertEqual(a[-320:], b[-320:])

    def test_prefill_pipe_only_on_a_layer_split(self):
        reads = []
        res, _ = self.run_with(lambda f, p, w: 50.0, read=lambda v: 600.0 if v == 1536 else 500.0, reads=reads)
        self.assertEqual(reads, [])
        self.assertNotIn("--prefill-pipe", res["settings"])
        self.assertIsNone(CAL.arg_value(CAL.apply(BASE + ["--prefill-pipe", "800"], {}), "--prefill-pipe"))

    def test_prefill_pipe_follows_the_engines_stage_count(self):
        reads = []

        class OneStage(FakeEngine):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.info["prefill_stages"] = 1
        res = CAL.measure(BASE + ["--layer-split", "auto"], [[1, 2, 3]] * 2,
                          lambda a: OneStage(a, lambda f, p, w: 50.0, 6, None, None,
                                             lambda v: 600.0 if v == 1536 else 500.0, reads),
                          say=lambda *_: None, long_prompt=lambda i, n: [1] * n)
        self.assertEqual(reads, [])
        self.assertNotIn("--prefill-pipe", res["settings"])

    def test_defaults_kept_when_flat(self):
        res, _ = self.run_with(lambda f, p, w: 50.0)
        self.assertEqual(res["settings"], {})

    def test_measure_reports_bounded_stages_and_stops_between_samples(self):
        events = []
        stopped = threading.Event()

        def progress(stage, completed, total):
            events.append((stage, completed, total))
            if stage == "pcie_share" and completed == 1:
                stopped.set()

        with self.assertRaises(CAL.CalibrationCancelled):
            CAL.measure(BASE, [[1, 2, 3]] * 2,
                        lambda args: FakeEngine(args, lambda *_: 50.0),
                        say=lambda *_: None, progress=progress, cancel_event=stopped)
        self.assertIn(("loading", 1, 1), events)
        grid_len = len(sorted(set(CAL.PCIE_FRACS) | {0.55}))
        self.assertIn(("pcie_share", 1, grid_len * CAL.PCIE_SWEEP_ROUNDS), events)
        self.assertNotIn("draft_floor", [stage for stage, _, _ in events])

    def test_active_generation_receives_shared_cancel_event(self):
        stopped = threading.Event()
        seen = []

        class Engine:
            def generate(self, ids, max_new, sampling, cancel):
                seen.append(cancel)
                cancel.set()
                yield None

        session = CAL.Session(Engine(), [[1, 2, 3]], stopped)
        with self.assertRaises(CAL.CalibrationCancelled):
            session.rate()
        self.assertEqual(seen, [stopped])

    def test_successful_sweep_covers_every_progress_stage(self):
        events = []
        CAL.measure(BASE, [[1, 2, 3]] * 2,
                    lambda args: FakeEngine(args, lambda *_: 50.0),
                    say=lambda *_: None, progress=lambda *item: events.append(item))
        stages = list(dict.fromkeys(stage for stage, _, _ in events))
        self.assertEqual(stages, ["loading", "pcie_share", "draft_floor", "confirmation",
                                  "cpu_workers", "expert_tier"])
        for stage in stages:
            readings = [(done, total) for current, done, total in events if current == stage]
            self.assertEqual(readings[0][0], 0)
            self.assertEqual(readings[-1][0], readings[-1][1])
            self.assertTrue(all(before[0] <= after[0] and before[1] == after[1]
                                for before, after in zip(readings, readings[1:])))

    def test_small_gain_is_noise(self):
        # 2% better at pcie 0.25: below MIN_GAIN, so the default stays
        res, _ = self.run_with(lambda f, p, w: 51.0 if abs(f - 0.25) < 1e-6 else 50.0)
        self.assertEqual(res["settings"], {})

    def test_finds_pcie_and_min_p_independently(self):
        def speed(f, p, w):
            return 50.0 + (10.0 if abs(f - 0.15) < 1e-6 else 0.0) + (5.0 if abs(p - 0.7) < 1e-6 else 0.0)
        res, _ = self.run_with(speed)
        self.assertEqual(res["settings"].get("--pcie-frac"), "0.15")
        self.assertEqual(res["settings"].get("--spec-min-p"), "0.70")
        self.assertNotIn("--pool-workers", res["settings"])

    def test_min_p_cannot_smuggle_bad_pcie_frac(self):
        # spec_min_p=0.70 is genuinely +10% faster, while pcie=0.00 is +1.5% in Spec-OFF but -5% in Spec-ON:
        # unbundled confirmation must keep --spec-min-p 0.70 and REJECT --pcie-frac 0.00
        def speed(f, p, w):
            base = 50.0
            if abs(p - 1.0) < 1e-6:
                return base * (1.02 if abs(f - 0.0) < 1e-6 else 1.0)
            if abs(p - 0.7) < 1e-6:
                base *= 1.10
            if abs(f - 0.0) < 1e-6:
                base *= 0.95
            return base
        res, _ = self.run_with(speed)
        self.assertEqual(res["settings"].get("--spec-min-p"), "0.70")
        self.assertNotIn("--pcie-frac", res["settings"])

    def test_no_spec_mode_skips_min_p_and_confirms_pcie_under_spec_off(self):
        # Under Spec-OFF, pcie=0.00 is +10% faster (even though Spec-ON would be slower): --no-spec keeps 0.00
        def speed(f, p, w):
            if abs(p - 1.0) < 1e-6:
                return 55.0 if abs(f - 0.0) < 1e-6 else 50.0
            return 45.0 if abs(f - 0.0) < 1e-6 else 50.0
        res, _ = self.run_with(speed, no_spec=True)
        self.assertEqual(res["settings"], {"--pcie-frac": "0.00"})
        self.assertEqual(res["report"]["min_p_skipped"], "no_spec")
        self.assertIn("pcie_confirm", res["report"])

    def test_dflash2_skips_min_p_sweep(self):
        res, _ = self.run_with(lambda f, p, w: 50.0, drafting="dflash2")
        self.assertEqual(res["report"]["min_p_skipped"], "drafting=dflash2")
        self.assertNotIn("min_p_sweep", res["report"])

    def test_100pct_resident_skips_pcie_workers_and_adapt_in_one_start(self):
        # 100% resident (e.g. 2x R9700 64 GB: expert_slots == experts): 1 engine start total, skips pcie/workers/adapt
        split = BASE + ["--layer-split", "auto"]
        res, starts = self.run_with(lambda f, p, w: 60.0, base=split, hit_pct=100.0, extra_workers=(4,),
                                    read=lambda v: 600.0 if v == 768 else 500.0)
        self.assertEqual(len(starts), 1)
        self.assertEqual(res["settings"], {"--prefill-pipe": "768"})
        self.assertIn("pcie_skipped", res["report"])
        self.assertIn("workers_skipped", res["report"])
        self.assertIn("adapt_skipped", res["report"])

    def test_zero_lookups_with_partial_expert_slots_does_not_skip(self):
        # SYCL DFlash2 emits hits=0, lookups=0 even when expert_slots < experts (e.g. 11445/24576):
        # must NOT falsely treat as 100% resident or skip pcie_frac/adapt.
        class PartialZeroLookups(FakeEngine):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.info.update(expert_slots=11445, experts=24576, drafting="dflash2")
                self.hit_pct = 100.0   # forces hits=0, lookups=0 in generate()
        res = CAL.measure(BASE, [[1, 2, 3]] * 2,
                          lambda a: PartialZeroLookups(a, lambda f, p, w: 60.0 if abs(f - 0.15) < 1e-6 else 50.0),
                          say=lambda *_: None)
        self.assertNotIn("pcie_skipped", res["report"])
        self.assertNotIn("adapt_skipped", res["report"])
        self.assertEqual(res["settings"].get("--pcie-frac"), "0.15")

    def test_homogeneous_cpu_skips_workers_but_hybrid_abba_confirms(self):
        # Homogeneous single-socket CPU (extra_workers=()): skips worker restarts
        res_hom, starts_hom = self.run_with(lambda f, p, w: 60.0 if w == 3 else 50.0, workers=6, extra_workers=())
        self.assertNotIn("--pool-workers", res_hom["settings"])
        self.assertIn("workers_skipped", res_hom["report"])
        # Hybrid P+E CPU (extra_workers=(3,)): ABBA confirms 3 workers (+20% > 6% gate)
        res_hyb, starts_hyb = self.run_with(lambda f, p, w: 60.0 if w == 3 else 50.0, workers=6, extra_workers=(3,))
        self.assertEqual(res_hyb["settings"].get("--pool-workers"), "3")
        self.assertIn("6_confirm", res_hyb["report"]["workers"])
        # Start 1 + default + cand + ABBA confirm + adapt(default, 160)
        self.assertEqual(len(starts_hyb), 1 + 3 + 2)
        self.assertEqual(CAL.arg_value(starts_hyb[0], "--spec-min-p"), "0.5")

    def test_worker_abba_rejects_drift_when_a2_overlaps(self):
        # Simulated upward drift: a1=50, cand=55 (+10%), a2=56 -> cand overlaps a2 -> rejected!
        call_n = {"n": 0}

        def start(args):
            call_n["n"] += 1
            w = CAL.arg_value(args, "--pool-workers")
            if w == "3":
                spd = 55.0
            elif call_n["n"] >= 4:   # a2 confirm restart
                spd = 56.0
            else:
                spd = 50.0
            return FakeEngine(args, lambda f, p, _w, _s=spd: _s, 6, hit_pct=70.0)
        res = CAL.measure(BASE, [[1, 2, 3]] * 2, start, say=lambda *_: None, extra_workers=(3,))
        self.assertNotIn("--pool-workers", res["settings"])

    def test_a_failed_restart_keeps_the_measurements_1337(self):
        n = {"starts": 0}

        def start(args):
            n["starts"] += 1
            if n["starts"] > 1:
                raise RuntimeError("the engine exited before it was ready: cudaMalloc failed (213 MiB free)")
            return FakeEngine(args, lambda f, p, w: 80.0 if abs(f - 0.70) < 1e-6 else 50.0, 6)
        said = []
        res = CAL.measure(BASE, [[1, 2, 3]] * 2, start, say=said.append, extra_workers=(3,))
        self.assertEqual(res["settings"].get("--pcie-frac"), "0.70")        # Start 1 survived
        self.assertGreater(len(res["report"]["failed_starts"]), 1)
        self.assertTrue(any("did not start" in x and "cudaMalloc" in x for x in said))
        self.assertEqual(res["report"]["workers"], {})
        self.assertEqual(res["report"]["adapt"], {})

    def test_one_failing_worker_count_only_drops_that_candidate_1337(self):
        def start(args):
            if CAL.arg_value(args, "--pool-workers") == "3":
                raise RuntimeError("out of memory")
            return FakeEngine(args, lambda f, p, w: 60.0 if w == 2 else 50.0, 6)
        res = CAL.measure(BASE, [[1, 2, 3]] * 2, start, say=lambda *_: None, extra_workers=(3, 2))
        self.assertEqual(res["settings"].get("--pool-workers"), "2")
        self.assertEqual(list(res["report"]["failed_starts"]), ["3 workers"])

    def test_adaptive_tier_low_and_high_coverage(self):
        # Low coverage: 160 swaps is +10% faster -> ABBA confirms and keeps 1/160/0.97
        res, _ = self.run_with(lambda f, p, w: 50.0, adapt={"160": 1.10}, hit_pct=60.0)
        self.assertEqual([res["settings"].get(f) for f in CAL.ADAPT_FLAGS], ["1", "160", "0.97"])
        self.assertIn("default_confirm", res["report"]["adapt"])
        # +2% is noise -> default kept
        flat, _ = self.run_with(lambda f, p, w: 50.0, adapt={"160": 1.02}, hit_pct=60.0)
        self.assertFalse(any(f in flat["settings"] for f in CAL.ADAPT_FLAGS))
        # High coverage (90%): reuses Start 1 adapt=0 as a screen, only 1 extra restart for default (2 total starts when flat!)
        hi_flat, hi_starts = self.run_with(lambda f, p, w: 50.0, adapt={"0": 1.00}, hit_pct=90.0)
        self.assertEqual(len(hi_starts), 2)
        self.assertNotIn("--adapt-every", hi_flat["settings"])
        # High coverage where adapt=0 is +10% faster -> remeasures adapt=0 between defaults (true A1 -> B -> A2 bracket)
        hi_win, hi_win_starts = self.run_with(lambda f, p, w: 50.0, adapt={"0": 1.10}, hit_pct=90.0)
        self.assertEqual(hi_win["settings"].get("--adapt-every"), "0")
        self.assertIn("0_screen", hi_win["report"]["adapt"])
        self.assertEqual([CAL.arg_value(a, "--adapt-every") for a in hi_win_starts[-3:]], [None, "0", None])
        # >=97% hit: skips adapt completely (1 start total)
        skip_res, skip_starts = self.run_with(lambda f, p, w: 50.0, adapt={"0": 1.20}, hit_pct=97.5)
        self.assertEqual(len(skip_starts), 1)
        self.assertIn("adapt_skipped", skip_res["report"])

    def test_high_coverage_fast_first_start_does_not_select_adapt_zero(self):
        # One-off fast first launch (105 on launch 1, 100 on all later launches) at 90% hit rate:
        # Start 1 screens > default, triggers a fresh bracketed adapt=0 restart (100), which fails against default -> rejected
        starts = []

        def start(args):
            spd = 105.0 if len(starts) == 0 else 100.0
            return FakeEngine(args, lambda f, p, w, _s=spd: _s, 6, starts=starts, hit_pct=90.0)
        res = CAL.measure(BASE, [[1, 2, 3]] * 2, start, say=lambda *_: None)
        self.assertNotIn("--adapt-every", res["settings"])
        self.assertIn("0_screen", res["report"]["adapt"])
        self.assertEqual(res["report"]["adapt"]["0_screen"], [105.0, 105.0, 105.0])
        self.assertEqual(res["report"]["adapt"]["default"], [100.0, 100.0, 100.0])
        self.assertEqual(res["report"]["adapt"]["0"], [100.0, 100.0, 100.0])
        self.assertEqual([CAL.arg_value(a, "--adapt-every") for a in starts], ["0", None, "0"])

    def test_engine_death_during_tier_measurement_falls_back_to_80(self):
        # 160-swap candidate dies mid-measurement (#267): falls back to 80 (+10%) which ABBA confirms
        res, _ = self.run_with(lambda f, p, w: 50.0, adapt={"80": 1.10}, dies=("160",), hit_pct=60.0)
        self.assertEqual(res["settings"].get("--adapt-swaps"), "80")
        self.assertIn("1/80/0.97", res["report"]["adapt"])
        self.assertIn("the expert tier 1/160/0.97", res["report"]["failed_starts"])

    def test_engine_death_during_a_worker_measurement_keeps_the_run(self):
        res, _ = self.run_with(lambda f, p, w: 50.0, workers=6, dies=("4",), extra_workers=(4, 3))
        self.assertNotIn("--pool-workers", res["settings"])
        self.assertEqual(sorted(int(k) for k in res["report"]["workers"]), [3, 6])
        self.assertIn("4 workers", res["report"]["failed_starts"])
        self.assertIn("default", res["report"]["adapt"])

    def test_old_calibration_is_the_baseline_reset(self):
        base = CAL.apply(BASE, {"--pcie-frac": "0.20", "--pool-workers": "3", "--spec-min-p": "0.70"})
        _, starts = self.run_with(lambda f, p, w: 50.0, base=base)
        self.assertIsNone(CAL.arg_value(starts[0], "--pcie-frac"))
        self.assertIsNone(CAL.arg_value(starts[0], "--pool-workers"))
        self.assertEqual(CAL.arg_value(starts[0], "--spec-min-p"), "0.5")

    def test_sh_stream_auto_on_rdna2_and_opt_in_on_rdna3_rdna4(self):
        def run_case(bonus, hip=True, test_sh_stream=False, gpu_arch=""):
            starts, envs = [], []

            def start(args, env=None):
                envs.append(dict(env or {}))
                fork = (env or {}).get(CAL.SH_STREAM) == "1"
                return FakeEngine(args, lambda f, p, w: 50.0 * (bonus if fork else 1.0), 6, starts)
            res = CAL.measure(BASE, [[1, 2, 3]] * 2, start, say=lambda *_: None, hip=hip,
                              test_sh_stream=test_sh_stream, gpu_arch=gpu_arch)
            return res, starts, envs
        # RDNA 3/4 (gfx11xx/gfx12xx): skipped by default to save 2 restarts
        for arch in ("gfx1100", "gfx1151", "gfx1201"):
            skipped, _, envs_sk = run_case(1.50, hip=True, test_sh_stream=False, gpu_arch=arch)
            self.assertEqual(skipped["env"], {})
            self.assertIn("sh_stream_skipped", skipped["report"])
            self.assertTrue(all(e == {} for e in envs_sk))
        # Explicit --test-sh-stream overrides skip on gfx11/gfx12
        forced, _, _ = run_case(1.08, hip=True, test_sh_stream=True, gpu_arch="gfx1100")
        self.assertEqual(forced["env"], {CAL.SH_STREAM: "1"})
        # RDNA 2 (gfx1030, #1272): auto-tested even without --test-sh-stream
        res, starts, envs = run_case(1.08, hip=True, test_sh_stream=False, gpu_arch="gfx1030")
        self.assertEqual(res["env"], {CAL.SH_STREAM: "1"})
        self.assertEqual(envs[-2:], [{CAL.SH_STREAM: "0"}, {CAL.SH_STREAM: "1"}])
        self.assertEqual(starts[-1], starts[-2])
        self.assertGreater(res["report"]["tok_s"], 52.0)
        # +2% is noise -> explicit 0
        flat, _, _ = run_case(1.02, hip=True, test_sh_stream=False, gpu_arch="gfx1030")
        self.assertEqual(flat["env"], {CAL.SH_STREAM: "0"})
        # Slower -> explicit 0
        slower, _, _ = run_case(0.80, hip=True, test_sh_stream=False, gpu_arch="gfx1030")
        self.assertEqual(slower["env"], {CAL.SH_STREAM: "0"})
        # CUDA: never runs even if flag set
        cuda, _, envs = run_case(1.50, hip=False, test_sh_stream=True)
        self.assertEqual(cuda["env"], {})
        self.assertNotIn("sh_stream", cuda["report"])

    def test_a_failed_fork_start_keeps_the_default(self):
        def start(args, env=None):
            if (env or {}).get(CAL.SH_STREAM) == "1":
                raise RuntimeError("out of memory")
            return FakeEngine(args, lambda f, p, w: 50.0, 6)
        res = CAL.measure(BASE, [[1, 2, 3]] * 2, start, say=lambda *_: None, hip=True, gpu_arch="gfx1030")
        self.assertEqual(res["env"], {CAL.SH_STREAM: "0"})
        self.assertIn(f"{CAL.SH_STREAM}=1", res["report"]["failed_starts"])

    def test_engine_death_during_a_fork_measurement_keeps_the_run(self):
        def start(args, env=None):
            e = FakeEngine(args, lambda f, p, w: 50.0, 6)
            if (env or {}).get(CAL.SH_STREAM) == "1":
                e.dies = True
            return e
        res = CAL.measure(BASE, [[1, 2, 3]] * 2, start, say=lambda *_: None, hip=True, gpu_arch="gfx1030")
        self.assertEqual(res["env"], {CAL.SH_STREAM: "0"})
        self.assertEqual(list(res["report"]["sh_stream"]), ["0"])
        self.assertIn(f"{CAL.SH_STREAM}=1", res["report"]["failed_starts"])

    def test_apply_env(self):
        old = {"STRATA_ROCBLAS_TUNING": "tools/hip", CAL.SH_STREAM: "1"}
        self.assertEqual(CAL.apply_env(old, {}), {"STRATA_ROCBLAS_TUNING": "tools/hip"})
        self.assertEqual(CAL.apply_env({"X": "1"}, {CAL.SH_STREAM: "1"}), {"X": "1", CAL.SH_STREAM: "1"})
        self.assertEqual(CAL.apply_env(None, None), {})

    def test_apply(self):
        a = CAL.apply(BASE, {"--pcie-frac": "0.35", "--pool-workers": "4"})
        self.assertEqual(CAL.arg_value(a, "--pcie-frac"), "0.35")
        self.assertEqual(CAL.arg_value(a, "--pool-workers"), "4")
        self.assertEqual(CAL.arg_value(a, "--spec-min-p"), "0.5")
        b = CAL.apply(a, {})
        self.assertIsNone(CAL.arg_value(b, "--pcie-frac"))
        self.assertIsNone(CAL.arg_value(b, "--pool-workers"))
        self.assertEqual(b.count("--spec-min-p"), 1)

    def test_engine_args_are_the_servers(self):
        helper = {"args": BASE + ["--expert-cache-device1", "1800"], "gpu": [0], "env": {"CUDA_VISIBLE_DEVICES": "0,1"}}
        self.assertEqual(CAL.engine_args(helper), helper["args"])
        self.assertEqual(CAL.engine_args({"args": BASE, "gpu": 1}), BASE)
        self.assertEqual(CAL.engine_args({"args": BASE, "gpu": [0, 2]}), BASE + ["--layer-split", "auto"])
        self.assertEqual(CAL.engine_args({"args": BASE, "gpu": "0,2", "layer_split": "18"}),
                         BASE + ["--layer-split", "18"])
        self.assertEqual(CAL.engine_args({"args": BASE, "gpu": [0, 1], "split_skip_if_fits": True}),
                         BASE + ["--layer-split", "auto", "--split-skip-if-fits"])
        own = BASE + ["--layer-split", ""]
        self.assertEqual(CAL.engine_args({"args": own, "gpu": [0, 1]}), own)

    def test_engine_args_name_the_engine_program_5720(self):
        # #5720: the drafter pack follows the engine program (a selector-Q4 pack only for a program that reads it,
        # strata_control/drafting.py pack_path); the calibration must pass the program as the server does, or its
        # sweep engines start with another pack than the server's
        from serve import server
        seen = []

        def fake_apply(shaped, **kw):
            seen.append(kw.get("engine"))
            pack = "q4_0-selq4.pack" if kw.get("engine") else "q4_0.pack"
            shaped["args"] = shaped["args"] + ["--draft", "dflash2", "--draft-model", pack]
            return mock.Mock(note=None, flags=[], drafter="dflash2")

        cfg = {"args": list(BASE), "exe": "/opt/strata/engine/strata", "drafting": "dflash2"}
        with mock.patch.object(server.drafting, "apply", side_effect=fake_apply), \
                mock.patch.object(server.drafting, "detect_hardware", return_value=("cuda", ["120"])):
            want = server.engine_args(dict(cfg), cfg["exe"])
            got = CAL.engine_args(dict(cfg))
        self.assertEqual(seen, [cfg["exe"], cfg["exe"]])
        self.assertEqual(got, want)
        self.assertEqual(CAL.arg_value(got, "--draft-model"), "q4_0-selq4.pack")

    def test_run_measures_with_the_servers_args(self):
        with tempfile.TemporaryDirectory() as d:
            tok = Path(d)
            (tok / "vocab.json").write_text(json.dumps({"a": 0, "b": 1}))
            (tok / "merges.txt").write_text("")
            (tok / "token_type.json").write_text(json.dumps([1, 1]))
            seen = []
            saved = CAL.measure
            CAL.measure = lambda args, ids_list, start_engine, say=print, extra=(), long_prompt=None, hip=False, **kw: (
                seen.append((args, hip, kw.get("no_spec", False))) or {})
            fake = type("ST", (), {"Tokenizer": lambda *a: type("T", (), {"encode": lambda s, t, **k: [0]})()})
            try:
                with mock.patch.dict(sys.modules, {"strata_tokenizer": fake}):
                    CAL.run({"tokenizer": d, "args": list(BASE), "gpu": [0]}, start_engine=lambda a: None)
                    CAL.run({"tokenizer": d, "args": list(BASE), "gpu": [0], "backend": "hip"},
                            start_engine=lambda a: None, no_spec=True)
            finally:
                CAL.measure = saved
        self.assertEqual(seen, [(BASE, False, False), (BASE, True, True)])

    def test_engine_error(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata-x.log"
            log.write_text("strata generate: an old error\n", encoding="utf-8")
            since = log.stat().st_size
            with open(log, "a", encoding="utf-8") as f:
                f.write("loading ...\nstrata generate: --expert-cache-remote with a layer split needs a GPU that runs "
                        "no stage (2 visible, 2 used by the split)\n\n")
            self.assertEqual(CAL.engine_error(str(log), since), "strata generate: --expert-cache-remote with a layer "
                             "split needs a GPU that runs no stage (2 visible, 2 used by the split)")
            with open(log, "a", encoding="utf-8") as f:
                f.write("Segmentation fault\n")
            self.assertIn("--expert-cache-remote", CAL.engine_error(str(log), since))
            self.assertEqual(CAL.engine_error(str(log), log.stat().st_size), None)
            self.assertIsNone(CAL.engine_error(None))
            self.assertIsNone(CAL.engine_error(str(Path(d) / "missing.log")))

    def test_worker_candidates(self):
        self.assertEqual(CAL.worker_candidates(6), [6, 4, 3, 2])
        self.assertEqual(CAL.worker_candidates(23), [23, 15, 12, 6])
        self.assertEqual(CAL.worker_candidates(23, (7,)), [23, 15, 12, 6, 7])
        self.assertEqual(CAL.worker_candidates(35, (17,)), [35, 23, 18, 9, 17])
        self.assertEqual(CAL.worker_candidates(6, (6, 1, 9)), [6, 4, 3, 2])
        self.assertEqual(CAL.worker_candidates(3), [3, 2])
        self.assertEqual(CAL.worker_candidates(1), [1])

    def test_pick(self):
        self.assertEqual(CAL.pick({"a": [50, 51, 49], "b": [53, 52, 60]}, "a"), "b")
        self.assertEqual(CAL.pick({"a": [50, 51, 49], "b": [51, 51.5, 51]}, "a"), "a")
        self.assertEqual(CAL.pick({}, "a"), "a")


class VisionLifetime(unittest.TestCase):
    def run_case(self, gpu=True, failure=None, custom=False, vision=None, top=None):
        events, instances, engines = [], [], []
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "vocab.json").write_text(json.dumps({"a": 0}))
            (root / "merges.txt").write_text("")
            (root / "token_type.json").write_text(json.dumps([1]))
            cfg = {"exe": "engine", "args": list(BASE), "tokenizer": d,
                   "cwd": str(root / "cwd"), "log": str(root / "calibration.log")}
            if gpu is not None:
                cfg["vision"] = {"exe": "vision-bin", "model": "weights/model.gguf",
                                 "mmproj": "weights/projector.gguf", "gpu": gpu, **(vision or {})}
            cfg.update(top or {})
            env = {"CUDA_VISIBLE_DEVICES": "2"}
            vision_env = {"CUDA_VISIBLE_DEVICES": "2", "VISION": "1"}

            class Encoder:
                def __init__(self, config, log=None, env=None):
                    self.config, self.log, self.env = config, log, env
                    self.alive = True
                    instances.append(self)
                    events.append("vision")
                    if failure == "vision":
                        raise RuntimeError("vision initialization failed")

                def shutdown(self):
                    self.alive = False
                    events.append("shutdown")

            def engine(exe, args, **kwargs):
                engines.append((exe, args, kwargs))
                events.append("engine")
                if gpu is not None and not custom:
                    self.assertTrue(instances and instances[0].alive, "configured vision must stay resident")
                if failure == "engine":
                    raise RuntimeError("engine initialization failed")
                return object()

            def measure(args, ids, start_engine, say, extra, long_prompt, hip=False, **kw):
                start_engine(args)
                start_engine(args)
                if failure == "measure":
                    raise RuntimeError("measurement failed")
                return {"settings": {}, "report": {}}

            server = type("Server", (), {"StrataEngine": engine, "Vision": Encoder,
                "child_env": lambda c: env, "vision_env": lambda c, e: vision_env,
                "engine_args": lambda c, exe=None: c["args"]})
            tokenizer = type("ST", (), {"Tokenizer": lambda *a: type("T", (), {"encode": lambda s, t, **k: [0]})()})
            with mock.patch.dict(sys.modules, {"serve.server": server, "strata_tokenizer": tokenizer}), \
                 mock.patch.object(CAL, "measure", measure), mock.patch.object(CAL, "host_worker_extras", return_value=[]):
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "failed"):
                        CAL.run(cfg)
                else:
                    self.assertEqual(CAL.run(cfg, start_engine=(lambda a: engine("external", a)) if custom else None),
                                     {"settings": {}, "report": {}})
            if gpu is not None and not custom:
                self.assertEqual(len(instances), 1)
                self.assertTrue(instances[0].log.closed)
                if failure != "vision":
                    self.assertFalse(instances[0].alive)
                    self.assertEqual(events[-1], "shutdown")
                    for key in ("exe", "model", "mmproj"):
                        self.assertEqual(instances[0].config[key], str(Path(cfg["cwd"]) / cfg["vision"][key]))
                    self.assertEqual(instances[0].env, vision_env)
                    for _, _, kwargs in engines:
                        self.assertEqual(kwargs["env"], env)
                        self.assertEqual(kwargs["cwd"], cfg["cwd"])
                if failure == "vision":
                    self.assertFalse(engines)
            else:
                self.assertFalse(instances)
            return events, instances

    def test_gpu_encoder_stays_resident_through_restarts(self):
        self.assertEqual(self.run_case()[0], ["vision", "engine", "engine", "shutdown"])

    def test_cpu_vision_uses_the_same_lifetime(self):
        self.assertEqual(self.run_case(gpu=False)[0], ["vision", "engine", "engine", "shutdown"])

    def test_text_configuration_does_not_start_an_encoder(self):
        self.assertEqual(self.run_case(gpu=None)[0], ["engine", "engine"])

    def test_failed_engine_and_measurement_release_vision(self):
        for failure in ("engine", "measure"):
            with self.subTest(failure=failure):
                self.run_case(failure=failure)

    def test_failed_vision_closes_log_and_never_starts_engine(self):
        self.run_case(failure="vision")

    def test_elastic_follows_the_servers_vram_elastic_rule(self):
        _, instances = self.run_case(vision={"elastic": True})
        self.assertIs(instances[0].config["elastic"], False)
        _, instances = self.run_case(vision={"elastic": True}, top={"vram_elastic": True})
        self.assertIs(instances[0].config["elastic"], True)

    def test_supplied_factory_keeps_its_own_resource_lifetime(self):
        self.assertEqual(self.run_case(custom=True)[0], ["engine", "engine"])


class SetupIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = {k: os.environ.get(k) for k in ("APPDATA", "XDG_CONFIG_HOME")}
        os.environ["APPDATA"] = self.tmp.name
        os.environ["XDG_CONFIG_HOME"] = self.tmp.name
        import setup as S
        self.S = S
        self.saved = (S.gpu_info, S.cpu_info, S.ram_gb, CAL.run)
        S.gpu_info = lambda pick=None: {"name": "RTX Test", "vram_gb": 12.0, "arch": "120", "count": 1, "index": 0}
        S.cpu_info = lambda: ("Test CPU", True, True)
        S.ram_gb = lambda: 64.0

    def tearDown(self):
        self.S.gpu_info, self.S.cpu_info, self.S.ram_gb, CAL.run = self.saved
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_calibrate_config_writes_and_remembers(self):
        cfg_path = Path(self.tmp.name) / "strata-q2_0.json"
        cfg = {"exe": "x", "args": list(BASE), "model_name": "qwen3.8-flash-next-q2_0"}
        cfg_path.write_text(json.dumps(cfg))
        CAL.run = lambda c, say=print, start_engine=None: {"settings": {"--pcie-frac": "0.20"}, "report": {"tok_s": 61.2}}
        self.assertTrue(self.S.calibrate_config(cfg_path))
        written = json.loads(cfg_path.read_text())
        self.assertEqual(CAL.arg_value(written["args"], "--pcie-frac"), "0.20")
        saved = self.S.saved_calibration(written)
        self.assertEqual(saved["settings"], {"--pcie-frac": "0.20"})
        # another model on the same PC has no calibration yet
        self.assertIsNone(self.S.saved_calibration({**written, "model_name": "swift-iq2_xs"}))
        # another context size is another key (its KV cache changes the expert cache)
        other = dict(written, args=CAL.with_arg(written["args"], "--max-context", "131072"))
        self.assertIsNone(self.S.saved_calibration(other))

    def test_calibrate_config_writes_the_env_choice(self):
        # HIP: the measured engine variable goes into the config's "env" and the settings file; a re-run that finds it
        # no longer faster removes it again, and leaves the config's other variables alone
        cfg_path = Path(self.tmp.name) / "strata-iq3_s.json"
        cfg = {"exe": "x", "args": list(BASE), "model_name": "m", "backend": "hip", "env": {"STRATA_ROCBLAS_TUNING": "t"}}
        cfg_path.write_text(json.dumps(cfg))
        CAL.run = lambda c, say=print, start_engine=None: {"settings": {}, "env": {CAL.SH_STREAM: "1"}, "report": {"tok_s": 70.1}}
        self.assertTrue(self.S.calibrate_config(cfg_path))
        written = json.loads(cfg_path.read_text())
        self.assertEqual(written["env"], {"STRATA_ROCBLAS_TUNING": "t", CAL.SH_STREAM: "1"})
        self.assertEqual(self.S.saved_calibration(written)["env"], {CAL.SH_STREAM: "1"})
        CAL.run = lambda c, say=print, start_engine=None: {"settings": {}, "env": {}, "report": {"tok_s": 65.0}}
        self.assertTrue(self.S.calibrate_config(cfg_path))
        self.assertEqual(json.loads(cfg_path.read_text())["env"], {"STRATA_ROCBLAS_TUNING": "t"})

    def test_failed_calibration_keeps_defaults(self):
        cfg_path = Path(self.tmp.name) / "strata-q2_0.json"
        cfg_path.write_text(json.dumps({"exe": "x", "args": list(BASE), "model_name": "m"}))

        def boom(*a, **k):
            raise RuntimeError("the engine exited before it was ready")
        CAL.run = boom
        self.assertFalse(self.S.calibrate_config(cfg_path))
        self.assertEqual(json.loads(cfg_path.read_text())["args"], BASE)
        self.assertIsNone(self.S.saved_calibration({"args": BASE, "model_name": "m"}))

    def test_failed_calibration_says_the_engines_reason(self):
        # #447: the engine's last error line is printed, and the --calibrate run repeats the failure before it starts
        import contextlib
        import io
        log = Path(self.tmp.name) / "strata-q2_0.log"
        log.write_text("strata generate: an error of an earlier start\n", encoding="utf-8")
        cfg_path = Path(self.tmp.name) / "strata-q2_0.json"
        cfg_path.write_text(json.dumps({"exe": "x", "args": list(BASE), "model_name": "m", "log": str(log)}))

        def boom(*a, **k):
            with open(log, "a", encoding="utf-8") as f:
                f.write("strata generate: --expert-cache-remote with a layer split needs a GPU that runs no stage\n")
            raise RuntimeError(f"the engine exited before it was ready (see {log})")
        CAL.run = boom
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertFalse(self.S.calibrate_config(cfg_path))
        self.assertIn("the engine said: strata generate: --expert-cache-remote with a layer split", out.getvalue())
        self.assertNotIn("an earlier start", out.getvalue())
        out = io.StringIO()
        with mock.patch.object(self.S, "ROOT", Path(self.tmp.name)), \
                mock.patch.object(self.S, "data_folder", lambda d, *a, **k: (Path(self.tmp.name) / "data", [])), \
                mock.patch.object(self.S, "update_installed_engine", lambda *a: None), \
                mock.patch.object(sys, "argv", ["setup.py", "--calibrate", "--no-start"]), \
                contextlib.redirect_stdout(out):
            self.assertEqual(self.S.main(), 0)
        self.assertIn("this PC is NOT tuned: the tuning failed (the reason is above); the model keeps the default "
                      "settings", out.getvalue())


class ComponentExeResolution(unittest.TestCase):
    def test_run_resolves_component_references_for_engine_vision_and_args(self):
        from strata_control import engine_component
        expanded, started, visions, arg_exes = [], [], [], []

        def fake_expand(ref, cfg=None, **_):
            expanded.append(ref)
            return "/resolved/strata-vision" if "vision" in ref else "/resolved/strata"

        class FakeVision:
            def __init__(self, vcfg, **_):
                visions.append(vcfg["exe"])

            def shutdown(self):
                pass

        def fake_engine(exe, args, **_):
            started.append(exe)
            return object()

        def fake_engine_args(cfg, exe=None):
            arg_exes.append(exe)
            return list(cfg["args"])

        server = type("Server", (), {"StrataEngine": staticmethod(fake_engine), "Vision": FakeVision,
                                     "child_env": staticmethod(lambda c: {}), "vision_env": staticmethod(lambda c, e: {}),
                                     "engine_args": staticmethod(fake_engine_args)})
        tokenizer = type("ST", (), {"Tokenizer": lambda *a: type("T", (), {"encode": lambda s, t, **k: [0]})()})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "vocab.json").write_text(json.dumps({"a": 0}))
            (root / "merges.txt").write_text("")
            (root / "token_type.json").write_text(json.dumps([1]))
            cfg = {"exe": "component:strata-engine", "args": list(BASE), "tokenizer": d, "cwd": d,
                   "vision": {"exe": "component:strata-engine/strata-vision", "model": "m.gguf", "mmproj": "v.gguf", "gpu": True}}
            with mock.patch.object(engine_component, "expand", side_effect=fake_expand), \
                    mock.patch.dict(sys.modules, {"serve.server": server, "strata_tokenizer": tokenizer}), \
                    mock.patch.object(CAL, "measure", lambda args, ids, se, *a, **k: se(args) and {"settings": {}, "report": {}}), \
                    mock.patch.object(CAL, "host_worker_extras", return_value=[]):
                CAL.run(cfg)
        self.assertEqual(expanded, ["component:strata-engine", "component:strata-engine/strata-vision"])
        self.assertEqual(started, ["/resolved/strata"])
        self.assertEqual(visions, ["/resolved/strata-vision"])
        self.assertEqual(arg_exes, ["/resolved/strata"])

    def test_engine_args_resolves_component_reference(self):
        from strata_control import engine_component
        from serve import server
        seen = []
        cfg = {"args": list(BASE), "exe": "component:strata-engine"}
        with mock.patch.object(engine_component, "expand", return_value="/resolved/strata") as exp, \
                mock.patch.object(server, "engine_args", side_effect=lambda c, exe=None: seen.append(exe) or list(c["args"])):
            CAL.engine_args(cfg)
        exp.assert_called_once_with("component:strata-engine", cfg)
        self.assertEqual(seen, ["/resolved/strata"])


if __name__ == "__main__":
    unittest.main()
