"""CPU fixtures for the paired Qwen4 profile benchmark. No model, driver or server required."""
import argparse
import copy
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import qwen4_pair as pair


def fixture(n=4, draft="mtp", sampling="greedy", block=None, rounds=2, prompt=2048):
    opts = argparse.Namespace(draft=draft, pack=draft == "dflash2", rounds=rounds, prompt=prompt,
                              tokens=8, sampling=sampling, require_exact=False)
    args = ["--max-context", str(pair.CONTEXT[n]), "--kv", "int8", "--kv-resident", "0", "--prefill", "256",
            "--pack", "target", "--native", "model.gguf", "--vram-reserve-mib", "128"]
    defaults = {"temperature": 1, "top_k": 20} if block is None else block
    spec = pair.workload(dict(parallel=n, args=args, sampling=defaults), opts)
    if n > 1:
        args += ["--batch", str(n), "--batch-groups", str(spec["groups"]["tensor"])]
    if draft == "mtp":
        args += ["--mtp", "mtp", "--spec", "2"] + (["--batch-mtp"] if n > 1 else [])
    elif draft == "none":
        args += ["--spec", "2", "--suffix-draft", "0"]
    else:
        args += ["--draft", "dflash2", "--spec", "6", "--draft-fallback", "none"]
    info = dict(context=spec["context"], kv="int8", kv_resident=0, prefill_cap=256,
                expert_slots=10240, expert_cache_mib=21056, experts=10240, drafting=draft, mtp_max=2 if draft == "mtp" else 6)
    if draft == "none":
        info.update(drafting="off", mtp_max=0)
    if n > 1:
        info.update(batch_slots=n, batch_groups=spec["groups"]["tensor"])
    log = ("draft layer loaded" if draft == "mtp" else "DFlash2 drafter on") + f": {n} slot drafters on CUDA0"
    return args, spec, info, log


def row(**kwargs):
    return {**dict(first=1, last=3, start=0, end=4, prompt_read=2048, reused=0, prompt_ms=500,
                   generated=8, finish="length", drafts_accepted=3, drafts_offered=4, digest="a"), **kwargs}


class Pair(unittest.TestCase):
    def test_profile_matches_engine_sampling_keys(self):
        from serve.server import StrataEngine

        for name in ("repeat_penalty", "repetition_penalty"):
            block = {"temperature": 0.75, "top_k": 20.0, name: 1.2, "repeat_last_n": 48, "seed": 42}
            _, spec, _, _ = fixture(sampling="profile", block=block)
            sampler = spec["sampler"]
            self.assertEqual(sampler, dict(temperature=0.75, top_k=20, repetition_penalty=1.2,
                                           penalty_last_n=48, seed=42))
            self.assertIs(type(sampler["top_k"]), int)
            keys = StrataEngine.sampling_keys(sampler).split()
            for key in ("temperature=0.75", "top_k=20", "penalty_repeat=1.2", "penalty_last_n=48", "seed=42"):
                self.assertIn(key, keys)

    def test_invalid_sampling(self):
        for updates in (dict(top_k=20.5), dict(top_k=65), dict(top_k=True), dict(top_p=0), dict(min_p=-1),
                        dict(temperature=float("nan")), dict(repeat_penalty=1.2, repetition_penalty=1.2),
                        dict(repetition_penalty=0), dict(repeat_last_n=3.5), dict(seed=0)):
            with self.subTest(updates=updates), self.assertRaises(pair.CheckError):
                fixture(sampling="profile", block={"temperature": 1, **updates})

    def test_profiles(self):
        for slots in (1, 4, 8):
            for draft in ("none", "mtp", "dflash2"):
                args, spec, info, log = fixture(slots, draft)
                layer = args + ["--layer-split", "22"]
                groups = dict(layer=1 if slots == 1 or draft == "dflash2" else 2,
                              tensor=1 if slots == 1 else 2)
                self.assertEqual(spec["groups"], groups)
                if slots > 1:
                    layer[layer.index("--batch-groups") + 1] = str(groups["layer"])
                with self.assertRaises(pair.CheckError):
                    pair.validate_args(layer, args, spec)
                args.append("--tensor-parallel")
                pair.validate_args(layer, args, spec)
                pair.ready(dict(info, batch_groups=groups["layer"]), log + " session [22, 40)", "layer", layer, spec)
                pair.ready(dict(info, tp_size=2, tp_transport="mapped-host"), log, "tensor", args, spec)
                if slots > 1 and draft == "dflash2":
                    with self.assertRaises(pair.CheckError):
                        pair.validate_args(args[:-1] + ["--layer-split", "22"], args, spec)

    def test_prepare_clears_profile_and_inherited_selector(self):
        from strata_control.split_engine import tensor_parallel_requested

        args, spec, _, _ = fixture(1)
        cfg = dict(args=args, env={"STRATA_EP2": "1"})
        opt = argparse.Namespace(exe=Path("strata.exe"), pack=None, draft="mtp")
        server = mock.Mock()
        inherited = {"STRATA_EP2": "1", "CUDA_VISIBLE_DEVICES": "0,1"}
        server.child_env.side_effect = lambda cfg, offline: {**inherited, **cfg["env"]}
        server.engine_args.side_effect = lambda cfg, exe, announce: (
            list(cfg["args"]) if tensor_parallel_requested(cfg, inherited) else cfg["args"] + ["--layer-split", "23"])
        plans, _ = pair.prepare(cfg, opt, spec, server, None, Path("."))
        self.assertEqual(plans["layer"], (args + ["--layer-split", "23"], {"CUDA_VISIBLE_DEVICES": "0,1"}))
        self.assertEqual(plans["tensor"], (args + ["--tensor-parallel"], {"CUDA_VISIBLE_DEVICES": "0,1"}))
        self.assertEqual(cfg["env"]["STRATA_EP2"], "1")

    def test_lengths_and_rounds(self):
        for rounds in (1, 3):
            spec = fixture(rounds=rounds, prompt=32768)[1]
            self.assertEqual((spec["rounds"], spec["prompt"]), (rounds, 32768))
        for overrides in (dict(rounds=0), dict(prompt=1023), dict(prompt=524288)):
            with self.assertRaises(pair.CheckError):
                fixture(**overrides)

    def test_undrafted(self):
        pair.summarize([row(drafts_accepted=0, drafts_offered=0)], 2048, 8, False, drafted=False)
        with self.assertRaises(pair.CheckError):
            pair.summarize([row()], 2048, 8, False, drafted=False)

    def test_fallback_or_drift_fails(self):
        args, spec, info, log = fixture()
        layer = args + ["--layer-split", "22"]
        args.insert(0, "--tensor-parallel")
        for changed in (args + ["--spec", "1"], args + ["--extra"], args[:-1]):
            with self.assertRaises(pair.CheckError):
                pair.validate_args(layer, changed, spec)
        info.update(tp_size=2, tp_transport="p2p")
        for key, value in dict(context=4096, batch_slots=3, batch_groups=1, experts=42, expert_slots=5000,
                               tp_size=1, tp_transport="unknown", drafting="off", kv_resident=5, mtp_max=0).items():
            with self.subTest(key=key), self.assertRaises(pair.CheckError):
                pair.ready({**info, key: value}, log, "tensor", args, spec)
        with self.assertRaises(pair.CheckError):
            pair.ready(info, "draft layer loaded", "tensor", args, spec)

    def test_completion_and_timing(self):
        result = pair.summarize([row(), row(first=2, last=5, end=6)], 2048, 8, False)
        self.assertEqual(result["pp"], 4096)
        self.assertEqual(result["tg"], 14 / 4)
        self.assertEqual(result["wall_tg"], 16 / 6)
        pair.summarize([row(prompt_read=4, reused=2044)], 2048, 8, True)
        for broken in (row(generated=7), row(finish="eos"), row(prompt_read=2047), row(first=3, last=4),
                       row(reused=2, prompt_read=2046), row(drafts_accepted=5)):
            with self.assertRaises(pair.CheckError):
                pair.summarize([row(), broken], 2048, 8, False)
        with self.assertRaises(pair.CheckError):
            pair.summarize([row()], 2048, 8, True)
        with self.assertRaises(pair.CheckError):
            pair.summarize([row(drafts_offered=0, drafts_accepted=0)], 2048, 8, False)

    def test_concurrent_streams(self):
        _, spec, _, _ = fixture()
        barrier = threading.Barrier(4)

        class Engine:
            last = row()

            @staticmethod
            def generate(ids, count, sampler, cancel):
                yield ids[0]
                barrier.wait(timeout=5)
                yield from range(count - 1)

        rows = pair.batch(Engine(), [[i] * 2048 for i in range(4)], spec)["rows"]
        self.assertEqual(len({r["digest"] for r in rows}), 4)
        with self.assertRaises(pair.CheckError):
            pair.batch(Engine(), [[i] * 2048 for i in range(4)], spec, repeat=True)

    def test_comparison(self):
        _, spec, _, _ = fixture()
        solo = pair.summarize([row()], 2048, 8, False)
        multi = pair.summarize([row() for _ in range(4)], 2048, 8, False)
        a = dict(cold=[solo, solo], concurrent=[multi, multi], peak_mib={0: 100, 1: 101},
                 repeat=[pair.summarize([row(prompt_read=4, reused=2044)], 2048, 8, True) for _ in range(2)])
        b = copy.deepcopy(a)
        b["repeat"][0]["rows"][0]["digest"] = "b"
        b["peak_mib"] = {0: 102, 1: 100}
        result = pair.compare(a, b, spec)
        self.assertEqual(result["repeat_tg"]["tensor_range"], [3.5, 3.5])
        self.assertEqual(result["peak_delta_mib"], {0: 2, 1: -1})
        self.assertEqual(result["exact"], dict(layer_repeat=True, tensor_repeat=False, cross_mode=False))
        _, sampled, _, _ = fixture(sampling="profile")
        self.assertEqual(sampled["sampler"], {"temperature": 1, "top_k": 20, "seed": 123})
        self.assertNotIn("exact", pair.compare(a, b, sampled))
        b["repeat"][0]["rows"][0].update(prompt_read=8, reused=2040)
        with self.assertRaises(pair.CheckError):
            pair.compare(a, b, spec)
        b["repeat"][0]["rows"][0].update(prompt_read=4, reused=2044)
        b["concurrent"][0]["rows"].pop()
        with self.assertRaises(pair.CheckError):
            pair.compare(a, b, spec)


if __name__ == "__main__":
    unittest.main()
