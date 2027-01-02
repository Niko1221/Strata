"""Tests for tools/mgpu_identity.py without an engine: the hash, the comparison, the argument merge, the golden file, the command line against a fake runner,
and EngineRunner against a fake serve.server.StrataEngine.

    python -m unittest tools.test_mgpu_identity
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mgpu_identity as MI  # noqa: E402


def pr(name, toks, n_prompt=10, dump=None, error=None):
    return MI.PromptResult(name, n_prompt, list(toks), MI.token_hash(toks), dump, 0.0, error)


class FakeRunner:
    """Returns canned results per arm and remembers what it was asked."""

    def __init__(self, single, multi, fail_on=None):
        self.single, self.multi, self.calls, self.fail_on = single, multi, [], fail_on

    def run_arm(self, label, args, env, prompts):
        self.calls.append((label, list(args), dict(env), [p["name"] for p in prompts]))
        if self.fail_on == label:
            raise MI.HarnessError(f"[{label}] the engine died")
        return self.single if label == "single" else self.multi


def run_main(argv, runner):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = MI.main(argv, runner=runner)
    return code, out.getvalue(), err.getvalue()


class Pure(unittest.TestCase):
    def test_token_hash(self):
        self.assertEqual(MI.token_hash([1, 2, 3]), MI.token_hash([1, 2, 3]))
        self.assertNotEqual(MI.token_hash([1, 2, 3]), MI.token_hash([1, 2, 4]))
        self.assertNotEqual(MI.token_hash([1, 2]), MI.token_hash([1, 2, 0]))
        self.assertNotEqual(MI.token_hash([1, 2, 3]), MI.token_hash([3, 2, 1]))
        self.assertEqual(len(MI.token_hash([])), 64)
        self.assertEqual(MI.token_hash([248000, 7]), MI.token_hash((248000, 7)))

    def test_first_divergence(self):
        self.assertIsNone(MI.first_divergence([1, 2, 3], [1, 2, 3]))
        self.assertEqual(MI.first_divergence([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(MI.first_divergence([1, 2], [1, 2, 3]), 2)
        self.assertEqual(MI.first_divergence([1, 2, 3], [1, 2]), 2)
        self.assertEqual(MI.first_divergence([], [5]), 0)
        self.assertIsNone(MI.first_divergence([], []))

    def test_merge_args(self):
        base = ["--pack", "p", "--expert-cache", "2400", "--serve", "--max-context", "4096"]
        self.assertEqual(MI.merge_args(base, ["--expert-cache", "1500"]), ["--pack", "p", "--expert-cache", "1500", "--serve", "--max-context", "4096"])
        self.assertEqual(MI.merge_args(base, ["--peer-device", "1"]), base + ["--peer-device", "1"])
        self.assertEqual(MI.merge_args(base, ["--serve"]), base)
        self.assertEqual(MI.merge_args(base, []), base)
        self.assertEqual(MI.merge_args([], ["--a", "1", "2"]), ["--a", "1", "2"])
        self.assertEqual(MI.merge_args(["--a", "1", "2", "--b"], ["--a", "9"]), ["--a", "9", "--b"], "the replaced flag takes all its values with it")
        self.assertEqual(base, ["--pack", "p", "--expert-cache", "2400", "--serve", "--max-context", "4096"], "the input is not changed")

    def test_parse_env(self):
        self.assertEqual(MI.parse_env(["A=1", "B=x=y", "C="]), {"A": "1", "B": "x=y", "C": ""})
        self.assertEqual(MI.parse_env(None), {})
        with self.assertRaises(ValueError):
            MI.parse_env(["NOVALUE"])
        with self.assertRaises(ValueError):
            MI.parse_env(["=1"])

    def test_compare(self):
        a = [pr("x", [1, 2, 3]), pr("y", [4, 5]), pr("z", [6]), pr("w", [7, 8]), pr("v", [1], n_prompt=5), pr("u", [1], dump="d1")]
        b = [pr("x", [1, 2, 3]), pr("y", [4, 9]), pr("z", [6], error="boom"), pr("v", [1], n_prompt=6), pr("u", [1], dump="d2"), pr("extra", [1])]
        rows = {r.name: r for r in MI.compare(a, b)}
        self.assertEqual(rows["x"].status, "IDENTICAL")
        self.assertEqual(rows["y"].status, "DIFFER")
        self.assertEqual(rows["y"].div_at, 1)
        self.assertIn("output 1", rows["y"].detail)
        self.assertEqual(rows["z"].status, "ERROR")
        self.assertEqual(rows["w"].status, "MISSING")
        self.assertEqual(rows["v"].status, "DIFFER")
        self.assertIn("not the same input", rows["v"].detail)
        self.assertEqual(rows["u"].status, "DIFFER")
        self.assertIn("residual dumps", rows["u"].detail)
        self.assertEqual(rows["extra"].status, "MISSING")
        same = MI.compare([pr("p", [1], dump="d")], [pr("p", [1], dump="d")])
        self.assertEqual(same[0].status, "IDENTICAL")
        self.assertIn("residual dump", same[0].detail)

    def test_summary_and_table(self):
        rows = MI.compare([pr("a", [1]), pr("b", [2])], [pr("a", [1]), pr("b", [2])])
        self.assertEqual(MI.summary_line("qfn", rows), "MGPU-IDENTITY family=qfn npass=2/2 IDENTICAL")
        rows = MI.compare([pr("a", [1]), pr("b", [2])], [pr("a", [1]), pr("b", [3])])
        self.assertEqual(MI.summary_line("qfn", rows), "MGPU-IDENTITY family=qfn npass=1/2 NOT IDENTICAL")
        self.assertEqual(MI.summary_line("qfn", []), "MGPU-IDENTITY family=qfn npass=0/0 NOT IDENTICAL", "no prompts is not a pass")
        table = MI.format_rows(rows)
        self.assertIn("IDENTICAL", table)
        self.assertIn("DIFFER", table)

    def test_golden_round_trip_and_damage(self):
        res = [pr("a", [1, 2, 3], dump="dd"), pr("b", [4])]
        data = MI.golden_to_json("qfn", {"args": ["--x"], "cards": "0"}, res)
        fam, back = MI.golden_from_json(json.loads(json.dumps(data)))
        self.assertEqual(fam, "qfn")
        self.assertEqual([(r.name, r.tokens, r.hash, r.dump_hash, r.n_prompt) for r in back], [(r.name, r.tokens, r.hash, r.dump_hash, r.n_prompt) for r in res])
        data["prompts"][0]["tokens"][1] = 99
        with self.assertRaises(ValueError):
            MI.golden_from_json(data)
        with self.assertRaises(ValueError):
            MI.golden_from_json({"kind": "other"})
        with self.assertRaises(ValueError):
            MI.golden_from_json([])

    def test_prompts(self):
        ps = MI.load_prompts(None, [])
        self.assertEqual(len(ps), 10)
        self.assertEqual(len({p["name"] for p in ps}), 10)
        self.assertTrue(all(p["text"] and p["max_new"] > 0 for p in ps))
        ps = MI.load_prompts(None, [4096, 20000])
        self.assertEqual([p["name"] for p in ps[-2:]], ["long-4096", "long-20000"])
        self.assertEqual(ps[-1]["long"], 20000)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.json"
            f.write_text(json.dumps([{"name": "one", "ids": [1, 2]}, {"name": "two", "text": "hi", "max_new": 4}]))
            self.assertEqual([p["name"] for p in MI.load_prompts(str(f), [])], ["one", "two"])
            f.write_text(json.dumps([{"name": "one", "text": "a"}, {"name": "one", "text": "b"}]))
            with self.assertRaises(ValueError):
                MI.load_prompts(str(f), [])
            f.write_text(json.dumps([{"text": "no name"}]))
            with self.assertRaises(ValueError):
                MI.load_prompts(str(f), [])
            f.write_text("{}")
            with self.assertRaises(ValueError):
                MI.load_prompts(str(f), [])

    def test_arm_env(self):
        self.assertEqual(MI.arm_env({}, {"A": "1"}, "0", "cuda"), {"A": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual(MI.arm_env({}, {}, "0,1", "hip"), {"HIP_VISIBLE_DEVICES": "0,1"})
        self.assertEqual(MI.arm_env({"B": "2"}, {"B": "3"}, None, "cuda"), {"B": "3"}, "'all' leaves the cards alone; the arm's variables win")

    def test_families(self):
        self.assertIn("--expert-cache", MI.FAMILIES["qfn"]["args"])
        self.assertEqual(MI.FAMILIES["qfn"]["env"]["STRATA_PREFILL_CPU_SHARE"], "0")
        self.assertEqual(MI.FAMILIES["qfn"]["env"]["STRATA_PF_FUSED"], "0")
        for name, fam in MI.FAMILIES.items():
            self.assertTrue(fam["note"], name)


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = Path(self.tmp.name) / "run.json"
        self.cfg.write_text(json.dumps({"exe": "/e/strata", "args": ["--pack", "p", "--expert-cache", "2400", "--serve"], "tokenizer": "/t"}))
        self.names = [p["name"] for p in MI.GOLDEN_PROMPTS]
        self.same = [pr(n, [i, i + 1, i + 2]) for i, n in enumerate(self.names)]

    def argv(self, *more):
        return ["--config", str(self.cfg), "--workdir", self.tmp.name, *more]

    def test_identical_arms_exit_0_and_say_so(self):
        r = FakeRunner(self.same, self.same)
        code, out, _ = run_main(self.argv("--multi-args", "--peer-device 1", "--out", str(Path(self.tmp.name) / "rep.json")), r)
        self.assertEqual(code, 0)
        self.assertIn("MGPU-IDENTITY family=qfn npass=10/10 IDENTICAL", out)
        rep = json.loads((Path(self.tmp.name) / "rep.json").read_text())
        self.assertEqual(len(rep["rows"]), 10)
        self.assertEqual(rep["family"], "qfn")
        (l1, a1, e1, p1), (l2, a2, e2, p2) = r.calls
        self.assertEqual((l1, l2), ("single", "multi"))
        self.assertEqual(p1, self.names)
        # the family's fixed flags reach both arms and replace the config's; the multi flags only the multi arm
        for a in (a1, a2):
            self.assertEqual(a[a.index("--expert-cache") + 1], "1500")
            self.assertEqual(a[a.index("--adapt-every") + 1], "100000")
            self.assertIn("--serve", a)
        self.assertNotIn("--peer-device", a1)
        self.assertEqual(a2[a2.index("--peer-device") + 1], "1")
        for e in (e1, e2):
            self.assertEqual(e["STRATA_PREFILL_CPU_SHARE"], "0")
        self.assertEqual(e1["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(e2["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_a_difference_exits_1_and_names_it(self):
        multi = list(self.same)
        multi[3] = pr(self.names[3], [9, 9, 9])
        code, out, _ = run_main(self.argv(), FakeRunner(self.same, multi))
        self.assertEqual(code, 1)
        self.assertIn("npass=9/10 NOT IDENTICAL", out)
        self.assertIn("DIFFER", out)
        self.assertIn(self.names[3], out)

    def test_an_arm_that_cannot_run_exits_2_and_the_next_arm_is_not_started(self):
        r = FakeRunner(self.same, self.same, fail_on="single")
        code, out, err = run_main(self.argv(), r)
        self.assertEqual(code, 2)
        self.assertIn("the engine died", err)
        self.assertEqual([c[0] for c in r.calls], ["single"], "no engine is started after one died")
        self.assertNotIn("MGPU-IDENTITY", out)

    def test_record_runs_only_the_single_arm_and_against_reads_it_back(self):
        g = str(Path(self.tmp.name) / "golden.json")
        r = FakeRunner(self.same, self.same)
        code, out, _ = run_main(self.argv("--record", g), r)
        self.assertEqual(code, 0)
        self.assertEqual([c[0] for c in r.calls], ["single"])
        self.assertTrue(Path(g).is_file())
        r2 = FakeRunner([], self.same)
        code, out, _ = run_main(self.argv("--against", g, "--multi-args", "--peer-device 1"), r2)
        self.assertEqual(code, 0)
        self.assertEqual([c[0] for c in r2.calls], ["multi"], "the kept arm is not run again")
        self.assertIn("npass=10/10 IDENTICAL", out)
        bad = list(self.same)
        bad[0] = pr(self.names[0], [0])
        code, out, _ = run_main(self.argv("--against", g), FakeRunner([], bad))
        self.assertEqual(code, 1)
        # a golden for another family is refused, a damaged one too
        data = json.loads(Path(g).read_text())
        data["family"] = "q36"
        Path(g).write_text(json.dumps(data))
        code, _, err = run_main(self.argv("--against", g), FakeRunner([], self.same))
        self.assertEqual(code, 2)
        self.assertIn("q36", err)
        data["family"] = "qfn"
        data["prompts"][0]["tokens"][0] = 12345
        Path(g).write_text(json.dumps(data))
        code, _, err = run_main(self.argv("--against", g), FakeRunner([], self.same))
        self.assertEqual(code, 2)
        self.assertIn("damaged", err)

    def test_record_and_against_exclude_each_other(self):
        code, _, err = run_main(self.argv("--record", "a", "--against", "b"), FakeRunner([], []))
        self.assertEqual(code, 2)

    def test_the_cards_and_the_backend(self):
        r = FakeRunner(self.same, self.same)
        run_main(self.argv("--single-gpus", "1", "--multi-gpus", "all", "--backend", "cuda"), r)
        self.assertEqual(r.calls[0][2]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", r.calls[1][2])
        r = FakeRunner(self.same, self.same)
        run_main(self.argv("--backend", "hip", "--multi-gpus", "0,1,2,3"), r)
        self.assertEqual(r.calls[0][2]["HIP_VISIBLE_DEVICES"], "0")
        self.assertEqual(r.calls[1][2]["HIP_VISIBLE_DEVICES"], "0,1,2,3")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", r.calls[1][2])

    def test_environment_layers(self):
        r = FakeRunner(self.same, self.same)
        run_main(self.argv("--family", "q36", "--base-env", "X=1", "--multi-env", "STRATA_Q36_PEER_VERIFY=0", "--single-env", "S=2"), r)
        e1, e2 = r.calls[0][2], r.calls[1][2]
        self.assertEqual((e1["X"], e2["X"]), ("1", "1"))
        self.assertEqual(e1["S"], "2")
        self.assertNotIn("S", e2)
        self.assertNotIn("STRATA_Q36_PEER_VERIFY", e1, "the family's multi-only variable is not in the single arm")
        self.assertEqual(e2["STRATA_Q36_PEER_VERIFY"], "0", "the person's --multi-env wins over the family's")
        r = FakeRunner(self.same, self.same)
        run_main(self.argv("--family", "q36"), r)
        self.assertEqual(r.calls[1][2]["STRATA_Q36_PEER_VERIFY"], "1")

    def test_long_prompts_are_added(self):
        names = self.names + ["long-4096"]
        same = self.same + [pr("long-4096", [1], dump="h")]
        r = FakeRunner(same, same)
        code, out, _ = run_main(self.argv("--long", "4096", "--dump-r"), r)
        self.assertEqual(code, 0)
        self.assertEqual(r.calls[0][3], names)
        self.assertIn("npass=11/11", out)

    def test_bad_input_exits_2(self):
        self.cfg.write_text("not json")
        self.assertEqual(run_main(self.argv(), FakeRunner([], []))[0], 2)
        self.assertEqual(run_main(["--config", str(Path(self.tmp.name) / "none.json")], FakeRunner([], []))[0], 2)
        self.cfg.write_text(json.dumps({"args": []}))
        self.assertEqual(run_main(self.argv("--base-env", "NOVALUE"), FakeRunner([], []))[0], 2)


class FakeEngine:
    """Stands in for serve.server.StrataEngine: answers every prompt with ids derived from it, writes the residual dump when asked."""
    started: list = []

    def __init__(self, exe, args, cwd=None, log=None, env=None):
        self.exe, self.args, self.env = exe, list(args), dict(env or {})
        FakeEngine.started.append(self)
        self.proc = types.SimpleNamespace(stdin=types.SimpleNamespace(close=lambda: None), wait=lambda t=None: 0, kill=lambda: None)
        self.last = {}

    def generate(self, ids, max_new, sampling, cancel):
        assert sampling == {"temperature": 0}, "greedy"
        dump = self.env.get("STRATA_PREFILL_DUMP_R")
        if dump:
            Path(dump).write_bytes(bytes([len(ids) % 256]) * 16)
        for k in range(min(max_new, 5)):
            yield (sum(ids) + k) % 1000
        yield None


class EngineRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        FakeEngine.started = []
        server = types.ModuleType("serve.server")
        server.StrataEngine = FakeEngine
        server.child_env = lambda cfg: {"BASE": "1"}
        serve = types.ModuleType("serve")
        serve.server = server
        p = mock.patch.dict(sys.modules, {"serve": serve, "serve.server": server})
        p.start()
        self.addCleanup(p.stop)

    def runner(self, **kw):
        return MI.EngineRunner({"exe": "/e/strata", "args": []}, kw.get("exe"), "qwen", Path(self.tmp.name), kw.get("dump_r", False), log=lambda *_: None)

    def test_short_prompts_share_one_engine_and_long_ones_get_their_own(self):
        r = self.runner(dump_r=True)
        prompts = [{"name": "a", "ids": [1, 2, 3], "max_new": 4}, {"name": "b", "ids": [4, 5], "max_new": 9},
                   {"name": "long-7", "long": 7, "ids": [1] * 7, "max_new": 3}]
        # the long prompt carries ids so no tokenizer is needed; ids_of prefers them
        res = r.run_arm("single", ["--serve"], {"X": "y"}, prompts)
        self.assertEqual([x.name for x in res], ["a", "b", "long-7"])
        self.assertEqual(len(FakeEngine.started), 2, "one engine for the two short prompts, one for the long one")
        self.assertEqual(res[0].tokens, [(6 + k) % 1000 for k in range(4)])
        self.assertEqual(len(res[1].tokens), 5, "the fake stops at five tokens")
        self.assertEqual(res[0].n_prompt, 3)
        self.assertEqual(res[0].hash, MI.token_hash(res[0].tokens))
        self.assertIsNone(res[0].dump_hash)
        self.assertIsNotNone(res[2].dump_hash, "--dump-r hashes the residual dump of the long prompt")
        self.assertEqual(FakeEngine.started[0].args, ["--serve"])
        self.assertEqual(FakeEngine.started[0].env["X"], "y")
        self.assertEqual(FakeEngine.started[0].env["BASE"], "1")
        self.assertNotIn("STRATA_PREFILL_DUMP_R", FakeEngine.started[0].env)
        self.assertIn("STRATA_PREFILL_DUMP_R", FakeEngine.started[1].env)

    def test_the_same_run_twice_gives_the_same_hashes(self):
        prompts = [{"name": "a", "ids": [1, 2, 3], "max_new": 4}]
        a = self.runner().run_arm("single", [], {}, prompts)
        b = self.runner().run_arm("multi", [], {}, prompts)
        self.assertEqual([r.hash for r in a], [r.hash for r in b])
        self.assertEqual(MI.compare(a, b)[0].status, "IDENTICAL")

    def test_an_engine_that_cannot_start_stops_the_run(self):
        class Boom(FakeEngine):
            def __init__(self, *a, **k):
                raise RuntimeError("no GPU")
        sys.modules["serve.server"].StrataEngine = Boom
        with self.assertRaises(MI.HarnessError) as cm:
            self.runner().run_arm("single", [], {}, [{"name": "a", "ids": [1], "max_new": 1}])
        self.assertIn("did not start", str(cm.exception))

    def test_an_engine_that_dies_mid_prompt_stops_the_run(self):
        class Dies(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel):
                raise RuntimeError("engine exited")
                yield None
        sys.modules["serve.server"].StrataEngine = Dies
        with self.assertRaises(MI.HarnessError) as cm:
            self.runner().run_arm("multi", [], {}, [{"name": "a", "ids": [1], "max_new": 1}, {"name": "b", "ids": [2], "max_new": 1}])
        self.assertIn("died on prompt 'a'", str(cm.exception))

    def test_config_problems_are_harness_errors(self):
        with self.assertRaises(MI.HarnessError):
            MI.EngineRunner({"args": []}, None, "qwen", Path(self.tmp.name), False)
        with self.assertRaises(MI.HarnessError):
            MI.EngineRunner({"exe": "component:strata-engine", "args": []}, None, "qwen", Path(self.tmp.name), False)
        self.assertEqual(MI.EngineRunner({"exe": "component:strata-engine"}, "/real/strata", "qwen", Path(self.tmp.name), False).exe, "/real/strata")


if __name__ == "__main__":
    unittest.main()
