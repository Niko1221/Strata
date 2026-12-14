"""CPU only. The child is a Python stand-in for the line protocol."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


MOCK = r"""
import sys
print("READY 131072 stop hold holdb", flush=True)
print("discard this private startup detail", file=sys.stderr)
print("pre-filled 7800 of 7800 slots from the profile", file=sys.stderr)
print("mapped IQ4_NL, 1152 bytes/token", file=sys.stderr)
if "--no-markers" not in sys.argv:
    print("strata verify: STRATA_Q4_PRECAPTURE=1 linear=1,2,3,4 (capture only)", file=sys.stderr)
for index, line in enumerate(sys.stdin):
    if line == "QUIT\n":
        assert index == 18
        break
    verb, count, ckpt, ids = line.split()
    assert (verb, count, ckpt) == ("GEN", "64", "ckpt=0")
    trial, position = divmod(index, 3)
    n = len(ids.split(","))
    assert n == (59,89,120)[2-position if trial % 2 else position]
    print("PP 1")
    print("REUSED 0")
    tokens = REFERENCE if n == 120 else [n] * 64
    for token in tokens:
        print("T", token)
    if "--no-markers" not in sys.argv:
        cap = "" if index == 0 else f" max_T={2 if index % 2 else 4}"
        print(f"strata spec adapt: active resident=1/2{cap} mtp_allowed=0", file=sys.stderr)
    print("discard private linear=7,8 max_T=99", file=sys.stderr)
    print("strata verify: Q4 precapture decode_instantiations=0 fallback=0", file=sys.stderr)
    print("DONE 64", n, 5, 100 + trial if trial else 1000, "length 3 5 0 0 0 0 0 0.0 0 0", flush=True)
"""


class VerifyTest(unittest.TestCase):
    def session(self, *options):
        code = "REFERENCE = " + repr(run.COPY_REFERENCE) + "\n" + MOCK
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            return run.collect([sys.executable, "-I", "-B", "-c", code, *options], os.environ.copy(), Path(tmp), 15)

    def test_missing_widths(self):
        _, diag = self.session("--no-markers")
        self.assertIsNone(diag["linear"])
        self.assertEqual(diag["max_T"], [])
        self.assertEqual(diag["adaptive_requests"], 0)

    def test_session(self):
        self.assertEqual([s.count(",") + 1 for s in run.QUERIES.values()], [59, 89, 120])
        rows, diag = self.session()
        self.assertEqual(len(rows), 18)
        self.assertEqual(diag["decode_instantiations"], [0] * 18)
        self.assertEqual(diag["adaptive_requests"], 18)
        self.assertEqual(diag["linear"], [1, 2, 3, 4])
        self.assertEqual(diag["max_T"], [None, 2] + [4, 2] * 8)
        self.assertEqual(diag["profile_filled"], [7800])
        self.assertTrue(diag["compact"])
        self.assertNotIn("private", json.dumps(diag))
        metrics = run.summarize(rows, None)
        self.assertTrue(metrics["copy"]["matches_old"])
        self.assertEqual(metrics["math"]["decode_ms"], 103)
        self.assertEqual(metrics["prose"]["tps"], 64000 / 103)
        baseline = [dict(r, ids=r["ids"][:]) for r in rows]
        rows[-1]["ids"][2] += 1
        metrics = run.summarize(rows, baseline)
        self.assertFalse(metrics["prose"]["stable"])
        self.assertFalse(metrics["prose"]["matches_base"])
        self.assertTrue(metrics["copy"]["matches_base"])

    def test_reject_invalid_frame(self):
        for bad in ("", "REUSED 1\n", "T -1\n", "DONE 64 59 1 2 length 0 0 0 0 0 0 0 0 0 0\n", "ERR private\n"):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError) as err:
                run.frame(io.StringIO(), io.StringIO(bad), run.QUERIES["prose"])
            self.assertNotIn("private", str(err.exception))

    def test_fresh_private_report(self):
        rows = [dict(case=case, trial=i, ids=run.COPY_REFERENCE, **dict.fromkeys(run.METRICS, 1))
                for i in range(6) for case in run.QUERIES]
        diag = dict(compact=False, split25=False, adaptive_requests=0, decode_instantiations=[], fallback=[])
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            folder = Path(temp) / "private"
            # Input paths are validated, then the mock intercepts the engine launch.
            argv = ["--exe", __file__, "--pack", temp, "--native", __file__, "--ple-gguf", __file__,
                    "--expert-profile", __file__, "--out", str(folder), "--arm", "base"]
            with patch.object(run, "collect", return_value=(rows, diag)) as collect, patch("sys.stdout", io.StringIO()):
                self.assertEqual(run.main(argv), 0)
                with self.assertRaises(FileExistsError):
                    run.main(argv)
                collect.assert_called_once()
            self.assertEqual([p.name for p in folder.iterdir()], ["summary.json"])
            text = (folder / "summary.json").read_text(encoding="utf-8")
            self.assertNotIn("private", text)
            self.assertNotIn('"ids"', text)
            self.assertNotIn("STRATA_", text)
            base = json.loads(text)["arms"]["base"]
            recorded = json.loads(Path(__file__).with_name("windows-01119.json").read_bytes())
            expected = recorded["arms"]["s6base"]["prompts"]["copy"]["id_sha256"]
            self.assertEqual(base["metrics"]["copy"]["output_hash"], expected)
            self.assertIsNone(base["diagnostics"]["zero_decode_graphs"])
            self.assertEqual(base["settings"]["cache_slots"], "auto")
            self.assertEqual(base["settings"]["suffix_draft"], 0)

    def test_arm_matrix(self):
        argv = ["--exe", "e", "--pack", "p", "--native", "n", "--ple-gguf", "l",
                "--expert-profile", "f", "--out", "o"]
        for options, threshold, slots in (
            ([], "3", "auto"),
            (["--min-match", "8", "--cache-slots", "7800"], "8", "7800"),
            (["--min-match", "16"], "16", "auto"),
        ):
            for arm, suffix, compact, adaptive in (
                ("base", "0", "0", "0"), ("plain", "0", "1", "0"),
                ("fixed", threshold, "1", "0"), ("adaptive", threshold, "1", "1"),
            ):
                with self.subTest(options=options, arm=arm):
                    cmd, env = run.launch(run.parse(argv + options + ["--arm", arm]), arm)
                    self.assertEqual(cmd[cmd.index("--expert-cache") + 1], slots)
                    self.assertEqual(cmd[cmd.index("--suffix-draft") + 1], suffix)
                    self.assertEqual(env["STRATA_Q4_VERIFY_PLE_COMPACT"], compact)
                    self.assertEqual(env["STRATA_Q4_PRECAPTURE"], compact)
                    self.assertEqual(env["STRATA_SPEC_ADAPT"], adaptive)
        for bad in (["--min-match", "4"], ["--cache-slots", "-1"], ["--cache-slots", "1.2"]):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                run.parse(argv + bad)

    def test_all_records_each_arm_and_detects_plain_mismatch(self):
        def collect(cmd, env, work):
            plain = env["STRATA_Q4_PRECAPTURE"] == "1" and cmd[cmd.index("--suffix-draft") + 1] == "0"
            rows = [dict(case=case, trial=i, ids=[int(plain)] * 64, **dict.fromkeys(run.METRICS, 1))
                    for i in range(6) for case in run.QUERIES]
            return rows, dict(compact=env["STRATA_Q4_VERIFY_PLE_COMPACT"] == "1", split25=False,
                              adaptive_requests=18 * int(env["STRATA_SPEC_ADAPT"]), decode_instantiations=[0] * 18)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            folder = Path(temp) / "experiment"
            argv = ["--exe", __file__, "--pack", temp, "--native", __file__, "--ple-gguf", __file__,
                    "--expert-profile", __file__, "--out", str(folder), "--arm", "all",
                    "--min-match", "8", "--cache-slots", "7800"]
            with patch.object(run, "collect", collect), patch("sys.stdout", io.StringIO()):
                self.assertEqual(run.main(argv), 1)
            report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(report["valid"])
            arms = report["arms"]
            self.assertEqual(list(arms), ["base", "plain", "fixed", "adaptive"])
            self.assertFalse(arms["plain"]["metrics"]["math"]["matches_base"])
            self.assertTrue(arms["adaptive"]["metrics"]["math"]["matches_base"])
            self.assertEqual([r["settings"]["suffix_draft"] for r in arms.values()], [0, 0, 8, 8])
            self.assertTrue(all(r["settings"]["cache_slots"] == 7800 for r in arms.values()))
            self.assertTrue(arms["plain"]["settings"]["precapture"])
            self.assertFalse(arms["plain"]["settings"]["adaptive"])

    def test_launch(self):
        for split in (False, True):
            argv = ["--exe", "e", "--pack", "p", "--native", "n", "--ple-gguf", "l",
                    "--expert-profile", "f", "--out", "o"]
            if split:
                argv += ["--layer-split", "25"]
            args = run.parse(argv)
            cmd, env = run.launch(args, "adaptive")
            self.assertEqual("--trim-stage-weights" in cmd, split)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1" if split else "0")
            self.assertEqual(cmd[cmd.index("--gpu") + 1], env["CUDA_VISIBLE_DEVICES"])
            self.assertIn("--deterministic", cmd)
            self.assertNotIn("--pcie-frac", cmd)
            for name in ("--adapt-every", "--adapt-swaps"):
                self.assertEqual(cmd[cmd.index(name) + 1], "0")
            self.assertEqual(env["STRATA_SPEC_ADAPT"], "1")
            self.assertEqual(run.launch(args, "base")[1]["STRATA_SPEC_ADAPT"], "0")


if __name__ == "__main__":
    unittest.main()
