"""CPU-only checks. The simulated process has no server, sockets or GPU."""

import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("pair_language", HERE / "pair_language.py")
pair = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pair)
GPU = "GPU-00000000-0000-0000-0000-000000000001"
CARD = {"index": 0, "name": "test GPU", "cc": "12.0"}
PROFILE = "profile.bin"
START = (
    "strata generate: GPU 0: test GPU, compute capability 12.0\n"
    "strata generate: profile profile.bin: 10240 ranked pairs, built for 10240 slots\n"
    "strata generate: KV streaming: 20480 of 131072 cells per QSA layer in VRAM, the K/V in 1.29 GiB of pinned RAM\n"
    "strata generate: expert cache 6944 slots, 8.10 GiB of VRAM; policy is\n"
    "strata generate: pre-filled 6944 of 6944 slots from the profile in 5.0 s (1 MB/s); slot 0 verified\n"
    "strata verify: QSA selection path: PHOTON KV (verifier scratch)\n"
)
STDOUT = (
    b"INFO logit_bias=1 context=131072 kv=int8 kv_resident=20480 expert_slots=6944 experts=10240 "
    b"expert_slots_primary=6944 spec=2 mtp_max=0 lookup=0 cvec=0 conversation_cache_mib=0 "
    b"prefill_cap=256 engine=test\nREADY 131072 stop hold holdb\n"
)


class Simulated:
    def __init__(self, data):
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(data)
        self.sent = None

    def poll(self):
        return 0

    def wait(self, timeout=None):
        if not self.stdin.closed:
            self.sent = self.stdin.getvalue()
        return 0


class LanguageTest(unittest.TestCase):
    def test_recorded_rubric(self):
        record = json.loads((HERE / "language-results.json").read_bytes())
        cases = pair.tasks()
        self.assertEqual(record["input_digest"], pair.INPUT_DIGEST)
        groups = [record["trials"][arm] for arm in ("off", "on")]
        for rows in groups:
            self.assertEqual([row["id"] for row in rows], [case["id"] for case in cases])
            for row in rows:
                self.assertEqual(row["finish"], "stop")
                self.assertEqual((row["draft_accepted"], row["draft_offered"], row["resume"]), (0, 0, 0))
                self.assertTrue(0 < len(row["produced_toks"]) <= record["cap"])
        self.assertEqual([r["prompt_tokens"] for r in groups[0]], [r["prompt_tokens"] for r in groups[1]])
        scored = pair.rubric.replay([dict(case, fixed=a, auto=b) for case, a, b in zip(cases[:12], groups[0][:12], groups[1][:12], strict=True)])
        for outcome in scored.values():
            outcome["off"] = outcome.pop("fixed")
            outcome["on"] = outcome.pop("auto")
        self.assertEqual(scored, record["report"]["outcomes"])
        matches = [a["produced_toks"] == b["produced_toks"] for a, b in zip(*groups, strict=True)]
        self.assertEqual(matches[:12], record["report"]["same_emitted_ids"])
        for arm, rows in record["trials"].items():
            self.assertEqual(rows[-1]["content"].strip() == pair.NEEDLE, record["report"]["needle_unscored"][arm])

    def setUp(self):
        self.cfg = dict(device=CARD, profile=PROFILE, environment=pair.BASE.copy(), pack="pack", trunk="trunk", ple="ple", cuda_bin="cuda")
        self.ids = [[10 + i] for i in range(12)] + [[700] * 2307]
        self.tasks = pair.tasks()

    def test_frozen_rubric_without_old_replies(self):
        self.assertEqual([q["id"] for q in self.tasks], [*range(12), "needle"])
        self.assertTrue(all("fixed" not in q and "auto" not in q for q in self.tasks))
        self.assertEqual(self.tasks[-1]["prompt"].count(pair.NEEDLE), 1)
        with self.assertRaises(ValueError):
            pair.check_ids(self.ids)

    def test_environment_and_placement(self):
        with patch.dict(pair.os.environ, {"STRATA_FAKE": "1", "CUDA_VISIBLE_DEVICES": "3"}):
            off = pair.environment(self.cfg, GPU, 0)
            on = pair.environment(self.cfg, GPU, 1)
        self.assertNotIn("STRATA_FAKE", off)
        self.assertEqual([k for k in off if off[k] != on[k]], ["STRATA_HP_RESIDUAL"])
        self.assertEqual(off["CUDA_VISIBLE_DEVICES"], GPU)
        argv = pair.arguments(self.cfg, GPU)
        for opt, val in {"--expert-cache": "6436", "--gpu": GPU, "--kv-resident": "20480", "--max-context": "131072", "--suffix-draft": "0", "--lookup-max-t": "0", "--prompt-cache": "0", "--conversation-cache-mib": "0"}.items():
            self.assertEqual(argv.count(opt), 1)
            self.assertEqual(argv[argv.index(opt) + 1], val)
        self.cfg["environment"]["STRATA_PHOTON_ROUTER_EPS"] = "1"
        with self.assertRaises(ValueError):
            pair.environment(self.cfg, GPU, 0)

    def test_reject_configuration_drift(self):
        pair.startup(STDOUT, START, self.cfg)
        for src, log in [
            (STDOUT.replace(b"131072", b"512"), START),
            (STDOUT.replace(b"lookup=0", b"lookup=1"), START),
            (STDOUT.replace(b"6944", b"6943"), START),
            (STDOUT, START.replace(PROFILE, "other.bin")),
            (STDOUT, START.replace("6944", "6943")),
            (STDOUT, START + "K16 trial: trained=8 selected=16 normalization_prefix=8\n"),
        ]:
            with self.assertRaises(ValueError):
                pair.startup(src, log, self.cfg)
        with self.assertRaises(ValueError):
            pair.feature_check(START + pair.SELECTED, 1)
        with self.assertRaises(ValueError):
            pair.feature_check(START + pair.SELECTED + pair.MIXED, 0)

    def simulate(self, root, value, replace=None):
        lines = "".join(f"RESUME 0\nREUSED 0\nT 21\nT 248044\nDONE 2 {len(seq)} 1 0.000001 stop 0 0 0\n" for seq in self.ids)
        if replace:
            lines = lines.replace(*replace, 1)
        child = Simulated(STDOUT + lines.encode())

        def popen(argv, **kwargs):
            self.assertEqual(kwargs["env"]["STRATA_HP_RESIDUAL"], str(value))
            kwargs["stderr"].write((START + pair.SELECTED + "\n" + (pair.MIXED if value else "")).encode())
            return child

        with patch.object(pair.subprocess, "Popen", side_effect=popen) as mock:
            rows = pair.arm(root, self.cfg, "mock", GPU, value, self.tasks, self.ids, lambda toks: "7です。")
        mock.assert_called_once()
        self.assertEqual(child.sent.splitlines(), [("GEN 40 " + ",".join(map(str, x))).encode() for x in self.ids] + [b"QUIT"])
        return rows

    def test_two_processes_and_unscored_needle(self):
        with tempfile.TemporaryDirectory() as tmp:
            groups = [self.simulate(Path(tmp), value) for value in (0, 1)]
            self.assertEqual(len(groups[0]), 13)
            self.assertEqual(groups[1][-1]["produced_toks"], [21, 248044])
            report = pair.score(self.tasks, self.ids, groups)
            self.assertEqual({k: v["n"] for k, v in report["outcomes"].items()}, dict(digits=10, sentence=10, script=10, literal=2))
            self.assertTrue(all(v["holm_p"] == 1 for v in report["outcomes"].values()))
            for task, row in zip(self.tasks[:10], groups[1]):
                row["content"] = str(task["target"])
            for row in groups[0]:
                row["content"] = ""
            digits = pair.score(self.tasks, self.ids, groups)["outcomes"]["digits"]
            self.assertEqual((digits["gains"], digits["exact_p"], digits["holm_p"]), (10, 2 / 1024, 8 / 1024))
            groups[1][-1]["prompt_ids"] = [0] * 2307
            with self.assertRaises(ValueError):
                pair.score(self.tasks, self.ids, groups)

    def test_abort_on_resume_or_draft(self):
        for replacement in [("RESUME 0", "RESUME 1"), ("REUSED 0", "REUSED 1"), ("stop 0 0 0", "stop 0 1 0"), ("stop 0 0 0", "stop 0 0 1")]:
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(pair.driver._Fault):
                self.simulate(Path(tmp), 0, replacement)
            self.assertFalse(Path(tmp).exists())

    def test_private_new_destination(self):
        with self.assertRaises(ValueError):
            pair.destination(HERE / "should-never-write")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                pair.destination(Path(tmp))


if __name__ == "__main__":
    unittest.main()
