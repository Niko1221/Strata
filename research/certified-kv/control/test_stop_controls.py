"""Offline synthetic controls. No model reads, engine launches or GPU calls."""

from array import array
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("stop_controls", HERE / "stop_controls.py")
c = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(c)


def f32(*values):
    return array("f", values).tobytes()


def fixture(arm):
    rows = {}
    for name, ids, cap, resume, stop, once in c.protocol(arm):
        tokens = {
            "at2052": [4897],
            "branch": [3, 4, 5, 6],
            "cap": c.TAIL,
            "long": c.TAIL + [7],
            "live": [7],
        }.get(name, [443])
        blob = array("f", [0]) * c.probe.VOCAB
        blob[tokens[0]] = 1
        windows = [[len(ids) - 1, 1]]
        if stop or name in ("cap", "long"):
            windows.append([len(ids), 2])
        rows[name] = dict(
            command_sha256=hashlib.sha256(c.command(ids, cap, once)).hexdigest(),
            prompt_sha256=hashlib.sha256(c.fixed.encoded(ids)).hexdigest(),
            prompt=len(ids),
            ids=tokens,
            resume=resume,
            cap=cap,
            retained=int(ids != c.probe.RESET),
            checkpoint_at=[c.PIN] if ids != c.probe.RESET and not resume else [],
            windows=windows,
            accepted=int(name == "long"),
            offered=int(name in ("cap", "long")),
            finish="cancel" if stop else "length",
            dropped=[[len(ids), 2, 1]] if stop else [],
            state={k: "a" * 16 for k in c.HASHES},
            first_logits=hashlib.sha256(blob).hexdigest(),
            blob=blob.tobytes(),
        )
    return rows


class Controls(unittest.TestCase):
    @patch.object(c.probe, "VOCAB", 5000)
    def test_reuse_is_separate_from_parity(self):
        data = {arm: fixture(arm) for arm in c.ARMS}
        old = c.compare(data)
        self.assertEqual(old["reuse"], "unknown")
        legacy = {k: v for k, v in old.items() if k != "reuse"}
        c.check_report(legacy, old)
        for arm in c.ARMS:
            for name, ids, cap, resume, stop, once in c.protocol(arm):
                row = data[arm][name]
                source = "fresh" if not resume else "checkpoint" if resume == c.PIN else "live"
                row["reuse"] = dict(source=source, live_ok=not (stop or once), dropped_window=stop)
        current = c.compare(data)
        self.assertTrue(current["passed"])
        with self.assertRaises(c.probe.Incomplete):
            c.check_report(legacy, current)
        info = current["reuse"]["stopped"]
        self.assertFalse(info["at2051"]["live_ok"])
        self.assertEqual(info["at2052"]["source"], "checkpoint")
        self.assertEqual(info["branch"]["source"], "checkpoint")
        self.assertTrue(info["cap"]["live_ok"])
        self.assertEqual(info["live"]["source"], "live")
        self.assertFalse(current["reuse"]["matched"]["at2051"]["live_ok"])
        data["stopped"]["at2051"]["state"]["ple"] = "f" * 16
        self.assertFalse(c.compare(data)["passed"])
        for arm, case, key, value in (
            ("stopped", "at2051", "live_ok", True),
            ("stopped", "branch", "source", "live"),
            ("matched", "at2052", "live_ok", True),
            ("fresh", "live", "source", "checkpoint"),
            ("matched", "live", "source", "checkpoint"),
        ):
            with patch.dict(data[arm][case]["reuse"], {key: value}), self.assertRaises(c.probe.Incomplete):
                c.compare(data)

    def test_matched_and_fresh_protocol(self):
        requests = {a: {k: tuple(v) for k, *v in c.protocol(a)} for a in c.ARMS}
        for arm in c.ARMS:
            rows = requests[arm]
            self.assertEqual(rows["initial"], (c.PROMPT, 1, 0, False, False))
            self.assertEqual(rows["repeat"], (c.PROMPT, 1, c.PIN, False, False))
            for key in c.TESTS:
                self.assertEqual(rows[key][0], requests["stopped"][key][0])
                self.assertEqual(rows[key][2], 0 if arm == "fresh" else (2052 if key == "live" else 2049))
        for name in ("at2051", "at2052"):
            self.assertEqual(requests["stopped"][name][1:], (32, 2049, True, False))
            self.assertEqual(requests["matched"][name][1:], (1, 2049, False, True))
        for i, key in enumerate((*c.TESTS, "long")):
            order = list(requests["fresh"])
            self.assertEqual(order[order.index(key) - 1], f"reset{i}")
            self.assertEqual(requests["fresh"][f"reset{i}"], (c.probe.RESET, 1, 0, False, True))
        self.assertEqual(c.command([10, 11], 1, True), b"GEN 1 ckpt=0 10,11\n")
        self.assertEqual(c.command([10, 11], 32, False), b"GEN 32 pin=2049 10,11\n")

    def test_deterministic_receipts(self):
        session = c.Capture.__new__(c.Capture)
        with (
            patch.object(c.probe.Session, "ready", return_value={}),
            patch.object(
                c.probe.Session,
                "read",
                side_effect=[
                    ("err", "strata: deterministic mode ON (...) STRATA_PREFILL_CPU_SHARE=0 is kept"),
                    ("out", "INFO lookup=3 pcie_frac=0.75"),
                    ("out", "INFO lookup=3 pcie_frac=1.00"),
                ],
            ),
        ):
            session.read()
            session.read()
            with self.assertRaises(c.probe.Incomplete):
                session.ready({})
            session.read()
            self.assertTrue(session.ready({})["deterministic"])
        args = c.arguments(dict(pack="pack", trunk="trunk", ple="ple", profile="profile"), "device0")
        self.assertEqual(args.count("--pcie-frac"), 1)
        self.assertEqual(args[args.index("--pcie-frac") + 1], "1")
        self.assertEqual(c.FLAGS, dict(STRATA_DETERMINISTIC="1", STRATA_PREFILL_CPU_SHARE="0", STRATA_SPEC_FIXED="1"))

    @patch.object(c.probe, "VOCAB", 4)
    def test_exact_margin_and_worst_index(self):
        ref = f32(0, 1, 3, -1)
        near = c.difference(f32(0, 1, 3, -1.5), ref)
        self.assertEqual(near["different_words"], 1)
        self.assertEqual(near["worst_index"], 3)
        self.assertEqual(near["max_abs"], 0.5)
        self.assertTrue(near["reference"]["gap_gt_2err"])
        edge = c.difference(f32(0, 2, 2, -1), ref)
        self.assertFalse(edge["reference"]["gap_gt_2err"])
        self.assertFalse(edge["argmax_equal"])
        self.assertEqual(edge["reference"]["argmax"], 2)
        self.assertEqual(edge["actual"]["argmax"], 1)
        self.assertEqual(edge["different_values"], 2)
        with self.assertRaises(c.probe.Incomplete):
            c.difference(f32(0, 1, 3, float("inf")), ref)
        with self.assertRaises(c.probe.Incomplete):
            c.difference(f32(0, 1, 3), ref)

    @patch.object(c.probe, "VOCAB", 3)
    def test_binary32_near_equality_is_strict(self):
        # Gap = 2 + 2^-149, error = 1. A binary64 subtraction rounds the gap
        # to 2. The exact integer comparison must retain the strict inequality.
        ref = f32(2, -(2**-149), -2)
        d = c.difference(f32(2, -(2**-149), -3), ref)
        self.assertTrue(d["reference"]["gap_gt_2err"])
        zero = c.difference(f32(-0.0, 1, 2), f32(0.0, 1, 2))
        self.assertFalse(zero["bitwise_equal"])
        self.assertEqual(zero["different_words"], 1)
        self.assertEqual(zero["different_values"], 0)
        self.assertEqual(zero["max_abs"], 0)

    @patch.object(c.probe, "VOCAB", 5000)
    def test_replay_requires_correct_requests_and_complete_files(self):
        rows = fixture("matched")
        files = {
            "ready.json": b'{"deterministic":true,"pcie_frac":1}',
            "complete.json": b'{"verified":true,"count":7}',
        }
        for name, row in rows.items():
            files[f"{name}.f32"] = row.pop("blob")
            files[f"{name}.json"] = json.dumps(row).encode()
        with patch.object(Path, "read_bytes", autospec=True, side_effect=lambda p: files[p.name]):
            self.assertEqual(len(c.load_arm(Path("matched"))), 7)
            name = "at2052"
            for key, value in (
                ("resume", 2051),
                ("finish", "cancel"),
                ("dropped", [[2052, 2, 1]]),
                ("retained", 0),
                ("first_logits", "0" * 64),
            ):
                files[f"{name}.json"] = json.dumps({**rows[name], key: value}).encode()
                with self.subTest(key=key), self.assertRaises(c.probe.Incomplete):
                    c.load_arm(Path("matched"))

    @patch.object(c.probe, "VOCAB", 5000)
    def test_never_waive_id_state_or_bit_failures(self):
        data = {arm: fixture(arm) for arm in c.ARMS}
        passed = c.compare(data)
        self.assertTrue(passed["passed"])
        self.assertEqual(len(passed["comparisons"]), 27)
        case = data["stopped"]["branch"]
        case["ids"][-1] += 1
        case["state"]["kv"] = "b" * 16
        case["blob"] = f32(0.125) + case["blob"][4:]
        changed = c.compare(data)
        self.assertFalse(changed["passed"])
        name = "stopped/branch vs matched/branch"
        for key in ("ids", "logits", "committed"):
            self.assertIn(name, changed["failures"][key])
        self.assertTrue(changed["comparisons"][name]["first_logits"]["reference"]["gap_gt_2err"])
        data["fresh"]["long"]["accepted"] = 0
        self.assertFalse(c.compare(data)["cap_witness"])
        data["matched"]["cap"]["ids"] = [443, 4]
        self.assertFalse(c.compare(data)["continuation"])


if __name__ == "__main__":
    unittest.main()
