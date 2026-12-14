"""Check the distinction between the median and the slowest repeat."""

import json
import unittest
from pathlib import Path

import analyze


class TimingChecks(unittest.TestCase):
    def test_exclude_warmup_and_keep_pair_order(self):
        baseline = {"decode_ms": [1, 100, 100, 100, 100, 100]}
        trial = {"decode_ms": [9999, 80, 80, 80, 125, 100]}
        self.assertGreater(analyze.median_rate(trial), analyze.median_rate(baseline))
        self.assertEqual(analyze.minimum_repeat_ratio(trial, baseline), 0.8)
        with self.assertRaises(ValueError):
            analyze.minimum_repeat_ratio({"decode_ms": [100] * 5}, baseline)
        with self.assertRaises(ValueError):
            analyze.minimum_repeat_ratio(trial, {"decode_ms": [0] * 6})

    def test_final_windows_arms(self):
        path = Path(__file__).with_name("windows-01119.json")
        arms = json.loads(path.read_bytes())["arms"]
        ratios, minima = [], []
        for name in ("s6ada", "d3ada"):
            arm = arms[name]
            for case, row in arm["prompts"].items():
                ref = arms[arm["reference"]]["prompts"][case]
                self.assertEqual(row["id_sha256"], ref["id_sha256"])
                ratios.append(analyze.median_rate(row) / analyze.median_rate(ref))
                minima.append(analyze.minimum_repeat_ratio(row, ref))
        self.assertEqual(round(min(ratios), 4), 0.9823)
        self.assertEqual(round(min(minima), 4), 0.9031)
