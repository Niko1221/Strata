import copy
import json
from pathlib import Path
import statistics
import unittest

from residency_capture import check, mcnemar, misses, requests


class ResidencyCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(__file__).with_name("residency.json").read_bytes())

    def test_protocol_and_paired_inference(self):
        self.assertEqual(mcnemar(0, 0), 1)
        self.assertEqual(mcnemar(6, 0), 1/32)
        self.assertEqual(mcnemar(1, 5), 14/64)
        self.assertEqual([x.split(" ")[:2] for x in requests(self.data).splitlines()],
                         [["GEN", "1"], ["GEN", "1"], ["GEN", "8"]])
        self.assertTrue(check(self.data)["controlled_match"])

    def test_reject_modified_capture(self):
        for field, value in (("first_sha256", "0" * 64), ("tokens", [23]), ("finish", "other")):
            d = copy.deepcopy(self.data)
            d["stream"]["outputs"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(d)
        for field, value in (("kv_resident", 4096), ("expert_slots", 12345), ("kv", "fp16")):
            d = copy.deepcopy(self.data)
            d["stream"]["info"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(d)
        d = copy.deepcopy(self.data)
        d["cases"][0]["ids"][1] += 1
        with self.assertRaises(ValueError):
            check(d)
        d = copy.deepcopy(self.data)
        d["stream"]["traffic"] = []
        with self.assertRaises(ValueError):
            check(d)

    def test_rounded_traffic(self):
        self.assertEqual(misses("95.65", 2760, "0.5"), [120, 120])
        self.assertEqual(misses("0.00", 1, "0.0"), [1, 1])
        self.assertEqual(misses("100.00", 1234, "0.0"), [0, 0])
        with self.assertRaises(ValueError):
            misses("100.00", 1234, "0.5")
        with self.assertRaises(ValueError):
            misses("99.99", -1, "0.0")

    def test_expert_placement_control(self):
        events = json.loads(Path(__file__).with_name("placement-control.json").read_bytes())
        conditions = events["conditions"]
        baseline = conditions[events["reference"]]
        for name, arm in conditions.items():
            matched = name in ("auto_full", "manual_matched")
            self.assertEqual(arm["expert_slots"] == baseline["expert_slots"], matched)
            for case in self.data["cases"]:
                x, y = (a["probes"][case["id"]] for a in (arm, baseline))
                self.assertEqual(x["tokens"], y["tokens"])
                self.assertEqual(x["finish"], y["finish"])
                self.assertEqual(x["first_sha256"] == y["first_sha256"], matched)
        saved = (statistics.median(baseline["wddm_bytes"]) -
                 statistics.median(conditions["manual_matched"]["wddm_bytes"]))
        self.assertEqual(saved, check(self.data)["wddm_saved_bytes"])
