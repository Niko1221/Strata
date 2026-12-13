import copy
import json
from pathlib import Path
from unittest import TestCase

import qwen4_pair


class PairedAudit(TestCase):
    def setUp(self):
        self.record = json.loads(Path(__file__).with_name("qwen4.json").read_bytes())

    def test_records(self):
        self.assertEqual(qwen4_pair.check(self.record), 2)
        self.assertEqual([len(t["ids"]) for t in self.record["tasks"]], [45, 41])
        self.assertEqual(qwen4_pair.requests(self.record).count("GEN 1 "), 2)

    def test_drift(self):
        for field in ("ids", "linf_units", "winner", "emitted"):
            example = copy.deepcopy(self.record)
            task = example["tasks"][0]
            if field == "ids":
                task["ids"].reverse()
            elif field == "linf_units":
                task["last"][field] = str(1 << 159)
            else:
                task["last"]["approximate"][field] = 1
            with self.assertRaises(ValueError):
                qwen4_pair.check(example)
