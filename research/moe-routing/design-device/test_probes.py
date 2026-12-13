"""Offline regressions for the recorded CUDA child processes."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_probes as probes  # noqa: E402


class CapturedProbes(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((HERE / "probe-results.json").read_bytes())

    def test_full_matrix_and_build_pins(self):
        probes.validate(self.record)
        self.assertEqual(len(self.record["runs"]), 14)
        self.assertEqual(hashlib.sha256((HERE / "combine_check.cpp").read_bytes()).hexdigest(),
                         "da9b485d5bc95d7c945d0942fb94f792f77be78e73220c079ee885d0933948a1")
        self.assertEqual(hashlib.sha256((HERE / "alpha-source-scope.patch").read_bytes()).hexdigest(),
                         "0a777ca9c19b9abf419dca6d36f399f827651de760bdee8914b20782e6f6de78")
        self.assertEqual(self.record["executables"]["combine-plain"],
                         "aacaf6f5acde50a3b1ec431836bc3c90a2417356508c32441c61cf287fda9847")
        self.assertEqual(self.record["executables"]["combine-alpha"],
                         "e815ffb83b55e8d7cc61b441fd352424f6383ad5efff1faa416ed26ea555ebaf")
        for device in json.loads((HERE / "router-results.json").read_bytes())["devices"]:
            cc = {"sm_86": "86", "sm_120a": "120"}[device["target"]]
            for case in device["checks"]:
                key = probes.key("router", cc, case["mode"])
                self.assertEqual(self.record["executables"][key], case["sha256"])

    def test_zero_exit_or_pass_substring_alone_never_suffices(self):
        for i in (0, 3, 13):
            original = self.record["runs"][i]
            for change in ({"stdout": ""}, {"stdout": "PASS\n"}, {"stdout": "extra\n" + original["stdout"]},
                           {"stderr": "warning\n"}, {"stderr": None}, {"exit": 1}, {"exit": False},
                           {"sha256": "0" * 64}, {"device": "other"}):
                row = {**original, **change}
                case = list(probes.cases())[i]
                with self.subTest(i=i, change=change), self.assertRaises(ValueError):
                    probes.check(row, case, self.record["executables"])

    def test_reject_missing_extra_repeated_or_wrong_dispatch(self):
        for change in ("missing", "extra", "duplicate", "dispatch", "reject_count"):
            edited = copy.deepcopy(self.record)
            runs = edited["runs"]
            if change == "missing":
                runs.pop()
            elif change == "extra":
                runs.append(runs[-1])
            elif change == "duplicate":
                runs[-1] = runs[-2]
            elif change == "dispatch":
                runs[-1]["stdout"] = runs[-1]["stdout"].replace("NV8211=1", "NV8211=0")
            else:
                runs[-1]["stdout"] = runs[-1]["stdout"].replace("rejected_K17=5", "rejected_K17=0")
            with self.subTest(change=change), self.assertRaises(ValueError):
                probes.validate(edited)


if __name__ == "__main__":
    unittest.main()
