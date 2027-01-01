import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from flash_replay import Observation, first_change, read_lanes, score_delta, shares, window, output_row  # noqa: E402


class Replay(unittest.TestCase):
    def test_last_update_governs_exactly_the_next_call(self):
        rows = [{"before": "0.300", "applied": "0.350"}]
        self.assertEqual(shares(rows), [77, 90])
        rows.append({"before": "0.300", "applied": "0.300"})
        with self.assertRaises(ValueError):
            shares(rows)

    def test_stop_when_input_diverges(self):
        baseline = [Observation(0, "a", 51, 0), Observation(1, "b", 51, 0)]
        candidate = [Observation(0, "a", 77, 0), Observation(1, "c", 77, 1)]
        diff = first_change(baseline, candidate)
        self.assertEqual(diff["intent"], 0)
        self.assertIsNone(diff["eligible"])
        self.assertEqual(diff["stop"], "different input")

    def test_pin_fallback_and_missing_lane_evidence(self):
        a = [Observation(0, "a", 77, 0, ((5, -1),))]
        b = [Observation(0, "a", 90, 1, ((5, -1),))]
        self.assertEqual(first_change(a, b)["stop"], "unchanged lanes at first count change")
        b = [Observation(0, "a", 90, 1)]
        self.assertEqual(first_change(a, b)["stop"], "missing dispatch")
        b = [Observation(0, "a", 90, 1, ((5, 1),))]
        self.assertEqual(first_change(a, b)["stop"], "different lanes")

        b = [Observation(0, "a", 90, 1, ((7, 1),))]
        self.assertEqual(first_change(a, b)["stop"], "different input")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "needs NumPy for score captures")
    def test_signed_zero_and_ulp(self):
        import numpy as np
        positive = np.array([0.0, 1.0], dtype="<f4")
        negative = np.array([-0.0, 1.0], dtype="<f4")
        delta = score_delta(positive, negative)
        self.assertFalse(delta["bitwise"])
        self.assertEqual(delta["max_ulp"], 0)
        negative[1] = np.nextafter(negative[1], np.float32(2.0))
        self.assertEqual(score_delta(positive, negative)["max_ulp"], 1)
        negative[0] = np.nan
        with self.assertRaises(ValueError):
            score_delta(positive, negative)

    def test_separate_admissions_and_simultaneous_output_rows(self):
        self.assertEqual([output_row(i) for i in (0, 2, 3, 9, 12, 26, 27)], [0, 0, 1, 3, 4, 60, 64])
        self.assertEqual([window(i) for i in (0, 1, 2, 3, 4, 7, 63, 65)], [0, 1, 2, 3, 4, 4, 60, 65])

    def test_detect_bad_sidecar(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "dispatch.log"
            routes = [(12, 2, 1, "8:2:0 2:1:1 7:1:2")]
            p.write_text("12 2 2 | 8:1 2:0 8:1 7:-2\n")
            self.assertEqual(list(read_lanes(p, routes))[0][0], (8, 1))
            p.write_text("12 2 2 | 8:1 2:0 8:1 6:-2\n")
            with self.assertRaises(ValueError):
                list(read_lanes(p, routes))
            p.write_text("")
            with self.assertRaises(ValueError):
                list(read_lanes(p, routes))


if __name__ == "__main__":
    unittest.main()
