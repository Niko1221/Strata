"""tools/test_xe_telemetry_win.py - the two readings that need arithmetic (load and power) for the Windows Intel reader.

    python -m pytest tools/test_xe_telemetry_win.py   (py-tools runs it)

The Level Zero calls themselves need an Arc card and are not testable on a build machine; what can go wrong without
one is the arithmetic between two readings, so that is what these tests pin down: a first reading is unknown (not
zero), counters that move backwards are unknown (not a negative number), and both results are bounded.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / "engine" / "sycl" / "serve"))
import xe_telemetry_win  # noqa: E402


class Load(unittest.TestCase):
    def test_the_first_reading_is_unknown_not_idle(self):
        """A group seen for the first time has no delta: saying 0 % would look idle while the card is busy."""
        self.assertIsNone(xe_telemetry_win._util_pct(None, (500, 1_000)))
        self.assertIsNone(xe_telemetry_win._util_pct((0, 0), None))

    def test_busy_time_over_wall_time(self):
        # half the period active: 50 %; a quarter: 25 %
        self.assertEqual(xe_telemetry_win._util_pct((0, 0), (500_000, 1_000_000)), 50.0)
        self.assertEqual(xe_telemetry_win._util_pct((250, 1_000), (500, 2_000)), 25.0)

    def test_a_counter_that_goes_back_or_a_clock_that_stands_still_is_unknown(self):
        """The driver resets the counters on a power state change, and the timestamp can repeat between two reads."""
        self.assertIsNone(xe_telemetry_win._util_pct((900, 2_000), (100, 3_000)))     # active went back
        self.assertIsNone(xe_telemetry_win._util_pct((100, 2_000), (200, 2_000)))     # no time passed
        self.assertIsNone(xe_telemetry_win._util_pct((100, 3_000), (200, 2_000)))     # clock went back

    def test_the_result_is_a_percentage(self):
        self.assertEqual(xe_telemetry_win._util_pct((0, 0), (2_000, 1_000)), 100.0)   # clamped
        self.assertEqual(xe_telemetry_win._util_pct((0, 0), (0, 1_000)), 0.0)


class Power(unittest.TestCase):
    def test_microjoules_over_microseconds_is_watts(self):
        # 100 J in 1 s = 100 W; the SDK counts energy in uJ and time in us
        self.assertEqual(xe_telemetry_win._watts((0, 0), (100_000_000, 1_000_000)), 100.0)
        self.assertEqual(xe_telemetry_win._watts((0, 0), (50_000_000, 2_000_000)), 25.0)

    def test_the_first_reading_or_a_reset_counter_is_unknown(self):
        self.assertIsNone(xe_telemetry_win._watts(None, (1, 1)))
        self.assertIsNone(xe_telemetry_win._watts((0, 0), None))
        self.assertIsNone(xe_telemetry_win._watts((9_000, 2_000), (10, 3_000)))       # energy went back
        self.assertIsNone(xe_telemetry_win._watts((0, 5_000), (10, 5_000)))           # no time passed


if __name__ == "__main__":
    unittest.main()
