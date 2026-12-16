"""A calibration Strata measured on one engine is not applied on its own to another (strata_control/calibration.py engine_key / stale_words, setup.setup_calibration)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import setup  # noqa: E402
from strata_control import calibration  # noqa: E402

ENTRY = {"settings": {"--spec": "2"}, "env": {}, "tok_s": 40.0, "date": "2026-11-01"}
CFG = {"exe": "component:strata-engine", "args": ["--max-context", "65536"], "model_name": "m"}


class StaleWords(unittest.TestCase):

    def test_same_engine_is_fine_another_version_or_epoch_is_not(self):
        now = {"version": "0.1.74", "tuning_epoch": 0}
        self.assertIsNone(calibration.stale_words({**ENTRY, "engine": {"version": "0.1.74", "tuning_epoch": 0}}, now))
        self.assertIn("0.1.62", calibration.stale_words({**ENTRY, "engine": {"version": "0.1.62", "tuning_epoch": 0}}, now))
        self.assertIsNotNone(calibration.stale_words({**ENTRY, "engine": {"version": "0.1.74", "tuning_epoch": 3}}, now))

    def test_an_entry_with_no_engine_is_an_older_measurement_and_an_unreadable_engine_judges_nothing(self):
        self.assertIn("earlier engine", calibration.stale_words(ENTRY, {"version": "0.1.74", "tuning_epoch": 0}))
        self.assertIsNone(calibration.stale_words(ENTRY, None))
        self.assertIsNone(calibration.stale_words(None, {"version": "0.1.74", "tuning_epoch": 0}))


class SetupAppliesOnlyToTheSameEngine(unittest.TestCase):

    def call(self, entry, now):
        warned = []
        with mock.patch.object(setup, "saved_calibration", return_value=entry), mock.patch.object(calibration, "engine_key", return_value=now), \
                mock.patch.object(setup, "warn", lambda m="", *a: warned.append(str(m))):
            return setup.setup_calibration(dict(CFG), False), warned

    def test_the_measurement_of_the_same_engine_is_used(self):
        got, warned = self.call({**ENTRY, "engine": {"version": "0.1.74", "tuning_epoch": 0}}, {"version": "0.1.74", "tuning_epoch": 0})
        self.assertEqual(got["settings"], {"--spec": "2"})
        self.assertEqual(warned, [])

    def test_the_measurement_of_an_older_engine_is_not_applied_and_says_how_to_measure_again(self):
        for entry in ({**ENTRY, "engine": {"version": "0.1.62", "tuning_epoch": 0}}, dict(ENTRY)):
            got, warned = self.call(entry, {"version": "0.1.74", "tuning_epoch": 0})
            self.assertIsNone(got)
            self.assertTrue(warned and "--calibrate" in warned[0], warned)

    def test_an_engine_that_cannot_be_read_keeps_what_was_saved(self):
        got, warned = self.call(dict(ENTRY), None)
        self.assertEqual(got["settings"], {"--spec": "2"})


if __name__ == "__main__":
    unittest.main()
