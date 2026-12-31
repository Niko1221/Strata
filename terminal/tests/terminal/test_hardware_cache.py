"""The on-disk hardware cache: a new `strata launch` must not wait for the cold-GPU probe again.

The hardware read is a row of `nvidia-smi` calls; the first one after the GPU has gone cold blocks in the
kernel driver while the firmware starts. A young on-disk answer is served at once and re-read in the
background, so the TUI opens immediately. Offline: `_hardware` is stubbed, no probe runs."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import strata_mcp as M  # noqa: E402


class HardwareCacheFile(unittest.TestCase):
    def make_strata(self, root: Path) -> M.Strata:
        s = M.Strata(root, ROOT)
        s.data_dir = lambda: root  # hardware() refreshes disk_free from this; keep it in the temp folder
        return s

    def test_first_read_stores_and_new_process_serves_from_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reads = []
            first = self.make_strata(root)
            first._hardware = lambda: reads.append(1) or {"os": "Linux", "gpus": []}
            with mock.patch.object(first, "_refresh_hardware_later", return_value=None):
                self.assertEqual(first.hardware()["os"], "Linux")
            self.assertEqual(len(reads), 1)
            self.assertTrue((root / M.STATE_DIR / "hardware-cache.json").is_file())

            second = self.make_strata(root)
            second._hardware = lambda: (_ for _ in ()).throw(AssertionError("cold probe must not run"))
            with mock.patch.object(second, "_refresh_hardware_later", return_value=None) as refresh:
                self.assertEqual(second.hardware()["os"], "Linux")
            refresh.assert_called_once()

    def test_hours_old_on_disk_answer_is_still_served(self):
        # The disk answer outlives the in-memory TTL: a launch hours after the last one must not re-pay the
        # cold-GPU probe either; the background refresh corrects it meanwhile.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s = self.make_strata(root)
            path = s._hw_cache_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"ts": time.time() - 12 * 3600, "hw": {"os": "Old"}}), encoding="utf-8")
            s._hardware = lambda: (_ for _ in ()).throw(AssertionError("cold probe must not run"))
            with mock.patch.object(s, "_refresh_hardware_later", return_value=None) as refresh:
                self.assertEqual(s.hardware()["os"], "Old")
            refresh.assert_called_once()

    def test_stale_on_disk_answer_is_not_served(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s = self.make_strata(root)
            path = s._hw_cache_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"ts": time.time() - M.Strata.HW_DISK_TTL_S - 1, "hw": {"os": "Old"}}), encoding="utf-8")
            s._hardware = lambda: {"os": "Fresh"}
            with mock.patch.object(s, "_refresh_hardware_later", return_value=None):
                self.assertEqual(s.hardware()["os"], "Fresh")

    def test_future_and_nan_timestamps_are_not_served(self):
        # A future ts gives a negative age and a "NaN" ts a NaN age; both passed `age >= TTL` and were served as hits.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s = self.make_strata(root)
            path = s._hw_cache_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            s._hardware = lambda: {"os": "Fresh"}
            for ts in (time.time() + M.Strata.HW_DISK_TTL_S + 1, float("nan"), float("inf")):
                path.write_text(json.dumps({"ts": ts, "hw": {"os": "Old"}}), encoding="utf-8")
                with mock.patch.object(s, "_refresh_hardware_later", return_value=None):
                    self.assertEqual(s.hardware()["os"], "Fresh", f"ts={ts} must miss")
            path.write_text(json.dumps({"ts": time.time() - 100, "hw": {"os": "Old"}}), encoding="utf-8")
            s._hw_cache = None                             # a new launch: no in-memory answer to serve
            s._hardware = lambda: (_ for _ in ()).throw(AssertionError("a 100 s old answer must hit"))
            with mock.patch.object(s, "_refresh_hardware_later", return_value=None) as refresh:
                self.assertEqual(s.hardware()["os"], "Old")
            refresh.assert_called_once()

    def test_fresh_true_bypasses_the_on_disk_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s = self.make_strata(root)
            s._hardware = lambda: {"os": "Fresh"}
            with mock.patch.object(s, "_refresh_hardware_later", return_value=None):
                s.hardware()
            s._hardware = lambda: {"os": "Newer"}
            with mock.patch.object(s, "_refresh_hardware_later", return_value=None):
                self.assertEqual(s.hardware(fresh=True)["os"], "Newer")


if __name__ == "__main__":
    unittest.main()
