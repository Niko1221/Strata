"""Regression tests for #13149: concurrent setup_module() calls must wait for import instead of returning fallback tables."""

from __future__ import annotations

import importlib.util
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parent.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from tools import strata_mcp


class SetupModuleRaceTests(unittest.TestCase):
    def test_concurrent_tables_waits_for_setup_import(self):
        with TemporaryDirectory() as tmp:
            s = strata_mcp.Strata(root=Path(tmp), src=TERMINAL_DIR)
            entered = threading.Event()
            release = threading.Event()
            real_spec = importlib.util.spec_from_file_location
            calls = 0

            def gated_spec(*args, **kwargs):
                nonlocal calls
                calls += 1
                entered.set()
                assert release.wait(timeout=10), "timed out waiting to release setup.py import"
                return real_spec(*args, **kwargs)

            bg_result: list[object] = []
            fg_result: list[tuple] = []

            def bg():
                bg_result.append(s.setup_module())

            def fg():
                fg_result.append(s.tables())

            with mock.patch.object(strata_mcp.importlib.util, "spec_from_file_location", side_effect=gated_spec):
                t_bg = threading.Thread(target=bg)
                t_bg.start()
                self.assertTrue(entered.wait(timeout=5))

                t_fg = threading.Thread(target=fg)
                t_fg.start()
                # Foreground reader must block until background import completes, not fall back early.
                t_fg.join(timeout=0.2)
                self.assertTrue(t_fg.is_alive(), "tables() returned early while setup.py was still importing")

                release.set()
                t_bg.join(timeout=10)
                t_fg.join(timeout=10)

            self.assertEqual(calls, 1)
            self.assertIsNotNone(bg_result[0])
            models, families, contexts, source = fg_result[0]
            self.assertEqual(source, "setup.py")
            self.assertGreater(len(families), len(strata_mcp.FALLBACK_FAMILIES))
            self.assertIn("qwen4-35b-a3b", families)
            self.assertIn("nemochonk", families)
            self.assertIn("glimmer", families)

    def test_failed_import_still_falls_back_cleanly(self):
        with TemporaryDirectory() as tmp:
            missing_src = Path(tmp) / "empty_src"
            missing_src.mkdir()
            s = strata_mcp.Strata(root=Path(tmp), src=missing_src)
            _, families, _, source = s.tables()
            self.assertEqual(families, strata_mcp.FALLBACK_FAMILIES)
            self.assertIn("built-in", source)
            self.assertTrue(s._setup_tried)
            self.assertIsNone(s.setup_module())


if __name__ == "__main__":
    unittest.main()
