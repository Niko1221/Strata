"""mac_fit capability descriptor for macOS memory planning."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import mac_fit  # noqa: E402


class MacDescriptorTest(unittest.TestCase):
    def test_qwen_is_arena_and_inkling_is_mapped(self):
        qwen = mac_fit.capability("qwen", "Q2_0")
        self.assertIsNotNone(qwen)
        self.assertEqual(qwen["memory_style"], "arena")
        self.assertEqual(qwen["args_provider"], "qwen")
        self.assertEqual(qwen["engine_component"], "strata")
        self.assertIn("overhead_gb", qwen)
        self.assertEqual(qwen["min_ram_gb"], 16)
        self.assertIn("min_engine_version", qwen)
        self.assertEqual(qwen["resident_metric"], "rss")

        for fam in ("unsloth", "gyro"):
            d = mac_fit.capability(fam, "UD-Q4_K_XL" if fam == "unsloth" else "Gyro-S")
            self.assertIsNotNone(d, fam)
            self.assertEqual(d["memory_style"], "arena", fam)

        ink = mac_fit.capability("inkling-2-mini", "SQ-10")
        self.assertIsNotNone(ink)
        self.assertEqual(ink["memory_style"], "mapped")
        self.assertEqual(ink["args_provider"], "inkling")
        self.assertEqual(ink["engine_component"], "strata-inkling")
        self.assertEqual(ink["resident_metric"], "rss")
        self.assertEqual(ink["min_ram_gb"], 16)

    def test_unknown_family_returns_none(self):
        self.assertIsNone(mac_fit.capability("unknown-family", "X"))
        self.assertIsNone(mac_fit.capability("", ""))

    def test_inkling_is_not_in_app_families(self):
        self.assertNotIn("inkling-2-mini", mac_fit.APP_FAMILIES)
        self.assertNotIn("inkling", mac_fit.APP_FAMILIES)


if __name__ == "__main__":
    unittest.main()
