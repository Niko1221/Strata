"""Review finding (6): the catalog's conversation-memory figure of NemoChonk uses the real K/V rate of each format; bf16 (the engine default) when nothing is said."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import catalog as C
from strata_control import models
from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit as N


class KvRate(unittest.TestCase):
    def rate(self, kv):
        cat = object.__new__(C.Catalog)
        return C.Catalog.kv_gb(cat, 1_000_000, kv, "nemochonk")

    def test_each_format_uses_its_own_rate(self):
        per_layer = {"bf16": 1152, "q8_0": 672, "q4_0": 416}
        for fmt, b in per_layer.items():
            self.assertAlmostEqual(self.rate(fmt), 8 * b * 1_000_000 / 2 ** 30 * 1.073741824, places=6, msg=fmt)
        self.assertGreater(self.rate("bf16"), self.rate("q8_0"))
        self.assertGreater(self.rate("q8_0"), self.rate("q4_0"))

    def test_nothing_said_or_another_models_word_is_the_default_bf16(self):
        self.assertAlmostEqual(self.rate(None), self.rate("bf16"), places=9)
        self.assertAlmostEqual(self.rate("int8"), self.rate("bf16"), places=9)        # the launcher's default word for the other families
        self.assertAlmostEqual(self.rate("fp16"), self.rate("bf16"), places=9)
        self.assertAlmostEqual(self.rate(""), self.rate("bf16"), places=9)
        self.assertEqual(F.DEFAULT_KV, "bf16")

    def test_it_is_not_the_old_fp8_rate(self):
        fp8 = 8 * 640 * 1_000_000 / 2 ** 30 * 1.073741824
        self.assertGreater(self.rate("bf16"), fp8 * 1.7)                                # bf16 is 1152 / 640 of the old figure


if __name__ == "__main__":
    unittest.main()
