"""PR #10138 fork #88 (1): Catalog.resolve knows NemoChonk's sizes: our two builds, and the community size names setup itself takes (`--model Q4_K_M` with the person's own file)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from strata_cli.launch import catalog as C  # noqa: E402
from strata_control import nemochonk_family as F  # noqa: E402


class Resolve(unittest.TestCase):
    def setUp(self):
        self.cat = C.Catalog(ROOT)

    def test_our_builds(self):
        for b in F.BUILDS:
            self.assertEqual(self.cat.resolve(b.lower(), "nemochonk"), ("nemochonk", b))
            self.assertEqual(self.cat.resolve(b, None), ("nemochonk", b))

    def test_the_community_sizes_of_a_file_the_person_has(self):
        for s in F.COMMUNITY_SIZES:
            # The official GSQ-RCO shorthands take precedence over same-named local quants.
            expected = f"GSQ-RCO-{s}" if f"GSQ-RCO-{s}" in F.GSQRCO_BUILDS else s
            self.assertEqual(self.cat.resolve(s.lower(), "nemochonk"), ("nemochonk", expected))
        self.assertEqual(self.cat.resolve("bf16-mxfp4", "nemochonk"), ("nemochonk", "BF16-MXFP4"))

    def test_an_unknown_size_is_still_an_error_with_the_offered_ones(self):
        with self.assertRaises(ValueError) as e:
            self.cat.resolve("Q9_Z", "nemochonk")
        self.assertIn("Ultra", str(e.exception))

    def test_other_families_do_not_take_the_community_names(self):
        with self.assertRaises(ValueError):
            self.cat.resolve("BF16-MXFP4", "qwen")


if __name__ == "__main__":
    unittest.main()
