"""PR #10138 fork #87 (c): the install tool knows NemoChonk's sizes: strata_mcp own_size_names() and sizes_of() read NEMOCHONK_FAMILIES (setup.py)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from strata_control import nemochonk_family as F  # noqa: E402
from tools import strata_mcp as M  # noqa: E402


class McpKnowsNemochonk(unittest.TestCase):
    def setUp(self):
        self.s = M.Strata(ROOT)

    def test_the_family_table_is_in_setup(self):
        table = getattr(self.s.setup_module(), "NEMOCHONK_FAMILIES", None) or {}
        self.assertTrue(table)
        for fam in table.values():
            self.assertEqual(set(fam["models"]), set(F.offered_builds()))

    def test_own_size_names_has_both_builds(self):
        names = self.s.own_size_names()
        for b in F.offered_builds():
            self.assertIn(b, names)

    def test_sizes_of_lists_the_builds_of_the_family(self):
        fam = next(iter((getattr(self.s.setup_module(), "NEMOCHONK_FAMILIES", None) or {})))
        self.assertEqual(set(self.s.sizes_of(list(F.offered_builds()), fam)), set(F.offered_builds()))


if __name__ == "__main__":
    unittest.main()
