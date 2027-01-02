"""A pack start ALWAYS gets an explicit `--ram-gib` (ncx's own default pins the free RAM less 20 GiB; the engine's newer default pins everything less 2 GiB): in "Full performance" and in "Leave room for my work", on a
discrete card, on a unified-memory PC (Strix Halo: ~31.6 GiB visible system RAM, the GPU carve-out is NOT part of it) and in every machine size.  The only starts without it: the Mac engine (no such flag), a community
GGUF (the PR engine has none), and a RAM that cannot be read at all (then the engine's own default stands)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_nemochonk_memory_rule import EXPERTS, Start, cfg, value  # noqa: E402


class RamGibAlwaysPassed(unittest.TestCase):
    def test_both_profiles_on_every_machine_size(self):
        for total, avail in ((16, 12), (24, 20), (31.6, 29.0), (32, 28), (64, 60), (128, 120), (256, 250)):
            for profile in ("performance", "work", None):
                a = Start(total, avail, (24.0,)).args(cfg(profile))
                self.assertIn("--ram-gib", a, f"{total} GB RAM, profile {profile}")
                gib = float(value(a, "--ram-gib"))
                self.assertGreaterEqual(gib, 0.0)
                self.assertLessEqual(gib, EXPERTS + 0.01)                                # never more than the experts need
                self.assertLessEqual(gib, avail - 2.0 + 0.01)                            # the system keeps at least its 2 GiB of the free RAM

    def test_a_unified_memory_pc_pins_the_free_system_ram_less_the_reserve(self):
        """Strix Halo: 31.6 GiB visible system RAM (the GPU carve-out is outside it), 29 GiB free."""
        perf = float(value(Start(31.6, 29.0, ()).args(cfg("performance", backend="hip")), "--ram-gib"))
        work = float(value(Start(31.6, 29.0, ()).args(cfg("work", backend="hip")), "--ram-gib"))
        self.assertEqual(perf, 27.0)                                                     # 29 free - 2: the carve-out and the 2 GiB are not pinned
        self.assertEqual(work, 22.0)                                                     # 29 free - 7 (a fifth of 31.6 rounded up = 7, inside 5..8)
        self.assertLess(perf, 31.6 - 2.0)

    def test_the_flag_is_in_the_arguments_serve_hands_the_engine(self):
        a = Start(64, 60, (24.0,)).args(cfg("work"))
        self.assertEqual(a.count("--ram-gib"), 1)

    def test_the_exceptions_are_only_the_three_named(self):
        self.assertNotIn("--ram-gib", Start(0, 0, (24.0,)).args(cfg("performance")))                       # RAM unreadable: the engine's own default
        self.assertNotIn("--ram-gib", Start(64, 60, (24.0,)).args(cfg("performance", backend="metal")))    # the Mac engine has no such flag


if __name__ == "__main__":
    unittest.main()
