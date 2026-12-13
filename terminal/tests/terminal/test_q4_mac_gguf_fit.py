"""What the Control says about an Unsloth GGUF quant on a Mac (one unified memory pool): a quant that does not fit the pool is never reported as fitting.

Measured on an M5 Max (Q4-METAL2, 2026-12-04): UD-Q8_K_XL holds 11.9 GB of dense weights (BF16 and Q8_0) before the expert arena; a 16 GB Mac plans a 1.9 GB arena
and a footprint of 13.9 GB against a cap of 10.2 GB (the engine itself says OVER THE CAP), a 32 GB Mac plans 13.9 GB of arena and holds the cap.  The Control's rule
(qwen4_fit.gguf_plan, setup.qwen4_gguf_advise) counts the trunk and the PLE table whole, which is the safe side: below the pool a quant needs it answers "drive"
with a warning, never "unified".  This file pins that for the Mac pools of 16 to 128 GB, so a later change of the rule cannot call a 16 GB Mac a fit for Q8_K_XL.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
from strata_control import qwen4_fit as QF  # noqa: E402

BIG = ("UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL")


def advise(pool: float, build: str) -> dict:
    return setup.qwen4_gguf_advise(pool, pool, unified=True, ctx=8192, vision=False, mtp=True, build=build)


class MacGgufFit(unittest.TestCase):
    def test_q8_k_xl_never_fits_a_16_gb_mac(self):
        a = advise(16, "UD-Q8_K_XL")
        self.assertEqual(a["mode"], "drive")
        self.assertNotEqual(a["mode"], "unified")
        self.assertGreater(a["ram_need_gib"], 16 + QF.UMA_RESERVE_GIB)
        self.assertTrue(any("needs about" in w for w in a["warnings"]), a["warnings"])

    def test_no_quant_above_q4_fits_a_pool_under_its_need(self):
        for pool in (16, 24, 32, 48):
            for b in BIG:
                a = advise(pool, b)
                self.assertEqual(a["mode"], "drive", (pool, b))
                self.assertTrue(a["warnings"], (pool, b))

    def test_the_mode_follows_the_need(self):
        for pool in (16, 24, 32, 48, 64, 128):
            for b in F.GGUF_BUILDS:
                a = advise(pool, b)
                need = QF.gguf_plan(pool, pool, unified=True, ctx=8192, mtp=True, kv=F.kv_default(b), build=b)
                fits = need[0] + QF.gguf_ple_bytes(b) / QF.GIB <= pool - QF.UMA_RESERVE_GIB
                self.assertEqual(a["mode"], "unified" if fits else "drive", (pool, b))
                self.assertEqual(bool(a["warnings"]), not fits, (pool, b, a["warnings"]))

    def test_the_big_pool_holds_every_quant(self):
        for b in F.GGUF_BUILDS:
            self.assertEqual(advise(128, b)["mode"], "unified", b)

    def test_a_16_gb_mac_holds_no_gguf_quant_resident(self):
        for b in F.GGUF_BUILDS:
            self.assertEqual(advise(16, b)["mode"], "drive", b)


class MacGgufVerdict(unittest.TestCase):
    """The catalog row's word (tools/strata_mcp.py _qwen4_verdict, which the app's model list shows): a quant whose files do not fit the Mac's RAM is not "fits"."""

    def test_the_catalog_word_for_a_16_gb_mac(self):
        from strata_control import fit_label
        from tools import strata_mcp
        for b in F.GGUF_BUILDS:
            q4 = advise(16, b)
            foot = (QF.gguf_trunk_bytes(b) + QF.gguf_ple_bytes(b)) / 1e9
            word = strata_mcp.Strata._qwen4_verdict(q4, foot, 16, 0.0)
            self.assertNotEqual(word, fit_label.FITS, b)
        q4 = advise(128, "UD-Q8_K_XL")
        self.assertEqual(strata_mcp.Strata._qwen4_verdict(q4, 60.6, 128, 0.0), fit_label.FITS)


if __name__ == "__main__":
    unittest.main()
