"""Qwen4 on AMD (hip, strata-q4-lite): Auto starts a .strata tier plain where its experts spill out of the card's video memory (qwen4_fit.HIP_SPILL_PLAIN_WHY).

Measured 2026-12-15 (AMD-ONE, boxia RX 6700 XT 12 GB, Compact v3, the Control's own argv): MTP --spec 2 x1.02 at a short chat, x0.97 at a 4K prompt, and greedy ids at 4K differed from plain in 2 of 3
rounds.  The fit number is the Control's own (qwen4_fit.vram_need_gib at 128K, int8 K/V, with the draft layer).  Drafting MTP by name (or --mtp on) still starts the drafter; a card that holds the tier, a unified
pool (Strix Halo), a card whose memory could not be read, the GGUF builds and the other backends are what they were.
"""

from __future__ import annotations

import unittest

from strata_control import drafting, qwen4_fit

TIERS = ("Compact", "Balanced", "Ultra")


def need(build):
    return qwen4_fit.vram_need_gib(build, qwen4_fit.DEFAULT_CONTEXT, mtp=True, kv="int8")


def cfg(name, mode="auto"):
    return {"model_name": name, "backend": "hip", "drafting": mode, "qwen4_mtp": "/m/Qwen4-35B-A3B-MTP.strata",
            "args": ["--model", f"/m/{name}.strata", "--max-ctx", "131072", "--kv", "int8", "--mtp", "/m/Qwen4-35B-A3B-MTP.strata", "--spec", "2"]}


class TheRule(unittest.TestCase):
    def test_a_spilled_tier_is_plain_under_auto(self):
        for b in TIERS:
            for gib in (12.0, need(b) - 0.5):
                self.assertEqual(qwen4_fit.mtp_auto_off_build(b, gib, "hip"), qwen4_fit.HIP_SPILL_PLAIN_WHY, (b, gib))
                self.assertFalse(qwen4_fit.mtp_auto_on(gib, False, b, "AMD Radeon RX 6700 XT", "hip"), (b, gib))
                self.assertEqual(qwen4_fit.mtp_mode_resolved("auto", gib, False, b, "AMD Radeon", "hip"), "off", (b, gib))
                self.assertTrue(drafting.qwen4_auto_plain("hip", "qwen4-35b-a3b-" + b.lower(), gib * 1024.0), (b, gib))

    def test_the_cases_the_older_tests_now_leave_to_this_file(self):
        """The setup / unknown-memory tests moved to cards that hold the tier; the spilled cards they used are plain under Auto here."""
        for build, gib in (("Balanced", 24.0), ("Compact", 8.0), ("Compact", 12.0), ("Ultra", 24.0), ("Ultra", 16.0)):
            self.assertFalse(qwen4_fit.mtp_auto_on(gib, False, build, None, "hip"), (build, gib))
            self.assertEqual(qwen4_fit.mtp_mode_resolved("auto", gib, False, build, None, "hip"), "off", (build, gib))
        for vram in (None, 0, 0.0):                                                     # memory not read on an AMD card: Auto keeps the draft layer
            for build in TIERS:
                self.assertTrue(qwen4_fit.mtp_auto_on(vram, False, build, None, "hip"), (build, vram))
                self.assertEqual(qwen4_fit.mtp_mode_resolved("auto", vram, False, build, None, "hip"), "auto", (build, vram))

    def test_a_card_that_holds_the_tier_keeps_auto_on(self):
        for b in TIERS:
            self.assertIsNone(qwen4_fit.mtp_auto_off_build(b, need(b) + 0.5, "hip"), b)
            self.assertTrue(qwen4_fit.mtp_auto_on(need(b) + 0.5, False, b, "AMD Radeon", "hip"), b)

    def test_unified_unknown_gguf_and_other_backends_are_unchanged(self):
        self.assertTrue(qwen4_fit.mtp_auto_on(None, True, "Compact", "AMD Radeon 8060S", "hip"))            # Strix Halo: one pool
        self.assertTrue(qwen4_fit.mtp_auto_on(None, False, "Compact", "AMD Radeon", "hip"))                 # memory not read: on (VRAM_UNKNOWN_MTP_LINE)
        self.assertIsNone(qwen4_fit.mtp_auto_off_build("UD-Q4_K_XL", 12.0, "hip"))                        # a GGUF build: not measured, as before
        self.assertTrue(qwen4_fit.mtp_auto_on(12.0, False, "UD-Q4_K_XL", "AMD Radeon", "hip"))
        for b in ("Compact", "Balanced"):
            self.assertTrue(qwen4_fit.mtp_auto_on(12.0, False, b, "NVIDIA GeForce RTX 3060", "cuda"), b)  # CUDA: its own rule (Ultra only)
            self.assertTrue(qwen4_fit.mtp_auto_on(12.0, False, b, None, "metal"), b)

    def test_the_words_of_the_person_win(self):
        self.assertEqual(qwen4_fit.mtp_mode_resolved("on", 12.0, False, "Compact", "AMD Radeon", "hip"), "on")

    def test_the_note_says_why(self):
        note = qwen4_fit.mtp_auto_note(12.0, "AMD Radeon RX 6700 XT", "Compact", "hip")
        self.assertIn("Compact", note)
        self.assertIn("AMD", note)
        self.assertIn("--mtp on", note)


class StartDecision(unittest.TestCase):
    def test_auto_starts_a_spilled_compact_plain(self):
        c = cfg("Qwen4-35B-A3B-Compact")
        d = drafting.apply(c, backend="hip", vram_mib=12272.0)
        self.assertEqual(d.drafter, "off")
        self.assertEqual(d.note, drafting.QWEN4_PLAIN_HIP)
        self.assertIs(c["mtp"], False)
        self.assertNotIn("--mtp", c["args"])

    def test_drafting_mtp_by_name_still_starts_the_drafter(self):
        c = cfg("Qwen4-35B-A3B-Compact", "mtp")
        d = drafting.apply(c, backend="hip", vram_mib=12272.0)
        self.assertEqual(d.drafter, "mtp")
        self.assertIn("--mtp", c["args"])

    def test_a_card_that_holds_compact_keeps_the_drafter(self):
        c = cfg("Qwen4-35B-A3B-Compact")
        d = drafting.apply(c, backend="hip", vram_mib=24560.0)
        self.assertEqual(d.drafter, "mtp")
        self.assertIn("--mtp", c["args"])


if __name__ == "__main__":
    unittest.main()
