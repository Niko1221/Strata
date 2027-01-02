"""Qwen4 on AMD (hip): the switch qwen4_fit.HIP_SPILL_PLAIN.  Auto starts a .strata tier plain where its experts spill out of the card's video memory (qwen4_fit.HIP_SPILL_PLAIN_WHY), except on the
RX 6000 class since 0.2.34 (measured on the main route: Rdna2OnTheMainRoute below).  The runner of these tests shows no AMD card, so the rule is on for the classes that pin it.

Measured 2026-12-15 (AMD-ONE, boxia RX 6700 XT 12 GB, Compact v3, the Control's own argv): MTP --spec 2 x1.02 at a short chat, x0.97 at a 4K prompt, and greedy ids at 4K differed from plain in 2 of 3
rounds.  The fit number is the Control's own (qwen4_fit.vram_need_gib at 128K, int8 K/V, with the draft layer).  Drafting MTP by name (or --mtp on) still starts the drafter; a card that holds the tier, a unified
pool (Strix Halo), a card whose memory could not be read, the GGUF builds and the other backends are what they were.
"""

from __future__ import annotations

import unittest

from unittest import mock

from strata_control import drafting, qwen4_fit

TIERS = ("Compact", "Balanced", "Ultra")


def need(build):
    return qwen4_fit.vram_need_gib(build, qwen4_fit.DEFAULT_CONTEXT, mtp=True, kv="int8")


def cfg(name, mode="auto"):
    return {"model_name": name, "backend": "hip", "drafting": mode, "qwen4_mtp": "/m/Qwen4-35B-A3B-MTP.strata",
            "args": ["--model", f"/m/{name}.strata", "--max-ctx", "131072", "--kv", "int8", "--mtp", "/m/Qwen4-35B-A3B-MTP.strata", "--spec", "2"]}


@mock.patch.object(qwen4_fit, "HIP_SPILL_PLAIN", True)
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


@mock.patch.object(qwen4_fit, "HIP_SPILL_PLAIN", True)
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


class Rdna2OnTheMainRoute(unittest.TestCase):
    """0.2.34: the rule is off for the RX 6000 class (HIP_SPILL_PLAIN_OFF_ARCHS), measured on the main route (boxia RX 6700 XT 12 GB, Compact v3, 0.1.83, plain vs MTP --spec 3, 3 rounds): d0 x1.42,
    d4k x1.10, d16k x1.08, p4k x1.02, ids the same 12 / 12.  RDNA3 too (owner 2026-12-17: quality is the gate): an RX 7900 XT with Balanced (spills) was faster with MTP (d0 x1.60,
    d4k x1.34, d16k x1.37) and its golden against BF16 equals plain's (top-1 0.97483 / KL 0.015729 vs 0.97656 / 0.015502), although its ids differ from plain.  RDNA4 keeps the rule."""

    def test_a_spilled_tier_keeps_the_draft_layer_on_an_rx_6000_and_an_rx_7000_card(self):
        self.assertTrue(qwen4_fit.HIP_SPILL_PLAIN)
        for b in TIERS:
            for gib in (8.0, 12.0, need(b) - 0.5):
                for arch in ("gfx1031", "gfx1100", "gfx1101", "gfx1102"):
                    self.assertIsNone(qwen4_fit.mtp_auto_off_build(b, gib, "hip", archs=[arch]), (b, gib, arch))
                self.assertEqual(qwen4_fit.mtp_auto_off_build(b, gib, "hip", archs=["gfx1201"]), qwen4_fit.HIP_SPILL_PLAIN_WHY, (b, gib))

    def test_auto_starts_the_drafter_on_a_12_gb_rx_6700_xt(self):
        from strata_control import qwen4_family
        c = cfg("Qwen4-35B-A3B-Compact")
        with mock.patch.object(qwen4_family, "_hip_archs_detected", return_value=["gfx1031"]):
            d = drafting.apply(c, backend="hip", vram_mib=12272.0)
        self.assertEqual(d.drafter, "mtp")
        self.assertIn("--mtp", c["args"])

if __name__ == "__main__":
    unittest.main()
