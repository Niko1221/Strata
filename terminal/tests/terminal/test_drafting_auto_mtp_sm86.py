"""Auto on CUDA sm_86 (RTX 30 / A-series) starts the MTP for Flash-Next IQ3_S on a card whose memory is known and that is not of the streaming class: it measured faster than DFlash2
there (drafting.AUTO_MTP_FASTER; boston RTX A6000 at 24 GB, 2026-12-15: 4K prompt 86.9 against 80.0 tok/s, greedy ids identical with pinned flags). Only the measured set; a card-class entry
still wins (the 12 GB streaming class); a card with no memory signal keeps the general rule; DFlash2 chosen by name still starts DFlash2; sm_89 / sm_120 are what they were.
"""

from __future__ import annotations

import unittest
from unittest import mock

from strata_control import drafting

IQ3S = "qwen3.8-flash-next-iq3_s"
Q4 = "qwen3.8-flash-next-unsloth-ud-q4_k_xl"
V31 = "qwen3.8-flash-next-unsloth-ud-iq4_xs-v31"


def choice(asked, name, arch, vram_mib):
    with mock.patch.object(drafting, "ENGINE_SERVES_DFLASH2", True), mock.patch.object(drafting, "can_run_dflash2", lambda *a, **k: True):
        return drafting.choice_of(asked, model_name=name, family="qwen3.8-flash-next", backend="cuda", archs=[arch], args=[], vram_mib=vram_mib)


class Sm86(unittest.TestCase):
    def test_the_entry_is_the_measured_set_on_sm_86_only(self):
        self.assertEqual(set(drafting.AUTO_MTP_FASTER), {("cuda", "sm_86", "iq3_s")})
        self.assertIn("86.9", drafting.AUTO_MTP_FASTER[("cuda", "sm_86", "iq3_s")])
        self.assertNotIn(("cuda", "sm_86"), drafting.AUTO_MTP)          # not a fault: DFlash2 may still stand in for a missing MTP layer there

    def test_auto_is_the_mtp_for_iq3_s_on_a_resident_sm_86(self):
        for vram in (24576, 49152):
            self.assertTrue(drafting.auto_mtp_faster("cuda", ["sm_86"], IQ3S, args=[], vram_mib=vram), vram)
            self.assertEqual(choice("auto", IQ3S, "sm_86", vram), "mtp", vram)

    def test_unmeasured_sets_no_signal_and_named_dflash2_are_unchanged(self):
        for name in (Q4, V31):
            self.assertEqual(choice("auto", name, "sm_86", 24576), "dflash2", name)
        self.assertEqual(choice("auto", IQ3S, "sm_86", None), "dflash2")            # no card memory: the general rule
        self.assertEqual(choice("dflash2", IQ3S, "sm_86", 24576), "dflash2")

    def test_the_streaming_class_keeps_its_own_entries(self):
        self.assertFalse(drafting.auto_mtp_faster("cuda", ["sm_86"], IQ3S, args=[], vram_mib=12288))
        self.assertEqual(choice("auto", IQ3S, "sm_86", 12288), "mtp")               # the class entry (MTP), as before
        self.assertEqual(choice("auto", V31, "sm_86", 12288), "dflash2")            # the class entry (DFlash2), as before

    def test_other_cuda_cards_are_unchanged(self):
        for arch in ("sm_89", "sm_120"):
            self.assertFalse(drafting.auto_mtp_faster("cuda", [arch], IQ3S, args=[], vram_mib=24576), arch)
            self.assertEqual(choice("auto", IQ3S, arch, 24576), "dflash2", arch)


if __name__ == "__main__":
    unittest.main()
