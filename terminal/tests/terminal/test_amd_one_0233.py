"""AMD-ONE (0.2.33): the Qwen4 main route on AMD (hip) - the MTP depth per card family and DFlash2 only on RDNA4."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import drafting
from strata_control import qwen4_family as F


class MtpDepthOnHip(unittest.TestCase):
    def test_gfx11_and_gfx12_draft_four_deep_every_other_hip_card_three(self):
        for archs in (["gfx1100"], ["gfx1151"], ["gfx1201"], ["gfx1200"], ["gfx1100", "gfx1201"], ["gfx1101:xnack-"]):
            self.assertEqual(F.main_spec_deep_backend("hip", archs=archs), "hip-wmma", archs)
        for archs in (["gfx1031"], ["gfx1030"], ["gfx906"], ["gfx1100", "gfx1031"], []):
            self.assertEqual(F.main_spec_deep_backend("hip", archs=archs), "hip", archs)          # an older card, a mixed set or a card the Control cannot read: 3
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", main=True, main_deep="hip-wmma"), ["--mtp", "/m/rt", "--spec", "4"])
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", main=True, main_deep="hip"), ["--mtp", "/m/rt", "--spec", "3"])
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", main=True, main_deep="hip-wmma", spec_k=3), ["--mtp", "/m/rt", "--spec", "3"])   # a K of the config's own wins

    def test_the_depth_follows_the_cards_this_pc_shows_when_none_are_given(self):
        with mock.patch.object(F, "_hip_archs_detected", return_value=["gfx1201"]):
            self.assertEqual(F.main_spec_deep_backend("hip"), "hip-wmma")
        with mock.patch.object(F, "_hip_archs_detected", return_value=["gfx1031"]):
            self.assertEqual(F.main_spec_deep_backend("hip"), "hip")
        self.assertIsNone(F.main_spec_deep_backend("sycl"))


class Qwen4DflashTwoOnAmd(unittest.TestCase):
    def test_only_rdna4_passes_the_gate(self):
        self.assertTrue(drafting.qwen4_arch_ok("hip", ["gfx1201"]))
        self.assertTrue(drafting.qwen4_arch_ok("hip", ["gfx1200", "gfx1201"]))
        self.assertTrue(drafting.qwen4_arch_ok("hip", "gfx1201"))
        for archs in (["gfx1100"], ["gfx1151"], ["gfx1031"], ["gfx1201", "gfx1100"], [], None):
            self.assertFalse(drafting.qwen4_arch_ok("hip", archs), archs)                            # RDNA3 / 3.5: wide windows change the answer; unknown: no
        self.assertTrue(drafting.qwen4_arch_ok("cuda", ["sm_86"]))                                   # unchanged elsewhere
        self.assertTrue(drafting.qwen4_arch_ok("sycl", []))
        self.assertFalse(drafting.qwen4_arch_ok("metal", []))

    def test_auto_stays_the_mtp_and_dflash2_by_name_runs_only_on_rdna4(self):
        name = "qwen4-35b-a3b-ultra"
        with mock.patch.object(drafting, "qwen4_auto_plain", return_value=False):
            self.assertEqual(drafting.choice_of("auto", model_name=name, backend="hip", archs=["gfx1201"]), "mtp")     # Auto does not pick DFlash2 for Qwen4 (no default change)
            with mock.patch.object(drafting, "engine_reads_qwen4_dflash2", return_value=True), mock.patch.object(drafting, "is_qwen4_strata_tier", return_value=False):
                self.assertEqual(drafting.choice_of("dflash2", model_name=name, backend="hip", archs=["gfx1201"]), "dflash2")
                self.assertEqual(drafting.choice_of("dflash2", model_name=name, backend="hip", archs=["gfx1100"]), "mtp")
                self.assertEqual(drafting.choice_of("dflash2", model_name=name, backend="hip", archs=["gfx1151"]), "mtp")

    def test_the_main_engine_probe_reads_its_strings_on_the_hip_main_route(self):
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "strata"
            exe.write_bytes(b"\0" * 64 + b"unsupported DF2P geometry (check attention heads, 512-wide GEMM tiles, convolution)" + b"\0" + b"--draft-tap" + b"\0" * 64)
            self.assertTrue(drafting.engine_reads_qwen4_dflash2(str(exe), strata_tier=False))
            bare = Path(td) / "strata-old"
            bare.write_bytes(b"\0" * 64 + b"--draft-tap" + b"\0" * 64)
            self.assertFalse(drafting.engine_reads_qwen4_dflash2(str(bare), strata_tier=False))

    def test_a_tier_on_the_hip_main_route_is_not_a_q4lite_start(self):
        with mock.patch.object(F, "uses_standalone_host", return_value=False):
            self.assertFalse(drafting.is_qwen4_strata_tier("qwen4-35b-a3b-ultra", backend="hip"))
        with mock.patch.object(F, "uses_standalone_host", return_value=True):
            self.assertTrue(drafting.is_qwen4_strata_tier("qwen4-35b-a3b-ultra", backend="hip"))

    def test_rdna4_is_a_tested_card(self):
        self.assertIn("gfx1201", drafting.QWEN4_TESTED_ARCHS)


if __name__ == "__main__":
    unittest.main()
