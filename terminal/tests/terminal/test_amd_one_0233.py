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
    def test_every_amd_class_passes_the_gate(self):
        for archs in (["gfx1201"], ["gfx1200", "gfx1201"], "gfx1201", ["gfx1100"], ["gfx1101"], ["gfx1102"], ["gfx1103"], ["gfx1150"], ["gfx1151"],
                      ["gfx1030"], ["gfx1031"], ["gfx1032"], ["gfx1201", "gfx1100"], ["gfx1036", "gfx1100"], ["gfx1100:xnack-"], ["gfx1031", "gfx1100"]):
            self.assertTrue(drafting.qwen4_arch_ok("hip", archs), archs)                             # owner 0.2.33: DFlash2 by name on every AMD class
        for archs in (["gfx906"], ["gfx90a"], ["gfx1100", "gfx906"], [], None):
            self.assertFalse(drafting.qwen4_arch_ok("hip", archs), archs)                            # an arch of no class, or none that can be read
        self.assertTrue(drafting.qwen4_arch_ok("cuda", ["sm_86"]))                                   # unchanged elsewhere
        self.assertTrue(drafting.qwen4_arch_ok("sycl", []))
        self.assertTrue(drafting.qwen4_arch_ok("metal", []))                                         # MAC-DF2 (0.2.33): the Mac passes the gate; the engine probe decides

    def test_the_window_is_capped_at_the_widest_exact_one_per_class(self):
        self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1201"]), 6)                           # RDNA4: as before (exact at 4 to 8)
        for a in ("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151"):
            self.assertEqual(drafting.qwen4_window_for("hip", [a]), 5, a)                             # RDNA3 / 3.5: windows of 6 and more change the ids
        self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1201", "gfx1100"]), 5)                 # several cards: the narrowest
        for a in ("gfx1030", "gfx1031", "gfx1032"):
            self.assertEqual(drafting.qwen4_window_for("hip", [a]), 6, a)                             # RDNA2: windows 4 and 6 exact (RX 6700 XT)
        self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1036", "gfx1201"]), 6)                 # an iGPU beside the card does not count
        self.assertEqual(drafting.qwen4_window_for("cuda", ["sm_86"]), drafting.QWEN4_GGUF_WINDOW)   # unchanged elsewhere
        self.assertEqual(drafting.qwen4_window_for("cuda", ["sm_86"], strata_tier=True), drafting.QWEN4_STRATA_WINDOW)

    def test_auto_stays_the_mtp_and_dflash2_by_name_runs_on_every_amd_class(self):
        name = "qwen4-35b-a3b-ultra"
        with mock.patch.object(drafting, "qwen4_auto_plain", return_value=False):
            for a in ("gfx1201", "gfx1100", "gfx1151"):
                self.assertEqual(drafting.choice_of("auto", model_name=name, backend="hip", archs=[a]), "mtp", a)     # Auto never picks DFlash2 for Qwen4 on AMD
            with mock.patch.object(drafting, "engine_reads_qwen4_dflash2", return_value=True), mock.patch.object(drafting, "is_qwen4_strata_tier", return_value=False):
                for a in ("gfx1201", "gfx1100", "gfx1151"):
                    self.assertEqual(drafting.choice_of("dflash2", model_name=name, backend="hip", archs=[a]), "dflash2", a)
                self.assertEqual(drafting.choice_of("dflash2", model_name=name, backend="hip", archs=["gfx906"]), "mtp")
                d = drafting.decide("dflash2", model_name=name, backend="hip", archs=["gfx1100"], blocked=True, mtp_here=True)
                self.assertEqual(d.drafter, "mtp")                                                     # several requests at once: never DFlash2
                d = drafting.decide("dflash2", model_name=name, backend="hip", archs=["gfx906"], mtp_here=True)
                self.assertEqual((d.drafter, d.note), ("mtp", drafting.NOT_THIS_CARD))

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


class MtpDepthFollowsTheEnginesCard(unittest.TestCase):
    """The depth is decided by the card the engine runs on (the config's card, else the Automatic choice), and an integrated chip beside a card with memory of
    its own does not count (a Linux AM5 PC lists its iGPU in the KFD topology)."""

    def depth(self, cfg, kfd, vram=None, environ=None, platform="linux"):
        from serve import qwen4_kind as K
        return F.main_spec_deep_backend("hip", archs=K.engine_card_archs({"backend": "hip", **cfg}, kfd=kfd, vram_mib=vram or {}, environ=environ or {}, platform=platform))

    def test_an_igpu_beside_an_rx_7900_leaves_the_7900_four_deep(self):
        for igpu in ("gfx1036", "gfx1103"):
            self.assertEqual(self.depth({}, {0: igpu, 1: "gfx1100"}, {0: 512, 1: 20464}), "hip-wmma", igpu)          # Automatic: the 7900, not the iGPU at ordinal 0
            self.assertEqual(self.depth({}, {0: "gfx1100", 1: igpu}, {0: 20464, 1: 512}), "hip-wmma", igpu)
            self.assertEqual(self.depth({"gpu": 1}, {0: igpu, 1: "gfx1100"}), "hip-wmma", igpu)
            self.assertEqual(F.main_spec_deep_backend("hip", archs=[igpu, "gfx1100"]), "hip-wmma", igpu)             # the PC's own probe: the iGPU is left out too
            with mock.patch.object(F, "_hip_archs_detected", return_value=[igpu, "gfx1201"]):
                self.assertEqual(F.main_spec_deep_backend("hip"), "hip-wmma", igpu)

    def test_7900_beside_6700_follows_the_card_the_engine_runs_on(self):
        kfd = {0: "gfx1100", 1: "gfx1031"}
        self.assertEqual(self.depth({"gpu": 0}, kfd), "hip-wmma")
        self.assertEqual(self.depth({"gpu": 1}, kfd), "hip")
        self.assertEqual(self.depth({}, kfd, {0: 20464, 1: 12272}), "hip-wmma")                                       # Automatic: device 0, the 7900
        self.assertEqual(self.depth({}, kfd, environ={"HIP_VISIBLE_DEVICES": "1"}), "hip")                           # the person's own choice of the 6700
        self.assertEqual(self.depth({"args": ["--device", "1"]}, kfd), "hip")
        self.assertEqual(self.depth({"gpu": [0, 1]}, kfd), "hip")                                                     # a split over both: the older card decides

    def test_strix_halo_alone_is_four_deep(self):
        self.assertEqual(self.depth({}, {0: "gfx1151"}), "hip-wmma")
        self.assertEqual(F.main_spec_deep_backend("hip", archs=["gfx1151"]), "hip-wmma")

    def test_a_card_that_cannot_be_read_is_three_deep(self):
        from serve import qwen4_kind as K
        self.assertIsNone(K.engine_card_archs({"backend": "hip"}, kfd={}, platform="linux"))
        self.assertIsNone(K.engine_card_archs({"backend": "hip"}, kfd={0: "gfx1100"}, platform="win32"))           # Windows: the probe, which drops UMA parts itself
        with mock.patch.object(F, "_hip_archs_detected", return_value=[]):
            self.assertEqual(F.main_spec_deep_backend("hip"), "hip")
        self.assertEqual(F.main_spec_deep_backend("hip", archs=[]), "hip")
        with mock.patch.object(F, "_hip_archs_detected", return_value=[]):
            self.assertEqual(self.depth({"gpu": 3}, {0: "gfx1100"}), "hip")                                           # a card the topology does not list


class AmdOneEngineRoute(unittest.TestCase):
    """Owner 0.2.33 "AMD one engine": a .strata tier on an AMD card of a gated class (QWEN4_HIP_MAIN_CLASSES) runs on the main `strata` by default; any other AMD card keeps
    strata-q4-lite; STRATA_QWEN4_ON_MAIN still overrides either way; several requests at once stay on strata-q4-lite (not measured on the main route)."""

    def setUp(self):
        self.p = mock.patch.object(F, "engine_declares", lambda flag, components=None: flag == "strata_on_main")
        self.p.start()

    def tearDown(self):
        self.p.stop()

    def on_main(self, archs, env=None, parallel=1, build="Ultra"):
        with mock.patch.object(F, "_hip_archs_detected", return_value=list(archs)):
            return F.uses_main_converter(build, "hip", env=env if env is not None else {}, parallel=parallel)

    def test_every_gated_class_moves_and_nothing_else(self):
        for cls, members in F.QWEN4_HIP_MAIN_CLASSES.items():
            for a in members:
                for b in F.BUILDS:
                    self.assertTrue(self.on_main([a], build=b), (cls, a, b))
                    with mock.patch.object(F, "_hip_archs_detected", return_value=[a]):
                        self.assertEqual(F.program_for(b, "hip", env={}), F.GGUF_PROGRAM, (a, b))
        gated = {a for m in F.QWEN4_HIP_MAIN_CLASSES.values() for a in m}
        for a in ("gfx906", "gfx90a", "gfx1010"):
            self.assertNotIn(a, gated)
            self.assertFalse(self.on_main([a]), a)                                                    # a class that is not gated keeps strata-q4-lite
        self.assertFalse(self.on_main([]))                                                            # a card that cannot be read: strata-q4-lite

    def test_the_r9700_moves(self):
        self.assertIn("gfx1201", F.QWEN4_HIP_MAIN_CLASSES["gfx12"])
        self.assertTrue(self.on_main(["gfx1201"]))
        self.assertTrue(self.on_main(["gfx1036", "gfx1201"]))                                        # the iGPU beside it does not count
        self.assertFalse(self.on_main(["gfx1201", "gfx906"]))                                         # a second card of no gated class: strata-q4-lite

    def test_the_radeon_890m_moves(self):
        self.assertIn("gfx1150", F.QWEN4_HIP_MAIN_CLASSES["gfx11"])                                  # 0.2.34: Strix Point on the main strata (owner 2026-12-16)
        self.assertTrue(self.on_main(["gfx1150"]))
        self.assertTrue(F.main_route_default("Compact", "hip", archs=["gfx1150"]))

    def test_the_switch_and_several_requests_still_decide(self):
        self.assertFalse(self.on_main(["gfx1201"], env={F.QWEN4_ON_MAIN_ENV: "0"}))
        self.assertTrue(self.on_main(["gfx906"], env={F.QWEN4_ON_MAIN_ENV: "1"}))
        self.assertFalse(self.on_main(["gfx1201"], parallel=4))
        self.assertTrue(F.main_route_default("Ultra", "hip", archs=["gfx1201"]))
        self.assertFalse(F.main_route_default("Ultra", "hip", archs=["gfx906"]))
        self.assertFalse(F.main_route_default("UD-Q4_K_XL", "hip", archs=["gfx1201"]))               # not a tier
        self.assertTrue(F.main_route_default("Ultra", "cuda"))                                        # unchanged elsewhere

    def test_the_several_requests_choice_stays_where_strata_q4_lite_serves_it(self):
        # a tier on the main route by default still starts several requests on strata-q4-lite (Strix Halo's --parallel): the choice is still offered
        with mock.patch.object(F, "_hip_archs_detected", return_value=["gfx1151"]), mock.patch.object(F, "strata_parallel_ready", return_value=True):
            for b in F.BUILDS:
                self.assertTrue(F.uses_main_converter(b, "hip", env={}), b)
                self.assertTrue(F.parallel_offered(b, "hip"), b)
        with mock.patch.object(F, "_hip_archs_detected", return_value=["gfx1151"]), mock.patch.object(F, "strata_parallel_ready", return_value=False):
            self.assertFalse(F.parallel_offered("Ultra", "hip"))                                       # an engine without the flag: not offered, as before


if __name__ == "__main__":
    unittest.main()
