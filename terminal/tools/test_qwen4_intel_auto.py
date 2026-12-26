"""Intel Arc Auto drafter rule (INT-0178, REVIEW-INTEL B1): on sycl Auto = the draft layer (MTP) only for a GSQ-RCO build or Compact / Balanced AND a discrete card that holds the whole build with
the drafter (qwen4_fit.vram_need_gib(build, DEFAULT_CONTEXT, mtp=True) for a tier, the quant's vram_min_gib for a GSQ-RCO build); every UD build, Ultra, a card that does not hold it, a shared-memory iGPU and
a card that cannot be read start plain + lookup.  MTP and DFlash2 by name stay selectable.  CUDA, HIP and Metal are unchanged."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import drafting, qwen4_family as F, qwen4_fit  # noqa: E402


def name(build):
    return "qwen4-35b-a3b-" + build.lower()


class SyclAutoRule(unittest.TestCase):
    def test_the_numbers_come_from_the_fit_table(self):
        for b in ("Compact", "Balanced", "Ultra"):
            self.assertEqual(qwen4_fit.sycl_auto_mtp_need_gib(b), qwen4_fit.vram_need_gib(b, qwen4_fit.DEFAULT_CONTEXT, mtp=True, kv="int8"))
        for b in F.GSQ_BUILDS:
            self.assertEqual(qwen4_fit.sycl_auto_mtp_need_gib(b), qwen4_fit.gguf_vram_min_gib(b))
        for b in (g for g in F.GGUF_BUILDS if g not in F.GSQ_BUILDS):
            self.assertEqual(qwen4_fit.sycl_auto_mtp_need_gib(b), qwen4_fit.sycl_drafter_need_gib(b, "mtp"), b)
        for b in ("nonsense", None):
            self.assertIsNone(qwen4_fit.sycl_auto_mtp_need_gib(b), b)

    def test_ud_builds_and_ultra_follow_fit_for_mtp_and_use_dflash2_on_battlemage(self):
        for b in ("Ultra", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q6_K_XL"):
            need = qwen4_fit.sycl_auto_mtp_need_gib(b)
            self.assertIsNotNone(need, b)
            # MTP auto on SYCL requires the whole build to fit; spills remain plain for MTP
            self.assertFalse(qwen4_fit.mtp_auto_on(need - 0.5, False, b, None, "sycl"), b)
            self.assertTrue(drafting.qwen4_auto_plain("sycl", name(b), (need - 0.5) * 1024.0), b)
            self.assertTrue(qwen4_fit.mtp_auto_on(need + 0.5, False, b, None, "sycl"), b)
            self.assertFalse(drafting.qwen4_auto_plain("sycl", name(b), (need + 0.5) * 1024.0), b)
            # U1: Auto on Battlemage (default/bmg archs) picks DFlash2; Alchemist falls back to MTP when resident or off when spilling
            self.assertEqual(drafting.choice_of("auto", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=["bmg-g31"], vram_mib=(need - 0.5) * 1024.0), "dflash2", b)
            self.assertEqual(drafting.choice_of("auto", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=["acm-g10"], vram_mib=(need + 0.5) * 1024.0), "mtp", b)
            self.assertEqual(drafting.choice_of("auto", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=["acm-g10"], vram_mib=(need - 0.5) * 1024.0), "off", b)

    def test_tiers_and_gsq_need_the_whole_build_on_the_card(self):
        for b in ("Compact", "Balanced", "Ultra", *F.GSQ_BUILDS):
            need = qwen4_fit.sycl_auto_mtp_need_gib(b)
            self.assertFalse(qwen4_fit.mtp_auto_on(need - 0.5, False, b, None, "sycl"), b)
            self.assertTrue(drafting.qwen4_auto_plain("sycl", name(b), (need - 0.5) * 1024.0), b)
            self.assertTrue(qwen4_fit.mtp_auto_on(need + 0.5, False, b, None, "sycl"), b)
            self.assertFalse(drafting.qwen4_auto_plain("sycl", name(b), (need + 0.5) * 1024.0), b)
            self.assertEqual(drafting.choice_of("auto", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=["acm-g10"], vram_mib=(need + 0.5) * 1024.0), "mtp", b)
            self.assertEqual(drafting.choice_of("auto", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=["acm-g10"], vram_mib=(need - 0.5) * 1024.0), "off", b)
            self.assertEqual(drafting.choice_of("auto", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=["bmg-g31"], vram_mib=(need + 0.5) * 1024.0), "dflash2", b)

    def test_an_8_gb_card_and_a_card_nobody_can_read_are_plain(self):
        for b in ("Compact", "GSQ-RCO-IQ2_S"):
            self.assertFalse(qwen4_fit.mtp_auto_on(8.0, False, b, None, "sycl"))
            self.assertFalse(qwen4_fit.mtp_auto_on(None, False, b, None, "sycl"))
            self.assertTrue(drafting.qwen4_auto_plain("sycl", name(b), None))
            self.assertEqual(drafting.choice_of("auto", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=["acm-g10"], vram_mib=None), "off")

    def test_a_shared_memory_igpu_is_plain(self):
        for b in ("Compact", "Balanced", "GSQ-RCO-IQ3_S"):
            self.assertFalse(qwen4_fit.mtp_auto_on(None, True, b, None, "sycl"))
            self.assertFalse(qwen4_fit.mtp_auto_on(64.0, True, b, None, "sycl"))

    def test_by_name_the_drafter_starts_where_the_build_fits(self):
        for b in ("UD-Q4_K_XL", "Ultra", "Compact", "GSQ-RCO-IQ3_S"):
            self.assertEqual(drafting.choice_of("mtp", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=48 * 1024.0), "mtp", b)
            self.assertEqual(drafting.choice_of("mtp", model_name=name(b), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=None), "mtp", b)          # unknown video memory: as before
        self.assertEqual(qwen4_fit.mtp_mode_resolved("on", 48.0, False, "Ultra", None, "sycl"), "on")
        self.assertEqual(qwen4_fit.mtp_mode_resolved("on", None, False, "Ultra", None, "sycl"), "on")
        self.assertEqual(qwen4_fit.mtp_mode_resolved("auto", 8.0, False, "UD-Q4_K_XL", None, "sycl"), "off")
        self.assertEqual(qwen4_fit.mtp_mode_resolved("auto", 48.0, False, "GSQ-RCO-IQ3_S", None, "sycl"), "auto")
        self.assertIn("plain decoding", qwen4_fit.mtp_auto_note(8.0, None, "Compact", "sycl"))

    def test_cuda_hip_and_metal_are_unchanged(self):
        # the same answers as before the Intel rule: a unified pool is on, a discrete card of 6 GB or more is on, Ultra is off only on a CUDA card that does not hold it
        for be in ("cuda", "hip", "metal", None):
            self.assertTrue(qwen4_fit.mtp_auto_on(None, True, "UD-Q4_K_XL", None, be))
            self.assertTrue(qwen4_fit.mtp_auto_on(8.0, False, "UD-Q4_K_XL", None, be))
            self.assertFalse(qwen4_fit.mtp_auto_on(4.0, False, "Compact", None, be))
            self.assertTrue(qwen4_fit.mtp_auto_on(16.0, False, "GSQ-RCO-IQ2_S", None, be))
        self.assertFalse(qwen4_fit.mtp_auto_on(16.0, False, "Ultra", None, "cuda"))
        self.assertFalse(qwen4_fit.mtp_auto_on(16.0, False, "Ultra", None, "hip"))          # AMD: a spilled tier starts plain under Auto (qwen4_fit.HIP_SPILL_PLAIN_WHY; off for the RX 6000 class only: tests/terminal/test_qwen4_hip_spill_plain.py)
        self.assertTrue(qwen4_fit.mtp_auto_on(32.0, False, "Ultra", None, "hip"))
        for be in ("cuda", "hip", "metal"):
            for b in ("UD-Q4_K_XL", "Compact", "GSQ-RCO-IQ2_S"):
                self.assertFalse(drafting.qwen4_auto_plain(be, name(b), 24 * 1024.0), (be, b))
            self.assertFalse(drafting.qwen4_auto_plain(be, name("UD-Q4_K_XL"), None))
        self.assertTrue(drafting.qwen4_auto_plain("cuda", name("Ultra"), 16 * 1024.0))
        self.assertFalse(drafting.qwen4_auto_plain("cuda", name("Ultra"), 48 * 1024.0))


class SyclGgufMtpFlags(unittest.TestCase):
    """GATE-INTEL: a GGUF build with the draft layer on Intel Arc also gets --mtp-q4 proj --mtp-hnorm stream (sycl only; the tiers do not get them yet)."""

    def test_unit(self):
        base = F.mtp_engine_args("/m/rt", "auto", gguf=True)
        self.assertNotIn("--mtp-q4", base)
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", gguf=True, sycl=False), base)
        got = F.mtp_engine_args("/m/rt", "auto", gguf=True, sycl=True)
        self.assertEqual(got, base + ["--mtp-q4", "proj", "--mtp-hnorm", "stream"])
        self.assertEqual(F.mtp_engine_args("/m/rt", "off", gguf=True, sycl=True), [])
        self.assertEqual(F.mtp_engine_args(None, "auto", gguf=True, sycl=True), [])
        for kw in ({"gguf": False}, {"metal": True}, {"mac_gguf": True}):      # the tiers, a Mac: no Intel pair
            self.assertNotIn("--mtp-q4", F.mtp_engine_args("/m/x", "auto", sycl=True, **kw), kw)

    def test_the_start_argv(self):
        import os
        import tempfile
        from unittest import mock
        from serve import qwen4_kind, server
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = root / "m"
            m.mkdir()
            rt = m / "mtp-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"x")
            for n in ("trunk40.gguf", "shard2.gguf", "profile.bin"):
                (m / n).write_bytes(b"x")
            pack = root / "pack"
            pack.mkdir()
            exe = root / "strata.exe" if os.name == "nt" else root / "strata"
            exe.write_bytes(b"strata stub\n--mtp-draft-vocab FILE (or --mtp DIR\n--draft-fallback\n")
            for be, want in (("sycl", True), ("cuda", False), ("hip", False)):
                args = F.gguf_engine_args(m / "trunk40.gguf", m / "shard2.gguf", pack=pack, profile=m / "profile.bin", ctx=65536, kv="int8", backend=be)
                cfg = {"exe": str(exe), "arch": F.ARCH, "backend": be, "model_name": "qwen4-35b-a3b-gsq-rco-iq3_s", "args": args, "qwen4_mtp": str(rt), "qwen4_mtp_mode": "auto", "drafting": "mtp"}
                with mock.patch.object(drafting, "hardware_for", return_value=(be, [])), mock.patch.object(server, "drafting_vram_mib", return_value=48 * 1024.0):
                    argv = server.engine_args(cfg, str(exe), announce=False)
                self.assertIn("--mtp", argv, be)
                self.assertEqual("--mtp-q4" in argv, want, be)
                if want:
                    self.assertEqual(argv[argv.index("--mtp-q4") + 1], "proj")
                    self.assertEqual(argv[argv.index("--mtp-hnorm") + 1], "stream")
                    self.assertEqual(argv.count("--mtp-q4"), 1)
                else:
                    self.assertNotIn("--mtp-hnorm", argv, be)
                off = {**cfg, "drafting": "off", "qwen4_mtp_mode": "off"}
                with mock.patch.object(drafting, "hardware_for", return_value=(be, [])), mock.patch.object(server, "drafting_vram_mib", return_value=48 * 1024.0):
                    argv_off = server.engine_args(off, str(exe), announce=False)
                self.assertNotIn("--mtp-q4", argv_off, be)
                self.assertNotIn("--mtp-hnorm", argv_off, be)
                own = {**cfg, "args": [*args, "--mtp-q4", "all"]}
                with mock.patch.object(drafting, "hardware_for", return_value=(be, [])), mock.patch.object(server, "drafting_vram_mib", return_value=48 * 1024.0):
                    argv_own = server.engine_args(own, str(exe), announce=False)
                self.assertEqual(argv_own.count("--mtp-q4"), 1, be)
                self.assertEqual(argv_own[argv_own.index("--mtp-q4") + 1], "all", "the person's own value stays")


class NamedDrafterNeedsTheBuildOnTheCard(unittest.TestCase):
    """GATE-INTEL B2 (B70, Windows, 4K, 64 greedy tokens): UD-Q6_K_XL (partial VRAM) with MTP 1/64 against the lookup start, UD-Q4_K_XL (resident) 64/64.  On Intel Arc a drafter picked by name (MTP or DFlash2) is
    not started for a build that does not fit the card with that drafter: plain + lookup and one plain note.  Unknown video memory and every other backend: as before."""
    B70 = 31.79 * 1024.0                 # MiB, what the Windows telemetry reads for the 32 GB card

    def test_the_numbers(self):
        self.assertTrue(qwen4_fit.sycl_drafter_unfit("UD-Q6_K_XL", 31.79, "mtp"))
        self.assertFalse(qwen4_fit.sycl_drafter_unfit("UD-Q6_K_XL", 31.79, "dflash2"))      # 0.2.37: DFlash2 stays ON under spill on SYCL BMG (128/128 exact, +87% TG)
        self.assertTrue(qwen4_fit.sycl_drafter_unfit("UD-Q8_K_XL", 31.79, "mtp"))
        self.assertFalse(qwen4_fit.sycl_drafter_unfit("UD-Q8_K_XL", 31.79, "dflash2"))
        for b in ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q5_K_XL", "Compact", "Balanced", "Ultra", "GSQ-RCO-IQ3_S"):
            for d in ("mtp", "dflash2"):
                self.assertFalse(qwen4_fit.sycl_drafter_unfit(b, 31.79, d), (b, d))
        self.assertTrue(qwen4_fit.sycl_drafter_unfit("UD-Q4_K_XL", 24.0, "mtp"))
        self.assertTrue(qwen4_fit.sycl_drafter_unfit("Compact", 12.0, "mtp"))
        self.assertFalse(qwen4_fit.sycl_drafter_unfit("Compact", 12.0, "dflash2"))
        self.assertFalse(qwen4_fit.sycl_drafter_unfit("UD-Q6_K_XL", None, "mtp"))           # unknown video memory
        self.assertFalse(qwen4_fit.sycl_drafter_unfit("nonsense", 8.0, "mtp"))

    def test_choice_and_decision(self):
        self.assertEqual(drafting.choice_of("mtp", model_name=name("UD-Q6_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70), "off")
        dec = drafting.decide("mtp", model_name=name("UD-Q6_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70)
        self.assertEqual((dec.drafter, dec.note), ("off", drafting.QWEN4_SYCL_NOFIT))
        self.assertEqual(drafting.choice_of("dflash2", model_name=name("UD-Q6_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70), "dflash2")
        self.assertNotEqual(drafting.decide("dflash2", model_name=name("UD-Q6_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70).note, drafting.QWEN4_SYCL_NOFIT)
        self.assertEqual(drafting.choice_of("mtp", model_name=name("UD-Q4_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70), "mtp")
        self.assertEqual(drafting.decide("mtp", model_name=name("UD-Q4_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70).drafter, "mtp")
        self.assertEqual(drafting.decide("mtp", model_name=name("UD-Q6_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=None).drafter, "mtp")      # unknown card: as before
        self.assertIn("does not fit in video memory", drafting.QWEN4_SYCL_NOFIT)
        self.assertEqual(qwen4_fit.SYCL_NOFIT_NOTE, "The draft layer is off for this build on this card: it does not fit in video memory, and on Intel Arc that changes the answers.")

    def start(self, build, backend, mode, vram_mib):
        import os
        import tempfile
        from unittest import mock
        from serve import server
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = root / "m"
            m.mkdir()
            rt = m / "mtp-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"x")
            for n in ("trunk40.gguf", "shard2.gguf", "profile.bin"):
                (m / n).write_bytes(b"x")
            pack = root / "pack"
            pack.mkdir()
            exe = root / "strata.exe" if os.name == "nt" else root / "strata"
            exe.write_bytes(b"strata stub\n--mtp-draft-vocab FILE (or --mtp DIR\n--draft-fallback\n")
            args = F.gguf_engine_args(m / "trunk40.gguf", m / "shard2.gguf", pack=pack, profile=m / "profile.bin", ctx=65536, kv="int8", backend=backend)
            cfg = {"exe": str(exe), "arch": F.ARCH, "backend": backend, "model_name": name(build), "args": args, "qwen4_mtp": str(rt), "qwen4_mtp_mode": "auto", "drafting": mode}
            with mock.patch.object(drafting, "hardware_for", return_value=(backend, [])), mock.patch.object(server, "drafting_vram_mib", return_value=vram_mib):
                return server.engine_args(cfg, str(exe), announce=False)

    def test_the_start_argv(self):
        argv = self.start("UD-Q6_K_XL", "sycl", "mtp", self.B70)
        for flag in ("--mtp", "--mtp-q4", "--mtp-hnorm", "--draft", "--draft-model"):
            self.assertNotIn(flag, argv, ("mtp", flag))
        self.assertEqual(argv[argv.index("--spec") + 1], "2", "mtp")                 # plain + lookup
        argv = self.start("UD-Q4_K_XL", "sycl", "mtp", self.B70)
        self.assertIn("--mtp", argv)
        self.assertIn("--mtp-q4", argv)
        argv = self.start("UD-Q6_K_XL", "sycl", "mtp", None)                            # unknown video memory: the start of before
        self.assertIn("--mtp", argv)
        for be in ("cuda", "hip"):                                                      # CUDA / HIP: a named MTP on the same build is never dropped for the fit
            argv = self.start("UD-Q6_K_XL", be, "mtp", self.B70)
            self.assertIn("--mtp", argv, be)
            self.assertNotIn("--mtp-q4", argv, be)

    def test_setup_mode(self):
        self.assertEqual(qwen4_fit.mtp_mode_resolved("on", 31.79, False, "UD-Q6_K_XL", None, "sycl"), "off")
        self.assertEqual(qwen4_fit.mtp_mode_resolved("on", 31.79, False, "UD-Q4_K_XL", None, "sycl"), "on")
        self.assertEqual(qwen4_fit.mtp_mode_resolved("on", 31.79, False, "UD-Q6_K_XL", None, "cuda"), "on")
        self.assertEqual(qwen4_fit.mtp_mode_resolved("on", 31.79, True, "UD-Q6_K_XL", None, "sycl"), "on")             # a shared-memory pool: not judged here


class WhatTheLinesSay(unittest.TestCase):
    """GATE-INTEL, tip 48db640ebb, the Control's own builder on a B70: (1) `strata launch --plan` printed the fixed "Drafting: MTP sidecar (on ...)" for every Qwen4 build while the argv was plain; (2) the
    "draft layer is off ... does not fit" note was printed twice in one start (the generic start's drafting.apply and sycl_drafter_cfg)."""
    B70 = 31.79 * 1024.0

    def test_the_words_of_an_auto_that_starts_plain(self):
        self.assertEqual(drafting.qwen4_plain_note("sycl"), drafting.QWEN4_PLAIN_SYCL_UNKNOWN)
        self.assertEqual(drafting.qwen4_plain_note("sycl", name("UD-Q4_K_XL"), self.B70), drafting.QWEN4_PLAIN_SYCL)
        self.assertEqual(drafting.qwen4_plain_note("sycl", name("UD-Q6_K_XL"), self.B70), drafting.QWEN4_SYCL_NOFIT)
        self.assertEqual(drafting.QWEN4_PLAIN_SYCL, "On Intel Arc, plain decoding with lookup is as fast as the draft layer for this build; Drafting MTP turns it on")
        for be in ("cuda", "metal", None):
            self.assertEqual(drafting.qwen4_plain_note(be), drafting.QWEN4_PLAIN)
        self.assertEqual(drafting.qwen4_plain_note("hip"), drafting.QWEN4_PLAIN_HIP)         # AMD: a spilled tier (test_qwen4_hip_spill_plain.py)
        d = drafting.decide("auto", model_name=name("UD-Q4_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70)
        self.assertEqual(d.drafter, "mtp")
        d = drafting.decide("auto", model_name=name("UD-Q6_K_XL"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70)
        self.assertEqual((d.drafter, d.note), ("off", drafting.QWEN4_SYCL_NOFIT))
        d = drafting.decide("auto", model_name=name("GSQ-RCO-IQ3_S"), family="qwen4-35b-a3b", backend="sycl", archs=[], vram_mib=self.B70)
        self.assertEqual(d.drafter, "mtp")
        d = drafting.decide("auto", model_name=name("Ultra"), family="qwen4-35b-a3b", backend="cuda", archs=["sm_89"], vram_mib=24 * 1024.0)
        self.assertEqual((d.drafter, d.note), ("off", drafting.QWEN4_PLAIN))

    def plan_line(self, build, mode, vram_mib):
        import tempfile
        from unittest import mock
        from strata_cli.launch import settings as S
        from strata_cli.launch.runner import Runner
        from tests.terminal.launch_support import HW_12, Home, catalog
        cfg = {"model_name": name(build), "backend": "sycl", "args": ["--native", "x.gguf"], "drafting": mode}
        with Home():
            runner = Runner(S.LaunchSettings(family="qwen4-35b-a3b", model=build, context=131072, vision="off", drafting=mode), catalog=catalog(HW_12))
            runner._split_expected = False
            with mock.patch.object(Runner, "installed_state", return_value=(None, cfg)), mock.patch.object(drafting, "detect_hardware", return_value=("sycl", [])), \
                    mock.patch.object(drafting, "card_vram_mib", return_value=vram_mib), mock.patch.object(Runner, "is_qwen4", return_value=True):
                return runner.drafting_plan_line()

    def test_the_plan_line_follows_the_real_decision(self):
        auto_q4 = self.plan_line("UD-Q4_K_XL", "auto", self.B70)
        self.assertEqual(auto_q4, "Drafting: MTP sidecar (on; --mtp off turns it off)")
        self.assertTrue(self.plan_line("UD-Q6_K_XL", "auto", self.B70).startswith("Drafting: off ("))
        self.assertTrue(self.plan_line("UD-Q6_K_XL", "mtp", self.B70).startswith("Drafting: off (the draft layer is off for this build on this card"))
        self.assertEqual(self.plan_line("UD-Q4_K_XL", "mtp", self.B70), "Drafting: MTP sidecar (on; --mtp off turns it off)")        # it fits: the draft layer stays
        self.assertEqual(self.plan_line("GSQ-RCO-IQ3_S", "auto", self.B70), "Drafting: MTP sidecar (on; --mtp off turns it off)")

    def test_the_cuda_plan_line_is_the_old_one(self):
        from unittest import mock
        from strata_cli.launch import settings as S
        from strata_cli.launch.runner import Runner
        from tests.terminal.launch_support import HW_12, Home, catalog
        with Home():
            runner = Runner(S.LaunchSettings(family="qwen4-35b-a3b", model="UD-Q4_K_XL", context=131072, vision="off"), catalog=catalog(HW_12))
            with mock.patch.object(Runner, "installed_state", return_value=(None, {"model_name": name("UD-Q4_K_XL"), "backend": "cuda", "args": []})), \
                    mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_89"])), mock.patch.object(Runner, "is_qwen4", return_value=True):
                self.assertEqual(runner.drafting_plan_line(), "Drafting: MTP sidecar (on; --mtp off turns it off)")

    def test_the_note_is_printed_once_in_a_start(self):
        import io
        import os
        import tempfile
        from contextlib import redirect_stdout
        from unittest import mock
        from serve import server
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = root / "m"
            m.mkdir()
            rt = m / "mtp-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"x")
            for n in ("trunk40.gguf", "shard2.gguf", "profile.bin", "Qwen4-35B-A3B-Compact.strata", "ple.gguf", "MTP.strata"):
                (m / n).write_bytes(b"x")
            pack = root / "pack"
            pack.mkdir()
            exe = root / ("strata.exe" if os.name == "nt" else "strata")
            exe.write_bytes(b"strata stub\n--mtp-draft-vocab FILE (or --mtp DIR\n--draft-fallback\n")
            for build, mode, vram in (("UD-Q6_K_XL", "mtp", self.B70), ("Compact", "mtp", 8 * 1024.0)):
                if build == "Compact":
                    args = F.engine_args(m / "Qwen4-35B-A3B-Compact.strata", ple=m / "ple.gguf", ctx=131072, device=0, backend="sycl")
                    cfg = {"exe": str(exe), "arch": F.ARCH, "backend": "sycl", "model_name": name(build), "args": args, "qwen4_mtp": str(m / "MTP.strata"), "qwen4_mtp_mode": "auto", "drafting": mode}
                else:
                    args = F.gguf_engine_args(m / "trunk40.gguf", m / "shard2.gguf", pack=pack, profile=m / "profile.bin", ctx=65536, kv="int8", backend="sycl")
                    cfg = {"exe": str(exe), "arch": F.ARCH, "backend": "sycl", "model_name": name(build), "args": args, "qwen4_mtp": str(rt), "qwen4_mtp_mode": "auto", "drafting": mode}
                buf = io.StringIO()
                with mock.patch.object(drafting, "hardware_for", return_value=("sycl", [])), mock.patch.object(server, "drafting_vram_mib", return_value=vram), redirect_stdout(buf):
                    server.engine_args(cfg, str(exe), announce=True)
                self.assertEqual(buf.getvalue().count("does not fit in video memory"), 1, (build, mode, buf.getvalue()))
            for build, vram in (("UD-Q6_K_XL", self.B70), ("Compact", 8 * 1024.0)):
                if build == "Compact":
                    args = F.engine_args(m / "Qwen4-35B-A3B-Compact.strata", ple=m / "ple.gguf", ctx=131072, device=0, backend="sycl")
                    cfg = {"exe": str(exe), "arch": F.ARCH, "backend": "sycl", "model_name": name(build), "args": args, "qwen4_mtp": str(m / "MTP.strata"), "qwen4_mtp_mode": "auto", "drafting": "dflash2"}
                else:
                    args = F.gguf_engine_args(m / "trunk40.gguf", m / "shard2.gguf", pack=pack, profile=m / "profile.bin", ctx=65536, kv="int8", backend="sycl")
                    cfg = {"exe": str(exe), "arch": F.ARCH, "backend": "sycl", "model_name": name(build), "args": args, "qwen4_mtp": str(rt), "qwen4_mtp_mode": "auto", "drafting": "dflash2"}
                buf = io.StringIO()
                with mock.patch.object(drafting, "hardware_for", return_value=("sycl", [])), mock.patch.object(server, "drafting_vram_mib", return_value=vram), redirect_stdout(buf):
                    server.engine_args(cfg, str(exe), announce=True)
                self.assertEqual(buf.getvalue().count("does not fit in video memory"), 0, (build, "dflash2", buf.getvalue()))


class KvResidentUnlockedOnIntel(unittest.TestCase):
    """Strata 0.2.37 (B70, SYCL BMG): `--kv-resident 32768` at 128K verified 64/64 exact parity on both Compact-v3 and UD-Q4_K_XL with only 1.0-1.5% decode overhead, and stable 256K context.
    Intel Arc now receives the same `--kv-resident` args as CUDA, HIP and Metal."""

    def test_the_function(self):
        self.assertEqual(F.kv_resident_args(24, 64, 131072), ["--kv-resident", "32768"])
        self.assertEqual(F.kv_resident_args(24, 64, 131072, backend="cuda"), ["--kv-resident", "32768"])
        self.assertEqual(F.kv_resident_args(24, 64, 131072, backend="hip"), ["--kv-resident", "32768"])
        self.assertEqual(F.kv_resident_args(24, 64, 131072, backend="sycl"), ["--kv-resident", "32768"])
        self.assertEqual(F.kv_resident_args(31.79, 64, 131072, kv="int8", backend="SYCL"), ["--kv-resident", "32768"])

    def test_the_run_config_arguments(self):
        for be in ("cuda", "hip", "metal", "sycl", None):
            args = F.gguf_engine_args("/m/trunk40.gguf", "/m/shard2.gguf", pack="/m/pack", profile="/m/profile.bin", ctx=131072, kv="int8", vram_gb=24.0, ram_gb=64.0, backend=be)
            self.assertEqual(args[args.index("--kv-resident") + 1] if "--kv-resident" in args else None, "32768", be)
        sycl = F.gguf_engine_args("/m/trunk40.gguf", "/m/shard2.gguf", pack="/m/pack", profile="/m/profile.bin", ctx=131072, kv="int8", vram_gb=31.79, ram_gb=64.0, backend="sycl")
        self.assertIn("--kv-resident", sycl)
        self.assertEqual(sycl[sycl.index("--kv-resident") + 1], "32768")
        self.assertIn("--max-context", sycl)
        self.assertEqual(sycl[sycl.index("--max-context") + 1], "131072")
        tier = F.engine_args("/m/Qwen4-35B-A3B-Compact.strata", ple="/m/ple.gguf", ctx=131072, device=0, kv="int8", backend="sycl")
        self.assertNotIn("--kv-resident", tier)


class Q2KXLOfferedOnCudaHip(unittest.TestCase):
    """ISTA's Q2_K_XL build's routed types are all covered by the same source files; a user has hardware-run it on CUDA (RTX 5070 Ti), but it is still untested on AMD. Hidden only on Metal (unsupported routed pairs); Intel Arc was its first target."""
    def test_hidden_only_on_metal(self):
        for be in ("cuda", "hip", "sycl", None):
            self.assertIsNone(F.gsq_hidden("GSQ-RCO-Q2_K_XL", be), be)
            self.assertIn("GSQ-RCO-Q2_K_XL", F.offered_builds(be))
        self.assertIsNotNone(F.gsq_hidden("GSQ-RCO-Q2_K_XL", "metal"))
        self.assertNotIn("GSQ-RCO-Q2_K_XL", F.offered_builds("metal"))

    def test_the_0_2_29_app_never_sees_it(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"STRATA_APP_VERSION": "0.2.29"}):
            self.assertIn("needs Strata app", F.gsq_hidden("GSQ-RCO-Q2_K_XL", "sycl") or "")
            self.assertNotIn("GSQ-RCO-Q2_K_XL", F.offered_builds("sycl"))
            self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ2_S", "sycl"))              # the three older GSQ builds are shown to the 0.2.29 app as before
        with mock.patch.dict(os.environ, {"STRATA_APP_VERSION": "0.2.30"}):
            self.assertIsNone(F.gsq_hidden("GSQ-RCO-Q2_K_XL", "sycl"))

    def test_the_three_older_rows_are_v0_2_29s(self):
        for b in ("GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S"):
            row = F.GGUF_QUANTS[b]
            self.assertEqual(row["revision"], "57c1c9fe6aeb68330d48cbe970f17e514896ba88")
            self.assertIn("offset", row["mtp_patch"])
            self.assertEqual(row["backends"], ("cuda", "hip", "sycl", "metal") if b in ("GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S") else ("cuda", "hip", "sycl"))
        self.assertNotIn("mtp_patch", F.GGUF_QUANTS["GSQ-RCO-Q2_K_XL"])
        self.assertEqual(F.GGUF_QUANTS["GSQ-RCO-Q2_K_XL"]["backends"], ("cuda", "hip", "sycl"))


class SyclTierDflash2WithoutTheFlags(unittest.TestCase):
    """INT-0178: the SYCL strata-q4-lite port took the draft flags but not `--draft-fallback none` / `--mtp-draft-vocab FILE` of a DFlash2-alone start.  The port and the
    start code that used it are gone (0.2.34: one engine; a saved config is moved before any start).  What is left is the rule itself, drafting.sycl_tier_df2_unflagged, which
    serve/qwen4_kind reads for a .strata build on Intel: only SYCL looks, and an engine nobody can read is not known to lack the flags."""

    def exe(self, root, flagged):
        exe = root / ("strata-q4-lite.exe" if os.name == "nt" else "strata-q4-lite")
        text = b"strata-q4-lite stub\nfeatures dflash2=1\n--draft --draft-model --draft-conf --draft-tap --draft-vocab --draft-cap --dflash2\n"
        exe.write_bytes(text + (b"--mtp-draft-vocab FILE (or --mtp DIR\n--draft-fallback\n" if flagged else b""))
        return exe

    def test_cuda_hip_metal_and_a_gguf_build_never_look(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(self.exe(Path(tmp), False))
            self.assertEqual(drafting.engine_form(exe), drafting.FORM_NONE)
            self.assertTrue(drafting.sycl_tier_df2_unflagged("sycl", exe, True))                # an Intel tier whose program lacks the flags
            flagged_dir = Path(tmp) / "flagged"
            flagged_dir.mkdir()
            self.assertFalse(drafting.sycl_tier_df2_unflagged("sycl", str(self.exe(flagged_dir, True)), True))   # an engine that has the flags keeps DFlash2
            for be in ("cuda", "hip", "metal", None):
                self.assertFalse(drafting.sycl_tier_df2_unflagged(be, exe, True), be)
            self.assertFalse(drafting.sycl_tier_df2_unflagged("sycl", exe, False))       # a GGUF build (the `strata` program)
            self.assertFalse(drafting.sycl_tier_df2_unflagged("sycl", None, True))       # no program known: what it did before
            self.assertFalse(drafting.sycl_tier_df2_unflagged("sycl", str(Path(tmp) / "nothing.exe"), True))


if __name__ == "__main__":
    unittest.main()
