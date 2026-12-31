"""ISTA-DASLab's GSQ-RCO GGUFs of Qwen4-35B-A3B (IQ2_S, IQ3_XXS, IQ3_S) as Control builds (lane ISTA, 0.1.76): the three rows of qwen4_family.GGUF_QUANTS, where their files come from, where they are offered, the draft
layer that is inside the file, the person's own files, the fit numbers, and that nothing the six Unsloth builds do has changed.

    python -m pytest tools/test_qwen4_gsq_rco.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
from strata_control import model_scan, prepared_files, qwen4_family as F, qwen4_fit  # noqa: E402

UD = ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "UD-Q4_K_M",
      "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-Q2_K_XL",
      "UD-IQ3_S", "UD-Q3_K_XL", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q6_K", "Q8_0")
UD_029 = tuple(b for b in UD if b != "UD-Q4_K_M")              # the Unsloth builds the 0.2.29 and 0.2.30 apps name (UD-Q4_K_M: app 0.2.31, qwen4_family.APP_FEATURE_MIN)
GSQ = ("GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
GSQ_OLD = GSQ                        # all four GSQ-RCO builds now offered on CUDA/HIP/SYCL; Q2_K_XL hardware-run by a user on CUDA (RTX 5070 Ti); no AMD run yet (was Intel Arc only in Control 0.1.78)
UKIS = ("UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S")                # UkisAI's Swift builds on ISTA's allocation (#9455); its Q2_K_XL stays sycl-only (Intel Arc), unlike ISTA's which is now offered on CUDA/HIP too
UKIS_OLD = tuple(b for b in UKIS if not b.endswith("Q2_K_XL"))
KQ = ("GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S")                # ISTA-DASLab's kquants (0.2.32), appended last; never offered while their repo is not public (test_qwen4_kquants.py)
ABL = ("GSQ-RCO-IQ3_XXS-abliterated", "GSQ-RCO-IQ2_S-abliterated")                # SC117's abliterated GSQ-RCO files, appended after ISTA's four: GSQ builds too (same engine rule, same backends)
HEX64, HEX40 = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"^[0-9a-f]{40}$")


_MODULE_PATCHES = ()


def setUpModule():
    """These tests model the INSTALLED engine's version: the engine a PC with no engine and no kept feed is about to install (qwen4_family.planned_features, test_qwen4_fresh_install.py) stays out."""
    global _MODULE_PATCHES
    patch = mock.patch.object(F, "planned_features", lambda components=None, backend=None: set())
    _MODULE_PATCHES = (patch,)
    patch.start()


def tearDownModule():
    for patch in reversed(_MODULE_PATCHES):          # (pytest does not run unittest.addModuleCleanup: stop them here, or they leak into the next module)
        patch.stop()


def engine(version):
    """installed_engine_version pinned (None = no engine installed)."""
    return mock.patch.object(F, "installed_engine_version", lambda components=None: version)


class Rows(unittest.TestCase):
    def test_the_builds_are_appended_after_the_six_and_nothing_before_them_moved(self):
        self.assertEqual(F.GGUF_BUILDS, UD + GSQ + ABL + UKIS + KQ + F.ATOMIC_BUILDS + F.ABIRAY_BUILDS)
        self.assertEqual(F.GSQ_BUILDS, GSQ + ABL + UKIS + KQ + F.ABIRAY_BUILDS)
        self.assertEqual(F.UKIS_BUILDS, UKIS)
        self.assertEqual(F.ABL_BUILDS, ABL)
        self.assertEqual((F.GGUF_BUILD, F.DEFAULT_BUILD), ("UD-Q4_K_XL", "Compact"))
        self.assertEqual(F.ALL_BUILDS, F.BUILDS + UD + GSQ + ABL + UKIS + KQ + F.ATOMIC_BUILDS + F.ABIRAY_BUILDS)
        self.assertEqual(qwen4_fit.GGUF_QUANT_NAMES[:len(F.GGUF_BUILDS)], F.GGUF_BUILDS)
        self.assertEqual(set(qwen4_fit.GGUF_QUANT_NAMES), set(F.GGUF_QUANTS))

    def test_every_row_is_pinned(self):
        for b in GSQ:
            row = F.GGUF_QUANTS[b]
            name, size, sha = row["shard1"]
            self.assertTrue(name.startswith("Qwen4-35B-A3B-GSQ-RCO-") and name.endswith("-00001-of-00002.gguf"), name)
            self.assertGreater(size, 10 ** 10)
            self.assertRegex(sha, HEX64)
            self.assertRegex(row["revision"], HEX40)
            self.assertEqual(row["repo"], "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")
            self.assertEqual(row["remote"], name)
            self.assertIsNone(row["top1"])              # not measured: never invented
            self.assertEqual(row["split_args"], [])      # IQ1_S is read natively; the one-line switch is here
            self.assertEqual(tuple(row["backends"]),
                             ("cuda", "hip", "sycl", "metal") if b in ("GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S") else ("cuda", "hip", "sycl"))
            self.assertEqual(row["ple"], "Q8_0")

    def test_the_abliterated_rows_are_sc117s_files_with_istas_layout(self):
        for b, ista in zip(ABL, ("GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ2_S")):
            row, base = F.GGUF_QUANTS[b], F.GGUF_QUANTS[ista]
            name, size, sha = row["shard1"]
            self.assertEqual(row["repo"], "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF")
            self.assertEqual(row["revision"], "a2172b7ef252d1e0a0b533fe8dfb5d57c03cbc6f")
            self.assertEqual(row["remote"], name)
            self.assertTrue(name.startswith("Qwen4-35B-A3B-GSQ-RCO-") and name.endswith("-abliterated-00001-of-00002.gguf"), name)
            self.assertRegex(sha, HEX64)
            self.assertNotEqual(sha, base["shard1"][2])                          # other bytes ...
            self.assertEqual(size, base["shard1"][1])                            # ... of the same size: only 78 tensors' values changed
            for key in ("trunk_view", "pack", "ple", "bpw", "mtp_in_file", "mtp_bytes", "split_args", "backends", "ple_extra", "vram_min_gib", "extra_gb"):
                self.assertEqual(row[key], base[key], (b, key))
            self.assertNotIn("mtp_patch", row)                                   # no earlier file of these was ever offered
            self.assertIsNone(row["top1"])
            self.assertEqual(F.gguf_source(b), ("SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF", "a2172b7ef252d1e0a0b533fe8dfb5d57c03cbc6f"))
            self.assertEqual(F.gguf_source(b, "shard2"), (F.GGUF_REPO, F.GGUF_REVISION))      # the PLE table and the picture reader stay Unsloth's
            self.assertEqual(F.gguf_trunk_view(b), f"trunk40-{b}.gguf")
            self.assertEqual(F.build_of_gguf_file(name), b)
            self.assertIn("SC117", F.gguf_about(b))
            self.assertEqual(F.gguf_title(b), f"{b.replace('-abliterated', ' uncensored')} (SC117 GGUF)")          # the label says uncensored; the build keeps the file's name

    def test_the_sizes_are_the_hub_files(self):
        self.assertEqual(F.GGUF_QUANTS["GSQ-RCO-IQ2_S"]["shard1"][1], 13_386_391_840)
        self.assertEqual(F.GGUF_QUANTS["GSQ-RCO-Q2_K_XL"]["shard1"][1], 14_462_927_136)
        self.assertEqual(F.GGUF_QUANTS["GSQ-RCO-IQ3_XXS"]["shard1"][1], 15_537_914_144)
        self.assertEqual(F.GGUF_QUANTS["GSQ-RCO-IQ2_S"]["shard1"][2], "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11")       # the files of ISTA revision 57c1c9fe (2026-12-07, the new draft layer)
        self.assertEqual(F.GGUF_QUANTS["GSQ-RCO-Q2_K_XL"]["shard1"][2], "a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8")
        self.assertEqual(F.GGUF_QUANTS["GSQ-RCO-IQ3_XXS"]["shard1"][2], "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033")
        self.assertEqual(F.GGUF_QUANTS["GSQ-RCO-IQ3_S"]["shard1"], ("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16_613_949_728, "4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6"))

    def test_the_table_is_ISTAs_ngram_q8_0_file_byte_for_byte(self):
        # ISTA's ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf (21,760,487,616 B, sha 537fac73...) is Unsloth's UD-Q6_K_XL shard 2: one pinned file serves both, no new download variant
        for b in GSQ:
            name, size, sha = F.gguf_files(b)["shard2"]
            self.assertEqual((size, sha), (21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"))
            self.assertEqual(F.gguf_files(b)["mmproj"], F.GGUF_FILES["mmproj"])          # the picture reader is the existing role, unchanged
        bf16 = F.GGUF_PLE_EXTRA["BF16"]
        self.assertEqual((bf16[1], bf16[2]), (40_960_917_696, "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"))

    def test_names_do_not_clash_with_an_existing_install(self):
        names = [F.gguf_trunk_view(b) for b in F.GGUF_BUILDS]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual([F.gguf_pack_name(b) for b in UD], ["pack-" + b for b in UD])           # unchanged
        self.assertEqual(F.gguf_trunk_view("UD-Q4_K_XL"), "trunk40.gguf")
        self.assertEqual(F.gguf_trunk_view("GSQ-RCO-IQ2_S"), "trunk40-GSQ-RCO-IQ2_S.gguf")
        self.assertEqual(F.gguf_pack_name("GSQ-RCO-IQ3_XXS"), "pack-GSQ-RCO-IQ3_XXS")
        self.assertEqual(F.gguf_trunk_view("GSQ-RCO-IQ3_S"), "trunk40-GSQ-RCO-IQ3_S.gguf")
        self.assertEqual(F.gguf_pack_name("GSQ-RCO-IQ3_S"), "pack-GSQ-RCO-IQ3_S")
        self.assertEqual({F.gguf_mtp_rt_name(b) for b in UD}, {"mtp-rt"})
        self.assertEqual({F.gguf_mtp_rt_name(b) for b in GSQ}, {"mtp-rt-blk40"})

    def test_a_build_is_found_by_its_file_name(self):
        for b in F.GGUF_BUILDS:
            self.assertEqual(F.build_of_gguf_file("/x/" + F.GGUF_QUANTS[b]["shard1"][0]), b)
            self.assertEqual(F.build_of_gguf_file("C:\\models\\" + F.gguf_trunk_view(b)), b)
        self.assertIsNone(F.build_of_gguf_file("/x/Qwen4-35B-A3B-ngram-Q8_0.gguf"))

    def test_every_default_stays(self):
        self.assertEqual(F.GGUF_SPEC_DEFAULT_K, 3)
        self.assertEqual(F.gguf_spec_args(), ["--spec", "3", "--spec-min-p", "0.5"])
        self.assertEqual(qwen4_fit.MTP_SPEC_DEFAULT, 3)
        self.assertEqual(F.gguf_split_args("UD-Q4_K_XL"), [])
        self.assertFalse(F.gguf_mtp_in_file("UD-Q4_K_XL"))
        self.assertEqual(qwen4_fit.gguf_mtp_bytes("UD-Q4_K_XL"), 923 * 2 ** 20)
        self.assertEqual(qwen4_fit.gguf_mtp_fetch_bytes("UD-Q4_K_XL"), 1_717_000_000)
        for b in UD:
            self.assertEqual(F.gguf_source(b), (F.GGUF_REPO, F.GGUF_REVISION))
            self.assertEqual(F.gguf_remote(b)["shard1"], b + "/" + F.GGUF_QUANTS[b]["shard1"][0])
            self.assertTrue(setup.qwen4_gguf_on_modelscope(b))


class Offering(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(F, "engine_has_program", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def test_nvidia_and_amd_offer_them_when_no_engine_is_installed_or_it_is_new_enough(self):
        for version in (None, "0.1.76", "0.1.76.1", "0.2.0"):
            with engine(version):
                kq = F.KQ_BUILDS if version in (None, "0.2.0") else ()                     # the kquants (public) need engine 0.1.81
                ab = F.ABIRAY_BUILDS if version in (None, "0.2.0") else ()                 # Abiray Q4_K_S needs engine 0.1.81 like KQ_BUILDS
                for be in ("cuda", "hip", None):
                    self.assertEqual(F.offered_builds(be), F.BUILDS + UD + GSQ_OLD + ABL + UKIS_OLD + kq + (F.ATOMIC_BUILDS if be != "hip" else ()) + ab, (version, be))
                    self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ2_S", be))

    def test_the_released_engines_do_not_have_the_kernels_so_the_builds_are_hidden_and_the_rest_is_what_it_was(self):
        for version in ("0.1.74", "0.1.75", "0.1.75.2"):
            with engine(version):
                for be in ("cuda", "hip"):
                    self.assertEqual(F.offered_builds(be), F.BUILDS + UD + (F.ATOMIC_BUILDS if be != "hip" else ()), (version, be))
                    why = F.gsq_hidden("GSQ-RCO-IQ3_XXS", be)
                    self.assertIn("needs engine 0.1.76", why)
                    self.assertEqual(why, "This build needs engine 0.1.76 or newer; update Strata first")          # F.ENGINE_TOO_OLD: the same line in the list and in setup

    def test_mac_never_offers_them_and_intel_arc_offers_them_from_0_1_76(self):
        # The Battlemage catalog also lists the .strata tiers after the GGUF builds.
        with engine("0.1.74"), mock.patch.object(F, "intel_card_archs", return_value=["bmg-g31"]):
            self.assertEqual(F.offered_builds("sycl"), UD + F.BUILDS)
            self.assertEqual(F.offered_builds("metal"), F.BUILDS + tuple(g for g in UD if g not in F.METAL_NEW_ENGINE_QUANTS))
        with engine("0.1.74.1"):
            self.assertEqual(F.offered_builds("metal"), F.BUILDS + UD)
        with engine(None), mock.patch.object(F, "intel_card_archs", return_value=["bmg-g31"]):
            self.assertEqual(F.offered_builds("sycl"), UD + GSQ + ABL + UKIS + F.KQ_BUILDS + F.ABIRAY_BUILDS + F.BUILDS)
            self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ2_S", "metal"))
            self.assertIn("not offered on a Mac", F.gsq_hidden("GSQ-RCO-Q2_K_XL", "metal"))
            self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ3_XXS", "sycl"))

    def test_the_abliterated_builds_need_app_0_2_31(self):
        """#9579 / #9455 (W1-11): SC117's two abliterated builds and UkisAI's four Swift builds are in the app's tables from 0.2.31; the 0.2.29 / 0.2.30 apps are not shown them (they would not know the names), the Terminal (no app) and a new app are."""
        with engine(None):
            for app in ("0.2.29", "0.2.30", "0.2.30.9", "x.y.z"):
                with mock.patch.dict("os.environ", {"STRATA_APP_VERSION": app}):
                    for b in ABL + UKIS_OLD:
                        for be in ("cuda", "hip", "sycl"):
                            want = "GSQ-RCO builds need Strata app 0.2.29 or newer" if app == "x.y.z" else F.GGUF_QUANTS[b]["title"] + " needs Strata app 0.2.31 or newer"          # an unreadable version fails the older gate first
                            self.assertEqual(F.gsq_hidden(b, be), want, (app, b, be))
                    self.assertFalse(set(ABL + UKIS) & set(F.offered_builds("cuda")), app)
                    self.assertEqual(F.gsq_hidden("GSQ-RCO-IQ3_XXS", "cuda") is None, app != "x.y.z", app)          # ISTA's own are as they were (app 0.2.29)
            for app in ("0.2.31", "0.2.31.1", "0.3.0", None):
                with mock.patch.dict("os.environ", {} if app is None else {"STRATA_APP_VERSION": app}):
                    if app is None:
                        os.environ.pop("STRATA_APP_VERSION", None)
                    for b in ABL + UKIS_OLD:
                        for be in ("cuda", "hip", "sycl"):
                            self.assertIsNone(F.gsq_hidden(b, be), (app, b, be))
                        if "metal" in F.GGUF_QUANTS[b]["backends"]:
                            self.assertIsNone(F.gsq_hidden(b, "metal"), (app, b))
                        else:
                            self.assertIn("not offered on a Mac", F.gsq_hidden(b, "metal"), (app, b))
                    self.assertTrue(set(ABL + UKIS_OLD) <= set(F.offered_builds("cuda")), app)

    def test_the_0_2_28_app_does_not_get_them_the_terminal_and_the_next_app_do(self):
        """0.1.76 ships to the 0.2.28 app (owner 12-07: GSQ-RCO through the Terminal now, in the app with the next app release); STRATA_APP_VERSION is what the desktop shell passes."""
        with engine(None):
            for app in ("0.2.28", "0.2.13.1", "0.2.0-beta", "latest", "0.2", "x.y.z"):
                with mock.patch.dict("os.environ", {"STRATA_APP_VERSION": app}):
                    for be in ("cuda", "hip", None):
                        self.assertEqual(F.gsq_hidden("GSQ-RCO-IQ2_S", be), "GSQ-RCO builds need Strata app 0.2.29 or newer", (app, be))
                        self.assertEqual(F.offered_builds(be), F.BUILDS + UD_029, (app, be))
                    self.assertIn("not offered on a Mac", F.gsq_hidden("GSQ-RCO-Q2_K_XL", "metal"))        # Q2_K_XL stays off Mac (IQ1_M down lacks a Metal kernel)
                    self.assertEqual(F.gsq_hidden("GSQ-RCO-IQ2_S", "metal"), "GSQ-RCO builds need Strata app 0.2.29 or newer", app)
                    self.assertTrue(all(F.gsq_hidden(b, "cuda") is None for b in UD_029))
            for app in ("0.2.29", "0.2.29.1", "0.3.0", " 0.2.30 ", ""):
                with mock.patch.dict("os.environ", {"STRATA_APP_VERSION": app}):
                    self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ3_S", "cuda"), app)
                    old = app.strip().startswith(("0.2.29", "0.2.30"))          # the 0.2.29 and 0.2.30 apps' tables name neither UD-Q4_K_M nor the abliterated builds (0.2.31)
                    want_q2kxl = app == "" or not app.strip().startswith("0.2.29")   # Q2_K_XL is in the tables from 0.2.30, UD-Q4_K_M and abliterated/Swift builds only from 0.2.31
                    want_ab = app == "" or app.strip() == "0.3.0"                    # Abiray Q4_K_S is in the app tables from 0.2.37
                    self.assertEqual(F.offered_builds("hip"), F.BUILDS + (UD_029 if old else UD) + tuple(b for b in GSQ_OLD if want_q2kxl or b != "GSQ-RCO-Q2_K_XL") + (() if old else ABL + UKIS_OLD + F.KQ_BUILDS) + (F.ABIRAY_BUILDS if want_ab else ()), app)    # the kquants need app 0.2.32
            with mock.patch.dict("os.environ", {}):
                os.environ.pop("STRATA_APP_VERSION", None)
                self.assertIsNone(F.app_too_old("gsq_rco"))
                self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ3_XXS", "cuda"))
        self.assertEqual(F.app_too_old("gsq_rco", {"STRATA_APP_VERSION": "0.2.28"}), "0.2.28")
        self.assertIsNone(F.app_too_old("gsq_rco", {"STRATA_APP_VERSION": "0.2.29"}))
        with engine("0.1.75.2"), mock.patch.dict("os.environ", {"STRATA_APP_VERSION": "0.2.29"}):
            self.assertIn("needs engine 0.1.76", F.gsq_hidden("GSQ-RCO-IQ2_S", "cuda"))          # the engine rule still holds for the next app

    def test_an_unsloth_build_is_never_hidden_by_this_rule(self):
        with engine("0.1.70"):
            self.assertTrue(all(F.gsq_hidden(b, be) is None for b in UD for be in ("cuda", "hip", "metal", "sycl")))

    def test_the_default_build_of_every_backend_is_unchanged(self):
        with engine("0.1.74"):
            self.assertEqual([F.default_build_for(be) for be in ("cuda", "hip", "metal", "sycl")], ["UD-IQ3_XXS", "Compact", "Compact", "UD-Q4_K_XL"])


class Fit(unittest.TestCase):
    def test_the_numbers(self):
        self.assertEqual(qwen4_fit.gguf_trunk_bytes("GSQ-RCO-IQ2_S"), 13_386_391_840)
        self.assertEqual(qwen4_fit.gguf_ple_bytes("GSQ-RCO-IQ3_XXS"), 21_760_487_616)
        self.assertEqual(qwen4_fit.gguf_mtp_bytes("GSQ-RCO-IQ2_S"), 576 * 2 ** 20)          # PR #8499: 576 MiB of VRAM for blk.40
        self.assertEqual(qwen4_fit.gguf_mtp_fetch_bytes("GSQ-RCO-IQ2_S"), 0)                 # nothing to download
        self.assertEqual(qwen4_fit.gguf_vram_min_gib("GSQ-RCO-IQ2_S"), 14.0)
        self.assertEqual(qwen4_fit.gguf_vram_min_gib("GSQ-RCO-IQ3_XXS"), 16.0)
        self.assertEqual(qwen4_fit.gguf_vram_min_gib("GSQ-RCO-IQ3_S"), 18.0)
        self.assertEqual(qwen4_fit.gguf_trunk_bytes("GSQ-RCO-IQ3_S"), 16_613_949_728)
        self.assertEqual(qwen4_fit.gguf_ple_bytes("GSQ-RCO-IQ3_S"), 21_760_487_616)
        self.assertEqual(qwen4_fit.gguf_mtp_bytes("GSQ-RCO-IQ3_S"), 576 * 2 ** 20)

    def test_the_plan_counts_the_576_mib_drafter_not_the_923_mib_one(self):
        with_mtp = qwen4_fit.gguf_plan(24.0, 64.0, ctx=32768, mtp=True, build="GSQ-RCO-IQ2_S")[0]
        without = qwen4_fit.gguf_plan(24.0, 64.0, ctx=32768, mtp=False, build="GSQ-RCO-IQ2_S")[0]
        self.assertAlmostEqual(with_mtp - without, 576 / 1024, places=6)
        ud = qwen4_fit.gguf_plan(24.0, 64.0, ctx=32768, mtp=True, build="UD-Q4_K_XL")[0] - qwen4_fit.gguf_plan(24.0, 64.0, ctx=32768, mtp=False, build="UD-Q4_K_XL")[0]
        self.assertAlmostEqual(ud, 923 / 1024, places=6)

    def test_a_16_gb_card_holds_iq2_s_whole_and_a_12_gb_card_streams_part(self):
        self.assertEqual(qwen4_fit.gguf_plan(16.0, 64.0, ctx=32768, build="GSQ-RCO-IQ2_S")[2], "resident")
        self.assertEqual(qwen4_fit.gguf_plan(12.0, 64.0, ctx=32768, build="GSQ-RCO-IQ2_S")[2], "hybrid")

    def test_the_download_is_the_model_file_the_table_and_the_picture_reader_with_no_drafter_fetch(self):
        gb = setup.qwen4_gguf_download_gb(True, True, False, "GSQ-RCO-IQ2_S")
        self.assertAlmostEqual(gb, (13_386_391_840 + 21_760_487_616 + 902_822_144) / 1e9, places=6)
        self.assertAlmostEqual(setup.qwen4_gguf_download_gb(True, True, False, "UD-Q4_K_XL") - setup.qwen4_gguf_download_gb(True, False, False, "UD-Q4_K_XL"), 1.717, places=6)
        self.assertEqual(setup.qwen4_gguf_bytes("mtp", "GSQ-RCO-IQ3_XXS"), 576 * 2 ** 20)
        self.assertEqual(setup.qwen4_gguf_bytes("mtp"), 923 * 2 ** 20)

    def test_the_advice_warns_a_small_card_in_plain_words(self):
        adv = setup.qwen4_gguf_advise(10.0, 64.0, ctx=32768, build="GSQ-RCO-IQ3_XXS")
        self.assertEqual(adv["build"], "GSQ-RCO-IQ3_XXS")
        self.assertTrue(any("holds only part of GSQ-RCO-IQ3_XXS" in w for w in adv["warnings"]), adv["warnings"])


class Files(unittest.TestCase):
    def test_shard_1_comes_from_ISTAs_repo_pinned_and_the_rest_from_Unsloths(self):
        row = F.GGUF_QUANTS["GSQ-RCO-IQ2_S"]
        with mock.patch.object(setup, "model_source", return_value="huggingface"), mock.patch.object(setup, "hf_endpoint", return_value="https://huggingface.co"):
            self.assertEqual(setup.qwen4_gguf_urls("shard1", "GSQ-RCO-IQ2_S")[-1],
                             f"https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/{row['revision']}/{row['remote']}")
            self.assertEqual(setup.qwen4_gguf_urls("shard2", "GSQ-RCO-IQ2_S")[-1],
                             f"https://huggingface.co/{F.GGUF_REPO}/resolve/{F.GGUF_REVISION}/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf")
            self.assertEqual(setup.qwen4_gguf_urls("mmproj", "GSQ-RCO-IQ3_XXS")[-1], f"https://huggingface.co/{F.GGUF_REPO}/resolve/{F.GGUF_REVISION}/mmproj-BF16.gguf")
            # an Unsloth quant keeps its folder and its repo
            self.assertEqual(setup.qwen4_gguf_urls("shard1", "UD-IQ4_XS")[-1], f"https://huggingface.co/{F.GGUF_REPO}/resolve/{F.GGUF_REVISION}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")

    def test_modelscope_is_asked_only_for_the_files_it_has(self):
        with mock.patch.object(setup, "model_source", return_value="modelscope"), mock.patch.object(setup, "hf_endpoint", return_value="https://huggingface.co"):
            self.assertEqual(len(setup.qwen4_gguf_urls("shard1", "GSQ-RCO-IQ2_S")), 2)                  # ISTA's file: mirrored byte-identical on modelscope.cn
            self.assertEqual(len(setup.qwen4_gguf_urls("shard1", "GSQ-RCO-IQ2_S-abliterated")), 1)      # SC117's file: Hugging Face only
            self.assertEqual(len(setup.qwen4_gguf_urls("shard2", "GSQ-RCO-IQ2_S")), 2)                  # Unsloth's table: ModelScope first, then Hugging Face
            self.assertEqual(len(setup.qwen4_gguf_urls("shard1", "UD-IQ4_XS")), 2)
        with mock.patch.object(setup, "source_setting", return_value=("auto", "")), mock.patch.dict("os.environ", {}, clear=False):
            urls, mirrors, switch = setup.qwen4_auto_plan(["https://huggingface.co/x/y"], "shard1", "GSQ-RCO-IQ2_S-abliterated", 1)
            self.assertEqual((urls, mirrors, switch), (["https://huggingface.co/x/y"], (), None))

    def test_the_split_tool_gets_the_rows_extra_arguments(self):
        calls = []
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shard1 = folder / F.GGUF_QUANTS["GSQ-RCO-IQ2_S"]["shard1"][0]
            shard1.write_bytes(b"x")
            pack = folder / "pack"

            def fake_run(cmd, **kw):
                calls.append(list(cmd))
                if "qwen4_split_gguf.py" in str(cmd[1]):
                    (folder / F.gguf_trunk_view("GSQ-RCO-IQ2_S")).write_bytes(b"trunk")
                else:                                                   # iq_pack
                    (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (pack / "native_experts.txt").write_text("x")
                    (pack / "tokenizer" / "vocab.json").write_text("{}")

            with mock.patch.object(setup, "run", fake_run):
                setup.qwen4_gguf_prepare(folder, shard1, pack, "GSQ-RCO-IQ2_S", backend="cuda")
                self.assertEqual(calls[0][2:], ["--gguf", str(shard1), "--out", str(folder / "trunk40-GSQ-RCO-IQ2_S.gguf")])           # native IQ1_S on CUDA: nothing extra
            calls.clear()
            (folder / F.gguf_trunk_view("GSQ-RCO-IQ2_S")).unlink()
            with mock.patch.object(setup, "run", fake_run):
                setup.qwen4_gguf_prepare(folder, shard1, pack, "GSQ-RCO-IQ2_S", backend="metal")
                self.assertEqual(calls[0][-1], "--iq1s-as-iq1m")                                       # Metal passes --iq1s-as-iq1m automatically (U7)
            for b in ("GSQ-RCO-IQ2_S", "GSQ-RCO-IQ2_S-abliterated", "UkisAI-GSQ-RCO-IQ2_S", "UD-IQ1_S"):
                self.assertEqual(F.gguf_split_args(b, backend="metal"), ["--iq1s-as-iq1m"], b)
                for be in ("cuda", "hip", "sycl"):
                    self.assertEqual(F.gguf_split_args(b, backend=be), [], (b, be))
            self.assertEqual(F.gguf_split_args("GSQ-RCO-IQ3_S", backend="metal"), [])
            self.assertEqual(F.gguf_split_args("UD-Q4_K_XL", backend="metal"), [])
            calls.clear()
            row = dict(F.GGUF_QUANTS["GSQ-RCO-IQ2_S"], split_args=["--iq1s-as-iq1m"])
            (folder / F.gguf_trunk_view("GSQ-RCO-IQ2_S")).unlink()
            with mock.patch.dict(F.GGUF_QUANTS, {"GSQ-RCO-IQ2_S": row}), mock.patch.object(setup, "run", fake_run):
                setup.qwen4_gguf_prepare(folder, shard1, pack, "GSQ-RCO-IQ2_S", backend="cuda")
                self.assertEqual(calls[0][-1], "--iq1s-as-iq1m")                                       # explicit row split_args still works

    def test_switching_the_split_arguments_splits_the_trunk_again(self):
        """The trunk's stamp holds the split arguments: a trunk that is there but was split with other arguments is split again (no stale trunk), one with the same is reused.  The pack is
        cut from the trunk, so it is cut again with it."""
        calls = []
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shard1 = folder / F.GGUF_QUANTS["GSQ-RCO-IQ2_S"]["shard1"][0]
            shard1.write_bytes(b"x")
            pack = folder / "pack"

            def fake_run(cmd, **kw):
                calls.append(list(cmd))
                if "qwen4_split_gguf.py" in str(cmd[1]):
                    (folder / F.gguf_trunk_view("GSQ-RCO-IQ2_S")).write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"trunk " + " ".join(cmd[6:]).encode())
                else:                                                   # iq_pack
                    (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (pack / "native_experts.txt").write_text("x")
                    (pack / "tokenizer" / "vocab.json").write_text("{}")

            def splits(split_args):
                calls.clear()
                row = dict(F.GGUF_QUANTS["GSQ-RCO-IQ2_S"], split_args=split_args)
                with mock.patch.dict(F.GGUF_QUANTS, {"GSQ-RCO-IQ2_S": row}), mock.patch.object(setup, "run", fake_run):
                    setup.qwen4_gguf_prepare(folder, shard1, pack, "GSQ-RCO-IQ2_S")
                self.packs = [c for c in calls if "iq_pack.py" in str(c[1])]
                return [c for c in calls if "qwen4_split_gguf.py" in str(c[1])]

            self.assertEqual(len(splits([])), 1)                                                     # the first split
            self.assertEqual(len(self.packs), 1)
            self.assertEqual((splits([]), self.packs), ([], []))                                     # the same arguments: both reused
            on = splits(["--iq1s-as-iq1m"])                                                          # switched on: split again, and the pack cut again
            self.assertEqual(len(on), 1)
            self.assertEqual(on[0][-1], "--iq1s-as-iq1m")
            self.assertEqual(len(self.packs), 1)
            self.assertEqual((splits(["--iq1s-as-iq1m"]), self.packs), ([], []))
            off = splits([])                                                                         # switched off: split again
            self.assertEqual(len(off), 1)
            self.assertNotIn("--iq1s-as-iq1m", off[0])
            self.assertEqual(len(self.packs), 1)
            self.assertEqual((splits([]), self.packs), ([], []))

    def test_a_pack_cut_from_another_trunk_is_cut_again(self):
        """A pack whose stamp names another trunk than the one there now (a split that ran but whose pack step did not finish) is cut again; a pack stamped before packs named their
        trunk is named once and reused."""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shard1 = folder / F.GGUF_QUANTS["GSQ-RCO-IQ2_S"]["shard1"][0]
            shard1.write_bytes(b"x")
            trunk = folder / F.gguf_trunk_view("GSQ-RCO-IQ2_S")
            trunk.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"trunk A")
            prepared_files.stamp(trunk, "qwen4_split_gguf", source=prepared_files.source_identity(shard1))
            pack = folder / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "vocab.json").write_text("{}")
            prepared_files.stamp(pack, "iq_pack")                                                   # an earlier Strata: no trunk named
            with mock.patch.object(setup, "run", side_effect=AssertionError("a current trunk and its pack are reused")):
                setup.qwen4_gguf_prepare(folder, shard1, pack, "GSQ-RCO-IQ2_S")
            self.assertEqual(prepared_files.source_state(pack, trunk), "same")                      # named now
            trunk.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"trunk BB")                                                           # another trunk under the pack
            prepared_files.stamp(trunk, "qwen4_split_gguf", source=prepared_files.source_identity(shard1))
            calls = []
            with mock.patch.object(setup, "run", lambda cmd, **kw: calls.append(list(cmd))):
                setup.qwen4_gguf_prepare(folder, shard1, pack, "GSQ-RCO-IQ2_S")
            self.assertEqual([Path(c[1]).name for c in calls], ["iq_pack.py"])


class OwnFiles(unittest.TestCase):
    def test_the_table_is_found_under_ISTAs_names_and_the_build_name_wins(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "ngram").mkdir()
            self.assertIsNone(setup.qwen4_gguf_own_file("shard2", folder, "GSQ-RCO-IQ2_S"))
            (folder / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf").write_bytes(b"q8")
            self.assertEqual(setup.qwen4_gguf_own_file("shard2", folder, "GSQ-RCO-IQ2_S").name, "Qwen4-35B-A3B-ngram-Q8_0.gguf")
            (folder / "ngram" / "Qwen4-35B-A3B-ngram-BF16.gguf").write_bytes(b"bf")
            (folder / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf").write_bytes(b"linked")           # the model card's own instruction: the table linked as file 2 of 2
            self.assertEqual(setup.qwen4_gguf_own_file("shard2", folder, "GSQ-RCO-IQ2_S").name, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf")
            # an Unsloth build is untouched by this: no UD file here, nothing found
            self.assertIsNone(setup.qwen4_gguf_own_file("shard2", folder, "UD-IQ4_XS"))
            (folder / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf").write_bytes(b"ud")
            self.assertEqual(setup.qwen4_gguf_own_file("shard2", folder, "UD-IQ4_XS").name, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")

    def test_every_gsq_build_takes_file_2_under_its_own_id_and_beside_file_1(self):
        """The release gate's own-folders stage (app_mode_install_gate.py): a folder with file 2 of 2 named after the build id.  UkisAI's ids (UkisAI-GSQ-RCO-*) are not their file names
        (Swift-Qwen4-35B-A3B-GSQ-RCO-*), so the table was looked for only under ISTA's name and setup stopped on the person's own folder."""
        for build in F.GSQ_BUILDS:
            for name in (f"Qwen4-35B-A3B-{build}-00002-of-00002.gguf", F.gguf_files(build)["shard1"][0].replace("-00001-of-00002", "-00002-of-00002")):
                with tempfile.TemporaryDirectory() as d:
                    folder = Path(d)
                    (folder / F.gguf_files(build)["shard1"][0]).write_bytes(b"x")
                    (folder / name).write_bytes(b"x")
                    self.assertEqual(setup.qwen4_gguf_own_file("shard2", folder, build), folder / name, (build, name))
                    a = argparse.Namespace(gguf_dir=str(folder), models_dir=None)
                    with mock.patch.multiple(setup, say=lambda *x, **k: None, ok=lambda *x, **k: None, warn=lambda *x, **k: None, verify_sha256=lambda *x, **k: None), \
                            contextlib.redirect_stdout(io.StringIO()):
                        for role in ("shard1", "shard2"):
                            setup.qwen4_gguf_fetch(a, role, folder, True, build)          # no SystemExit: the person's own folder is accepted
        with tempfile.TemporaryDirectory() as d:                                             # ISTA's link name still wins over the others
            folder = Path(d)
            for n in ("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf", "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf", "Qwen4-35B-A3B-ngram-Q8_0.gguf"):
                (folder / n).write_bytes(b"x")
            self.assertEqual(setup.qwen4_gguf_own_file("shard2", folder, "UkisAI-GSQ-RCO-IQ3_S").name, "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf")

    def test_the_iq3_s_file_is_found_by_its_own_name_and_gets_the_table_of_its_own_build(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "Qwen4-35B-A3B-ngram-Q8_0.gguf").write_bytes(b"q8")
            self.assertEqual(setup.qwen4_gguf_own_file("shard2", folder, "GSQ-RCO-IQ3_S").name, "Qwen4-35B-A3B-ngram-Q8_0.gguf")
            (folder / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf").write_bytes(b"linked")
            self.assertEqual(setup.qwen4_gguf_own_file("shard2", folder, "GSQ-RCO-IQ3_S").name, "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf")
            # the IQ3_XXS table link is not the IQ3_S one
            self.assertEqual(setup.qwen4_gguf_own_file("shard2", folder, "GSQ-RCO-IQ3_XXS").name, "Qwen4-35B-A3B-ngram-Q8_0.gguf")
        name = F.GGUF_QUANTS["GSQ-RCO-IQ3_S"]["shard1"][0]
        self.assertEqual(F.build_of_gguf_file(name), "GSQ-RCO-IQ3_S")
        self.assertEqual(F.build_of_gguf_file("/m/" + F.gguf_trunk_view("GSQ-RCO-IQ3_S")), "GSQ-RCO-IQ3_S")
        self.assertEqual(F.build_of_gguf_file(F.GGUF_QUANTS["GSQ-RCO-IQ3_XXS"]["shard1"][0]), "GSQ-RCO-IQ3_XXS")

    def test_the_scan_knows_both_tables_of_a_gsq_build_and_one_of_an_unsloth_build(self):
        sets = {(s["family"], s["model"]): s for s in model_scan.build_sets(setup)}
        for b in GSQ_OLD:
            slots = {sl["role"]: sl for sl in sets[(F.FAMILY, b)]["slots"]}
            # C4 (#10943): GSQ-RCO builds download Q8_0 first and accept all three shared PLE tables (IQ4_NL, Q5_1, Q8_0) + BF16.
            self.assertEqual(slots["shard2"]["pins"][0]["size"], 21_760_487_616)
            self.assertEqual({p["size"] for p in slots["shard2"]["pins"]},
                             {11_520_258_240, 15_360_344_256, 21_760_487_616, 40_960_917_696})
            self.assertEqual({p["source"] for p in slots["shard1"]["pins"]}, {"Hugging Face ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"})
            self.assertEqual(slots["shard1"]["pins"][0]["name"], F.GGUF_QUANTS[b]["shard1"][0])
        ud = {sl["role"]: sl for sl in sets[(F.FAMILY, "UD-IQ4_XS")]["slots"]}
        # an Unsloth build takes its own table first, then the other two Unsloth publishes (IQ4_NL, Q5_1, Q8_0 go with any quant: qwen4_family.GGUF_PLE_SHARDS, same
        # names, sizes and hashes as the pins the install checks); a GSQ-RCO build keeps only its own and the BF16 one (above)
        published = [("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240), ("Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf", 15_360_344_256),
                     ("Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 21_760_487_616)]
        pins = ud["shard2"]["pins"]
        self.assertEqual(pins[0]["name"], F.gguf_files("UD-IQ4_XS")["shard2"][0], "its own table first: it is what a missing table is downloaded as")
        self.assertEqual(sorted((p["name"], p["size"]) for p in pins), sorted(published))
        self.assertEqual({p["name"]: p["sha"] for p in pins}, {v[0]: v[2] for v in F.GGUF_PLE_SHARDS.values()})
        self.assertEqual({p["source"] for p in ud["shard1"]["pins"]}, {"Hugging Face " + F.GGUF_REPO})

    def test_the_scan_reports_no_gsq_set_where_the_install_would_refuse_it(self):
        """A folder of ISTA files scanned for the 0.2.28 app (or next to an engine without the kernels) is not reported as a GSQ-RCO set that the install then refuses."""
        def models(environ, version=None):
            with engine(version), mock.patch.dict("os.environ", environ):
                return {s["model"] for s in model_scan.build_sets(setup) if s["family"] == F.FAMILY}
        self.assertTrue(set(b for b in GSQ_OLD if b != "GSQ-RCO-Q2_K_XL") <= models({"STRATA_APP_VERSION": "0.2.29"}))   # the 0.2.29 app never lists Q2_K_XL (app gate, needs 0.2.30)
        self.assertTrue(set(GSQ_OLD) <= models({}))
        for env, version in (({"STRATA_APP_VERSION": "0.2.28"}, None), ({"STRATA_APP_VERSION": "?"}, None), ({}, "0.1.75.2")):
            got = models(env, version)
            self.assertFalse(set(GSQ_OLD) & got, (env, version))
            self.assertTrue(set(UD_029 if env else UD) <= got, (env, version))          # an app older than 0.2.30 is not shown UD-Q4_K_M either

    def test_the_intake_takes_their_expert_types_on_nvidia_amd_and_intel_sycl(self):
        import qwen4_intake as I
        need_gu, need_down = {19, 29, 16, 17, 22, 18, 21, 10, 11}, {16, 17, 22, 18, 21, 10, 11}
        for be in ("cuda", "hip", "sycl"):
            self.assertLessEqual(need_gu, I.BACKEND_LISTS[be]["gu"])
            self.assertLessEqual(need_down, I.BACKEND_LISTS[be]["down"])
        self.assertLessEqual(need_down, I.BACKEND_LISTS["metal"]["down"])
        self.assertFalse(need_gu <= I.BACKEND_LISTS["metal"]["gu"])
        self.assertEqual(set(F.GGUF_QUANTS["GSQ-RCO-IQ2_S"]["backends"]), {"cuda", "hip", "sycl", "metal"})
        self.assertEqual(set(F.GGUF_QUANTS["GSQ-RCO-Q2_K_XL"]["backends"]), {"cuda", "hip", "sycl"})
        self.assertEqual(set(F.GGUF_QUANTS["UD-IQ1_S"]["backends"]), {"cuda", "hip", "sycl", "metal"})


class Drafter(unittest.TestCase):
    def test_blk40_of_the_model_file_is_packed_as_it_is_and_gets_the_vocabulary(self):
        calls = []
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shard1 = folder / "m.gguf"
            shard1.write_bytes(b"x")

            def fake_run(cmd, **kw):
                calls.append(list(cmd))
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True)
                (out / "dense.bin").write_bytes(b"d")
                (out / "experts.bin").write_bytes(b"e")

            with mock.patch.object(setup, "run", fake_run):
                rt = setup.qwen4_gguf_file_mtp_rt(folder, "GSQ-RCO-IQ2_S", shard1)
            self.assertEqual(rt, folder / "mtp-rt-blk40")
            self.assertEqual(calls[0][2:], ["--gguf", str(shard1), "--out", str(rt), "--experts", "native"])
            self.assertTrue(calls[0][1].replace("\\", "/").endswith("tools/qwen4_mtp_rt.py"))
            self.assertTrue((rt / "draft_vocab.bin").is_file())
            self.assertEqual(prepared_files.version_of(rt), 1)
            with mock.patch.object(setup, "run", side_effect=AssertionError("an existing runtime is reused")):
                self.assertEqual(setup.qwen4_gguf_file_mtp_rt(folder, "GSQ-RCO-IQ2_S", shard1), rt)

    def test_a_failed_step_turns_the_drafter_off_and_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shard1 = folder / "m.gguf"
            shard1.write_bytes(b"x")

            def boom(cmd, **kw):
                Path(cmd[cmd.index("--out") + 1]).mkdir(parents=True)
                raise SystemExit(1)

            with mock.patch.object(setup, "run", boom), mock.patch.object(setup, "warn"):
                self.assertIsNone(setup.qwen4_gguf_file_mtp_rt(folder, "GSQ-RCO-IQ3_XXS", shard1))
            self.assertFalse((folder / "mtp-rt-blk40").exists())
            with mock.patch.object(setup, "warn"):
                self.assertIsNone(setup.qwen4_gguf_file_mtp_rt(folder, "GSQ-RCO-IQ3_XXS", folder / "missing.gguf"))

    def test_the_tool_is_in_the_bundle_and_the_start_keeps_spec_3(self):
        src = (HERE.parent.parent / "tools" / "packaging" / "package_terminal.py").read_text(encoding="utf-8")
        self.assertIn('"qwen4_mtp_rt"', src)
        args = F.gguf_engine_args("t.gguf", "ple.gguf", mtp_rt=Path("rt"), backend="cuda")
        self.assertEqual(args[args.index("--mtp"):args.index("--mtp") + 6], ["--mtp", "rt", "--spec", "3", "--spec-min-p", "0.5"])


class Notices(unittest.TestCase):
    def test_a_mac_choosing_one_is_told_once_in_plain_words(self):
        from strata_cli.launch import settings as S
        s = S.LaunchSettings(family="qwen4-35b-a3b", model="GSQ-RCO-Q2_K_XL")
        with engine(None):
            notes = S._check_qwen4_gguf(s, vram_gb=None, ram_gb=64.0, unified=True, vendor="apple")
            self.assertTrue(any("not offered on a Mac" in n.text for n in notes), [n.text for n in notes])
            self.assertFalse(any("not offered" in n.text for n in S._check_qwen4_gguf(s, vram_gb=24.0, ram_gb=64.0, vendor="nvidia")))
            s_iq2 = S.LaunchSettings(family="qwen4-35b-a3b", model="GSQ-RCO-IQ2_S")
            self.assertFalse(any("not offered" in n.text for n in S._check_qwen4_gguf(s_iq2, vram_gb=None, ram_gb=64.0, unified=True, vendor="apple")))


WITH_COST = ("GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ2_S-abliterated", "UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-IQ3_S")                # the rows with "run_env": STRATA_SPEC_COST=1 was positive on both (R9700 and RTX 5090) and mixed on IQ3_XXS
WITHOUT_COST = UD + ("GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_XXS-abliterated", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS")


class RunEnv(unittest.TestCase):
    """STRATA_SPEC_COST=1 (the engine's cost-aware MTP window) is written into the run config of GSQ-RCO-IQ2_S and GSQ-RCO-IQ3_S ONLY (row key "run_env"; IQ3_XXS measured mixed, so it has none): the Unsloth builds and the .strata builds get nothing."""

    def test_only_the_iq2_s_and_iq3_s_rows_carry_it(self):
        for b in WITH_COST:
            self.assertEqual(F.gguf_run_env(b), {"STRATA_SPEC_COST": "1"}, b)
        for b in WITHOUT_COST + F.BUILDS + (None, "no-such-build"):
            self.assertEqual(F.gguf_run_env(b), {}, b)
        self.assertEqual({b for b, row in F.GGUF_QUANTS.items() if row.get("run_env")}, set(WITH_COST))
        self.assertEqual(F.RUN_ENV_KEYS, frozenset({"STRATA_SPEC_COST"}))

    def test_a_copy_not_the_row_is_returned(self):
        F.gguf_run_env("GSQ-RCO-IQ2_S")["STRATA_SPEC_COST"] = "0"
        self.assertEqual(F.gguf_run_env("GSQ-RCO-IQ2_S"), {"STRATA_SPEC_COST": "1"})

    def test_adopt_writes_it_for_the_iq2_s_and_iq3_s_builds_and_nothing_for_the_others(self):
        from strata_cli.launch import adopt
        for b in UD + GSQ:
            with self.subTest(build=b), tempfile.TemporaryDirectory() as td:
                td = Path(td)
                folder = td / "models" / F.FAMILY
                folder.mkdir(parents=True)
                for name in (F.gguf_trunk_view(b), F.gguf_files(b)["shard2"][0], F.GGUF_FILES["mmproj"][0]):
                    (folder / name).write_bytes(b"x")
                (folder / F.gguf_mtp_rt_name(b)).mkdir()
                tag = F.model_key(b)
                tok = td / "packs" / tag / "tokenizer"
                tok.mkdir(parents=True)
                (tok / "tokenizer.json").write_text("{}", encoding="utf-8")
                cfg, problems = adopt.plan(family=F.FAMILY, model=b, model_dir=folder, data_dir=td, src=td, context=32768, kv=None, model_name=tag, family_def={}, log=td / "x.log",
                                           backend="cuda", pack_name=tag)
                self.assertEqual(problems, [])
                if b in WITH_COST:
                    self.assertEqual(cfg["env"], {"STRATA_SPEC_COST": "1"})
                else:
                    self.assertNotIn("env", cfg)

    def test_the_install_step_writes_it_into_the_config_it_writes(self):
        text = Path(setup.__file__).read_text(encoding="utf-8")
        gguf = text[text.index("def install_qwen4_gguf("):text.index("def install_qwen4(")]
        self.assertIn("run_env = qwen4_family.gguf_run_env(model)", gguf)
        self.assertIn('cfg["env"] = {**(cfg.get("env") or {}), **run_env}', gguf)
        self.assertLess(gguf.index("run_env = qwen4_family.gguf_run_env(model)"), gguf.index("write_qwen4_setup_config(a, tag, cfg"))

    def test_a_setup_run_again_keeps_the_persons_own_value(self):
        new = {"model_name": "qwen4-35b-a3b-gsq-rco-iq2_s", "env": {"STRATA_SPEC_COST": "1"}}
        old = {"env": {"STRATA_SPEC_COST": "0", "STRATA_PERSONS_OWN": "5"}}
        kept = setup.carry_over(old, new)
        self.assertEqual(new["env"], {"STRATA_SPEC_COST": "0", "STRATA_PERSONS_OWN": "5"})                     # the person's 0 wins over the 1 this run generated, their own entry stays
        self.assertIn("env STRATA_SPEC_COST", kept)
        new = {"model_name": "qwen4-35b-a3b-gsq-rco-iq2_s", "env": {"STRATA_SPEC_COST": "1"}}
        setup.carry_over({"env": {"STRATA_SPEC_COST": "1"}}, new)                                              # the value setup wrote itself: nothing to keep
        self.assertEqual(new["env"], {"STRATA_SPEC_COST": "1"})
        new = {"model_name": "qwen4-35b-a3b-gsq-rco-iq2_s", "env": {"STRATA_SPEC_COST": "1"}}
        setup.carry_over({}, new)                                                                              # a config without an env section: the generated one stands
        self.assertEqual(new["env"], {"STRATA_SPEC_COST": "1"})

    def test_a_setup_run_for_an_unsloth_build_adds_nothing_and_keeps_the_persons_entry(self):
        new = {"model_name": "qwen4-35b-a3b-ud-q4_k_xl"}
        setup.carry_over({}, new)
        self.assertNotIn("env", new)
        new = {"model_name": "qwen4-35b-a3b-ud-q4_k_xl"}
        setup.carry_over({"env": {"STRATA_SPEC_COST": "0"}}, new)                                              # a person's own entry in an Unsloth config is theirs, as any other
        self.assertEqual(new["env"], {"STRATA_SPEC_COST": "0"})

    def test_serve_puts_the_config_env_over_the_process_environment_and_takes_an_existing_section(self):
        import os
        from serve import server
        with mock.patch.dict(os.environ, {"STRATA_SPEC_COST": "0"}):
            self.assertEqual(server.child_env({"env": {"STRATA_SPEC_COST": "1", "STRATA_OTHER": "2"}})["STRATA_SPEC_COST"], "1")     # the config's env is applied with `env[k] = v`: it overrides
            self.assertEqual(server.child_env({})["STRATA_SPEC_COST"], "0")                                                          # no section: the process environment stays
            self.assertEqual(server.child_env({"env": None})["STRATA_SPEC_COST"], "0")                                               # an empty / null section does not break the start

    def test_the_register_knows_the_setting_already(self):
        reg = (HERE.parent / "data" / "settings-register.json").read_text(encoding="utf-8")
        self.assertEqual(reg.count('"name": "STRATA_SPEC_COST"'), 1)


if __name__ == "__main__":
    unittest.main()
