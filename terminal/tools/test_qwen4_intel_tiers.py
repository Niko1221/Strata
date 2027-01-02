"""Intel Arc: the .strata tiers (Compact / Balanced / Ultra) are an OPTION and run on the main `strata` (ONE ENGINE, owner decision 2026-12-14, release 0.2.32): no SYCL strata-q4-lite is packaged any more, so the
capability word `strata_tiers` of the retired port no longer decides the offer; the tiers are offered wherever the package holds `strata`.  UD-Q4_K_XL stays the recommendation and comes first.  The draft layer is on,
Loop and Read pictures are off for the tiers there, as on the main route (STRATA_SYCL_READY / qwen4_family.MAIN_ROUTE_PICTURES); no slots and no RAM-reserve flag on Intel yet."""
from __future__ import annotations

import sys
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import qwen4_family as F, qwen4_fit  # noqa: E402

TIERS = tuple(F.BUILDS)
UD = tuple(g for g in F.GGUF_BUILDS if g.startswith("UD-") or g == "Q8_0")
ALL_GGUFS = tuple(g for g in F.GGUF_BUILDS if g not in F.KQ_BUILDS + F.ATOMIC_BUILDS + F.ABIRAY_BUILDS)          # the GGUF rows before the kquants (these are offered from engine 0.1.81: ggufs_for)
FLAG = F.ENGINE_CAPABILITY_FLAGS["sycl_tiers"]


_MODULE_PATCHES = ()


def setUpModule():
    """These tests model an INSTALLED engine (or a feed that offers no tier package): what a PC with no engine and no kept feed is about to install (qwen4_family.planned_features: the generation default) and the card
    of the PC the tests run on (the route default) stay out; test_qwen4_fresh_install.py has those."""
    global _MODULE_PATCHES
    _MODULE_PATCHES = (mock.patch.object(F, "planned_features", lambda components=None, backend=None: set()), mock.patch.dict(os.environ, {"STRATA_QWEN4_ON_MAIN": "0"}))
    for patch in _MODULE_PATCHES:
        patch.start()


def tearDownModule():
    for patch in reversed(_MODULE_PATCHES):          # (pytest does not run unittest.addModuleCleanup: stop them here, or they leak into the next module)
        patch.stop()


def ggufs_for(version):
    kq = F.KQ_BUILDS + F.ABIRAY_BUILDS if version in ("0.2.0", None) else ()   # the kquants + Abiray Q4_K_S: from engine 0.1.81, or no engine yet (the install brings it)
    return ALL_GGUFS + kq if version in ("0.1.76", "0.2.0", None) else UD


def engine(declares=True, holds_program=True, windows=True, version="0.1.75"):
    """An installed SYCL q4_lite engine: does it declare the flag, hold strata-q4-lite, on a supported SYCL tier OS or not."""
    return (mock.patch.object(F, "installed_engine_version", lambda components=None: version),
            mock.patch.object(F, "engine_has_program", lambda components=None, program=F.STRATA_PROGRAM: holds_program),
            mock.patch.object(F, "engine_declares", lambda flag, components=None: bool(declares) and flag == FLAG),
            mock.patch.object(F, "sycl_tiers_platform", lambda: windows))


class Offer(unittest.TestCase):
    def offered(self, backend="sycl", **kw):
        a, b, c, d = engine(**kw)
        with a, b, c, d, mock.patch.object(F, "intel_card_archs", return_value=["bmg-g31"]):
            return F.offered_builds(backend), F.default_build_for(backend)

    def test_the_flag_is_strata_tiers(self):
        self.assertEqual(FLAG, "strata_tiers")                                  # (still read in an old manifest; no new package writes it)

    def test_the_tiers_are_offered_whatever_the_engine_declares_or_holds(self):
        for version in ("0.1.73", "0.1.74", "0.1.75", "0.1.75.1", "0.1.76", "0.2.0", None):
            for kw in ({"declares": False}, {"declares": True}, {"declares": False, "holds_program": False}, {"windows": False}):
                offered, default = self.offered(version=version, **kw)
                self.assertEqual(offered, ggufs_for(version) + TIERS, (version, kw))          # UD first, the tiers as options: they run on `strata`, which every package holds
                self.assertEqual(default, "UD-Q4_K_XL", (version, kw))                          # recommend, never force

    def test_other_backends_keep_their_order_and_default(self):
        for backend in ("cuda", "hip"):
            for kw in ({"declares": True}, {"declares": False}):
                offered, default = self.offered(backend=backend, **kw)
                self.assertEqual(offered, TIERS + UD + (F.ATOMIC_BUILDS if backend == "cuda" else ()), (backend, kw))
                self.assertEqual(default, "UD-IQ3_XXS" if backend == "cuda" else "Compact", (backend, kw))


class Declaration(unittest.TestCase):
    """engine_declares reads the installed engine's manifest ("features": a list or a {word: 1} object)."""

    def declares(self, raw, installed=True):
        have = [SimpleNamespace(raw=raw, version="0.1.75")] if installed else []
        with mock.patch("strata_control.shape_engine.installed", lambda shape, components=None: have):
            return F.engine_declares(FLAG)

    def test_list_and_object_forms(self):
        self.assertTrue(self.declares({"features": ["strata_tiers"]}))
        self.assertTrue(self.declares({"features": {"strata_tiers": 1}}))
        self.assertTrue(self.declares({"features": ["x", "strata_tiers"]}))

    def test_absent_empty_zero_or_other_flags_do_not_declare(self):
        for raw in ({}, {"features": []}, {"features": {"strata_tiers": 0}}, {"features": ["other"]}, {"features": None}, {"notes": "strata_tiers"}):
            self.assertFalse(self.declares(raw), raw)
        self.assertFalse(self.declares({"features": ["strata_tiers"]}, installed=False))    # no engine installed

    def test_a_broken_manifest_never_raises(self):
        with mock.patch("strata_control.shape_engine.installed", side_effect=RuntimeError("x")):
            self.assertFalse(F.engine_declares(FLAG))


class Recommendation(unittest.TestCase):
    def test_the_rule_never_recommends_a_tier_on_intel(self):
        rows = qwen4_fit.rows(16.0, 32.0, backend="sycl")
        self.assertTrue(rows)
        self.assertFalse([r for r in rows if r["recommended"]], "no tier is recommended on Intel")
        self.assertTrue([r for r in qwen4_fit.rows(16.0, 32.0, backend="hip") if r["recommended"]], "AMD keeps its .strata tier recommendation")
        adv = qwen4_fit.advise(16.0, 32.0, backend="sycl", build="Compact")
        self.assertEqual(adv["recommended"]["build"], "UD-Q4_K_XL")
        self.assertEqual(adv["build"], "Compact")                              # the person's choice is respected
        adv_hip = qwen4_fit.advise(16.0, 32.0, backend="hip")
        self.assertIn(adv_hip["recommended"]["build"], TIERS)
        adv_cuda = qwen4_fit.advise(16.0, 32.0, backend="cuda")
        self.assertEqual(adv_cuda["recommended"]["build"], "UD-IQ3_XXS")       # GG-08 / B1: NVIDIA defaults to memory-matched Unsloth v3.5 GGUF


class Features(unittest.TestCase):
    def test_a_tier_on_intel_has_the_draft_layer_and_pictures_but_no_loop_on_the_main_route(self):
        with mock.patch.object(F, "planned_features", lambda components=None, backend=None: {"strata_on_main", "strata_vision"}):          # the engine of this generation: the package holds the CPU reader
            for build in TIERS:
                self.assertTrue(F.mtp_ready(build, "sycl"), build)
                self.assertTrue(F.vision_ready(build, "sycl"), build)              # the CPU `strata-vision` of the package (capability word strata_vision)
                self.assertFalse(F.loop_ready(build, "sycl"), build)               # the main route has no Loop row for sycl
        for build in TIERS:                                                         # with no word (an older package, or none planned): pictures off
            self.assertFalse(F.vision_ready(build, "sycl"), build)
        self.assertEqual(F.STRATA_SYCL_READY, {"mtp": True, "vision": True, "loop": False})

    def test_the_table_is_the_switch_for_a_saved_config_that_still_names_the_port_and_nothing_else_changes(self):
        saved = {"exe": "component:strata-q4-lite/strata-q4-lite", "backend": "sycl", "model_name": F.model_key("Compact"), "args": ["--model", "D:/m/Qwen4-35B-A3B-Compact.strata"]}
        env = F.saved_route_env(saved)
        with mock.patch.dict(F.STRATA_SYCL_READY, {"mtp": True, "vision": True, "loop": True}):
            for build in TIERS:
                self.assertTrue(F.mtp_ready(build, "sycl", env=env) and F.vision_ready(build, "sycl", env=env) and F.loop_ready(build, "sycl", env=env), build)
        for build in TIERS:                                                     # cuda / hip / metal untouched
            self.assertTrue(F.mtp_ready(build, "cuda"), build)
            self.assertTrue(F.loop_ready(build, "cuda"), build)
            self.assertTrue(F.mtp_ready(build, "metal") and F.vision_ready(build, "metal"), build)
        self.assertTrue(F.mtp_ready("UD-Q4_K_XL", "sycl"))                      # the UD build on Intel: as before
        self.assertTrue(F.vision_ready("UD-Q4_K_XL", "sycl"))

    def test_no_slots_and_no_ram_reserve_flag_on_intel_even_with_a_new_engine(self):
        a, b, c, d = engine()
        with a, b, c, d:
            for build in TIERS:
                self.assertFalse(F.parallel_offered(build, "sycl"), build)
                self.assertEqual(F.parallel_args(8, build, "sycl"), [])
                self.assertEqual(F.ram_reserve_args(build, "sycl", 4096), [])
                saved = {F.SAVED_Q4LITE_ENV: "1"}                                                  # AMD, a saved config still on the standalone host: as before
                self.assertEqual(F.parallel_args(8, build, "hip", env=saved), ["--parallel", "8"])
                self.assertEqual(F.ram_reserve_args(build, "hip", 4096, env=saved), ["--ram-reserve-mib", "4096"])

    def test_the_withheld_flags_of_an_intel_tier_are_still_named(self):
        self.assertEqual(set(F.INTEL_TIER_WITHHELD_FLAGS), {"--kv", "--vram-reserve", "--parallel", "--batch", "--slots", "--ram-reserve-mib"})
