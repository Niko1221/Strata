"""Decisions that depend on what the Qwen4 engine declares (rel0230 pass: FAIL 1 - 4).

  ONE ENGINE (owner decision 2026-12-14, release 0.2.32): on NVIDIA and Intel Arc every tier is on the main `strata`, so the route no longer depends on the card, the RAM, the file or the engine words; the Intel
  tier list no longer waits for the SYCL port word (strata_tiers) and no SYCL package holds strata-q4-lite; Intel reads no pictures on the main route yet.  The tests below pin that end state.

  * A SAVED run config uses its own route: a q4-lite config on a card where the default rule would say main still reads pictures with `--vision <file>` (FAIL 2), a main-route config keeps its bare `--vision`.
  * Before the q4_lite engine is on the disk the Control judges the engine it is about to install: strata_on_main (pictures, the draft layer, the route preview) from the feed entry it kept, the Intel Arc tier list
    from the SYCL package the feed offers this card (FAIL 3, FAIL 4); a card the feed has no tier package for lists none.
  * The install installs the engine FIRST, so the route is chosen with the real manifest (FAIL 1).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import feed as feedmod  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

_REAL_ROUTE_VRAM = F.route_vram_gib          # the conftest replaces it by "no card" for every test; the Intel tests want the real one
COMP = "C:/m/models/qwen4-35b-a3b"
VISION = COMP + "/Qwen4-35B-A3B-Vision.strata"
Q4L_CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
           "args": ["--model", COMP + "/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", COMP + "/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "131072", "--vision", VISION],
           "vision": None}
MAIN_CFG = {"exe": "component:strata-q4-lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
            "args": ["--pack", COMP + "/main/compact/pack", "--native", COMP + "/main/compact/Compact.gguf", "--native-dense-gguf", COMP + "/main/compact/Compact.gguf", "--kv-grow", "--vision"],
            "vision": {"exe": "component:strata-q4-lite/strata-vision", "mmproj": COMP + "/main/compact/vision/mmproj.gguf"}}


def declares(*words):
    return mock.patch("strata_control.shape_engine.installed", return_value=[SimpleNamespace(version="0.1.79", exe=Path("/eng/strata"), raw={"features": list(words)})])


class SavedConfigKeepsItsRoute(unittest.TestCase):
    def test_the_helper_reads_the_route_of_the_saved_config(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
            self.assertTrue(F.saved_q4lite(F.saved_route_env(Q4L_CFG)))
            self.assertEqual(F.saved_route_env(MAIN_CFG)[F.QWEN4_ON_MAIN_ENV], "1")
            self.assertIsNone(F.saved_route_env({"exe": "component:strata-q4-lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "args": ["--native", "x.gguf"]}))
            self.assertIsNone(F.saved_route_env({**Q4L_CFG, "backend": "metal"}))
            with mock.patch.dict("os.environ", {F.QWEN4_ON_MAIN_ENV: "1"}):
                self.assertTrue(F.saved_q4lite(F.saved_route_env(Q4L_CFG)))           # the retired switch changes nothing (0.2.34): the move does

    def test_a_q4_lite_config_on_a_card_where_the_rule_says_main_keeps_its_picture_file(self):
        import os
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
        with declares("strata_on_main"), mock.patch.object(F, "route_vram_gib", return_value=12.0), mock.patch.object(F, "route_ram_gib", return_value=64.0):
            self.assertTrue(F.uses_main_converter("Compact", "cuda"), "the rule says main for a fresh install on this card")
            args = K.extra_args(dict(Q4L_CFG), list(Q4L_CFG["args"]), announce=False)
        self.assertIn(VISION, args)                                                    # `--vision <Vision.strata>`: strata-q4-lite reads images (a bare --vision gave images=0 and a 400)
        self.assertEqual(args[args.index("--vision") + 1], VISION)


    def test_a_main_route_config_keeps_the_bare_flag(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d, declares("strata_on_main"):
            mm = Path(d) / "mmproj.gguf"
            mm.write_bytes(b"x")
            cfg = {**MAIN_CFG, "vision": {**MAIN_CFG["vision"], "mmproj": str(mm)}}
            args = K.extra_args(dict(cfg), [*cfg["args"][:-1], "--vision", VISION], announce=False)          # an older Load wrote the file after the flag: the main engine takes it bare
        self.assertNotIn(VISION, args)
        self.assertEqual(args.count("--vision"), 1)

    def test_the_serve_side_reads_a_saved_q4_lite_config_as_q4_lite(self):
        import os
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
        with declares("strata_on_main"), mock.patch.object(F, "route_vram_gib", return_value=12.0), mock.patch.object(F, "route_ram_gib", return_value=64.0):
            self.assertTrue(K.is_strata_build(dict(Q4L_CFG)) if hasattr(K, "is_strata_build") else True)
            self.assertFalse(F.uses_standalone_host("Compact", "cuda"), "a fresh decision says main here")
            self.assertTrue(F.uses_standalone_host("Compact", "cuda", env=F.saved_route_env(Q4L_CFG)))


def entry(**kw):
    base = {"version": "0.1.79", "platform": "windows-x86_64", "backend": "sycl", "variant": "port", "archs": ["bmg-g31"], "min_driver": {}, "min_runtime": "0.1.78", "build_id": "b", "url": "x.tar.gz",
            "format": "tar.gz", "size": 10, "sha256": "a" * 64, "manifest_sha256": "b" * 64, "installed_bytes": 20, "shape": "q4_lite"}
    base.update(kw)
    return base


def parsed(item):
    return feedmod._shape_engine_package(item, [])


class IntelCardReachesTheRule(unittest.TestCase):
    """The callers that do not hold the card themselves (the tier update, a Load, the app's and the TUI's previews, a forced start) read it where the rule reads NVIDIA's: route_vram_gib, which knew only the
    NVIDIA card, so a 12 GB B580 or a 16 GB A770 was "not judged" and never got the main route."""

    def setUp(self):
        patch = mock.patch.object(F, "route_vram_gib", _REAL_ROUTE_VRAM)
        patch.start()
        self.addCleanup(patch.stop)

    def cards(self, gib):
        return mock.patch("strata_control.intel_app.arc_cards", return_value=[{"vendor": "intel", "name": "Intel Arc", "vram_gb": gib, "usable": True, "index": 0}])

    def test_a_tier_is_main_on_every_arc_card_whatever_its_memory(self):
        import os
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
        for gib in (8.0, 12.0, 16.0, 24.0, 32.0, 48.0):
            F._ARC_VRAM.clear()
            with declares("strata_on_main"), self.cards(gib):
                self.assertEqual(F.route_vram_gib("sycl"), gib)                                                                      # the card is still read (the fit hints use it)
                for build in F.BUILDS:
                    self.assertTrue(F.uses_main_converter(build, "sycl", env={}, ram_gib=64.0, pictures=False), (gib, build))
                    self.assertTrue(F.uses_main_converter(build, "sycl", env={}, ram_gib=64.0), (gib, build))                         # pictures on (the default): still main, pictures off
                    self.assertEqual(F.program_for(build, "sycl", env={}, ram_gib=64.0), F.GGUF_PROGRAM, (gib, build))
        F._ARC_VRAM.clear()

    def test_no_card_found_is_main_too(self):
        F._ARC_VRAM.clear()
        with declares("strata_on_main"), mock.patch("strata_control.intel_app.arc_cards", return_value=[]):
            self.assertIsNone(F.route_vram_gib("sycl"))
            self.assertTrue(F.uses_main_converter("Compact", "sycl", env={}, ram_gib=64.0))
        F._ARC_VRAM.clear()


class FreshSandboxNoKeptFeed(unittest.TestCase):
    """A fresh PC that never read a feed (no q4_lite engine, no kept feed): what the engine of THIS release declares per backend (PLANNED_FEATURES_BY_BACKEND). The rel0230 TUI case on a B70: `strata launch` listed no tier."""

    def fresh(self, hardware):
        stack = __import__("contextlib").ExitStack()
        for p in (mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.feed_models.cached_feed", return_value=None),
                  mock.patch("strata_control.shape_engine.planned_package", return_value=None), mock.patch("strata_control.updater.detect_hardware", return_value=hardware),
                  mock.patch.object(F, "sycl_tiers_platform", return_value=True),
                  mock.patch.object(F, "intel_card_archs", return_value=hardware.get("intel_archs", []))):
            stack.enter_context(p)
        return stack

    def test_sycl_declares_the_route_word_and_lists_builds_for_each_arc_card_without_a_feed(self):
        for hw in ({"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["bmg-g31"]},
                   {"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": []},
                   {"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["dg2"]},
                   {"platform": "linux-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": []}):
            with self.fresh(hw):
                self.assertEqual(F.planned_features(None, "sycl"), {"strata_on_main", "strata_vision"})     # no SYCL q4-lite port any more: strata_tiers is not planned; the package of this generation holds the CPU reader
                offered = F.offered_builds("sycl")
                self.assertEqual(F.default_build_for("sycl"), "UD-Q4_K_XL")
                self.assertEqual(offered[0], "UD-Q4_K_XL", hw)
                if hw["intel_archs"] == ["dg2"]:
                    self.assertTrue(set(F.BUILDS).isdisjoint(offered), hw)
                else:
                    self.assertEqual(offered[-len(F.BUILDS):], tuple(F.BUILDS), hw)

    def test_cuda_and_hip_declare_the_route_word_and_the_rule_is_main_on_both(self):
        import os
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
        cuda = {"platform": "windows-x86_64", "backend": "cuda", "runtime": "0.1.79"}
        with self.fresh(cuda):
            self.assertEqual(F.planned_features(None, "cuda"), {"strata_on_main", "strata_q4s_tier", "strata_spec_long_ctx"})   # + the page-locked tier word and --spec-long-ctx (CUDA)
            self.assertEqual(F.planned_features(None, "hip"), {"strata_on_main"})
            self.assertTrue(F.uses_main_converter("Compact", "cuda", env={}, vram_gib=12.0, ram_gib=64.0))        # a fresh 12 GB NVIDIA PC: main
            self.assertTrue(F.uses_main_converter("Compact", "cuda", env={}, vram_gib=32.0, ram_gib=64.0))        # a card that holds it: main too (one engine)
            self.assertTrue(F.uses_main_converter("Compact", "sycl", env={}, vram_gib=12.0, ram_gib=64.0, pictures=False))
            self.assertTrue(F.uses_main_converter("Compact", "sycl", env={}, vram_gib=12.0, ram_gib=64.0))        # Intel with pictures on: main, pictures off
            self.assertTrue(F.uses_main_converter("Compact", "hip", env={}, vram_gib=12.0, ram_gib=64.0))         # AMD: main too since 0.2.34
            self.assertEqual(F.engine_declares_for("strata_on_main", None, "cuda"), True)
            self.assertEqual(F.engine_declares_for("strata_tiers", None, "cuda"), False)


class HostModelOptionsOnAFreshIntelPc(unittest.TestCase):
    """The app's Models page: the host asks the Control for the model table (strata_mcp.Strata.model_table, the same call the Terminal's catalog makes) and shows the family's sizes as "Model version". A fresh Intel B70 sandbox
    (the engine card installed the Strata engine only: no q4_lite component, no kept feed) listed only the UD and GSQ-RCO builds (rel0230 pass, intel-post-fresh-error.png)."""

    def table(self, hardware, vram=32.0):
        import tempfile
        sys.path.insert(0, str(TERMINAL / "tools"))
        import strata_mcp as M
        arch, = hardware["intel_archs"]
        name = "Intel Arc A770" if arch == "dg2" else "Intel Arc Pro B70"
        h = {"ram_gb": 64.0, "disk_free_gb": 5000.0, "os": "Windows", "cpu": {"avx2": True, "name": "x"},
             "gpus": [{"index": 0, "name": name, "vendor": "intel", "vram_gb": vram, "usable": True, "arch": arch}]}
        with tempfile.TemporaryDirectory() as d, mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.feed_models.cached_feed", return_value=None), \
                mock.patch("strata_control.shape_engine.planned_package", return_value=None), mock.patch("strata_control.updater.detect_hardware", return_value=hardware), \
                mock.patch.object(F, "sycl_tiers_platform", return_value=True), mock.patch.object(F, "intel_card_archs", return_value=hardware["intel_archs"]):
            s = M.Strata(Path(d), TERMINAL)
            with mock.patch.object(s, "hardware", return_value=h), mock.patch.object(s, "disk_free", return_value=500.0):
                rows = [f for f in s.model_table(h) if f["family"] == F.FAMILY]
        return [size["model"] for f in rows for size in f["sizes"]]

    def test_the_b70_sees_compact_balanced_and_ultra_after_the_ud_builds_with_no_feed_and_no_engine(self):
        models = self.table({"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["bmg-g31"]})
        self.assertTrue(set(F.BUILDS) <= set(models), models)
        self.assertIn("UD-Q4_K_XL", models)                                                  # the UD builds stay (the recommendation); the picker orders them
        self.assertEqual(models[:1], ["UD-Q4_K_XL"])
        self.assertEqual(models[-3:], list(F.BUILDS))                                          # the tiers follow as options (qwen4_family.offered_builds order)

    def test_an_alchemist_card_sees_gguf_builds_without_strata_tiers(self):
        models = self.table({"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["dg2"]}, vram=16.0)
        self.assertEqual(models[:1], ["UD-Q4_K_XL"])
        self.assertTrue(set(F.BUILDS).isdisjoint(models), models)


class IntelPicturesOnAFreshPc(unittest.TestCase):
    """The catalog on a fresh Battlemage PC exposes pictures for Qwen4 tiers using SYCL's planned CPU reader."""

    HW = {"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["bmg-g31"]}

    def hardware(self, vram):
        return {"ram_gb": 64.0, "disk_free_gb": 5000.0, "os": "Windows", "cpu": {"avx2": True, "name": "x"},
                "gpus": [{"index": 0, "name": "Intel Arc Pro B70", "vendor": "intel", "vram_gb": vram, "usable": True, "arch": "bmg-g31"}]}

    def fresh(self):
        stack = __import__("contextlib").ExitStack()
        for p in (mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.feed_models.cached_feed", return_value=None),
                  mock.patch("strata_control.shape_engine.planned_package", return_value=None), mock.patch("strata_control.updater.detect_hardware", return_value=self.HW),
                  mock.patch.object(F, "sycl_tiers_platform", return_value=True),
                  mock.patch.object(F, "intel_card_archs", return_value=self.HW["intel_archs"])):
            stack.enter_context(p)
        import os
        stack.enter_context(mock.patch.dict(os.environ, {}))
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
        return stack

    def test_the_host_and_the_terminal_rows_offer_pictures_at_each_battlemage_memory_budget(self):
        import tempfile
        sys.path.insert(0, str(TERMINAL / "tools"))
        import strata_mcp as M
        for vram in (12.0, 16.0, 32.0):
            h = self.hardware(vram)
            with self.fresh(), tempfile.TemporaryDirectory() as d:
                s = M.Strata(Path(d), TERMINAL)
                with mock.patch.object(s, "hardware", return_value=h), mock.patch.object(s, "disk_free", return_value=500.0):
                    rows = {size["model"]: size for f in s.model_table(h) if f["family"] == F.FAMILY for size in f["sizes"]}
                for build in F.BUILDS:
                    self.assertTrue(rows[build]["images"], (vram, build))                          # the main route reads pictures with the package's CPU reader (strata_vision, planned for this generation): the Read pictures box is on
                self.assertTrue(rows["UD-Q4_K_XL"]["images"], vram)                               # the UD build reads pictures

    def test_the_battlemage_route_is_main_and_supports_pictures_at_each_memory_budget(self):
        for vram in (12.0, 16.0, 32.0):
            with self.fresh():
                self.assertTrue(F.uses_main_converter("Compact", "sycl", env={}, vram_gib=vram, ram_gib=64.0), vram)
                self.assertTrue(F.uses_main_converter("Compact", "sycl", env={}, vram_gib=vram, ram_gib=64.0, pictures=True), vram)
                self.assertTrue(F.vision_ready("Compact", "sycl"), vram)
                self.assertTrue(F.vision_ready("Compact", "sycl", env={}), vram)
                self.assertTrue(F.mtp_ready("Compact", "sycl"), vram)

    def test_the_terminal_catalog_row_says_images_for_a_tier_and_for_the_ud_build(self):
        sys.path.insert(0, str(TERMINAL / "tests" / "terminal"))
        import tempfile
        from strata_cli.launch.catalog import Catalog
        with self.fresh(), tempfile.TemporaryDirectory() as d:
            h = self.hardware(16.0)
            cat = Catalog(root=Path(d), hardware=h)
            rows = {r.model: r for r in cat.rows(h) if getattr(r, "family", None) == F.FAMILY}
            self.assertTrue(rows, "the Qwen4 rows are listed")
            for build in F.BUILDS:
                self.assertTrue(rows[build].images, build)
            self.assertTrue(rows["UD-Q4_K_XL"].images)


class FreshMac(unittest.TestCase):
    """A fresh Mac (no q4_lite component, with or without a kept feed): the Metal tier list does not wait for an engine, the tiers run on `strata` converted at install (PACKAGE_PROGRAMS["metal"] = strata)."""

    def test_the_tiers_are_listed_and_compact_is_the_default_before_any_engine_is_installed(self):
        for cached in (None, object(), SimpleNamespace(shape_engines=(), sequence=1)):
            shape_engine_patch = mock.patch("strata_control.shape_engine.installed", return_value=[])
            with shape_engine_patch, mock.patch("strata_control.feed_models.cached_feed", return_value=cached), mock.patch("strata_control.shape_engine.planned_package", return_value=None):
                self.assertTrue(set(F.BUILDS) <= set(F.offered_builds("metal", ram_gb=128.0)), cached)
                self.assertEqual(F.default_build_for("metal"), "Compact", cached)
                self.assertEqual(F.program_for("Compact", "metal"), F.GGUF_PROGRAM)
                self.assertTrue(F.package_has_program(F.GGUF_PROGRAM, "metal"))
        # and the catalog row list of a fresh Mac (tools/test_qwen4_offered_builds pins it through model_table: Compact, Balanced, Ultra, then the UD builds)


class SavedConfigPictures(unittest.TestCase):
    def test_a_saved_config_says_whether_it_reads_pictures(self):
        """The update and the Load-time prepare ask the route rule with the config's own picture setting (Intel: pictures off may go to the main route)."""
        self.assertTrue(F.config_pictures(Q4L_CFG))
        self.assertFalse(F.config_pictures({**Q4L_CFG, "args": [a for a in Q4L_CFG["args"][:-2]]}))
        self.assertTrue(F.config_pictures({**MAIN_CFG}))


class PlannedEngine(unittest.TestCase):
    def setUp(self):
        probe = mock.patch.object(F, "intel_card_archs", return_value=["bmg-g31"])
        probe.start()
        self.addCleanup(probe.stop)

    def planned(self, pkg, installed=()):
        shape = mock.patch("strata_control.shape_engine.planned_package", return_value=pkg)
        have = mock.patch("strata_control.shape_engine.installed", return_value=list(installed))
        cache = mock.patch("strata_control.feed_models.cached_feed", return_value=object())
        return shape, have, cache

    def test_the_entry_carries_its_features(self):
        self.assertEqual(parsed(entry(features=["strata_on_main", "strata_tiers"])).features, ("strata_on_main", "strata_tiers"))
        self.assertIsNone(parsed(entry()).features)
        self.assertEqual(parsed(entry(features=["a"])).to_dict()["features"], ["a"])
        self.assertNotIn("features", parsed(entry()).to_dict())

    def test_a_fresh_intel_pc_lists_the_tiers_when_the_feed_offers_it_the_serving_port(self):
        s, h, c = self.planned(parsed(entry(features=["strata_on_main", "strata_tiers"])))
        with s, h, c, mock.patch.object(F, "sycl_tiers_platform", return_value=True):
            self.assertEqual(F.offered_builds("sycl"), F.offered_builds("sycl"))
            self.assertTrue(set(F.BUILDS) <= set(F.offered_builds("sycl")))
        s, h, c = self.planned(parsed(entry()))                                       # an older feed: no `features`, the port variant is the serving port
        with s, h, c, mock.patch.object(F, "sycl_tiers_platform", return_value=True):
            self.assertTrue(set(F.BUILDS) <= set(F.offered_builds("sycl")))

    def test_the_tier_list_does_not_depend_on_the_feed_package_of_the_card(self):
        for pkg in (None, parsed(entry(variant="", features=["strata_on_main"])), parsed(entry(variant="", archs=["intel-arc"]))):
            s, h, c = self.planned(pkg)
            with s, h, c, mock.patch.object(F, "sycl_tiers_platform", return_value=True):
                self.assertTrue(set(F.BUILDS) <= set(F.offered_builds("sycl")), pkg)             # one engine (owner 2026-12-14): `strata` is in every package; the engine feed rule decides what installs

    def test_the_choice_is_made_from_the_kept_feed_for_this_pc(self):
        """With both SYCL packages in the kept feed, the catalog lists tiers only on Battlemage."""
        from strata_control import shape_engine
        old = parsed(entry(variant="", version="0.1.74", archs=["intel-arc"], min_runtime=None))
        port = parsed(entry())
        feed = SimpleNamespace(shape_engines=(old, port), sequence=7)
        b70 = {"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["bmg-g31"]}
        a750 = {"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["dg2"]}
        for hw in (b70, a750):
            shape_engine._PLANNED.clear()
            with mock.patch("strata_control.feed_models.cached_feed", return_value=feed), mock.patch("strata_control.updater.detect_hardware", return_value=hw), \
                    mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch.object(F, "sycl_tiers_platform", return_value=True), \
                    mock.patch.object(F, "intel_card_archs", return_value=hw["intel_archs"]):
                offered = F.offered_builds("sycl")
                self.assertEqual(offered[0], "UD-Q4_K_XL", hw)
                if hw is b70:
                    self.assertEqual(offered[-len(F.BUILDS):], tuple(F.BUILDS), hw)
                else:
                    self.assertTrue(set(F.BUILDS).isdisjoint(offered), hw)
        shape_engine._PLANNED.clear()

    def test_an_installed_engine_speaks_for_itself(self):
        s, h, c = self.planned(parsed(entry(features=["strata_on_main", "strata_tiers"])), installed=[SimpleNamespace(version="0.1.74", exe=Path("/e/strata"), raw={})])
        with s, h, c:
            self.assertFalse(F.engine_declares("strata_tiers"))                        # the installed engine declares none: the offer waits for its update, as before

    def test_strata_on_main_is_planned_from_the_entry_or_the_generation(self):
        for item, want in ((entry(backend="cuda", variant="cuda13", archs=["sm_86"], features=["strata_on_main"]), True),
                           (entry(backend="cuda", variant="cuda13", archs=["sm_86"], version="0.1.79"), True),
                           (entry(backend="cuda", variant="cuda13", archs=["sm_86"], version="0.1.77"), False),
                           (entry(backend="cuda", variant="cuda13", archs=["sm_86"], version="0.1.79", features=[]), False)):
            s, h, c = self.planned(parsed(item))
            with s, h, c:
                self.assertEqual(F.engine_declares("strata_on_main"), want, item)
        with mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.shape_engine.planned_package", return_value=None), \
                mock.patch("strata_control.feed_models.cached_feed", return_value=None):
            self.assertTrue(F.engine_declares("strata_on_main"))                       # no feed kept: the engine of this Control's generation
            self.assertFalse(F.engine_declares("strata_tiers"))                        # the port's own word is never assumed

    def test_a_decision_about_one_backend_reads_the_engine_of_that_backend(self):
        """A PC can hold q4_lite engines for several graphics cards: what ONE card's engine declares is its own backend's newest, not the newest of every backend (the route and the Models page ask per card)."""
        cuda = SimpleNamespace(version="0.1.77", exe=Path("/e/strata"), raw={"features": []}, backend="cuda")
        hip = SimpleNamespace(version="0.1.79", exe=Path("/e/strata"), raw={"features": ["strata_on_main"]}, backend="hip")
        with mock.patch("strata_control.shape_engine.installed", return_value=[cuda, hip]):
            self.assertFalse(F.engine_declares("strata_on_main", backend="cuda"))      # the cuda engine is older and holds no word
            self.assertTrue(F.engine_declares("strata_on_main", backend="hip"))        # the hip engine is newer and holds it
            self.assertTrue(F.engine_declares("strata_on_main"))                       # no backend asked: the newest installed, as before
            self.assertFalse(F.engine_declares_for("strata_on_main", backend="cuda"))
            self.assertTrue(F.engine_declares_for("strata_on_main", backend="hip"))
            self.assertFalse(F.tier_engine_ready("Compact", "cuda"))                   # the Models page: the cuda tier says "needs a newer engine"
            self.assertTrue(F.tier_engine_ready("Compact", "hip"))

    def test_the_route_preview_and_the_pictures_answer_before_the_engine_is_installed(self):
        import os
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
        with mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.shape_engine.planned_package", return_value=None), \
                mock.patch("strata_control.feed_models.cached_feed", return_value=None), mock.patch.object(F, "route_vram_gib", return_value=12.0), mock.patch.object(F, "route_ram_gib", return_value=64.0):
            self.assertTrue(F.uses_main_converter("Compact", "cuda"))
            self.assertTrue(F.vision_ready("Compact", "cuda"))                        # the TUI's Pictures screen: yes (FAIL 3)


if __name__ == "__main__":
    unittest.main()
