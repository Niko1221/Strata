"""THE shipped-backend switch of NemoChonk (nemochonk_family.SHIPPED_BACKENDS): Control, the launcher, setup, the model table (strata_mcp.py, which the app's fit reads) offer NemoChonk only on a backend this
release ships a package for: NVIDIA (cuda) on Windows and Linux x86_64 to start with; every other row is False until rc0235 flips it."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup as strata_setup
from strata_cli.launch import settings as S
from strata_control import nemochonk_family as F


class Switch(unittest.TestCase):
    def test_the_ship_set_is_cuda_on_windows_and_linux_the_spark_and_the_mac(self):
        self.assertEqual(set(F.SHIPPED_BACKENDS), {"windows-x86_64", "linux-x86_64", "linux-aarch64", "macos-arm64"})
        shipped = {(row, b) for row, bs in F.SHIPPED_BACKENDS.items() for b, on in bs.items() if on}
        self.assertEqual(shipped, {("windows-x86_64", "cuda"), ("windows-x86_64", "hip"), ("windows-x86_64", "sycl"), ("linux-x86_64", "cuda"), ("linux-x86_64", "hip"), ("linux-x86_64", "sycl"),
                                   ("linux-aarch64", "cuda"), ("macos-arm64", "metal")})
        for bs in F.SHIPPED_BACKENDS.values():
            self.assertEqual(set(bs), set(F.BACKENDS))

    def test_platform_rows(self):
        self.assertEqual(F.platform_key("win32", "AMD64"), "windows-x86_64")
        self.assertEqual(F.platform_key("linux", "x86_64"), "linux-x86_64")
        self.assertEqual(F.platform_key("linux", "aarch64"), "linux-aarch64")
        self.assertEqual(F.platform_key("darwin", "arm64"), "macos-arm64")

    def test_backend_by_platform(self):
        env = {}
        self.assertTrue(F.backend_shipped("cuda", "win32", "AMD64", env))
        self.assertTrue(F.backend_shipped("cuda", "linux", "x86_64", env))
        self.assertTrue(F.backend_shipped("cuda", "linux", "aarch64", env))
        self.assertTrue(F.backend_shipped("metal", "darwin", "arm64", env))
        self.assertTrue(F.backend_shipped("hip", "win32", "AMD64", env))
        self.assertTrue(F.backend_shipped("sycl", "win32", "AMD64", env))
        self.assertTrue(F.backend_shipped("hip", "linux", "x86_64", env))
        self.assertTrue(F.backend_shipped("sycl", "linux", "x86_64", env))
        for plat, mach, backend in (("linux", "aarch64", "hip"), ("linux", "aarch64", "sycl"), ("win32", "AMD64", "metal"), ("darwin", "arm64", "cuda"),
                                    ("darwin", "arm64", "hip"), ("darwin", "arm64", "sycl")):
            self.assertFalse(F.backend_shipped(backend, plat, mach, env), (plat, backend))
        self.assertEqual(F.shipped_backends("win32", "AMD64", env), ("cuda", "hip", "sycl"))
        self.assertEqual(F.shipped_backends("linux", "x86_64", env), ("cuda", "hip", "sycl"))
        self.assertEqual(F.shipped_backends("darwin", "arm64", env), ("metal",))

    def test_flipping_one_value_turns_a_backend_on(self):
        with mock.patch.dict(F.SHIPPED_BACKENDS["linux-aarch64"], {"hip": True}):
            self.assertTrue(F.backend_shipped("hip", "linux", "aarch64", {}))
            self.assertEqual(F.shipped_backends("linux", "aarch64", {}), ("cuda", "hip"))
        self.assertFalse(F.backend_shipped("hip", "linux", "aarch64", {}))

    def test_an_older_macos_is_not_offered_the_metal_row(self):
        with mock.patch.object(F, "platform_key", return_value="macos-arm64"):
            with mock.patch.object(F, "macos_major", return_value=15):
                self.assertFalse(F.backend_shipped("metal", None, None, {}))
                self.assertIn("macOS 26+ (Metal 4)", F.not_shipped_words("metal"))
            with mock.patch.object(F, "macos_major", return_value=25):
                self.assertFalse(F.backend_shipped("metal", None, None, {}))
            with mock.patch.object(F, "macos_major", return_value=26):
                self.assertTrue(F.backend_shipped("metal", None, None, {}))
            with mock.patch.object(F, "macos_major", return_value=27):
                self.assertTrue(F.backend_shipped("metal", None, None, {}))
        self.assertEqual(F.METAL_MIN_MACOS, 26)

    def test_the_developer_override(self):
        self.assertTrue(F.backend_shipped("hip", "linux", "x86_64", {F.BACKENDS_ENV: "all"}))
        self.assertTrue(F.backend_shipped("hip", "linux", "x86_64", {F.BACKENDS_ENV: "cuda, hip"}))
        self.assertFalse(F.backend_shipped("sycl", "linux", "x86_64", {F.BACKENDS_ENV: "cuda,hip"}))
        self.assertTrue(F.backend_shipped("hip", "linux", "aarch64", {F.BACKENDS_ENV: "cuda, hip"}))

    def test_the_words(self):
        w = F.not_shipped_words("hip", "linux", "aarch64")
        self.assertIn("an AMD card", w)
        self.assertIn("linux-aarch64", w)
        self.assertIn("NVIDIA", w)


class Gate(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {F.SHOW_ENV: "1"})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(F.BACKENDS_ENV, None)

    def args(self, **kw):
        return argparse.Namespace(**{"backend": None, "gguf_dir": None, "models_dir": tempfile.gettempdir() + "/nc-nowhere", **kw})

    @mock.patch.object(F, "platform_key", return_value="linux-x86_64")
    def test_setup_menu_offers_it_only_where_a_backend_ships(self, _platform):
        with mock.patch.object(F, "backend_shipped", side_effect=lambda b, *a, **k: b == "cuda"):
            self.assertTrue(strata_setup.nemochonk_offered(self.args()))
            self.assertTrue(strata_setup.nemochonk_offered(self.args(backend="nvidia")))
            self.assertFalse(strata_setup.nemochonk_offered(self.args(backend="amd")))
            self.assertFalse(strata_setup.nemochonk_offered(self.args(backend="intel")))
        with mock.patch.object(F, "backend_shipped", return_value=False):
            self.assertFalse(strata_setup.nemochonk_offered(self.args()))

    def test_the_installer_stops_plainly_on_a_backend_without_a_package(self):
        gpu = {"index": 0, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"}
        with mock.patch.object(F, "backend_shipped", side_effect=lambda b, *a, **k: b == "cuda"), self.assertRaises(SystemExit):
            strata_setup.install_nemochonk(self.args(yes=True, model=None, context=None, vision=None), F.FAMILY, gpu, True, [], None, [], 8080, 64.0, None)

    def test_the_launcher_says_it_will_not_start(self):
        s = S.LaunchSettings(family="nemochonk", model="Ultra")
        with mock.patch.object(F, "backend_shipped", side_effect=lambda b, *a, **k: b == "cuda"):
            notes = S.check_nemochonk(s, vram_gb=24.0, ram_gb=64.0, vendor="amd", cards=[])
            self.assertTrue(any("no engine for an AMD card" in n.text for n in notes))
            self.assertFalse(any("no engine for" in n.text for n in S.check_nemochonk(s, vram_gb=24.0, ram_gb=64.0, vendor="nvidia", cards=[])))

    @mock.patch.object(F, "platform_key", lambda *a, **kw: "linux-x86_64")
    def test_the_model_table_marks_every_size_not_offered_on_an_unshipped_backend(self):
        from tools import strata_mcp
        engine = strata_mcp.Strata(ROOT, ROOT)
        def sizes(hw):
            fam = next((f for f in engine.model_table(hw) if f["family"] == "nemochonk"), None)
            return {} if fam is None else {s["model"]: s for s in fam["sizes"]}
        nv = {"ram_gb": 64.0, "gpus": [{"vendor": "nvidia", "name": "RTX 4090", "vram_gb": 24.0, "usable": True, "arch": "89"}], "mac": False}
        amd = {"ram_gb": 64.0, "gpus": [{"vendor": "amd", "name": "RX 7900 XTX", "vram_gb": 24.0, "usable": True, "arch": "gfx1100"}], "mac": False}
        a = sizes(nv)
        self.assertTrue(a and all(s.get("offered", True) for s in a.values()))
        self.assertTrue(a["Ultra"]["nemochonk"]["shipped"])
        with mock.patch.object(F, "backend_shipped", side_effect=lambda b, *a, **k: b == "cuda"):     # a backend this release does not ship
            b = sizes(amd)
            self.assertTrue(b and all(s.get("offered") is False and "AMD" in s["offered_note"] for s in b.values()))
            self.assertFalse(b["Ultra"]["nemochonk"]["shipped"])
        with mock.patch.object(F, "backend_shipped", return_value=True):                      # one flip and the AMD rows are offered
            self.assertTrue(all(s.get("offered", True) for s in sizes(amd).values()))


class IntelArc(unittest.TestCase):
    """Intel Arc (the B70) ships on Windows and Linux x86_64 (P11); every other row says the same sentence."""

    def test_family(self):
        self.assertEqual(F.SYCL_LATER_WORDS, "Coming in a later version.")
        for row, backends in F.SHIPPED_BACKENDS.items():
            self.assertEqual(backends["sycl"], row in ("windows-x86_64", "linux-x86_64"), row)
        self.assertTrue(F.backend_shipped("sycl", "win32", "AMD64", {}))
        self.assertTrue(F.backend_shipped("sycl", "linux", "x86_64", {}))
        for plat, mach in (("linux", "aarch64"), ("darwin", "arm64")):
            self.assertFalse(F.backend_shipped("sycl", plat, mach, {}), plat)
            self.assertEqual(F.not_shipped_words("sycl", plat, mach), "Coming in a later version.")
        self.assertIn("AMD", F.not_shipped_words("hip", "linux", "aarch64"))                 # the other backends keep their own wording
        self.assertTrue(F.backend_shipped("sycl", "linux", "aarch64", {F.BACKENDS_ENV: "sycl"}))   # the developer's way in
        self.assertFalse(F.backend_shipped("hip", "linux", "x86_64", {F.BACKENDS_ENV: "sycl"}))

    def test_the_ship_set_rows_exist_with_their_current_values(self):
        self.assertEqual(set(F.SHIPPED_BACKENDS), {"windows-x86_64", "linux-x86_64", "linux-aarch64", "macos-arm64"})
        self.assertEqual({(r, b) for r, bs in F.SHIPPED_BACKENDS.items() for b, on in bs.items() if on}, {("windows-x86_64", "cuda"), ("windows-x86_64", "hip"), ("windows-x86_64", "sycl"), ("linux-x86_64", "cuda"),
                                                                                                      ("linux-x86_64", "hip"), ("linux-x86_64", "sycl"), ("linux-aarch64", "cuda"), ("macos-arm64", "metal")})
        self.assertFalse(hasattr(__import__("strata_control.intel_app", fromlist=["x"]), "NEMOCHONK_SYCL_WINDOWS_SHIPPED"))      # the Intel route switch is gone

    @mock.patch.dict(F.SHIPPED_BACKENDS["linux-x86_64"], {"sycl": False})
    @mock.patch.dict(F.SHIPPED_BACKENDS["windows-x86_64"], {"sycl": False})    # the closed Intel route is what these tests pin; Windows & Linux x86_64 ship it now
    def test_the_intel_route_is_closed_everywhere(self):
        from strata_control import intel_app
        for plat in ("linux", "win32", "darwin"):
            self.assertFalse(intel_app.route_here("nemochonk", plat), plat)
        self.assertFalse(intel_app.can_download("nemochonk", "Ultra", {"nemochonk": True}, "linux"))
        self.assertEqual(intel_app.family_kind({"nemochonk": True}), "nemochonk")
        with mock.patch.dict(os.environ, {F.BACKENDS_ENV: "sycl"}):
            self.assertTrue(intel_app.route_here("nemochonk", "linux"))

    @mock.patch.dict(F.SHIPPED_BACKENDS["linux-x86_64"], {"sycl": False})
    @mock.patch.dict(F.SHIPPED_BACKENDS["windows-x86_64"], {"sycl": False})    # the closed Intel route is what these tests pin; Windows & Linux x86_64 ship it now
    def test_setup_does_not_offer_it_and_refuses_with_the_sentence(self):
        with mock.patch.dict(os.environ, {F.SHOW_ENV: "1"}):
            os.environ.pop(F.BACKENDS_ENV, None)
            self.assertFalse(strata_setup.nemochonk_offered(argparse.Namespace(backend="intel", gguf_dir=None, models_dir=tempfile.gettempdir() + "/nc-nowhere")))
            said = []
            with mock.patch.object(strata_setup, "fail", side_effect=lambda *a, **k: (said.append(a[0]), (_ for _ in ()).throw(SystemExit(1)))[1]),                     mock.patch.object(strata_setup, "nemochonk_backend", return_value="sycl"):
                with self.assertRaises(SystemExit):
                    strata_setup.install_nemochonk(argparse.Namespace(yes=True, backend="sycl", model=None, gguf_dir=None, models_dir=None, vision=None, mtp=None, kv=None, tier=None, context=None, parallel=None),
                                                   F.FAMILY, {"index": 0, "name": "Arc B580", "vram_gb": 12.0}, False, [], None, [], 8080, 32.0, None)
            self.assertEqual(said, ["Coming in a later version."])

    @mock.patch.dict(F.SHIPPED_BACKENDS["linux-x86_64"], {"sycl": False})
    @mock.patch.dict(F.SHIPPED_BACKENDS["windows-x86_64"], {"sycl": False})    # the closed Intel route is what these tests pin; Windows & Linux x86_64 ship it now
    def test_the_launcher_says_it_too(self):
        notes = S.check_nemochonk(S.LaunchSettings(family="nemochonk", model="Compact"), vram_gb=12.0, ram_gb=32.0, vendor="intel", cards=[])
        self.assertTrue(any(n.text == "Coming in a later version." for n in notes))

    @mock.patch.dict(F.SHIPPED_BACKENDS["linux-x86_64"], {"sycl": False})
    @mock.patch.dict(F.SHIPPED_BACKENDS["windows-x86_64"], {"sycl": False})    # the closed Intel route is what these tests pin; Windows & Linux x86_64 ship it now
    def test_the_model_row_is_not_offered_with_the_sentence(self):
        from tools import strata_mcp
        hw = {"ram_gb": 32.0, "gpus": [{"vendor": "intel", "name": "Intel Arc B580", "vram_gb": 12.0, "usable": True, "arch": "xe2"}], "mac": False}
        with mock.patch.dict(os.environ, {F.SHOW_ENV: "1"}):
            os.environ.pop(F.BACKENDS_ENV, None)
            fam = next((f for f in strata_mcp.Strata(ROOT, ROOT).model_table(hw) if f["family"] == "nemochonk"), None)
        self.assertTrue(fam)
        for size in fam["sizes"]:
            self.assertIs(size.get("offered"), False)
            self.assertEqual(size["offered_note"], "Coming in a later version.")
            self.assertEqual(size["nemochonk"]["backend_words"], "Coming in a later version.")
            self.assertFalse(size["nemochonk"]["shipped"])


class FeedRow(unittest.TestCase):
    """The owner rule: a NemoChonk row is offered only where the feed ships a strata-nemochonk engine row for the computer's OS and backend (no row = no offer); no feed loaded = the static switch decides."""

    @staticmethod
    def feed(*rows):
        import types
        return types.SimpleNamespace(shape_engines=tuple(types.SimpleNamespace(shape=s, platform=p, backend=b) for s, p, b in rows))

    def test_family_rule(self):
        here = F.platform_key()
        ok = self.feed(("nemochonk", here, "cuda"))
        other_row = self.feed(("nemochonk", "linux-aarch64" if here != "linux-aarch64" else "windows-x86_64", "cuda"))
        other_shape = self.feed(("ling32", here, "cuda"))
        env = {}
        with mock.patch.object(F, "backend_shipped", side_effect=lambda b, *a, **k: b == "cuda"):
            self.assertIsNone(F.feed_has_engine(None, "cuda"))
            self.assertTrue(F.engine_offered("cuda", None, env=env))                       # no feed loaded: the switch decides
            self.assertTrue(F.engine_offered("cuda", ok, env=env))
            self.assertFalse(F.engine_offered("cuda", other_row, env=env))                 # a feed with no row for this machine
            self.assertFalse(F.engine_offered("cuda", other_shape, env=env))
            self.assertFalse(F.engine_offered("cuda", self.feed(("nemochonk", here, "hip")), env=env))      # the row of another backend does not count
            self.assertEqual(F.not_offered_words("cuda", other_row, env=env), F.NO_FEED_ROW_WORDS)
            self.assertIsNone(F.not_offered_words("cuda", ok, env=env))
            self.assertFalse(F.engine_offered("hip", ok, env=env))                          # the static switch says no first
            self.assertIn("AMD", F.not_offered_words("hip", ok, env=env))
        self.assertTrue(F.engine_offered("cuda", other_row, env={F.BACKENDS_ENV: "cuda"}))      # the developer's override lifts the feed check too

    def test_the_model_rows_the_setup_menu_and_the_download(self):
        from tools import strata_mcp
        here = F.platform_key()
        hw = {"ram_gb": 64.0, "gpus": [{"vendor": "nvidia", "name": "RTX 4090", "vram_gb": 24.0, "usable": True, "arch": "89"}], "mac": False}
        no_row = self.feed(("nemochonk", "linux-aarch64" if here != "linux-aarch64" else "windows-x86_64", "cuda"))
        has_row = self.feed(("nemochonk", here, "cuda"))

        def table(feed):
            from strata_control import feed_models
            with mock.patch.dict(os.environ, {F.SHOW_ENV: "1"}), mock.patch.object(feed_models, "cached_feed", return_value=feed):
                os.environ.pop(F.BACKENDS_ENV, None)
                fam = next((f for f in strata_mcp.Strata(ROOT, ROOT).model_table(hw) if f["family"] == "nemochonk"), None)
                menu = strata_setup.nemochonk_offered(argparse.Namespace(backend=None, gguf_dir=None, models_dir=tempfile.gettempdir() + "/nc-nowhere"))
            return fam, menu

        if not F.backend_shipped("cuda"):
            self.skipTest("this platform row does not ship cuda")
        fam, menu = table(None)                                    # no feed: the switch decides
        self.assertTrue(menu and all(s.get("offered", True) for s in fam["sizes"]))
        fam, menu = table(has_row)
        self.assertTrue(menu and all(s.get("offered", True) for s in fam["sizes"]))
        fam, menu = table(no_row)                                  # a feed without a nemochonk row for this machine: nothing offered
        self.assertFalse(menu)
        for s in fam["sizes"]:
            self.assertIs(s.get("offered"), False)
            self.assertEqual(s["offered_note"], F.NO_FEED_ROW_WORDS)
            self.assertFalse(s["nemochonk"]["shipped"])


if __name__ == "__main__":
    unittest.main()
