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
    def test_the_first_value_is_cuda_on_windows_and_linux_x86_only(self):
        self.assertEqual(set(F.SHIPPED_BACKENDS), {"windows-x86_64", "linux-x86_64", "linux-aarch64", "macos-arm64"})
        shipped = {(row, b) for row, bs in F.SHIPPED_BACKENDS.items() for b, on in bs.items() if on}
        self.assertEqual(shipped, {("windows-x86_64", "cuda"), ("linux-x86_64", "cuda")})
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
        for plat, mach, backend in (("win32", "AMD64", "hip"), ("win32", "AMD64", "sycl"), ("linux", "x86_64", "hip"), ("linux", "x86_64", "sycl"), ("linux", "aarch64", "cuda"),
                                    ("darwin", "arm64", "metal")):
            self.assertFalse(F.backend_shipped(backend, plat, mach, env), (plat, backend))
        self.assertEqual(F.shipped_backends("win32", "AMD64", env), ("cuda",))
        self.assertEqual(F.shipped_backends("darwin", "arm64", env), ())

    def test_flipping_one_value_turns_a_backend_on(self):
        with mock.patch.dict(F.SHIPPED_BACKENDS["macos-arm64"], {"metal": True}):
            self.assertTrue(F.backend_shipped("metal", "darwin", "arm64", {}))
            self.assertEqual(F.shipped_backends("darwin", "arm64", {}), ("metal",))
        self.assertFalse(F.backend_shipped("metal", "darwin", "arm64", {}))

    def test_the_developer_override(self):
        self.assertTrue(F.backend_shipped("hip", "linux", "x86_64", {F.BACKENDS_ENV: "all"}))
        self.assertTrue(F.backend_shipped("hip", "linux", "x86_64", {F.BACKENDS_ENV: "cuda, hip"}))
        self.assertFalse(F.backend_shipped("sycl", "linux", "x86_64", {F.BACKENDS_ENV: "cuda,hip"}))

    def test_the_words(self):
        w = F.not_shipped_words("hip", "win32", "AMD64")
        self.assertIn("an AMD card", w)
        self.assertIn("windows-x86_64", w)
        self.assertIn("NVIDIA", w)


class Gate(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {F.SHOW_ENV: "1"})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(F.BACKENDS_ENV, None)

    def args(self, **kw):
        return argparse.Namespace(**{"backend": None, "gguf_dir": None, "models_dir": tempfile.gettempdir() + "/nc-nowhere", **kw})

    def test_setup_menu_offers_it_only_where_a_backend_ships(self):
        with mock.patch.object(F, "shipped_backends", return_value=("cuda",)):
            self.assertTrue(strata_setup.nemochonk_offered(self.args()))
            self.assertTrue(strata_setup.nemochonk_offered(self.args(backend="nvidia")))
            self.assertFalse(strata_setup.nemochonk_offered(self.args(backend="amd")))
            self.assertFalse(strata_setup.nemochonk_offered(self.args(backend="intel")))
        with mock.patch.object(F, "shipped_backends", return_value=()):
            self.assertFalse(strata_setup.nemochonk_offered(self.args()))

    def test_the_installer_stops_plainly_on_a_backend_without_a_package(self):
        gpu = {"index": 0, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"}
        with self.assertRaises(SystemExit):
            strata_setup.install_nemochonk(self.args(yes=True, model=None, context=None, vision=None), F.FAMILY, gpu, True, [], None, [], 8080, 64.0, None)

    def test_the_launcher_says_it_will_not_start(self):
        s = S.LaunchSettings(family="nemochonk", model="Ultra")
        notes = S.check_nemochonk(s, vram_gb=24.0, ram_gb=64.0, vendor="amd", cards=[])
        self.assertTrue(any("no engine for an AMD card" in n.text for n in notes))
        self.assertFalse(any("no engine for" in n.text for n in S.check_nemochonk(s, vram_gb=24.0, ram_gb=64.0, vendor="nvidia", cards=[])))

    def test_the_model_table_marks_every_size_not_offered_on_an_unshipped_backend(self):
        from tools import strata_mcp
        engine = strata_mcp.Strata(ROOT, ROOT)
        def sizes(hw):
            fam = next((f for f in engine.model_table(hw) if f["family"] == "nemochonk"), None)
            return {} if fam is None else {s["model"]: s for s in fam["sizes"]}
        nv = {"ram_gb": 64.0, "gpus": [{"vendor": "nvidia", "name": "RTX 4090", "vram_gb": 24.0, "usable": True, "arch": "89"}], "mac": False}
        amd = {"ram_gb": 64.0, "gpus": [{"vendor": "amd", "name": "RX 7900 XTX", "vram_gb": 24.0, "usable": True, "arch": "gfx1100"}], "mac": False}
        a, b = sizes(nv), sizes(amd)
        self.assertTrue(a and all(s.get("offered", True) for s in a.values()))
        self.assertTrue(a["Ultra"]["nemochonk"]["shipped"])
        self.assertTrue(b and all(s.get("offered") is False and "AMD" in s["offered_note"] for s in b.values()))
        self.assertFalse(b["Ultra"]["nemochonk"]["shipped"])
        with mock.patch.object(F, "backend_shipped", return_value=True):                      # one flip and the AMD rows are offered
            self.assertTrue(all(s.get("offered", True) for s in sizes(amd).values()))


if __name__ == "__main__":
    unittest.main()
