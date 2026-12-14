"""Qwen4-35B-A3B offers a build only where its engine program exists (0.2.27 Control fix, L32-SYCL's finding): on Intel Arc (SYCL) the packages hold only `strata`, the engine of the UD GGUF builds, and no SYCL strata-q4-lite has
shipped, so the Compact / Balanced / Ultra tiers (which run on strata-q4-lite) cannot run there.  The lists show only what runs and open on UD-Q4_K_XL; the tiers appear by themselves once the package for that backend holds
strata-q4-lite (the PACKAGE_PROGRAMS table, which this test pins to the packaging scripts, or an installed engine that holds it).

    python -m pytest tools/test_qwen4_offered_builds.py
"""
from __future__ import annotations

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
import strata_mcp as M  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

REPO = HERE.parents[1]
BACKENDS = ("cuda", "hip", "metal", "sycl")
#: the GGUF builds that can be offered: ISTA-DASLab's kquants (KQ_BUILDS) are never offered while their repo is not public (qwen4_family.KQ_PUBLIC; test_qwen4_kquants.py covers them)
OFFERED_GGUF = tuple(g for g in F.GGUF_BUILDS if g not in F.KQ_BUILDS or F.KQ_PUBLIC)
# the packaging scripts that make each backend's package of the shape component: a script builds the standalone host when it names the strata-q4-lite target or its project
BUILDS_HOST = re.compile(r"(--target[\s\",']+strata-q4-lite|q4lite_bin|-S\s+engine/src/q4lite|\"-S\",\s*str\([^)]*q4lite)")
SCRIPTS = {"cuda": ("build_cuda_linux.sh", "build_cuda_windows.py", "build_cuda_linux_aarch64.sh"), "hip": ("build_hip_linux.sh",), "sycl": ("build_sycl_linux.sh", "build_sycl_windows.py")}


def hw(vendor, name, vram=16.0, ram=64.0, mac=False):
    out = {"ram_gb": ram, "disk_free_gb": 5000.0, "os": "Darwin" if mac else "Linux", "cpu": {"avx2": True, "name": "x"},
           "gpus": [{"index": 0, "name": name, "vendor": vendor, "vram_gb": 0.0 if mac else vram, "usable": True, "arch": "gfx1100" if vendor == "amd" else "86"}]}
    if mac:
        out["mac"] = {"chip": name, "macos": "27.2", "unified_gb": ram}
        out["gpus"][0]["unified_gb"] = ram
    return out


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


class OfferedBuilds(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(F, "engine_has_program", return_value=None)           # no engine installed on this computer: the packages' tables decide
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_every_offered_build_has_a_program_the_package_of_its_backend_holds(self):
        for backend in BACKENDS:
            offered = F.offered_builds(backend)
            self.assertTrue(offered, backend)
            for build in offered:
                self.assertIn(F.program_for(build, backend), F.PACKAGE_PROGRAMS[backend], (backend, build))

    def test_intel_arc_offers_only_the_gguf_builds_and_opens_on_ud_q4_k_xl(self):
        UD = tuple(g for g in OFFERED_GGUF if g not in F.GSQ_BUILDS)
        with mock.patch.object(F, "installed_engine_version", lambda components=None: None):
            self.assertEqual(F.offered_builds("sycl"), OFFERED_GGUF)
            self.assertEqual(F.default_build_for("sycl"), "UD-Q4_K_XL")
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74"):          # the released engines
            self.assertEqual(F.offered_builds("sycl"), UD)
            for backend in ("cuda", "hip"):
                self.assertEqual(F.offered_builds(backend), tuple(F.BUILDS) + UD, backend)
            self.assertEqual(F.offered_builds("metal"), tuple(F.BUILDS) + tuple(g for g in UD if g not in F.METAL_NEW_ENGINE_QUANTS))   # a Mac without the 0.1.74.1 package: no UD-Q5/Q6/Q8_K_XL
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74.1"):
            self.assertEqual(F.offered_builds("metal"), tuple(F.BUILDS) + UD)
        for backend in ("cuda", "hip", "metal"):
            self.assertEqual(F.default_build_for(backend), "Compact", backend)

    def test_the_tiers_appear_by_themselves_once_the_package_or_the_installed_engine_holds_the_program(self):
        with mock.patch.object(F, "installed_engine_version", lambda components=None: None), \
                mock.patch.dict(F.PACKAGE_PROGRAMS, {"sycl": (F.GGUF_PROGRAM, F.STRATA_PROGRAM)}):          # a SYCL strata-q4-lite ships: the table says so; on Intel the GGUF builds stay first and UD-Q4_K_XL recommended
            self.assertEqual(F.offered_builds("sycl"), OFFERED_GGUF + tuple(F.BUILDS))
            self.assertEqual(F.default_build_for("sycl"), "UD-Q4_K_XL")
        with mock.patch.object(F, "engine_has_program", return_value=True), mock.patch.object(F, "installed_engine_version", lambda components=None: None):   # an installed engine that holds it: on cuda / hip as before; on Intel only with the capability flag
            self.assertEqual(F.offered_builds("hip"), tuple(F.BUILDS) + tuple(g for g in OFFERED_GGUF if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL")))
            self.assertEqual(F.offered_builds("sycl"), OFFERED_GGUF)
        with mock.patch.object(F, "engine_has_program", return_value=False), mock.patch.object(F, "installed_engine_version", lambda components=None: None):  # an old engine without it on cuda keeps the tiers listed (the page says it needs a newer engine)
            self.assertEqual(F.offered_builds("cuda"), tuple(F.BUILDS) + tuple(g for g in OFFERED_GGUF if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL")))

    def test_the_table_is_what_the_packaging_scripts_build(self):
        for backend, names in SCRIPTS.items():
            builds_host = any(BUILDS_HOST.search((REPO / "tools" / "packaging" / n).read_text(encoding="utf-8")) for n in names)
            self.assertEqual(F.STRATA_PROGRAM in F.PACKAGE_PROGRAMS[backend], builds_host, f"{backend}: PACKAGE_PROGRAMS and {names} disagree")
        self.assertEqual(F.PACKAGE_PROGRAMS["metal"], (F.GGUF_PROGRAM,))                                  # a Mac runs the tiers on `strata` (converted at install)

    def test_the_catalog_rows_follow_the_backend_of_the_pc(self):
        profiles = {"nvidia": hw("nvidia", "RTX 4090", 24.0), "amd": hw("amd", "RX 7900 XTX", 24.0), "mac": hw("apple", "Apple M4 Max", ram=64.0, mac=True), "intel": hw("intel", "Arc B580", 12.0)}
        for name, h in profiles.items():
            with self.subTest(pc=name), tempfile.TemporaryDirectory() as d, mock.patch.object(F, "installed_engine_version", lambda components=None: None):
                s = M.Strata(Path(d), HERE.parent)
                with mock.patch.object(s, "hardware", return_value=h), mock.patch.object(s, "disk_free", return_value=500.0):
                    rows = [f for f in s.model_table(h) if f["family"] == F.FAMILY]
                models = [size["model"] for f in rows for size in f["sizes"]]
                if name == "intel":
                    self.assertEqual(models, list(OFFERED_GGUF), "only what runs without a tier-declaring port: the GGUF builds, UD-Q4_K_XL first")
                elif rows:
                    want = list(F.BUILDS) + [g for g in OFFERED_GGUF if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL") and (name != "mac" or g not in F.GSQ_BUILDS)]          # (a Mac never lists ISTA-DASLab's GSQ-RCO builds)
                    self.assertEqual(models, want, name)

    def test_the_0_2_28_app_gets_no_gsq_rco_rows_and_the_next_app_does(self):
        """Control 0.1.76 under the 0.2.28 app (STRATA_APP_VERSION from the desktop shell): GSQ-RCO is Terminal-only until app 0.2.29 (owner 12-07)."""
        h = hw("nvidia", "RTX 4090", 24.0)
        for app, gsq, q4km in (("0.2.28", False, False), ("garbage", False, False), ("0.2.29", True, False), ("0.2.30", True, False), ("0.2.31", True, True), (None, True, True)):          # q4km: UD-Q4_K_M is in the app's tables from 0.2.31
            with self.subTest(app=app), tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {} if app is None else {"STRATA_APP_VERSION": app}), \
                    mock.patch.object(F, "installed_engine_version", lambda components=None: None):
                s = M.Strata(Path(d), HERE.parent)
                with mock.patch.object(s, "hardware", return_value=h), mock.patch.object(s, "disk_free", return_value=500.0):
                    rows = [f for f in s.model_table(h) if f["family"] == F.FAMILY]
                models = [size["model"] for f in rows for size in f["sizes"]]
                self.assertTrue(models, app)
                self.assertEqual(models, list(F.BUILDS) + [g for g in OFFERED_GGUF if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL") and (gsq or g not in F.GSQ_BUILDS) and (q4km or g not in ("UD-Q4_K_M", *F.ABL_BUILDS, *F.UKIS_BUILDS))], app)


if __name__ == "__main__":
    unittest.main()
