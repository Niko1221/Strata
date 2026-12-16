"""Qwen4-35B-A3B offers a build only where its engine program exists.  ONE ENGINE (owner decision 2026-12-14, release 0.2.32): the cuda, sycl and metal packages hold `strata` alone and every .strata tier runs on it; only
the hip package holds `strata-q4-lite`.  The lists show the tiers wherever the package holds the program they run on (the PACKAGE_PROGRAMS table, which this test pins to the packaging scripts and to package_engine.py's
Q4LITE_PACKAGE_BACKENDS), and open on UD-Q4_K_XL on Intel Arc, Compact elsewhere.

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
OFFERED_GGUF = tuple(g for g in F.GGUF_BUILDS if g not in F.ATOMIC_BUILDS and (g not in F.KQ_BUILDS or F.KQ_PUBLIC))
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

    def test_atomic_builds_use_the_shared_word_tables_on_cuda_only(self):
        self.assertEqual(len(F.ATOMIC_BUILDS), 8)
        for build in F.ATOMIC_BUILDS:
            self.assertEqual(F.gguf_source(build)[0], "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF")
            self.assertEqual(F.gguf_source(build, "shard2"), (F.GGUF_REPO, F.GGUF_REVISION))
            self.assertEqual(F.gguf_files(build)["shard2"], F.GGUF_PLE_SHARDS[F.gguf_ple_kind(build)][:3])
            with mock.patch.dict("os.environ", {"STRATA_APP_VERSION": "0.2.32"}):
                self.assertNotIn(build, F.offered_builds("cuda"))
            with mock.patch.dict("os.environ", {"STRATA_APP_VERSION": F.APP_FEATURE_MIN["atomic"]}):
                for backend in BACKENDS:
                    self.assertEqual(build in F.offered_builds(backend), backend == "cuda")

    def test_every_offered_build_has_a_program_the_package_of_its_backend_holds(self):
        for backend in BACKENDS:
            offered = F.offered_builds(backend)
            self.assertTrue(offered, backend)
            for build in offered:
                self.assertIn(F.program_for(build, backend), F.PACKAGE_PROGRAMS[backend], (backend, build))

    def test_intel_arc_offers_the_gguf_builds_first_then_the_tiers_and_opens_on_ud_q4_k_xl(self):
        # Owner decision 2026-12-14 (one engine): the tiers run on `strata` on Intel Arc too, so the lists carry them (after the UD builds, which stay the recommendation); no SYCL strata-q4-lite decides it any more.
        UD = tuple(g for g in OFFERED_GGUF if g not in F.GSQ_BUILDS)
        with mock.patch.object(F, "installed_engine_version", lambda components=None: None):
            self.assertEqual(F.offered_builds("sycl"), OFFERED_GGUF + tuple(F.BUILDS))
            self.assertEqual(F.default_build_for("sycl"), "UD-Q4_K_XL")
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74"):          # the released engines
            self.assertEqual(F.offered_builds("sycl"), UD + tuple(F.BUILDS))
            for backend in ("cuda", "hip"):
                self.assertEqual(F.offered_builds(backend), tuple(F.BUILDS) + UD + (F.ATOMIC_BUILDS if backend == "cuda" else ()), backend)
            self.assertEqual(F.offered_builds("metal"), tuple(F.BUILDS) + tuple(g for g in UD if g not in F.METAL_NEW_ENGINE_QUANTS))   # a Mac without the 0.1.74.1 package: no UD-Q5/Q6/Q8_K_XL
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74.1"):
            self.assertEqual(F.offered_builds("metal"), tuple(F.BUILDS) + UD)
        for backend in ("cuda", "hip", "metal"):
            self.assertEqual(F.default_build_for(backend), "Compact", backend)

    def test_the_tiers_run_on_strata_wherever_the_package_has_no_q4_lite_and_follow_the_package_on_amd(self):
        # one engine (owner 2026-12-14): cuda / sycl / metal list the tiers because `strata` is in every package; only hip lists them for the program strata-q4-lite
        with mock.patch.object(F, "installed_engine_version", lambda components=None: None), \
                mock.patch.dict(F.PACKAGE_PROGRAMS, {"hip": (F.GGUF_PROGRAM,)}):          # an AMD package without strata-q4-lite: no tier is offered (the old rule, kept where q4-lite still exists)
            self.assertEqual(tuple(b for b in F.offered_builds("hip") if b in F.BUILDS), ())
            self.assertEqual(tuple(b for b in F.offered_builds("cuda") if b in F.BUILDS), tuple(F.BUILDS))
        with mock.patch.object(F, "engine_has_program", return_value=True), mock.patch.object(F, "installed_engine_version", lambda components=None: None):   # an installed engine that holds it: AMD lists the tiers; a cuda / sycl / metal engine folder that still holds an old strata-q4-lite changes nothing
            self.assertEqual(F.offered_builds("hip"), tuple(F.BUILDS) + tuple(g for g in OFFERED_GGUF if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL")))
            self.assertFalse(F.package_has_program(F.STRATA_PROGRAM, "sycl"))
            self.assertFalse(F.package_has_program(F.STRATA_PROGRAM, "cuda"))
        with mock.patch.object(F, "engine_has_program", return_value=False), mock.patch.object(F, "installed_engine_version", lambda components=None: None):  # an old engine without it on hip keeps the tiers listed (the page says it needs a newer engine)
            self.assertEqual(F.offered_builds("hip"), tuple(F.BUILDS) + tuple(g for g in OFFERED_GGUF if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL")))
            self.assertEqual(F.offered_builds("cuda"), tuple(F.BUILDS) + tuple(g for g in OFFERED_GGUF + F.ATOMIC_BUILDS if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL")))

    def test_the_table_is_what_the_packaging_scripts_build(self):
        # THE packaging switch of the one-engine decision (owner 2026-12-14): package_engine.Q4LITE_PACKAGE_BACKENDS, the Control's Q4LITE_BACKENDS and PACKAGE_PROGRAMS name the same backends (hip), and a script of another backend
        # builds the host only behind its lab switch (the package step then refuses it).
        sys.path.insert(0, str(REPO / "tools" / "packaging"))
        import package_engine as PE  # noqa: E402
        with_host = tuple(b for b in BACKENDS if F.STRATA_PROGRAM in F.PACKAGE_PROGRAMS[b])
        self.assertEqual(with_host, ("hip",))
        self.assertEqual(tuple(PE.Q4LITE_PACKAGE_BACKENDS), with_host)
        self.assertEqual(tuple(F.Q4LITE_BACKENDS), with_host)
        self.assertEqual(PE.Q4LITE_PROGRAM, F.STRATA_PROGRAM)
        for backend, names in SCRIPTS.items():
            for n in names:
                text = (REPO / "tools" / "packaging" / n).read_text(encoding="utf-8")
                if backend in with_host:
                    self.assertTrue(BUILDS_HOST.search(text), f"{n}: the AMD package builds strata-q4-lite")
                    self.assertNotIn("Q4LITE_IN_CUDA_PACKAGE", text)
                elif BUILDS_HOST.search(text):
                    self.assertIn("Q4LITE_IN_CUDA_PACKAGE", text, f"{n}: a {backend} script may build strata-q4-lite only behind the lab switch")
        for retired in ("build_sycl_port_linux.sh", "build_sycl_port_windows.py"):
            self.assertIn("retired", (REPO / "tools" / "packaging" / retired).read_text(encoding="utf-8"), retired)
        self.assertEqual(F.PACKAGE_PROGRAMS["metal"], (F.GGUF_PROGRAM,))                                  # a Mac runs the tiers on `strata` (converted at install)
        self.assertEqual(F.PACKAGE_PROGRAMS["cuda"], (F.GGUF_PROGRAM,))
        self.assertEqual(F.PACKAGE_PROGRAMS["sycl"], (F.GGUF_PROGRAM,))

    def test_the_catalog_rows_follow_the_backend_of_the_pc(self):
        profiles = {"nvidia": hw("nvidia", "RTX 4090", 24.0), "amd": hw("amd", "RX 7900 XTX", 24.0), "mac": hw("apple", "Apple M4 Max", ram=64.0, mac=True), "intel": hw("intel", "Arc B580", 12.0)}
        for name, h in profiles.items():
            with self.subTest(pc=name), tempfile.TemporaryDirectory() as d, mock.patch.object(F, "installed_engine_version", lambda components=None: None):
                s = M.Strata(Path(d), HERE.parent)
                with mock.patch.object(s, "hardware", return_value=h), mock.patch.object(s, "disk_free", return_value=500.0):
                    rows = [f for f in s.model_table(h) if f["family"] == F.FAMILY]
                models = [size["model"] for f in rows for size in f["sizes"]]
                if name == "intel":
                    self.assertEqual(models, list(OFFERED_GGUF) + list(F.BUILDS), "the GGUF builds, UD-Q4_K_XL first, then the tiers (they run on `strata` here too: one engine, owner 2026-12-14)")
                elif rows:
                    want = list(F.BUILDS) + [g for g in OFFERED_GGUF + (F.ATOMIC_BUILDS if name == "nvidia" else ()) if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL") and (name != "mac" or g not in F.GSQ_BUILDS or g in F.KQ_BUILDS)]          # (a Mac lists none of ISTA-DASLab's GSQ-RCO builds but the kquants: the 0.1.81 Metal engine reads them)
                    self.assertEqual(models, want, name)

    def test_the_0_2_28_app_gets_no_gsq_rco_rows_and_the_next_app_does(self):
        """Control 0.1.76 under the 0.2.28 app (STRATA_APP_VERSION from the desktop shell): GSQ-RCO is Terminal-only until app 0.2.29 (owner 12-07)."""
        h = hw("nvidia", "RTX 4090", 24.0)
        for app, gsq, q4km, kq in (("0.2.28", False, False, False), ("garbage", False, False, False), ("0.2.29", True, False, False), ("0.2.30", True, False, False), ("0.2.31", True, True, False), (None, True, True, True)):          # q4km: UD-Q4_K_M is in the app's tables from 0.2.31; kq: the kquants from app 0.2.32
            with self.subTest(app=app), tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {} if app is None else {"STRATA_APP_VERSION": app}), \
                    mock.patch.object(F, "installed_engine_version", lambda components=None: None):
                s = M.Strata(Path(d), HERE.parent)
                with mock.patch.object(s, "hardware", return_value=h), mock.patch.object(s, "disk_free", return_value=500.0):
                    rows = [f for f in s.model_table(h) if f["family"] == F.FAMILY]
                models = [size["model"] for f in rows for size in f["sizes"]]
                self.assertTrue(models, app)
                self.assertEqual(models, list(F.BUILDS) + [g for g in OFFERED_GGUF + (F.ATOMIC_BUILDS if app is None else ()) if g not in ("GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-Q2_K_XL") and (gsq or g not in F.GSQ_BUILDS) and (q4km or g not in ("UD-Q4_K_M", *F.ABL_BUILDS, *F.UKIS_BUILDS)) and (kq or g not in F.KQ_BUILDS)], app)


if __name__ == "__main__":
    unittest.main()
