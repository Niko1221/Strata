"""0.2.34 (LITE-OUT, owner 2026-12-16): the q4_lite shape packages drop ONLY the program `strata-q4-lite`.  Every Qwen4-35B-A3B case runs on the `strata` of the q4_lite GEOMETRY (the
Flash-Next-geometry strata-engine cannot load the Qwen4 pack: "expert geometry is not whole blocks", KQP-TAKE 3090 run), so every backend's build of a q4_lite package must still build `strata` at
-DSTRATA_GEOMETRY=q4_lite, check that `strata --geometry` names q4_lite, and package it: CUDA (Linux x86, Windows, aarch64 / Spark), HIP (Linux), SYCL (Linux, Windows) and Metal.  (The Windows HIP
q4_lite package is made by the release kit with terminal/tools/hip/package_windows.py over the same engine build; it is not a script of this folder.)

    python -m pytest tools/test_q4_lite_packages_keep_strata.py
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
PACK = REPO / "tools" / "packaging"
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(REPO / "terminal"))

import package_engine  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

#: the shell build scripts that make a q4_lite package through tools/packaging/shape_build.sh, and the staged `strata` each one checks with shape_check
SHELL = {"tools/packaging/build_cuda_linux.sh": '"$stage/strata"', "tools/packaging/build_cuda_linux_aarch64.sh": '"$stage/engine/strata"',
         "tools/packaging/build_hip_linux.sh": '"$STAGE/strata"', "tools/packaging/build_sycl_linux.sh": '"$stage/strata"'}
NO_HOST = re.compile(r"--target[\s\"',]+strata-q4-lite|engine/src/q4lite|cp [^\n]*strata-q4-lite|--include[\"', ]+strata-q4-lite")


class TheBuildsKeepTheQ4LiteGeometryStrata(unittest.TestCase):
    def test_shape_build_configures_the_geometry_and_checks_it(self):
        text = (PACK / "shape_build.sh").read_text(encoding="utf-8")
        self.assertIn('shape_cmake="-DSTRATA_GEOMETRY=$SHAPE"', text)
        self.assertIn('named=$("$@" --geometry 2>/dev/null | head -n 1)', text)
        self.assertIn('[ "$named" = "$SHAPE" ]', text)
        self.assertIn('shape_pkg="--shape $SHAPE"', text)
        self.assertTrue((REPO / "engine" / "include" / "strata" / "core" / "geometries" / "q4_lite.hpp").is_file())

    def test_every_shell_build_builds_strata_at_the_shape_checks_it_and_never_the_host(self):
        for rel, staged in SHELL.items():
            text = (REPO / rel).read_text(encoding="utf-8")
            self.assertIn("shape_setup", text, rel)
            if rel != "tools/packaging/build_cuda_linux_aarch64.sh":                        # (aarch64 builds through engine/spark/build_engine.sh, checked below)
                self.assertIn("$shape_cmake", text, rel)                                   # the engine configure gets -DSTRATA_GEOMETRY=q4_lite
            self.assertRegex(text, r"shape_check[^\n]*" + re.escape(staged), rel)          # `strata --geometry` must say q4_lite before it is packaged
            self.assertIn("$shape_pkg", text, rel)                                          # package_engine.py --shape q4_lite (and --min-runtime)
            self.assertIsNone(NO_HOST.search(text), rel)
        spark = (REPO / "engine" / "spark" / "build_engine.sh").read_text(encoding="utf-8")
        self.assertIn("$shape_cmake", spark)
        self.assertIsNone(NO_HOST.search(spark))

    def test_the_windows_and_mac_builds_do_the_same(self):
        for rel in ("tools/packaging/build_cuda_windows.py", "tools/packaging/build_sycl_windows.py"):
            text = (REPO / rel).read_text(encoding="utf-8")
            self.assertIn('"-DSTRATA_GEOMETRY=" + shape', text, rel)
            self.assertIn('--geometry', text, rel)
            self.assertIn('"--shape"', text, rel)
            self.assertIsNone(NO_HOST.search(text), rel)
        mac = (PACK / "mac" / "build_engine.sh").read_text(encoding="utf-8")
        self.assertIn('GEOM_CMAKE="-DSTRATA_GEOMETRY=$SHAPE"', mac)
        self.assertIn('[ "$named" = "$SHAPE" ]', mac)
        self.assertIsNone(NO_HOST.search(mac))


class ThePackageHoldsStrata(unittest.TestCase):
    def build(self, backend, target, win=False, include=()):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(package_engine, "_build_machine_runpaths", return_value=[]):
            src, out = Path(td) / "src", Path(td) / "out"
            src.mkdir()
            exe = "strata.exe" if win else "strata"
            (src / exe).write_bytes(b"MZ fake" if win else b"\x7fELF fake")
            (src / ("strata-q4-lite.exe" if win else "strata-q4-lite")).write_bytes(b"MZ fake 2" if win else b"\x7fELF fake 2")      # a stale host in the stage is never picked up
            archs = {"cuda": ("sm_86",), "sycl": ("spir64",), "metal": ("apple-gpu",)}[backend]
            folder = package_engine.build(src, backend, "0.1.84", target, out, archs=archs, shape="q4_lite", include=list(include), variant="cuda13" if backend == "cuda" else "")
            return json.loads((folder / "engine-component.json").read_text(encoding="utf-8")), exe

    def test_a_q4_lite_package_holds_strata_and_not_the_host(self):
        for backend, target, win in (("cuda", "linux-x86_64", False), ("cuda", "windows-x86_64", True), ("cuda", "linux-aarch64", False), ("sycl", "linux-x86_64", False),
                                     ("sycl", "windows-x86_64", True)):
            with self.subTest(backend=backend, target=target):
                m, exe = self.build(backend, target, win)
                paths = [f["path"] for f in m["files"]]
                self.assertIn(exe, paths)
                self.assertNotIn("strata-q4-lite" + (".exe" if win else ""), paths)
                self.assertEqual(m["shape"], "q4_lite")
                self.assertEqual(m["id"], F.COMPONENT)                                  # the component keeps its id (strata-q4-lite): installs, updates and run configs are unchanged
                self.assertIn(F.ENGINE_CAPABILITY_FLAGS["strata_on_main"], m.get("features") or [])
                with self.assertRaises(SystemExit):                                        # asked for by name: refused
                    self.build(backend, target, win, include=["strata-q4-lite*"])

    def test_the_control_runs_every_tier_on_that_program(self):
        for backend in ("cuda", "hip", "sycl", "metal"):
            self.assertEqual(F.PACKAGE_PROGRAMS[backend], (F.GGUF_PROGRAM,), backend)
            for build in F.BUILDS:
                self.assertEqual(F.program_for(build, backend, env={}), F.GGUF_PROGRAM, (backend, build))
        self.assertEqual(F.GGUF_PROGRAM, "strata")
        self.assertEqual(F.SHAPE, package_engine.Q4_LITE_SHAPE)


if __name__ == "__main__":
    unittest.main()
