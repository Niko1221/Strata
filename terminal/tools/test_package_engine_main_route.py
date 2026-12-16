"""The q4_lite shape packages of cuda / hip / sycl declare `strata_on_main` in their manifest, the SYCL `port` variant too (REL-0230).

The Control's default route rule (qwen4_family.main_route_default) sends a .strata tier that does not fit the card to the main `strata` on CUDA and SYCL, but only when
the installed engine declares the word.  Before 0.2.30 package_engine.py left the SYCL port packages out, so the rule never fired on Intel Arc.  The SYCL packagers add their own
word `strata_tiers` and must keep `strata_on_main` when they do.

    python -m unittest terminal.tools.test_package_engine_main_route -v

Nothing is built here: package_engine.capability_words is the one place the words come from; the two port packagers are read as text.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # terminal/
PACK = ROOT.parent / "tools" / "packaging"
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(ROOT))
import package_engine  # noqa: E402


class CapabilityWords(unittest.TestCase):
    def test_q4_lite_packages_of_cuda_hip_sycl_declare_the_main_route(self):
        for backend in ("hip", "sycl"):
            with self.subTest(backend=backend):
                self.assertEqual(package_engine.capability_words("q4_lite", backend), ["strata_on_main"])
        # CUDA's main route has the page-locked tier: the word that lets the Control move an installed v2 file to it
        self.assertEqual(package_engine.capability_words("q4_lite", "cuda"), ["strata_on_main", "strata_q4s_tier", "strata_spec_long_ctx"])   # + --spec-long-ctx (the main route's MTP depth by context)
        self.assertEqual(package_engine.capability_words("", "cuda"), [])

    def test_the_sycl_port_variant_is_not_left_out(self):
        # the packagers pass no features of their own to package_engine; the variant is not an input of the rule any more
        self.assertIn("strata_on_main", package_engine.capability_words("q4_lite", "sycl", []))
        self.assertIn("strata_on_main", package_engine.capability_words("q4_lite", "sycl", ["strata_tiers"]))

    def test_other_shapes_and_backends_declare_nothing(self):
        self.assertEqual(package_engine.capability_words("", "cuda"), [])               # the strata-engine (Flash-Next) package
        self.assertEqual(package_engine.capability_words("inkling2", "cuda"), [])
        self.assertEqual(package_engine.capability_words("hy4", "sycl"), [])
        self.assertEqual(package_engine.capability_words("q4_lite", "metal"), [])       # the Mac q4-lite engine stays on its own route
        self.assertEqual(package_engine.capability_words("q4_lite", "cpu"), [])

    def test_given_words_are_kept_sorted_and_not_doubled(self):
        self.assertEqual(package_engine.capability_words("q4_lite", "sycl", ["strata_tiers", "strata_on_main"]), ["strata_on_main", "strata_tiers"])
        self.assertEqual(package_engine.capability_words("", "sycl", ["b", "a"]), ["a", "b"])

    def test_the_control_reads_the_word_the_packager_writes(self):
        from strata_control import qwen4_family
        self.assertEqual(qwen4_family.ENGINE_CAPABILITY_FLAGS["strata_on_main"], package_engine.MAIN_ROUTE_FEATURE)


class PortPackagersKeepTheWord(unittest.TestCase):
    def test_windows_packager_adds_strata_tiers_to_the_words_it_finds(self):
        text = (PACK / "build_sycl_port_windows.py").read_text(encoding="utf-8")
        self.assertRegex(text, r'data\["features"\] = sorted\(set\(data\.get\("features"\) or \[\]\) \| \{FEATURE\}\)')
        self.assertNotRegex(text, r'data\["features"\] = \[FEATURE\]')
        self.assertIn('- {"strata_on_main", READER_FEATURE}', text)    # a manifest with only the main-route word and the reader word (strata_vision, package_engine.py) is fine without --serves

    def test_windows_pure_aot_package_says_min_runtime(self):
        text = (PACK / "build_sycl_port_windows.py").read_text(encoding="utf-8")
        self.assertIn('if "spir64" not in archs:', text)
        self.assertIn('arch_args += ["--min-runtime", MIN_RUNTIME_AOT]', text)
        m = re.search(r'^MIN_RUNTIME_AOT = "([0-9.]+)"', text, re.M)
        self.assertTrue(m and m.group(1) == "0.1.78")
        from strata_control import feed
        self.assertEqual(feed.SYCL_WINDOWS_ARCH_GATED_FROM, m.group(1))

    def test_linux_packager_adds_strata_tiers_to_the_words_it_finds(self):
        text = (PACK / "build_sycl_port_linux.sh").read_text(encoding="utf-8")
        self.assertRegex(text, r'd\["features"\] = sorted\(set\(d\.get\("features"\) or \[\]\) \| \{"strata_tiers"\}\)')
        self.assertNotRegex(text, r'd\["features"\] = \["strata_tiers"\]')


class OneEnginePackages(unittest.TestCase):
    """Owner decision 2026-12-14 (one engine, release 0.2.32; AMD 2026-12-16, release 0.2.34): no q4_lite package may carry strata-q4-lite (package_engine.Q4LITE_PACKAGE_BACKENDS is empty)."""

    def _src(self, root: Path, win: bool) -> Path:
        src = root / "src"
        src.mkdir()
        for name in (("strata.exe", "strata-q4-lite.exe") if win else ("strata", "strata-q4-lite")):
            (src / name).write_bytes(b"MZ" if win else b"\x7fELF")
        return src

    def test_the_switch_names_no_backend(self):
        self.assertEqual(tuple(package_engine.Q4LITE_PACKAGE_BACKENDS), ())
        from strata_control import qwen4_family
        self.assertEqual(tuple(qwen4_family.Q4LITE_BACKENDS), tuple(package_engine.Q4LITE_PACKAGE_BACKENDS))
        self.assertEqual(package_engine.Q4LITE_PROGRAM, qwen4_family.STRATA_PROGRAM)

    def test_a_q4_lite_package_with_the_program_is_refused_on_every_backend(self):
        import tempfile
        for backend, target, archs in (("cuda", "linux-x86_64", ("sm_86",)), ("sycl", "linux-x86_64", ("spir64",)), ("cuda", "windows-x86_64", ("sm_86",)), ("sycl", "windows-x86_64", ("bmg-g31",)),
                                       ("hip", "linux-x86_64", ("gfx1201",)), ("hip", "windows-x86_64", ("gfx1100",))):
            with self.subTest(backend=backend, target=target), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                src = self._src(root, target.startswith("windows"))
                with self.assertRaises(SystemExit) as cm:
                    package_engine.build(src, backend, "0.2.32", target, root / "out", archs=archs, shape="q4_lite", include=["strata-q4-lite*"], variant="cuda13" if backend == "cuda" else "")
                self.assertIn("one engine", str(cm.exception))
                self.assertIn("strata-q4-lite", str(cm.exception))
                self.assertFalse(any(p for p in (root / "out").glob("*") if not p.name.startswith(".")), "nothing is left behind")

    def test_the_words_the_control_reads_are_still_written(self):
        self.assertEqual(package_engine.capability_words("q4_lite", "cuda"), ["strata_on_main", "strata_q4s_tier", "strata_spec_long_ctx"])
        self.assertEqual(package_engine.capability_words("q4_lite", "sycl", ["strata_tiers"]), ["strata_on_main", "strata_tiers"])
        self.assertEqual(package_engine.capability_words("q4_lite", "hip"), ["strata_on_main"])

    def test_the_two_sycl_port_packagers_are_retired_and_no_other_script_builds_the_program(self):
        self.assertIn("retired", (PACK / "build_sycl_port_linux.sh").read_text(encoding="utf-8"))
        self.assertIn("retired", (PACK / "build_sycl_port_windows.py").read_text(encoding="utf-8"))
        for script in ("build_cuda_linux.sh", "build_cuda_windows.py", "build_cuda_linux_aarch64.sh", "build_hip_linux.sh", "../../engine/spark/build_engine.sh"):
            text = (PACK / script).read_text(encoding="utf-8")
            for word in ("Q4LITE_IN_CUDA_PACKAGE", "q4lite_bin", "q4lite_exe", "--target strata-q4-lite", "engine/src/q4lite\" -B", "-S engine/src/q4lite"):
                self.assertNotIn(word, text, (script, word))
        hip = (PACK / "build_hip_linux.sh").read_text(encoding="utf-8")
        self.assertIn('if [ "${SHAPE:-}" = q4_lite ] && [ -z "${MIN_RUNTIME:-}" ] && [ -z "${NO_PACKAGE:-}" ]; then', hip)          # a hip q4_lite package names the first Control that needs no strata-q4-lite


class GatedOneEnginePackages(unittest.TestCase):
    """Release 0.2.32 (D1): the cuda / aarch64 / sycl q4_lite packages of 0.1.81 hold no strata-q4-lite and say min_runtime 0.1.81 (env MIN_RUNTIME of the build scripts); the 0.1.79 rows of those
    backends stay in the feed, so a Control 0.1.80 keeps the package whose program its saved configs name until it has updated itself, and a Control 0.1.81 takes 0.1.81."""

    def test_min_runtime_lands_in_the_manifest(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "src"
            src.mkdir()
            (src / "strata").write_bytes(b"#!/bin/sh\n")          # not an ELF: binary_deps reads only real binaries
            folder = package_engine.build(src, "cuda", "0.1.81", "linux-x86_64", root / "out", archs=("sm_86",), shape="q4_lite", variant="cuda13", min_runtime="0.1.81")
            manifest = json.loads((Path(folder) / "engine-component.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["min_runtime"], "0.1.81")
            self.assertEqual(manifest["shape"], "q4_lite")
            self.assertNotIn("strata-q4-lite", [f["path"] for f in manifest["files"]])

    def test_a_min_runtime_that_is_not_a_version_is_refused(self):
        with self.assertRaises(SystemExit):
            package_engine.main(["--src", ".", "--backend", "cuda", "--version", "0.1.81", "--out", "never-made", "--min-runtime", "yes"])

    def test_the_build_scripts_pass_min_runtime(self):
        self.assertIn('if [ -n "${MIN_RUNTIME:-}" ]; then shape_pkg="$shape_pkg --min-runtime $MIN_RUNTIME"; fi', (PACK / "shape_build.sh").read_text(encoding="utf-8"))
        for script in ("build_cuda_linux.sh", "build_cuda_linux_aarch64.sh", "build_sycl_linux.sh"):
            text = (PACK / script).read_text(encoding="utf-8")
            self.assertIn("shape_setup", text, script)            # shape_pkg (with --min-runtime) comes from shape_build.sh
            self.assertIn("shape_pkg", text, script)
        for script in ("build_cuda_windows.py", "build_sycl_windows.py"):
            self.assertIn('cmd += ["--min-runtime", os.environ["MIN_RUNTIME"]]', (PACK / script).read_text(encoding="utf-8"), script)

    def test_the_aarch64_pair_neither_builds_nor_includes_the_program(self):
        spark = (PACK.parent.parent / "engine" / "spark" / "build_engine.sh").read_text(encoding="utf-8")
        aarch = (PACK / "build_cuda_linux_aarch64.sh").read_text(encoding="utf-8")
        for text in (spark, aarch):
            self.assertIsNone(re.search(r'--include"?,? ?"?strata-q4-lite|--target strata-q4-lite|cp [^\n]*strata-q4-lite', text))
        self.assertIn("req=$shape_pkg", aarch)                   # --min-runtime comes with shape_pkg (shape_build.sh)

    def test_no_script_includes_the_program(self):
        for script in ("build_sycl_linux.sh", "build_sycl_windows.py", "mac/build_engine.sh", "build_hip_linux.sh", "build_cuda_linux.sh", "build_cuda_windows.py", "build_cuda_linux_aarch64.sh"):
            text = (PACK / script).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r'--include"?,? ?"?strata-q4-lite|--target strata-q4-lite|cp [^\n]*strata-q4-lite', text), script)

    def test_a_0_1_80_control_keeps_0_1_79_and_a_0_1_81_control_takes_0_1_81(self):
        from strata_control import feed as feedmod

        def pkg(version, min_runtime):
            return feedmod.EnginePackage(version=version, platform="linux-x86_64", backend="cuda", variant="cuda13", archs=("sm_86", "compute_120"), min_driver={}, min_runtime=min_runtime,
                                         build_id="t", url="u-" + version, format="tar.gz", size=1, sha256="0" * 64, manifest_sha256="0" * 64, installed_bytes=1, shape="q4_lite")
        rows = [pkg("0.1.79", None), pkg("0.1.81", "0.1.81")]
        hw = {"platform": "linux-x86_64", "backend": "cuda", "cuda_archs": ["sm_86"]}
        old, _why = feedmod.select_engine(rows, dict(hw, runtime="0.1.80"))
        new, _ = feedmod.select_engine(rows, dict(hw, runtime="0.1.81"))
        self.assertEqual(old.version, "0.1.79")
        self.assertEqual(new.version, "0.1.81")


if __name__ == "__main__":
    unittest.main()
