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
    """Owner decision 2026-12-14 (one engine, release 0.2.32): only a hip q4_lite package may carry strata-q4-lite (package_engine.Q4LITE_PACKAGE_BACKENDS)."""

    def _src(self, root: Path, win: bool) -> Path:
        src = root / "src"
        src.mkdir()
        for name in (("strata.exe", "strata-q4-lite.exe") if win else ("strata", "strata-q4-lite")):
            (src / name).write_bytes(b"MZ" if win else b"\x7fELF")
        return src

    def test_the_switch_names_amd_only(self):
        self.assertEqual(tuple(package_engine.Q4LITE_PACKAGE_BACKENDS), ("hip",))
        from strata_control import qwen4_family
        self.assertEqual(tuple(qwen4_family.Q4LITE_BACKENDS), tuple(package_engine.Q4LITE_PACKAGE_BACKENDS))
        self.assertEqual(package_engine.Q4LITE_PROGRAM, qwen4_family.STRATA_PROGRAM)

    def test_a_cuda_sycl_or_metal_q4_lite_package_with_the_program_is_refused(self):
        import tempfile
        for backend, target, archs in (("cuda", "linux-x86_64", ("sm_86",)), ("sycl", "linux-x86_64", ("spir64",)), ("cuda", "windows-x86_64", ("sm_86",)), ("sycl", "windows-x86_64", ("bmg-g31",))):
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

    def test_the_two_sycl_port_packagers_are_retired_and_the_cuda_ones_skip_the_program(self):
        self.assertIn("retired", (PACK / "build_sycl_port_linux.sh").read_text(encoding="utf-8"))
        self.assertIn("retired", (PACK / "build_sycl_port_windows.py").read_text(encoding="utf-8"))
        self.assertIn('q4lite_in_cuda_package=${Q4LITE_IN_CUDA_PACKAGE:-0}', (PACK / "build_cuda_linux.sh").read_text(encoding="utf-8"))
        self.assertIn('os.environ.get("Q4LITE_IN_CUDA_PACKAGE") == "1"', (PACK / "build_cuda_windows.py").read_text(encoding="utf-8"))
        self.assertIn('q4lite_bin="$OUT/bq/strata-q4-lite"', (PACK / "build_hip_linux.sh").read_text(encoding="utf-8"))          # AMD still builds it


if __name__ == "__main__":
    unittest.main()
