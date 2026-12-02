"""The Ling-3.2-Air engine package (tools/packaging/ling32): the manifest package_engine.py --shape ling32 writes, the checks of verify_pkg.py, and the scripts' command lines.
Every folder is a throwaway and small (a stub program, no GPU tool is run, no model file is made)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from strata_control import components, shape_engine

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT.parent / "tools" / "packaging"
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(PACK / "ling32"))
import package_engine  # noqa: E402
import verify_pkg  # noqa: E402

WINDOWS = os.name == "nt"
PC = components.host_platform()
EXE = "strata-ling32.exe" if WINDOWS else "strata-ling32"


def stage(folder: Path, binary: bytes = b"ling32-program-" * 50, notice: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / EXE).write_bytes(binary)
    (folder / "BUILD.json").write_text(json.dumps({"version": "9.9.9", "shape": "ling32"}))
    if notice:
        (folder / "licenses").mkdir()
        shutil_copy(PACK / "ling32" / "NOTICE-ling32.txt", folder / "licenses" / "NOTICE-ling32.txt")
    return folder


def shutil_copy(src: Path, dst: Path) -> None:
    dst.write_bytes(src.read_bytes())


class Package(unittest.TestCase):
    def build(self, td, **kw):
        src = stage(Path(td) / "stage", **{k: kw.pop(k) for k in ("binary", "notice") if k in kw})
        args = dict(backend="cuda", version="9.9.9", target=PC, out=Path(td) / "out", entry=EXE, archs=("sm_80", "sm_86", "compute_86"), min_driver={"nvidia": "580.65"},
                    variant="cuda13", shape="ling32", include=["licenses/*"])
        args.update(kw)
        (Path(td) / "out").mkdir(exist_ok=True)
        return package_engine.build(src, **args)

    def test_a_package_is_the_ling_component_and_passes_the_check(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td)
            m = json.loads((folder / "engine-component.json").read_text())
            self.assertEqual((m["id"], m["name"], m["shape"], m["entrypoint"]), ("strata-ling32", "strata-ling32", "ling32", EXE))
            self.assertEqual(verify_pkg.check(folder, run=False), [])
            self.assertTrue((folder / "licenses" / "NOTICE-ling32.txt").is_file())

    def test_the_cuda12_package_needs_no_pascal_arch_for_ling_but_the_qwen_engine_still_does(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td, variant="cuda12", min_driver={"nvidia": "575.51"})              # sm_80 and newer: accepted for the Ling engine
            self.assertEqual(verify_pkg.check(folder, run=False), [])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = Path(td) / "s"
            src.mkdir()
            (src / ("strata.exe" if WINDOWS else "strata")).write_bytes(b"qwen" * 50)
            with self.assertRaises(SystemExit) as caught:
                package_engine.build(src, backend="cuda", version="9.9.9", target=PC, out=Path(td) / "o", archs=("sm_80", "sm_86"), variant="cuda12")
            self.assertIn("without sm_60", str(caught.exception))

    def test_a_ggml_symbol_or_a_missing_notice_is_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td, binary=b"x" * 100 + b"ggml_backend_init" + b"y" * 100)
            problems = verify_pkg.check(folder, run=False)
            self.assertTrue(any("ggml markers" in p for p in problems), problems)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = stage(Path(td) / "stage", notice=False)
            (Path(td) / "out").mkdir()
            folder = package_engine.build(src, backend="cuda", version="9.9.9", target=PC, out=Path(td) / "out", entry=EXE, archs=("sm_86",), variant="cuda13", shape="ling32")
            self.assertTrue(any("NOTICE-ling32" in p for p in verify_pkg.check(folder, run=False)))

    def test_the_wrong_component_is_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = Path(td) / "s"
            src.mkdir()
            (src / ("strata-inkling.exe" if WINDOWS else "strata-inkling")).write_bytes(b"ink" * 50)
            (Path(td) / "o").mkdir()
            folder = package_engine.build(src, backend="cuda", version="9.9.9", target=PC, out=Path(td) / "o", entry="strata-inkling.exe" if WINDOWS else "strata-inkling",
                                          archs=("sm_86",), variant="cuda13", shape="inkling2")
            problems = verify_pkg.check(folder, run=False)
            self.assertTrue(any("not the Ling engine" in p for p in problems), problems)

    @unittest.skipIf(WINDOWS, "the stub program is a shell script")
    def test_the_version_check_runs_the_program(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            good = self.build(td, binary=b"#!/bin/sh\necho 'strata-ling32 9.9.9'\n")
            self.assertEqual(verify_pkg.check(good, run=True), [])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            bad = self.build(td, binary=b"#!/bin/sh\necho 'strata 0.1.70'\n")
            self.assertTrue(any("not 'strata-ling32 <version>'" in p for p in verify_pkg.check(bad, run=True)))

    def test_a_bundled_library_without_its_notice_is_refused(self):
        import lib_notices
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = stage(Path(td) / "stage")
            for name in ("libamdhip64.so.7", "libamd_comgr.so.3", "libLLVM.so.23.0git", "libhsa-runtime64.so.1", "librocm_sysdeps_z.so.1"):
                (src / name).write_bytes(b"lib" * 40)
            # the staging folder itself is what lib_notices looks at: the same rule on a package folder
            problems = lib_notices.missing(src, EXE)
            self.assertEqual(len(problems), 5, problems)
            self.assertTrue(all("licenses/rocm-" in p for p in problems), problems)
            lib_notices.add(src, "hip")                                                        # the build script's step
            self.assertEqual(lib_notices.missing(src, EXE), [])
            (src / "libmystery.so.1").write_bytes(b"x" * 20)
            self.assertEqual(len(lib_notices.missing(src, EXE)), 1)                              # a library no rule knows is a failure too
            self.assertIn("no licence notice is defined", lib_notices.missing(src, EXE)[0])

    def test_the_notice_files_are_the_real_texts(self):
        n = PACK / "notices"
        comgr = (n / "rocm-comgr-llvm.txt").read_text(encoding="utf-8")
        self.assertIn("Apache License", comgr)
        self.assertIn("LLVM Exceptions", comgr)
        self.assertIn("MIT License", (n / "rocm-hip.txt").read_text(encoding="utf-8"))
        self.assertIn("University of Illinois/NCSA", (n / "rocm-rocr.txt").read_text(encoding="utf-8"))
        for name in set(sum((list(v) for v in __import__("lib_notices").BACKEND_NOTICES.values()), [])):
            self.assertTrue((n / name).is_file(), name)

    def test_the_scripts_exist_and_name_the_ling_shape(self):
        sh = (PACK / "ling32" / "build_linux.sh").read_text(encoding="utf-8")
        py = (PACK / "ling32" / "build_windows.py").read_text(encoding="utf-8")
        for text in (sh, py):
            self.assertIn("--shape ling32" if text is sh else '"--shape", "ling32"', text)
            self.assertIn("verify_pkg.py", text)
            self.assertIn("strata-ling32", text)
        self.assertEqual(shape_engine.exe_name("ling32", target="linux-x86_64"), "strata-ling32")
        self.assertEqual(shape_engine.exe_name("ling32", target="windows-x86_64"), "strata-ling32.exe")


if __name__ == "__main__":
    unittest.main()
