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

    def test_the_packager_adds_the_notices_of_the_bundled_libraries_and_verify_pkg_checks_them(self):
        """The generic rule (tools/packaging/lib_notices.py, called by package_engine.py): the ROCm / LLVM libraries bring their notices into the package, and verify_pkg.py checks them."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = stage(Path(td) / "stage")
            for name in ("libamdhip64.so.7", "libamd_comgr.so.3", "libLLVM.so.23.0git", "libhsa-runtime64.so.1", "librocm_sysdeps_z.so.1"):
                (src / name).write_bytes(b"lib" * 40)
            (Path(td) / "out").mkdir()
            folder = package_engine.build(src, backend="cuda", version="9.9.9", target=PC, out=Path(td) / "out", entry=EXE, archs=("sm_86",), variant="cuda13", shape="ling32", include=["licenses/*"])
            names = {f["path"] for f in json.loads((folder / "engine-component.json").read_text())["files"]}
            for n in ("rocm-hip.txt", "rocm-comgr-llvm.txt", "rocm-rocr.txt", "rocm-sysdeps.txt", "strata-static-components.txt", "NOTICE-ling32.txt"):
                self.assertIn(f"licenses/{n}", names)
            self.assertEqual(verify_pkg.check(folder, run=False), [])
            (folder / "licenses" / "rocm-hip.txt").unlink()                                 # a package that lost a notice fails verify_pkg
            self.assertTrue(any("rocm-hip.txt" in p for p in verify_pkg.check(folder, run=False)))

    def test_a_library_no_rule_knows_stops_the_packaging(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = stage(Path(td) / "stage")
            (src / "libmystery.so.1").write_bytes(b"x" * 20)
            (Path(td) / "out").mkdir()
            with self.assertRaises(SystemExit) as caught:
                package_engine.build(src, backend="cuda", version="9.9.9", target=PC, out=Path(td) / "out", entry=EXE, archs=("sm_86",), variant="cuda13", shape="ling32", include=["licenses/*"])
            self.assertIn("libmystery.so.1", str(caught.exception))

    @staticmethod
    def elf_with_runpath(path_text: str) -> bytes:
        """A minimal 64-bit little-endian ELF: header, a .dynstr, a .dynamic holding one DT_RUNPATH, and three section headers (null, .dynamic, .dynstr)."""
        import struct
        dynstr = b"\x00" + path_text.encode() + b"\x00"
        dyn = struct.pack("<qQ", 29, 1) + struct.pack("<qQ", 0, 0)                              # DT_RUNPATH -> offset 1 of dynstr, DT_NULL
        ehsize, off_dynstr = 64, 64
        off_dyn = off_dynstr + len(dynstr)
        off_dyn += (-off_dyn) % 8
        shoff = off_dyn + len(dyn)
        header = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8) + struct.pack("<HHIQQQIHHHHHH", 3, 0xB7, 1, 0, 0, shoff, 0, ehsize, 0, 0, 64, 3, 0)
        sh_null = bytes(64)
        sh_dynamic = struct.pack("<IIQQQQIIQQ", 0, 6, 0, 0, off_dyn, len(dyn), 2, 0, 8, 16)   # link = section 2 (.dynstr)
        sh_dynstr = struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, off_dynstr, len(dynstr), 0, 0, 1, 0)
        body = header + dynstr + bytes(off_dyn - off_dynstr - len(dynstr)) + dyn
        return body + sh_null + sh_dynamic + sh_dynstr

    def test_a_program_that_looks_in_the_build_machines_toolkit_is_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            bad, good = Path(td) / "bad", Path(td) / "good"
            bad.write_bytes(self.elf_with_runpath("/usr/local/cuda-13.0/targets/sbsa-linux/lib"))
            good.write_bytes(self.elf_with_runpath("$ORIGIN"))
            problems = verify_pkg.runpath_problems(bad)
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("/usr/local/cuda-13.0", problems[0])
            self.assertEqual(verify_pkg.runpath_problems(good), [])
            self.assertEqual(verify_pkg.runpath_problems(Path(td) / "missing"), [])
            (Path(td) / "text").write_text("not an elf")
            self.assertEqual(verify_pkg.runpath_problems(Path(td) / "text"), [])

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
