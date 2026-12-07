"""The RUNPATH rule of engine packages (tools/packaging/elf_check.py, called by package_engine.py for a Linux package): every ELF looks for its libraries beside itself ($ORIGIN),
never in a folder of the build machine.  The ELF files here are tiny hand-made images."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path

from strata_control import components

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT.parent / "tools" / "packaging"
sys.path.insert(0, str(PACK))
import elf_check  # noqa: E402
import package_engine  # noqa: E402


def elf_with(entries: list[str], tag: int = 29, big: bool = False) -> bytes:
    """A minimal 64-bit ELF: header, a .dynstr, a .dynamic holding one DT_RUNPATH (or DT_RPATH) with the entries joined by ':', and three section headers (null, .dynamic, .dynstr)."""
    e = ">" if big else "<"
    dynstr = b"\0" + ":".join(entries).encode() + b"\0"
    dyn = struct.pack(e + "qQ", tag, 1) + struct.pack(e + "qQ", 0, 0)
    off_dynstr = 64
    off_dyn = off_dynstr + len(dynstr)
    off_dyn += (-off_dyn) % 8
    shoff = off_dyn + len(dyn)
    header = b"\x7fELF" + bytes([2, 2 if big else 1, 1, 0]) + bytes(8) + struct.pack(e + "HHIQQQIHHHHHH", 3, 0xB7, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 0)
    sh_null = bytes(64)
    sh_dynamic = struct.pack(e + "IIQQQQIIQQ", 0, 6, 0, 0, off_dyn, len(dyn), 2, 0, 8, 16)
    sh_dynstr = struct.pack(e + "IIQQQQIIQQ", 0, 3, 0, 0, off_dynstr, len(dynstr), 0, 0, 1, 0)
    return header + dynstr + bytes(off_dyn - off_dynstr - len(dynstr)) + dyn + sh_null + sh_dynamic + sh_dynstr


class Elf(unittest.TestCase):
    def test_the_entries_are_read_and_only_origin_ones_pass(self):
        self.assertEqual(elf_check.runpath_entries(elf_with(["$ORIGIN", "/opt/rocm/lib"])), ["$ORIGIN", "/opt/rocm/lib"])
        self.assertEqual(elf_check.bad_entries(elf_with(["$ORIGIN", "/opt/rocm/lib"])), ["/opt/rocm/lib"])
        self.assertEqual(elf_check.bad_entries(elf_with(["$ORIGIN/../lib", "${ORIGIN}/x"])), [])
        self.assertEqual(elf_check.bad_entries(elf_with(["/usr/local/cuda-13.0/targets/sbsa-linux/lib"], tag=15)), ["/usr/local/cuda-13.0/targets/sbsa-linux/lib"])      # DT_RPATH too
        self.assertEqual(elf_check.bad_entries(elf_with(["/x"], big=True)), ["/x"])                                                                                      # big endian
        self.assertEqual(elf_check.runpath_entries(b"not an elf" * 20), [])
        self.assertEqual(elf_check.runpath_entries(b"\x7fELF" + bytes(10)), [])                                                                                          # truncated: no entries, no crash


class Packaging(unittest.TestCase):
    def package(self, td, target, programs):
        src = Path(td) / "src"
        src.mkdir()
        exe = "strata.exe" if target.startswith("windows") else "strata"
        (src / exe).write_bytes(programs.get(exe, b"engine-" * 40))
        for name, data in programs.items():
            (src / name).write_bytes(data)
        out = Path(td) / "out"
        out.mkdir()
        return package_engine.build(src, "cuda", "9.9.9", target, out, archs=("sm_86",), variant="cuda13")

    def test_a_linux_package_whose_program_looks_in_the_build_machines_toolkit_is_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            with self.assertRaises(SystemExit) as caught:
                self.package(td, "linux-x86_64", {"strata": elf_with(["/usr/local/cuda-13.0/lib64"])})
            self.assertIn("/usr/local/cuda-13.0/lib64", str(caught.exception))
            self.assertIn("CMAKE_INSTALL_RPATH", str(caught.exception))
            self.assertFalse((Path(td) / "out" / "9.9.9-linux-x86_64-cuda-cuda13").exists())

    def test_a_bundled_library_with_a_build_machine_path_is_refused_too(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            with self.assertRaises(SystemExit) as caught:
                self.package(td, "linux-x86_64", {"strata": elf_with(["$ORIGIN"]), "libcudart.so.13": elf_with(["/opt/conda/lib"])})
            self.assertIn("libcudart.so.13", str(caught.exception))

    def test_origin_only_and_no_runpath_pass_and_other_platforms_are_not_looked_at(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.package(td, "linux-x86_64", {"strata": elf_with(["$ORIGIN"]), "libcudart.so.13": elf_with([])})
            self.assertTrue((folder / "engine-component.json").is_file())
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.package(td, "windows-x86_64", {"strata.exe": elf_with(["/usr/lib"])})          # a Windows package has no RUNPATH rule
            self.assertTrue((folder / "engine-component.json").is_file())


if __name__ == "__main__":
    unittest.main()
