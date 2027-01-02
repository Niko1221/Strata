"""A Linux / macOS engine package archive must keep the programs executable (tools/packaging/elf_check.py archive_problems, called by feed_tool.pack_engine): a package that lost its
execute bits on the way (a copy through a Windows folder) gives "Permission denied" on the user's PC.  Every archive here is tiny and made in a throwaway folder."""

import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from strata_control import components

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT.parent / "tools" / "packaging"
sys.path.insert(0, str(PACK))
import elf_check  # noqa: E402
import feed_tool  # noqa: E402
import package_engine  # noqa: E402

ELF = b"\x7fELF" + bytes(60) + b"program"
MACHO = b"\xcf\xfa\xed\xfe" + bytes(60) + b"program"


def make_tar(path: Path, members: dict[str, tuple[bytes, int]]) -> Path:
    with tarfile.open(path, "w:gz") as t:
        for name, (data, mode) in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            t.addfile(info, io.BytesIO(data))
    return path


class Archive(unittest.TestCase):
    def test_a_program_without_its_execute_bit_is_named(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            bad = make_tar(Path(td) / "a.tar.gz", {"strata-ling32": (ELF, 0o644), "libcudart.so.13": (ELF, 0o644), "BUILD.json": (b"{}", 0o644)})
            problems = elf_check.archive_problems(bad, "strata-ling32")
            self.assertEqual(len(problems), 1, problems)                                   # the .so is a library: its bit is not required
            self.assertIn("strata-ling32", problems[0])
            self.assertIn("0o644", problems[0])

    def test_every_top_level_program_counts_not_only_the_entrypoint(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            half = make_tar(Path(td) / "a.tar.gz", {"strata": (ELF, 0o755), "strata-vision": (ELF, 0o644), "strata-ling32.exe": (b"MZ" + bytes(60), 0o644)})
            problems = elf_check.archive_problems(half, "strata")
            self.assertEqual([p.split(":")[0] for p in problems], ["strata-vision"])       # a Windows .exe in a Linux archive is no ELF program: not looked at

    def test_macos_programs_and_good_archives_pass_and_a_missing_entrypoint_is_named(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            good = make_tar(Path(td) / "g.tar.gz", {"strata-ling32": (MACHO, 0o755), "licenses/x.txt": (b"x", 0o644)})
            self.assertEqual(elf_check.archive_problems(good, "strata-ling32"), [])
            self.assertTrue(any("not in the archive" in p for p in elf_check.archive_problems(good, "strata")))
            bad = make_tar(Path(td) / "b.tar.gz", {"strata-ling32": (MACHO, 0o600)})
            self.assertEqual(len(elf_check.archive_problems(bad, "strata-ling32")), 1)

    def test_pack_engine_makes_executable_entries_whatever_the_host_and_refuses_a_broken_archive(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = Path(td) / "src"
            src.mkdir()
            (src / "strata").write_bytes(ELF)
            out = Path(td) / "pkgs"
            out.mkdir()
            folder = package_engine.build(src, "cuda", "9.9.9", "linux-x86_64", out, archs=("sm_86",), variant="cuda13")
            for path in folder.rglob("*"):                                                  # whatever modes the host gave the files (Windows: none)
                if path.is_file():
                    path.chmod(0o644)
            arch_dir = Path(td) / "arch"
            arch_dir.mkdir()
            entry = feed_tool.pack_engine(folder, arch_dir)
            archive = arch_dir / Path(entry["url"]).name
            self.assertEqual(elf_check.archive_problems(archive, "strata"), [])
            with tarfile.open(archive) as t:
                self.assertEqual(t.getmember("strata").mode, 0o755)


if __name__ == "__main__":
    unittest.main()
