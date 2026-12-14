"""Setup with the person's own Qwen4 GGUF files: files under any name (--gguf-file ROLE=PATH) and prepared files that stay out of their folder.

Pure checks of the helpers (no download, no engine, no GPU).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup                                                    # noqa: E402
from strata_control import qwen4_family                         # noqa: E402


class PreparedFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mine = self.root / "my files"
        self.mine.mkdir()
        self.data = self.root / "Strata"

    def test_own_files_get_a_stable_folder_of_strata_not_their_own(self):
        a = argparse.Namespace(prepared_beside_files=False)
        one = setup.qwen4_prepared_folder(a, self.mine, True, self.data, "UD-Q4_K_XL")
        two = setup.qwen4_prepared_folder(a, self.mine, True, self.data, "UD-Q4_K_XL")
        self.assertEqual(one, two)                                        # the same folder every attempt
        self.assertEqual(one, self.data / "models" / qwen4_family.FAMILY / "prepared" / "UD-Q4_K_XL")
        self.assertNotEqual(one, self.mine)
        other = setup.qwen4_prepared_folder(a, self.mine, True, self.data, "UD-IQ4_XS")
        self.assertNotEqual(one, other)                                   # one folder per build

    def test_beside_their_files_when_asked(self):
        a = argparse.Namespace(prepared_beside_files=True)
        self.assertEqual(setup.qwen4_prepared_folder(a, self.mine, True, self.data, None), self.mine)

    def test_a_download_into_strata_s_own_folder_keeps_them_beside_the_files(self):
        a = argparse.Namespace(prepared_beside_files=False)
        own_folder = self.data / "models" / qwen4_family.FAMILY
        self.assertEqual(setup.qwen4_prepared_folder(a, own_folder, False, self.data, None), own_folder)

    def test_an_earlier_install_that_put_the_model_view_beside_the_files_is_reused(self):
        a = argparse.Namespace(prepared_beside_files=False)
        (self.mine / qwen4_family.gguf_trunk_view("UD-Q4_K_XL")).write_bytes(b"x")
        self.assertEqual(setup.qwen4_prepared_folder(a, self.mine, True, self.data, "UD-Q4_K_XL"), self.mine)


class FileMap(unittest.TestCase):
    def test_roles_map_to_files_of_any_name_and_others_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "whatever-1.gguf"
            first.write_bytes(b"x")
            a = argparse.Namespace(gguf_file=[f"shard1={first}", f"shard2={Path(tmp) / 'gone.gguf'}", f"bogus={first}", "nonsense"])
            self.assertEqual(setup.own_file_map(a), {"shard1": first})
            self.assertEqual(setup.own_file_map(argparse.Namespace(gguf_file=None)), {})

    def test_setup_space_check_counts_mapped_shards_as_present(self):
        class FirstInstallStep(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "source"
            folder.mkdir()
            roles = {"shard1": "Local-00001-of-00002.gguf", "shard2": "Local-00002-of-00002.gguf",
                     "mmproj": "Local-Picture-Reader.gguf"}
            paths = {role: folder / name for role, name in roles.items()}
            for path in paths.values():
                path.write_bytes(b"GGUF")
            args = argparse.Namespace(gguf_dir=str(folder), gguf_file=[f"{role}={path}" for role, path in paths.items()])
            with mock.patch.object(setup, "data_folder_for", return_value=(Path(tmp) / "data", None)), \
                    mock.patch.object(setup, "free_gb", side_effect=lambda p: 0.25 if p == folder else 100), \
                    mock.patch.object(setup, "pip_install", side_effect=FirstInstallStep):
                def install():
                    setup.install_qwen4_gguf(args, qwen4_family.FAMILY, {}, None, False, None, None, 8080, False,
                                             model="UD-Q4_K_XL", ctx=262144, tag="custom", folder=folder, own=True,
                                             backend="hip", vram_gib=16, ram_gib=64, unified=False,
                                             vision=False, mtp_mode="off", effort=None, loop_on=False, ple_asked=False)

                with self.assertRaises(FirstInstallStep):
                    install()
                paths["shard2"].unlink()
                with self.assertRaises(SystemExit):
                    install()

    def test_the_fetch_uses_the_mapped_file_and_downloads_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mapped = folder / "renamed-first-part.gguf"
            mapped.write_bytes(b"GGUF")
            a = argparse.Namespace(gguf_file=[f"shard1={mapped}"], gguf_dir=str(folder))
            real = setup.verify_sha256
            seen = []
            setup.verify_sha256 = lambda s, size, sha, own=False, **kw: seen.append((s, own))
            try:
                got = setup.qwen4_gguf_fetch(a, "shard1", folder, True, "UD-Q4_K_XL")
            finally:
                setup.verify_sha256 = real
            self.assertEqual(got, mapped)
            self.assertEqual(seen, [(mapped, True)])
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["renamed-first-part.gguf"])     # nothing was written beside it


if __name__ == "__main__":
    unittest.main()
