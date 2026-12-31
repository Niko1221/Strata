"""#7881: the person's own Unsloth UD-IQ4_XS folder keeps shard 2 as ...-UD-IQ4_XS-00002-of-00002.gguf; setup asked for the Q4_K_XL name and stopped ("... is missing").

    python -m pytest terminal/tools/test_setup_own_qwen4_shards.py
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(1, str(HERE))
import setup  # noqa: E402
from strata_control import qwen4_family  # noqa: E402

BLOB = b"STRATA\x00\x01" + b"q4" * 40


def ns(**kw) -> argparse.Namespace:
    base = dict(thinking=None, effort=None, ple=None, loop=None, mtp=None, vision=None, gguf_dir=None, models_dir=None, model=None, context=None, yes=True)
    base.update(kw)
    return argparse.Namespace(**base)


QUIET = dict(say=lambda *x, **y: None, ok=lambda *x, **y: None, warn=lambda *x, **y: None, verify_sha256=lambda *x, **y: None)


class OwnFolderShardNames(unittest.TestCase):

    def test_an_own_iq4_xs_folder_is_taken_with_its_own_shard_2(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            s1 = folder / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            s2 = folder / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            for f in (s1, s2):
                f.write_bytes(BLOB)
            a = ns(gguf_dir=str(folder))
            with mock.patch.multiple(setup, **QUIET):
                self.assertEqual(setup.qwen4_gguf_fetch(a, "shard1", folder, True, "UD-IQ4_XS"), s1)
                self.assertEqual(setup.qwen4_gguf_fetch(a, "shard2", folder, True, "UD-IQ4_XS"), s2)
            self.assertIsNone(setup.qwen4_gguf_own_file("mmproj", folder, "UD-IQ4_XS"))
            (folder / "mmproj-F16.gguf").write_bytes(BLOB)
            self.assertEqual(setup.qwen4_gguf_own_file("mmproj", folder, "UD-IQ4_XS"), folder / "mmproj-F16.gguf")

    def test_a_renamed_three_shard_folder_uses_its_first_shard(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            first = folder / "ThinkingCap-Qwen4-35B-A3B-IQ4_XS-00001-of-00003.gguf"
            for i in range(1, 4):
                (folder / f"ThinkingCap-Qwen4-35B-A3B-IQ4_XS-{i:05d}-of-00003.gguf").write_bytes(BLOB)
            a = ns(gguf_dir=str(folder), custom_label="ThinkingCap")
            with mock.patch.object(setup, "_OWN_FIRST", first), \
                    mock.patch.multiple(setup, own_files_in=lambda *x: None, **QUIET):
                self.assertEqual(setup.own_first_shard(folder, "UD-IQ4_XS"), first)
                self.assertEqual(setup.own_file_map(a), {"shard1": first})
                self.assertEqual(setup.qwen4_gguf_fetch(a, "shard1", folder, True, "UD-IQ4_XS"), first)

    def test_the_download_name_still_wins_and_a_folder_with_no_shard_2_still_stops(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            default = folder / qwen4_family.GGUF_FILES["shard2"][0]
            other = folder / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            for f in (default, other):
                f.write_bytes(BLOB)
            a = ns(gguf_dir=str(folder))
            with mock.patch.multiple(setup, **QUIET):
                self.assertEqual(setup.qwen4_gguf_fetch(a, "shard2", folder, True, "UD-IQ4_XS"), default)
                default.unlink()
                other.unlink()
            # no table in the person's folder at all: since 12-15 (the coordinator) it is downloaded from its pinned public repo into Strata's family folder, never into theirs (it used to stop)
            strata = folder / "strata-models"
            a = ns(gguf_dir=str(folder), models_dir=str(strata))
            got = []

            def download(url, dst, base, **kw):
                got.append(Path(dst))
                Path(dst).write_bytes(BLOB)
            with mock.patch.multiple(setup, download=download, **QUIET), mock.patch.object(setup, "qwen4_auto_plan", lambda urls, role, build, size, *, sha=None: (urls, (), None)):
                path = setup.qwen4_gguf_fetch(a, "shard2", folder, True, "UD-IQ4_XS")
            self.assertEqual(path, strata / qwen4_family.FAMILY / qwen4_family.GGUF_FILES["shard2"][0])
            self.assertEqual(got, [path])
            self.assertFalse(any(p.name.endswith("-00002-of-00002.gguf") for p in folder.iterdir()))


if __name__ == "__main__":
    unittest.main()
