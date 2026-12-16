"""strata_control/prepared_files.py and setup.prepared_again: a file an older tool output made is made again, weights are never touched."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERMINAL))
sys.path.insert(1, str(TERMINAL / "tools"))

import setup  # noqa: E402
from strata_control import prepared_files as PF  # noqa: E402


class Stamps(unittest.TestCase):

    def test_a_folder_and_a_file_each_get_their_own_stamp(self):
        with tempfile.TemporaryDirectory() as d:
            folder, file = Path(d) / "pack", Path(d) / "trunk.gguf"
            folder.mkdir()
            file.write_bytes(b"x")
            PF.stamp(folder, "iq_pack")
            PF.stamp(file, "qwen4_split_gguf")
            self.assertTrue((folder / PF.STAMP_NAME).is_file())
            self.assertTrue((Path(d) / "trunk.gguf.prepared.json").is_file())
            self.assertEqual((PF.version_of(folder), PF.version_of(file)), (PF.CURRENT["iq_pack"], PF.CURRENT["qwen4_split_gguf"]))

    def test_nothing_is_stale_today_and_a_raised_requirement_makes_older_files_stale(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "pack"
            pack.mkdir()
            self.assertIsNone(PF.stale(pack, "iq_pack"), "an unstamped pack (made before stamps) is read as version 0: accepted while REQUIRED is 0")
            self.assertIsNone(PF.stale(Path(d) / "missing", "iq_pack", {"iq_pack": 9}), "a path that is not there is missing, not stale")
            self.assertIn("older iq_pack", PF.stale(pack, "iq_pack", {"iq_pack": 1}))
            PF.stamp(pack, "iq_pack", version=2)
            self.assertIsNone(PF.stale(pack, "iq_pack", {"iq_pack": 2}))
            self.assertIsNotNone(PF.stale(pack, "iq_pack", {"iq_pack": 3}))


class MadeAgain(unittest.TestCase):

    def setUp(self):
        self.say = mock.patch.object(setup, "say", lambda *a, **k: None)
        self.say.start()
        self.addCleanup(self.say.stop)

    def test_a_pack_of_an_older_output_is_removed_for_a_rebuild_and_its_neighbours_stay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = root / "packs" / "p"
            pack.mkdir(parents=True)
            (pack / "native_experts.txt").write_text("old", encoding="utf-8")
            (root / "weights.gguf").write_bytes(b"weights")
            with mock.patch.dict(PF.REQUIRED, {"iq_pack": 1}):
                self.assertTrue(setup.prepared_again(pack, "iq_pack"))
            self.assertFalse(pack.exists())
            self.assertEqual((root / "weights.gguf").read_bytes(), b"weights")

    def test_a_current_pack_is_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "p"
            pack.mkdir()
            PF.stamp(pack, "iq_pack")
            with mock.patch.dict(PF.REQUIRED, {"iq_pack": PF.CURRENT["iq_pack"]}):
                self.assertFalse(setup.prepared_again(pack, "iq_pack"))
            self.assertTrue(pack.exists())

    def test_the_qwen4_preparation_makes_a_stale_trunk_view_and_pack_again_and_stamps_what_it_makes(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shard1 = folder / "s1.gguf"
            shard1.write_bytes(b"x")
            trunk, pack = folder / "trunk.gguf", folder / "pack"
            trunk.write_bytes(b"old")
            pack.mkdir()
            (pack / "native_experts.txt").write_text("old", encoding="utf-8")
            (pack / "tokenizer").mkdir()
            (pack / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
            ran = []

            def fake_run(cmd, *a, **k):
                ran.append([str(c) for c in cmd])
                out = Path(cmd[cmd.index("--out") + 1])
                if out.name == "pack":
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "native_experts.txt").write_text("new", encoding="utf-8")
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                else:
                    out.write_bytes(b"new trunk")

            with mock.patch.dict(PF.REQUIRED, {"iq_pack": 1, "qwen4_split_gguf": 1}), mock.patch.object(setup, "run", fake_run), \
                    mock.patch.object(setup, "qwen4_gguf_tool", lambda what, build=None, *args: ["strata-prepare", "qwen4-trunk", *args]), mock.patch.object(setup.qwen4_family, "gguf_trunk_view", lambda b=None: "trunk.gguf"):
                setup.qwen4_gguf_prepare(folder, shard1, pack, "UD-Q4_K_XL")
            self.assertEqual(len(ran), 2, ran)
            self.assertEqual(trunk.read_bytes(), b"new trunk")
            self.assertEqual((pack / "native_experts.txt").read_text(encoding="utf-8"), "new")
            self.assertEqual((PF.version_of(trunk), PF.version_of(pack)), (1, 1), "stamped by what made them")


if __name__ == "__main__":
    unittest.main()
