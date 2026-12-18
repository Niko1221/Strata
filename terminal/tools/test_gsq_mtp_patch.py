"""bin/strata-prepare gsq-mtp-patch: a GSQ-RCO file with the earlier draft layer becomes the new file by fetching only the last stretch, every
byte checked (against a local server; the failing and next-address cases are tested in Rust, terminal/crates/strata-prepare)."""
import hashlib
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from strata_control import native_helpers  # noqa: E402
from test_mtp_fetch import Mirror, environment, free_port  # noqa: E402

OFFSET, SIZE = 3_000_000, 3_700_000          # a 3.7 MB stand-in: the "draft layer" is the last 0.7 MB


def blob(seed: int, n: int) -> bytes:
    return random.Random(seed).randbytes(n)


HEAD = blob(1, OFFSET)
OLD_TAIL, NEW_TAIL = blob(2, SIZE - OFFSET), blob(3, SIZE - OFFSET)
OLD, NEW = HEAD + OLD_TAIL, HEAD + NEW_TAIL
NEW_SHA = hashlib.sha256(NEW).hexdigest()


class Patch(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.path = Path(self.d.name) / "m.gguf"
        self.mirror = Mirror({"/repo/m.gguf": NEW})
        self.addCleanup(self.mirror.close)

    def patch(self, path=None, url=None, size=SIZE):
        done = subprocess.run([str(native_helpers.program("prepare")), "gsq-mtp-patch", "--file", str(path or self.path), "--offset", str(OFFSET),
                               "--size", str(size), "--sha256", NEW_SHA, "--url", url or self.mirror.repo + "m.gguf", "--workers", "2"],
                              capture_output=True, text=True, env=environment(Path(self.d.name)), timeout=300)
        return done.returncode, done.stdout

    def stretch(self):
        return [tuple(map(int, r.split("=")[1].split("-"))) for _p, r in self.mirror.asked if r]

    def test_the_old_file_becomes_the_new_one_and_only_the_last_stretch_is_fetched(self):
        self.path.write_bytes(OLD)
        code, said = self.patch()
        self.assertEqual(code, 0, said)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), NEW_SHA)
        self.assertIn("m.gguf has the earlier draft layer: fetching only the changed part (1 MiB of 0.0 GB) ...", said)
        self.assertIn("m.gguf now has the new draft layer (0 MiB written, SHA-256 %s... checked)" % NEW_SHA[:12], said)
        self.assertTrue(all(start >= OFFSET and end < SIZE for start, end in self.stretch()), self.stretch())
        self.assertEqual(sum(end - start + 1 for start, end in self.stretch()), SIZE - OFFSET)       # exactly the stretch: 0.7 MB of 3.7 MB

    def test_a_file_that_is_already_new_fetches_nothing(self):
        self.path.write_bytes(NEW)
        code, said = self.patch()
        self.assertEqual((code, self.mirror.asked), (0, []))
        self.assertIn("m.gguf already has the new draft layer", said)

    def test_a_half_written_stretch_is_completed(self):
        self.path.write_bytes(OLD[:OFFSET] + NEW_TAIL[:300_000] + OLD_TAIL[300_000:])
        self.assertEqual(self.patch()[0], 0)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), NEW_SHA)

    def test_a_file_whose_start_is_not_the_new_files_is_never_touched(self):
        damaged = bytearray(OLD)
        damaged[1234] ^= 0xFF
        self.path.write_bytes(bytes(damaged))
        code, said = self.patch()
        self.assertEqual(code, 3)
        self.assertIn("is not the new file (SHA-256", said)
        self.assertEqual(self.path.read_bytes(), bytes(damaged))

    def test_a_server_that_sends_other_bytes_changes_nothing(self):
        self.mirror.files["/repo/m.gguf"] = HEAD + blob(9, SIZE - OFFSET)
        self.path.write_bytes(OLD)
        self.assertEqual(self.patch()[0], 3)
        self.assertEqual(self.path.read_bytes(), OLD)

    def test_a_wrong_size_is_not_this_file(self):
        self.path.write_bytes(OLD[:-1])
        code, said = self.patch()
        self.assertEqual((code, self.mirror.asked), (3, []))
        self.assertIn("m.gguf is 3699999 bytes, not 3700000: not the file this fixes", said)
        self.assertEqual(self.patch(path=self.path.with_name("missing.gguf"))[0], 3)

    def test_offline_leaves_the_file_as_it_is(self):
        self.path.write_bytes(OLD)
        code, said = self.patch(url="http://127.0.0.1:%d/m.gguf" % free_port())
        self.assertEqual(code, 5, said)
        self.assertIn("This computer could not connect to 127.0.0.1 (it looks offline)", said)
        self.assertEqual(self.path.read_bytes(), OLD)


class RealNumbers(unittest.TestCase):
    """The offsets and hashes setup pins for the three GSQ-RCO files agree with the published patch manifest (the draft layer is the last stretch of each file)."""

    def test_the_stretch_is_the_same_length_in_every_file(self):
        from strata_control import qwen4_family as F
        for b in F.GSQ_BUILDS:
            row = F.GGUF_QUANTS[b]
            if "mtp_patch" not in row:                       # GSQ-RCO-Q2_K_XL (Intel Arc, 0.1.78) and SC117's abliterated files and UkisAI's Swift files were never offered with the old draft layer: no older file to patch
                self.assertIn(b, ("GSQ-RCO-Q2_K_XL",) + F.ABL_BUILDS + F.UKIS_BUILDS)
                continue
            size = row["shard1"][1]
            self.assertEqual(size - row["mtp_patch"]["offset"], 486_792_192, b)         # 464 MiB: blk.40 (30 tensors) from the first one to the end
            self.assertNotEqual(row["mtp_patch"]["old_sha256"], row["shard1"][2])
            self.assertEqual(len(row["mtp_patch"]["old_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
