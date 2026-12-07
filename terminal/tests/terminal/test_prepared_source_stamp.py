"""#8476: a prepared file is current by what it was made from, not by the order of two file times.

Every load of a Qwen4 GGUF model ran `qwen4_split_gguf.py` again (25 GB, several minutes) although the trunk view was there: the skip test was `trunk mtime >= shard mtime`, which is false whenever the
shard's time is newer for a reason that has nothing to do with its content (a copy that sets the time, a time zone or daylight-saving shift on a share, a file system with a coarse clock).  The stamp
beside the prepared file now records the source's size and a digest of its first and last MiB; the file is current while the source still looks like that.

    python -m pytest tests/terminal/test_prepared_source_stamp.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import prepared_files as P  # noqa: E402

MIB = 1 << 20


class Stamp(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.d = Path(self.dir.name)
        self.shard = self.d / "shard1.gguf"
        self.shard.write_bytes(b"GGUF" + bytes(range(256)) * (3 * MIB // 256))          # 3 MiB: the start and the end are read apart
        self.trunk = self.d / "trunk40.gguf"
        self.trunk.write_bytes(b"trunk" * 100)

    def made(self):
        P.stamp(self.trunk, "qwen4_split_gguf", source=P.source_identity(self.shard))

    def set_times(self, trunk, shard):
        os.utime(self.trunk, (trunk, trunk))
        os.utime(self.shard, (shard, shard))

    def test_the_identity_is_size_and_ends_not_the_clock(self):
        a = P.source_identity(self.shard)
        os.utime(self.shard, (1, 1))
        self.assertEqual(P.source_identity(self.shard), a)
        self.assertEqual(a["size"], self.shard.stat().st_size)
        self.assertIsNone(P.source_identity(self.d / "missing.gguf"))

    def test_the_issue_a_shard_with_a_newer_time_does_not_make_the_trunk_old(self):
        self.made()
        self.set_times(trunk=1_700_000_000, shard=1_700_000_000 + 7 * 3600)               # the shard's time is hours ahead (a zone shift on a share)
        self.assertTrue(P.current(self.trunk, self.shard, "qwen4_split_gguf"))
        self.set_times(trunk=1_700_000_000, shard=1_700_000_000 + 1)                      # one second (a coarse clock)
        self.assertTrue(P.current(self.trunk, self.shard, "qwen4_split_gguf"))
        self.set_times(trunk=1_700_000_000 + 9, shard=1_700_000_000)                      # and an older shard, as always
        self.assertTrue(P.current(self.trunk, self.shard, "qwen4_split_gguf"))

    def test_another_shard_makes_it_again(self):
        self.made()
        self.shard.write_bytes(self.shard.read_bytes() + b"x")                            # a different size
        self.assertFalse(P.current(self.trunk, self.shard, "qwen4_split_gguf"))
        self.made()
        self.assertTrue(P.current(self.trunk, self.shard, "qwen4_split_gguf"))
        data = bytearray(self.shard.read_bytes())
        data[100] ^= 0xFF                                                                  # the same size, a changed header
        self.shard.write_bytes(bytes(data))
        self.assertFalse(P.current(self.trunk, self.shard, "qwen4_split_gguf"))
        self.made()
        data[-100] ^= 0xFF                                                                 # the same size, a changed end
        self.shard.write_bytes(bytes(data))
        self.assertFalse(P.current(self.trunk, self.shard, "qwen4_split_gguf"))

    def test_a_missing_or_empty_prepared_file_is_made(self):
        self.assertFalse(P.current(self.d / "nothing.gguf", self.shard, "qwen4_split_gguf"))
        self.made()
        self.trunk.write_bytes(b"")
        self.assertFalse(P.current(self.trunk, self.shard, "qwen4_split_gguf"))

    def test_a_file_made_before_the_stamp_had_a_source_keeps_the_old_test_once(self):
        P.stamp(self.trunk, "qwen4_split_gguf")                                            # a stamp without a source (an earlier Strata)
        self.set_times(trunk=1_700_000_100, shard=1_700_000_000)
        self.assertEqual(P.source_state(self.trunk, self.shard), "unknown")
        self.assertTrue(P.current(self.trunk, self.shard, "qwen4_split_gguf"))
        self.assertEqual(P.source_state(self.trunk, self.shard), "same")                  # stamped now: the clock is not asked again
        self.set_times(trunk=1_700_000_000, shard=1_700_000_000 + 3600)
        self.assertTrue(P.current(self.trunk, self.shard, "qwen4_split_gguf"))
        self.assertEqual(P.version_of(self.trunk), P.CURRENT["qwen4_split_gguf"])

    def test_a_file_with_no_stamp_and_an_older_time_is_made_once(self):
        self.set_times(trunk=1_700_000_000, shard=1_700_000_100)
        self.assertFalse(P.current(self.trunk, self.shard, "qwen4_split_gguf"))           # the one rebuild; the stamp it gets then ends the loop
        self.made()
        self.assertTrue(P.current(self.trunk, self.shard, "qwen4_split_gguf"))

    def test_a_version_below_the_required_one_is_still_stale(self):
        self.made()
        self.assertIsNone(P.stale(self.trunk, "qwen4_split_gguf"))
        self.assertIn("older", P.stale(self.trunk, "qwen4_split_gguf", {"qwen4_split_gguf": P.CURRENT["qwen4_split_gguf"] + 1}))

    def test_setup_uses_it(self):
        src = (TERMINAL / "setup.py").read_text(encoding="utf-8")
        self.assertIn('if not prepared_files.current(trunk, shard1, "qwen4_split_gguf"):', src)
        self.assertIn('prepared_files.stamp(trunk, "qwen4_split_gguf", source=prepared_files.source_identity(shard1))', src)
        self.assertNotIn("trunk.stat().st_mtime >= shard1.stat().st_mtime", src)


if __name__ == "__main__":
    unittest.main()
