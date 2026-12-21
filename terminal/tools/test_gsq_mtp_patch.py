"""tools/gsq_mtp_patch.py: a GSQ-RCO file with the earlier draft layer becomes the new file by fetching only the last stretch, every byte checked."""
import hashlib
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import gsq_mtp_patch as G  # noqa: E402
import mtp_fetch  # noqa: E402
from strata_control import netpolicy  # noqa: E402

OFFSET, SIZE = 3_000_000, 3_700_000          # a 3.7 MB stand-in: the "draft layer" is the last 0.7 MB


def blob(seed: int, n: int) -> bytes:
    return random.Random(seed).randbytes(n)


HEAD = blob(1, OFFSET)
OLD_TAIL, NEW_TAIL = blob(2, SIZE - OFFSET), blob(3, SIZE - OFFSET)
OLD, NEW = HEAD + OLD_TAIL, HEAD + NEW_TAIL
NEW_SHA = hashlib.sha256(NEW).hexdigest()
OLD_SHA = hashlib.sha256(OLD).hexdigest()
URL = "https://huggingface.co/ISTA-DASLab/x/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/m.gguf"


class Server:
    """What mtp_fetch.get asks the network for: ranges of the new file.  Records every range; nothing else is readable."""

    def __init__(self, data=NEW, fail=None):
        self.data, self.fail, self.ranges = data, fail, []

    def __call__(self, url, start=None, end=None, retries=6):
        self.ranges.append((url, start, end))
        if self.fail:
            raise self.fail
        return self.data[start:end + 1]


def run_patch(path, server, **kw):
    with mock.patch.object(mtp_fetch, "get", server), mock.patch.object(G, "say", lambda *a: None):
        return G.patch(path, kw.get("offset", OFFSET), kw.get("size", SIZE), kw.get("sha", NEW_SHA), [URL], workers=kw.get("workers", 2))


class Patch(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.path = Path(self.d.name) / "m.gguf"
        self.addCleanup(self.d.cleanup)

    def test_the_old_file_becomes_the_new_one_and_only_the_last_stretch_is_fetched(self):
        self.path.write_bytes(OLD)
        server = Server()
        self.assertEqual(run_patch(self.path, server), G.OK)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), NEW_SHA)
        self.assertTrue(server.ranges)
        self.assertTrue(all(start >= OFFSET and end < SIZE for _u, start, end in server.ranges), server.ranges)      # nothing before the draft layer is read from the network
        self.assertEqual(sum(end - start + 1 for _u, start, end in server.ranges), SIZE - OFFSET)                  # exactly the stretch: 0.7 MB of 3.7 MB
        self.assertEqual(self.path.stat().st_size, SIZE)

    def test_a_file_that_is_already_new_fetches_nothing(self):
        self.path.write_bytes(NEW)
        server = Server()
        self.assertEqual(run_patch(self.path, server), G.OK)
        self.assertEqual(server.ranges, [])

    def test_a_half_written_stretch_is_completed(self):
        torn = OLD[:OFFSET] + NEW_TAIL[:300_000] + OLD_TAIL[300_000:]
        self.path.write_bytes(torn)
        self.assertEqual(run_patch(self.path, Server()), G.OK)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), NEW_SHA)

    def test_a_file_whose_start_is_not_the_new_files_is_never_touched(self):
        damaged = bytearray(OLD)
        damaged[1234] ^= 0xFF
        self.path.write_bytes(bytes(damaged))
        before = self.path.read_bytes()
        self.assertEqual(run_patch(self.path, Server()), G.NOT_THIS_FILE)
        self.assertEqual(self.path.read_bytes(), before)

    def test_a_server_that_sends_other_bytes_changes_nothing(self):
        self.path.write_bytes(OLD)
        self.assertEqual(run_patch(self.path, Server(data=HEAD + blob(9, SIZE - OFFSET))), G.NOT_THIS_FILE)
        self.assertEqual(self.path.read_bytes(), OLD)

    def test_a_wrong_size_is_not_this_file(self):
        self.path.write_bytes(OLD[:-1])
        server = Server()
        self.assertEqual(run_patch(self.path, server), G.NOT_THIS_FILE)
        self.assertEqual(server.ranges, [])
        self.assertEqual(run_patch(self.path.with_name("missing.gguf"), server), G.NOT_THIS_FILE)

    def test_offline_and_a_failing_server_leave_the_file_as_it_is(self):
        self.path.write_bytes(OLD)
        self.assertEqual(run_patch(self.path, Server(fail=netpolicy.NetFailure("huggingface.co", "offline"))), G.OFFLINE)
        self.assertEqual(run_patch(self.path, Server(fail=IOError("range request not honoured: HTTP 200 instead of 206"))), G.FAILED)
        self.assertEqual(self.path.read_bytes(), OLD)

    def test_a_file_that_cannot_be_written_says_so(self):
        self.path.write_bytes(OLD)
        real = open

        def deny(file, mode="r", *a, **k):
            if "+" in mode and Path(file) == self.path:
                raise PermissionError(13, "Permission denied")
            return real(file, mode, *a, **k)

        with mock.patch("builtins.open", deny):
            self.assertEqual(run_patch(self.path, Server()), G.NOT_WRITABLE)
        self.assertEqual(self.path.read_bytes(), OLD)

    def test_the_next_address_gets_its_turn(self):
        self.path.write_bytes(OLD)
        calls = []

        def get(url, start=None, end=None, retries=6):
            calls.append(url)
            if "bad" in url:
                raise IOError("range request not honoured: HTTP 200 instead of 206")
            return NEW[start:end + 1]

        with mock.patch.object(mtp_fetch, "get", get), mock.patch.object(G, "say", lambda *a: None):
            self.assertEqual(G.patch(self.path, OFFSET, SIZE, NEW_SHA, ["https://bad.example/m.gguf", URL], workers=1), G.OK)
        self.assertEqual(calls[0], "https://bad.example/m.gguf")
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), NEW_SHA)


class RealNumbers(unittest.TestCase):
    """The offsets and hashes setup pins for the three GSQ-RCO files agree with the published patch manifest (the draft layer is the last stretch of each file)."""

    def test_the_stretch_is_the_same_length_in_every_file(self):
        from strata_control import qwen4_family as F
        for b in F.GSQ_BUILDS:
            row = F.GGUF_QUANTS[b]
            if "mtp_patch" not in row:                       # GSQ-RCO-Q2_K_XL and SC117's abliterated files and UkisAI's Swift files were never offered with the old draft layer: no older file to patch
                self.assertIn(b, ("GSQ-RCO-Q2_K_XL",) + F.ABL_BUILDS + F.UKIS_BUILDS + F.KQ_BUILDS + F.ABIRAY_BUILDS)          # (and ISTA-DASLab's kquants + Abiray's Q4_K_S: published with their draft layer)
                continue
            size = row["shard1"][1]
            self.assertEqual(size - row["mtp_patch"]["offset"], 486_792_192, b)         # 464 MiB: blk.40 (30 tensors) from the first one to the end
            self.assertNotEqual(row["mtp_patch"]["old_sha256"], row["shard1"][2])
            self.assertEqual(len(row["mtp_patch"]["old_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
