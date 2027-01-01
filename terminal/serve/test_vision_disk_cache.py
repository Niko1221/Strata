"""vision.cache_mib: encoded pictures survive a server restart.  The real Vision against an in-memory ENC pipe.
    python -m unittest serve.test_vision_disk_cache -v
"""
import os
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server, vision_disk_cache
from serve.test_vision_cache import EncoderPipe, picture

TOKENS, WIDTH = 2, 4


def sve(data: bytes) -> bytes:
    return struct.pack("<5i", vision_disk_cache.MAGIC, TOKENS, 2, 1, WIDTH) + data[-4:] * (TOKENS * WIDTH)


SIZE = len(sve(picture(0))) + vision_disk_cache.DIGEST_BYTES


class Pipe(EncoderPipe):
    def write(self, line):
        _, image, out = line.split()
        self.calls += 1
        (self.root / out).write_bytes(sve((self.root / image).read_bytes()))
        self.answer = f"OK {TOKENS} 2 1 0\n"


class DiskCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = 0

    def vision(self, reader="a" * 32, budget=1 << 20, running=True):
        """A new server run: its own work folder, the same disk folder."""
        self.runs += 1
        v = server.Vision.__new__(server.Vision)
        v.dir = self.root / f"run{self.runs}"
        v.dir.mkdir()
        v.lock, v.cache, v.cache_batches, v.on_cpu, v.stopped = threading.RLock(), {}, 0, False, False
        v.disk = vision_disk_cache.DiskCache(self.root / "disk", reader, budget) if budget else None
        pipe = Pipe(v.dir)
        v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None) if running else None
        return v, pipe

    def kept(self):
        return sorted((self.root / "disk").glob("*/*"))

    def test_after_a_restart_no_reader_is_needed(self):
        v, pipe = self.vision()
        first = [Path(v.encode(picture(i))[0]).read_bytes() for i in range(3)]
        self.assertEqual(pipe.calls, 3)
        v, _ = self.vision(running=False)
        self.assertTrue(v.all_cached([picture(i) for i in range(3)], strict=True))
        again = [v.encode(picture(i)) for i in range(3)]
        self.assertEqual([Path(p).read_bytes() for p, _ in again], first)
        self.assertEqual([n for _, n in again], [TOKENS] * 3)

    def test_off_writes_nothing(self):
        v, _ = self.vision(budget=0)
        v.encode(picture(1))
        self.assertEqual(self.kept(), [])
        v, pipe = self.vision(budget=0)
        self.assertFalse(v.all_cached([picture(1)]))
        v.encode(picture(1))
        self.assertEqual(pipe.calls, 1)

    def test_another_reader_does_not_find_them(self):
        self.vision()[0].encode(picture(1))
        v, pipe = self.vision(reader="b" * 32)
        v.encode(picture(1))
        self.assertEqual(pipe.calls, 1)

    def test_the_fallback_reader_stores_nothing(self):
        v, _ = self.vision()
        v.on_cpu = True
        v.encode(picture(1))
        self.assertEqual(self.kept(), [])

    def test_damaged_files_are_encoded_again(self):
        for damage in (lambda b: b[:-1], lambda b: b[:30] + bytes([b[30] ^ 1]) + b[31:], lambda b: bytes(len(b)), lambda b: b""):
            v, _ = self.vision()
            good = Path(v.encode(picture(1))[0]).read_bytes()
            file, = self.kept()
            file.write_bytes(damage(file.read_bytes()))
            v, pipe = self.vision()
            self.assertFalse(v.all_cached([picture(1)]))
            self.assertEqual(Path(v.encode(picture(1))[0]).read_bytes(), good)
            self.assertEqual(pipe.calls, 1)

    def test_the_budget_covers_every_reader_and_keeps_the_last_used(self):
        v, _ = self.vision(budget=3 * SIZE)
        for i in range(3):
            v.encode(picture(i))
            os.utime(v.disk.dir / f"{list(v.cache)[-1]}.sve", (i + 1, i + 1))
        v, _ = self.vision(budget=3 * SIZE)
        v.encode(picture(0))                                        # used again: now the newest
        v, _ = self.vision(reader="b" * 32, budget=3 * SIZE)
        v.encode(picture(9))
        self.assertEqual(len(self.kept()), 3)
        v, pipe = self.vision(budget=3 * SIZE)
        self.assertTrue(v.all_cached([picture(0), picture(2)]))
        self.assertFalse(v.all_cached([picture(1)]))

    def test_a_smaller_budget_holds_from_the_start(self):
        v, _ = self.vision()
        for i in range(4):
            v.encode(picture(i))
        self.vision(budget=2 * SIZE)
        self.assertEqual(len(self.kept()), 2)

    def test_only_its_own_files_are_removed(self):
        v, _ = self.vision()
        v.encode(picture(1))
        mine, = self.kept()
        foreign = self.root / "disk" / "backup"
        foreign.mkdir()
        keep = [foreign / mine.name, mine.with_name("notes.sve"), mine.with_suffix("." + "c" * 32 + ".tmp")]
        old = mine.with_suffix("." + "d" * 32 + ".tmp")
        for path in (*keep, old):
            path.write_bytes(b"x" * 500)
        os.utime(old, (1, 1))
        self.vision(budget=1)
        self.assertEqual(self.kept(), sorted(keep))

    def test_the_run_limit_holds_for_pictures_from_disk(self):
        v, _ = self.vision()
        for i in range(70):
            v.encode(picture(i))
        v, pipe = self.vision()
        for i in range(70):
            self.assertTrue(Path(v.encode(picture(i))[0]).is_file())
        self.assertEqual((pipe.calls, len(v.cache), len(list(v.dir.glob("*.sve")))), (0, 64, 64))

    def test_a_disk_that_cannot_be_written_costs_only_the_cache(self):
        v, pipe = self.vision()
        with mock.patch.object(vision_disk_cache.os, "replace", side_effect=OSError("disk full")), mock.patch("builtins.print") as out:
            for i in range(2):
                self.assertTrue(Path(v.encode(picture(i))[0]).is_file())
        self.assertEqual((out.call_count, self.kept()), (1, []))

    def test_the_fingerprint_follows_the_reader(self):
        exe = self.root / "reader.exe"
        exe.write_bytes(b"1")
        of = lambda args=(), **env: vision_disk_cache.fingerprint([str(exe), *args], env)   # noqa: E731
        base = of()
        self.assertEqual(base, of(PATH="x"))
        self.assertEqual(len({base, of(["--max-tokens", "300"]), of(STRATA_VIT_FA="1")}), 3)
        exe.write_bytes(b"22")
        self.assertNotEqual(base, of())

    def test_the_setting(self):
        for value, want in ((None, 0), (0, 0), (-5, 0), ("x", 0), (2, 2 << 20), ("2", 2 << 20)):
            self.assertEqual(vision_disk_cache.budget_bytes({"cache_mib": value}), want)


if __name__ == "__main__":
    unittest.main()
