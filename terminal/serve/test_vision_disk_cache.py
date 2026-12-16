"""vision.cache_mib (serve/vision_cache.py): the encoded pictures stay in a folder across restarts within a byte budget, a
damaged one is encoded again, one server owns a folder, and another reader never finds them.  No reader, GPU or model is
needed.
    python -m unittest serve.test_vision_disk_cache -v
"""
import base64
import hashlib
import os
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server, vision_cache
from serve.frontend import ChatTemplate
from serve.test_vision_cache import png

ROOT = Path(__file__).resolve().parents[1]
FAKE_READER = ["fake-reader", "--mmproj", "m.gguf", "--model", "t.gguf"]


def sve(tokens=1, dim=8, fill=b"\x00"):
    return struct.pack("<5i", vision_cache.SVE_MAGIC, tokens, tokens, 1, dim) + fill * (tokens * dim * 4)


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dir = self.root / "cache"

    def cache(self, budget=1 << 30):
        cache = vision_cache.PictureCache(self.dir, budget)
        self.addCleanup(cache.close)
        return cache

    def put(self, cache, n, fill=b"\x00"):
        out = self.root / f"{self.key(n)}.sve"
        out.write_bytes(sve(fill=fill))
        return cache.put(self.key(n), out, 1, f"file-{n}")

    @staticmethod
    def key(n):
        return f"{n:064x}"


class Records(Folder):
    EACH = len(sve()) + vision_cache.SIDECAR_BYTES

    def test_a_record_survives_a_restart_with_its_file_digests(self):
        cache = self.cache()
        path, tokens = self.put(cache, 1, fill=b"\x07")
        self.assertEqual((path.parent, path.read_bytes(), tokens), (self.dir, sve(fill=b"\x07"), 1))
        self.assertFalse((self.root / f"{self.key(1)}.sve").exists())
        cache.remember(self.key(1), "file-1b")
        cache.close()
        again = self.cache()
        self.assertEqual(again.get(self.key(1)), (self.dir / f"{self.key(1)}.sve", 1))
        self.assertEqual(again.key_of_file, {"file-1": self.key(1), "file-1b": self.key(1)})
        self.assertEqual(again.total, self.EACH)

    def test_the_budget_counts_bytes_and_a_pinned_record_stays(self):
        cache = self.cache(budget=3 * self.EACH)
        for n in range(1, 6):
            self.put(cache, n)
            if n == 1:
                cache.pins[self.key(1)] = 1
            cache.trim()
        self.assertEqual(list(cache.entries), [self.key(1), self.key(4), self.key(5)])
        self.assertEqual(sorted(p.name for p in self.dir.glob("*.sve")), sorted(f"{k}.sve" for k in cache.entries))
        cache.release([self.key(1)])
        self.put(cache, 6)
        cache.trim()
        self.assertEqual(list(cache.entries), [self.key(4), self.key(5), self.key(6)])
        self.assertLessEqual(cache.total, cache.budget)

    def test_the_order_of_use_survives_a_restart(self):
        cache = self.cache()
        for n in (1, 2, 3):
            path, _ = self.put(cache, n)
            os.utime(path, ns=(n * 10**12, n * 10**12))
        cache.get(self.key(1))
        cache.close()
        again = self.cache(budget=2 * self.EACH)
        self.assertEqual(list(again.entries), [self.key(3), self.key(1)])

    def test_a_damaged_record_is_encoded_again(self):
        cache = self.cache()
        for n in (1, 2, 3):
            self.put(cache, n)
        cache.close()
        one = self.dir / f"{self.key(1)}.sve"
        one.write_bytes(one.read_bytes()[:-1] + b"\x01")
        two = self.dir / f"{self.key(2)}.sve"
        two.write_bytes(two.read_bytes()[:-4])
        (self.dir / f"{self.key(3)}.json").write_text("{not json")
        with mock.patch("builtins.print"):
            again = self.cache()
            self.assertEqual(list(again.entries), [self.key(1)])
            self.assertIsNone(again.get(self.key(1)))
        self.assertEqual(list(self.dir.glob("*.sve")) + list(self.dir.glob("*.json")), [])
        self.assertEqual((again.total, again.key_of_file), (0, {}))

    def test_what_a_crash_leaves_is_removed_at_the_start(self):
        cache = self.cache()
        self.put(cache, 1)
        cache.close()
        (self.dir / f"{self.key(2)}.sve").write_bytes(sve())
        (self.dir / f"{self.key(3)}.sve.tmp").write_bytes(b"half")
        (self.dir / f"{self.key(1)}.json.tmp").write_bytes(b"{")
        again = self.cache()
        self.assertEqual(list(again.entries), [self.key(1)])
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), sorted([".lock", f"{self.key(1)}.sve", f"{self.key(1)}.json"]))

    def test_a_reader_output_that_is_no_record_is_refused(self):
        cache = self.cache()
        out = self.root / "reader-output.sve"
        for data, tokens in ((b"sve", 1), (sve(tokens=2), 1), (sve()[:-1], 1)):
            out.write_bytes(data)
            with self.subTest(size=len(data)), self.assertRaisesRegex(ValueError, "unreadable picture record"):
                cache.put(self.key(1), out, tokens, "file")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), [".lock"])

    def test_a_second_server_on_the_same_folder_keeps_its_pictures_as_without_the_setting(self):
        first = self.cache()
        with mock.patch("builtins.print") as said:
            second = vision_cache.PictureCache(self.dir, 1 << 30)
        self.assertIsNone(second.dir)
        self.assertIn("another server", said.call_args.args[0])
        first.close()
        self.assertEqual(self.cache().dir, self.dir)


class ReaderFingerprint(unittest.TestCase):
    def test_what_changes_a_pictures_embeddings_changes_it_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as d:
            mmproj = Path(d) / "mmproj.gguf"
            mmproj.write_bytes(b"weights")
            args = ["fake-reader", "--mmproj", str(mmproj), "--max-tokens", "1024"]
            base = vision_cache.reader_fingerprint(args, {"PATH": "a", "STRATA_PIPED_CONCURRENT": "1"})
            self.assertEqual(base, vision_cache.reader_fingerprint(args, {"PATH": "b", "SSH_CONNECTION": "x"}))
            for changed in ({"STRATA_VIT_FA": "1"}, {"CUDA_VISIBLE_DEVICES": "1"}):
                self.assertNotEqual(base, vision_cache.reader_fingerprint(args, changed))
            self.assertNotEqual(base, vision_cache.reader_fingerprint(args[:-1] + ["2048"], {}))
            os.utime(mmproj, ns=(10**18, 10**18))
            self.assertNotEqual(base, vision_cache.reader_fingerprint(args, {}))


class Reader:
    """The reader's pipe: an SVE1 record of one token whose floats are the picture file's hash."""

    def __init__(self, root):
        self.root, self.calls, self.answer = root, 0, ""

    def write(self, line):
        _, image, out = line.split()
        self.calls += 1
        (self.root / out).write_bytes(struct.pack("<5i", vision_cache.SVE_MAGIC, 1, 1, 1, 8) +
                                      hashlib.sha256((self.root / image).read_bytes()).digest())
        self.answer = "OK 1 1 1 12\n"

    def flush(self):
        pass

    def readline(self):
        return self.answer


class Restart(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def server(self, name, spawn=FAKE_READER):
        """A Service with the fake reader in its own work folder and the cache folder all of them share."""
        v = server.Vision.__new__(server.Vision)
        v.dir = self.root / name
        v.dir.mkdir()
        v.lock, v.cache_batches, v.stopped, v.fingerprint = threading.RLock(), 0, False, None
        v.cache = vision_cache.PictureCache(self.root / "cache", 1 << 30)
        self.addCleanup(v.cache.close)
        v.spawn = (spawn, None, {})
        pipe = Reader(v.dir)
        v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
        tok = server.ByteTokenizer()
        svc = server.Service(server.MockEngine(tok, "ok", max_context=131072), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                             vision=v)
        self.addCleanup(svc.drop_embeddings)
        return svc, v, pipe

    @staticmethod
    def prepare(svc):
        pictures = [{"type": "image", "source": "data:image/png;base64," + base64.b64encode(png(i)).decode()} for i in range(3)]
        svc.prepare([{"role": "user", "content": [*pictures, {"type": "text", "text": "what is it?"}]}], None,
                    {"enable_thinking": False})
        return svc.embeddings.path.read_bytes()

    def test_a_restarted_server_reads_its_pictures_from_the_disk(self):
        svc, v, pipe = self.server("first")
        first = self.prepare(svc)
        self.assertEqual(pipe.calls, 3)
        svc.drop_embeddings()
        v.cache.close()
        svc, v, pipe = self.server("restart")
        with mock.patch.object(vision_cache, "picture_key", side_effect=AssertionError("decoded a file seen before")):
            self.assertEqual(self.prepare(svc), first)
        self.assertEqual(pipe.calls, 0)
        self.assertEqual(svc.embeddings.vision_timings, {"vision_ms": 0.0, "vision_encoded": 0, "vision_cached": 3})
        svc.drop_embeddings()
        v.cache.close()
        svc, v, pipe = self.server("other-reader", spawn=FAKE_READER + ["--max-tokens", "2048"])
        self.prepare(svc)
        self.assertEqual(pipe.calls, 3)

    def test_the_setting_is_off_unless_it_names_a_budget(self):
        folder = self.root / "state-cache"
        with mock.patch.object(vision_cache, "default_dir", return_value=folder):
            for cfg, where, budget in (({}, None, 0), ({"cache_mib": 0}, None, 0), ({"cache_mib": 16}, folder, 16 << 20)):
                with self.subTest(cfg=cfg):
                    v = server.Vision({"exe": "strata-vision", "mmproj": "m.gguf", "model": "t.gguf", **cfg}, lazy=True)
                    self.addCleanup(v.shutdown)
                    self.assertEqual((v.cache.dir, v.cache.budget), (where, budget))


if __name__ == "__main__":
    unittest.main()
