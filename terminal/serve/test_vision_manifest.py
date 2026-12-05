"""Pictures by reference: with vision.cache_mib and an engine that says "svem" in READY, a request gets a manifest that names
the cache's records (engine/include/strata/program/picture_records.hpp) instead of one file with all of them copied
together, and the records it names stay in the cache until the request has ended.  Without either, the copy stays.

The real Vision cache and Service with a fake reader, and a fake engine process behind the real StrataEngine for the
protocol; no GPU, model or network is needed.
    python -m unittest serve.test_vision_manifest -v
"""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server, vision_cache
from serve.frontend import ChatTemplate
from serve.test_vision_cache import png
from serve.test_vision_disk_cache import FAKE_READER, ROOT, Reader, sve

# The fake engine: READY with the words of --ready; a GENI answers T <records the manifest names that are there with the
# header its line gives>, T <img_keys sent>, then DONE.
FAKE = r'''import struct, sys
print("READY 4096 " + sys.argv[sys.argv.index("--ready") + 1].replace(",", " "), flush=True)
for line in sys.stdin:
    f = line.split()
    if not f or f[0] == "QUIT":
        break
    if f[0] != "GENI":
        continue
    keys = next((w[len("img_keys="):].split(",") for w in f if w.startswith("img_keys=")), [])
    rows = open(f[-2], encoding="utf-8").read().splitlines()
    good = 0
    for row in rows[1:] if rows[0] == "SVEM 1" else []:
        n, nx, ny, record = row.split(" ", 3)
        with open(record, "rb") as r:
            good += struct.unpack("<5i", r.read(20))[:4] == (0x31455653, int(n), int(nx), int(ny))
    print(f"T {good}", flush=True)
    print(f"T {len(keys)}", flush=True)
    print("DONE 2 5 1 1 stop 0 0 0", flush=True)
'''


class ManifestEngine(server.MockEngine):
    """MockEngine that says svem; it notes which of the manifest's records were there while it ran."""
    can_manifest = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        rows = Path(embeddings).read_text(encoding="utf-8").splitlines()
        self.seen = [Path(row.split(" ", 3)[3]).exists() for row in rows[1:]]
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


def vision(root, budget_records=64, on_disk=True):
    v = server.Vision.__new__(server.Vision)
    v.dir = root / "work"
    v.dir.mkdir()
    v.lock, v.cache_batches, v.stopped, v.fingerprint = threading.RLock(), 0, False, None
    each = len(sve()) + vision_cache.SIDECAR_BYTES
    v.cache = vision_cache.PictureCache(root / "cache" if on_disk else None, budget_records * each)
    v.spawn = (FAKE_READER, None, {})
    pipe = Reader(v.dir)
    v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
    return v, pipe


class Manifest(unittest.TestCase):
    def service(self, budget_records=64, engine=None, on_disk=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        v, pipe = vision(Path(tmp.name), budget_records, on_disk)
        self.addCleanup(v.cache.close)
        tok = server.ByteTokenizer()
        svc = server.Service(engine or ManifestEngine(tok, "ok", max_context=131072), tok,
                             ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
        self.addCleanup(svc.drop_embeddings)
        patch = mock.patch.object(server.Vision, "load", side_effect=lambda src: png(int(src)))
        patch.start()
        self.addCleanup(patch.stop)
        return svc, v, pipe

    @staticmethod
    def prepare(svc, values):
        messages = [{"role": "user", "content": [{"type": "image", "source": str(i)} for i in values]}]
        return svc.prepare(messages, None, {"enable_thinking": False})

    @staticmethod
    def key(v, i):
        with v.lock:
            return v._key_of(png(i))[0]

    def test_the_engine_gets_the_records_by_name(self):
        svc, v, pipe = self.service()
        self.prepare(svc, [0, 1, 0, 2])
        keys = [self.key(v, i) for i in (0, 1, 0, 2)]
        records = [os.path.abspath(v.cache.entries[k][0]) for k in keys]
        self.assertEqual(svc.embeddings.path.read_text(encoding="utf-8"), "SVEM 1\n" + "".join(f"1 1 1 {r}\n" for r in records))
        self.assertEqual(svc.embeddings.keys, [k[:16] for k in keys])
        self.assertEqual(pipe.calls, 3)
        self.assertEqual(v.cache.pins, {k: 1 for k in set(keys)})
        manifest = svc.embeddings.path
        svc.drop_embeddings()
        self.assertFalse(manifest.exists())
        self.assertEqual(v.cache.pins, {})

    def test_the_records_stay_until_the_run_has_ended(self):
        svc, v, pipe = self.service(budget_records=4)
        ids, thinking, max_new = self.prepare(svc, [0, 1])
        held = [v.cache.entries[self.key(v, i)][0] for i in (0, 1)]
        manifest = svc.embeddings.path
        for i in range(2, 12):
            v.encode(png(i))
        self.assertTrue(all(p.exists() for p in held))
        self.assertTrue(list(svc.run(ids, thinking, None, max_new, {}, threading.Event())))
        self.assertEqual(svc.engine.seen, [True, True])
        self.assertEqual(svc.engine.last_embeddings, manifest)
        self.assertFalse(manifest.exists())
        self.assertEqual(v.cache.pins, {})
        self.assertLessEqual(v.cache.total, v.cache.budget)

    def test_a_second_prepare_lets_the_first_one_go(self):
        """A request prepared again before it ran (the Anthropic route's second prepare without thinking) gives back the first
        one's manifest and records."""
        svc, v, pipe = self.service()
        self.prepare(svc, [0])
        first = svc.embeddings.path
        self.prepare(svc, [1])
        self.assertFalse(first.exists())
        self.assertEqual(v.cache.pins, {self.key(v, 1): 1})

    def test_without_svem_or_without_the_disk_cache_the_records_are_copied(self):
        for engine, on_disk in ((server.MockEngine(server.ByteTokenizer(), "ok", max_context=131072), True), (None, False)):
            with self.subTest(on_disk=on_disk):
                svc, v, pipe = self.service(engine=engine, on_disk=on_disk)
                self.prepare(svc, [0, 1])
                self.assertEqual(svc.embeddings.path.read_bytes(), b"".join(v.cache.entries[self.key(v, i)][0].read_bytes()
                                                                            for i in (0, 1)))
                self.assertEqual(v.cache.pins, {})


class Protocol(unittest.TestCase):
    def engine(self, ready):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "engine.py"
        script.write_text(FAKE, encoding="utf-8")
        real_popen = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw)):
            eng = server.StrataEngine("strata", ["--ready", ready])
        self.addCleanup(eng.close)
        return eng

    def test_ready_says_whether_the_engine_reads_a_manifest(self):
        self.assertTrue(self.engine("stop,hold,holdb,svem").can_manifest)
        self.assertFalse(self.engine("stop,hold,holdb").can_manifest)

    def test_geni_names_the_records_and_their_keys(self):
        eng = self.engine("stop,hold,holdb,svem")
        with tempfile.TemporaryDirectory() as d:
            v, pipe = vision(Path(d))
            tok = server.ByteTokenizer()
            svc = server.Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
            messages = [{"role": "user", "content": [{"type": "image", "source": str(i)} for i in (0, 1, 2)]}]
            with mock.patch.object(server.Vision, "load", side_effect=lambda src: png(int(src))):
                try:
                    ids, _, _ = svc.prepare(messages, None, {"enable_thinking": False})
                    got = list(eng.generate(ids, 4, {"strata_img_keys": svc.embeddings.keys}, threading.Event(),
                                            embeddings=svc.embeddings.path))
                finally:
                    svc.drop_embeddings()
                    v.cache.close()
        self.assertEqual(got, [3, 3])


if __name__ == "__main__":
    unittest.main()
