"""#1072: image cache entries live until prepare() copies them, then return to the 64-entry bound; a request's pictures
stay from the tool pictures' check to the copy, a PNG is known by its pixels, and the API's `timings` say what they cost.

The real Vision cache and Service run against an in-memory ENC pipe; no GPU, model or network is needed.
    python -m unittest serve.test_vision_cache -v
"""
import base64
import contextlib
import hashlib
import io
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server, vision_cache
from serve.frontend import ChatTemplate

ROOT = Path(__file__).resolve().parents[1]


def picture(i):
    # PNG signature is enough for normalize()'s pass-through; no image decoder is under test.
    return b"\x89PNG\r\n\x1a\n" + i.to_bytes(4, "big")


def record(data):
    return hashlib.sha256(data).digest()


def png(i, **save):
    """A real 4x4 PNG of its own colour for each i; `save`: Pillow's PNG options (compress_level, pnginfo, ...)."""
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (4, 4), (i % 256, i // 256 % 256, 91)).save(out, format="PNG", **save)
    return out.getvalue()


class EncoderPipe:
    def __init__(self, root):
        self.root, self.calls, self.fail_at = root, 0, None
        self.answer = ""

    def write(self, line):
        _, image, out = line.split()
        self.calls += 1
        if self.calls == self.fail_at:
            self.answer = "ERR injected encoding error\n"
        else:
            (self.root / out).write_bytes(record((self.root / image).read_bytes()))
            self.answer = "OK 1 1 1 12\n"

    def flush(self):
        pass

    def readline(self):
        return self.answer


class TrackedLock:
    """Report the second request's lock attempt without changing Lock's acquisition/release behavior."""
    def __init__(self):
        self.lock = threading.Lock()
        self.attempted = threading.Event()

    def acquire(self, *args, **kwargs):
        if threading.current_thread().name == "image-B":
            self.attempted.set()
        return self.lock.acquire(*args, **kwargs)

    def release(self):
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class VisionCacheLifetime(unittest.TestCase):
    @contextlib.contextmanager
    def service(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches = root, threading.RLock(), vision_cache.PictureCache(), 0
            v.stopped = False
            pipe = EncoderPipe(root)
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            tok = server.ByteTokenizer()
            svc = server.Service(server.MockEngine(tok, "ok", max_context=131072), tok,
                                 ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
            number = 0

            def combined(*args):
                nonlocal number
                number += 1
                return root / f"req-{number}.sve"

            with mock.patch.object(server, "combined_embeddings_path", side_effect=combined), \
                    mock.patch.object(server.Vision, "load", side_effect=lambda src: picture(int(src))):
                try:
                    yield svc, v, pipe
                finally:
                    svc.drop_embeddings()

    @staticmethod
    def prepare(svc, values, role="user", **kwargs):
        messages = [{"role": role, "content": [{"type": "image", "source": str(i)} for i in values]}]
        return svc.prepare(messages, None, {"enable_thinking": False}, **kwargs)

    def assert_idle(self, svc, v):
        self.assertEqual(v.cache_batches, 0)
        self.assertEqual(v.cache.pins, {})
        self.assertLessEqual(len(v.cache.entries), 64)
        self.assertEqual(len(list(v.dir.glob("*.sve"))), len(v.cache.entries))
        self.assertEqual(list(v.dir.glob("*.img")), [])
        # A different thread must be able to acquire both locks after every exit, including BaseException.
        free = threading.Event()

        def take():
            with svc.fifo, v.lock:
                free.set()

        thread = threading.Thread(target=take, daemon=True)
        thread.start()
        self.assertTrue(free.wait(2), "FIFO/vision lock leaked")
        thread.join(2)

    def test_request_larger_than_cache_keeps_all_records_in_order(self):
        for size in (64, 65, 70, 130):
            with self.subTest(size=size), self.service() as (svc, v, pipe):
                self.prepare(svc, range(size))
                self.assertEqual(svc.embeddings.path.read_bytes(), b"".join(record(picture(i)) for i in range(size)))
                self.assertEqual(len(v.cache.entries), 64)
                self.assertEqual(pipe.calls, size)
                svc.drop_embeddings()
                self.assert_idle(svc, v)

    def test_repeated_images_encode_once_and_preserve_order(self):
        with self.service() as (svc, v, pipe):
            values = [0] * 70
            self.prepare(svc, values)
            self.assertEqual(pipe.calls, 1)
            self.assertEqual(svc.embeddings.path.read_bytes(), record(picture(0)) * 70)
            svc.drop_embeddings()
            values = list(range(70)) + [0, 4, 0, 69]
            self.prepare(svc, values)
            self.assertEqual(pipe.calls, 70)
            self.assertEqual(svc.embeddings.path.read_bytes(), b"".join(record(picture(i)) for i in values))
            svc.drop_embeddings()
            self.assert_idle(svc, v)

    def test_tool_pictures_are_encoded_once_with_the_prompt(self):
        """The tool pictures' check encodes each picture and the prompt's own encode needs it again: a request with more
        pictures than the cache holds encoded the first ones a second time (100 pictures were 136 encodes)."""
        for size in (64, 100):
            with self.subTest(size=size), self.service() as (svc, v, pipe):
                self.prepare(svc, range(size), role="tool")
                self.assertEqual(pipe.calls, size)
                self.assertEqual(svc.embeddings.path.read_bytes(), b"".join(record(picture(i)) for i in range(size)))
                self.assertEqual(svc.embeddings.vision_timings,
                                 {"vision_ms": 12.0 * size, "vision_encoded": size, "vision_cached": 0})
                svc.drop_embeddings()
                self.assert_idle(svc, v)

    def test_pictures_found_in_the_cache_are_counted_once(self):
        with self.service() as (svc, v, pipe):
            self.prepare(svc, range(10), role="tool")
            svc.drop_embeddings()
            self.prepare(svc, [*range(10), 5, 5], role="tool")
            self.assertEqual(pipe.calls, 10)
            self.assertEqual(svc.embeddings.vision_timings, {"vision_ms": 0.0, "vision_encoded": 0, "vision_cached": 10})
            svc.drop_embeddings()
            self.prepare(svc, [10, 0, 10])
            self.assertEqual(svc.embeddings.vision_timings, {"vision_ms": 12.0, "vision_encoded": 1, "vision_cached": 1})
            svc.drop_embeddings()
            self.assert_idle(svc, v)

    def test_a_png_is_known_by_its_pixels_and_the_reader_reads_the_file_it_was_sent(self):
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text("Software", "a screenshot tool")
        files = {"0": png(7, compress_level=0), "1": png(7, compress_level=9), "2": png(7, pnginfo=info), "3": png(8)}
        read = []
        write = EncoderPipe.write

        def reader(pipe, line):
            read.append((pipe.root / line.split()[1]).read_bytes())
            write(pipe, line)

        with self.service() as (svc, v, pipe), mock.patch.object(EncoderPipe, "write", reader), \
                mock.patch.object(server.Vision, "load", side_effect=lambda src: files[src]):
            self.prepare(svc, range(4))
            self.assertEqual(read, [files["0"], files["3"]])
            self.assertEqual(svc.embeddings.path.read_bytes(), record(files["0"]) * 3 + record(files["3"]))
            self.assertEqual(svc.embeddings.keys[:3], [svc.embeddings.keys[0]] * 3)
            svc.drop_embeddings()
            with mock.patch.object(vision_cache, "picture_key", side_effect=AssertionError("decoded a file seen before")):
                self.prepare(svc, range(4))
            self.assertEqual(len(read), 2)
            svc.drop_embeddings()
            self.assert_idle(svc, v)

    def test_what_the_reader_decodes_its_own_way_is_known_by_its_bytes(self):
        """The reader is sent each file as before (a PNG keeps its alpha channel), and a JPEG or a GIF is known by its bytes: the
        same pixels in another JPEG file are encoded again."""
        from PIL import Image

        def saved(im, fmt, **opts):
            out = io.BytesIO()
            im.save(out, format=fmt, **opts)
            return out.getvalue()

        photo = Image.new("RGB", (8, 8), (200, 30, 30))
        rgba = Image.new("RGBA", (4, 4), (10, 20, 30, 0))
        files = {"0": saved(photo, "JPEG", quality=90), "1": saved(photo, "JPEG", quality=90, comment=b"x"),
                 "2": saved(photo.convert("P"), "GIF"), "3": saved(rgba, "PNG"), "4": saved(rgba.convert("RGB"), "PNG")}
        read = []
        write = EncoderPipe.write

        def reader(pipe, line):
            read.append((pipe.root / line.split()[1]).read_bytes())
            write(pipe, line)

        with self.service() as (svc, v, pipe), mock.patch.object(EncoderPipe, "write", reader), \
                mock.patch.object(server.Vision, "load", side_effect=lambda src: files[src]):
            self.prepare(svc, range(5))
            self.assertEqual(read, [files[str(i)] for i in range(5)])
            svc.drop_embeddings()
            self.assert_idle(svc, v)

    def race(self, before_copy=False, tool=False):
        with self.service() as (svc, v, pipe):
            self.prepare(svc, range(64))
            svc.drop_embeddings()
            svc.fifo = TrackedLock()
            paused, resume, b_done = threading.Event(), threading.Event(), threading.Event()
            results, errors = {}, []
            original = server.write_temporary if before_copy else svc.tok.encode

            def gated(*args, **kwargs):
                at_gap = before_copy or args[0] == server.IMAGE_PAD and kwargs.get("parse_special") is False
                if threading.current_thread().name == "image-A" and at_gap:
                    paused.set()
                    if not resume.wait(3):
                        raise AssertionError("test release did not arrive")
                return original(*args, **kwargs)

            def request(name, value):
                try:
                    if tool and name == "B":
                        # Tool-image preflight is another encoder caller and must follow the same lock order.
                        messages = [{"role": "tool", "content": [{"type": "image", "source": str(value)}]}]
                        svc.prepare(messages, None, {"enable_thinking": False})
                    else:
                        self.prepare(svc, [value])
                    results[name] = svc.embeddings.path.read_bytes()
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    svc.drop_embeddings()
                    if name == "B":
                        b_done.set()

            target, attribute = (server, "write_temporary") if before_copy else (svc.tok, "encode")
            with mock.patch.object(target, attribute, side_effect=gated):
                a = threading.Thread(target=request, args=("A", 0), name="image-A", daemon=True)
                b = threading.Thread(target=request, args=("B", 64), name="image-B", daemon=True)
                a.start()
                try:
                    self.assertTrue(paused.wait(2))
                    b.start()
                    self.assertTrue(svc.fifo.attempted.wait(2))
                    self.assertFalse(b_done.wait(0.1), "second encode ran while the first still needed its paths")
                finally:
                    resume.set()
                    a.join(3)
                    if b.ident is not None:
                        b.join(3)
            self.assertFalse(a.is_alive() or b.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(results, {"A": record(picture(0)), "B": record(picture(64))})
            self.assert_idle(svc, v)

    def test_one_image_requests_cannot_evict_before_stat(self):
        self.race()

    def test_one_image_requests_cannot_evict_between_stat_and_copy(self):
        self.race(before_copy=True)

    def test_tool_preflight_waits_for_active_copy(self):
        self.race(before_copy=True, tool=True)

    def test_all_prepare_failures_trim_and_release(self):
        class Abort(BaseException):
            pass

        cases = ("encode", "markers", "starting", "no_room", "max_new", "write", "abort")
        for case in cases:
            with self.subTest(case=case), self.service() as (svc, v, pipe), contextlib.ExitStack() as stack:
                error = ValueError
                kwargs = {}
                if case == "encode":
                    pipe.fail_at = 66
                elif case == "markers":
                    stack.enter_context(mock.patch.object(svc, "encode_prompt", return_value=[42]))
                elif case == "starting":
                    svc.engine.max_context, svc.engine.starting = 0, True
                    error = server.EngineStarting
                elif case == "no_room":
                    svc.engine.max_context = 64
                elif case == "max_new":
                    svc.fit_max_tokens = False
                    kwargs["max_new"] = 131072
                else:
                    error = OSError if case == "write" else Abort
                    def fail(path, parts):
                        path.write_bytes(b"partial")
                        raise error("injected copy failure")
                    stack.enter_context(mock.patch.object(server, "write_temporary", side_effect=fail))
                try:
                    with self.assertRaises(error):
                        self.prepare(svc, range(70), **kwargs)
                finally:
                    svc.drop_embeddings()
                self.assertEqual(len(v.cache.entries), 64)
                self.assert_idle(svc, v)

    def test_nested_batch_trims_only_on_outer_exit(self):
        with self.service() as (svc, v, pipe):
            with svc.fifo, v.batch():
                v.encode("0")
                with v.batch():
                    for i in range(1, 70):
                        v.encode(str(i))
                self.assertEqual(len(v.cache.entries), 70)
                self.assertTrue(all(path.exists() for path, _ in v.cache.entries.values()))
            self.assertEqual(len(v.cache.entries), 64)
            self.assert_idle(svc, v)

    def test_combined_file_survives_raw_eviction_and_run_cleanup(self):
        with self.service() as (svc, v, pipe):
            ids, thinking, max_new = self.prepare(svc, [0])
            combined = svc.embeddings.path
            raw = next(iter(v.cache.entries.values()))[0]
            for i in range(1, 65):
                v.encode(str(i))
            self.assertFalse(raw.exists())
            self.assertEqual(combined.read_bytes(), record(picture(0)))
            gen = svc.run(ids, thinking, None, max_new, {}, threading.Event())
            next(gen)
            self.assertTrue(combined.exists())
            gen.close()
            self.assertFalse(combined.exists())
            self.assert_idle(svc, v)

    def test_no_run_drop_and_direct_encode_remain_bounded(self):
        with self.service() as (svc, v, pipe):
            for start in range(0, 210, 70):
                self.prepare(svc, range(start, start + 70))
                svc.drop_embeddings()
                svc.drop_embeddings()
                self.assert_idle(svc, v)
            for i in range(210, 300):
                v.encode(str(i))
                self.assertLessEqual(len(v.cache.entries), 64)
            self.assert_idle(svc, v)

    def test_the_pictures_of_a_full_context_stay_by_their_bytes(self):
        with self.service() as (svc, v, pipe):
            v.out_dim = len(record(picture(0))) // 4
            self.prepare(svc, range(130))
            svc.drop_embeddings()
            self.prepare(svc, range(130))
            self.assertEqual(svc.embeddings.vision_timings, {"vision_ms": 0.0, "vision_encoded": 0, "vision_cached": 130})
            svc.drop_embeddings()
            svc.engine.max_context, svc.engine.batch = 2048, 2
            self.prepare(svc, range(130, 140))
            svc.drop_embeddings()
            self.assertEqual(v.cache.budget, 2048 * 2 * v.out_dim * 4)
            self.assertLessEqual(v.cache.total, v.cache.budget)
            self.assertGreater(len(v.cache.entries), 64)
            self.assertEqual([path.read_bytes() for path, _ in list(v.cache.entries.values())[-10:]],
                             [record(picture(i)) for i in range(130, 140)])


class ClockedEngine(server.MockEngine):
    """MockEngine with the engine's clock (StrataEngine.last), so run() reports `timings`."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        n = 0
        try:
            for t in super().generate(ids, max_new, sampling, cancel, embeddings):
                n += 1
                yield t
        finally:                                    # run() closes the generation at its end token
            self.last = dict(prompt_tokens=len(ids), generated=n, reused=0, prompt_read=len(ids), finish="stop",
                             prompt_ms=40.0, decode_ms=20.0)


class ApiTimings(unittest.TestCase):
    def test_the_api_timings_say_what_the_pictures_cost(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches = root, threading.RLock(), vision_cache.PictureCache(), 0
            v.stopped = False
            pipe = EncoderPipe(root)
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            tok = server.ByteTokenizer()
            svc = server.Service(ClockedEngine(tok, "ok", max_context=131072), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                                 vision=v)
            httpd = server.serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"

            def ask(content):
                body = json.dumps({"model": "m", "messages": [{"role": "user", "content": content}], "max_tokens": 4}).encode()
                request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=20) as r:
                    return json.loads(r.read())["timings"]

            def pictures(n):
                return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(i)).decode()}}
                        for i in range(n)] + [{"type": "text", "text": "what is it?"}]

            plain, first, again = ask("hi"), ask(pictures(2)), ask(pictures(3))
        self.assertFalse(any(k.startswith("vision_") for k in plain))
        self.assertEqual(set(first) - set(plain), {"vision_ms", "vision_encoded", "vision_cached"})
        self.assertEqual({k: first[k] for k in ("vision_ms", "vision_encoded", "vision_cached")},
                         {"vision_ms": 24.0, "vision_encoded": 2, "vision_cached": 0})
        self.assertEqual({k: again[k] for k in ("vision_ms", "vision_encoded", "vision_cached")},
                         {"vision_ms": 12.0, "vision_encoded": 1, "vision_cached": 2})
        self.assertEqual(first["prompt_ms"], 40.0)


if __name__ == "__main__":
    unittest.main()
