"""The request-path switches of the pipeline branch, each default off and output-identical:

  STRATA_REQ_TIMELINE   one `[strata] timeline:` line per request (serve/req_timeline.py)  - log only
  STRATA_GEN_LINE_CACHE the GEN line's id text reuses an earlier prompt's join              - the same bytes reach the engine
  STRATA_TCP_NODELAY    TCP_NODELAY on the HTTP connections                                 - the same response bytes

    python -m unittest serve.test_req_pipeline -v        (no GPU, no model)
"""
import json
import os
import random
import re
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import gen_line, req_timeline, server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parent.parent

# a fake `strata --serve`: writes every GEN line it receives (the bytes) to a file, answers with two tokens
FAKE = r'''import sys
log = sys.argv[sys.argv.index('--log') + 1]
print('READY 4096 stop', flush=True)
for raw in sys.stdin:
    line = raw.rstrip('\n')
    if line == 'QUIT':
        break
    if not line.startswith('GEN '):
        continue
    with open(log, 'ab') as f:
        f.write(raw.encode())
    print('RESUME 0', flush=True)
    print('PP 3 3 10 300.0', flush=True)
    print('REUSED 0', flush=True)
    print('T 101', flush=True)
    print('T 102', flush=True)
    print('DONE 2 3 10 5 stop 0 0 0', flush=True)
'''


class GenLineCache(unittest.TestCase):
    def test_the_text_is_the_full_join_for_any_sequence_of_prompts(self):
        rng = random.Random(5)
        cache = gen_line.GenLineCache(keep=3)
        convs = [[rng.randrange(150000) for _ in range(rng.randint(1, 40))] for _ in range(5)]
        reused_total = 0
        for step in range(600):
            c = rng.randrange(len(convs))
            action = rng.random()
            if action < 0.7:                                   # the conversation grows by append
                convs[c] = convs[c] + [rng.randrange(150000) for _ in range(rng.randint(0, 30))]
            elif action < 0.85 and len(convs[c]) > 2:          # a rewrite in the middle (the client edited the history)
                k = rng.randrange(1, len(convs[c]))
                convs[c] = convs[c][:k] + [rng.randrange(150000) for _ in range(rng.randint(1, 10))]
            ids = list(convs[c])
            self.assertEqual(cache.join(ids), gen_line.join_ids(ids), f"step {step}")
            reused_total += cache.last_reused
        self.assertGreater(reused_total, 0, "the cache was never used")

    def test_empty_equal_and_shorter_prompts(self):
        cache = gen_line.GenLineCache()
        self.assertEqual(cache.join([]), "")
        self.assertEqual(cache.join([1, 2, 3]), "1,2,3")
        self.assertEqual(cache.join([1, 2, 3]), "1,2,3")        # the same prompt again
        self.assertEqual(cache.last_reused, 3)
        self.assertEqual(cache.join([1, 2]), "1,2")              # a shorter one is not an extension
        self.assertEqual(cache.last_reused, 0)
        self.assertEqual(cache.join([1, 2, 3, 4]), "1,2,3,4")
        self.assertEqual(cache.join((9, 8)), "9,8")              # a tuple

    def test_a_bad_id_stays_a_value_error_and_is_not_kept(self):
        cache = gen_line.GenLineCache()
        cache.join([1, 2, 3])
        with self.assertRaises(ValueError):
            cache.join([1, 2, 3, "x"])
        self.assertEqual(cache.join([1, 2, 3, 4]), "1,2,3,4")


class EngineLine(unittest.TestCase):
    """StrataEngine.generate on a fake process: the GEN line's bytes with and without the cache, and the timeline's stamps."""

    def engine(self, tmp):
        script = Path(tmp) / "engine.py"
        script.write_text(FAKE, encoding="utf-8")
        real_popen = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw)):
            eng = server.StrataEngine("strata", ["--log", str(Path(tmp) / "got.txt")])
        self.addCleanup(eng.close)
        return eng

    @staticmethod
    def tokens(eng, ids):
        return [t for t in eng.generate(ids, 8, {}, threading.Event()) if t is not None]   # (None: a prompt-progress heartbeat)

    def run_prompts(self, prompts):
        with tempfile.TemporaryDirectory() as tmp:
            eng = self.engine(tmp)
            for ids in prompts:
                self.assertEqual(self.tokens(eng, ids), [101, 102])
            return (Path(tmp) / "got.txt").read_bytes()

    def test_the_engine_gets_the_same_bytes_with_the_cache_on(self):
        rng = random.Random(3)
        base = [rng.randrange(150000) for _ in range(500)]
        prompts = [base, base + [7, 8, 9], [5, 6], base + [7, 8, 9, 10, 11] + [4] * 20, base[:100] + [1], base + [7, 8, 9, 10, 11] + [4] * 40]
        with mock.patch.object(gen_line, "ENABLED", False):
            off = self.run_prompts(prompts)
        with mock.patch.object(gen_line, "ENABLED", True):
            on = self.run_prompts(prompts)
        self.assertEqual(on, off)
        self.assertEqual(off.count(b"\n"), len(prompts))

    def test_the_timeline_line(self):
        printed = []
        with mock.patch.object(req_timeline, "ENABLED", True), mock.patch.object(gen_line, "ENABLED", False):
            with tempfile.TemporaryDirectory() as tmp:
                eng = self.engine(tmp)
                req_timeline.begin("/v1/chat/completions")
                req_timeline.mark("prepare0")
                req_timeline.mark("rendered")
                req_timeline.mark("encoded")
                self.assertEqual(self.tokens(eng, [1, 2, 3]), [101, 102])
                tl = req_timeline.current()
                for name in ("gen0", "gen_built", "gen_written", "e_first", "e_resume", "e_pp1", "e_reused", "e_t1", "e_done"):
                    self.assertIn(name, tl.marks, name)
                self.assertEqual(tl.ids, 3)
                line = req_timeline.emit(lambda s, **kw: printed.append(s))
        self.assertEqual(printed, [line])
        self.assertTrue(line.startswith("[strata] timeline: server req="))
        self.assertIn("ids=3", line)
        self.assertRegex(line, r"gen_join=\d+\.\d gen_write=\d+\.\d")
        self.assertRegex(line, r"write_to_first_engine_line=\d+\.\d to_resume=\d+\.\d to_pp1=\d+\.\d to_reused=\d+\.\d to_t1=\d+\.\d")
        self.assertIsNone(req_timeline.current(), "emit closes the timeline")

    def test_off_is_inert(self):
        with mock.patch.object(req_timeline, "ENABLED", False):
            req_timeline.begin("/x")
            req_timeline.mark("recv")
            self.assertIsNone(req_timeline.current())
            self.assertIsNone(req_timeline.emit())
            w = object()
            self.assertIs(req_timeline.wrap_writer(w), w)


class TimedWriterUnit(unittest.TestCase):
    def test_stamps_first_write_first_token_write_and_last_write_and_passes_the_bytes(self):
        class Sink:
            def __init__(self):
                self.data = b""

            def write(self, b):
                self.data += b
                return len(b)

            def flush(self):
                pass

        with mock.patch.object(req_timeline, "ENABLED", True):
            req_timeline.begin("/v1/messages")
            tl = req_timeline.current()
            sink = Sink()
            w = req_timeline.wrap_writer(sink)
            self.assertIsInstance(w, req_timeline.TimedWriter)
            w.write(b"role")
            self.assertNotIn("w_t1", tl.marks)
            req_timeline.engine_line("T 5")
            w.write(b"tok1")
            w.write(b"tok2")
            self.assertEqual(sink.data, b"roletok1tok2")
            self.assertEqual(tl.writes, 3)
            self.assertLessEqual(tl.marks["w_first"][0], tl.marks["w_t1"][0])
            self.assertLessEqual(tl.marks["w_t1"][0], tl.marks["w_last"][0])
            req_timeline.emit(lambda s, **kw: None)


class Http(unittest.TestCase):
    """A real HTTP round trip: the answer's bytes do not depend on the switches; TCP_NODELAY is set when asked."""

    def start(self, **env):
        with mock.patch.dict(os.environ, env):
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "hello there", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))   # (serve() already runs serve_forever on a thread)
        return httpd

    def post(self, httpd, body):
        data = json.dumps(body).encode()
        with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(data) + data)
            out = b""
            while True:
                piece = s.recv(65536)
                if not piece:
                    break
                out += piece
        return out

    @staticmethod
    def normal(raw):
        """The response with the per-request ids and clocks blanked."""
        text = raw.decode()
        text = re.sub(r'"id": ?"[^"]*"', '"id":"X"', text)
        text = re.sub(r'"created": ?\d+', '"created":0', text)
        text = re.sub(r"(?im)^(date|server): .*$", "", text)
        text = re.sub(r'"(first_engine_token_s|duration_s|prompt_ms|decode_ms|elapsed[a-z_]*)": ?[0-9.]+', r'"\1":0', text)
        return text

    def test_nodelay_default_is_the_socketserver_default(self):
        httpd = self.start()
        self.assertFalse(httpd.RequestHandlerClass.disable_nagle_algorithm)

    def test_nodelay_on_sets_the_option_and_the_stream_is_the_same(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "stream": True}
        plain = self.start()
        want = self.normal(self.post(plain, body))
        self.assertIn("data: [DONE]", want)
        fast = self.start(STRATA_TCP_NODELAY="1")
        self.assertTrue(fast.RequestHandlerClass.disable_nagle_algorithm)
        seen = []
        real = socket.socket.setsockopt

        def spy(sock, level, opt, *rest):
            seen.append((level, opt))
            return real(sock, level, opt, *rest)

        with mock.patch.object(socket.socket, "setsockopt", spy):
            got = self.normal(self.post(fast, body))
        self.assertIn((socket.IPPROTO_TCP, socket.TCP_NODELAY), seen)
        self.assertEqual(got, want)

    def test_the_timeline_switch_changes_no_response_byte(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "stream": True}
        httpd = self.start()
        with mock.patch.object(req_timeline, "ENABLED", False):
            want = self.normal(self.post(httpd, body))
        with mock.patch.object(req_timeline, "ENABLED", True):
            got = self.normal(self.post(httpd, body))
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
