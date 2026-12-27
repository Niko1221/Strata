"""serve/test_conversation_release.py - client conversation tags and release routes over a mock engine."""
import json
import queue
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate
from serve.server import (ByteTokenizer, ConvCacheLog, MockEngine, Service, StrataEngine, conversation_key_problem,
                          serve)

ROOT = Path(__file__).resolve().parents[1]
CTX = 1 << 16


class RecordingEngine(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_sampling = sampling
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class FakeProc:
    """Answers `RELEASE <key>` lines like the engine does: a known key is REL 1 <bytes>, an unknown one REL 0 0."""

    def __init__(self):
        self.sent = []
        self.known = {"agent-7": 4096}
        self.killed = False
        self.stdin = self

    def write(self, s):
        self.sent.append(s)
        cmd, _, key = s.strip().partition(" ")
        assert cmd == "RELEASE", s
        if key in self.known:
            self.owner.lines.put(f"REL 1 {self.known[key]}\n")
            del self.known[key]        # (the engine freed it: the next release of the key finds nothing)
        else:
            self.owner.lines.put("REL 0 0\n")

    def flush(self):
        pass

    def poll(self):
        return -9 if self.killed else None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return -9


class FakeEngine(StrataEngine):
    def __init__(self):
        super().__init__("strata", ["--max-context", str(CTX)], lazy=True)
        self.ended = False
        self.lines = queue.Queue()
        self.proc = FakeProc()
        self.proc.owner = self
        self.silence_s = 300.0


class KeyAndKeys(unittest.TestCase):
    def test_key_problem(self):
        self.assertIsNone(conversation_key_problem("agent-7"))
        self.assertIsNone(conversation_key_problem("a" * 128))
        self.assertIsNotNone(conversation_key_problem(None))
        self.assertIsNotNone(conversation_key_problem(""))
        self.assertIsNotNone(conversation_key_problem(5))
        self.assertIsNotNone(conversation_key_problem("a" * 129))
        self.assertIsNotNone(conversation_key_problem("has space"))
        self.assertIsNotNone(conversation_key_problem("tab\tkey"))
        self.assertIsNotNone(conversation_key_problem("café"))

    def test_sampling_keys_carry_the_tag(self):
        keys = StrataEngine.sampling_keys({"strata_conversation_key": "agent-7"})
        self.assertIn(" ckey=agent-7", keys)
        self.assertNotIn("ckey", StrataEngine.sampling_keys({}))
        self.assertNotIn("ckey", StrataEngine.sampling_keys({"strata_conversation_key": "agent-7"}, split=True))
        self.assertNotIn("ckey", StrataEngine.sampling_keys({"strata_conversation_key": "has space"}))


class ReleaseRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = FakeEngine()
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.engine.proc.known = {"agent-7": 4096}
        self.engine.proc.sent.clear()
        self.drain()

    def post(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body or {}).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def delete(self, path):
        req = urllib.request.Request(self.base + path, method="DELETE")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def drain(self):
        while not self.engine.lines.empty():
            self.engine.lines.get_nowait()

    def test_release_frees_a_tagged_conversation(self):
        self.drain()
        s, b = self.post("/v1/conversation/release", {"key": "agent-7"})
        self.assertEqual((s, b), (200, {"released": True, "bytes": 4096}))
        self.assertEqual(self.engine.proc.sent[-1], "RELEASE agent-7\n")

    def test_release_is_idempotent(self):
        self.drain()
        s, b = self.post("/v1/conversation/release", {"key": "agent-7"})
        self.assertEqual((s, b), (200, {"released": True, "bytes": 4096}))
        s, b = self.post("/v1/conversation/release", {"key": "agent-7"})     # already released: not an error
        self.assertEqual((s, b), (200, {"released": False, "bytes": 0}))
        s, b = self.post("/v1/conversation/release", {"key": "never-parked"})
        self.assertEqual((s, b), (200, {"released": False, "bytes": 0}))

    def test_delete_route(self):
        self.drain()
        s, b = self.delete("/v1/conversation/agent-7")
        self.assertEqual((s, b), (200, {"released": True, "bytes": 4096}))
        self.assertEqual(self.engine.proc.sent[-1], "RELEASE agent-7\n")
        s, b = self.delete("/v1/conversation/never-parked")
        self.assertEqual((s, b), (200, {"released": False, "bytes": 0}))

    def test_release_needs_a_key(self):
        for s, b in (self.post("/v1/conversation/release", {}),
                     self.post("/v1/conversation/release", {"key": ""}),
                     self.post("/v1/conversation/release", {"key": "has space"}),
                     self.delete("/v1/conversation/has%20space")):
            self.assertEqual(s, 400, b)
            self.assertIn("key", b["error"]["message"])

    def test_delete_of_anything_else_is_404(self):
        s, b = self.delete("/v1/models/m")
        self.assertEqual(s, 404)


class ChatTag(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = RecordingEngine(cls.tok, "ok", max_context=CTX)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def chat(self, headers=None, **body):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], **body}).encode(),
            headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_header_tags_the_request(self):
        s, b = self.chat(headers={"X-Strata-Conversation-Key": "agent-7"})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.last_sampling.get("strata_conversation_key"), "agent-7")

    def test_body_field_tags_the_request(self):
        s, b = self.chat(strata_conversation_key="agent-8")
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.last_sampling.get("strata_conversation_key"), "agent-8")

    def test_body_field_wins_over_the_header(self):
        s, b = self.chat(headers={"X-Strata-Conversation-Key": "agent-7"}, strata_conversation_key="agent-8")
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.last_sampling.get("strata_conversation_key"), "agent-8")

    def test_an_untagged_request_carries_no_tag(self):
        s, b = self.chat()
        self.assertEqual(s, 200, b)
        self.assertNotIn("strata_conversation_key", self.engine.last_sampling or {})

    def test_tagged_then_untagged_requests_do_not_leak_tag(self):
        s, b = self.chat(headers={"X-Strata-Conversation-Key": "agent"})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.last_sampling.get("strata_conversation_key"), "agent")
        for _ in range(2):
            s, b = self.chat()
            self.assertEqual(s, 200, b)
            self.assertNotIn("strata_conversation_key", self.engine.last_sampling or {})

    def test_a_bad_tag_is_a_400(self):
        s, b = self.chat(headers={"X-Strata-Conversation-Key": "has space"})
        self.assertEqual(s, 400, b)
        self.assertIn("strata_conversation_key", b["error"]["message"])


class MetricsLog(unittest.TestCase):
    def test_released_lines_update_the_card(self):
        log = ConvCacheLog()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "engine.log")
            path.write_text(
                "strata serve: conversation cache: parked 100 tokens in 1.0 ms; parked=1 bytes=2048 evictions=0 "
                "snapshot_bytes=2048 reused_kv_bytes=0\n"
                "strata serve: conversation cache: released the client conversation (2048 bytes); parked=0 bytes=0\n",
                encoding="utf-8")
            st = log.poll(str(path), 0)
            self.assertEqual((st["parked"], st["bytes"]), (0, 0))
            path.write_text(
                "strata serve: conversation cache: parked 100 tokens in 1.0 ms; parked=1 bytes=2048 evictions=0 "
                "snapshot_bytes=2048 reused_kv_bytes=0\n"
                "strata serve: conversation cache: released 1 replaced conversation of the same client key "
                "(512 bytes); parked=1 bytes=1536\n", encoding="utf-8")
            log2 = ConvCacheLog()
            st = log2.poll(str(path), 0)
            self.assertEqual((st["parked"], st["bytes"]), (1, 1536))


if __name__ == "__main__":
    unittest.main()
