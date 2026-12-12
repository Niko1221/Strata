"""POST /slots/{id}?action=save|restore on strata-q4-lite (Qwen4's .strata builds): one slot (SAVE / RESTORE) and --parallel (BSAVE / BRESTORE, /slots/auto).  A stand-in
for the engine's lines; the engine itself: engine/tests/q4lite/q4_slot_files_client.py.

    python -m pytest serve/test_qwen4_slot_files.py
"""
from __future__ import annotations

import json
import os
import queue
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402

IDS = list(range(100, 140))


def slot_file(ids=IDS, sig=b"q4slot model=m/1", n=None) -> bytes:
    n = len(ids) if n is None else n
    return b"Q4SLOT01" + struct.pack("<II", 1, len(sig)) + sig + struct.pack("<i", n) + struct.pack(f"<{len(ids)}i", *ids) + b"state"


class FakeProc:
    """The engine's side of the lines: writes a slot file on SAVE, checks nothing on RESTORE; `refuse` answers SERR."""

    def __init__(self, engine):
        self.engine, self.stdin, self.sent, self.refuse = engine, self, [], None

    def write(self, s):
        self.sent.append(s.rstrip("\n"))
        verb, _, rest = s.rstrip("\n").partition(" ")
        path = rest.split(" ", 1)[1] if verb.startswith("B") else rest
        if self.refuse:
            self.engine.lines.put(f"SERR {self.refuse} 0 no\n")
        elif verb.endswith("SAVE"):
            Path(path).write_bytes(slot_file())
            self.engine.lines.put("SAVED 40 1234 1.5\n")
        else:
            self.engine.lines.put("RESTORED 40 1234 2.5\n")

    def flush(self):
        pass

    def poll(self):
        return None

    def kill(self):
        pass

    def wait(self, timeout=None):
        return 0


class FakeEngine(StrataEngine):
    def __init__(self, slots: int, files: bool = True):
        super().__init__("strata-q4-lite", ["--model", "m.strata", "--max-ctx", "4096"], lazy=True)
        self.max_context = 4096
        self.unloaded, self.ended = False, False
        self.lines = queue.Queue()
        self.info = {"slot_files": "1"} if files else {}
        self.proc = FakeProc(self)
        if slots > 1:
            self.batch = slots
            self.slot_cv = threading.Condition()
            self.slot_busy, self.slot_claims = [False] * slots, set()
            self.slot_held, self.slot_prompt = [[] for _ in range(slots)], [[] for _ in range(slots)]
            self.slot_used = [0.0] * slots
            self.slot_order, self.slot_group, self.slot_groups, self.slot_gs = list(range(slots)), [0] * slots, 1, 0


class SlotFiles(unittest.TestCase):
    def start(self, slots, files=True):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.engine = FakeEngine(slots, files)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(TERMINAL / "serve" / "chat_template.jinja"))
        self.svc.slot_save_path = d.name
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, slot, action, name="a.bin"):
        req = urllib.request.Request(f"{self.base}/slots/{slot}?action={action}", data=json.dumps({"filename": name}).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def sent(self):
        return [" ".join(s.split(" ")[:2]) if s.startswith("B") else s.split(" ")[0] for s in self.engine.proc.sent]

    def test_one_slot_uses_the_plain_lines(self):
        self.start(1)
        for slot in ("0", "auto"):
            self.assertEqual(self.post(slot, "save")[0], 200)
            s, b = self.post(slot, "restore")
            self.assertEqual((s, b["id_slot"], b["n_restored"]), (200, 0, 40))
        self.assertEqual(self.sent(), ["SAVE", "RESTORE"] * 2)
        self.assertEqual(self.post("1", "save")[0], 400)

    def test_an_engine_without_slot_files_is_never_sent_the_line(self):
        for slots in (1, 2):
            with self.subTest(slots=slots):
                self.start(slots, files=False)
                self.assertEqual(self.post("0", "save")[0], 501)
                self.assertEqual(self.engine.proc.sent, [])
                self.assertFalse(self.engine.ended)

    def test_a_named_slot(self):
        self.start(3)
        s, b = self.post("2", "save")
        self.assertEqual((s, b["id_slot"], b["n_saved"]), (200, 2, 40))
        s, b = self.post("1", "restore")
        self.assertEqual((s, b["id_slot"]), (200, 1))
        self.assertEqual(self.sent(), ["BSAVE 2", "BRESTORE 1"])
        self.assertEqual(self.engine.slot_held[1], IDS)                       # the next turn finds its slot
        self.assertEqual(self.engine.slot_busy, [False] * 3)
        self.assertEqual(self.engine.slot_claims, set())
        for slot in ("3", "-1", "x", ""):
            self.assertIn(self.post(slot, "save")[0], (400, 404), slot)
        self.assertEqual(len(self.engine.proc.sent), 2)

    def test_auto_saves_the_last_requests_slot_and_restores_into_slot_0(self):
        self.start(2)
        self.engine.last_slot = 1
        self.assertEqual(self.post("auto", "save")[1]["id_slot"], 1)
        self.assertEqual(self.post("auto", "restore")[1]["id_slot"], 0)
        self.engine.slot_busy[0] = True
        self.assertEqual(self.post("auto", "restore")[1]["id_slot"], 1)        # slot 0 answers a request: the free one
        self.assertEqual(self.sent(), ["BSAVE 1", "BRESTORE 0", "BRESTORE 1"])
        self.assertEqual(self.engine.slot_busy, [True, False])

    def test_a_busy_slot_is_503_and_stays_busy(self):
        self.start(2)
        self.post("0", "save")
        self.engine.proc.sent.clear()
        self.engine.slot_busy = [True, True]
        for slot, action in (("0", "save"), ("1", "restore"), ("auto", "save"), ("auto", "restore")):
            self.assertEqual(self.post(slot, action)[0], 503, (slot, action))
        self.assertEqual(self.engine.proc.sent, [])
        self.assertEqual(self.engine.slot_busy, [True, True])

    def test_a_refusal_frees_the_slot(self):
        self.start(2)
        self.post("0", "save")
        self.engine.slot_held[1] = [1, 2, 3]
        for kind, code in (("invalid", 400), ("storage", 507), ("memory", 503), ("io", 500)):
            self.engine.proc.refuse = kind
            self.assertEqual(self.post("1", "restore")[0], code)
            self.assertEqual(self.engine.slot_held[1], [])                     # the engine emptied it
            self.assertEqual(self.engine.slot_busy, [False, False])
        self.engine.slot_held[1] = [1, 2, 3]
        self.assertEqual(self.post("1", "save")[0], 500)
        self.assertEqual(self.engine.slot_held[1], [1, 2, 3])                  # a failed save changes nothing

    def test_a_file_that_is_not_a_slot_file_never_reaches_the_engine(self):
        self.start(2)
        for name, data in {"empty": b"", "other": b"x" * 64, "cut": slot_file()[:60], "sig": b"Q4SLOT01" + struct.pack("<II", 1, 1 << 31), "none": slot_file([]),
                           "huge": slot_file(n=0x7FFFFFFF), "negative": slot_file(n=-1), "too long": slot_file([5] * 4096)}.items():
            (self.dir / "bad.bin").write_bytes(data)
            self.assertEqual(self.post("1", "restore", "bad.bin")[0], 400, name)
        self.assertEqual(self.post("1", "restore", "nope.bin")[0], 404)
        self.assertEqual(self.engine.proc.sent, [])

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "POSIX only")
    def test_a_link_is_not_followed(self):
        self.start(2)
        (self.dir / "real.bin").write_bytes(slot_file())
        (self.dir / "link.bin").symlink_to(self.dir / "real.bin")
        self.assertEqual(self.post("1", "restore", "link.bin")[0], 400)
        self.assertEqual(self.engine.proc.sent, [])


if __name__ == "__main__":
    unittest.main()
