"""Qwen4 pictures on strata-q4-lite with --parallel N: the engine reads a picture request only as the single request (GEN, image= keys) while no slot runs, and answers a BGEN with image keys with
`ERR image: ...`, which the client got as an HTTP 400.  The server makes such a request wait for the running ones, and lets it finish once it runs.

A fake engine with q4_serve_batch.hpp's rules runs behind the real StrataEngine (no GPU).

    python -m pytest serve/test_qwen4_picture_queue.py
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server  # noqa: E402

EOS = 257
REPLY = list(range(100, 112)) + [EOS]         # every full reply; a prompt that ends with a part of it gets the rest
FAKE = r'''import queue, sys, threading, time
EOS, REPLY = 257, list(range(100, 112)) + [257]
log = open(sys.argv[sys.argv.index("--log") + 1], "a")
lines, stop = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        stop.set() if l == "STOP" else lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
def say(x): print(x, flush=True)
def rest(ids):
    return REPLY[max(k for k in range(len(REPLY)) if k == 0 or ids[-k:] == REPLY[:k]):]
say("INFO engine=strata-q4-lite-serve-0 images=1 image_solo=1 loop=0 batch_slots=2")
say("READY 4096 stop")
active = {}
while True:
    try:
        l = lines.get(block=not active)
    except queue.Empty:
        l = ""
    if l is None:
        break
    if l:
        log.write(l + "\n"); log.flush()
        p = l.split()
        if p[0] == "GEN":
            if active:
                say("ERR GEN: batch slots busy")
                continue
            stop.clear()
            ids = [int(x) for x in p[-1].split(",")]
            say(f"PP {len(ids)} {len(ids)} 1 1000.0")
            made, fin = 0, "length"
            for t in rest(ids):
                say(f"T {t}"); made += 1
                if t == EOS: fin = "stop"; break
                if stop.is_set(): fin = "cancel"; break
                if made >= int(p[1]): break
                time.sleep(0.03)
            say("STAT decode_tps=1 prefill_tps=1")
            say(f"DONE {made} {len(ids)} 1.0 1.0 {fin} 0 0 0 0 0")
        elif p[0] == "BGEN":
            if any(x.startswith("image=") for x in p):
                say("ERR image: a picture request runs as a single request (GEN) while no other request is running")
                continue
            k, ids = int(p[1]), [int(x) for x in p[-1].split(",")]
            r = rest(ids)
            say(f"PP {len(ids)} {len(ids)} 1 1000.0")
            say(f"T {r[0]}")
            say("STAT decode_tps=0 prefill_tps=1")
            go = r[0] != EOS
            say(f"DONE 1 {len(ids)} 1.0 0.0 {'length' if go else 'stop'} 0 0 0 0 0")
            say(f"BADM {k} {int(go)}")
            if go: active[k] = [r[1:], 1]
        elif p[0] == "BSTOP" and int(p[1]) in active:
            say(f"BDONE {p[1]} {active.pop(int(p[1]))[1]} cancel 1.0")
    for k in sorted(active):
        t = active[k][0].pop(0)
        active[k][1] += 1
        say(f"BT {k} {t}")
        if t == EOS:
            say(f"BDONE {k} {active.pop(k)[1]} stop 1.0")
    if active: time.sleep(0.03)
'''
PICTURE = {"strata_hy4_images": ["/tmp/a.png"]}


class PictureQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        fake, self.log = Path(self.tmp.name) / "fake.py", Path(self.tmp.name) / "lines.txt"
        fake.write_text(FAKE, encoding="utf-8")
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(fake), *cmd[1:]], **kw)):
            self.engine = server.StrataEngine("strata-q4-lite", ["--parallel", "2", "--log", str(self.log)])
        self.addCleanup(self.engine.unload)
        self.assertTrue(self.engine.q4s_engine)

    def request(self, ids, sampling=None, cancel=None):
        """The request in a thread: its tokens, the error, when the first token came and when it ended."""
        r = {"out": [], "error": None, "first": None, "end": None, "cancel": cancel or threading.Event()}

        def run():
            try:
                for t in self.engine.generate_batched(ids, 64, sampling or {}, r["cancel"]):
                    if t is not None:
                        r["first"] = r["first"] or time.monotonic()
                        r["out"].append(t)
            except Exception as e:                # noqa: BLE001 - the test looks at it
                r["error"] = e
            r["end"] = time.monotonic()
        r["thread"] = threading.Thread(target=run, daemon=True)
        r["thread"].start()
        return r

    def until(self, what, seconds=10):
        t0 = time.monotonic()
        while not what():
            self.assertLess(time.monotonic() - t0, seconds, "timed out")
            time.sleep(0.005)

    def finish(self, *requests):
        for r in requests:
            r["thread"].join(15)
            self.assertFalse(r["thread"].is_alive(), "a request hangs")

    def sent(self, word):
        return [x for x in self.log.read_text(encoding="utf-8").splitlines() if x.startswith(word + " ")]

    def test_a_picture_request_waits_for_the_running_ones(self):
        a = self.request([1, 2, 3])
        self.until(lambda: a["out"])
        b = self.request([4, 5, 6])               # (the first one moves to a slot)
        self.until(lambda: b["out"])
        pic = self.request([7, 8, 9], PICTURE)
        self.finish(a, b, pic)
        self.assertEqual([r["error"] for r in (a, b, pic)], [None] * 3)
        self.assertEqual([r["out"] for r in (a, b, pic)], [REPLY] * 3)
        self.assertGreaterEqual(pic["first"], max(a["end"], b["end"]) - 0.1)
        self.assertFalse([x for x in self.sent("BGEN") if "image=" in x])

    def test_a_request_that_arrives_during_a_picture_request_waits(self):
        pic = self.request([7, 8, 9], PICTURE)
        self.until(lambda: pic["out"])
        a = self.request([1, 2, 3])
        self.finish(pic, a)
        self.assertEqual([r["error"] for r in (pic, a)], [None, None])
        self.assertEqual([r["out"] for r in (pic, a)], [REPLY, REPLY])
        self.assertEqual(len([x for x in self.sent("GEN") if "image=" in x]), 1)      # read once, never stopped for the other one

    def test_a_waiting_picture_request_can_be_cancelled(self):
        a, b = self.request([1, 2, 3]), self.request([4, 5, 6])
        self.until(lambda: a["out"] and b["out"])
        pic = self.request([7, 8, 9], PICTURE)
        time.sleep(0.05)
        pic["cancel"].set()
        self.finish(a, b, pic)
        self.assertEqual((pic["error"], pic["out"]), (None, []))
        self.assertFalse([x for x in self.sent("GEN") + self.sent("BGEN") if "image=" in x])
        later = self.request([1, 2, 3])           # and the engine is in step
        self.finish(later)
        self.assertEqual(later["out"], REPLY)

    def test_two_picture_requests_run_one_after_the_other(self):
        p1, p2 = self.request([7, 8, 9], PICTURE), self.request([17, 18, 19], PICTURE)
        self.finish(p1, p2)
        self.assertEqual([r["error"] for r in (p1, p2)], [None, None])
        self.assertEqual([r["out"] for r in (p1, p2)], [REPLY, REPLY])

    def test_text_requests_still_share_the_slots(self):
        a = self.request([1, 2, 3])
        self.until(lambda: a["out"])
        b = self.request([4, 5, 6])
        self.finish(a, b)
        self.assertEqual([r["out"] for r in (a, b)], [REPLY, REPLY])
        self.assertTrue(self.sent("BGEN"))        # the first one gave way and went on in a slot, as before


if __name__ == "__main__":
    unittest.main()
