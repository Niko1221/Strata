"""Qwen4 on strata-q4-lite with batch slots ("parallel" 2 or more): the reuse check (Service._q4s_splice) sees what each slot holds.

With slots StrataEngine.generate hands every request to generate_batched, so the single-request record (q4s_resident) is never written and the check
found nothing (reported on #7966 with "parallel": 2).  generate_batched now records each slot's stream (_slot_hold: slot_held and the last token, which
the engine holds but has not fed), the solo path's (slot 0) too, and _q4s_splice checks the prompt against every slot and keeps the one it continues
furthest.  The fake batch engine of serve.test_parallel runs behind the real StrataEngine; no GPU, no tokenizer.

    python -m unittest serve.test_qwen4_slots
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


_REUSE = None


def setUpModule():          # the reuse check is opt-in (server.qwen4_reuse_on): on for these tests, as it was before the switch
    global _REUSE
    from unittest import mock as _mock
    _REUSE = _mock.patch.dict("os.environ", {"STRATA_QWEN4_REUSE": "1"})
    _REUSE.start()


def tearDownModule():
    _REUSE.stop()
from serve.test_parallel import FAKE_BATCH  # noqa: E402
from serve.test_qwen4_resident import A, E, HEAD, NL, REPLY, RESULT, SENT, S, T, TE, FakeTok, w  # noqa: E402

REPLY_OK = list(b"ok, done.") + [257]
LONG_HEAD = [S, 7] + w(*(f"rule {i}." for i in range(20))) + [E, NL, S, 8] + w("read it") + [E, NL, S, A, T]   # (system, user: longer than Q4S_RETRY_SLACK)          # the fake engine's reply: "ok, done." then <|im_end|> (257)


class SlotEngine:
    """An engine with batch slots as _q4s_splice sees it: q4s, `batch`, and what each slot holds (_slot_streams)."""
    q4s_engine = True
    max_context = 262144
    q4s_resident = None

    def __init__(self, *streams):
        self.batch = max(2, len(streams))
        self.streams = [(b, list(s)) for b, s in enumerate(streams) if s]

    def _slot_streams(self):
        return [(b, list(s)) for b, s in self.streams]


class Splice(unittest.TestCase):
    def svc(self, engine):
        svc = object.__new__(server.Service)
        svc.family, svc.tok, svc.engine = "qwen4", FakeTok(), engine
        return svc

    def test_the_slot_that_holds_the_conversation_is_used(self):
        other = HEAD[:3] + w("another chat") + [E]
        eng = SlotEngine(other, HEAD + REPLY)
        self.assertEqual(self.svc(eng)._q4s_resume_ids(HEAD + SENT + RESULT, {}), HEAD + REPLY + RESULT)
        self.assertTrue(eng.q4s_why[1].startswith("slot 1: 1 reply turn(s) put back"), eng.q4s_why)

    def test_the_longest_stream_wins_when_several_are_continued(self):
        first = HEAD + REPLY                         # an older turn of the same conversation
        later = HEAD + REPLY + RESULT + w("ok.") + [E]
        prompt = HEAD + SENT + RESULT + w("ok.") + [E, NL, S, A, T]
        eng = SlotEngine(first, later)
        out = self.svc(eng)._q4s_resume_ids(prompt, {})
        self.assertEqual(out, later + prompt[len(HEAD + SENT + RESULT + w("ok.") + [E]):])
        self.assertTrue(eng.q4s_why[1].startswith("slot 1:"), eng.q4s_why)

    def test_no_slot_holds_anything(self):
        eng = SlotEngine()
        prompt = HEAD + SENT + RESULT
        self.assertIs(self.svc(eng)._q4s_resume_ids(prompt, {}), prompt)
        self.assertEqual(eng.q4s_why[1], "nothing held in any batch slot")

    def test_no_slot_continues_it_names_the_closest(self):
        eng = SlotEngine(HEAD[:2] + w("x y") + [E], HEAD + w("I", " edited it.") + [TE] + w("other") + [E])
        prompt = HEAD + SENT + RESULT
        self.assertIs(self.svc(eng)._q4s_resume_ids(prompt, {}), prompt)
        self.assertTrue(eng.q4s_why[1].startswith("slot 1: they part at"), eng.q4s_why)

    def test_a_request_sent_again_says_the_engine_cannot_go_back(self):
        # the engine answered HEAD (and kept its reply); the client sends HEAD again (a retry after a cancel): it cannot rewind to HEAD's end
        eng = SlotEngine(LONG_HEAD + REPLY)
        self.assertIs(self.svc(eng)._q4s_resume_ids(LONG_HEAD, {}), LONG_HEAD)
        self.assertIn("the same request sent again", eng.q4s_why[1])
        eng = SlotEngine(HEAD + REPLY)                                  # a prompt of Q4S_RETRY_SLACK tokens or fewer: too short to tell
        self.svc(eng)._q4s_resume_ids(HEAD, {})
        self.assertNotIn("sent again", eng.q4s_why[1])

    def test_the_single_request_loop_says_it_too(self):
        class Single:
            q4s_engine, max_context, batch = True, 262144, 0

            def __init__(self):
                self.proc = object()
                self.q4s_resident = (self.proc, LONG_HEAD + REPLY)
        eng = Single()
        self.assertIs(self.svc(eng)._q4s_resume_ids(LONG_HEAD, {}), LONG_HEAD)
        self.assertIn("the same request sent again", eng.q4s_why[1])
        self.assertFalse(eng.q4s_why[1].startswith("slot"))


class SlotTables(unittest.TestCase):
    """_slot_hold writes a slot's stream; _slot_streams gives back only those nothing has changed since."""

    def engine(self, n=2):
        eng = object.__new__(server.StrataEngine)
        eng.slot_cv = threading.Condition()
        eng.slot_held = [[] for _ in range(n)]
        eng.slot_last = [None] * n
        return eng

    def test_a_stream_comes_back_whole(self):
        eng = self.engine()
        eng._slot_hold(eng.slot_held, eng.slot_last, 1, [1, 2, 3, 4])
        self.assertEqual(eng.slot_held[1], [1, 2, 3])                 # as before: all but the last token
        self.assertEqual(eng._slot_streams(), [(1, [1, 2, 3, 4])])

    def test_slot_held_set_elsewhere_drops_the_stream(self):
        eng = self.engine()
        eng._slot_hold(eng.slot_held, eng.slot_last, 0, [1, 2, 3])
        eng.slot_held[0] = []                                          # an admission clears it
        self.assertEqual(eng._slot_streams(), [])
        eng._slot_hold(eng.slot_held, eng.slot_last, 0, [1, 2, 3])
        eng.slot_held[0] = [1, 2]                                      # a read that gave way (BYIELD): the part read, no last token known
        self.assertEqual(eng._slot_streams(), [])

    def test_an_empty_stream_holds_nothing(self):
        eng = self.engine()
        eng._slot_hold(eng.slot_held, eng.slot_last, 0, [7])
        self.assertEqual((eng.slot_held[0], eng.slot_last[0], eng._slot_streams()), ([], None, []))
        eng._slot_hold(eng.slot_held, eng.slot_last, 5, [1, 2])        # a slot the engine no longer has: nothing
        self.assertEqual(eng._slot_streams(), [])


class Batched(unittest.TestCase):
    """The real StrataEngine with two batch slots, the fake engine behind it, marked strata-q4-lite."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_strata.py"
        script.write_text(FAKE_BATCH, encoding="utf-8")
        self.logfile = Path(self.tmp.name) / "engine.log"
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = server.StrataEngine("strata", ["--batch", "2"], log=str(self.logfile))
        self.eng.q4s_engine = True
        self.assertEqual(self.eng.batch, 2)

    def tearDown(self):
        self.eng.unload()
        self.tmp.cleanup()

    def run_one(self, ids, max_new=64):
        return [t for t in self.eng.generate(list(ids), max_new, {}, threading.Event()) if t is not None]

    def log_lines(self):
        self.eng.log.flush()
        return [x for x in self.logfile.read_text(encoding="utf-8", errors="replace").splitlines() if "qwen4 reuse:" in x]

    def test_a_request_alone_leaves_its_stream_in_slot_0(self):
        prompt = list(b"hello there")
        got = self.run_one(prompt)
        self.assertEqual(got, REPLY_OK)
        self.assertEqual(self.eng._slot_streams(), [(0, prompt + REPLY_OK)])
        self.assertEqual(self.eng.slot_held[0], prompt + REPLY_OK[:-1])   # pick_slot sees it too
        lines = self.log_lines()
        self.assertEqual(len(lines), 1, lines)
        self.assertIn(f"of {len(prompt)} prompt tokens resumed", lines[0])
        self.assertIn(f"{len(REPLY_OK)} made", lines[0])

    def test_the_reason_decided_for_the_request_is_its_own(self):
        prompt = list(b"hello again")
        self.eng.q4s_why = (len(prompt), "slot 0: extends what is held")
        self.run_one(prompt)
        self.assertIn("slot 0: extends what is held", self.log_lines()[-1])
        seen = {}
        t = threading.Thread(target=lambda: seen.setdefault("why", self.eng.q4s_why))
        self.eng.q4s_why = (5, "this thread's")
        t.start()
        t.join()
        self.assertIsNone(seen["why"])                                 # another request's thread does not see it

    def test_a_consumer_that_stops_keeps_what_the_engine_made_after_the_stop(self):
        prompt = list(b"LONGREPLY please")
        gen = self.eng.generate(prompt, 64, {}, threading.Event())
        first = [t for t in (next(gen) for _ in range(6)) if t is not None]
        gen.close()                                                    # STOP: the engine's tokens up to its DONE are read in `finally`
        streams = self.eng._slot_streams()
        self.assertEqual([b for b, _ in streams], [0])
        held = streams[0][1]
        self.assertEqual(held[:len(prompt) + len(first)], prompt + first)
        full = prompt + list(b"ok, " + b"la " * 15 + b"done.") + [257]
        self.assertEqual(held, full[:len(held)])                         # every token it made, in order, none missing in between
        self.assertGreaterEqual(len(held), len(prompt) + len(first))

    def test_a_request_in_a_batch_slot_records_that_slot(self):
        out = {}

        def go(k, ids):
            out[k] = self.run_one(ids)
        a = threading.Thread(target=go, args=("a", list(b"LONGREPLY please")))
        a.start()
        time.sleep(0.15)
        go("b", list(b"second one"))                                     # the engine is busy with the first: a batch slot
        a.join(30)
        deadline = time.time() + 5
        while time.time() < deadline and len(self.eng._slot_streams()) < 1:
            time.sleep(0.05)
        streams = dict(self.eng._slot_streams())
        self.assertTrue(any(s == list(b"second one") + REPLY_OK for s in streams.values()), streams)

    def test_a_picture_request_leaves_slot_0_empty(self):
        self.eng.q4s = True                                              # (the server's flag for Qwen4 on strata-q4-lite: a picture request is solo)
        self.run_one(list(b"look at this"))
        self.assertEqual(len(self.eng._slot_streams()), 1)
        list(self.eng.generate(list(b"look at this"), 64, {"strata_hy4_images": ["a.png"]}, threading.Event()))
        self.assertEqual(self.eng._slot_streams(), [])


class Off(Batched):
    """STRATA_QWEN4_REUSE unset (the default): nothing of the reuse check runs - no splice, no slot record, no log line, the prompt as the client's."""

    def setUp(self):
        self._off = mock.patch.dict("os.environ", {"STRATA_QWEN4_REUSE": ""})
        self._off.start()
        self.addCleanup(self._off.stop)
        super().setUp()

    def test_nothing_is_recorded_or_logged(self):
        self.assertFalse(server.qwen4_reuse_on())
        prompt = list(b"hello there")
        self.assertEqual(self.run_one(prompt), REPLY_OK)
        self.assertEqual(self.eng._slot_streams(), [])
        self.assertEqual(self.eng.slot_held[0], [])                      # as upstream: the solo path records nothing for strata-q4-lite
        self.assertEqual(self.log_lines(), [])

    def test_the_prompt_is_the_clients(self):
        svc = object.__new__(server.Service)
        svc.family, svc.tok, svc.engine = "qwen4", FakeTok(), SlotEngine(HEAD + REPLY)
        prompt = HEAD + SENT + RESULT
        self.assertIs(svc._q4s_resume_ids(prompt, {}), prompt)
        self.assertIsNone(svc.engine.__dict__.get("q4s_why"))

    # (the Batched tests need the switch on)
    test_a_request_alone_leaves_its_stream_in_slot_0 = None
    test_the_reason_decided_for_the_request_is_its_own = None
    test_a_consumer_that_stops_keeps_what_the_engine_made_after_the_stop = None
    test_a_request_in_a_batch_slot_records_that_slot = None
    test_a_picture_request_leaves_slot_0_empty = None


if __name__ == "__main__":
    unittest.main()
