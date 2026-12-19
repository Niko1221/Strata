"""serve/test_session_stream_slots.py - the STRATA_SESSION_STREAM path rides the SAVE/RESTORE exchange
(mock engine: no GPU, no pack).

    python -m unittest serve.test_session_stream_slots -v

The engine side of the hatch (STRATA_SESSION_STREAM=0 reproducing the whole-image path byte-identically)
is pinned by the CPU conversation family — the whole-image path's bytes are unchanged there.  What this
file pins is the SERVE side's contract around the path marker: the RESTORED line's 5th field ("stream")
parses into the result; the whole-image 4-field line stays exactly today's exchange; an unknown marker
is out of step (the engine is ended); the load-time restore (images.restore_session — the pair2 moment)
rides the streaming path and stays graceful on refusal; and a refusal whose reason carries the
streaming suffix parses through the existing SERR vocabulary (SessionRefused — the ladder's reason
handling pairs with exactly this class).
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.images import restore_session  # noqa: E402
from serve.server import EngineDied, SessionRefused  # noqa: E402
from serve.test_slots import FakeEngine  # noqa: E402

STREAM_RESTORE = "RESTORED 62993 1234 560.2 stream\n"
WHOLE_RESTORE = "RESTORED 62993 1234 560.2\n"
# the refusal the ladder saw tonight (pair2's load-time moment), with the streaming suffix the
# streaming branch's RAM ladder marks its path with
STREAM_REFUSAL = ("SERR memory 0 session file: /s.bin: not enough RAM to read it (341 MiB plus a floor of "
                  "512 MiB needed, 690 MiB available, streaming staging)\n")


class _Svc:
    """The slice of Service that restore_session touches."""

    def __init__(self, engine, path):
        self.engine = engine
        self.restore_after_load = path


class StreamSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def setUp(self):
        self.engine = FakeEngine()
        self.engine.silence_s = 300.0
        self.path = str(Path(self.dir.name, "s.bin"))

    def test_save_then_restore_rides_the_streaming_path(self):
        # the default FakeProc answers SAVE with the file + SAVED; the scripted RESTORE carries the
        # marker the engine's streaming branch prints
        r = self.engine.session_file("save", self.path)
        self.assertEqual((r["tokens"], r["bytes"]), (62993, 1234))
        self.engine.script = [STREAM_RESTORE]
        r = self.engine.session_file("restore", self.path)
        self.assertEqual(r, {"tokens": 62993, "bytes": 1234, "ms": 560.2, "stream": True})

    def test_the_whole_image_line_stays_the_exact_exchange(self):
        # STRATA_SESSION_STREAM=0: the engine prints today's 4-field line; the result carries no marker
        self.engine.script = [WHOLE_RESTORE]
        r = self.engine.session_file("restore", self.path)
        self.assertEqual(r, {"tokens": 62993, "bytes": 1234, "ms": 560.2})
        self.assertNotIn("stream", r)

    def test_an_unknown_marker_is_out_of_step(self):
        # the exchange's vocabulary is strict: a marker neither side knows ends the engine
        self.engine.script = ["RESTORED 62993 1234 560.2 bogus\n"]
        with self.assertRaises(EngineDied):
            self.engine.session_file("restore", self.path)

    def test_the_load_time_restore_rides_the_streaming_path(self):
        # images.restore_session: the conversation an image job saved comes back through the streaming path
        Path(self.path).write_bytes(b"x" * 10)
        self.engine.script = [STREAM_RESTORE]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            restore_session(_Svc(self.engine, self.path))
        self.assertIn("is back", out.getvalue())
        self.assertFalse(Path(self.path).exists())   # consumed

    def test_the_load_time_restore_refusal_stays_graceful(self):
        # the pair2 moment, with the bounded need: the refusal parses, the engine runs, the file goes
        Path(self.path).write_bytes(b"x" * 10)
        self.engine.script = [STREAM_REFUSAL]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            restore_session(_Svc(self.engine, self.path))
        self.assertIn("was not restored", out.getvalue())
        self.assertIn("streaming staging", out.getvalue())
        self.assertFalse(Path(self.path).exists())
        self.assertFalse(self.engine.ended)   # a refusal leaves the engine in step

    def test_the_refusal_vocabulary_carries_the_streaming_suffix(self):
        # (d): the reason parses through the existing SERR vocabulary — the ladder's reason handling
        # pairs with exactly this class object
        self.engine.script = [STREAM_REFUSAL]
        with self.assertRaises(SessionRefused) as cm:
            self.engine.session_file("restore", self.path)
        self.assertEqual(cm.exception.kind, "memory")
        self.assertIn("streaming staging", str(cm.exception))
        self.assertFalse(self.engine.ended)


if __name__ == "__main__":
    unittest.main()
