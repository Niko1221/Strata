"""serve/test_ops_log.py - SESSOP: one machine-readable line per session operation
(spec 2026-12-18-session-streaming-design.md §5), over the mock engine (no GPU, no pack).

    python -m unittest serve.test_ops_log -v

The line: `SESSOP <op> <result> <tier> <need_mib> <floor_mib> <avail_mib> <path>`, emitted BEFORE the
outcome line (SAVED/RESTORED/SERR — the exchange reads until the outcome).  The server parses it into
the engine's per-window counters: saves/restores attempted/ok/refused from the exchange's own
vocabulary, the tier detail (restores_streaming / restores_whole_image) and aborts from SESSOP,
bytes_written from the SAVED lines.  The existing refusals keep parsing through SessionRefused —
the class the ladder's reason handling pairs with — and a malformed SESSOP is out of step, as any
unknown line in the exchange was.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import EngineDied, SessionRefused  # noqa: E402
from serve.test_slots import FakeEngine  # noqa: E402

R_STREAM = "SESSOP restore restored file-streaming 32 512 690 /s.bin\n"
R_WHOLE = "SESSOP restore restored file-whole-image 341 512 690 /s.bin\n"
R_ABORT = "SESSOP restore aborted file-streaming 32 512 690 /s.bin\n"
R_REFUSE = "SESSOP restore refused file-streaming -1 -1 690 /s.bin\n"
S_SAVE = "SESSOP save saved n-a -1 -1 -1 /s.bin\n"
STREAM_RESTORE = "RESTORED 62993 1234 560.2 stream\n"
WHOLE_RESTORE = "RESTORED 62993 1234 560.2\n"
SERR_MEM = ("SERR memory 0 session file: /s.bin: not enough RAM to read it (341 MiB plus a floor of "
            "512 MiB needed, 690 MiB available, streaming staging)\n")


class OpsLog(unittest.TestCase):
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

    def ops(self):
        return dict(self.engine.session_ops)

    def test_a_streaming_restore_reports_its_tier(self):
        self.engine.script = [R_STREAM, STREAM_RESTORE]
        r = self.engine.session_file("restore", self.path)
        self.assertTrue(r["stream"])
        o = self.ops()
        self.assertEqual((o["restores_attempted"], o["restores_ok"], o["restores_streaming"],
                          o["restores_whole_image"], o["aborts"]), (1, 1, 1, 0, 0))

    def test_the_whole_image_restore_reports_its_tier(self):
        self.engine.script = [R_WHOLE, WHOLE_RESTORE]
        r = self.engine.session_file("restore", self.path)
        self.assertNotIn("stream", r)
        o = self.ops()
        self.assertEqual((o["restores_ok"], o["restores_whole_image"], o["restores_streaming"]), (1, 1, 0))

    def test_an_abort_counts_as_an_abort_and_a_refusal(self):
        # the abort is graceful: the pools returned to the switch's boundary, the SERR is the existing
        # vocabulary, and the counter says WHICH kind of refusal it was
        self.engine.script = [R_ABORT, SERR_MEM]
        with self.assertRaises(SessionRefused) as cm:
            self.engine.session_file("restore", self.path)
        self.assertEqual(cm.exception.kind, "memory")
        o = self.ops()
        self.assertEqual((o["aborts"], o["restores_refused"], o["restores_ok"]), (1, 1, 0))
        self.assertFalse(self.engine.ended)   # graceful: the engine stays in step

    def test_a_plain_refusal_is_not_an_abort(self):
        self.engine.script = [R_REFUSE, SERR_MEM]
        with self.assertRaises(SessionRefused):
            self.engine.session_file("restore", self.path)
        o = self.ops()
        self.assertEqual((o["aborts"], o["restores_refused"]), (0, 1))

    def test_a_save_counts_its_bytes(self):
        r = self.engine.session_file("save", self.path)   # the default FakeProc: the file + SAVED
        self.assertEqual((r["tokens"], r["bytes"]), (62993, 1234))
        o = self.ops()
        self.assertEqual((o["saves_attempted"], o["saves_ok"], o["bytes_written"]), (1, 1, 1234))

    def test_the_counters_are_monotone_across_a_window(self):
        seen = []

        def run(script, action):
            self.engine.script = script
            try:
                self.engine.session_file(action, self.path)
            except SessionRefused:
                pass
            o = self.ops()
            for k, v in o.items():
                self.assertGreaterEqual(v, seen[-1][k] if seen else 0, k)
            seen.append(o)

        run([S_SAVE, "SAVED 62993 1234 401.5\n"], "save")
        run([R_STREAM, STREAM_RESTORE], "restore")
        run([R_WHOLE, WHOLE_RESTORE], "restore")
        run([R_REFUSE, SERR_MEM], "restore")
        run([R_ABORT, SERR_MEM], "restore")
        final = seen[-1]
        self.assertEqual((final["saves_ok"], final["restores_ok"], final["restores_streaming"],
                          final["restores_whole_image"], final["restores_refused"], final["aborts"],
                          final["bytes_written"]), (1, 2, 1, 1, 2, 1, 1234))

    def test_a_malformed_sessop_is_out_of_step(self):
        for line in ("SESSOP restore restored bogus 32 512 690 /s.bin\n",     # unknown tier
                     "SESSOP restore restored file-streaming x 512 690 /s.bin\n",   # bad number
                     "SESSOP restore exploded file-streaming 32 512 690 /s.bin\n",  # unknown outcome
                     "SESSOP restore restored file-streaming 32 512 /s.bin\n"):     # too few fields
            self.engine.script = [line, STREAM_RESTORE]
            with self.assertRaises(EngineDied):
                self.engine.session_file("restore", self.path)
            self.engine = FakeEngine()
            self.engine.silence_s = 300.0

    def test_the_existing_vocabulary_still_parses_without_a_sessop(self):
        # a refusal with no SESSOP in front of it (an engine that ended before the line, or a save's
        # preflight refusal): the SERR alone parses, and the refused counter still moves
        self.engine.script = [SERR_MEM]
        with self.assertRaises(SessionRefused) as cm:
            self.engine.session_file("restore", self.path)
        self.assertIn("streaming staging", str(cm.exception))
        self.assertEqual(self.ops()["restores_refused"], 1)


if __name__ == "__main__":
    unittest.main()
