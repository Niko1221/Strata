"""VRAM and SAVE / RESTORE write to the engine's stdin like every other command: under the write lock, and a pipe that is gone
(or a close() on another thread) is EngineDied, not a raw OSError / ValueError / AttributeError.  Fake engines only."""
from __future__ import annotations

import io
import queue
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import EngineDied, StrataEngine  # noqa: E402


class FakeProc:
    def __init__(self):
        self.stdin = io.StringIO()

    def poll(self):
        return 1


def engine() -> StrataEngine:
    e = StrataEngine.__new__(StrataEngine)
    e.alive = lambda: True
    e.wlock = threading.Lock()
    e.proc = FakeProc()
    e.exit_code = lambda proc=None: 1
    e._crash_tail = lambda: ""
    e.lines = queue.Queue()
    return e


class PipeWrites(unittest.TestCase):
    def broken(self, e, exc):
        def write(_):
            raise exc
        e.proc.stdin.write = write

    def test_vram_on_a_broken_pipe(self):
        for exc in (BrokenPipeError(32, "Broken pipe"), ValueError("I/O operation on closed file")):
            e = engine()
            self.broken(e, exc)
            with self.assertRaises(EngineDied):
                e._vram(100)

    def test_vram_after_close_took_the_process(self):
        e = engine()
        e.proc = None
        with self.assertRaises(EngineDied):
            e._vram(100)

    def test_session_on_a_broken_pipe_and_a_taken_process(self):
        for exc in (BrokenPipeError(32, "Broken pipe"), ValueError("closed")):
            e = engine()
            self.broken(e, exc)
            with self.assertRaises(EngineDied):
                e._session_file("save", "x.bin")
        e = engine()
        e.proc = None
        with self.assertRaises(EngineDied):
            e._session_file("restore", "x.bin")

    def test_close_writes_under_the_lock_and_releases_it(self):
        e = engine()
        held = []
        e.proc.poll = lambda: None
        e.proc.wait = lambda timeout=None: 0
        e.proc.stdin.write = lambda text: held.append((text, e.wlock.locked()))
        e.proc.stdout = io.StringIO()
        e.pump, e.log = None, None
        e.close()
        self.assertEqual(held, [("STOP\nQUIT\n", True)])
        self.assertFalse(e.wlock.locked())

    def test_a_mask_reply_is_written_under_the_lock(self):
        e = engine()
        held = []
        e.proc.stdin.write = lambda text: held.append((text, e.wlock.locked()))
        e._mask_reply(None)
        self.assertEqual(held, [("MF\n", True)])
        self.assertFalse(e.wlock.locked())

    def test_a_mask_reply_on_a_broken_pipe_or_a_taken_process(self):
        for exc in (BrokenPipeError(32, "Broken pipe"), ValueError("closed")):
            e = engine()
            self.broken(e, exc)
            with self.assertRaises(EngineDied):
                e._mask_reply(None)
        e = engine()
        e.proc = None
        with self.assertRaises(EngineDied):
            e._mask_reply(None)

    def test_the_line_still_goes_out_as_before(self):
        e = engine()
        e.lines.put("VRAM vram_free_mib=5 expert_slots=2")
        e.info = {}
        out = e._vram(100)
        self.assertEqual(e.proc.stdin.getvalue(), "VRAM 100\n")
        self.assertEqual(out.get("vram_free_mib"), 5)


if __name__ == "__main__":
    unittest.main()
