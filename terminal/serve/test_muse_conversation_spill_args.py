"""The run config's "conversation_spill_persist" / "conversation_spill_dir" become
--conversation-spill-persist / --conversation-spill-dir for a Muse Glimmer engine
that has the flags (HIP only), and only then.  The dir alone does nothing.

    python -m pytest serve/test_muse_conversation_spill_args.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import muse_kind  # noqa: E402


class ConversationSpillArgs(unittest.TestCase):
    def exe(self, with_flags: bool) -> str:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: [p.unlink() for p in d.iterdir()] or d.rmdir())
        p = d / "strata-glimmer"
        p.write_bytes(b"\x7fELF ... " + (b"--conversation-spill-persist --conversation-spill-dir " if with_flags else b"") + b"... end")
        return str(p)

    def test_persist_and_dir_forwarded(self):
        out = muse_kind.conversation_spill_args(
            ["--model", "m"], {"conversation_spill_persist": True, "conversation_spill_dir": "/spill"},
            self.exe(True), announce=False)
        self.assertEqual(out, ["--model", "m", "--conversation-spill-persist", "--conversation-spill-dir", "/spill"])

    def test_persist_without_dir(self):
        out = muse_kind.conversation_spill_args(["--model", "m"], {"conversation_spill_persist": True},
                                                self.exe(True), announce=False)
        self.assertEqual(out, ["--model", "m", "--conversation-spill-persist"])

    def test_dir_alone_does_nothing(self):
        args = ["--model", "m"]
        self.assertEqual(muse_kind.conversation_spill_args(args, {"conversation_spill_dir": "/spill"},
                                                           self.exe(True), announce=False), args)

    def test_persist_off_or_not_true(self):
        exe = self.exe(True)
        for value in (None, False, 1, "true"):
            cfg = {} if value is None else {"conversation_spill_persist": value}
            self.assertEqual(muse_kind.conversation_spill_args(["--model", "m"], cfg, exe, announce=False),
                             ["--model", "m"], value)

    def test_engine_without_flags_is_left_alone(self):
        args = ["--model", "m"]
        self.assertEqual(muse_kind.conversation_spill_args(args, {"conversation_spill_persist": True},
                                                           self.exe(False), announce=False), args)

    def test_persons_own_options_win(self):
        args = ["--model", "m", "--conversation-spill-persist", "--conversation-spill-dir", "/own"]
        self.assertEqual(muse_kind.conversation_spill_args(args, {"conversation_spill_persist": True,
                                                                  "conversation_spill_dir": "/other"},
                                                           self.exe(True), announce=False), args)

    def test_a_missing_program_is_no_error(self):
        self.assertEqual(muse_kind.conversation_spill_args(["--model", "m"], {"conversation_spill_persist": True},
                                                           "/no/such/exe", announce=False), ["--model", "m"])
        self.assertEqual(muse_kind.conversation_spill_args(["--model", "m"], {"conversation_spill_persist": True},
                                                           None, announce=False), ["--model", "m"])


if __name__ == "__main__":
    unittest.main()
