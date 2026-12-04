"""#7620: the run config's "slot_cache_mib" becomes `--slot-cache-mib N` for an Inkling engine that has the option, and only then.

    python -m pytest serve/test_inkling_slot_cache_args.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import inkling_kind, runconfig  # noqa: E402


class SlotCacheArgs(unittest.TestCase):
    def exe(self, with_flag: bool) -> str:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: [p.unlink() for p in d.iterdir()] or d.rmdir())
        p = d / "strata-inkling"
        p.write_bytes(b"\x7fELF ... --tail-role-token ... " + (b"--slot-cache-mib " if with_flag else b"") + b"... end")
        return str(p)

    def test_an_engine_with_the_option_gets_it(self):
        out = inkling_kind.slot_cache_args(["--native", "m"], {"slot_cache_mib": 2048}, self.exe(True), announce=False)
        self.assertEqual(out, ["--native", "m", "--slot-cache-mib", "2048"])

    def test_an_engine_without_it_is_left_alone(self):
        args = ["--native", "m"]
        self.assertEqual(inkling_kind.slot_cache_args(args, {"slot_cache_mib": 2048}, self.exe(False), announce=False), args)

    def test_nothing_is_added_when_the_key_is_off_or_not_a_number(self):
        exe = self.exe(True)
        for value in (None, 0, -5, "2048", True, 1.5):
            cfg = {} if value is None else {"slot_cache_mib": value}
            self.assertEqual(inkling_kind.slot_cache_args(["--native", "m"], cfg, exe, announce=False), ["--native", "m"], value)

    def test_the_persons_own_option_wins(self):
        args = ["--native", "m", "--slot-cache-mib", "512"]
        self.assertEqual(inkling_kind.slot_cache_args(args, {"slot_cache_mib": 2048}, self.exe(True), announce=False), args)

    def test_a_missing_program_is_no_error(self):
        self.assertEqual(inkling_kind.slot_cache_args(["--native", "m"], {"slot_cache_mib": 2048}, "/no/such/exe", announce=False), ["--native", "m"])
        self.assertEqual(inkling_kind.slot_cache_args(["--native", "m"], {"slot_cache_mib": 2048}, None, announce=False), ["--native", "m"])

    def test_the_key_is_a_known_run_config_key(self):
        self.assertIn("slot_cache_mib", [row[0] for row in runconfig.EDITABLE])


if __name__ == "__main__":
    unittest.main()
