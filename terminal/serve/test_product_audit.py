"""Product audit 2026-12-01 (MOD_PLAN.md "Product health 2026-12-01", LEADS.md Part Z): the log limit (defect fix), the pipe-write fixes for
VRAM and SAVE / RESTORE (defect fixes) and the server placement option STRATA_SERVER_CPUS (default off).  Fake engines and fake sysfs only."""
from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import aux_placement, log_guard  # noqa: E402
from serve import server  # noqa: E402
from serve.server import EngineDied, StrataEngine  # noqa: E402


class LogLimit(unittest.TestCase):
    def make(self, d, size):
        p = Path(d) / "engine.log"
        p.write_bytes(b"x" * size)
        return p

    def test_default_is_512_mib(self):
        self.assertEqual(log_guard.limit_bytes({}), 512 * 1024 * 1024)
        self.assertEqual(log_guard.limit_bytes({"STRATA_LOG_ROTATE_MIB": "junk"}), 512 * 1024 * 1024)
        self.assertEqual(log_guard.limit_bytes({"STRATA_LOG_ROTATE_MIB": "0"}), 0)

    def test_a_large_log_is_set_aside_a_small_one_stays(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"STRATA_LOG_ROTATE_MIB": "1"}
            p = self.make(d, 100)
            self.assertFalse(log_guard.rotate_if_large(p, env))
            self.assertTrue(p.exists())
            p = self.make(d, 2 * 1024 * 1024)
            said = []
            self.assertTrue(log_guard.rotate_if_large(p, env, say=said.append))
            self.assertFalse(p.exists())
            self.assertEqual(Path(str(p) + ".1").stat().st_size, 2 * 1024 * 1024)
            self.assertIn("STRATA_LOG_ROTATE_MIB", said[0])

    def test_the_older_copy_is_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"STRATA_LOG_ROTATE_MIB": "1"}
            Path(d, "engine.log.1").write_bytes(b"old")
            p = self.make(d, 2 * 1024 * 1024)
            self.assertTrue(log_guard.rotate_if_large(p, env))
            self.assertEqual(Path(d, "engine.log.1").stat().st_size, 2 * 1024 * 1024)

    def test_zero_followed_and_missing_do_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.make(d, 2 * 1024 * 1024)
            self.assertFalse(log_guard.rotate_if_large(p, {"STRATA_LOG_ROTATE_MIB": "0"}))
            self.assertFalse(log_guard.rotate_if_large(p, {"STRATA_LOG_ROTATE_MIB": "1"}, followed=True))
            self.assertTrue(p.exists())
            self.assertFalse(log_guard.rotate_if_large(Path(d) / "nothing.log", {"STRATA_LOG_ROTATE_MIB": "1"}))
            self.assertFalse(log_guard.rotate_if_large(None, {}))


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
    e.lines = __import__("queue").Queue()
    return e


class PipeWrites(unittest.TestCase):
    """Static analysis found three raw writes to the engine's stdin: a closed pipe or a restart's close() reached the caller as a
    raw OSError / ValueError / AttributeError (a 500) instead of EngineDied (a retryable 503)."""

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
                e.session_file("save", "x.bin")
        e = engine()
        e.proc = None
        with self.assertRaises(EngineDied):
            e.session_file("restore", "x.bin")

    def test_the_lines_still_go_out_as_before(self):
        e = engine()
        e.silence_s = 0
        e.lines.put("VRAM vram_free_mib=5 expert_slots=2")
        e.info = {}
        out = e._vram(100)
        self.assertEqual(e.proc.stdin.getvalue(), "VRAM 100\n")
        self.assertEqual(out.get("vram_free_mib"), 5)


class Placement(unittest.TestCase):
    def sysfs(self, d, layout):
        """layout: {cpu: (package, core)}"""
        for cpu, (pkg, core) in layout.items():
            t = Path(d) / "devices/system/cpu" / f"cpu{cpu}" / "topology"
            t.mkdir(parents=True)
            (t / "physical_package_id").write_text(str(pkg))
            (t / "core_id").write_text(str(core))
        return Path(d)

    def test_cpu_lists(self):
        self.assertEqual(aux_placement.parse_cpu_list("24,26-27"), {24, 26, 27})
        for bad in ("a", "5-3", "-1"):
            with self.assertRaises(ValueError):
                aux_placement.parse_cpu_list(bad)

    def test_off_is_the_default_and_changes_nothing(self):
        for spec in (None, "", "off", "0"):
            self.assertEqual(aux_placement.plan(spec, {0, 1, 2}), (set(), "off"))
        with mock.patch.object(os, "sched_setaffinity", create=True) as setter:
            self.assertEqual(aux_placement.apply(env={}), set())
            setter.assert_not_called()
        self.assertIsNone(aux_placement.engine_cpus())

    def test_auto_takes_the_siblings_of_the_host_core_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.sysfs(d, {0: (0, 0), 1: (0, 1), 2: (0, 2), 16: (0, 0), 17: (0, 1), 18: (0, 2)})
            got, why = aux_placement.plan("auto", {0, 1, 2, 16, 17, 18}, root)
            self.assertEqual(got, {16})
            self.assertIn("auto", why)

    def test_auto_without_siblings_or_topology_does_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.sysfs(d, {0: (0, 0), 1: (0, 1)})
            self.assertEqual(aux_placement.plan("auto", {0, 1}, root)[0], set())
            self.assertEqual(aux_placement.plan("auto", {0, 1}, Path(d) / "missing")[0], set())

    def test_a_list_is_cut_to_the_allowed_cpus(self):
        self.assertEqual(aux_placement.plan("2-4,9", {0, 1, 2, 3})[0], {2, 3})
        self.assertEqual(aux_placement.plan("9", {0, 1})[0], set())
        self.assertEqual(aux_placement.plan("zzz", {0, 1})[0], set())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux only")
    def test_apply_moves_every_thread_and_remembers_what_the_engine_gets_back(self):
        moved = []
        old = aux_placement._engine_cpus
        try:
            with mock.patch.object(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}), \
                    mock.patch.object(os, "sched_setaffinity", lambda tid, cpus: moved.append((tid, set(cpus)))), \
                    mock.patch.object(aux_placement, "_tids", lambda: [10, 11, 12]):
                said = []
                used = aux_placement.apply("3", say=said.append)
            self.assertEqual(used, {3})
            self.assertEqual(moved, [(10, {3}), (11, {3}), (12, {3})])
            self.assertEqual(aux_placement.engine_cpus(), {0, 1, 2, 3})
            self.assertIn("STRATA_SERVER_CPUS=3", said[0])
        finally:
            aux_placement._engine_cpus = old


if __name__ == "__main__":
    unittest.main()
