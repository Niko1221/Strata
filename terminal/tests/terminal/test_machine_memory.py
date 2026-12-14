"""The RAM figure the Terminal reads (strata_control/machine.py: strata-machine memory) and the units its callers give it in: setup's
ram_gb and ram_free_gb, tune_machine.memory and split_engine.ram_gib. The rules themselves (/proc/meminfo, cgroup v1 and v2 limits, clean
file cache, vm_stat) are tested in terminal/crates/strata-machine."""

import sys
import unittest
from pathlib import Path
from unittest import mock

from strata_control import machine, native_helpers, split_engine, tune_machine

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
POD_LIMIT = 61_998_571_520
HOST = {"total": 527_799_316 * 1024, "available": 500_000_000 * 1024, "limit": None}
POD = {"total": POD_LIMIT, "available": 13 * GIB, "limit": POD_LIMIT}
UNKNOWN = {"total": None, "available": None, "limit": None}


class Program(unittest.TestCase):
    def test_strata_machine_answers_for_this_computer(self):
        found = machine.memory()
        self.assertEqual(set(found), {"total", "available", "limit"})
        self.assertGreater(found["total"], 0)
        self.assertLessEqual(found["available"], found["total"])


class Callers(unittest.TestCase):
    def test_setup_ram_gb(self):
        with mock.patch.object(machine, "memory", return_value=POD):
            self.assertAlmostEqual(setup.ram_gb(), POD_LIMIT / GIB, places=6)
        with mock.patch.object(machine, "memory", return_value=UNKNOWN):
            self.assertEqual(setup.ram_gb(), 0.0)

    def test_setup_ram_free_gb(self):
        with mock.patch.object(machine, "memory", return_value=POD):
            self.assertEqual(setup.ram_free_gb(), 13.0)
        with mock.patch.object(machine, "memory", return_value=UNKNOWN):
            self.assertIsNone(setup.ram_free_gb())

    def test_split_engine_ram_gib(self):
        with mock.patch.object(machine, "memory", return_value=POD):
            self.assertEqual(split_engine.ram_gib(), (POD_LIMIT / GIB, 13.0))
        with mock.patch.object(machine, "memory", return_value=UNKNOWN):
            self.assertEqual(split_engine.ram_gib(), (0.0, 0.0))

    def test_tune_machine_memory(self):
        with mock.patch.object(machine, "memory", return_value=HOST):
            self.assertEqual(tune_machine.memory(), {"total_mib": HOST["total"] // MIB, "available_mib": HOST["available"] // MIB})
        with mock.patch.object(machine, "memory", return_value={**HOST, "available": None}):
            self.assertEqual(tune_machine.memory(), {"total_mib": None, "available_mib": None})

    def test_tune_machine_memory_never_raises(self):
        with mock.patch.object(machine, "memory", side_effect=native_helpers.HelperError("strata-machine is missing")):
            self.assertEqual(tune_machine.memory(), {"total_mib": None, "available_mib": None})


if __name__ == "__main__":
    unittest.main()
