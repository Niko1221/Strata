"""setup.py on an ARM64 machine (DGX Spark / GB10, #3622): the GPU line, the CPU line and the older-CPU floor (the CPU itself is read by
terminal/crates/strata-machine, whose tests name an Arm CPU from lscpu). x86 machines must keep their old answers: a card whose memory
nvidia-smi does not report stays unlisted there."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402

GB10 = {"index": 0, "name": "NVIDIA GB10", "memory": None, "free": None, "compute_cap": "12.1", "driver": "580.95.05"}
MEMINFO = "MemTotal:       130000000 kB\nMemFree:         1000000 kB\n"


def machine_cpu(name: str, avx: bool = False, sse42: bool = False):
    """strata-machine's answer for a CPU without AVX2."""
    return mock.patch.object(setup.machine, "cpu", lambda: {"name": name, "avx512": False, "avx2": False, "avx": avx, "sse42": sse42,
                                                             "hybrid": None, "sockets": None})


class UnifiedMemoryCard(unittest.TestCase):
    def test_a_card_without_a_memory_figure_is_unlisted_on_x86_as_before(self):
        with mock.patch.object(setup.machine, "nvidia", return_value=[GB10]), mock.patch.object(setup, "is_arm64", return_value=False):
            self.assertEqual(setup.gpus(), [])

    def test_gb10_is_a_unified_memory_gpu_with_the_ram_less_the_os_share(self):
        with mock.patch.object(setup.machine, "nvidia", return_value=[GB10]), mock.patch.object(setup, "is_arm64", return_value=True), \
                mock.patch.object(setup, "ram_gb", return_value=130000000 / 1024.0 / 1024.0):
            found = setup.gpus()
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["name"], "NVIDIA GB10")
        self.assertEqual(found[0]["arch"], "121")
        usable = 130000000 / 1024.0 / 1024.0 - setup.UMA_OS_LEFT_GB
        self.assertAlmostEqual(found[0]["vram_gb"], usable, places=3)
        self.assertTrue(found[0]["uma"])
        self.assertEqual(found[0]["dedicated_gb"], 0.0)       # none of it is room beside the RAM: the low-RAM rules must not count it twice
        self.assertAlmostEqual(found[0]["shared_gb"], usable, places=3)
        self.assertEqual(setup.low_ram_vram(found[0]), 0.0)

    def test_the_spark_settings_are_for_the_gb10_only(self):
        gb10 = {"uma": True, "arch": "121", "name": "NVIDIA GB10"}
        with mock.patch.object(setup, "is_arm64", return_value=True), mock.patch.object(setup.sys, "platform", "linux"):
            self.assertTrue(setup.is_gb10(gb10))
            self.assertFalse(setup.is_gb10({**gb10, "arch": "110"}))               # another unified-memory NVIDIA part: not measured
            self.assertFalse(setup.is_gb10({"uma": False, "arch": "121"}))
            self.assertFalse(setup.is_gb10({"arch": "121"}))
        with mock.patch.object(setup, "is_arm64", return_value=False):
            self.assertFalse(setup.is_gb10(gb10))
        self.assertFalse(setup.is_gb10(None))

    def test_a_normal_x86_card_is_never_a_gb10(self):
        self.assertFalse(setup.is_gb10({"arch": "121", "vram_gb": 32.0, "name": "a discrete card"}))

    def test_a_normal_card_is_unchanged(self):
        card = {"index": 0, "name": "NVIDIA GeForce RTX 5070", "memory": 12227.0, "free": None, "compute_cap": "12.0", "driver": "580.1"}
        with mock.patch.object(setup.machine, "nvidia", return_value=[card]):
            found = setup.gpus()
        self.assertAlmostEqual(found[0]["vram_gb"], 12227 / 1024.0, places=6)


class ArmCpu(unittest.TestCase):
    def test_an_arm_cpu_has_no_avx(self):
        with machine_cpu("Cortex-X925 + Cortex-A725"):
            self.assertEqual(setup.cpu_info(), ("Cortex-X925 + Cortex-A725", False, False))

    def test_no_older_cpu_floor_on_arm(self):
        with mock.patch.dict(os.environ, {"STRATA_ISA_FLOOR": ""}), mock.patch.object(setup, "is_arm64", return_value=True):
            self.assertEqual(setup.cpu_floor(False), "")

    def test_the_floor_on_x86_without_avx2_is_still_asked_for(self):
        with mock.patch.dict(os.environ, {"STRATA_ISA_FLOOR": ""}), mock.patch.object(setup, "is_arm64", return_value=False), \
                machine_cpu("Old Xeon", avx=True, sse42=True):
            self.assertEqual(setup.cpu_floor(False), "avx")


if __name__ == "__main__":
    unittest.main()
