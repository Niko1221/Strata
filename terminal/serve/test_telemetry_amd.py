"""Github Issue #7198: the Monitor's AMD temperature from a fake amdgpu sysfs tree (no GPU, no AMD card).

The reporter's RX 9070 XT labels its hwmon channels edge / junction / mem.  The driver defines temp1 = edge, temp2 =
junction (the hotspot, the sensor the card's thermal limit governs) and temp3 = mem
(drivers/gpu/drm/amd/pm/amdgpu_pm.c), and before this the reader took temp1_input (edge), so a 95 °C junction read as
45 °C.  These tests build the KFD topology -> renderD device -> hwmon folder the reader walks and pin: the junction
preferred, the edge and unlabeled-temp1 fallbacks, mem never used, the limit from that same channel's tempN_crit /
tempN_emergency, listdir order ignored, and the multi-card aggregation.

    python -m pytest serve/test_telemetry_amd.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import telemetry  # noqa: E402


def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(text) + "\n")


def amd_tree(root, cards=1):
    """A KFD topology with `cards` AMD GPUs (HIP 0 first) and each one's amdgpu device + hwmon folder.  Returns the
    [(device, hwmon)] paths."""
    nodes = Path(root) / "class/kfd/kfd/topology/nodes"
    write(nodes / "0/properties", "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\ndrm_render_minor 0")
    out = []
    for n in range(1, cards + 1):
        minor = 128 + n - 1
        write(nodes / f"{n}/properties",
              f"simd_count 128\ngfx_target_version 120001\ndrm_render_minor {minor}")
        dev = Path(root) / f"class/drm/renderD{minor}/device"
        hw = dev / "hwmon" / "hwmon1"
        hw.mkdir(parents=True)
        write(dev / "gpu_busy_percent", 0)
        write(dev / "mem_info_vram_used", 0)
        write(dev / "mem_info_vram_total", 16 << 30)
        write(dev / "product_name", "AMD Radeon RX 9070 XT")
        out.append((dev, hw))
    return out


def sensor(hw, index, label, milli, crit=None, emergency=None):
    """One hwmon channel; label None writes no label file (an older kernel), milli None writes no input file."""
    if label is not None:
        write(hw / f"temp{index}_label", label)
    if milli is not None:
        write(hw / f"temp{index}_input", milli)
    if crit is not None:
        write(hw / f"temp{index}_crit", crit)
    if emergency is not None:
        write(hw / f"temp{index}_emergency", emergency)


class AmdTemperature(unittest.TestCase):
    def reader(self, root, index=0):
        return telemetry._Amd(index, sysfs=str(root))

    def test_junction_is_shown_not_edge(self):
        """The card from the report: edge 43, junction 57, mem 68 idle; under a large prefill junction 95 and edge 45.
        gpu_temp was temp1_input (edge) and stayed at 43-45 °C through the hot prefill."""
        with tempfile.TemporaryDirectory() as d:
            _, hw = amd_tree(d)[0]
            sensor(hw, 1, "edge", 43000, crit=100000)
            sensor(hw, 2, "junction", 57000, crit=110000)
            sensor(hw, 3, "mem", 68000, crit=105000)
            r = self.reader(d).read()
            self.assertEqual((r["temp"], r["temp_limit"]), (57.0, 110.0), "junction and its own limit, not edge's")
            write(hw / "temp2_input", 95000)
            r = self.reader(d).read()
            self.assertEqual((r["temp"], r["temp_limit"]), (95.0, 110.0))

    def test_edge_is_the_fallback_without_a_junction(self):
        """An APU (temp2/temp3 hidden) or a card with no hotspot sensor still reads its edge sensor and edge limit."""
        with tempfile.TemporaryDirectory() as d:
            _, hw = amd_tree(d)[0]
            sensor(hw, 1, "edge", 45000, crit=100000)
            r = self.reader(d).read()
            self.assertEqual((r["temp"], r["temp_limit"]), (45.0, 100.0))

    def test_an_unlabeled_temp1_is_the_legacy_fallback(self):
        """A kernel without label files: the fixed temp1_input, as before, with its limit."""
        with tempfile.TemporaryDirectory() as d:
            _, hw = amd_tree(d)[0]
            sensor(hw, 1, None, 41000, crit=100000)
            r = self.reader(d).read()
            self.assertEqual((r["temp"], r["temp_limit"]), (41.0, 100.0))

    def test_an_unreadable_or_zero_junction_falls_back_to_edge(self):
        for bad in ("not a number", 0, ""):
            with self.subTest(junction=bad), tempfile.TemporaryDirectory() as d:
                _, hw = amd_tree(d)[0]
                sensor(hw, 1, "edge", 43000, crit=100000)
                sensor(hw, 2, "junction", bad)
                r = self.reader(d).read()
                self.assertEqual(r["temp"], 43.0, f"a junction input of {bad!r} is no reading")

    def test_mem_is_never_the_gpu_temperature(self):
        """temp3 is the memory, 68 °C on the reporter's card while the die was 43; it must not be shown as the GPU."""
        for index, label in ((1, "mem"), (3, "mem")):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as d:
                _, hw = amd_tree(d)[0]
                sensor(hw, index, label, 68000, crit=105000)
                r = self.reader(d).read()
                self.assertEqual((r["temp"], r["temp_limit"]), (None, None))

    def test_the_emergency_value_is_the_limit_when_crit_is_missing_or_zero(self):
        with tempfile.TemporaryDirectory() as d:
            _, hw = amd_tree(d)[0]
            sensor(hw, 2, "junction", 95000, emergency=115000)
            self.assertEqual(self.reader(d).read()["temp_limit"], 115.0)
            write(hw / "temp2_crit", 0)                      # the driver leaves 0 when the board reports no crit value
            self.assertEqual(self.reader(d).read()["temp_limit"], 115.0)
            (hw / "temp2_emergency").unlink()
            self.assertIsNone(self.reader(d).read()["temp_limit"])

    def test_listdir_order_does_not_matter(self):
        """The channels are chosen by label, not by the order hwmon happens to list them in."""
        with tempfile.TemporaryDirectory() as d:
            _, hw = amd_tree(d)[0]
            sensor(hw, 1, "edge", 43000)
            sensor(hw, 2, "junction", 57000)
            sensor(hw, 3, "mem", 68000)
            real = os.listdir
            order = lambda p: sorted(real(p), reverse=True) if str(p) == str(hw) else real(p)
            with mock.patch.object(telemetry.os, "listdir", side_effect=order):
                self.assertEqual(self.reader(d).read()["temp"], 57.0)

    def test_no_hwmon_is_no_reading(self):
        with tempfile.TemporaryDirectory() as d:
            dev, _ = amd_tree(d)[0]
            (dev / "hwmon").rename(dev / "hwmon-gone")
            r = self.reader(d).read()
            self.assertNotIn("temp", r)
            self.assertNotIn("temp_limit", r)


class AmdTelemetrySample(unittest.TestCase):
    def test_the_hottest_card_carries_its_own_limit(self):
        """Two cards with different hotspot limits: the summary's temperature is the hottest card's and so is its limit."""
        with tempfile.TemporaryDirectory() as d:
            cards = amd_tree(d, 2)
            sensor(cards[0][1], 1, "edge", 45000, crit=100000)
            sensor(cards[0][1], 2, "junction", 60000, crit=110000)
            sensor(cards[1][1], 1, "edge", 47000, crit=100000)
            sensor(cards[1][1], 2, "junction", 95000, crit=108000)
            with mock.patch.object(telemetry, "SYSFS", d):
                s = telemetry.Telemetry(gpu_index=0, gpu_indices=[0, 1], amd=True).sample()
            self.assertEqual((s["gpu_temp"], s["gpu_temp_limit"]), (95.0, 108.0))
            self.assertEqual([(g["temp"], g["temp_limit"]) for g in s["gpus"]], [(60.0, 110.0), (95.0, 108.0)])

    def test_tied_hottest_cards_use_the_cooler_limit(self):
        """Two cards tie at the hottest temperature with different limits: the summary shows the cooler (lower) one."""
        with tempfile.TemporaryDirectory() as d:
            cards = amd_tree(d, 2)
            sensor(cards[0][1], 2, "junction", 60000, crit=110000)
            sensor(cards[1][1], 2, "junction", 60000, crit=108000)
            with mock.patch.object(telemetry, "SYSFS", d):
                s = telemetry.Telemetry(gpu_index=0, gpu_indices=[0, 1], amd=True).sample()
            self.assertEqual((s["gpu_temp"], s["gpu_temp_limit"]), (60.0, 108.0))
            self.assertEqual([(g["temp"], g["temp_limit"]) for g in s["gpus"]], [(60.0, 110.0), (60.0, 108.0)])

    def test_a_tied_card_without_a_limit_does_not_veto_the_other(self):
        """A tie with only one reported limit: the summary uses that limit (the only one there is)."""
        with tempfile.TemporaryDirectory() as d:
            cards = amd_tree(d, 2)
            sensor(cards[0][1], 2, "junction", 60000)
            sensor(cards[1][1], 2, "junction", 60000, crit=110000)
            with mock.patch.object(telemetry, "SYSFS", d):
                s = telemetry.Telemetry(gpu_index=0, gpu_indices=[0, 1], amd=True).sample()
            self.assertEqual((s["gpu_temp"], s["gpu_temp_limit"]), (60.0, 110.0))
            self.assertEqual([(g["temp"], g["temp_limit"]) for g in s["gpus"]], [(60.0, None), (60.0, 110.0)])

    def test_a_hottest_card_without_a_limit_does_not_borrow_one(self):
        """The limit names the sensor shown: if the hottest card's driver has none, the summary has none either."""
        with tempfile.TemporaryDirectory() as d:
            cards = amd_tree(d, 2)
            sensor(cards[0][1], 2, "junction", 95000)
            sensor(cards[1][1], 2, "junction", 60000, crit=110000)
            with mock.patch.object(telemetry, "SYSFS", d):
                s = telemetry.Telemetry(gpu_index=0, gpu_indices=[0, 1], amd=True).sample()
            self.assertEqual((s["gpu_temp"], s["gpu_temp_limit"]), (95.0, None))


if __name__ == "__main__":
    unittest.main()
