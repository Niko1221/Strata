"""serve/telemetry.py on a Linux AMD card (pancake, MOD_PLAN.md section 7, TEST_LEDGER.md T-610): the card's name from
its PCI id when amdgpu leaves product_name empty, the sysfs reader for the Monitor when there is no NVML (a HIP run
config without "backend": "hip"), and the VRAM total.  Mock readers and temporary files: no GPU needed."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import telemetry as T  # noqa: E402


class PciName(unittest.TestCase):
    def test_name_from_pci_id_when_product_name_is_empty(self):
        """The PCI id + revision name the card, an unknown id stays "AMD Radeon", a product_name wins."""
        with tempfile.TemporaryDirectory() as d:
            a = T.gpu_reader(0, amd=True)
            a.dev = d
            (Path(d) / "product_name").write_text("\n")
            (Path(d) / "device").write_text("0x744c\n")
            (Path(d) / "revision").write_text("0xcc\n")
            self.assertEqual(a.name(), "AMD Radeon RX 7900 XT")
            (Path(d) / "revision").write_text("0x01\n")
            self.assertEqual(a.name(), "AMD Radeon RX 7900 series")
            (Path(d) / "device").write_text("0x1234\n")
            self.assertEqual(a.name(), "AMD Radeon")
            (Path(d) / "product_name").unlink()
            (Path(d) / "device").write_text("0x744c\n")
            (Path(d) / "revision").write_text("0xc8\n")
            self.assertEqual(a.name(), "AMD Radeon RX 7900 XTX")
            (Path(d) / "product_name").write_text("AMD Radeon AI PRO R9700\n")
            self.assertEqual(a.name(), "AMD Radeon AI PRO R9700")


class MonitorFallback(unittest.TestCase):
    def pick(self, nvml_ok, amd_ok, platform="linux", amd=False):
        nvml, card, intel = mock.Mock(), mock.Mock(), mock.Mock()
        nvml.ok.return_value, card.ok.return_value, intel.ok.return_value = nvml_ok, amd_ok, False
        with mock.patch.object(T, "_Nvml", return_value=nvml), mock.patch.object(T, "_Intel", return_value=intel), \
                mock.patch.object(T, "_Amd", return_value=card), mock.patch.object(T.sys, "platform", platform), \
                mock.patch.dict(T.os.environ, {"STRATA_MACOS_SENSORS": ""}):
            return T.monitor_reader(0, amd), nvml, card

    def test_amd_sysfs_when_nvml_is_missing(self):
        reader, _, card = self.pick(False, True)
        self.assertIs(reader, card)

    def test_nvml_wins_when_it_works(self):
        reader, nvml, _ = self.pick(True, True)
        self.assertIs(reader, nvml)

    def test_nvml_object_kept_when_neither_card_is_found(self):
        reader, nvml, _ = self.pick(False, False)
        self.assertIs(reader, nvml)                              # unchanged: the page shows no GPU, as before

    def test_no_fallback_off_linux(self):
        reader, nvml, card = self.pick(False, True, platform="freebsd")
        self.assertIs(reader, nvml)

    def test_gpu_reader_itself_is_unchanged(self):
        nvml, intel = mock.Mock(), mock.Mock()
        nvml.ok.return_value = intel.ok.return_value = False
        with mock.patch.object(T, "_Nvml", return_value=nvml), mock.patch.object(T, "_Intel", return_value=intel), \
                mock.patch.object(T.sys, "platform", "linux"):
            self.assertIs(T.gpu_reader(0), nvml)


class VramTotal(unittest.TestCase):
    def test_static_total_is_the_sum_over_the_cards(self):
        def card(i, amd):
            g = mock.Mock()
            g.ok.return_value = True
            g.name.return_value = f"card {i}"
            g.read.return_value = {"mem_total": 20 << 30, "mem_used": 1 << 30}
            g.link.return_value = {}
            return g
        with mock.patch.object(T, "monitor_reader", side_effect=card), mock.patch.object(T.threading, "Thread"):
            one = T.Telemetry()
            two = T.Telemetry(gpu_indices=[0, 1])
        self.assertEqual(one.static["gpu_vram_total_mib"], 20 << 10)
        self.assertEqual(two.static["gpu_vram_total_mib"], 40 << 10)


if __name__ == "__main__":
    unittest.main()
