"""serve/server.py: the run settings' "gpu_roles" (Main / Helper / Off) become the engine's card list, Main LAST, Off left out."""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import card_roles_lines, child_env, gpu_list, map_hip_devices_by_cards, ordered_gpus, parse_hip_devices  # noqa: E402


class Roles(unittest.TestCase):
    def test_roles_alone_give_the_order_main_last_and_off_left_out(self):
        cfg = {"gpu_roles": {"0": "helper", "1": "main", "2": "off"}, "args": []}
        self.assertEqual(gpu_list(cfg), [0, 1])
        self.assertEqual(gpu_list({"gpu_roles": {"0": "main", "1": "helper"}, "args": []}), [1, 0])
        env = child_env({"gpu_roles": {"0": "main", "1": "helper", "2": "off"}, "args": []})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1,0")

    def test_the_mirror_is_used_and_never_re_sorted_by_speed(self):
        cfg = {"gpu_roles": {"0": "main", "1": "helper"}, "gpu": [1, 0], "gpu_order": "as_given", "args": []}
        self.assertEqual(ordered_gpus(cfg, {0: 1.0, 1: 9.0}), [1, 0])             # the faster card is Helper on purpose
        cfg2 = {"gpu_roles": {"0": "main", "1": "helper"}, "gpu": [1, 0], "args": []}      # even without gpu_order
        self.assertEqual(ordered_gpus(cfg2, {0: 1.0, 1: 9.0}), [1, 0])

    def test_one_card_on(self):
        cfg = {"gpu_roles": {"0": "off", "1": "main"}, "gpu": 1, "gpu_order": "as_given", "args": []}
        self.assertEqual(gpu_list(cfg), [1])
        self.assertEqual(child_env(cfg)["CUDA_VISIBLE_DEVICES"], "1")

    def test_a_hand_edited_gpu_wins(self):
        cfg = {"gpu_roles": {"0": "helper", "1": "main"}, "gpu": [1, 0], "gpu_order": "as_given", "args": []}
        self.assertEqual(gpu_list(cfg), [1, 0])
        self.assertTrue(any("edited by hand" in l for l in card_roles_lines(cfg)))
        self.assertEqual(ordered_gpus({**cfg, "gpu_order": None}, {0: 1.0, 1: 9.0}), [0, 1])       # the legacy rule again

    def test_bad_roles_are_ignored(self):
        for bad in ({"0": "boss"}, {"0": "main", "1": "main"}, "x", {}):
            self.assertEqual(gpu_list({"gpu_roles": bad, "gpu": 1, "args": []}), [1])

    def test_legacy_settings_are_untouched(self):
        self.assertEqual(gpu_list({"gpu": "0,2", "args": []}), [0, 2])
        self.assertEqual(gpu_list({"args": []}), [])
        self.assertEqual(card_roles_lines({"gpu": [1, 0], "args": []}), [])

    def test_the_log_line_names_every_role(self):
        lines = card_roles_lines({"gpu_roles": {"0": "helper", "1": "main", "2": "off"}, "gpu": [0, 1], "args": []})
        self.assertEqual(lines, ["[strata] card roles: Main GPU 1, Helper GPU 0, Off GPU 2 (numbers as nvidia-smi gives them)"])

    def test_every_card_off(self):
        cfg = {"gpu_roles": {"0": "off", "1": "off"}, "gpu": [], "gpu_none": True, "args": []}
        self.assertEqual(gpu_list(cfg), [])
        env = child_env(cfg)
        self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["HIP_VISIBLE_DEVICES"]), ("", ""))
        with self.assertRaises(SystemExit) as e:
            card_roles_lines(cfg)                                                   # a CUDA engine cannot start without a card: said plainly
        self.assertIn("Turn a card on", str(e.exception))
        cpu = card_roles_lines({**cfg, "backend": "cpu"})
        self.assertIn("Performance is degraded on CPU only.", cpu[0])

    def test_map_hip_devices_by_cards_resolves_windows_order_mismatch(self):
        devices = [
            {"index": 0, "name": "AMD Radeon RX 9060 XT", "arch": "gfx1200", "vram_gb": 15.9},
            {"index": 1, "name": "AMD Radeon RX 6700S", "arch": "gfx1032", "vram_gb": 8.0},
            {"index": 2, "name": "AMD Radeon(TM) Graphics", "arch": "gfx1035", "vram_gb": 19.7},
        ]
        cards = {"0": "RX 6700S", "1": "RX 9060 XT", "2": "Radeon(TM) Graphics"}
        self.assertEqual(map_hip_devices_by_cards([1], cards, devices), [0])
        self.assertEqual(map_hip_devices_by_cards([0], cards, devices), [1])
        self.assertEqual(map_hip_devices_by_cards([0, 1], cards, devices), [1, 0])
        cards_bus = {"0": "RX 6700S|0000:03:00.0", "1": "RX 9060 XT|0000:04:00.0"}
        self.assertEqual(map_hip_devices_by_cards([1], cards_bus, devices), [0])
        # Identical duplicate names without PCI bus IDs are ambiguous and must not be guessed
        dup_devs = [
            {"index": 0, "name": "AMD Radeon RX 7900 XTX"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX"},
        ]
        dup_cards = {"0": "RX 7900 XTX|0000:03:00.0", "1": "RX 7900 XTX|0000:04:00.0"}
        self.assertIsNone(map_hip_devices_by_cards([0], dup_cards, dup_devs))
        self.assertIsNone(map_hip_devices_by_cards([1], dup_cards, dup_devs))
        self.assertIsNone(map_hip_devices_by_cards([0, 1], dup_cards, dup_devs))
        # Reversed identical duplicate names resolve cleanly when PCI bus IDs are supplied by both sides
        dup_devs_pci = [
            {"index": 0, "name": "AMD Radeon RX 7900 XTX", "bus": "0000:04:00.0"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX", "bus": "0000:03:00.0"},
        ]
        self.assertEqual(map_hip_devices_by_cards([1], dup_cards, dup_devs_pci), [0])
        self.assertEqual(map_hip_devices_by_cards([0], dup_cards, dup_devs_pci), [1])
        self.assertEqual(map_hip_devices_by_cards([0, 1], dup_cards, dup_devs_pci), [1, 0])
        # Domain-padded and short BDF spellings normalize to the same PCI identity
        dup_devs_mixed_bdf = [
            {"index": 0, "name": "AMD Radeon RX 7900 XTX", "bus": "00000000:04:00.0"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX", "bus": "03:00.0"},
        ]
        self.assertEqual(map_hip_devices_by_cards([0, 1], dup_cards, dup_devs_mixed_bdf), [1, 0])
        # Mixed rig (2x identical + 1x unique) without PCI IDs: selecting only the unique card still maps
        mixed_cards = {"0": "RX 7900 XTX", "1": "RX 7900 XTX", "2": "RX 9060 XT"}
        mixed_devs = [
            {"index": 0, "name": "AMD Radeon RX 9060 XT"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX"},
            {"index": 2, "name": "AMD Radeon RX 7900 XTX"},
        ]
        self.assertEqual(map_hip_devices_by_cards([2], mixed_cards, mixed_devs), [0])
        self.assertIsNone(map_hip_devices_by_cards([0], mixed_cards, mixed_devs))
        self.assertIsNone(map_hip_devices_by_cards([0, 2], mixed_cards, mixed_devs))
        self.assertIsNone(map_hip_devices_by_cards([1], {"0": "RX 6700S"}, devices))

    def test_parse_hip_devices_and_child_env_duplicate_cards(self):
        parsed = parse_hip_devices(
            "device 0: AMD Radeon RX 7900 XTX\n"
            "  arch gfx1100, 24.0 GiB, wave32, pci 0000:04:00.0\n"
            "device 1: AMD Radeon RX 7900 XTX\n"
            "  arch gfx1100, 24.0 GiB, wave32\n"
            "  pci: 0000:03:00.0\n"
        )
        self.assertEqual([d["bus"] for d in parsed], ["0000:04:00.0", "0000:03:00.0"])
        probe_no_pci = (
            "device 0: AMD Radeon RX 7900 XTX\n"
            "  arch gfx1100, 24.0 GiB, wave32\n"
            "device 1: AMD Radeon RX 7900 XTX\n"
            "  arch gfx1100, 24.0 GiB, wave32\n"
        )
        probe_with_pci = (
            "device 0: AMD Radeon RX 7900 XTX\n"
            "  arch gfx1100, 24.0 GiB, wave32, pci 0000:04:00.0\n"
            "device 1: AMD Radeon RX 7900 XTX\n"
            "  arch gfx1100, 24.0 GiB, wave32, pci 0000:03:00.0\n"
        )
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / ("strata.exe" if os.name == "nt" else "strata")
            probe = Path(td) / ("strata-device.exe" if os.name == "nt" else "strata-device")
            exe.write_bytes(b"")
            probe.write_bytes(b"")
            base = {
                "backend": "hip",
                "exe": str(exe),
                "gpu_cards": {"0": "RX 7900 XTX|0000:03:00.0", "1": "RX 7900 XTX|0000:04:00.0"},
                "args": [],
            }
            # Without PCI IDs from strata-device: skip automatic remapping and warn to set an explicit ordinal
            buf = io.StringIO()
            with mock.patch("serve.server.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=probe_no_pci, stderr="")), \
                    contextlib.redirect_stdout(buf):
                env = child_env({**base, "gpu_roles": {"0": "off", "1": "main"}})
            self.assertEqual(env["HIP_VISIBLE_DEVICES"], "1")
            out = buf.getvalue()
            self.assertIn("cannot map OS [1] automatically", out)
            self.assertIn("hip_ordinal", out)
            self.assertIn("HIP_VISIBLE_DEVICES", out)
            # With PCI IDs from strata-device: reversed duplicate cards map accurately
            with mock.patch("serve.server.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=probe_with_pci, stderr="")):
                env_one = child_env({**base, "gpu_roles": {"0": "off", "1": "main"}})
                env_two = child_env({**base, "gpu_roles": {"0": "helper", "1": "main"}})
            self.assertEqual(env_one["HIP_VISIBLE_DEVICES"], "0")
            self.assertEqual(env_two["HIP_VISIBLE_DEVICES"], "1,0")

    def test_child_env_hip_translates_gpu_cards_via_strata_device(self):
        probe_out = (
            "device 0: AMD Radeon RX 9060 XT\n"
            "  arch gfx1200, 15.9 GiB, wave32\n"
            "device 1: AMD Radeon RX 6700S\n"
            "  arch gfx1032, 8.0 GiB, wave32\n"
            "device 2: AMD Radeon(TM) Graphics\n"
            "  arch gfx1035, 19.7 GiB, wave32\n"
        )
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / ("strata.exe" if os.name == "nt" else "strata")
            probe = Path(td) / ("strata-device.exe" if os.name == "nt" else "strata-device")
            exe.write_bytes(b"")
            probe.write_bytes(b"")
            seen_probe_envs: list[dict] = []

            def fake_run(cmd, **kw):
                seen_probe_envs.append(dict(kw.get("env") or {}))
                return subprocess.CompletedProcess(cmd, 0, stdout=probe_out, stderr="")

            base = {
                "backend": "hip",
                "exe": str(exe),
                "gpu_cards": {"0": "RX 6700S", "1": "RX 9060 XT", "2": "Radeon(TM) Graphics"},
                "args": [],
            }
            with mock.patch("serve.server.subprocess.run", side_effect=fake_run):
                # Selecting RX 9060 XT (WMI 1) maps to HIP 0, and probe runs without pre-filtering HIP_VISIBLE_DEVICES
                env1 = child_env({**base, "gpu_roles": {"0": "off", "1": "main", "2": "off"}})
                self.assertEqual(env1["HIP_VISIBLE_DEVICES"], "0")
                self.assertNotIn("HIP_VISIBLE_DEVICES", seen_probe_envs[-1])
                # Helper=RX 6700S (WMI 0), Main=RX 9060 XT (WMI 1) -> HIP 1,0 (Helper first, Main last)
                env2 = child_env({**base, "gpu_roles": {"0": "helper", "1": "main", "2": "off"}})
                self.assertEqual(env2["HIP_VISIBLE_DEVICES"], "1,0")
                # Explicit cfg["env"]["HIP_VISIBLE_DEVICES"] still wins
                env3 = child_env({**base, "gpu_roles": {"0": "off", "1": "main", "2": "off"}, "env": {"HIP_VISIBLE_DEVICES": "1"}})
                self.assertEqual(env3["HIP_VISIBLE_DEVICES"], "1")
                # Explicit hip_ordinal for single-card config still wins
                env4 = child_env({**base, "gpu_roles": {"0": "off", "1": "main", "2": "off"}, "hip_ordinal": 2})
                self.assertEqual(env4["HIP_VISIBLE_DEVICES"], "2")
                # Hand-edited/stale gpu that disagrees with gpu_roles (gpu_roles_active=False) is NOT remapped via gpu_cards
                env5 = child_env({**base, "gpu_roles": {"0": "off", "1": "main", "2": "off"}, "gpu": 0})
                self.assertEqual(env5["HIP_VISIBLE_DEVICES"], "0")


if __name__ == "__main__":
    unittest.main()
