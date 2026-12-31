"""Wave-1 Batch 3 control/setup/CLI regression tests for v0.2.48:
- #11273: Docker discovery.data_dir_of() never returns filesystem root '/'
- #12447: preserve explicit --prefill 4096 when args_written is absent
- #12476: reuse prepared trunk40 when redundant raw shard1 was removed (0 re-download)
- #12490: Terminal Advanced step resolves shape engine (q4_lite) when main engine absent
- #12438: relative qwen4exp.strata_experts path resolves cleanly across Windows/WSL bind mounts
- #12563: Windows dual-Arc detection (exclude integrated Arc iGPU, drop ZE_ENABLE_PCI_ID_DEVICE_ORDER, Mac guard, doctor warnings)
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from serve import qwen4_kind, server  # noqa: E402
from strata_cli.launch import app as launch_app, settings as launch_settings  # noqa: E402
from strata_control import discovery, doctor, drafting, engine_component, intel_app, qwen4_family  # noqa: E402


class TestDockerDiscoveryRoot11273(unittest.TestCase):
    def test_root_models_mount_never_returns_root_dir(self):
        # Simulate Docker bind mount: /models/nemochonk-strata/NemoChonk-Nano-95B-A7B-Compact.strata
        fp = discovery.Footprint(weights=[PurePosixPath("/models/nemochonk-strata/NemoChonk-Nano-95B-A7B-Compact.strata")])
        # On Windows Path("/models/...") has drive-less root "\\", whose parent == itself.
        fp_native = discovery.Footprint(weights=[Path("/models/nemochonk-strata/NemoChonk-Nano-95B-A7B-Compact.strata")])
        self.assertIsNone(discovery.data_dir_of(fp_native))
        self.assertIsNone(discovery.data_dir_of(fp))
        # Normal nested layout still resolves its data folder cleanly.
        fp_ok = discovery.Footprint(weights=[Path("/data/Strata-data/models/nemochonk-strata/Compact.strata")])
        self.assertEqual(discovery.data_dir_of(fp_ok), Path("/data/Strata-data"))
        # drafting.data_dir_of also never returns root.
        self.assertIsNone(drafting.data_dir_of(["--model", "/models/nemochonk-strata/Compact.strata"]))
        self.assertEqual(drafting.data_dir_of(["--model", "/data/Strata-data/models/nemochonk-strata/Compact.strata"]), Path("/data/Strata-data"))


class TestPreservePrefillWithoutArgsWritten12447(unittest.TestCase):
    def test_hand_maintained_config_without_args_written_keeps_prefill_4096(self):
        cfg = {
            "arch": qwen4_family.ARCH,
            "model_name": "qwen4-35b-a3b-ud-iq4_xs",
            "backend": "cuda",
            "args": ["--native", "m.gguf", "--prefill", "4096"],
        }
        out = qwen4_kind._with_a2_prefill_default(cfg, list(cfg["args"]), engine_version="0.1.98", vram_gib=22.0, announce=False)
        self.assertEqual(out[out.index("--prefill") + 1], "4096")

    def test_setup_written_config_with_args_written_upgrades_to_auto(self):
        cfg = {
            "arch": qwen4_family.ARCH,
            "model_name": "qwen4-35b-a3b-ud-iq4_xs",
            "backend": "cuda",
            "args": ["--native", "m.gguf", "--prefill", "4096"],
            "args_written": ["--native", "m.gguf", "--prefill", "4096"],
        }
        out = qwen4_kind._with_a2_prefill_default(cfg, list(cfg["args"]), engine_version="0.1.98", vram_gib=22.0, announce=False)
        self.assertEqual(out[out.index("--prefill") + 1], "auto")


class TestRelativeStrataExperts12438(unittest.TestCase):
    def test_relative_strata_path_matches_on_same_folder_layout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strata = root / "Qwen4-35B-A3B-Compact.strata"
            strata.write_bytes(b"STRATA")
            gguf = root / "main" / "compact" / "Compact.gguf"
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"GGUF")
            rel = "../../Qwen4-35B-A3B-Compact.strata"
            with mock.patch.object(setup, "gguf_strata_experts_path", return_value=rel):
                self.assertTrue(setup.qwen4_gguf_names_this_strata(gguf, strata))
            with mock.patch.object(qwen4_family, "_gguf_strata_experts_path", return_value=rel):
                self.assertTrue(qwen4_family._legacy_main_matches(gguf, strata))
            # A foreign Linux absolute path read on Windows does NOT match -> triggers clean rebuild.
            with mock.patch.object(setup, "gguf_strata_experts_path", return_value="/data/other/Qwen4-35B-A3B-Compact.strata"):
                self.assertFalse(setup.qwen4_gguf_names_this_strata(gguf, strata))


class TestReusePreparedTrunk12476(unittest.TestCase):
    def test_qwen4_gguf_prepare_skips_resplit_when_reusing_existing_trunk(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trunk = root / qwen4_family.gguf_trunk_view("UD-IQ4_XS")
            trunk.write_bytes(b"GGUF" + b"\x00" * 64)
            pack = root / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("ok\n", encoding="utf-8")
            (pack / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(setup, "own_gguf_is_whole", return_value=True), \
                    mock.patch.object(setup, "prepared_again"), \
                    mock.patch.object(qwen4_family, "validate_gguf_header_before_copy", return_value={"ok": True}), \
                    mock.patch.object(setup, "run") as m_run:
                got = setup.qwen4_gguf_prepare(root, trunk, pack, "UD-IQ4_XS", backend="cuda", direct_native=False)
            self.assertEqual(got, trunk)
            m_run.assert_not_called()


class TestTerminalAdvancedShapeEngine12490(unittest.TestCase):
    def test_engine_exe_prefers_shape_engine_when_main_engine_missing(self):
        with tempfile.TemporaryDirectory() as td:
            fake_exe = Path(td) / "strata-q4-lite.exe"
            fake_exe.write_bytes(b"MZ")
            fake_cat = SimpleNamespace(
                engine_report=lambda: {"usable": False, "engine": {}},
                installed_config=lambda _tag: None,
                tag_of=lambda f, m, c=None: f"{f}-{m}",
            )
            wizard = object.__new__(launch_app.Ctx)
            wizard.catalog = fake_cat
            wizard.settings = launch_settings.LaunchSettings(family="qwen4-35b-a3b", model="Compact")
            with mock.patch("strata_control.shape_engine.find", return_value=SimpleNamespace(exe=fake_exe)):
                self.assertEqual(wizard.engine_exe(), str(fake_exe))


class TestWindowsDualArc12563(unittest.TestCase):
    def test_igpu_excluded_from_windows_arc_cards_and_archs(self):
        adapters = [
            {"vendor": "8086", "device": 0x7d55, "name": "Intel(R) Arc(TM) Graphics", "vram_gb": 19.0},
            {"vendor": "8086", "device": 0x56a0, "name": "Intel(R) Arc(TM) A770 Graphics", "vram_gb": 16.0},
        ]
        self.assertTrue(intel_app.is_windows_intel_igpu(adapters[0]))
        self.assertFalse(intel_app.is_windows_intel_igpu(adapters[1]))
        cards = intel_app.windows_arc_cards(adapters)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["name"], "Intel(R) Arc(TM) A770 Graphics")
        self.assertEqual(cards[0]["index"], 0)
        # Discrete arch only (no intel-other poisoning feed match).
        self.assertEqual(intel_app.windows_intel_archs(adapters), ["acm-g10"])

    def test_mac_never_lists_intel_arc_cards(self):
        self.assertFalse(intel_app.cards_supported_here("darwin"))
        self.assertFalse(intel_app.route_here("glimmer", "darwin"))
        self.assertFalse(intel_app.route_here("nemochonk", "darwin"))

    def test_windows_display_adapters_drops_stale_same_vendor_via_native_cfgmgr32(self):
        reg = [
            {"vendor": "10de", "device": 0x2684, "name": "Removed RTX 4090", "vram_gb": 24.0},
            {"vendor": "10de", "device": 0x2489, "name": "Present RTX 3060 Ti", "vram_gb": 8.0},
        ]
        live = [{"vendor": "10de", "device": 0x2489}]
        with mock.patch.object(engine_component, "_windows_display_adapters_registry", return_value=reg), \
                mock.patch.object(engine_component, "_windows_present_adapters_native", return_value=live), \
                mock.patch.object(engine_component, "_windows_adapters_cim") as m_cim:
            got = engine_component.windows_display_adapters()
        self.assertEqual([a["device"] for a in got], [0x2489])
        m_cim.assert_not_called()

    def test_windows_sycl_child_env_drops_inherited_pci_order_var(self):
        cfg = {"backend": "sycl", "gpu": 0, "args": ["--model", "m.strata"]}
        with mock.patch.dict(os.environ, {"ZE_ENABLE_PCI_ID_DEVICE_ORDER": "1"}, clear=False), \
                mock.patch.object(os, "name", "nt"):
            env = server.child_env(cfg)
        self.assertNotIn("ZE_ENABLE_PCI_ID_DEVICE_ORDER", env)
        self.assertEqual(env.get("ZE_AFFINITY_MASK"), "0")

    def test_doctor_intel_dual_gpu_and_order_var_warnings(self):
        w1 = doctor._intel_device_order_issue("sycl", {}, environ={"ZE_ENABLE_PCI_ID_DEVICE_ORDER": "1"})
        self.assertIsNotNone(w1)
        self.assertEqual(w1["code"], "INTEL_DEVICE_ORDER_VARIABLE_SET")
        self.assertIsNone(doctor._intel_device_order_issue("sycl", {}, environ={}))
        w2 = doctor._intel_device_choice_issue("sycl", {"backend": "sycl"}, intel_count=2)
        self.assertIsNotNone(w2)
        self.assertEqual(w2["code"], "INTEL_DEVICE_CHOICE_UNCLEAR")
        self.assertIsNone(doctor._intel_device_choice_issue("sycl", {"backend": "sycl", "gpu": 0}, intel_count=2))


if __name__ == "__main__":
    unittest.main()
