"""Follow-up P0 & owner-approved regression tests for v0.2.48:
- F22: UD-Q8_K_XL Dynamic v3.5 (e1bd2361) primary + normal v2 (252c8a4e / 85a51187) accepted with zero forced re-download
- #12619: --conversation-spill-persist is opt-in (default off)
- #12648: Linux Intel Arc A770 on `xe` driver classified as discrete `arc_a`, not `intel_igpu` (Auto -> MTP)
- #12644: multi-GPU vision VRAM reserve maps physical cuda_device through ordered_gpus(cfg) stage order
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind, server  # noqa: E402
from strata_control import drafting, qwen4_family  # noqa: E402


class TestF22UdQ8KxlDualVersion(unittest.TestCase):
    def test_v35_is_primary_and_both_v35_and_v2_shas_verify_cleanly(self):
        v35_size = 41_651_081_312
        v35_sha = "2a199b175fe27557ead317ce53982960ea8c9d507fa35cee965664155fe572de"
        v2_size = 40_530_169_952
        v2_sha = "30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8"
        v2_dec4_sha = "fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7"

        # Primary download uses Dynamic v3.5 revision e1bd2361
        self.assertEqual(qwen4_family.gguf_source("UD-Q8_K_XL", "shard1"), (qwen4_family.GGUF_REPO, qwen4_family.GGUF_REVISION))
        self.assertEqual(qwen4_family.GGUF_QUANTS["UD-Q8_K_XL"]["shard1"][1:], (v35_size, v35_sha))

        # Both v3.5 and v2 sizes & SHAs are accepted locally (zero forced re-download)
        pin_v35 = qwen4_family.gguf_pin_for_size("UD-Q8_K_XL", "shard1", v35_size)
        pin_v2 = qwen4_family.gguf_pin_for_size("UD-Q8_K_XL", "shard1", v2_size)
        self.assertIsNotNone(pin_v35)
        self.assertIsNotNone(pin_v2)
        self.assertEqual(pin_v35[2], v35_sha)
        self.assertEqual(pin_v2[2], v2_sha)

        all_shas = {p[2] for p in qwen4_family.gguf_shard1_pins("UD-Q8_K_XL")}
        self.assertIn(v35_sha, all_shas)
        self.assertIn(v2_sha, all_shas)
        self.assertIn(v2_dec4_sha, all_shas)
        self.assertEqual(qwen4_family.build_for_shard1("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", v35_size), "UD-Q8_K_XL")
        self.assertEqual(qwen4_family.build_for_shard1("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", v2_size), "UD-Q8_K_XL")


class TestSpillPersistOptIn12619(unittest.TestCase):
    def test_conversation_spill_persist_not_auto_injected_by_default(self):
        cfg = {"arch": qwen4_family.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "cuda"}
        args = ["--native", "/m/s1.gguf", "--pack", "/data/packs/q4"]
        out = qwen4_kind.conversation_spill_args(cfg, args, takes_flag=lambda f: True)
        self.assertNotIn("--conversation-spill-persist", out)
        out_on = qwen4_kind.conversation_spill_args({**cfg, "conversation_spill_persist": True}, args, takes_flag=lambda f: True)
        self.assertIn("--conversation-spill-persist", out_on)


class TestLinuxArcA770XeDriver12648(unittest.TestCase):
    def test_a770_on_xe_driver_is_arc_a_and_auto_chooses_mtp(self):
        self.assertEqual(drafting.sycl_arch_of_pci("xe", "0x56a0"), "arc_a")
        self.assertEqual(drafting.sycl_arch_of_pci("i915", "0x56a0"), "arc_a")
        self.assertEqual(drafting.sycl_arch_of_pci("xe", "0x56b1"), "arc_a_pro")
        self.assertEqual(drafting.sycl_arch_of_pci("xe", "0xe223"), "arc_b")
        self.assertEqual(drafting.sycl_arch_of_pci("xe", "0x7d55"), "intel_igpu")
        self.assertFalse(drafting.qwen4_sycl_auto_dflash2("sycl", ["arc_a"]))
        self.assertEqual(drafting.choice_of("auto", model_name="qwen4-35b-a3b-compact", backend="sycl", archs=["arc_a"], vram_mib=24576), "mtp")
        self.assertNotEqual(drafting.choice_of("auto", model_name="qwen4-35b-a3b-ud-q4_k_xl", backend="sycl", archs=["arc_a"], vram_mib=16384), "dflash2")


class TestMultiGpuVisionTargetDevice12644(unittest.TestCase):
    def test_physical_cuda_device_maps_to_stage_ordinal(self):
        svc = object.__new__(server.Service)
        svc.vision = SimpleNamespace(cuda_device=2)
        svc.gpus = [2, 1, 0, 3]
        # Physical GPU 2 is stage ordinal 0 (CUDA0)
        self.assertEqual(svc._vision_target_device(), 0)
        # Physical GPU 0 is stage ordinal 2 (CUDA2)
        svc.vision = SimpleNamespace(cuda_device=0)
        self.assertEqual(svc._vision_target_device(), 2)
        # Physical GPU not in engine's card list returns None (never shrinks wrong card)
        svc.vision = SimpleNamespace(cuda_device=5)
        self.assertIsNone(svc._vision_target_device())
        # When engine gpus is empty (identity), preserves explicit physical index
        svc.gpus = []
        svc.vision = SimpleNamespace(cuda_device=1)
        self.assertEqual(svc._vision_target_device(), 1)

    def test_12583_12641_want_shape_cli_and_updater(self):
        """#12583 / #12641: `strata update --want-shape hy4` installs a missing shape engine without pulling generic qwen."""
        import argparse
        from unittest.mock import patch
        from strata_cli import update_cmd
        from strata_control import updater, shape_engine

        root_p = argparse.ArgumentParser()
        sp = root_p.add_subparsers(dest="cmd")
        comp_p = sp.add_parser("components")
        comp_sp = comp_p.add_subparsers(dest="components_command")
        update_cmd.add_parsers(sp, comp_sp)
        parsed = root_p.parse_args(["update", "--no-control", "--want-shape", "hy4"])
        self.assertEqual(parsed.want_shape, ["hy4"])
        self.assertIn("--want-shape", update_cmd._handoff_argv(parsed))

        calls = []
        fake_ctx = SimpleNamespace(components=Path("."), serving=lambda: [])
        with patch.object(shape_engine, "update_one", side_effect=lambda ctx, feed, shape, install_missing=True: (
            calls.append((shape, install_missing)) or {"component": shape_engine.component_id(shape), "shape": shape, "status": "installed", "changed": True}
        )):
            steps = updater._shape_steps(fake_ctx, object(), True, want_shapes=("hy4",))
            self.assertEqual(len(steps), 1)
            self.assertEqual(steps[0][0], "strata-hy4")
            row = steps[0][1]()
            self.assertEqual(row["status"], "installed")
            self.assertEqual(calls, [("hy4", True)])


class TestEngineErrStdoutAndExitCodeReap(unittest.TestCase):
    """Engine ERR stdout diagnosability (pre-READY & post-READY) and Windows 0xC0000005 exit_code race fix."""

    def test_pre_ready_stdout_err_captured_in_log_and_engine_died(self):
        import io
        import tempfile
        from unittest.mock import patch
        from serve import server

        class _FakeInitFailProc:
            pid = 99911
            returncode = 1
            def __init__(self):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("INFO engine=0.1.99\nERR init: missing required tensor blk.0.attn_q.weight\n")
            def poll(self):
                return self.returncode
            def wait(self, timeout=None):
                return self.returncode
            def kill(self):
                pass

        with tempfile.TemporaryDirectory() as d:
            log_file = Path(d) / "hy4.log"
            log_file.write_text("benign stderr banner\n", encoding="utf-8")
            with patch.object(server, "popen", return_value=_FakeInitFailProc()), \
                 patch.object(server, "end_leftover_engines"), \
                 patch.object(server.oomd_pacer, "make_room"), \
                 patch.object(server.oomd_pacer, "start"), \
                 patch.object(server, "START_RETRIES", 0):
                with self.assertRaises(server.EngineDied) as ctx:
                    server.StrataEngine("strata-hy4-gguf", ["--model", "m.gguf"], cwd=d, log=str(log_file))
            msg = str(ctx.exception)
            self.assertIn("ERR init: missing required tensor blk.0.attn_q.weight", msg)
            log_text = log_file.read_text(encoding="utf-8")
            self.assertIn("native ERR init: missing required tensor blk.0.attn_q.weight", log_text)

    def test_pump_waits_briefly_for_windows_crash_exit_code_and_preserves_stdout_err(self):
        import io
        import queue
        from serve import server

        class _DelayedCrashProc:
            """Simulates Windows 0xC0000005 where poll() is None right at stdout EOF but wait() returns 3221225477."""
            pid = 99922
            def __init__(self):
                self.stdout = io.StringIO("ERR runtime: illegal memory access in layer 4\nSTAT done=0\n")
                self.returncode = None
                self.waited = False
            def poll(self):
                return self.returncode
            def wait(self, timeout=None):
                self.waited = True
                self.returncode = 3221225477  # 0xC0000005
                return self.returncode

        eng = server.StrataEngine.__new__(server.StrataEngine)
        proc = _DelayedCrashProc()
        eng.proc = proc
        eng.lines = queue.Queue()
        eng.slot_q = []
        eng.slot_busy = []
        eng.log = io.StringIO()
        eng.log_path = None
        eng.last_err = None
        eng._last_exit_code = None
        eng.ended = False
        eng.unloaded = False
        eng.closing = False
        eng.starting = False
        seen_rc = []
        eng._on_death_cb = lambda rc: seen_rc.append(rc)

        eng._pump()

        self.assertTrue(proc.waited)
        self.assertEqual(seen_rc, [3221225477])
        self.assertEqual(eng.exit_code(), 3221225477)
        self.assertEqual(eng.last_err, "runtime: illegal memory access in layer 4")
        self.assertIn("native ERR runtime: illegal memory access in layer 4", eng.log.getvalue())
        died_msg = str(eng._engine_died())
        self.assertIn("0xC0000005", died_msg)
        self.assertIn("runtime: illegal memory access in layer 4", died_msg)


class TestHy4VisionShardHydration12610(unittest.TestCase):
    """#12610: hy4-flash launch must hydrate model_path & vision_shard from base config before hy4_flash.defaults()."""

    def test_hy4_base_paths_and_build_config_vision_on(self):
        import json
        import tempfile
        from unittest.mock import patch
        from strata_cli.launch import runner, settings as S
        from strata_control import hy4_flash

        with tempfile.TemporaryDirectory() as d:
            import struct
            root = Path(d)
            model = root / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"
            mmproj = root / "mmproj-Hy4.1-flash-Q8_0.gguf"
            gguf_v3 = struct.pack("<4sIQQ", b"GGUF", 3, 0, 0) + b"\x00" * 32
            model.write_bytes(gguf_v3)
            mmproj.write_bytes(gguf_v3)
            base_cfg = {
                "arch": "hy4-flash",
                "backend": "cuda",
                "exe": "strata-hy4-gguf",
                "args": ["--native", str(model), "--vision-shard", str(mmproj), "--context", "32768"],
            }
            m_path, v_path = runner._hy4_base_paths(base_cfg)
            self.assertEqual(m_path, str(model))
            self.assertEqual(v_path, str(mmproj))

            # Simulate an installed-model launch where CLI LaunchSettings has model_path=None and vision="on"
            s = S.LaunchSettings(family="hy4-flash", model="GSQ-RCO-IQ2_XXS", vision="on", tune="skip", split_engine="off")
            self.assertIsNone(s.model_path)
            s.model_path = m_path
            s._base_vision_shard = v_path
            fake_comp = SimpleNamespace(
                raw={"gpus": [{"vendor": "nvidia", "index": 0, "vram_gb": 16, "name": "RTX 5080"}]},
                usable_gpus=[{"vendor": "nvidia", "index": 0, "vram_gb": 16, "name": "RTX 5080"}],
                ram_gb=64,
                engine_vendor="nvidia",
            )
            with patch.object(hy4_flash, "require_gguf_engine"), \
                 patch.object(hy4_flash, "find_engine", return_value=Path("strata-hy4-gguf")), \
                 patch.object(hy4_flash, "runtime_capabilities", return_value={"vision", "dfly21"}):
                hy4_flash.defaults(s, fake_comp, root)
            self.assertEqual(hy4_flash.vision_shard(s).resolve(), mmproj.resolve())

            # Also verify when base_cfg has --native ONLY (no --vision-shard yet) and mmproj sits beside the model:
            # vision_shard() discovers mmproj from hydrated model_path AND derive_config injects --vision-shard!
            base_no_vis = {
                "arch": "hy4-flash",
                "backend": "cuda",
                "exe": "strata-hy4-gguf",
                "args": ["--native", str(model), "--context", "32768"],
            }
            from strata_control import tune_knobs
            s2 = S.LaunchSettings(family="hy4-flash", model="GSQ-RCO-IQ2_XXS", vision="gpu", tune="skip", split_engine="off")
            out = runner.derive_config(base_no_vis, s2, bool_flags=tune_knobs.BOOL_FLAGS, log=str(root / "e.log"))
            self.assertIn("--vision-shard", out["args"])
            self.assertEqual(Path(out["args"][out["args"].index("--vision-shard") + 1]).resolve(), mmproj.resolve())
            self.assertIn("--vision-mode", out["args"])
            self.assertEqual(out["args"][out["args"].index("--vision-mode") + 1], "gpu")

    def test_12623_strip_draft_args_drops_prefill_head_alias(self):
        """#12623: A15 cautious fallback dropping --mtp/--draft must also drop --prefill-head-alias so restart doesn't exit 2."""
        from serve import server
        argv = [
            "--vision", "--expert-cache", "auto", "--prefill-head-alias",
            "--mtp", "/m/mtp-rt", "--spec", "4", "--mtp-draft-vocab", "/m/draft_vocab.bin",
            "--vram-elastic", "--max-context", "262144",
        ]
        stripped = server.strip_draft_args(argv, exe="strata", backend="cuda")
        self.assertNotIn("--prefill-head-alias", stripped)
        self.assertNotIn("--mtp", stripped)
        self.assertNotIn("--mtp-draft-vocab", stripped)
        self.assertIn("--vram-elastic", stripped)
        self.assertIn("--expert-cache", stripped)


if __name__ == "__main__":
    unittest.main()
