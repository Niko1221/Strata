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
REPO = TERMINAL.parent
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


class TestPreRcSecurityAndP0Sweep12652To12675(unittest.TestCase):
    """Pre-RC sweep regression tests for #12652, #12670, #12672, #12675."""

    def test_12652_bundled_node_pinned_to_patched_24x_with_matching_sha(self):
        """#12652 (CVE-2026-111497): fetch-node.ps1, fetch-node.sh, and main.rs pin Node >= 24.22.1 with matching SHAs."""
        import re
        ps1 = (REPO / "app" / "desktop" / "scripts" / "fetch-node.ps1").read_text(encoding="utf-8")
        sh = (REPO / "app" / "desktop" / "scripts" / "fetch-node.sh").read_text(encoding="utf-8")
        main_rs = (REPO / "app" / "desktop" / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")

        m_ps1 = re.search(r"else\s*\{\s*'(\d+\.\d+\.\d+)'\s*\}", ps1)
        m_sh = re.search(r'NODE_VERSION="\$\{STRATA_NODE_VERSION:-(\d+\.\d+\.\d+)\}"', sh)
        self.assertIsNotNone(m_ps1)
        self.assertIsNotNone(m_sh)
        ver = m_ps1.group(1)
        self.assertEqual(ver, m_sh.group(1))
        parts = tuple(int(x) for x in ver.split("."))
        self.assertGreaterEqual(parts, (24, 22, 1), f"Bundled Node {ver} still vulnerable to CVE-2026-111497")
        self.assertIn(f"node-v{ver}-win-x64", main_rs)
        self.assertIn(f"node-v{ver}-darwin-arm64", main_rs)
        self.assertNotIn("24.12.0", main_rs)

        m_sha_ps1 = re.search(r"\$Expected\s*=\s*'([0-9a-f]{64})'", ps1)
        m_sha_sh = re.search(r'win-x64\)\s+echo\s+"([0-9a-f]{64})"', sh)
        self.assertIsNotNone(m_sha_ps1)
        self.assertIsNotNone(m_sha_sh)
        self.assertEqual(m_sha_ps1.group(1), m_sha_sh.group(1))

    def test_12670_config_component_id_classifies_glimmer_and_shape_paths(self):
        """#12670: Muse-Glimmer & /shapes/<shape>/ configs must never be classified as generic strata-engine."""
        from strata_control import updater

        cases = [
            {"exe": r"C:\Users\u\AppData\Local\Strata\components\shapes\glimmer\engine\0.1.99-win\strata-glimmer.exe", "args": ["--model", "m.gguf"]},
            {"exe": "component:strata-engine", "arch": "glimmer", "args": ["--model", "m.gguf"]},
            {"exe": "component:strata-engine", "arch": "muse-glimmer", "args": ["--model", "m.gguf"]},
            {"exe": "component:strata-engine", "model_name": "muse-glimmer-1.5-30b-q4", "args": ["--model", "m.gguf"]},
            {"exe": "component:strata-engine", "args": ["--native", "/models/Muse-Glimmer-1.5-30B.gguf"]},
        ]
        for cfg in cases:
            self.assertEqual(updater._config_component_id(cfg), "strata-glimmer", f"Failed for {cfg!r}")
            self.assertTrue(updater._is_shape_engine_config(cfg))

        # Generic future shape under /shapes/<shape>/
        self.assertEqual(
            updater._config_component_id({"exe": "/opt/strata/components/shapes/future_moe/engine/0.2.0/strata-future"}),
            "strata-future-moe",
        )
        self.assertEqual(
            updater._config_component_id({"exe": "strata-q4-lite.exe", "args": ["--model", "x.gguf"]}),
            "strata-q4-lite",
        )
        # Generic Qwen3.8-Flash-Next still maps to strata-engine
        self.assertEqual(
            updater._config_component_id({"exe": "component:strata-engine", "model_name": "qwen3.8-flash-next-q4", "args": ["--model", "x.gguf"]}),
            "strata-engine",
        )

    def test_12672_nemochonk_strips_forbidden_penalties_from_config_defaults_and_readiness_surfaces_400_detail(self):
        """#12672: legacy sampling.repetition_penalty=1.1 on NemoChonk must not cause probe_http_400; 400 errors surface detail."""
        from serve.server_parts import http_api
        from strata_control import readiness
        from unittest.mock import patch

        nemo_cfg = {
            "arch": "nemochonk",
            "exe": "component:strata-nemochonk",
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.95,
                "repetition_penalty": 1.1,
                "frequency_penalty": 0.2,
                "presence_penalty": 0.3,
            },
        }
        defaults = http_api.sampling_defaults_from_config(nemo_cfg)
        self.assertEqual(defaults.get("temperature"), 0.6)
        self.assertEqual(defaults.get("top_p"), 0.95)
        self.assertNotIn("repetition_penalty", defaults)
        self.assertNotIn("frequency_penalty", defaults)
        self.assertNotIn("presence_penalty", defaults)

        # Non-NemoChonk models keep repetition_penalty untouched
        qwen_cfg = {"arch": "qwen4exp_q4_lite", "sampling": {"repetition_penalty": 1.1}}
        self.assertEqual(http_api.sampling_defaults_from_config(qwen_cfg).get("repetition_penalty"), 1.1)

        # Readiness probe surfaces HTTP 400 JSON error message cleanly
        class _Resp:
            status = 400
            def read(self, _n):
                return b'{"error": {"message": "repetition_penalty: not supported by NemoChonk"}}'

        class _Conn:
            def __init__(self, *_a, **_kw): pass
            def request(self, *_a, **_kw): pass
            def getresponse(self): return _Resp()
            def close(self): pass

        with patch("http.client.HTTPConnection", _Conn):
            with self.assertRaises(readiness.ReadinessError) as ctx:
                readiness._request("127.0.0.1", 18500, "POST", "/v1/chat/completions", None, 5.0, {"model": "x"})
        self.assertIn("probe_http_400", str(ctx.exception))
        self.assertIn("repetition_penalty: not supported", str(ctx.exception))

    def test_12675_no_plaintext_env_api_key_in_launch_json_and_fail_closed_resolution(self):
        """#12675: env-sourced STRATA_API_KEY / --api-key-env must persist api_key_env, never plaintext api_key, and fail closed."""
        import json
        import os
        import tempfile
        from unittest.mock import patch
        from strata_cli.launch import runner, settings as S
        from strata_control import readiness, runtime, tune_knobs
        from serve import server

        secret = "sk-super-secret-12675-never-on-disk"
        base = {"exe": "component:strata-engine", "args": ["--model", "m.gguf"]}

        # 1) --api-key-env stores api_key_env only, zero plaintext in derived config or to_dict()
        with patch.dict(os.environ, {"MY_STRATA_KEY": secret}, clear=False):
            s = S.LaunchSettings(family="qwen", model="q4", api_key=secret, api_key_env="MY_STRATA_KEY")
            self.assertIsNone(s.to_dict(with_key=True)["api_key"])
            self.assertEqual(s.to_dict(with_key=True)["api_key_env"], "MY_STRATA_KEY")
            derived = runner.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)
            self.assertNotIn("api_key", derived)
            self.assertEqual(derived["api_key_env"], "MY_STRATA_KEY")
            self.assertNotIn(secret, json.dumps(derived))

        # 2) Matching STRATA_API_KEY also writes api_key_env="STRATA_API_KEY" instead of plaintext
        with patch.dict(os.environ, {"STRATA_API_KEY": secret}, clear=False):
            s2 = S.LaunchSettings(family="qwen", model="q4", api_key=secret)
            derived2 = runner.derive_config(base, s2, bool_flags=tune_knobs.BOOL_FLAGS)
            self.assertNotIn("api_key", derived2)
            self.assertEqual(derived2["api_key_env"], "STRATA_API_KEY")
            self.assertNotIn(secret, json.dumps(derived2))

        # 3) readiness._credential resolves api_key_env when set, and raises when missing (fail-closed)
        raw_cfg = json.dumps({"api_key_env": "MY_STRATA_KEY"}).encode("utf-8")
        with patch.dict(os.environ, {"MY_STRATA_KEY": secret}, clear=False):
            env_without_strata = {k: v for k, v in os.environ.items() if k != "STRATA_API_KEY"}
            with patch.dict(os.environ, env_without_strata, clear=True):
                self.assertEqual(readiness._credential(raw_cfg), secret)
        env_missing = {k: v for k, v in os.environ.items() if k not in ("STRATA_API_KEY", "MY_STRATA_KEY")}
        with patch.dict(os.environ, env_missing, clear=True):
            with self.assertRaises(ValueError):
                readiness._credential(raw_cfg)

        # 4) server.main fails closed (exit 2) when api_key_env is unset in environment
        with tempfile.TemporaryDirectory() as d:
            cfg_path = Path(d) / "launch.json"
            cfg_path.write_text(json.dumps({"exe": "strata", "api_key_env": "MISSING_KEY_12675", "args": []}), encoding="utf-8")
            with patch.dict(os.environ, env_missing, clear=True):
                rc = server.main(["--config", str(cfg_path)])
            self.assertEqual(rc, 2)

            # 5) #12528 protection covers api_key_env configs too
            self.assertEqual(runtime._nonempty_api_key(cfg_path), ("env", "MISSING_KEY_12675"))


if __name__ == "__main__":
    unittest.main()
