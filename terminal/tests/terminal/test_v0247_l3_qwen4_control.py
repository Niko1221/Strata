"""Lane 3 (v0.2.47) real-config integration & regression tests (B20).

Covers every Qwen4-35B-A3B Control, Serve, Setup, Mirror & Release Grid fix:
F1, F2, F4, F7, F8, F11, F12, F15, F23, F27, F28, L1/B19, L3, L4/E1, #12187,
plus real non-mocked `Runner(s, catalog=cat)` checks across all 45 Qwen4 GGUF builds + 3 tiers.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
TERMINAL = REPO / "terminal"
for _p in (str(TERMINAL), str(TERMINAL / "tools"), str(REPO / "tools" / "release_grid")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import setup as setup_mod  # noqa: E402
from serve import qwen4_card_env, qwen4_kind, server  # noqa: E402
from strata_cli.launch import catalog as cat_mod, runner as launch_runner, settings as S  # noqa: E402
from strata_control import drafting, dsv41_family, glimmer_family, qwen4_family as q4, qwen4_fit as fit  # noqa: E402
from tools import download_source  # noqa: E402


class TestF1CrashFallbackRealSpawn(unittest.TestCase):
    def test_strip_draft_args_per_engine_contract(self):
        # Native IQ pack: --spec 2 --suffix-draft 0, NEVER --spec 1, NEVER --lookup-max-t
        q4_args = [
            "--pack", "/p", "--native", "/m/q4.gguf", "--mtp", "/m/rt",
            "--spec", "4", "--spec-min-p", "0.5", "--suffix-draft", "3",
            "--lookup-max-t", "12", "--batch-mtp", "--draft-costs", "/c.costs",
            "--draft-costs-key", "engine file 123 bytes", "--max-context", "131072",
        ]
        stripped = server.strip_draft_args(q4_args, exe="/bin/strata", backend="hip")
        self.assertEqual(stripped[stripped.index("--spec") + 1], "2")
        self.assertEqual(stripped[stripped.index("--suffix-draft") + 1], "0")
        for gone in ("--mtp", "--spec-min-p", "--lookup-max-t", "--batch-mtp", "--draft-costs", "--draft-costs-key"):
            self.assertNotIn(gone, stripped)
        self.assertIn("--native", stripped)
        self.assertIn("--max-context", stripped)

        # Hy4.1-Flash: strips --draft-model/--draft-max and passes ONLY --draft off
        hy4_args = [
            "--native", "/m/hy4.gguf", "--engram", "/m/engram.gguf",
            "--draft", "dfly", "--draft-model", "/m/dfly.gguf", "--draft-max", "5", "--spec", "4",
        ]
        hy4_out = server.strip_draft_args(hy4_args, exe="/bin/strata-hy4", backend="cuda")
        self.assertEqual(hy4_out[hy4_out.index("--draft") + 1], "off")
        for gone in ("--draft-model", "--draft-max", "--spec", "--suffix-draft", "--lookup-max-t"):
            self.assertNotIn(gone, hy4_out)

        # Ling-3.2-Air: strips draft flags, appends NO unknown flags
        ling_args = ["--model", "/m/ling.strata", "--mtp", "/m/mtp.strata", "--spec", "mtp", "--spec-adaptive"]
        ling_out = server.strip_draft_args(ling_args, exe="/bin/strata-ling32", backend="cuda")
        self.assertEqual(ling_out, ["--model", "/m/ling.strata"])

    def test_real_7tuple_spawn_writes_env_at_index_4_and_uses_launcher_archs(self):
        svc = server.Service.__new__(server.Service)
        svc.backend = "hip"
        svc._launcher_archs = ["gfx1201"]
        svc.engine = SimpleNamespace(
            proc=SimpleNamespace(pid=201),
            info={"version": "0.1.98"},  # engine never reports info["arch"]
            exe="/bin/strata",
            model_path="/m/q4.gguf",
            last_err="ERR hipErrorIllegalAddress",
            starting=False,
            spawn=("/bin/strata", ["--native", "/m/q4.gguf", "--mtp", "/rt", "--spec", "3"], "/cwd", "/var/log/strata.log", {"PATH": "/usr/bin"}, False, None),
        )
        d1 = svc._record_engine_death(1)
        self.assertEqual(d1, 1)
        self.assertEqual(svc._last_death_record["card"], "gfx1201")
        svc.engine.proc = SimpleNamespace(pid=202)
        d2 = svc._record_engine_death(1)
        st2 = svc._apply_cautious_fallback(d2)
        self.assertEqual(st2["env"], {"STRATA_R9700_Q4_EXACT": "1"})
        self.assertFalse(st2["no_drafts"])
        # parts[3] (log path) MUST NOT be clobbered; parts[4] (env dict) MUST receive cautious_env!
        self.assertEqual(svc.engine.spawn[3], "/var/log/strata.log")
        self.assertEqual(svc.engine.spawn[4]["STRATA_R9700_Q4_EXACT"], "1")
        self.assertEqual(svc.engine.spawn[4]["PATH"], "/usr/bin")


class TestF2Z1WarmupNoKvWipe(unittest.TestCase):
    def test_warmup_never_replays_after_completed_turn_only_on_fresh_engine(self):
        calls = []

        class FakeEng:
            def __init__(self, gen):
                self.gen = gen
                self._alive = True

            def alive(self):
                return self._alive

            def generate(self, ids, max_new, sampling, cancel):
                calls.append((self.gen, len(ids), max_new))
                yield 1

        svc = server.Service.__new__(server.Service)
        svc.engine = FakeEng(gen=1)
        svc.idle_warmup_enabled = True
        svc.idle_warmup_s = 2.0
        svc.last_request_at = 100.0
        svc.status_lock = threading.Lock()
        svc.status = {"busy": False, "queued": 0}
        svc.fifo = threading.Lock()
        svc.loaded = lambda: True

        # Turn 1 ran on gen=1: record_warmup_prompt marks gen=1 as having served a real turn.
        svc.record_warmup_prompt(list(range(100, 140)))
        self.assertEqual(svc._run_idle_warmup_once(now=200.0), "already_warm")
        self.assertEqual(calls, [])

        # Engine restarts to fresh gen=2: warmup runs ONCE, never twice.
        svc.engine = FakeEng(gen=2)
        self.assertEqual(svc._run_idle_warmup_once(now=200.0), "warmed")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], 2)
        self.assertEqual(svc._run_idle_warmup_once(now=210.0), "already_warm")
        self.assertEqual(len(calls), 1)


class TestF4F7F8F15F28ControlServe(unittest.TestCase):
    def test_f4_strix_halo_gguf_returns_empty_env(self):
        with mock.patch.object(q4, "engine_has", return_value=True), \
                mock.patch.object(q4, "_strix_halo_cards_ok", return_value=True):
            self.assertEqual(q4.exact_default_env("hip", env={}, archs=["gfx1151"], is_gguf=True), {})
            self.assertEqual(q4.exact_default_env("hip", env={}, archs=["gfx1151"], is_gguf=False), q4.HALO_EXACT_ENV)

    def test_f7_locale_auto_vocab_and_unsupported_script(self):
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "mtp-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"x")
            cfg = {
                "exe": "component:strata-q4-lite",
                "arch": q4.ARCH,
                "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                "backend": "cuda",
                q4.MTP_CONFIG_KEY: str(rt),
                q4.MTP_MODE_KEY: "auto",
                "args": ["--native", "/m/s1.gguf", "--ple-gguf", "/m/s2.gguf", "--spec", "2", "--prefill", "4096"],
            }
            for lang, expect_suffix in (
                ("ru-RU", "draft_vocab_cyrillic.bin"),
                ("de-DE", "draft_vocab_latin.bin"),
                ("ar-SA", "draft_vocab_arabic.bin"),
                ("en-US", "draft_vocab.bin"),
            ):
                with self.subTest(lang=lang), mock.patch.object(
                    drafting, "computer_language_signals", return_value={"ui": [lang], "region": [], "keyboards": []}
                ):
                    args = qwen4_kind.extra_args(cfg, list(cfg["args"]), None, announce=False)
                    self.assertIn("--mtp-draft-vocab", args)
                    self.assertTrue(args[args.index("--mtp-draft-vocab") + 1].endswith(expect_suffix), (lang, args))

            # Unsupported script (Thai) disables shortlist so MTP scores full vocabulary
            with mock.patch.object(
                drafting, "computer_language_signals", return_value={"ui": ["th-TH"], "region": [], "keyboards": []}
            ):
                args_th = qwen4_kind.extra_args(cfg, list(cfg["args"]), None, announce=False)
                self.assertNotIn("--mtp-draft-vocab", args_th)

    def test_f8_a2_prefill_checks_batch_real_version_archs_and_spark(self):
        cfg = {
            "arch": q4.ARCH,
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "backend": "cuda",
            "args": ["--native", "m.gguf", "--prefill", "4096"],
            "args_written": ["--native", "m.gguf", "--prefill", "4096"],
        }
        # Server passes --batch 2 -> MUST keep 4096!
        out_batch = qwen4_kind._with_a2_prefill_default(
            cfg, ["--native", "m.gguf", "--prefill", "4096", "--batch", "2"],
            engine_version="0.1.98", vram_gib=24.0, announce=False,
        )
        self.assertEqual(out_batch[out_batch.index("--prefill") + 1], "4096")

        # Reads real BUILD.json beside exe (0.1.93 stays 4096, 0.1.98 becomes auto)
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "strata"
            exe.write_bytes(b"bin")
            (Path(d) / "BUILD.json").write_text(json.dumps({"version": "0.1.93"}), encoding="utf-8")
            old = qwen4_kind._with_a2_prefill_default(cfg, list(cfg["args"]), exe=str(exe), vram_gib=24.0, announce=False)
            self.assertEqual(old[old.index("--prefill") + 1], "4096")
            (Path(d) / "BUILD.json").write_text(json.dumps({"version": "0.1.98"}), encoding="utf-8")
            new = qwen4_kind._with_a2_prefill_default(cfg, list(cfg["args"]), exe=str(exe), vram_gib=24.0, announce=False)
            self.assertEqual(new[new.index("--prefill") + 1], "auto")

        # DGX Spark (unified CUDA, nvidia-smi reports None VRAM) -> auto
        with mock.patch.object(qwen4_kind, "windows_card_gib", return_value=None), \
                mock.patch.object(q4, "card_is_unified", return_value=True):
            spark = qwen4_kind._with_a2_prefill_default(cfg, list(cfg["args"]), engine_version="0.1.98", announce=False)
            self.assertEqual(spark[spark.index("--prefill") + 1], "auto")

        # HIP Windows auto-resolves archs when archs=None
        cfg_hip = {**cfg, "backend": "hip"}
        with mock.patch("strata_control.engine_component.hip_archs_present", return_value=["gfx1100"]):
            hip_win = qwen4_kind._with_a2_prefill_default(
                cfg_hip, list(cfg_hip["args"]), engine_version="0.1.98", platform="win32", announce=False,
            )
            self.assertEqual(hip_win[hip_win.index("--prefill") + 1], "7168")

    def test_f15_retired_stopgaps_removed(self):
        self.assertEqual(qwen4_card_env.safe_card_env({"backend": "hip"}, existing_env={}, platform="linux", archs=["gfx1201"]), {})
        self.assertEqual(qwen4_card_env.safe_card_env({"backend": "sycl", "gpus": [0, 1]}, existing_env={}, platform="linux"), {})

    def test_f28_sycl_device_lost_and_ccs_timeout_are_gpu_fatal(self):
        for msg in (
            "UR_RESULT_ERROR_DEVICE_LOST during prefill",
            "ERR sycl device_lost on queue 0",
            "xe driver: ccs job timeout on B70",
        ):
            self.assertTrue(server.is_gpu_fatal_error(msg), msg)


class TestF11F12F23F27SetupAndRunner(unittest.TestCase):
    def test_f11_all_42_gguf_builds_plus_3_tiers_zero_keyerrors_in_fit_and_runner(self):
        self.assertEqual(len(q4.GGUF_QUANTS), 42)
        self.assertEqual(set(fit.GGUF_QUANT_NAMES), set(q4.GGUF_QUANTS))
        # Real non-mocked Runner(s, catalog=cat) across ALL 42 verified GGUF builds + 3 .strata tiers
        hw = {
            "ram_gb": 64.0,
            "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "vendor": "nvidia", "arch": "sm_89"}],
            "disk_free_gb": 500.0,
            "os": "linux",
            "avx2": True,
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sandbox_env = {
                "STRATA_HOME": str(root / "home"),
                "APPDATA": str(root / "appdata"),
                "LOCALAPPDATA": str(root / "localappdata"),
                "USERPROFILE": str(root / "user"),
            }
            with mock.patch.dict(os.environ, sandbox_env):
                cat = cat_mod.Catalog(src=TERMINAL, root=root, hardware=hw)
                cached_rows = cat.rows()
                cat.rows = lambda: cached_rows
                for build in (*q4.BUILDS, *q4.GGUF_QUANTS):
                    with self.subTest(build=build):
                        self.assertTrue(fit.contexts_for(build))
                        fit.kv_step_down(build, 131072, 24.0, 64.0)
                        fit.kv_fits(build, 131072, 24.0, 64.0, "int8")
                        s = S.LaunchSettings(family=q4.FAMILY, model=build, data_dir=str(root / "data"))
                        r = launch_runner.Runner(s, catalog=cat)
                        self.assertIsNotNone(r.model_shape())
                        self.assertIsNotNone(r.download_plan())
                        self.assertTrue(r.setup_args())
                        self.assertTrue(r.plan())

    def test_f12_ple_reuse_requires_exact_target_size(self):
        iq4_sz = int(q4.GGUF_PLE_SHARDS["IQ4_NL"][1])
        q8_sz = int(q4.GGUF_PLE_SHARDS["Q8_0"][1])
        with tempfile.TemporaryDirectory() as d:
            p_iq4 = Path(d) / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            p_iq4.write_bytes(b"GGUF")
            fake_stat = SimpleNamespace(st_size=iq4_sz, st_mode=stat.S_IFREG | 0o644)
            orig_stat = Path.stat

            def stat_size(self_p, *a, **k):
                if self_p == p_iq4:
                    return fake_stat
                return orig_stat(self_p, *a, **k)

            with mock.patch.object(Path, "stat", stat_size):
                # Requesting Q8_0 (21.8 GB) MUST NOT reuse IQ4_NL (11.5 GB)!
                self.assertIsNone(q4.find_reusable_ple_table([d], preferred_kind="Q8_0", want_size=q8_sz))
                self.assertIsNone(q4.find_reusable_ple_table([d], preferred_name=q4.GGUF_PLE_SHARDS["Q8_0"][0]))
                # Requesting IQ4_NL (11.5 GB) DOES reuse exact match!
                self.assertEqual(q4.find_reusable_ple_table([d], preferred_kind="IQ4_NL", want_size=iq4_sz), p_iq4)

    def test_f23_16gb_mac_defaults_to_runnable_streaming_build(self):
        self.assertEqual(fit.build_for_pool(16.0, metal=True), "GSQ-RCO-Q3_K_XXS")
        self.assertEqual(fit.recommend(None, 16.0, unified=True, backend="metal")["build"], "GSQ-RCO-Q3_K_XXS")
        self.assertEqual(fit.recommend(None, 36.0, unified=True, backend="metal")["build"], "Compact")
        self.assertEqual(fit.recommend(None, 40.0, unified=True, backend="metal")["build"], "Balanced")
        self.assertEqual(fit.recommend(None, 64.0, unified=True, backend="metal")["build"], "Ultra")
        # advise() must not KeyError on 16 GB Mac
        adv = fit.advise(None, 16.0, unified=True, backend="metal")
        self.assertEqual(adv["recommended"]["build"], "GSQ-RCO-Q3_K_XXS")

    def test_f27_tight_ram_linux_keeps_4gib_and_32gb_untouched(self):
        cfg = {
            "arch": q4.ARCH,
            "model_name": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
            "backend": "cuda",
            "args": ["--native", "/m/s1.gguf", "--ple-gguf", "/m/s2.gguf"],
        }
        self.assertEqual(qwen4_kind.ram_keep_for(cfg, cfg["args"], ram_gib=15.6, windows=False, discrete=True), 4)
        self.assertEqual(qwen4_kind.ram_keep_for(cfg, cfg["args"], ram_gib=32.0, windows=False, discrete=True), 0)
        self.assertEqual(qwen4_kind.ram_keep_for(cfg, [*cfg["args"], "--mmap-experts"], ram_gib=15.6, windows=False, discrete=True), 0)


class TestL3L4E1MirrorsAndReleaseGrid(unittest.TestCase):
    def test_l3_nodraft_retry_works_for_qwen4(self):
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "mtp-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"x")
            for drafting_val in ("auto", "off"):  # both new ("auto") and legacy ("off" + qwen4_mtp_mode=auto) configs
                cfg = {
                    "exe": "component:strata-q4-lite",
                    "arch": q4.ARCH,
                    "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                    "backend": "cuda",
                    "drafting": drafting_val,
                    q4.MTP_CONFIG_KEY: str(rt),
                    q4.MTP_MODE_KEY: "auto",
                    "args": ["--native", "/m/s1.gguf", "--ple-gguf", "/m/s2.gguf", "--spec", "2", "--prefill", "4096"],
                }
                retry = server.nodraft_retry_args(cfg, None)
                self.assertIsNotNone(retry, drafting_val)
                self.assertNotIn("--mtp", retry)

    def test_l4_e1_conversation_spill_dir_and_persist_gated_by_engine(self):
        cfg = {"arch": q4.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": "cuda"}
        args = ["--pack", "/data/models/qwen4-35b-a3b/main/compact/pack", "--native", "/data/models/qwen4-35b-a3b/main/compact/Compact.gguf"]
        # CUDA/HIP engine that supports flags -> gets --conversation-spill-dir, NOT --conversation-spill-persist by default (#12619)
        out = qwen4_kind.conversation_spill_args(cfg, args, takes_flag=lambda f: True)
        self.assertIn("--conversation-spill-dir", out)
        self.assertTrue(out[out.index("--conversation-spill-dir") + 1].replace("\\", "/").endswith("/data/conversation-spill"))
        self.assertNotIn("--conversation-spill-persist", out)
        # Opt-in persistence via config key still passes --conversation-spill-persist
        out_opt = qwen4_kind.conversation_spill_args({**cfg, "conversation_spill_persist": True}, args, takes_flag=lambda f: True)
        self.assertIn("--conversation-spill-persist", out_opt)
        # Metal/SYCL engine without flags -> gets NEITHER
        out_no = qwen4_kind.conversation_spill_args(cfg, args, takes_flag=lambda f: False)
        self.assertNotIn("--conversation-spill-dir", out_no)
        self.assertNotIn("--conversation-spill-persist", out_no)

    def test_12187_hf_mirror_arrange_and_dsv41_official_ms(self):
        srcs = [
            {"site": "huggingface", "base": "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"},
            {"site": "modelscope.cn", "base": "https://www.modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master"},
        ]
        ordered = download_source.arrange(srcs, "hf-mirror")
        self.assertEqual(ordered[0]["site"], "hf-mirror")
        self.assertTrue(ordered[0]["base"].startswith("https://hf-mirror.com/strata-engine/"))
        self.assertEqual(ordered[1]["site"], "huggingface")
        self.assertEqual(ordered[2]["site"], "modelscope.cn")
        # DeepSeek-V4.1 official repo (BF16 Engram shards) maps cleanly on ModelScope
        bf16_url = dsv41_family.urls_for(dsv41_family.ENGRAM_BF16_SHARDS[0])[0]
        self.assertEqual(setup_mod.ms_file(bf16_url), (dsv41_family.OFFICIAL_REPO, dsv41_family.ENGRAM_BF16_SHARDS[0]))
        # Glimmer mmproj maps cleanly to ISTA-DASLab ModelScope mirror
        self.assertEqual(setup_mod.ms_file(glimmer_family.urls_for(glimmer_family.MMPROJ_FILE)[0]), (glimmer_family.GSQ_REPO, glimmer_family.MMPROJ_FILE))

    def test_l1_b19_release_grid_has_valid_qwen4_cells_across_backends(self):
        import grid_lib
        cells = grid_lib.load_cells()
        lock = json.loads((REPO / "tools" / "release_grid" / "models.lock.json").read_text(encoding="utf-8"))
        q4_models = {k: v for k, v in cells["models"].items() if v.get("family") == "qwen4"}
        self.assertGreaterEqual(len(q4_models), 4)
        for mid, m in q4_models.items():
            self.assertIn(m["pins"], lock["models"], mid)
        backends_covered = set()
        q4_cell_count = 0
        for bid, box in cells["boxes"].items():
            for mid in (box.get("models") or {}):
                if mid in q4_models:
                    q4_cell_count += 1
                    backends_covered.add(box["backend"])
        self.assertGreaterEqual(q4_cell_count, 10)
        self.assertTrue({"nvidia", "amd", "intel", "metal"} <= backends_covered, backends_covered)


if __name__ == "__main__":
    unittest.main()
