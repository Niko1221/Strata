"""Comprehensive Round-2 unit tests covering ALL Qwen4-35B-A3B Control, Serve, Catalog, CI & Safety Net steps:
A8p1, A9, A15, A21, A22, A23, S3, S4-serve, Z1, G1-setup, C2, C3, C4, N1, N2, N3, N6, N8, N10.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
TERMINAL = REPO / "terminal"
for _p in (str(TERMINAL), str(TERMINAL / "tools"), str(REPO / "tools"), str(REPO / "tools" / "packaging" / "release")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import qwen4_kind, server, structured  # noqa: E402
from strata_cli import bench_standard, cli  # noqa: E402
from strata_cli.launch import runner as launch_runner  # noqa: E402
from strata_control import (  # noqa: E402
    engine_component as ec,
    feed as feed_mod,
    model_scan,
    pictures,
    prepared_files,
    qwen4_family as q4,
    qwen4_fit as fit,
    shape_engine,
    tune_knobs,
)


def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _make_gguf(tensors: list[tuple[str, int]], *, arch: str = "qwen4exp", extra: bytes = b"") -> bytes:
    """Build a minimal valid GGUF v3 header + tensor directory."""
    kv = [_s("general.architecture") + struct.pack("<I", 8) + _s(arch)]
    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv)))
    out += b"".join(kv)
    for i, (name, dtype) in enumerate(tensors):
        out += _s(name) + struct.pack("<I", 1) + struct.pack("<Q", 32) + struct.pack("<I", dtype) + struct.pack("<Q", i * 128)
    out += b"\x00" * 64 + extra
    return bytes(out)


class TestA8p1AndA9(unittest.TestCase):
    def test_a8p1_scaled_vram_reserve_and_dense_arena(self):
        self.assertEqual(q4.qwen4_vram_reserve_work_mib(8.0, backend="cuda", windows=True), 896)
        self.assertEqual(q4.qwen4_vram_reserve_work_mib(12.0, backend="cuda", windows=True), 1216)
        self.assertEqual(q4.qwen4_vram_reserve_work_mib(16.0, backend="cuda", windows=True), 1536)
        self.assertEqual(q4.qwen4_vram_reserve_work_mib(24.0, backend="cuda", windows=True), 1024)
        self.assertEqual(q4.qwen4_vram_reserve_work_mib(8.0, backend="hip", windows=True), 1024)
        # Single-GPU NVIDIA GGUF defaults STRATA_NATIVE_DENSE_ARENA=1
        cfg = {"backend": "cuda", "exe": "component:strata-q4-lite", "arch": q4.ARCH,
               "args": ["--native", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"]}
        env = qwen4_kind.with_dense_arena_env(cfg, cfg["args"], {})
        self.assertEqual(env.get("STRATA_NATIVE_DENSE_ARENA"), "1")
        # Multi-GPU does not force dense arena
        cfg_mgpu = {"backend": "cuda", "exe": "component:strata-q4-lite", "arch": q4.ARCH, "gpu": [0, 1],
                    "args": ["--native", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"]}
        env_mgpu = qwen4_kind.with_dense_arena_env(cfg_mgpu, cfg_mgpu["args"], {})
        self.assertNotIn("STRATA_NATIVE_DENSE_ARENA", env_mgpu)

    def test_a9_windows_32gb_headroom_pin_reexec_linux_floor(self):
        # Linux 1.5 GiB prefill CPU-share floor (#8393)
        cfg = {"backend": "cuda", "exe": "component:strata-q4-lite", "arch": q4.ARCH,
               "args": ["--native", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"]}
        env = qwen4_kind.with_linux_prefill_cpu_share_env(cfg, cfg["args"], {}, avail_ram_gib=2.0, linux=True)
        self.assertEqual(env.get("STRATA_PREFILL_CPU_SHARE"), "auto")
        env_low = qwen4_kind.with_linux_prefill_cpu_share_env(cfg, cfg["args"], {}, avail_ram_gib=1.0, linux=True)
        self.assertNotIn("STRATA_PREFILL_CPU_SHARE", env_low)
        # Pin-kill detection & resident budget lowering (#5708)
        self.assertTrue(server.is_pin_gpu_kill("cudaHostRegister failed: invalid device context"))
        self.assertFalse(server.is_pin_gpu_kill("normal startup complete"))
        lowered = server.lower_resident_budget_args(["--native", "m.gguf", "--resident-budget-gib", "16"])
        idx = lowered.index("--resident-budget-gib")
        self.assertLess(float(lowered[idx + 1]), 16.0)


class TestA15FaultClassificationAndFallback(unittest.TestCase):
    def test_all_gpu_fatal_phrases_classified_as_503(self):
        for phrase in (
            "ERR mtp draft step: unspecified launch failure",
            "ERR hipErrorIllegalAddress",
            "ERR cudaErrorLaunchFailure",
            "ERR device lost",
            "ERR fatal GPU error: ring timeout",
            "ERR failed to copy chat state",
        ):
            self.assertTrue(server.is_gpu_fatal_error(phrase), phrase)
        self.assertFalse(server.is_gpu_fatal_error("ERR invalid prompt token count"))

    def test_cautious_presets_and_draft_strip(self):
        self.assertEqual(server.cautious_env_for_arch(["gfx1201"], stage=1), {"STRATA_R9700_Q4_EXACT": "1"})
        self.assertEqual(server.cautious_env_for_arch(["gfx1201"], stage=2), {"STRATA_R9700_Q4": "0"})
        self.assertEqual(server.cautious_env_for_arch(["gfx1200"], stage=1), {"STRATA_GFX12_WMMA_DEFAULTS": "0"})
        self.assertEqual(server.cautious_env_for_arch(["gfx1101"], stage=1), {"STRATA_GFX11_WMMA_DEFAULTS": "0"})
        self.assertEqual(server.cautious_env_for_arch(["gfx1030"], stage=1),
                         {"STRATA_RDNA2_PERF": "0", "STRATA_GFX103_DEFAULTS": "0"})
        stripped = server.strip_draft_args(["--native", "m.gguf", "--mtp", "/rt", "--spec", "3", "--suffix-draft", "1"])
        self.assertNotIn("--mtp", stripped)
        self.assertEqual(stripped[stripped.index("--spec") + 1], "2")
        self.assertEqual(stripped[stripped.index("--suffix-draft") + 1], "0")
        self.assertNotIn("--lookup-max-t", stripped)
        self.assertIn("--native", stripped)

    def test_second_death_applies_cautious_fallback(self):
        svc = server.Service.__new__(server.Service)
        svc.backend = "hip"
        svc.engine = SimpleNamespace(
            proc=SimpleNamespace(pid=101),
            info={"version": "0.1.96", "arch": "gfx1201"},
            exe="/bin/strata",
            model_path="/m/q4.gguf",
            last_err="ERR unspecified launch failure",
            starting=False,
            spawn=("/bin/strata", ["--native", "/m/q4.gguf", "--mtp", "/rt", "--spec", "3"], "/cwd", "/tmp/engine.log", {}, False, None),
        )
        d1 = svc._record_engine_death(1)
        self.assertEqual(d1, 1)
        self.assertIsNone(svc._apply_cautious_fallback(d1))
        svc.engine.proc = SimpleNamespace(pid=102)
        d2 = svc._record_engine_death(1)
        self.assertEqual(d2, 2)
        st = svc._apply_cautious_fallback(d2)
        self.assertEqual(st["env"], {"STRATA_R9700_Q4_EXACT": "1"})
        self.assertFalse(st["no_drafts"])
        self.assertEqual(svc.engine.spawn[3], "/tmp/engine.log")
        self.assertEqual(svc.engine.spawn[4].get("STRATA_R9700_Q4_EXACT"), "1")
        svc.engine.proc = SimpleNamespace(pid=103)
        d3 = svc._record_engine_death(1)
        st3 = svc._apply_cautious_fallback(d3)
        self.assertEqual(st3["env"], {"STRATA_R9700_Q4": "0"})
        self.assertTrue(st3["no_drafts"])
        self.assertEqual(svc.engine.spawn[3], "/tmp/engine.log")
        self.assertEqual(svc.engine.spawn[4].get("STRATA_R9700_Q4"), "0")
        self.assertNotIn("--mtp", svc.engine.spawn[1])
        self.assertEqual(svc.engine.spawn[1][svc.engine.spawn[1].index("--spec") + 1], "2")


class TestA21A22A23(unittest.TestCase):
    def test_a21_unsloth_post_dec7_blk40_detection(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "shard1.gguf"
            p.write_bytes(_make_gguf([("blk.0.attn_q.weight", 0), ("blk.40.ffn_gate_exps.weight", 12)]))
            self.assertTrue(q4.unsloth_has_post_dec7_blk40(p, "UD-Q4_K_XL"))
            p_no = Path(d) / "no_mtp.gguf"
            p_no.write_bytes(_make_gguf([("blk.0.attn_q.weight", 0)]))
            self.assertFalse(q4.unsloth_has_post_dec7_blk40(p_no, "UD-Q4_K_XL"))

    def test_a22_qwen4_vision_1024_tokens(self):
        self.assertEqual(pictures.QWEN4_MAX_TOKENS, 1024)
        self.assertEqual(server.Vision.QWEN4_DEFAULT_MAX_TOKENS, 1024)
        self.assertEqual(server.Vision.token_limit({"max_tokens": 300, "_qwen4": True, "_upgrade_qwen4_300": True}), 1024)
        self.assertEqual(server.Vision.token_limit({"_qwen4": True}), 1024)
        self.assertEqual(server.Vision.token_limit({"max_tokens": 600, "_qwen4": True, "_upgrade_qwen4_300": True}), 600)

    def test_a23_json_schema_end_placement_for_qwen4(self):
        msgs = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Return person JSON."}]
        rf = {"type": "json_schema", "json_schema": {"name": "person", "schema": {"type": "object", "properties": {"name": {"type": "string"}}}}}
        out_q4, _ = structured.prepare_format(rf, msgs, default_position="end")
        self.assertEqual(out_q4[0]["content"], "Be concise.")
        self.assertIn("JSON", out_q4[-1]["content"])
        out_other, _ = structured.prepare_format(rf, msgs, default_position="system")
        self.assertIn("JSON", out_other[0]["content"])


class TestS3S4Z1G1(unittest.TestCase):
    def test_s4_drop_kv_resident_multichat_24gb(self):
        # A7.5 (#11370): 24 GB+ single-chat no longer forces --kv-resident 32768; 16 GB still streams KV.
        args_16 = q4.gguf_engine_args("/m/s1.gguf", "/m/s2.gguf", pack="/p", profile="/p/p.bin",
                                      ctx=131072, vram_gb=16.0, ram_gb=64.0, backend="cuda", parallel=1)
        args_1 = q4.gguf_engine_args("/m/s1.gguf", "/m/s2.gguf", pack="/p", profile="/p/p.bin",
                                     ctx=131072, vram_gb=24.0, ram_gb=64.0, backend="cuda", parallel=1)
        args_2 = q4.gguf_engine_args("/m/s1.gguf", "/m/s2.gguf", pack="/p", profile="/p/p.bin",
                                     ctx=131072, vram_gb=24.0, ram_gb=64.0, backend="cuda", parallel=2)
        self.assertIn("--kv-resident", args_16)
        self.assertNotIn("--kv-resident", args_1)
        self.assertNotIn("--kv-resident", args_2)
        # qwen4_kind drops --kv-resident and sets STRATA_KV_AUTO_RESIDENT=0 on >=2 chats & >=24 GB
        cfg = {"backend": "cuda", "exe": "component:strata-q4-lite", "arch": q4.ARCH, "parallel": 2,
               "args": ["--native", "Qwen4-35B-A3B.gguf", "--kv-resident", "32768"]}
        cleaned = qwen4_kind.drop_multi_chat_kv_resident(cfg, ["--kv-resident", "32768"], vram_gib=24.0)
        self.assertNotIn("--kv-resident", cleaned)

    def test_s4_fifo_and_unread_tokens(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng._last_solo_prompt = [1, 2, 3, 4, 5]
        self.assertEqual(eng._unread_tokens([1, 2, 3, 9, 10], 5), 2)
        e_late = [200, 10.0, True]
        e_early = [1000, 5.0, True]
        eng.wait_lens = [e_late, e_early]
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
            self.assertIs(eng._admit_next(), e_early)  # earlier arrival wins strictly (FIFO)

    def test_z1_idle_warmup_cancellable(self):
        svc = server.Service.__new__(server.Service)
        svc._warmup_lock = threading.Lock()
        svc._warmup_cancel = threading.Event()
        svc._last_warmup_prompt = None
        prompt = list(range(10, 30))  # >= 16 tokens required by record_warmup_prompt
        svc.record_warmup_prompt(prompt)
        self.assertEqual(svc._last_warmup_prompt, prompt)
        svc._cancel_idle_warmup()
        self.assertTrue(svc._warmup_cancel.is_set())

    def _make_idle_warmup_svc(self, gen=1):
        svc = server.Service.__new__(server.Service)
        svc.idle_warmup_enabled = True
        svc.idle_warmup_s = 2.0
        svc.last_request_at = 0.0
        svc.status = {"busy": False, "queued": 0}
        svc.status_lock = threading.Lock()
        svc.fifo = threading.Lock()
        svc.loaded = lambda: True
        svc._warmup_cancel = None
        svc._last_warmup_prompt = None
        svc._last_warmup_gen = None
        svc._last_real_turn_gen = None
        svc._last_warmed_len = None
        svc.engine = SimpleNamespace(gen=gen, generate=mock.MagicMock(return_value=iter([1, 2])))
        return svc

    def test_z1_idle_warmup_skips_same_gen_and_warms_after_reload(self):
        svc = self._make_idle_warmup_svc(gen=1)
        prompt = list(range(100, 132))
        svc.record_warmup_prompt(prompt, has_images=False)
        self.assertEqual(svc._last_real_turn_gen, 1)
        self.assertEqual(svc._run_idle_warmup_once(now=10.0), "already_warm")
        svc.engine.generate.assert_not_called()
        svc.engine.gen = 2
        self.assertEqual(svc._run_idle_warmup_once(now=10.0), "warmed")
        svc.engine.generate.assert_called_once()
        self.assertEqual(svc._run_idle_warmup_once(now=20.0), "already_warm")

    def test_z1_idle_warmup_clears_prompt_on_multimodal_turn(self):
        svc = self._make_idle_warmup_svc(gen=1)
        svc.record_warmup_prompt(list(range(10, 40)), has_images=False)
        svc.record_warmup_prompt(list(range(50, 90)), has_images=True)
        self.assertEqual(svc._last_real_turn_gen, 1)
        self.assertIsNone(svc._last_warmup_prompt)
        self.assertEqual(svc._run_idle_warmup_once(now=10.0), "nothing")
        svc.engine.gen = 2
        self.assertEqual(svc._run_idle_warmup_once(now=20.0), "nothing")
        svc.engine.generate.assert_not_called()

    def test_g1_multi_gpu_config_keys_and_vram(self):
        import setup as setup_mod
        a = SimpleNamespace(gpus="0,1", gpu=None, layer_split="auto", _roles=None)
        cards = [{"index": 0, "vram_gb": 24.0, "count": 2}, {"index": 1, "vram_gb": 16.0, "count": 2}]
        keys = setup_mod.qwen4_card_keys(a, cards[0], multi=cards)
        self.assertEqual(keys["gpu"], [0, 1])
        self.assertEqual(keys["layer_split"], "auto")
        self.assertTrue(keys["gpus_asked"])
        eff, kept = setup_mod.qwen4_multi_vram_gib(cards, 24.0, named=True)
        self.assertAlmostEqual(eff, 38.3, places=1)
        self.assertEqual(len(kept), 2)
        # <=8 GB card excluded unless explicitly named
        mixed = [{"index": 0, "vram_gb": 24.0}, {"index": 1, "vram_gb": 8.0}]
        eff_auto, kept_auto = setup_mod.qwen4_multi_vram_gib(mixed, 24.0, named=False)
        self.assertEqual(len(kept_auto), 1)
        self.assertAlmostEqual(eff_auto, 24.0, places=1)


class TestC2C3C4CatalogImportDedup(unittest.TestCase):
    def test_c2_generated_build_table_and_vram_hints(self):
        table_path = TERMINAL / "data" / "qwen4-builds.json"
        self.assertTrue(table_path.is_file())
        data = json.loads(table_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data["builds"]), 30)
        by_name = {b["build"]: b for b in data["builds"]}
        self.assertAlmostEqual(by_name["UD-Q4_K_XL"]["vram_min_gib"], 25.4, places=1)
        self.assertAlmostEqual(by_name["UD-Q6_K_XL"]["vram_min_gib"], 30.4, places=1)
        self.assertAlmostEqual(by_name["GSQ-RCO-Q3_K"]["kl"], 0.050, places=3)
        self.assertAlmostEqual(by_name["GSQ-RCO-Q4_K_S"]["kl"], 0.021, places=3)
        self.assertIn("ISTA recommends", by_name["GSQ-RCO-Q3_K"]["hint"])
        # Memory-fit picker picks IQ3_XXS on 16 GB or less and best whole fit above
        self.assertEqual(fit.pick_gguf_for_memory(16.0, 32.0)["build"], "GSQ-RCO-IQ3_XXS")
        self.assertEqual(fit.pick_gguf_for_memory(32.0, 64.0)["build"], "UD-Q5_K_XL")

    def test_c3_full_sha_and_header_validation_before_copy(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "a.gguf"
            p2 = Path(d) / "b.gguf"
            # Same size and same first/last MiB, different middle bytes (#8719)
            head = b"GGUF" + b"\x00" * (1 << 20)
            tail = b"\x11" * (1 << 20)
            p1.write_bytes(head + b"AAAA" * 1024 + tail)
            p2.write_bytes(head + b"BBBB" * 1024 + tail)
            id1 = prepared_files.source_identity(p1)
            id2 = prepared_files.source_identity(p2)
            self.assertNotEqual(id1["sha256"], id2["sha256"])

            # Unequal gate/up expert types refused before copy (#11171)
            bad = Path(d) / "unequal.gguf"
            bad.write_bytes(_make_gguf([
                ("blk.0.ffn_gate_exps.weight", 12),  # Q4_K
                ("blk.0.ffn_up_exps.weight", 13),    # Q5_K
                ("blk.0.ffn_down_exps.weight", 12),
            ]))
            hdr_bad = q4.validate_gguf_header_before_copy(bad, "cuda")
            self.assertFalse(hdr_bad["ok"])
            self.assertIn("unequal", hdr_bad["error"].lower())

            # Single-file 912-tensor bundle detected (#9232/#9817)
            tensors = [("per_layer_token_embd.weight", 8)] + [(f"blk.{i // 22}.t{i}.weight", 0) for i in range(911)]
            single = Path(d) / "single.gguf"
            single.write_bytes(_make_gguf(tensors))
            hdr_ok = q4.validate_gguf_header_before_copy(single, "cuda")
            self.assertTrue(hdr_ok["ok"])
            self.assertTrue(hdr_ok["single_file_bundle"])

    def test_c4_direct_native_and_ple_hardlink(self):
        self.assertTrue(q4.supports_direct_native("cuda"))
        self.assertTrue(q4.supports_direct_native("hip"))
        self.assertTrue(q4.supports_direct_native("sycl"))
        self.assertFalse(q4.supports_direct_native("metal"))
        args = q4.gguf_engine_args("/m/orig.gguf", "/m/ple.gguf", pack="/p", profile="/p/p.bin",
                                   backend="cuda", direct_native=True)
        self.assertNotIn("--native-dense-gguf", args)
        # Verify iq_pack._skip_direct_native matches C++ gguf_reader::split_qwen4_merged tensor names
        sys.path.insert(0, str(REPO / "terminal" / "tools"))
        try:
            import iq_pack
        finally:
            sys.path.pop(0)
        for name in (
            "blk.0.attn_qkv_gate.weight",
            "blk.0.ssm_beta_alpha.weight",
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.hc_ffn_down_inject.weight",
            "blk.40.attn_q.weight",
        ):
            self.assertTrue(iq_pack._skip_direct_native(name), f"must skip {name} under --direct-native")
        self.assertFalse(iq_pack._skip_direct_native("blk.0.attn_q.weight"))
        with tempfile.TemporaryDirectory() as d:
            # split_shards_complete guards standalone PLE (--ple bf16) when -00002-of-00002.gguf is absent
            s1 = Path(d) / "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"
            s2 = Path(d) / "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00002-of-00002.gguf"
            ple = Path(d) / "Qwen4-35B-A3B-ngram-BF16.gguf"
            single = Path(d) / "Qwen4-35B-A3B-Q4_K_S.gguf"
            s1.write_bytes(b"GGUF")
            ple.write_bytes(b"GGUF")
            single.write_bytes(b"GGUF")
            self.assertTrue(q4.split_shards_complete(single))
            self.assertFalse(q4.split_shards_complete(s1))
            self.assertFalse(q4.split_shards_complete(s1, planned_names={s1.name, ple.name}))
            self.assertTrue(q4.split_shards_complete(s1, planned_names={s1.name, s2.name}))
            s2.write_bytes(b"GGUF")
            self.assertTrue(q4.split_shards_complete(s1))
            src = Path(d) / "src" / "ple.gguf"
            dst = Path(d) / "dst" / "ple.gguf"
            src.parent.mkdir()
            src.write_bytes(b"PLE_DATA_123456")
            linked = q4.link_or_use_ple(src, dst)
            self.assertEqual(linked, dst)
            self.assertTrue(dst.is_file())
            self.assertEqual(os.stat(src).st_ino, os.stat(dst).st_ino)


class TestN1N2N3N6N8N10(unittest.TestCase):
    def test_n1_publish_github_gate_checks(self):
        import publish_github as pg
        sha = "a" * 40
        green = {wf: {"headSha": sha, "status": "completed", "conclusion": "success"} for wf in pg.GATE_WORKFLOWS}
        self.assertEqual(pg.check_gate_runs(green, commit=sha), [])
        red = dict(green)
        red["backends.yml"] = {"headSha": sha, "status": "completed", "conclusion": "failure"}
        probs = pg.check_gate_runs(red, commit=sha)
        self.assertTrue(any("backends.yml" in p for p in probs))
        # Named exception with reason allows it and formats markdown
        ex = pg.parse_gate_exceptions(["backends.yml:known transient runner quota"])
        self.assertEqual(pg.check_gate_runs(red, commit=sha, exceptions=ex), [])
        self.assertIn("backends.yml", pg.format_gate_exceptions_md(ex))
        with self.assertRaises(SystemExit):
            pg.parse_gate_exceptions(["backends.yml:"])

    def test_n2_backends_yml_and_29_quant_pairs(self):
        wf = (REPO / ".github" / "workflows" / "backends.yml").read_text(encoding="utf-8")
        for needle in ("q4-lite-cuda:", "q4-lite-hip:", "q4-lite-hip-mi50:", "q4-lite-sycl:", "q4-lite-metal:",
                       "-DSTRATA_GEOMETRY=q4_lite", "-DSTRATA_HIP_GFX906=ON", "gr_parity"):
            self.assertIn(needle, wf)
        for cmake in (REPO / "engine" / "CMakeLists.txt", REPO / "engine" / "sycl" / "CMakeLists.txt"):
            txt = cmake.read_text(encoding="utf-8")
            for pair in ("q2_0/q2_0", "q3_k/iq4_xs", "q5_k/q2_k", "iq4_xs/q5_k", "q8_0/q8_0", "iq2_xxs/iq1_s", "iq3_s/q4_k"):
                self.assertIn(pair, txt, f"{pair} missing from {cmake}")

    def test_n3_tune_knobs_classification_and_qwen4_snapshot(self):
        for row in tune_knobs.NEVER:
            self.assertIn(row.get("kind"), ("fault", "tuner_rule"))
        fault_envs = {r.get("env") for r in tune_knobs.fault_rows()}
        self.assertIn("STRATA_SH_STREAM", fault_envs)
        tuner_envs = {r.get("env") for r in tune_knobs.tuner_rule_rows()}
        self.assertIn("STRATA_HIP_WMMA", tuner_envs)
        self.assertIn("STRATA_SELECT_SIMT", tuner_envs)
        from tests.snapshot import matrix as snap_matrix
        snap = snap_matrix.qwen4_launch_snapshot()
        self.assertEqual(len(snap), 6 * 5)  # 6 cards x 5 Qwen4 builds
        for key, row in snap.items():
            self.assertEqual(row["faults"], [], f"fault violation in {key}: {row['faults']}")

    def test_n6_public_quality_gate_and_force_check_inconclusive(self):
        import force_check, quant_quality
        base = {"all": {"top1": 0.90, "kl": 0.050}}
        good = {"all": {"top1": 0.897, "kl": 0.054}}
        bad = {"all": {"top1": 0.880, "kl": 0.070}}
        self.assertTrue(quant_quality.check_public_gate(base, good)["passed"])
        self.assertFalse(quant_quality.check_public_gate(base, bad)["passed"])
        self.assertTrue(quant_quality.check_k_build_ranking({
            "GSQ-RCO-Q3_K_XXS": 0.086, "GSQ-RCO-Q3_K": 0.050, "GSQ-RCO-Q3_K_XL": 0.034, "GSQ-RCO-Q4_K_S": 0.021,
        })["passed"])
        self.assertTrue(force_check.is_gate_pass({"verdict": "PASS"}))
        self.assertFalse(force_check.is_gate_pass({"verdict": "INCONCLUSIVE"}))
        self.assertFalse(force_check.is_gate_pass({"verdict": "REJECT"}))

    def test_n8_unproven_promotion_rollback_oom_and_withdrawn(self):
        with tempfile.TemporaryDirectory() as d:
            comps = Path(d) / "components"
            eng_dir = ec.engine_dir(shape_engine.root("q4_lite", comps))
            old_dir = eng_dir / "0.1.94-linux-x86_64-cuda"
            new_dir = eng_dir / "0.1.96-linux-x86_64-cuda"
            for folder, ver in ((old_dir, "0.1.94"), (new_dir, "0.1.96")):
                folder.mkdir(parents=True)
                (folder / ec.MANIFEST).write_text(json.dumps({"schema_version": 2, "id": "strata-q4-lite", "version": ver}), encoding="utf-8")
            # Mark new engine unproven with old as previous
            shape_engine.mark_unproven("q4_lite", new_dir.name, "0.1.96", previous_folder=old_dir.name, components=comps)
            self.assertIsNotNone(shape_engine.unproven_info("q4_lite", comps))
            # Short prompt (<= 8192 at 4096 chunk) MUST NOT promote (#10724)
            self.assertFalse(shape_engine.mark_proven("q4_lite", prompt_tokens=2048, prefill_chunk=4096, components=comps))
            self.assertFalse(shape_engine.mark_proven("q4_lite", prompt_tokens=8192, prefill_chunk=4096, components=comps))
            # OOM crash MUST NOT roll back
            res_oom = shape_engine.rollback_unproven("q4_lite", reason="CUDA out of memory", oom=True, components=comps)
            self.assertFalse(res_oom["rolled_back"])
            # Real non-OOM crash rolls back to previous with Strata-owned auto_rollback pin
            res_rb = shape_engine.rollback_unproven("q4_lite", reason="SIGSEGV on 12K prompt", oom=False, components=comps)
            self.assertTrue(res_rb["rolled_back"])
            self.assertEqual(res_rb["to_folder"], old_dir.name)
            self.assertTrue(shape_engine.is_auto_rollback_pin("q4_lite", comps))
            self.assertIn("0.1.96", shape_engine.failed_unproven_versions("q4_lite", comps))
            # Next newer candidate (0.1.97) clears auto_rollback pin and promotes on >8192 prompt
            cand_dir = eng_dir / "0.1.97-linux-x86_64-cuda"
            cand_dir.mkdir(parents=True)
            (cand_dir / ec.MANIFEST).write_text(json.dumps({"schema_version": 2, "id": "strata-q4-lite", "version": "0.1.97"}), encoding="utf-8")
            shape_engine.mark_unproven("q4_lite", cand_dir.name, "0.1.97", previous_folder=old_dir.name, components=comps)
            self.assertFalse(shape_engine.is_auto_rollback_pin("q4_lite", comps))
            self.assertTrue(shape_engine.mark_proven("q4_lite", prompt_tokens=9000, prefill_chunk=4096, components=comps))
            self.assertIsNone(shape_engine.unproven_info("q4_lite", comps))
            # Crash AFTER promotion must NOT roll back
            self.assertFalse(shape_engine.rollback_unproven("q4_lite", reason="later crash", oom=False, components=comps)["rolled_back"])

        # Signed withdrawn feed parsing & matching
        raw_feed = json.dumps({
            "schema_version": 1, "sequence": 99, "channel": "stable", "generated_at": "2026-12-26T00:00:00Z",
            "withdrawn": [{"shape": "q4_lite", "version": "0.1.89", "reason": "long prompt crash (#10724)"}],
        }).encode("utf-8")
        parsed = feed_mod.parse(raw_feed, source="https://example.invalid/feed.json", key_id="test")
        why = feed_mod.withdrawn_reason(parsed.withdrawn, version="0.1.89", component="strata-q4-lite", shape="q4_lite")
        self.assertIn("#10724", why)
        self.assertIsNone(feed_mod.withdrawn_reason(parsed.withdrawn, version="0.1.96", component="strata-q4-lite", shape="q4_lite"))

    def test_n10_fair_bench_other_engine_client_clock_and_non_repeating_prompts(self):
        p4k = bench_standard.generate_fair_long_prompt(4096, kind="prose", nonce="abc123")
        self.assertIn("abc123", p4k.splitlines()[0])
        self.assertNotIn("alpha beta gamma", p4k.lower())
        specs = bench_standard.build_fair_comparison_specs(profile="qwen4-q4_k_s", nonce="run1")
        self.assertEqual(len(specs), 6)  # 4K/16K/32K x prose/code
        # Client wall-clock timing for --engine other ignores engine-internal timings
        spec = {"id": "p1", "phase": "performance", "case_id": "prompt-4k", "repetition": 1, "seed": 1,
                "max_output_tokens": 512, "concurrency": 1, "round": None, "messages": [{"role": "user", "content": "hi"}]}
        raw = {
            "http_status": 200, "error": None, "finish_reason": "stop",
            "usage": {"prompt_tokens": 4096, "completion_tokens": 101},
            "timings": {"prompt_ms": 1.0, "predicted_ms": 1.0, "predicted_n": 101, "predicted_per_second": 99999.0},
            "events": [[2.0, "answer"], [4.0, "answer"]],
            "reasoning": [], "content": ["hello"], "tool_calls": {}, "done": True,
            "t0": 0, "t_end": 4_000_000_000,
        }
        meta = {"max_shared_prefix_tokens": 64, "input_tokens": 4096}
        rec, _, _ = bench_standard.record_of(spec, raw, meta, engine_mode="other")
        self.assertAlmostEqual(rec["timings"]["prompt_s"], 2.0, places=3)
        self.assertAlmostEqual(rec["timings"]["decode_s"], 2.0, places=3)
        self.assertAlmostEqual(rec["metrics"]["prompt_tps"], 2048.0, places=1)
        self.assertAlmostEqual(rec["metrics"]["decode_tps"], 50.0, places=1)
        # CLI parser accepts --engine other
        p = cli.parser()
        ns = p.parse_args(["bench", "run", "--url", "http://127.0.0.1:8080", "--engine", "other"])
        self.assertEqual(ns.engine, "other")


if __name__ == "__main__":
    unittest.main()
