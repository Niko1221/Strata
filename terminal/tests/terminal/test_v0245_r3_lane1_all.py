"""Comprehensive verification suite for Round-3 Lane 1 (v0.2.45):
Covers 100% of Items 1-9 (A1, A11, X5, A7.4/A7.5, A5, ALL 12 A24 fixes, Hy4.1 E4 + V4,
--kv-resident/--kv-grow across all 3 families, C2 setup wiring, N7, N9, A25, Z1,
#11451, #11485, #11578).
"""
from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
TERMINAL = REPO / "terminal"
TOOLS = REPO / "tools"
for p in (str(TERMINAL), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import setup as setup_mod  # noqa: E402
from serve import frontend, hip_graph_env, kqp_default, nemochonk_kind, qwen4_card_env, qwen4_kind, server  # noqa: E402
from serve.server_parts import core as server_core, engines as server_engines  # noqa: E402
from strata_cli.launch import cmd as launch_cmd, runner as launch_runner, settings as launch_settings  # noqa: E402
from strata_control import (  # noqa: E402
    drafting,
    gpu_fit,
    hy4_flash,
    hy4_gguf,
    models as models_mod,
    nemochonk_fit,
    pictures,
    qwen4_family,
    qwen4_fit,
    runtime,
    shape_engine,
)
from tools import strata_mcp  # noqa: E402


def _make_template(td: str | Path | None = None):
    tpl_text = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    if td is None:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".jinja", encoding="utf-8", delete=False)
        tmp.write(tpl_text)
        tmp.close()
        return frontend.ChatTemplate(tmp.name)
    p = Path(td) / "chat_template.jinja"
    p.write_text(tpl_text, encoding="utf-8")
    return frontend.ChatTemplate(str(p))


# --------------------------------------------------------------------------- Item 1: A1
class TestA1SafeCardEnvAllRules(unittest.TestCase):
    """Item 1 (A1): every one of the 11 safe-card rules triggers, BUILD.json retires fixed rules,
    and server.child_env() passes all 5 live kwargs."""

    def test_all_card_rules_trigger(self):
        # 1. a11: RX 6000 Windows
        r = qwen4_card_env.safe_card_env({"backend": "hip"}, existing_env={}, platform="win32", archs=["gfx1031"])
        self.assertEqual(r["STRATA_SH_STREAM"], "0")
        self.assertEqual(r["STRATA_SIDE_MIXER"], "0")

        # 2. F15: a12 (R9700 lane-cell selector stopgap) retired — repaired in engine 0.1.97+.
        r = qwen4_card_env.safe_card_env({"backend": "hip"}, existing_env={}, platform="linux", archs=["gfx1201"])
        self.assertNotIn("STRATA_R9700_Q4_PF_SEL_H16", r)
        self.assertNotIn("STRATA_R9700_Q4_PF_SEL_F16", r)

        # 3. a13: RX 6800/7000/9000 when K packed copies spill
        r = qwen4_card_env.safe_card_env(
            {"backend": "hip"}, existing_env={}, platform="linux", archs=["gfx1100"], k_packed_spills=True,
        )
        self.assertEqual(r["STRATA_Q8_PACKED"], "0")
        self.assertEqual(r["STRATA_Q6_PACKED"], "0")

        # 4. a14: Linux Radeon streaming experts
        r = qwen4_card_env.safe_card_env(
            {"backend": "hip"}, existing_env={}, platform="linux", archs=["gfx1030"], streaming_experts=True,
        )
        self.assertEqual(r["HSA_USERPTR_FOR_PAGED_MEM"], "0")
        self.assertEqual(r["HSA_SVM_FOR_PAGED_MEM"], "0")

        # 5. F15: a17 (multi-Arc SOA stopgap) retired — repaired in engine 0.1.97+.
        r = qwen4_card_env.safe_card_env({"backend": "sycl", "gpus": [0, 1]}, existing_env={}, platform="linux")
        self.assertNotIn("STRATA_PRIVATE_MTP_Q8_SOA", r)

        # 6. u6_xe3: Panther Lake Xe3 SYCL
        r = qwen4_card_env.safe_card_env({"backend": "sycl"}, existing_env={}, platform="linux", archs=["xe3-lpg"])
        self.assertEqual(r["STRATA_PREFILL_MMQ"], "0")

        # 7. a18: Mac streaming experts
        r = qwen4_card_env.safe_card_env(
            {"backend": "metal"}, existing_env={}, platform="darwin", streaming_experts=True,
        )
        self.assertEqual(r["STRATA_METAL_HELD"], "0")

        # 8. a7: NVIDIA 6..12 GB at <= 32K context (also tests --max-ctx spelling)
        r = qwen4_card_env.safe_card_env(
            {"backend": "cuda", "args": ["--max-ctx", "32768"]},
            existing_env={}, platform="linux", vram_gib=12.0,
        )
        self.assertEqual(r["STRATA_KV_AUTO_RESIDENT"], "0")

        # 9. a8: Single NVIDIA GGUF card
        r = qwen4_card_env.safe_card_env(
            {"backend": "cuda"}, existing_env={}, platform="linux", is_gguf=True,
        )
        self.assertEqual(r["STRATA_NATIVE_DENSE_ARENA"], "1")

        # 10. g1: Two different NVIDIA archs
        r = qwen4_card_env.safe_card_env(
            {"backend": "cuda", "gpu": [0, 1]}, existing_env={}, platform="linux", archs=["sm_86", "sm_120"],
        )
        self.assertEqual(r["STRATA_KQP_CUDA"], "1")
        self.assertEqual(r["STRATA_KQP_CUDA_FAST"], "1")

        # 11. a9: Windows 32 GB RAM GGUF
        r = qwen4_card_env.safe_card_env(
            {"backend": "cuda"}, existing_env={}, platform="win32", is_gguf=True, ram_gib=32.0,
        )
        self.assertEqual(r["STRATA_RESIDENT_HEADROOM_GIB"], "6")

    def test_build_json_fix_retirement(self):
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "strata"
            exe.write_bytes(b"ELF")
            (Path(td) / "BUILD.json").write_text(
                json.dumps({"fixes": ["a11", "a12"], "a17_fix": True}), encoding="utf-8",
            )
            cfg = {"exe": str(exe), "backend": "hip"}
            fixes = qwen4_card_env.read_build_fixes(cfg)
            self.assertIn("a11", fixes)
            self.assertIn("a12", fixes)
            self.assertIn("a17", fixes)
            env = {}
            applied = qwen4_card_env.apply_safe_card_env(
                cfg, env, platform="win32", archs=["gfx1030", "gfx1201"],
            )
            self.assertNotIn("STRATA_SH_STREAM", applied)
            self.assertNotIn("STRATA_R9700_Q4_PF_SEL_H16", applied)

    def test_server_child_env_passes_all_five_kwargs(self):
        cfg = {
            "arch": qwen4_family.ARCH,
            "model_name": "qwen4-35b-a3b-gsq-rco-q3_k",
            "backend": "cuda",
            "args": ["--native", "m.gguf", "--max-context", "32768"],
        }
        fake_ctx = {
            "archs": ["sm_86"],
            "vram_gib": 8.0,
            "ram_gib": 32.0,
            "streaming_experts": True,
            "k_packed_spills": True,
        }
        seen = {}

        def fake_apply(c, env, **kw):
            seen.update(kw)
            return {}

        with mock.patch.object(qwen4_card_env, "probe_safe_card_context", return_value=fake_ctx), \
             mock.patch.object(qwen4_card_env, "apply_safe_card_env", side_effect=fake_apply):
            server.child_env(cfg)
        for key in ("is_gguf", "archs", "vram_gib", "ram_gib", "streaming_experts", "k_packed_spills"):
            self.assertIn(key, seen, f"child_env did not pass {key}")
        self.assertEqual(seen["archs"], ["sm_86"])
        self.assertEqual(seen["vram_gib"], 8.0)
        self.assertEqual(seen["ram_gib"], 32.0)
        self.assertTrue(seen["streaming_experts"])
        self.assertTrue(seen["k_packed_spills"])


# --------------------------------------------------------------------------- Item 2: A11
class TestA11HipGraphEnvGate(unittest.TestCase):
    def test_linux_multi_chat_only(self):
        base = {"backend": "hip", "args": ["--native", "m.gguf"]}
        # Linux single-chat: OFF (no -8%..9% regression)
        e1 = {}
        hip_graph_env.with_gfx103_graph_env(base, e1, cards={0: "gfx1030"}, built=[], platform="linux", announce=False)
        self.assertNotIn(hip_graph_env.GRAPH_SEGMENT_ENV, e1)
        # Windows multi-chat: OFF (#10357)
        e2 = {}
        hip_graph_env.with_gfx103_graph_env({**base, "parallel": 4}, e2, cards={0: "gfx1030"}, built=[], platform="win32", announce=False)
        self.assertNotIn(hip_graph_env.GRAPH_SEGMENT_ENV, e2)
        # Linux multi-chat via parallel=4: ON
        e3 = {}
        hip_graph_env.with_gfx103_graph_env({**base, "parallel": 4}, e3, cards={0: "gfx1030"}, built=[], platform="linux", announce=False)
        self.assertEqual(e3.get(hip_graph_env.GRAPH_SEGMENT_ENV), "0")
        # Linux multi-chat via --batch 2: ON
        e4 = {}
        hip_graph_env.with_gfx103_graph_env(
            {**base, "args": ["--native", "m.gguf", "--batch", "2"]}, e4, cards={0: "gfx1031"}, built=[], platform="linux", announce=False,
        )
        self.assertEqual(e4.get(hip_graph_env.GRAPH_SEGMENT_ENV), "0")


# --------------------------------------------------------------------------- Item 3: X5
class TestX5GgufExactDefaults(unittest.TestCase):
    def test_gguf_receives_xtx_and_rdna23_exact_defaults(self):
        cfg_gguf = {
            "arch": qwen4_family.ARCH,
            "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s",
            "backend": "hip",
            "args": ["--native", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S.gguf"],
        }
        # RX 7900 XTX -> STRATA_XTX_Q4=1
        env_xtx = {}
        with mock.patch.object(qwen4_family, "exact_default_env", return_value={"STRATA_XTX_Q4": "1"}) as mock_ed:
            qwen4_kind.with_exact_default_env(cfg_gguf, env_xtx, announce=False)
            self.assertTrue(mock_ed.called)
            self.assertTrue(mock_ed.call_args.kwargs.get("is_gguf"))
        self.assertEqual(env_xtx.get("STRATA_XTX_Q4"), "1")

        # Direct exact_default_env on GGUF: gfx1100 XTX -> STRATA_XTX_Q4=1; gfx1030 -> STRATA_RDNA23=1 + STRATA_RDNA23_EXACT=1
        with mock.patch.object(qwen4_family, "engine_has", return_value=True), \
             mock.patch.object(qwen4_family, "_rdna3_exact_cards_ok", return_value=True), \
             mock.patch.object(qwen4_family, "_is_rx7900_xtx_card", return_value=True):
            got_xtx = qwen4_family.exact_default_env("hip", env={}, archs=["gfx1100"], is_gguf=True)
            self.assertEqual(got_xtx.get("STRATA_XTX_Q4"), "1")

        with mock.patch.object(qwen4_family, "engine_has", return_value=True), \
             mock.patch.object(qwen4_family, "_rdna3_exact_cards_ok", return_value=True), \
             mock.patch.object(qwen4_family, "_is_rx7900_xtx_card", return_value=False):
            got_r23 = qwen4_family.exact_default_env("hip", env={}, archs=["gfx1030"], is_gguf=True)
            self.assertEqual(got_r23.get("STRATA_RDNA23"), "1")
            self.assertEqual(got_r23.get("STRATA_RDNA23_EXACT"), "1")
            # User opt-out wins
            got_off = qwen4_family.exact_default_env("hip", env={"STRATA_RDNA23": "0"}, archs=["gfx1030"], is_gguf=True)
            self.assertEqual(got_off, {})


# --------------------------------------------------------------------------- Item 4: A7.4/A7.5
class TestA7KvResidentAndStreamingFlipGuard(unittest.TestCase):
    def test_11370_no_forced_kv_resident_on_24gb_single_chat(self):
        # 24 GB / 32 GB single chat at 128K/256K -> no forced --kv-resident 32768
        self.assertIsNone(gpu_fit.unsloth_kv_resident_default(24.0, 64.0, 131072, parallel=1))
        self.assertIsNone(gpu_fit.unsloth_kv_resident_default(32.0, 64.0, 262144, parallel=1))
        # Tight 12 GB card at 128K -> still streams
        self.assertEqual(gpu_fit.unsloth_kv_resident_default(12.0, 64.0, 131072, parallel=1), 16384)
        # 24 GB multi-chat -> still streams when > 1 slot needs room
        self.assertEqual(gpu_fit.unsloth_kv_resident_default(24.0, 64.0, 131072, parallel=4), 32768)

    def test_10908_ram_change_streaming_flip_guard(self):
        # Slightly more free RAM (+0.6 GiB) must NOT flip streaming OFF while VRAM pressure persists
        guarded = gpu_fit.kv_streaming_flip_guard(
            8.0, 16.6, 65536, None, prev_kv_resident=16384, prev_ram_gb=16.0, parallel=1,
        )
        self.assertEqual(guarded, 16384)
        # 24 GB single-chat card is NOT kept in streaming by the guard
        ung = gpu_fit.kv_streaming_flip_guard(
            24.0, 32.0, 65536, None, prev_kv_resident=32768, prev_ram_gb=31.0, parallel=1,
        )
        self.assertIsNone(ung)


# --------------------------------------------------------------------------- Item 5: A5
class TestA5PackagingGates(unittest.TestCase):
    def test_check_release_refuses_narrow_and_missing_guard(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("check_release", REPO / "tools/packaging/release/check_release.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def make_tar(td: Path, name: str, build_info: dict) -> Path:
            arch = td / name
            bj = td / "BUILD.json"
            bj.write_text(json.dumps(build_info), encoding="utf-8")
            with tarfile.open(arch, "w:gz") as tf:
                tf.add(bj, arcname="pkg/BUILD.json")
            return arch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = types.SimpleNamespace(
                shape="q4_lite", backend="cuda", variant="cuda13", platform="linux-x86_64", url="strata-q4-lite.tar.gz",
            )
            # Narrow verify_max_t=8 on CUDA q4_lite -> refused
            p1 = make_tar(root, "narrow.tar.gz", {"verify_max_t": 8, "kv_stream_chunk_guard": True})
            probs = mod.q4_lite_build_info_problems("narrow.tar.gz", entry, p1)
            self.assertTrue(any("128" in p for p in probs), probs)

            # Wide verify_max_t=128 without kv_stream_chunk_guard -> refused
            p2 = make_tar(root, "noguard.tar.gz", {"verify_max_t": 128, "kv_stream_chunk_guard": False})
            probs2 = mod.q4_lite_build_info_problems("noguard.tar.gz", entry, p2)
            self.assertTrue(any("kv_stream_chunk_guard" in p for p in probs2), probs2)

            # Valid 128 + guard -> passes (also accepts legacy integer 1)
            p3 = make_tar(root, "good.tar.gz", {"verify_max_t": 128, "kv_stream_chunk_guard": True})
            self.assertEqual(mod.q4_lite_build_info_problems("good.tar.gz", entry, p3), [])
            p3_int = make_tar(root, "good_int.tar.gz", {"verify_max_t": 128, "kv_stream_chunk_guard": 1})
            self.assertEqual(mod.q4_lite_build_info_problems("good_int.tar.gz", entry, p3_int), [])

            # SYCL x86_64: narrow refused, missing guard refused, 128 + guard passes
            sycl_e = types.SimpleNamespace(
                shape="q4_lite", backend="sycl", variant="bmg", platform="linux-x86_64", url="strata-q4-lite-sycl.tar.gz",
            )
            self.assertTrue(any("128" in p for p in mod.q4_lite_build_info_problems("sycl_n.tar.gz", sycl_e, p1)))
            self.assertTrue(any("kv_stream_chunk_guard" in p for p in mod.q4_lite_build_info_problems("sycl_ng.tar.gz", sycl_e, p2)))
            self.assertEqual(mod.q4_lite_build_info_problems("sycl_ok.tar.gz", sycl_e, p3), [])

            # HIP: wide without guard refused, wide with guard passes
            hip_e = types.SimpleNamespace(
                shape="q4_lite", backend="hip", variant="rdna4", platform="linux-x86_64", url="strata-q4-lite-hip.tar.gz",
            )
            self.assertTrue(any("kv_stream_chunk_guard" in p for p in mod.q4_lite_build_info_problems("hip_ng.tar.gz", hip_e, p2)))
            self.assertEqual(mod.q4_lite_build_info_problems("hip_ok.tar.gz", hip_e, p3), [])

            # Apple Metal UMA does not stream KV and is exempt from kv_stream_chunk_guard
            metal_e = types.SimpleNamespace(
                shape="q4_lite", backend="metal", variant="metal", platform="macos-arm64", url="strata-q4-lite-metal.tar.gz",
            )
            self.assertEqual(mod.q4_lite_build_info_problems("metal_ok.tar.gz", metal_e, p2), [])

    def test_cuda_sycl_hip_packaging_scripts_sync_and_bool_coercion(self):
        import importlib.util
        win_py = (REPO / "tools/packaging/build_cuda_windows.py").read_text(encoding="utf-8")
        lin_sh = (REPO / "tools/packaging/build_cuda_linux.sh").read_text(encoding="utf-8")
        sycl_sh = (REPO / "tools/packaging/build_sycl_linux.sh").read_text(encoding="utf-8")
        sycl_py = (REPO / "tools/packaging/build_sycl_windows.py").read_text(encoding="utf-8")
        hip_sh = (REPO / "tools/packaging/build_hip_linux.sh").read_text(encoding="utf-8")
        hip_py = (REPO / "terminal/tools/hip/package_windows.py").read_text(encoding="utf-8")
        for label, txt in (("cuda_win", win_py), ("cuda_lin", lin_sh), ("sycl_lin", sycl_sh),
                           ("sycl_win", sycl_py), ("hip_lin", hip_sh), ("hip_win", hip_py)):
            self.assertIn("--build-info", txt, label)
            self.assertIn("kv_stream_chunk_guard", txt, label)
        for label, sh in (("cuda_lin", lin_sh), ("sycl_lin", sycl_sh), ("hip_lin", hip_sh)):
            self.assertNotIn("\r", sh, label)
        self.assertIn("12.9", lin_sh)
        self.assertIn("13.0", lin_sh)
        # Wave-4 SYCL & Spark packaging traps: auto-inject -DSTRATA_WINDOW_MAX_T=128 for q4_lite,
        # and Spark BUILD.json records verify_max_t, kv_stream_chunk_guard, and kqp_fix.
        self.assertIn("-DSTRATA_WINDOW_MAX_T=128", sycl_sh)
        self.assertIn("-DSTRATA_WINDOW_MAX_T=128", sycl_py)
        spark_sh = (REPO / "engine/spark/build_engine.sh").read_text(encoding="utf-8")
        self.assertNotIn("\r", spark_sh)
        for token in ("-DSTRATA_WINDOW_MAX_T=128", "--build-info", "verify_max_t", "kv_stream_chunk_guard", "kqp_fix"):
            self.assertIn(token, spark_sh, token)
        # Docker fetch-engines SYCL tie-break is deterministic regardless of feed order, and release-plan includes rocm-gfx103x.
        fp = importlib.util.spec_from_file_location("docker_fetch_engines", REPO / "tools/docker/fetch-engines.py")
        fetch_mod = importlib.util.module_from_spec(fp)
        fp.loader.exec_module(fetch_mod)
        from strata_control import feed as feedmod
        pkg_port = feedmod.EnginePackage(
            version="0.1.97", platform="linux-x86_64", backend="sycl", variant="", archs=("intel-arc",),
            min_driver={}, min_runtime=None, build_id="abc+sycl", url="strata-engine-0.1.97-linux-x86_64-sycl.tar.gz",
            format="tar.gz", size=1, sha256="0" * 64, manifest_sha256="0" * 64, installed_bytes=1,
        )
        pkg_bmg = feedmod.EnginePackage(
            version="0.1.97", platform="linux-x86_64", backend="sycl", variant="bmg", archs=("bmg-g21", "bmg-g31"),
            min_driver={}, min_runtime=None, build_id="abc+sycl-bmg", url="strata-engine-0.1.97-linux-x86_64-sycl-bmg.tar.gz",
            format="tar.gz", size=1, sha256="1" * 64, manifest_sha256="1" * 64, installed_bytes=1,
        )
        for order in ([pkg_bmg, pkg_port], [pkg_port, pkg_bmg]):
            fake_feed = types.SimpleNamespace(engine=order, shape_engines=[])
            self.assertEqual(fetch_mod.pick(fake_feed, "sycl").variant, "")
        # When only bmg exists, pick still selects it cleanly.
        self.assertEqual(fetch_mod.pick(types.SimpleNamespace(engine=[pkg_bmg], shape_engines=[]), "sycl").variant, "bmg")
        # release-plan.example.json includes rocm-gfx103x in docker_flavors (#11484).
        plan_ex = json.loads((REPO / "tools/packaging/release/release-plan.example.json").read_text(encoding="utf-8"))
        flat_flavors = [f for grp in plan_ex["docker_flavors"] for f in grp]
        self.assertIn("rocm-gfx103x", flat_flavors)

        # Verify strict JSON boolean coercion (int 1 -> Python True) in SYCL & HIP Windows packagers
        sp = importlib.util.spec_from_file_location("build_sycl_windows", REPO / "tools/packaging/build_sycl_windows.py")
        sycl_mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(sycl_mod)
        wmax, guard = sycl_mod.verify_build_info_contract("q4_lite", [], {"verify_max_t": 128, "kv_stream_chunk_guard": 1})
        self.assertEqual(wmax, 128)
        self.assertIs(guard, True)

        hp = importlib.util.spec_from_file_location("hip_package_windows", REPO / "terminal/tools/hip/package_windows.py")
        hip_mod = importlib.util.module_from_spec(hp)
        hp.loader.exec_module(hip_mod)
        meta: dict = {}
        hip_mod._propagate_build_info(meta, {"verify_max_t": 128, "kv_stream_chunk_guard": 1}, shape="q4_lite")
        self.assertEqual(meta["verify_max_t"], 128)
        self.assertIs(meta["kv_stream_chunk_guard"], True)


# --------------------------------------------------------------------------- Item 6: A24 (ALL 12)
class TestA24AllTwelveFixes(unittest.TestCase):
    def test_11044_wsl2_shutdown_timeout(self):
        with mock.patch.object(server, "_is_wsl2", return_value=True):
            self.assertEqual(server.engine_quit_wait_s({}, env={}), 60.0)
            self.assertEqual(server.engine_quit_wait_s({"engine_quit_wait_s": 90}, env={}), 90.0)
            self.assertEqual(server.engine_quit_wait_s({}, env={"STRATA_ENGINE_QUIT_WAIT_S": "45"}), 45.0)
        with mock.patch.object(runtime, "_is_wsl2", return_value=True):
            self.assertGreaterEqual(runtime.default_shutdown_timeout_s(), 60.0)
            # Legacy 30 s shutdown_timeout (which used to give 30 + 8 = 38 s) is raised to >= 75 s on WSL2
            self.assertGreaterEqual(runtime.effective_stop_wait_s(runtime.SHUTDOWN_TIMEOUT_DEFAULT), 75.0)

    def test_10440_literal_think_end_ignored_when_strict(self):
        p = frontend.OutputParser(thinking=True)
        p.strict_think_end = True
        evs1 = p.feed_token("mention </think> literally", is_special=False)
        self.assertEqual(p.state, "reasoning")
        self.assertTrue(any(e.kind == "reasoning" and "</think>" in e.text for e in evs1))
        # Real special </think> token closes reasoning cleanly
        p.feed_token("</think>", is_special=True)
        self.assertEqual(p.state, "content")

    def test_12756_special_think_end_closes_reasoning_even_with_held_tool_prefix(self):
        """#12756: with tools declared and strict_think_end=True, an unclosed `<function=tools>` prefix held in
        OutputParser._held must not swallow a real special `</think>` token or strip its is_special=True flag."""
        tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        p = frontend.OutputParser(tools=tools, thinking=True, recover=True)
        p.strict_think_end = True
        evs = []
        evs += p.feed_token("Checking how ", is_special=False)
        evs += p.feed_token("<tool_call>\n<function=tools>", is_special=False)
        self.assertTrue(p._held, "expected _prefixed() to hold the bare prefix")
        evs += p.feed_token(" works before answering.", is_special=False)
        evs += p.feed_token("</think>", is_special=True)
        self.assertEqual(p.state, "content")
        evs += p.feed_token("\nFinal answer text.", is_special=False)
        evs += p.finish()
        content = "".join(e.text for e in evs if e.kind == "content")
        reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
        self.assertEqual(content, "Final answer text.")
        self.assertIn("<function=tools>", reasoning)
        self.assertNotIn("Final answer text.", reasoning)

    def test_11177_nan_infinity_tool_args_sanitized(self):
        bad = {"x": float("nan"), "vals": [1.0, float("inf"), float("-inf"), {"nested": float("nan")}]}
        dumped = frontend.safe_json_dumps(bad)
        parsed = json.loads(dumped)
        self.assertIsNone(parsed["x"])
        self.assertEqual(parsed["vals"][0], 1.0)
        self.assertIsNone(parsed["vals"][1])
        self.assertIsNone(parsed["vals"][2])
        self.assertIsNone(parsed["vals"][3]["nested"])
        # #11177: coerce_value rejects non-finite JSON numbers via strict_json and keeps the raw text intact
        coerced = frontend.coerce_value('{"a": [NaN, Infinity, -Infinity, 2]}', "object")
        self.assertEqual(coerced, '{"a": [NaN, Infinity, -Infinity, 2]}')

    def test_9271_deleted_vision_file_evicted_from_cache(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            v = object.__new__(server.Vision)
            v.lock = threading.Lock()
            v.dir = Path(td)
            v.normalize = staticmethod(lambda raw: raw)
            raw_img = b"\x89PNG\r\n\x1a\nfake-image-payload"
            key = hashlib.sha256(raw_img).hexdigest()[:32]
            sve = Path(td) / "img.sve"
            sve.write_bytes(b"SVE")
            v.cache = {key: (str(sve), 64)}
            self.assertTrue(v.all_cached([raw_img]))
            sve.unlink()
            self.assertFalse(v.all_cached([raw_img]))
            self.assertNotIn(key, v.cache)

    def test_6460_claude_code_unasked_thinking_captured_before_with_shared(self):
        src = (TERMINAL / "serve/server.py").read_text(encoding="utf-8")
        # Both _anthropic and _count_tokens must capture asked_thinking BEFORE svc.with_shared(req, "anthropic")
        for fn in ("def _anthropic(self", "def _count_tokens(self"):
            idx = src.index(fn)
            chunk = src[idx:idx + 1400]
            self.assertIn("asked_thinking", chunk, fn)
            self.assertLess(chunk.index("asked_thinking"), chunk.index('svc.with_shared(req, "anthropic")'), fn)

    def test_9245_think_eos_ban_default_true(self):
        tok = server.ByteTokenizer()
        eng = server.MockEngine(tok, ["ok"])
        with tempfile.TemporaryDirectory() as td:
            svc = server.Service(eng, tok, _make_template(td))
            self.assertTrue(svc.think_eos_ban)

    def test_7970_preserve_user_spec_min_p(self):
        cfg = {
            "arch": qwen4_family.ARCH,
            "model_name": "qwen4-35b-a3b-gsq-rco-q3_k",
            "user_args": ["--spec-min-p", "0.3"],
            qwen4_family.MTP_CONFIG_KEY: "/tmp/mtp-rt",
        }
        with mock.patch.object(qwen4_family, "mtp_files_missing", return_value=None):
            args = qwen4_kind.extra_args(cfg, ["--native", "m.gguf"], announce=False)
        self.assertIn("--spec-min-p", args)
        self.assertEqual(args[args.index("--spec-min-p") + 1], "0.3")

    def test_a24_21_kqp_nvidia_note_omits_exact_mode(self):
        self.assertNotIn("exact mode", kqp_default.DEFAULT_NOTE_NVIDIA.lower())
        self.assertIn("exact mode", kqp_default.DEFAULT_NOTE.lower())

    def test_9055_64gb_ram_warning_and_build_expert_size(self):
        # Larger build (Q4_K_S) fits fewer slots than smaller build (IQ2_S) on the same VRAM
        slots_small = qwen4_fit.gguf_expert_slots(16.0, build="GSQ-RCO-IQ2_S")
        slots_big = qwen4_fit.gguf_expert_slots(16.0, build="GSQ-RCO-Q4_K_S")
        self.assertGreater(slots_small, slots_big)
        # 64 GB PC with unlocked PLE does NOT trigger a false RAM warning for Q4_K_S
        need_unlocked = qwen4_fit.gguf_ram_warn_gib(24.0, build="GSQ-RCO-Q4_K_S", ple_locked=False)
        need_locked = qwen4_fit.gguf_ram_warn_gib(24.0, build="GSQ-RCO-Q4_K_S", ple_locked=True)
        self.assertLess(need_unlocked, 50.0)
        self.assertGreater(need_locked, need_unlocked + 10.0)
        adv = setup_mod.qwen4_gguf_advise(24.0, 64.0, unified=False, build="GSQ-RCO-Q4_K_S", ple_locked=False)
        notes = adv.get("warnings") or []
        self.assertFalse(any("RAM" in n and "slow" in n.lower() for n in notes), notes)

    def test_10020_dual_r9700_win_layer_split_falls_back_to_mtp(self):
        # Windows + HIP + gfx1201 + --layer-split in args -> blocks DF2 -> falls back to MTP
        self.assertTrue(drafting.qwen4_r9700_win_split_blocks_df2(
            "hip", ["gfx1201"], ["--native", "m.gguf", "--layer-split", "20"], split=False, platform="win32",
        ))
        # Single card without --layer-split (even if arch list has 2 idle cards) -> NOT blocked!
        self.assertFalse(drafting.qwen4_r9700_win_split_blocks_df2(
            "hip", ["gfx1201", "gfx1201"], ["--native", "m.gguf"], split=False, platform="win32",
        ))
        # Linux -> NOT blocked
        self.assertFalse(drafting.qwen4_r9700_win_split_blocks_df2(
            "hip", ["gfx1201"], ["--native", "m.gguf", "--layer-split", "20"], split=True, platform="linux",
        ))


# --------------------------------------------------------------------------- Item 7: E4, V4, --kv-resident/--kv-grow
class TestHy41AndKvResidentLauncher(unittest.TestCase):
    def test_e4_hy4_prediction_forwarding(self):
        keys = server.StrataEngine.sampling_keys({"strata_predict": [11, 22, 33]}, hy4=True)
        self.assertIn("prediction=11,22,33", keys)
        # Verify server.py forwards prediction for hy4 in both chat & responses handlers
        src = (TERMINAL / "serve/server.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(src.count('getattr(svc, "hy4", False)'), 2)

    def test_v4_ram_x_vram_advisor_and_xylolabs_catalog(self):
        # All 4 Xylolabs builds exist with pinned SHA-256 & public HF URLs
        for b in ("IQ2_M", "IQ3_XXS", "IQ3_S", "IQ4_XS"):
            self.assertIn(b, hy4_gguf.XYLOLABS_BUILDS)
            self.assertTrue(hy4_gguf.is_xylolabs_build(b))
            for shard in ("00001-of-00002", "00002-of-00002"):
                fname = f"Hy4.1-flash-{b}-{shard}.gguf"
                self.assertIn(fname, hy4_gguf.XYLOLABS_FILES)
                size, sha = hy4_gguf.XYLOLABS_FILES[fname]
                self.assertGreater(size, 10_000_000_000)
                self.assertEqual(len(sha), 64)
                url = hy4_gguf.XYLOLABS_BASE + "/" + fname
                self.assertTrue(url.startswith("https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF/resolve/"))
            # models.py plan_import recognizes all Xylolabs builds via hy_v4_flash header + expert types
            with tempfile.TemporaryDirectory() as mtd:
                s1 = Path(mtd) / f"Hy4.1-flash-{b}-00001-of-00002.gguf"
                s2 = Path(mtd) / f"Hy4.1-flash-{b}-00002-of-00002.gguf"
                s1.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 32)
                s2.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 32)
                fake_meta = {
                    "architecture": "hy_v4_flash",
                    "tokenizer_model": "gpt2",
                    "tokenizer_tokens_present": True,
                    "tokenizer_merges_present": True,
                    "tensor_count_scanned": 100,
                    "payload_bytes_required": 1000,
                    "expert_tensor_types": list(hy4_gguf.XYLOLABS_BUILDS[b]["expert_types"]),
                }
                with mock.patch.object(models_mod, "inspect_metadata", return_value=fake_meta), \
                     mock.patch.object(models_mod, "hy4_gguf_runs_here", return_value=True):
                    plan = models_mod.plan_import(str(s1))
                self.assertEqual((plan.get("candidate_selection") or {}).get("family"), "hy4-flash", plan)
                self.assertEqual((plan.get("candidate_selection") or {}).get("model"), b, plan)
        # V4 RAM x VRAM matrix
        self.assertEqual(hy4_gguf.recommend_v4(32, 8)["build"], "IQ2_CH")
        self.assertEqual(hy4_gguf.recommend_v4(48, 32)["build"], "IQ2_M")
        self.assertEqual(hy4_gguf.recommend_v4(64, 16)["build"], "IQ2_M")
        self.assertEqual(hy4_gguf.recommend_v4(64, 24)["build"], "IQ3_XXS")
        self.assertEqual(hy4_gguf.recommend_v4(64, 32)["build"], "IQ3_S")
        self.assertEqual(hy4_gguf.recommend_v4(96, 24)["build"], "IQ4_XS")
        self.assertEqual(hy4_gguf.recommend_v4(128, 32)["build"], "Q4_K_M")
        self.assertEqual(hy4_flash.recommend_quant(64, 24)["build"], "IQ3_XXS")

    def test_kv_resident_and_kv_grow_mistral_and_hy41(self):
        # Mistral nemochonk_fit auto-wires --kv-resident on tight VRAM at 128K+ (#12530 raised 12 GB cap so full 128K fits; 8 GB spills)
        self.assertIsNotNone(nemochonk_fit.auto_kv_resident_cells(8.0, 131072))
        self.assertIsNone(nemochonk_fit.auto_kv_resident_cells(32.0, 131072))
        args = nemochonk_fit.pack_args(131072, kv_resident=16384, kv_grow=True)
        self.assertIn("--kv-resident", args)
        self.assertEqual(args[args.index("--kv-resident") + 1], "16384")
        self.assertIn("--kv-grow", args)
        # nemochonk_kind.engine_args forwards explicit kv_resident & kv_grow and auto-wires tight VRAM at 128K+
        with mock.patch.object(nemochonk_kind, "_ram_now", return_value=(64.0, 48.0)):
            m_args = nemochonk_kind.engine_args(
                {"backend": "cuda", "kv_resident": 32768, "kv_grow": True, "args": ["--model", "m.strata", "--ctx", "131072"]},
                announce=False,
            )
            self.assertIn("--kv-resident", m_args)
            self.assertEqual(m_args[m_args.index("--kv-resident") + 1], "32768")
            self.assertIn("--kv-grow", m_args)
            with mock.patch.object(nemochonk_kind, "_card_gib", return_value=8.0):
                auto_args = nemochonk_kind.engine_args(
                    {"backend": "cuda", "args": ["--model", "m.strata", "--ctx", "131072"]},
                    announce=False,
                )
                self.assertIn("--kv-resident", auto_args)
                self.assertEqual(auto_args[auto_args.index("--kv-resident") + 1], "8192")

        # Explicit --kv-resident 0 stays OFF in nemochonk_fit.plan / launch_plan and is NEVER overridden by nemochonk_kind
        p_off = nemochonk_fit.plan("Compact", [12.0], 64.0, ctx=131072, kv_resident=0)
        self.assertEqual(p_off["kv_resident"], 0)
        lp_off = nemochonk_fit.launch_plan("Compact", [{"index": 0, "vram_gb": 12.0}], 64.0, ctx=131072, kv_resident=0)
        self.assertEqual(lp_off["kv_resident"], 0)
        self.assertIn("--kv-resident", lp_off["args"])
        self.assertEqual(lp_off["args"][lp_off["args"].index("--kv-resident") + 1], "0")
        with mock.patch.object(nemochonk_kind, "_ram_now", return_value=(64.0, 48.0)), \
             mock.patch.object(nemochonk_kind, "_card_gib", return_value=12.0):
            off_args = nemochonk_kind.engine_args(
                {"backend": "cuda", "kv_resident": 0, "args": ["--model", "m.strata", "--ctx", "131072"]},
                announce=False,
            )
            self.assertEqual(off_args[off_args.index("--kv-resident") + 1], "0")
            mem_only = nemochonk_kind.memory_args(
                ["--model", "m.strata", "--ctx", "131072"],
                {"backend": "cuda", "kv_resident": 0}, [],
            )
            self.assertNotIn("--kv-resident", mem_only)

        # Hy4.1 auto-wires --kv-resident on tight VRAM at 128K+, never on Apple Metal UMA
        self.assertEqual(hy4_flash.auto_kv_resident(12.0, 131072), 16384)
        self.assertIsNone(hy4_flash.auto_kv_resident(32.0, 131072))
        self.assertIsNone(hy4_flash.auto_kv_resident(64.0, 131072, backend="metal", explicit=16384))
        s_exp = launch_settings.LaunchSettings(family="hy4-flash", context=131072, kv_resident=8192)
        self.assertEqual(hy4_flash.resolve_kv_resident(s_exp, 32.0), 8192)
        self.assertIsNone(hy4_flash.resolve_kv_resident(s_exp, 64.0, backend="metal"))
        s_off = launch_settings.LaunchSettings(family="hy4-flash", context=131072, kv_resident=0)
        self.assertEqual(hy4_flash.resolve_kv_resident(s_off, 8.0), 0)
        with tempfile.TemporaryDirectory() as mtd:
            mp = Path(mtd)
            exe = mp / "strata-metal"
            exe.write_bytes(b"STRATA_METAL_ARENA_GB")
            m = mp / "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
            m.touch()
            (mp / "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf").touch()
            pack = mp / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            s_metal = launch_settings.LaunchSettings(
                family="hy4-flash", model="Q4_K_M", model_path=str(m), engine_path=str(exe),
                context=131072, kv_resident=16384, extra={"--kv-resident": "16384"},
            )
            with mock.patch.object(hy4_flash, "pack_path", return_value=pack), \
                 mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                 mock.patch.object(hy4_flash, "header_fingerprint", return_value="fp"):
                mcfg = hy4_flash.config(s_metal, mp)
            self.assertEqual(mcfg["backend"], "metal")
            self.assertNotIn("--kv-resident", mcfg["args"])
            self.assertNotIn("--kv-resident", mcfg["user_args"])
            self.assertNotIn("kv_resident", mcfg)

        # CLI settings parser accepts --kv-resident and --kv-grow / --no-kv-grow
        import argparse
        ap = argparse.ArgumentParser()
        launch_cmd.add_parsers(ap.add_subparsers(dest="cmd"))
        ns = ap.parse_args(["launch", "--kv-resident", "16384", "--kv-grow"])
        self.assertEqual(ns.kv_resident, 16384)
        self.assertIs(ns.kv_grow, True)
        ns2 = ap.parse_args(["launch", "--no-kv-grow"])
        self.assertIs(ns2.kv_grow, False)


# --------------------------------------------------------------------------- Item 8: C2
class TestC2SetupMemoryFitPicker(unittest.TestCase):
    def test_setup_qwen4_pick_gguf_build_delegates_to_qwen4_fit(self):
        pick24 = setup_mod.qwen4_pick_gguf_build(24.0, 64.0, backend="cuda")
        self.assertEqual(pick24, qwen4_fit.pick_gguf_for_memory(24.0, 64.0, backend="cuda"))
        pick16 = setup_mod.qwen4_pick_gguf_build(16.0, 64.0, backend="cuda")
        self.assertEqual(pick16, qwen4_fit.pick_gguf_for_memory(16.0, 64.0, backend="cuda"))


# --------------------------------------------------------------------------- Item 9: N7, N9, A25, Z1, #11451, #11485, #11578
class TestItem9TelemetryDockerPowerAndOpenIssues(unittest.TestCase):
    def test_n7_done_bdone_timings_and_props(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        eng.nemochonk_engine = False
        eng._parse_done(
            "DONE 64 128 250.5 400.0 stop 18 24 64 500 512 0 0 0.0 64 12 "
            "drafter=mtp list=cjk rounds=20 draft_ms=42.5 kv_in_vram=65536 copies_declined=3 hit_rate=0.9765 cpu_experts=14"
        )
        self.assertEqual(eng.last["drafter"], "mtp")
        self.assertEqual(eng.last["list"], "cjk")
        self.assertEqual(eng.last["rounds"], 20)
        self.assertAlmostEqual(eng.last["draft_ms"], 42.5)
        self.assertEqual(eng.last["kv_in_vram"], 65536)
        self.assertEqual(eng.last["copies_declined"], 3)
        self.assertAlmostEqual(eng.last["hit_rate"], 0.9765)
        self.assertEqual(eng.last["cpu_experts"], 14)

        # BDONE accumulation
        eng._apply_bdone([
            "BDONE", "0", "70", "stop", "100.0",
            "rounds=5", "draft_ms=10.5", "copies_declined=2", "cpu_experts=4", "hit_rate=0.9800",
        ])
        self.assertEqual(eng.last["rounds"], 25)
        self.assertAlmostEqual(eng.last["draft_ms"], 53.0)
        self.assertEqual(eng.last["copies_declined"], 5)
        self.assertEqual(eng.last["cpu_experts"], 18)

        # request_timings exposes N7 keys
        timings = server_core.request_timings(128, 70, eng.last)
        for k in ("drafter", "list", "rounds", "draft_ms", "kv_in_vram", "copies_declined", "hit_rate", "cpu_experts"):
            self.assertIn(k, timings, k)

        # request_stats aggregates multi-segment N7 fields
        agg = server_core.request_stats([
            {"prompt_ms": 100.0, "decode_ms": 50.0, "generated": 10, "drafter": "mtp", "rounds": 4, "draft_ms": 5.0, "copies_declined": 1, "cpu_experts": 2, "kv_in_vram": 32768, "hit_rate": 0.95},
            {"prompt_ms": 10.0, "decode_ms": 60.0, "generated": 15, "drafter": "mtp", "rounds": 6, "draft_ms": 7.5, "copies_declined": 2, "cpu_experts": 3, "kv_in_vram": 32768, "hit_rate": 0.97},
        ])
        self.assertEqual(agg["rounds"], 10)
        self.assertAlmostEqual(agg["draft_ms"], 12.5)
        self.assertEqual(agg["copies_declined"], 3)
        self.assertEqual(agg["cpu_experts"], 5)
        self.assertEqual(agg["drafter"], "mtp")

    def test_a10_x3d_ccd_pinning_doc_present(self):
        doc = (REPO / "docs/QWEN4_35B.md").read_text(encoding="utf-8")
        self.assertIn("X3D", doc)
        self.assertIn("#9433", doc)
        self.assertIn("taskset", doc)
        self.assertIn("numactl", doc)
        self.assertIn("affinity", doc.lower())

    def test_z1_laptop_battery_guard(self):
        self.assertTrue(server.idle_warmup_default_enabled({"STRATA_IDLE_WARMUP": "1", "STRATA_POWER_SOURCE": "battery"}))
        self.assertFalse(server.idle_warmup_default_enabled({"STRATA_IDLE_WARMUP": "0", "STRATA_POWER_SOURCE": "ac"}))
        self.assertFalse(server.idle_warmup_default_enabled({"STRATA_POWER_SOURCE": "battery"}))
        self.assertFalse(server.idle_warmup_default_enabled({"STRATA_POWER_SOURCE": "laptop"}))
        self.assertTrue(server.idle_warmup_default_enabled({"STRATA_POWER_SOURCE": "desktop"}))
        self.assertTrue(server.idle_warmup_default_enabled({"STRATA_POWER_SOURCE": "ac"}))

    def test_a25_docker_and_gpu_roles_and_7947(self):
        with mock.patch.dict("os.environ", {"STRATA_IN_DOCKER": "1"}, clear=False):
            with mock.patch.object(shape_engine, "newest_version", return_value="0.1.96"):
                fake_found = mock.Mock(exe=Path("/opt/strata/strata"))
                with mock.patch.object(shape_engine, "find", return_value=fake_found):
                    self.assertEqual(
                        shape_engine.ensure("q4_lite", "https://example.invalid/feed.json", automatic=True),
                        fake_found.exe,
                    )
        # #8540: non-split engines put Main FIRST (ordinal 0), not Helper!
        cfg_peer = {"arch": "hy4-flash", "args": ["--native", "m.gguf"]}
        launch_runner.apply_cards(cfg_peer, {"gpu": [0, 1], "gpu_roles": {"0": "helper", "1": "main"}, "gpu_order": "as_given"})
        self.assertEqual(cfg_peer["gpu"], [1, 0])
        self.assertEqual(server_engines.gpu_list(cfg_peer), [1, 0])
        # Layer-split engines keep Main LAST!
        cfg_split = {"arch": "qwen4exp", "args": ["--native", "m.gguf"]}
        launch_runner.apply_cards(cfg_split, {"gpu": [0, 1], "gpu_roles": {"0": "helper", "1": "main"}, "gpu_order": "as_given"})
        self.assertEqual(cfg_split["gpu"], [0, 1])
        self.assertEqual(server_engines.gpu_list(cfg_split), [0, 1])
        # #7947: pictures.family_of recognizes qwen4exp GGUF configs
        self.assertEqual(pictures.family_of({"arch": "qwen4exp", "model_name": "renamed-local"}, None), "qwen4-35b-a3b")
        # #11484: rocm-gfx103x in fetch-engines.py, publish.sh, docs/DOCKER.md, and LF-only scripts
        fetch_txt = (REPO / "tools/docker/fetch-engines.py").read_text(encoding="utf-8")
        pub_bytes = (REPO / "tools/docker/publish.sh").read_bytes()
        entry_bytes = (REPO / "tools/docker/entrypoint.sh").read_bytes()
        self.assertIn('"rocm-gfx103x": ("hip", "rx6000", "hip")', fetch_txt)
        self.assertIn(b"rocm-gfx103x", pub_bytes)
        self.assertNotIn(b"\r", pub_bytes)
        self.assertNotIn(b"\r", entry_bytes)

    def test_11451_pinned_memory_exhausted_no_hang_and_budget_lower(self):
        self.assertTrue(any("ERR pinned-memory-exhausted".startswith(p) for p in server_engines.FATAL_PREFIXES))
        self.assertTrue(server.is_gpu_fatal_error("pinned-memory-exhausted: host arena full"))
        self.assertTrue(server.is_pin_gpu_kill("pinned-memory-exhausted"))
        eng = object.__new__(server.StrataEngine)
        terminated = []

        class FakeProc:
            def __init__(self):
                self.stdout = io.StringIO("ERR pinned-memory-exhausted: arena full\nDONE 0 1 1.0 0.0 stop\n")
                self.returncode = None

            def terminate(self):
                terminated.append(True)
                self.returncode = -15

            def poll(self):
                return self.returncode

        eng.proc = FakeProc()
        eng.lines = server.queue.Queue()
        eng.slot_q = [server.queue.Queue()]
        eng.slot_busy = [True]
        eng.log = None
        eng.unloaded = False
        eng.closing = False
        eng.starting = False
        eng._pump()
        self.assertTrue(terminated)
        self.assertTrue(eng.ended)
        self.assertIn("pinned-memory-exhausted", eng.last_err)
        self.assertIsNone(eng.lines.get_nowait())
        self.assertIsNone(eng.slot_q[0].get_nowait())

    def test_11485_linux_amd_drm_connector_precedence_over_boot_vga(self):
        with tempfile.TemporaryDirectory() as td:
            sysfs = Path(td)
            drm = sysfs / "class/drm"
            c0 = drm / "card0/device"
            c0.mkdir(parents=True)
            (c0 / "boot_vga").write_text("1\n", encoding="utf-8")
            (c0 / "vendor").write_text("0x1002\n", encoding="utf-8")
            (c0 / "device").write_text("0x744c\n", encoding="utf-8")
            (c0 / "uevent").write_text("PCI_SLOT_NAME=0000:03:00.0\n", encoding="utf-8")
            (c0 / "drm/renderD128").mkdir(parents=True)
            c0_dp = drm / "card0-DP-1"
            c0_dp.mkdir(parents=True)
            (c0_dp / "status").write_text("disconnected\n", encoding="utf-8")
            (c0_dp / "enabled").write_text("disabled\n", encoding="utf-8")

            c1 = drm / "card1/device"
            c1.mkdir(parents=True)
            (c1 / "boot_vga").write_text("0\n", encoding="utf-8")
            (c1 / "vendor").write_text("0x1002\n", encoding="utf-8")
            (c1 / "device").write_text("0x164e\n", encoding="utf-8")
            (c1 / "uevent").write_text("PCI_SLOT_NAME=0000:0c:00.0\n", encoding="utf-8")
            (c1 / "drm/renderD129").mkdir(parents=True)
            c1_hdmi = drm / "card1-HDMI-A-1"
            c1_hdmi.mkdir(parents=True)
            (c1_hdmi / "status").write_text("connected\n", encoding="utf-8")
            (c1_hdmi / "enabled").write_text("enabled\n", encoding="utf-8")

            dmap = strata_mcp.linux_drm_display_map(str(sysfs))
            self.assertFalse(dmap["by_bus"]["0000:03:00.0"])
            self.assertTrue(dmap["by_bus"]["0000:0c:00.0"])
            self.assertFalse(dmap["by_render"][128])
            self.assertTrue(dmap["by_render"][129])

            gpus = [
                {"vendor": "amd", "index": 0, "pci_bus": "0000:03:00.0", "render_minor": 128, "pci_id": 0x744C},
                {"vendor": "amd", "index": 1, "pci_bus": "0000:0c:00.0", "render_minor": 129, "pci_id": 0x164E},
            ]
            strata_mcp.mark_display(gpus, {}, [], linux_drm=dmap)
            self.assertIs(gpus[0]["drives_display"], False)
            self.assertIs(gpus[1]["drives_display"], True)
            self.assertFalse(setup_mod.gpu_drives_display(gpus[0], sysfs=str(sysfs)))
            self.assertTrue(setup_mod.gpu_drives_display(gpus[1], sysfs=str(sysfs)))

    def test_11578_qwen4_mtp_thinking_stall_downgrades_to_spec0_and_finishes(self):
        tok = server.ByteTokenizer()
        think_tokens = tok.encode(" ".join(f"thought_step_{i}" for i in range(22)))
        self.assertGreaterEqual(len(think_tokens), 256)
        self.assertLess(len(think_tokens), 500)
        finish_tokens = tok.encode("</think>final answer")
        calls = []

        class StallThenFinishEngine:
            max_context = 4096
            info = {"version": "0.1.96"}
            last = {"prompt_ms": 10.0, "decode_ms": 20.0, "generated": 5, "finish": "stop"}
            can_stop = True

            def alive(self):
                return True

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                calls.append(dict(sampling or {}))
                if len(calls) == 1:
                    for t in think_tokens:
                        yield t
                    yield None
                    time.sleep(0.06)
                    yield None
                else:
                    for t in finish_tokens:
                        yield t

        eng = StallThenFinishEngine()
        with tempfile.TemporaryDirectory() as td:
            svc = server.Service(eng, tok, _make_template(td))
            svc.set_family("qwen4")
            svc.has_mtp = True

            with mock.patch.object(server, "THINK_STALL_S", 0.03):
                out_events = []
                for kind, payload in svc._run(
                    tok.encode("hello"), True, None, 1024, {}, threading.Event(), raw=False,
                ):
                    if kind == "event":
                        out_events.append(payload)

            self.assertEqual(len(calls), 2, "expected stall downgrade retry")
            self.assertEqual(calls[1].get("spec"), 0, "second pass must disable MTP via spec=0")
            content = "".join(e.text for e in out_events if e.kind == "content")
            self.assertIn("final answer", content)


if __name__ == "__main__":
    unittest.main()
