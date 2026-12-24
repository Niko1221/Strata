"""Comprehensive unit tests for Hy4.1-Flash control, dual-suffix serve dialect, Shard-2 SHA-256 deduplication,
safe shared-file deletion, 4-vendor launch support, 30x512 SWA ring KV fit, legacy .strata read-only fallback,
auto-migration of stale auto-defaults (Pilot 1), and plain-English Speed Health diagnostics (Pilot 2)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "tools") not in sys.path:
    sys.path.insert(0, str(HERE / "tools"))

from serve import frontend, hy4_dialect, hy4_kind  # noqa: E402
from serve.server_parts import http_api  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_cli.launch.catalog import Computer  # noqa: E402
from strata_control import engine_component as ec, hy4_family, hy4_fit, hy4_flash, hy4_gguf, model_delete  # noqa: E402
from tests.terminal.test_models import gguf_fixture  # noqa: E402


class DualSuffixDialectTests(unittest.TestCase):
    """Objective 1: accept BOTH :6124c78e (AngelSlim GGUF) and :opensource (Tencent HF base) across all 24+ control tags."""

    def test_all_24_control_tags_registered_and_normalized(self):
        self.assertGreaterEqual(len(hy4_dialect.CONTROL_TOKENS), 24)
        self.assertEqual(hy4_dialect.control_token_id("<｜hy_start:6124c78e｜>"), 120000)
        self.assertEqual(hy4_dialect.control_token_id("<｜hy_start:opensource｜>"), 120000)
        self.assertEqual(hy4_dialect.control_token_id("<｜hy_middle:6124c78e｜>"), 120001)
        self.assertEqual(hy4_dialect.control_token_id("<｜hy_pad:6124c78e｜>"), 120002)
        self.assertEqual(hy4_dialect.control_token_id("<｜hy_EOT｜>"), 120008)
        self.assertEqual(hy4_dialect.control_token_id("<｜hy_end:6124c78e｜>"), 120025)
        self.assertEqual(hy4_dialect.control_token_id("<｜hy_end:opensource｜>"), 120025)
        self.assertEqual(hy4_dialect.control_token_id("<think:6124c78e>"), 120029)
        self.assertEqual(hy4_dialect.control_token_id("<tool_call:6124c78e>"), 120033)
        self.assertEqual(hy4_dialect.control_token_id("<tool_calls:6124c78e>"), 120035)
        self.assertEqual(hy4_dialect.control_token_id("<tool_response:6124c78e>"), 120037)
        self.assertEqual(hy4_dialect.control_token_id("<｜reasoning_mode:6124c78e｜>"), 120039)
        self.assertEqual(hy4_dialect.control_token_id("<arg_key:6124c78e>"), 120040)
        self.assertEqual(hy4_dialect.control_token_id("<arg_value:6124c78e>"), 120042)
        self.assertEqual(hy4_dialect.control_token_id("<｜hy_video▁pad:6124c78e｜>"), 120124)
        self.assertEqual(
            hy4_dialect.normalize_control_tag("<think:opensource>", ":6124c78e"),
            "<think:6124c78e>",
        )
        self.assertEqual(
            hy4_dialect.normalize_control_tag("</tool_call:6124c78e>", ":opensource"),
            "</tool_call:opensource>",
        )

    def test_detect_suffix_and_chat_template_caps(self):
        tpl_6124 = (
            "{% for m in messages %}{% if m.role == 'system' %}{{ m.content }}{% endif %}"
            "{% if m.tool_calls %}{% for tc in m.tool_calls %}<tool_call:6124c78e>{{ tc.function.name }}<arg_key:6124c78e>arg</arg_key:6124c78e><arg_value:6124c78e>{{ tc.function.arguments.arg }}</arg_value:6124c78e></tool_call:6124c78e>{% endfor %}{% endif %}"
            "{% if m.role == 'tool' %}{{ m.content }}{% endif %}"
            "{% if m.reasoning_content %}{{ m.reasoning_content }}{% endif %}{% endfor %}"
            "{% if tools %}<｜hy_start:6124c78e｜><tool_calls:6124c78e>{% for t in tools %}{{ t.name }} {{ t.description }}{% endfor %}</tool_calls:6124c78e>{% endif %}"
        )
        tpl_open = tpl_6124.replace(":6124c78e", ":opensource")
        self.assertEqual(hy4_dialect.detect_suffix(tpl_6124), ":6124c78e")
        self.assertEqual(hy4_dialect.detect_suffix(tpl_open), ":opensource")
        self.assertEqual(hy4_dialect.detect_suffix("plain template"), ":opensource")

        with tempfile.TemporaryDirectory() as d:
            for idx, (tpl, want_suffix) in enumerate(((tpl_6124, ":6124c78e"), (tpl_open, ":opensource"))):
                p = Path(d) / f"tpl_{idx}.jinja"
                p.write_text(tpl, encoding="utf-8")
                ct = frontend.ChatTemplate(p)
                self.assertTrue(ct._is_hy4)
                self.assertTrue(ct.caps["supports_tools"], want_suffix)
                self.assertTrue(ct.caps["supports_tool_calls"], want_suffix)
                self.assertTrue(ct.caps["supports_parallel_tool_calls"], want_suffix)
                self.assertTrue(ct.caps["supports_system_role"], want_suffix)
                self.assertTrue(ct.caps["supports_preserve_reasoning"], want_suffix)

    def test_streaming_thinking_and_tool_calls_both_suffixes(self):
        for suffix in (":6124c78e", ":opensource"):
            with self.subTest(suffix=suffix):
                sample = (
                    f"<think{suffix}>Step 1: check weather.</think{suffix}>"
                    f"Sure! "
                    f"<tool_calls{suffix}>"
                    f"<tool_call{suffix}>get_weather"
                    f"<arg_key{suffix}>city</arg_key{suffix}>"
                    f"<arg_value{suffix}>Paris</arg_value{suffix}>"
                    f"</tool_call{suffix}>"
                    f"</tool_calls{suffix}>"
                    f"<｜hy_end{suffix}｜>"
                )
                d_whole = hy4_dialect.Hy4Dialect()
                out_whole = d_whole.feed(sample, final=True)

                d_stream = hy4_dialect.Hy4Dialect()
                chunks = [d_stream.feed(sample[i:i + 3]) for i in range(0, len(sample), 3)]
                chunks.append(d_stream.feed("", final=True))
                out_stream = "".join(chunks)

                self.assertEqual(out_whole, out_stream)
                self.assertIn("<think>Step 1: check weather.</think>", out_whole)
                self.assertIn("Sure! ", out_whole)
                self.assertIn("<function=get_weather>", out_whole)
                self.assertIn("<parameter=city>\nParis\n</parameter>", out_whole)
                self.assertNotIn(suffix, out_whole)

    def test_official_model_card_sampling_and_reasoning_defaults(self):
        expected = {"temperature": 0.9, "top_p": 1.0, "top_k": -1}
        self.assertEqual(hy4_dialect.SAMPLING_DEFAULTS, expected)
        self.assertEqual(hy4_kind.SAMPLING_DEFAULTS, expected)
        self.assertEqual(http_api.MODEL_CARD_SAMPLING["hy4-flash"]["thinking"], expected)
        self.assertEqual(http_api.MODEL_CARD_SAMPLING["hy4-flash"]["instruct"], expected)
        self.assertFalse(hy4_dialect.ADD_BOS_TOKEN)
        self.assertFalse(hy4_kind.ADD_BOS_TOKEN)
        self.assertEqual(hy4_dialect.DEFAULT_REASONING_EFFORT, "high")
        self.assertIn("high", hy4_dialect.EFFORT)
        self.assertIn("no_think", hy4_dialect.EFFORT)
        self.assertIn("<｜hy_end:6124c78e｜>", hy4_kind.END_TEXTS)
        self.assertIn("<｜hy_end:opensource｜>", hy4_kind.END_TEXTS)
        self.assertIn("<｜hy_EOT｜>", hy4_kind.END_TEXTS)
        # preserved_thinking = bool(tools) unless no_think
        self.assertFalse(hy4_dialect.preserved_thinking_default(None, "high"))
        self.assertFalse(hy4_dialect.preserved_thinking_default([], "high"))
        self.assertTrue(hy4_dialect.preserved_thinking_default([{"name": "f"}], "high"))
        self.assertFalse(hy4_dialect.preserved_thinking_default([{"name": "f"}], "no_think"))
        self.assertEqual(
            hy4_dialect.force_text("<tool_call>\n<function=get_weather>\n", ":6124c78e"),
            "<tool_calls:6124c78e><tool_call:6124c78e>get_weather",
        )
        self.assertEqual(
            hy4_dialect.force_text("<tool_call>\n<function=get_weather>\n", ":opensource"),
            "<tool_calls:opensource><tool_call:opensource>get_weather",
        )
        # Delta check: official Hy4.1-Flash chat_template.jinja strictly accepts ONLY 'high' and 'no_think'
        for raw in ("none", "off", "no_think", "disabled", False):
            self.assertEqual(hy4_dialect.normalize_effort(raw, allow_max=False), "no_think", raw)
        for raw in ("low", "medium", "minimal", "high", "max", "xhigh", "unknown"):
            self.assertEqual(hy4_dialect.normalize_effort(raw, allow_max=False), "high", raw)
        strict_hy41_tpl = (
            "{% if reasoning_effort is defined and reasoning_effort not in ['high', 'no_think'] %}"
            "{{ raise_exception('invalid reasoning_effort: ' ~ reasoning_effort) }}"
            "{% endif %}<｜hy_start:6124c78e｜>{{ reasoning_effort | default('high') }}"
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "hy41_strict.jinja"
            p.write_text(strict_hy41_tpl, encoding="utf-8")
            ct = frontend.ChatTemplate(p)
            self.assertTrue(ct._is_hy4)
            self.assertFalse(ct._hy4_supports_max)
            for raw, want in (("none", "no_think"), ("off", "no_think"), ("low", "high"), ("medium", "high"), ("high", "high"), ("max", "high")):
                out = ct.render([{"role": "user", "content": "hi"}], reasoning_effort=raw)
                self.assertTrue(out.endswith(want), (raw, out))


class Shard2DedupAndCatalogTests(unittest.TestCase):
    """Objective 2: AngelSlim/Hy4.1-flash-GGUF catalog, Phase 0 companions, Shard-2 SHA-256 verification & Hy4.0 rejection."""

    def test_exact_pins_and_companions_and_pending_hooks(self):
        self.assertEqual(hy4_gguf.REPO, "AngelSlim/Hy4.1-flash-GGUF")
        self.assertEqual(hy4_gguf.REVISION, "6e4532ba75ed34cb38480222dc72836f37a4693e")
        self.assertEqual(hy4_gguf.ORDER, ("IQ2_CH", "IQ2_AH", "Q4_K_M"))

        self.assertEqual(
            hy4_gguf.FILES["Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"],
            (62_736_392_224, "283f4548832bbd049aaf1545ee720a39aac29398c9062b7ed921cc6d5514a360"),
        )
        self.assertEqual(
            hy4_gguf.FILES["Hy4.1-flash-IQ2_AH-00001-of-00002.gguf"],
            (71_635_656_736, "9f4e02f2e31e933ff8f4384ca05aef548299d25f1009e5733f51dc1f09a33313"),
        )
        self.assertEqual(
            hy4_gguf.FILES["Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"],
            (104_986_517_536, "90a97ef815fa7373dc49783c30a3eaaaddc397e561904dc72ed07498047de111"),
        )
        self.assertEqual(
            (hy4_gguf.SHARD2_BYTES, hy4_gguf.SHARD2_SHA256),
            (63_360_616_128, "653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3"),
        )
        # Exact Phase 0 companion assets & live HF companion repo pin
        self.assertEqual(hy4_gguf.COMPANION_REPO, "strata-engine/Hy4.1-Flash-Strata")
        self.assertEqual(hy4_gguf.COMPANION_REVISION, "6b6d5cd2c49537889a02722ad0efda13324aa856")
        self.assertEqual(
            hy4_gguf.companion_sources(env={}),
            [f"https://huggingface.co/{hy4_gguf.COMPANION_REPO}/resolve/{hy4_gguf.COMPANION_REVISION}"],
        )
        self.assertEqual(
            hy4_gguf.COMPANION_FILES["Hy4.1-flash-DFly2.1-Q8_0.gguf"],
            (907_787_200, "bfb88abf8474e5644080265ba4033d78e2c083beaf51155cb14d1c8c2d8bc48b"),
        )
        self.assertEqual(
            hy4_gguf.COMPANION_FILES["mmproj-Hy4.1-flash-bf16.gguf"],
            (971_849_088, "1cd7c3b974424f76381ca7ccbf9f896adc6ee87cc0df5c2cf7c6f9e3b8cd2658"),
        )
        # Pending hooks ready but unlisted
        for pending in ("Q3_K", "SPARK-4Bit", "SPARK-4Bit-Fast"):
            self.assertIn(pending, hy4_gguf.PENDING_BUILDS)
            self.assertNotIn(pending, hy4_gguf.ORDER)
            self.assertFalse(hy4_gguf.is_build(pending))

    def test_verify_shard2_accepts_hy41_and_explicitly_rejects_hy40(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            good_bytes = b"HY41-SHARD2-PAYLOAD"
            hy40_bytes = b"HY40-SHARD2-PAYLOAD"
            bad_bytes = b"CORRUPT-SHARD2-DATA"
            good_sha = hashlib.sha256(good_bytes).hexdigest()
            hy40_sha = hashlib.sha256(hy40_bytes).hexdigest()

            p_good = root / "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf"
            p_hy40 = root / "Hy4.1-flash-IQ2_AH-00002-of-00002.gguf"
            p_bad = root / "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf"
            p_good.write_bytes(good_bytes)
            p_hy40.write_bytes(hy40_bytes)
            p_bad.write_bytes(bad_bytes)

            with mock.patch.object(hy4_gguf, "HY40_SHARD2_SHAS", {hy40_sha: "Hy4.0 Q4_K_M_MTP_Q8_0"}):
                self.assertEqual(
                    hy4_gguf.verify_shard2(p_good, expected_bytes=len(good_bytes), expected_sha256=good_sha),
                    good_sha,
                )
                with self.assertRaises(ValueError) as ctx_hy40:
                    hy4_gguf.verify_shard2(p_hy40, expected_bytes=len(good_bytes), expected_sha256=good_sha)
                self.assertIn("Hy4.0", str(ctx_hy40.exception))
                with self.assertRaises(ValueError) as ctx_bad:
                    hy4_gguf.verify_shard2(p_bad, expected_bytes=len(good_bytes), expected_sha256=good_sha)
                self.assertIn("SHA-256", str(ctx_bad.exception))

    def test_deduplicate_shard2_across_hy41_quants(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            payload = b"HY41-SHARED-EXPERT-SHARD2-BYTES"
            sha = hashlib.sha256(payload).hexdigest()
            s2_iq2 = folder / hy4_gguf.second_shard_name("IQ2_CH")
            s2_q4 = folder / hy4_gguf.second_shard_name("Q4_K_M")
            s2_iq2.write_bytes(payload)

            found = hy4_gguf.find_existing_shard2(folder, verify=True, expected_bytes=len(payload), expected_sha256=sha)
            self.assertEqual(found, s2_iq2)
            reused = hy4_gguf.deduplicate_shard2(folder, "Q4_K_M", verify=True, expected_bytes=len(payload), expected_sha256=sha)
            self.assertEqual(reused, s2_q4)
            self.assertTrue(s2_q4.is_file())
            self.assertEqual(s2_q4.read_bytes(), payload)


class SafeSharedShard2DeleteTests(unittest.TestCase):
    """Objective 2 (#11199-style): deleting one Hy4.1 quant NEVER deletes shared Shard 2 while another quant references it."""

    def _setup_two_quants(self, root: Path, link_mode: str):
        home = root / "install"
        models_dir = root / "models" / "hy4-flash"
        home.mkdir(parents=True)
        models_dir.mkdir(parents=True)

        iq2_s1 = models_dir / "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"
        q4_s1 = models_dir / "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
        iq2_s2 = models_dir / "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf"
        q4_s2 = models_dir / "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf"
        dfly = models_dir / hy4_gguf.DFLY_FILE
        vis = models_dir / hy4_gguf.VISION_FILE

        iq2_s1.write_bytes(b"iq2-shard1-bytes")
        q4_s1.write_bytes(b"q4-shard1-bytes")
        iq2_s2.write_bytes(b"shared-shard2-bytes-59gib")
        dfly.write_bytes(b"dfly21-bytes")
        vis.write_bytes(b"mmproj-bytes")

        if link_mode == "hardlink":
            os.link(iq2_s2, q4_s2)
        elif link_mode == "same_path":
            q4_s2 = iq2_s2
        else:
            q4_s2.write_bytes(b"independent-copy")

        cfg_iq2 = home / "strata-hy4-flash-iq2_ch.json"
        cfg_q4 = home / "strata-hy4-flash-q4_k_m.json"
        cfg_iq2.write_text(json.dumps({
            "arch": "hy4-flash",
            "args": ["--native", str(iq2_s1), "--engram", str(iq2_s2), "--draft-model", str(dfly), "--vision-shard", str(vis)],
        }), encoding="utf-8")
        cfg_q4.write_text(json.dumps({
            "arch": "hy4-flash",
            "args": ["--native", str(q4_s1), "--engram", str(q4_s2), "--draft-model", str(dfly), "--vision-shard", str(vis)],
        }), encoding="utf-8")
        return home, cfg_iq2, cfg_q4, iq2_s1, q4_s1, iq2_s2, q4_s2, dfly, vis

    def test_delete_one_quant_preserves_hardlinked_shared_shard2_and_companions(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            home, cfg_iq2, cfg_q4, iq2_s1, q4_s1, iq2_s2, q4_s2, dfly, vis = self._setup_two_quants(root, "hardlink")
            mroots = [root / "models"]
            plan1 = model_delete.plan_delete(cfg_iq2, all_configs=[cfg_iq2, cfg_q4], managed_roots=mroots)
            del_names = {p.name for p in plan1["disk_files"]}
            self.assertIn(iq2_s1.name, del_names)
            self.assertNotIn(iq2_s2.name, del_names)
            self.assertNotIn(dfly.name, del_names)
            self.assertNotIn(vis.name, del_names)
            res1 = model_delete.apply_delete(plan1, delete_files=True)
            self.assertGreater(res1["bytes_freed"], 0)
            self.assertFalse(iq2_s1.exists())
            self.assertTrue(q4_s2.exists())
            self.assertTrue(dfly.exists())
            self.assertTrue(vis.exists())

            # Once the last quant is deleted, its shards + companions are freed cleanly
            plan2 = model_delete.plan_delete(cfg_q4, all_configs=[cfg_q4], managed_roots=mroots)
            del_names2 = {p.name for p in plan2["disk_files"]}
            self.assertIn(q4_s1.name, del_names2)
            self.assertIn(q4_s2.name, del_names2)
            self.assertIn(dfly.name, del_names2)
            self.assertIn(vis.name, del_names2)
            res2 = model_delete.apply_delete(plan2, delete_files=True)
            self.assertGreater(res2["bytes_freed"], 0)
            self.assertFalse(q4_s1.exists())
            self.assertFalse(q4_s2.exists())
            self.assertFalse(dfly.exists())
            self.assertFalse(vis.exists())

    def test_delete_one_quant_preserves_same_path_shared_shard2(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            home, cfg_iq2, cfg_q4, iq2_s1, q4_s1, iq2_s2, _q4_s2, dfly, vis = self._setup_two_quants(root, "same_path")
            mroots = [root / "models"]
            plan1 = model_delete.plan_delete(cfg_iq2, all_configs=[cfg_iq2, cfg_q4], managed_roots=mroots)
            self.assertNotIn(iq2_s2, plan1["disk_files"])
            model_delete.apply_delete(plan1, delete_files=True)
            self.assertFalse(iq2_s1.exists())
            self.assertTrue(iq2_s2.exists())


class FourVendorAndSwaFitTests(unittest.TestCase):
    """Objectives 2 & 3: 4-vendor runs_here, 30x512 SWA ring KV fit, lifted Metal cap, Vision CPU/GPU mode, DFly2.1."""

    def test_four_vendor_runs_here(self):
        for backend in ("cuda", "hip", "metal", "sycl"):
            with mock.patch.object(ec, "detect_backend", return_value=(backend, "test")):
                self.assertTrue(hy4_gguf.runs_here(), backend)
        for bad in (None, "", "cpu", "vulkan"):
            with mock.patch.object(ec, "detect_backend", return_value=(bad, "test")):
                self.assertFalse(hy4_gguf.runs_here(), bad)

    def test_swa_ring_kv_exact_budget_and_metal_cap_lifted(self):
        kv_fp16 = hy4_fit.swa_ring_kv_gib(131072, "fp16")
        kv_q8 = hy4_fit.swa_ring_kv_gib(131072, "int8")
        self.assertAlmostEqual(kv_fp16, 1.704, delta=0.01)
        self.assertAlmostEqual(kv_q8, 0.994, delta=0.01)
        self.assertLess(kv_q8, 1.0)
        self.assertEqual(hy4_gguf.swa_kv_gib(131072, "fp16"), kv_fp16)
        self.assertAlmostEqual(hy4_flash.swa_kv_gib(131072, "fp16"), kv_fp16, delta=0.01)
        self.assertEqual(hy4_fit.METAL_MAX_CONTEXT, 1048576)
        self.assertEqual(hy4_flash.METAL_MAX_CONTEXT, 1048576)
        self.assertEqual(hy4_gguf.MAX_CONTEXT, 1048576)
        self.assertEqual(
            tuple(hy4_fit.GGUF_CONTEXTS),
            (4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576),
        )
        # 30x512 SWA ring KV scales smoothly all the way to 1M (1,048,576)
        kv_1m_fp16 = hy4_fit.swa_ring_kv_gib(1048576, "fp16")
        kv_1m_q8 = hy4_fit.swa_ring_kv_gib(1048576, "int8")
        self.assertAlmostEqual(kv_1m_fp16, 13.516, delta=0.05)
        self.assertAlmostEqual(kv_1m_q8, 7.884, delta=0.05)
        # Delta check: Metal defaults to FP16 KV (faster on Metal MLA; 1.70 GiB @ 128K with SWA rings)
        self.assertEqual(hy4_gguf.default_kv("metal"), "fp16")
        self.assertEqual(hy4_gguf.default_kv("cuda"), "int8")
        # Owner default confirmation: parallel=1 (C1) baseline on ALL hardware, explicit --parallel N opt-in, 1M context allowed on Metal
        self.assertEqual(hy4_gguf.DEFAULT_PARALLEL, 1)
        self.assertEqual(hy4_flash.DEFAULT_PARALLEL, 1)
        with tempfile.TemporaryDirectory() as d:
            m_exe = Path(d) / "strata"
            m_exe.write_bytes(b"\0STRATA_METAL_ARENA_GB\0HY4_FLASH_EXPERT_HOST mode=\0HY4_FLASH_KV_Q8 enabled\0")
            m_exe.chmod(0o755)
            sm = S.LaunchSettings(family="hy4-flash", model="IQ2_AH", engine_path=str(m_exe), context=1048576)
            hy4_flash._metal_defaults(sm, Path(d))
            self.assertEqual(sm.kv, "fp16")
            self.assertEqual(sm.parallel, 1)
            self.assertEqual(sm.context, 1048576)

            sm_p4 = S.LaunchSettings(family="hy4-flash", model="IQ2_AH", engine_path=str(m_exe), parallel=4)
            hy4_flash._metal_defaults(sm_p4, Path(d))
            self.assertEqual(sm_p4.parallel, 4)

            c_nv = Computer(ram_gb=128, engine_vendor="nvidia", gpus=[{"index": 0, "vendor": "nvidia", "vram_gb": 32, "usable": True}])
            s_c1 = S.LaunchSettings(family="hy4-flash", model="Q4_K_M")
            hy4_flash.defaults(s_c1, c_nv)
            self.assertEqual(s_c1.parallel, 1)
            s_c4 = S.LaunchSettings(family="hy4-flash", model="Q4_K_M", parallel=4)
            hy4_flash.defaults(s_c4, c_nv)
            self.assertEqual(s_c4.parallel, 4)
            with self.assertRaises(ValueError):
                hy4_flash.defaults(S.LaunchSettings(family="hy4-flash", model="Q4_K_M", parallel=0), c_nv)

    def test_auto_recommendations_match_hardware_tiers(self):
        self.assertEqual(hy4_gguf.recommend(64, 12), "IQ2_CH")
        self.assertEqual(hy4_gguf.recommend(64, 24), "IQ2_CH")
        self.assertEqual(hy4_gguf.recommend(64, 32), "IQ2_CH")
        self.assertEqual(hy4_gguf.recommend(64, None, unified=True), "IQ2_AH")
        self.assertEqual(hy4_gguf.recommend(96, None, unified=True), "IQ2_AH")
        self.assertEqual(hy4_gguf.recommend(96, 24), "IQ2_AH")
        self.assertEqual(hy4_gguf.recommend(128, 32), "Q4_K_M")
        self.assertEqual(hy4_gguf.recommend(192, 96), "Q4_K_M")
        self.assertEqual(hy4_gguf.recommend(128, None, unified=True), "Q4_K_M")

    def test_vision_mode_defaults_and_dfly21_wiring(self):
        self.assertEqual(hy4_gguf.default_vision_mode(12.0, unified=False), "cpu")
        self.assertEqual(hy4_gguf.default_vision_mode(16.0, unified=False), "cpu")
        self.assertEqual(hy4_gguf.default_vision_mode(20.0, unified=False), "cpu")
        self.assertEqual(hy4_gguf.default_vision_mode(24.0, unified=False), "gpu")
        self.assertEqual(hy4_gguf.default_vision_mode(32.0, unified=False), "gpu")
        self.assertEqual(hy4_gguf.default_vision_mode(None, unified=True), "gpu")

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m1 = root / "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"
            m2 = root / "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf"
            dfly = root / hy4_gguf.DFLY_FILE
            vis = root / hy4_gguf.VISION_FILE
            exe = root / "strata"
            m1.write_bytes(gguf_fixture(architecture="hy_v4_flash", expert_type=12))
            m2.write_bytes(b"s2")
            dfly.write_bytes(gguf_fixture(architecture="hy_v4_next_dfly", expert_type=8))
            vis.write_bytes(b"mmproj")
            exe.write_bytes(
                b"\0HY4_FLASH_EXPERT_HOST mode=\0"
                b"hy4-flash requires a hy_v4_flash mmproj GGUF\0"
                b"--draft dfly requires F16 or Q8_0 KV\0"
                b"HY4_FLASH_KV_Q8 enabled\0"
            )
            exe.chmod(0o755)

            # 16 GB discrete GPU -> CPU vision default (--vision-mode cpu) + auto-discovered DFly2.1!
            c16 = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[{"index": 0, "vendor": "nvidia", "vram_gb": 16, "usable": True}])
            s16 = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), engine_path=str(exe), vision="on")
            with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                    mock.patch.object(hy4_flash, "available_vram_gib", return_value=15.5):
                hy4_flash.defaults(s16, c16)
            self.assertEqual(s16.extra.get("--vision-mode"), "cpu")
            self.assertEqual(s16.drafting, "dfly2.1")
            self.assertEqual(Path(s16.dfly_model).resolve(), dfly.resolve())
            with mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                    mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
                cfg16 = hy4_flash.config(s16, root)
            self.assertEqual(cfg16["tuning_version"], "hy41-v1")
            self.assertIn("--vision-mode", cfg16["args"])
            self.assertEqual(cfg16["args"][cfg16["args"].index("--vision-mode") + 1], "cpu")
            self.assertIn("--draft-model", cfg16["args"])

            # 24 GB discrete AMD GPU -> GPU vision default (--vision-mode gpu) + hip backend
            c24 = Computer(ram_gb=128, engine_vendor="amd", gpus=[{"index": 0, "vendor": "amd", "vram_gb": 24, "usable": True}])
            s24 = S.LaunchSettings(family="hy4-flash", model="IQ2_AH", model_path=str(m1), engine_path=str(exe), vision="on")
            with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                    mock.patch.object(hy4_flash, "available_vram_gib", return_value=23.5):
                hy4_flash.defaults(s24, c24)
            self.assertEqual(s24.extra.get("--vision-mode"), "gpu")
            with mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                    mock.patch.object(ec, "detect_backend", return_value=("hip", "test")):
                cfg24 = hy4_flash.config(s24, root)
            self.assertEqual(cfg24["backend"], "hip")
            self.assertEqual(cfg24["args"][cfg24["args"].index("--vision-mode") + 1], "gpu")


class SpeedUxPilotsTests(unittest.TestCase):
    """Owner Addendum Pilots: (1) auto-migrate stale auto-defaults & (2) plain-English speed_health diagnostics."""

    def test_pilot1_auto_migrate_refreshes_stale_auto_defaults_and_preserves_user_overrides(self):
        stale_cfg = {
            "arch": "hy4-flash",
            "tuning_version": "hy40-old",
            "args": ["--native", "m.gguf", "--pack", "p", "--context", "65536", "--expert-vram", "6.0", "--vision-mode", "cpu"],
            "user_args": ["--vision-mode", "cpu"],
            "env": {"STRATA_HY4_FLASH_KV": "f16", "STRATA_HY4_FLASH_CPU_MISS_MAX": "4"},
            "user_env": ["STRATA_HY4_FLASH_CPU_MISS_MAX"],
        }
        fresh_auto_args = ["--context", "131072", "--expert-vram", "10.11", "--vision-mode", "gpu"]
        fresh_auto_env = {"STRATA_HY4_FLASH_KV": "q8_0", "STRATA_HY4_FLASH_CPU_MISS_MAX": "16"}

        updated, migrated = hy4_flash.migrate_stale_auto_defaults(stale_cfg, fresh_auto_args, fresh_auto_env)
        self.assertTrue(migrated)
        self.assertEqual(updated["tuning_version"], hy4_flash.TUNING_VERSION)
        self.assertEqual(updated["args"][updated["args"].index("--context") + 1], "131072")
        self.assertEqual(updated["args"][updated["args"].index("--expert-vram") + 1], "10.11")
        # User-overridden --vision-mode cpu & STRATA_HY4_FLASH_CPU_MISS_MAX=4 stay preserved!
        self.assertEqual(updated["args"][updated["args"].index("--vision-mode") + 1], "cpu")
        self.assertEqual(updated["env"]["STRATA_HY4_FLASH_KV"], "q8_0")
        self.assertEqual(updated["env"]["STRATA_HY4_FLASH_CPU_MISS_MAX"], "4")

        # Second call at current tuning_version is a no-op
        again, migrated2 = hy4_flash.migrate_stale_auto_defaults(updated, ["--context", "8192"])
        self.assertFalse(migrated2)
        self.assertEqual(again["args"], updated["args"])

    def test_pilot2_speed_health_plain_english_summary_and_vram_pressure_warning(self):
        cfg = {
            "arch": "hy4-flash",
            "kv": "int8",
            "drafting": "dfly2.1",
            "args": [
                "--native", "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf",
                "--context", "131072",
                "--expert-vram", "12.5",
                "--vision-shard", "mmproj-Hy4.1-flash-bf16.gguf",
                "--vision-mode", "cpu",
                "--draft", "dfly2.1", "--draft-model", "Hy4.1-flash-DFly2.1-Q8_0.gguf", "--draft-max", "5",
            ],
        }
        healthy = hy4_flash.speed_health(cfg, {
            "expert_vram_hit_pct": 92,
            "engram_tier": "async NVMe",
            "dfly_state": "on",
            "dfly_speedup": 2.3,
        })
        self.assertTrue(healthy["ok"])
        self.assertIn("VRAM experts: 92% hit", healthy["summary"])
        self.assertIn("Engram: async NVMe", healthy["summary"])
        self.assertIn("KV: SWA ring 0.99 GiB Q8_0", healthy["summary"])
        self.assertIn("DFly2.1: ON (2.3x)", healthy["summary"])
        self.assertIn("Vision: CPU (0 VRAM)", healthy["summary"])

        pressured = hy4_flash.speed_health(
            cfg,
            {"expert_vram_hit_pct": 61, "dfly_state": "backoff"},
            free_vram_gib=11.6,
            total_vram_gib=16.0,
        )
        self.assertFalse(pressured["ok"])
        self.assertEqual(len(pressured["warnings"]), 1)
        self.assertIn("3.4 GiB VRAM used by other apps", pressured["warnings"][0])
        self.assertIn("DFly2.1: backoff", pressured["summary"])


class LegacyFallbackAndGuardrailsTests(unittest.TestCase):
    """Read-only legacy Hy4.0 .strata fallback & hidden NemoChonk GSQ-RCO guardrail."""

    def test_no_public_strata_sources_and_local_legacy_fallback_still_works(self):
        self.assertEqual(hy4_family.sources(env={}, shipped=hy4_family.SOURCES_FILE), [])
        self.assertTrue(hy4_family.LEGACY_STRATA)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            fake_name = "Hy4-Flash-SQ-64.strata"
            (folder / fake_name).write_bytes(b"12345678")
            with mock.patch.dict(hy4_family.FILES, {fake_name: (8, "0" * 64)}):
                self.assertIn(fake_name, hy4_family.local_files(folder))

    def test_nemochonk_gsqrco_preserved_from_base(self):
        nemo_src = json.loads((HERE / "data" / "nemochonk-sources.json").read_text(encoding="utf-8"))
        self.assertIs(nemo_src.get("gsqrco_released"), True)


class Report4BugsRegressionTests(unittest.TestCase):
    """Regressions for the 4 control/serve bugs caught in Strata-Hy4.1-flash-report.md."""

    def test_bug1_http_api_hy4_flash_default_sampling_never_falls_back_to_greedy(self):
        for arch in ("hy4-flash", "hy_v4_flash"):
            for thinking in (True, False):
                got = http_api.model_card_sampling(arch, thinking)
                self.assertEqual(got, {"temperature": 0.9, "top_p": 1.0, "top_k": -1}, (arch, thinking))
            self.assertFalse(http_api.mtp_greedy_default(arch, True, {}, {}, {}), arch)

    def test_bug2_cpu_workers_defaults_to_auto_never_hardcoded_32(self):
        env = hy4_flash.environment()
        self.assertEqual(env["STRATA_HY4_FLASH_CPU_WORKERS"], "0")
        self.assertNotEqual(env["STRATA_HY4_FLASH_CPU_WORKERS"], "32")

    def test_bug3_per_quant_pack_identity_model_name_and_header_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data_dir = root / "Strata-data"
            models_dir = root / "models" / "hy4-flash"
            models_dir.mkdir(parents=True)
            exe = root / "strata"
            exe.write_bytes(b"\0HY4_FLASH_EXPERT_HOST mode=\0")
            exe.chmod(0o755)

            seen_packs, seen_names, seen_fps = set(), set(), set()
            for build, payload in (
                ("IQ2_CH", b"GGUF-IQ2-CH-HEADER-BYTES-1111"),
                ("IQ2_AH", b"GGUF-IQ2-AH-HEADER-BYTES-222222"),
                ("Q4_K_M", b"GGUF-Q4-K-M-HEADER-BYTES-33333333"),
            ):
                s1 = models_dir / f"Hy4.1-flash-{build}-00001-of-00002.gguf"
                s2 = models_dir / f"Hy4.1-flash-{build}-00002-of-00002.gguf"
                s1.write_bytes(payload)
                s2.write_bytes(b"shared-shard2")
                s = S.LaunchSettings(family="hy4-flash", model=build, model_path=str(s1), data_dir=str(data_dir), engine_path=str(exe), expert_vram=8.0)
                pp = hy4_flash.pack_path(s)
                self.assertEqual(pp.name, f"hy4-flash-{build.lower()}")
                with mock.patch.object(hy4_flash, "missing_pack", return_value=[]):
                    cfg = hy4_flash.config(s, root)
                self.assertEqual(cfg["hy4_gguf_build"], build)
                self.assertEqual(cfg["model_name"], f"hy4-flash-{build.lower()}")
                seen_packs.add(str(pp))
                seen_names.add(cfg["model_name"])
                seen_fps.add(cfg["header_fingerprint"])
            self.assertEqual(len(seen_packs), 3)
            self.assertEqual(len(seen_names), 3)
            self.assertEqual(len(seen_fps), 3)

    def test_bug4_per_quant_dense_vram_reserve_and_explicit_draft_off(self):
        # IQ2_CH / IQ2_AH: 10.01 GiB BF16 on >= 20 GB GPUs, 4.80 GiB Q8_0 auto-compressed on < 20 GB GPUs
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_CH", vram_gib=24.0), 10.01, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_AH", vram_gib=32.0), 10.01, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_CH", vram_gib=12.0), 4.80, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_AH", vram_gib=16.0), 4.80, places=2)
        # Q4_K_M: 7.45 GiB quantized dense trunk
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("Q4_K_M", vram_gib=32.0), 7.45, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("Q4_K_M", vram_gib=16.0), 7.45, places=2)
        # trunk_reserve_gib reflects the per-quant dense reserve difference
        r_iq2_16 = hy4_flash.trunk_reserve_gib(131072, "int8", build="IQ2_CH", vram_gib=16.0)
        r_iq2_24 = hy4_flash.trunk_reserve_gib(131072, "int8", build="IQ2_CH", vram_gib=24.0)
        r_q4_24 = hy4_flash.trunk_reserve_gib(131072, "int8", build="Q4_K_M", vram_gib=24.0)
        self.assertAlmostEqual(r_iq2_24 - r_iq2_16, 10.01 - 4.80, places=2)
        self.assertAlmostEqual(r_iq2_24 - r_q4_24, 10.01 - 7.45, places=2)

        # hy4_kind: explicit --draft off when drafting is disabled on a drafter-capable engine
        have_dfly21 = {"arch": "hy4flash", "drafter": "dfly2.1", "images": "1"}
        self.assertEqual(hy4_kind.drafter_args({"drafting": "off"}, have_dfly21), ["--draft", "off"])
        self.assertEqual(hy4_kind.drafter_args({"drafting": "auto"}, have_dfly21), ["--draft", "dfly2.1"])
        self.assertEqual(hy4_kind.drafter_args({"drafting": "off"}, {"arch": "hy4flash", "drafter": "none"}), [])
        base_cfg = {"arch": "hy4flash", "drafting": "off", "args": ["--native", "m.strata", "--max-context", "131072"]}
        with mock.patch.object(hy4_kind, "probe", return_value=have_dfly21):
            out_args = hy4_kind.engine_args(base_cfg, "x", announce=False)
        self.assertIn("--draft", out_args)
        self.assertEqual(out_args[out_args.index("--draft") + 1], "off")


if __name__ == "__main__":
    unittest.main()
