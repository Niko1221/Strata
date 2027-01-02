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
        self.assertEqual(hy4_gguf.ANGELSLIM_ORDER, ("IQ2_CH", "IQ2_AH", "Q4_K_M"))
        self.assertEqual(hy4_gguf.GSQ_RCO_ORDER, ("GSQ-RCO-IQ2_XXS", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-Q3_K_S"))
        self.assertEqual(hy4_gguf.ORDER, (*hy4_gguf.GSQ_RCO_ORDER, *hy4_gguf.ANGELSLIM_ORDER, *hy4_gguf.XYLOLABS_ORDER))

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

    def test_runs_here_asks_the_gpu_tool_once_not_at_every_look(self):
        with mock.patch.object(ec, "detect_backend", return_value=("hip", "rocminfo")) as probe, \
                mock.patch.object(ec, "saved_backend", return_value=None):
            for _ in range(50):
                self.assertTrue(hy4_gguf.runs_here())
            self.assertEqual(probe.call_count, 1)
            with mock.patch.dict("os.environ", {ec.ENV_BACKEND: "cuda"}):          # another word: asked again at once
                hy4_gguf.runs_here()
            self.assertEqual(probe.call_count, 2)
            with mock.patch.object(hy4_gguf, "PROBE_SECONDS", -1.0):                # an old answer: asked again
                hy4_gguf.runs_here()
            self.assertEqual(probe.call_count, 3)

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
        # X2: On 128 GB unified Macs, IQ2_AH stays 100% resident (~25.8 tok/s) whereas Q4_K_M streams (~8.1 tok/s);
        # Q4_K_M is recommended for unified memory starting at >= 160 GB (192 GB / 256 GB Macs).
        self.assertEqual(hy4_gguf.recommend(128, None, unified=True), "IQ2_AH")
        self.assertEqual(hy4_gguf.recommend(192, None, unified=True), "Q4_K_M")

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

    def test_bug2_env_wall_stripped_cpp_owns_defaults(self):
        # P0-1 single-source-of-truth: hy4_flash.py must NOT inject a stale CUDA perf env wall
        # (never hardcode CPU_WORKERS, PREFILL_CHUNK, PREFILL_SUPERCHUNK, PREFILL_PIPELINE,
        # CPU_MISS_MAX, PIN_EXPERT_MMAP, TOKEN_GRAPH, STRATA_MMQ_KQ, or STRATA_HY4_FLASH_KV="f16").
        self.assertEqual(hy4_flash.environment(), {})
        self.assertEqual(hy4_flash.serving_environment(False), {})
        self.assertEqual(hy4_flash.serving_environment(True), {})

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
        # M6 / A3 / I3: IQ2_CH / IQ2_AH compress to ~7.10 GiB on < 36 GiB GPUs (12/16/24/32 GB)
        # across CUDA, HIP, SYCL, and Metal, and stay 10.01 GiB BF16 on >= 36 GiB GPUs (48/96 GB).
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_CH", vram_gib=48.0), 10.01, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_AH", vram_gib=96.0), 10.01, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_CH", vram_gib=24.0), 7.10, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_AH", vram_gib=32.0), 7.10, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_CH", vram_gib=12.0), 7.10, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_AH", vram_gib=16.0), 7.10, places=2)
        # Q4_K_M: 7.45 GiB quantized dense trunk
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("Q4_K_M", vram_gib=32.0), 7.45, places=2)
        self.assertAlmostEqual(hy4_flash.dense_trunk_gib("Q4_K_M", vram_gib=16.0), 7.45, places=2)
        # trunk_reserve_gib reflects the per-quant dense reserve difference
        r_iq2_24 = hy4_flash.trunk_reserve_gib(131072, "int8", build="IQ2_CH", vram_gib=24.0)
        r_iq2_48 = hy4_flash.trunk_reserve_gib(131072, "int8", build="IQ2_CH", vram_gib=48.0)
        r_q4_48 = hy4_flash.trunk_reserve_gib(131072, "int8", build="Q4_K_M", vram_gib=48.0)
        self.assertAlmostEqual(r_iq2_48 - r_iq2_24, 10.01 - 7.10, places=2)
        self.assertAlmostEqual(r_iq2_48 - r_q4_48, 10.01 - 7.45, places=2)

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


class Plan2P0AndQuickWinsTests(unittest.TestCase):
    """Plan-2 P0 bugfixes & quick-win speedups: G1, B4 Part 2, B5, O4+U17, B6, D1+C3+B1+E1, N1."""

    def test_g1_server_allows_parallel_vision_multigpu_and_auto_conversation_cache(self):
        from serve import server
        from strata_control import conversation_cache_size
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "strata"
            exe.write_bytes(b"\0--conversation-cache-mib\0--conversation-cache-min-tokens\0")
            exe.chmod(0o755)
            cfg = {
                "arch": "hy4-flash",
                "exe": str(exe),
                "parallel": 2,
                "vision": {"gpu": False},
                "gpu": [0, 1],
                "args": ["--native", "model.gguf", "--pack", "pack", "--context", "131072", "--serve"],
            }
            with mock.patch.object(conversation_cache_size, "host_ram_mib", return_value=(65536.0, 40960.0)):
                out = server.engine_args(cfg, str(exe), announce=False)
            self.assertIn("--parallel", out)
            self.assertEqual(out[out.index("--parallel") + 1], "2")
            self.assertIn("--conversation-cache-mib", out)
            mib = int(out[out.index("--conversation-cache-mib") + 1])
            self.assertGreater(mib, 0)
            self.assertIn("--conversation-cache-min-tokens", out)

            # Below 2.5 GiB free RAM floor -> conversation parking stays OFF (no --conversation-cache-mib added)
            with mock.patch.object(conversation_cache_size, "host_ram_mib", return_value=(16384.0, 2048.0)):
                out_low = server.engine_args(cfg, str(exe), announce=False)
            self.assertNotIn("--conversation-cache-mib", out_low)

    def test_b4_part2_preserved_thinking_and_tools_in_frontend(self):
        # preserve_kwargs recognizes all three spellings and emits preserved_thinking alongside the others
        for key in ("preserved_thinking", "preserve_thinking", "preserve_reasoning"):
            got_false = frontend.preserve_kwargs({key: False})
            self.assertEqual(got_false, {"preserve_thinking": False, "preserve_reasoning": False, "preserved_thinking": False})
            got_true = frontend.preserve_kwargs({key: True})
            self.assertEqual(got_true, {"preserve_thinking": True, "preserve_reasoning": True, "preserved_thinking": True})

        tpl_path = HERE / "serve" / "fixtures" / "hy4_flash" / "chat_template.jinja"
        ct = frontend.ChatTemplate(tpl_path)
        self.assertTrue(ct._is_hy4)
        msgs = [
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "ans 1", "reasoning_content": "PRIOR_SECRET_THOUGHT"},
            {"role": "user", "content": "turn 2"},
        ]
        tools = [{"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {}}}]

        # With tools and default effort=high -> tools passed to hy4_dialect.template_kwargs -> preserved_thinking=True
        rendered_with_tools = ct.render(msgs, tools=tools)
        self.assertIn("PRIOR_SECRET_THOUGHT", rendered_with_tools)

        # Without tools -> preserved_thinking=False -> prior reasoning dropped
        rendered_no_tools = ct.render(msgs, tools=None)
        self.assertNotIn("PRIOR_SECRET_THOUGHT", rendered_no_tools)

        # Explicit chat_template_kwargs preserved_thinking=False overrides tool default
        _, parsed_tools, parsed_kw = frontend.openai_to_messages({
            "messages": msgs,
            "tools": [{"type": "function", "function": tools[0]}],
            "chat_template_kwargs": {"preserved_thinking": False},
        })
        self.assertIs(parsed_kw.get("preserved_thinking"), False)
        rendered_disabled = ct.render(msgs, tools=parsed_tools, **parsed_kw)
        self.assertNotIn("PRIOR_SECRET_THOUGHT", rendered_disabled)

        # Explicit preserve_thinking=True without tools reaches Hy4.1's preserved_thinking variable
        _, _, parsed_kw_on = frontend.openai_to_messages({
            "messages": msgs,
            "chat_template_kwargs": {"preserve_thinking": True},
        })
        self.assertIs(parsed_kw_on.get("preserved_thinking"), True)
        rendered_forced = ct.render(msgs, tools=None, **parsed_kw_on)
        self.assertIn("PRIOR_SECRET_THOUGHT", rendered_forced)

    def test_b5_refuses_negative_expert_pool_on_8_to_10_gb_cards_with_fit_guidance(self):
        # 8 GB GPU running Q4_K_M (7.45 GiB dense) cannot fit even at 8K: refuses cleanly and names IQ2_CH
        c8 = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
            {"index": 0, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 4060", "vram_gb": 8, "usable": True}])
        s8 = S.LaunchSettings(family="hy4-flash", model="Q4_K_M", model_path="Hy4.1-flash-Q4_K_M-00001-of-00002.gguf", kv="int8")
        with mock.patch.object(hy4_flash, "available_vram_gib", return_value=7.38), \
             mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)):
            with self.assertRaises(ValueError) as ctx8:
                hy4_flash.defaults(s8, c8)
        self.assertIn("IQ2_CH", str(ctx8.exception))
        self.assertIn("--expert-vram 0", str(ctx8.exception))

        # 10 GB GPU running Q4_K_M at 128K fp16 refuses cleanly and names a smaller fitting context
        c10 = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
            {"index": 0, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 3080", "vram_gb": 10, "usable": True}])
        s10 = S.LaunchSettings(family="hy4-flash", model="Q4_K_M", model_path="Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
                               context=131072, kv="fp16")
        with mock.patch.object(hy4_flash, "available_vram_gib", return_value=9.38), \
             mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)):
            with self.assertRaises(ValueError) as ctx10:
                hy4_flash.defaults(s10, c10)
        self.assertIn("--context 65536", str(ctx10.exception))

        # Explicit --expert-vram 0 override still allowed
        s8_force = S.LaunchSettings(family="hy4-flash", model="Q4_K_M", model_path="Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
                                    kv="int8", expert_vram=0)
        with mock.patch.object(hy4_flash, "available_vram_gib", return_value=7.38), \
             mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)):
            hy4_flash.defaults(s8_force, c8)
        self.assertEqual(s8_force.expert_vram, 0)

    def test_o4_u17_spark_build_enables_hy4_flash(self):
        spark_sh = (HERE.parent / "engine" / "spark" / "build_engine.sh").read_text(encoding="utf-8")
        self.assertIn("-DSTRATA_BUILD_HY4_FLASH=ON", spark_sh)
        self.assertFalse(hy4_flash.cuda12_without_gguf())

    def test_b6_check_isa_guard_covers_hy4_cpu_libraries(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("check_isa_guard", HERE.parent / "tools" / "check_isa_guard.py")
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)

        for obj in ("own_rows_vnni.cpp", "hy4_cpu_k512.cpp", "hy4_cpu_experts.cpp"):
            self.assertIn(obj, guard.WIDE_OBJECTS)
            self.assertIn(obj, guard.INIT_FREE_OBJECTS)
        for obj in ("own_rows_avx2.cpp", "hy4s_cpuexp.cpp"):
            self.assertNotIn(obj, guard.WIDE_OBJECTS)
            self.assertIn(obj, guard.INIT_FREE_OBJECTS)
        for fn in ("vnni_kernels", "store_block", "store_block_hi", "rows_gemm", "rows_gemm_gguf"):
            self.assertIn(fn, guard.WIDE_PUBLIC)

        # Allowed behind CPUID dispatch
        self.assertIsNone(guard.judge("strata::hy4_flash::cpu::own_rows::vnni_kernels()", "own_rows_vnni.cpp.o", "", False, False, True))
        self.assertIsNone(guard.judge("strata::hy4_flash::cpu::own_rows::(anonymous namespace)::q4k_rows()", "own_rows_vnni.cpp.o", "", False, False, True))
        self.assertIsNone(guard.judge("hy4::k512::rows_gemm_gguf()", "hy4_cpu_k512.cpp.o", "", False, False, True))
        self.assertIsNone(guard.judge("hy4::(anonymous namespace)::k2_vnni::rows_gemm()", "hy4_cpu_experts.cpp.o", "", False, False, True))

        # Accidental AVX-512 / VNNI leakage MUST be rejected
        self.assertIsNotNone(guard.judge("strata::hy4_flash::cpu::own_rows::avx2_kernels()", "own_rows_avx2.cpp.o", "", False, False, True))
        self.assertIsNotNone(guard.judge("hy4s::cx_rows_q8()", "hy4s_cpuexp.cpp.o", "", False, False, True))
        self.assertIsNotNone(guard.judge("leaked_public_fn()", "hy4_cpu_k512.cpp.o", "", False, False, True))
        self.assertIsNotNone(guard.judge("hy4::k512::rows_gemm_gguf()", "hy4_cpu_k512.cpp.o", "", False, True, True))

    def test_c3_d1_e1_b1_quick_win_defaults(self):
        # B1: cost-aware MTP gate turns OFF on tight cards where MTP starves the expert pool, ON on 24G@32K / 32G+
        self.assertFalse(hy4_flash.mtp_worth_enabling(8.7, 3.8, build="IQ2_CH"))
        self.assertFalse(hy4_flash.mtp_worth_enabling(9.75, 3.44, build="IQ2_CH"))
        self.assertFalse(hy4_flash.mtp_worth_enabling(10.1, 3.89, build="Q4_K_M"))
        self.assertTrue(hy4_flash.mtp_worth_enabling(13.26, 8.83, build="Q4_K_M"))
        self.assertTrue(hy4_flash.mtp_worth_enabling(15.6, 10.5, build="Q4_K_M"))
        self.assertTrue(hy4_flash.mtp_worth_enabling(31.6, 26.5, build="Q4_K_M"))

        # F4 + C3: prompt loan defaults OFF (matching CUDA forward.cu:559 STRATA_HY4_FLASH_PREFILL_BORROW=0)
        # and activates on ordinary 16/24/32 GB discrete NVIDIA cards ONLY when explicitly opted in.
        for name, gb, avail, mtp, want_chunk in (
            ("NVIDIA GeForce RTX 4060 Ti", 16, 15.4, "off", 1024),
            ("NVIDIA GeForce RTX 3090", 24, 23.4, "off", 2048),
            ("NVIDIA GeForce RTX 5090", 32, 31.4, "on", 2048),
        ):
            card = {"index": 0, "vendor": "nvidia", "name": name, "vram_gb": gb, "usable": True}
            s_def = S.LaunchSettings(family="hy4-flash", mtp=mtp, gpus=[0], expert_vram=10.0)
            self.assertIsNone(hy4_flash.prefill_loan_profile(s_def, card, avail), name)
            s = S.LaunchSettings(family="hy4-flash", mtp=mtp, gpus=[0], expert_vram=10.0,
                                 extra={"STRATA_HY4_FLASH_PREFILL_BORROW": "1"})
            prof = hy4_flash.prefill_loan_profile(s, card, avail)
            self.assertIsNotNone(prof, name)
            self.assertEqual(prof[0], want_chunk, name)
            # Disabled on split/exclusive GPU storage (--resident-experts) and UMA
            s_res = S.LaunchSettings(family="hy4-flash", mtp=mtp, gpus=[0], expert_vram=10.0, resident_experts=True,
                                     extra={"STRATA_HY4_FLASH_PREFILL_BORROW": "1"})
            self.assertIsNone(hy4_flash.prefill_loan_profile(s_res, card, avail))
            self.assertIsNone(hy4_flash.prefill_loan_profile(s, {**card, "uma": True}, avail))

        # D1 + E1 + P0-1: zero CUDA env wall injected; explicit --set env overrides preserved;
        # DFly2.1 emits --draft-window confidence (overridable) and --kv CLI intent only.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m1 = root / "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"
            m2 = root / "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf"
            dfly = root / hy4_gguf.DFLY_FILE
            exe = root / "strata"
            m1.write_bytes(gguf_fixture(architecture="hy_v4_flash", expert_type=12))
            m2.write_bytes(b"s2")
            dfly.write_bytes(gguf_fixture(architecture="hy_v4_next_dfly", expert_type=8))
            exe.write_bytes(
                b"\0HY4_FLASH_EXPERT_HOST mode=\0--draft dfly requires F16 or Q8_0 KV\0"
                b"HY4_FLASH_KV_Q8 enabled\0HY4_FLASH_WINDOW_SUPPLY initialized\0"
                b"HY4_FLASH_WINDOW_CPU enabled\0prefill borrow: verify window drain failed\0"
            )
            exe.chmod(0o755)
            c24 = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
                {"index": 0, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 3090", "vram_gb": 24, "usable": True}])
            s = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), engine_path=str(exe))
            with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                 mock.patch.object(hy4_flash, "available_vram_gib", return_value=23.4), \
                 mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                 mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
                hy4_flash.defaults(s, c24)
                cfg = hy4_flash.config(s, root)
                hy4_flash.apply_runtime_defaults(cfg, s, c24)
            self.assertEqual(cfg["env"], {})
            for forbidden in (
                "STRATA_MMQ_KQ", "STRATA_HY4_FLASH_PREFILL_PIPELINE", "STRATA_HY4_FLASH_CPU_MISS_MAX",
                "STRATA_HY4_FLASH_PIN_EXPERT_MMAP", "STRATA_HY4_FLASH_PREFILL_CHUNK",
                "STRATA_HY4_FLASH_PREFILL_SUPERCHUNK", "STRATA_HY4_FLASH_KV",
                "STRATA_HY4_FLASH_TOKEN_GRAPH", "STRATA_HY4_FLASH_CPU_WORKERS",
                "STRATA_HY4_FLASH_WINDOW_COMPACT_ROWS", "STRATA_HY4_FLASH_WINDOW_SKIP_EMPTY",
                "HY4_FLASH_DIRECT_CONTEXT", "HY4_KV_Q8",
            ):
                self.assertNotIn(forbidden, cfg["env"])
            self.assertIn("--kv", cfg["args"])
            self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")
            self.assertIn("--draft-window", cfg["args"])
            self.assertEqual(cfg["args"][cfg["args"].index("--draft-window") + 1], "confidence")

            # HIP & SYCL configs get zero leaked CUDA env vars
            for vendor, backend, marker, want_kv in (
                ("amd", "hip", b"\0backend=hip\0HY4_KV_Q8\0", "q8"),
                ("intel", "sycl", b"\0strata-hy4-sycl\0kv=fp16,q8_0\0", "q8_0"),
            ):
                bexe = root / f"strata-hy4-{backend}"
                bexe.write_bytes(b"\0HY4_FLASH_EXPERT_HOST mode=\0--draft dfly requires F16 or Q8_0 KV\0" + marker)
                bexe.chmod(0o755)
                cb = Computer(ram_gb=64, engine_vendor=vendor, gpus=[
                    {"index": 0, "vendor": vendor, "name": f"Test {backend}", "vram_gb": 16, "usable": True}])
                sb = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), engine_path=str(bexe))
                with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                     mock.patch.object(hy4_flash, "available_vram_gib", return_value=15.4), \
                     mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                     mock.patch.object(ec, "detect_backend", return_value=(backend, "test")):
                    hy4_flash.defaults(sb, cb)
                    bcfg = hy4_flash.config(sb, root)
                    hy4_flash.apply_runtime_defaults(bcfg, sb, cb)
                self.assertEqual(bcfg["backend"], backend)
                if backend == "hip":
                    self.assertEqual(bcfg["env"], {"HY4_KV_Q8": "1"}, backend)
                else:
                    self.assertEqual(bcfg["env"], {}, backend)
                self.assertEqual(bcfg["args"][bcfg["args"].index("--kv") + 1], want_kv)

            # Explicit --set --draft-window=fixed and explicit user env overrides work cleanly
            s_fixed = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), engine_path=str(exe),
                                       extra={"--draft-window": "fixed", "STRATA_HY4_FLASH_PREFILL_CHUNK": "2048"})
            with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                 mock.patch.object(hy4_flash, "available_vram_gib", return_value=23.4), \
                 mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                 mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
                hy4_flash.defaults(s_fixed, c24)
                cfg_fixed = hy4_flash.config(s_fixed, root)
                hy4_flash.apply_runtime_defaults(cfg_fixed, s_fixed, c24)
            self.assertEqual(cfg_fixed["args"][cfg_fixed["args"].index("--draft-window") + 1], "fixed")
            self.assertEqual(cfg_fixed["env"], {"STRATA_HY4_FLASH_PREFILL_CHUNK": "2048"})

    def test_real_control_to_engine_smoke_zero_mocks(self):
        """Real non-mocked Control -> Engine smoke test (Rule 2.4).

        Builds an exact `hy4_flash.config()` (`args` + `env`) and boots the real compiled `strata-hy4`
        binary when available (set `STRATA_HY4_SMOKE_BIN` or present in engine build dirs), proving
        that every emitted flag & env var is accepted by C++ with zero `rc=2` config/env crashes
        (such as invalid `CPU_WORKERS` or unknown flags).
        """
        import subprocess
        env_bin = os.environ.get("STRATA_HY4_SMOKE_BIN")
        candidates = [Path(env_bin)] if env_bin else [
            HERE.parent / "engine" / "build" / name
            for name in ("strata-hy4.exe", "strata-hy4")
        ] + [
            HERE.parent / "engine" / "build" / "Release" / name
            for name in ("strata-hy4.exe", "strata-hy4")
        ]
        real_exe = next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
        if real_exe is None:
            self.skipTest("No compiled strata-hy4 binary found (set STRATA_HY4_SMOKE_BIN to run live smoke)")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m1 = root / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"
            m1.write_bytes(gguf_fixture(architecture="hy_v4_flash", expert_type=16))
            pack = root / "pack"
            for name in hy4_flash.PACK_FILES:
                p = pack / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("fixture", encoding="utf-8")
            c = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
                {"index": 0, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 5070", "vram_gb": 12, "usable": True}])
            s = S.LaunchSettings(family="hy4-flash", model="GSQ-RCO-IQ2_XXS", model_path=str(m1),
                                 pack_path=str(pack), engine_path=str(real_exe), context=8192, expert_vram=4.0)
            hy4_flash.defaults(s, c, HERE)
            cfg = hy4_flash.config(s, HERE)
            hy4_flash.apply_runtime_defaults(cfg, s, c)
            self.assertEqual(cfg["env"], {})
            run_env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_HY4_", "HY4_FLASH_", "STRATA_MMQ_"))}
            run_env.update(cfg["env"])
            # Boot the real compiled binary with the exact args + env produced by hy4_flash.config().
            # Because m1 is a minimal synthetic GGUF fixture (not a 44 GB model), the engine must parse ALL
            # CLI flags and env vars cleanly and fail only on fixture geometry/weights — NEVER on unknown
            # flags, invalid --kv, or invalid CPU_WORKERS/env parsing!
            proc = subprocess.run(
                [cfg["exe"], *cfg["args"], "--serve"],
                env=run_env, input="QUIT\n", text=True, capture_output=True, timeout=30,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            for bad in ("unknown flag", "unknown option", "invalid hy4-flash CPU expert", "is not q8_0", "CPU_WORKERS"):
                self.assertNotIn(bad.lower(), combined.lower(), f"Control->Engine mismatch: {combined}")
            # Also verify --help / --build-info or clean invocation without segfault (rc >= 0)
            self.assertGreaterEqual(proc.returncode, 0, f"Engine crashed with signal {proc.returncode}: {combined}")

    def test_n1_metal_experts_header_uses_dynamic_hw_memsize_cap(self):
        hdr = (HERE.parent / "engine" / "metal" / "src" / "hy4flash_gguf" / "experts.h").read_text(encoding="utf-8")
        self.assertIn("hw.memsize", hdr)
        self.assertIn("dynamic_arena_cap_gb", hdr)
        self.assertNotIn("constexpr double kArenaObservedGB = 28.0;", hdr)


if __name__ == "__main__":
    unittest.main()
