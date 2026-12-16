"""0.2.33 parallel Control/Server fixes (KQP-TAKE: only with STRATA_KQP_PARALLEL set until the owner decides the defaults;
TestKqpParallelFixesOff checks that without it the 0.2.33 behaviour stays):
- preserve --batch-mtp in Qwen4 saved args when MTP is active;
- clamp parallel with per-chat MTP to what fits VRAM (avoid EngineDied at parallel 32/64 on 24/32 GB cards);
- Auto drafting keeps MTP / plain when parallel > 1.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from strata_control import drafting, qwen4_family, vram_fit


@mock.patch.dict(os.environ, {"STRATA_KQP_PARALLEL": "1"})
class TestKqp0233ParallelFixes(unittest.TestCase):
    def test_qwen4_preserves_batch_mtp_from_saved_args_and_user_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            mtp_dir = Path(tmp) / "mtp-rt-blk40"
            mtp_dir.mkdir()
            (mtp_dir / "experts.bin").write_bytes(b"ok")
            (mtp_dir / "dense.bin").write_bytes(b"ok")
            (mtp_dir / "index.txt").write_text("ok", encoding="utf-8")
            base_cfg = {
                "exe": "component:strata-q4-lite",
                "arch": "qwen4exp_q4_lite",
                "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s",
                "backend": "cuda",
                "drafting": "off",
                qwen4_family.MTP_CONFIG_KEY: str(mtp_dir),
                qwen4_family.MTP_MODE_KEY: "auto",
                qwen4_family.MTP_SPEC_CONFIG_KEY: 3,
                "parallel": 4,
                "args": ["--pack", tmp, "--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072", "--batch-mtp"],
            }
            with mock.patch("serve.qwen4_kind.probe", return_value=None), \
                 mock.patch("strata_control.qwen4_family.mtp_files_missing", return_value=False), \
                 mock.patch("serve.server.drafting_vram_mib", return_value=96 * 1024):
                got = server.engine_args(base_cfg, announce=False)
            self.assertIn("--mtp", got)
            self.assertIn("--batch-mtp", got)
            self.assertIn("--batch", got)

            # When MTP is explicitly off, --batch-mtp stays stripped.
            off_cfg = {**base_cfg, "mtp": False}
            with mock.patch("serve.qwen4_kind.probe", return_value=None), \
                 mock.patch("serve.server.drafting_vram_mib", return_value=96 * 1024):
                got_off = server.engine_args(off_cfg, announce=False)
            self.assertNotIn("--mtp", got_off)
            self.assertNotIn("--batch-mtp", got_off)

    def test_clamp_batch_mtp_parallel_on_24gb_and_32gb_cards(self):
        cfg = {
            "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s",
            "arch": "qwen4exp_q4_lite",
            "parallel": 64,
        }
        args_128k = ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072", "--batch-mtp"]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SLOT_KV_ELASTIC", None)
            os.environ.pop("STRATA_SHARED_KV_POOL", None)
            _, par24, note24 = vram_fit.fit_start(cfg, args_128k, 24 * 1024, "cuda")
            self.assertIsNotNone(par24)
            self.assertLessEqual(par24, 12)
            self.assertGreaterEqual(par24, 2)
            self.assertIn("use fewer chats", note24)

            _, par32, note32 = vram_fit.fit_start(cfg, args_128k, 32 * 1024, "cuda")
            self.assertIsNotNone(par32)
            self.assertLessEqual(par32, 16)
            self.assertGreaterEqual(par32, 8)
            self.assertIn("use fewer chats", note32)

            # At short context (5120), 64 slots fit on 24 GB without clamping.
            args_5k = ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "5120", "--batch-mtp"]
            _, par5k, _ = vram_fit.fit_start(cfg, args_5k, 24 * 1024, "cuda")
            self.assertIsNone(par5k)

            # Without --batch-mtp / STRATA_BATCH_MTP, parallel is not clamped here.
            args_plain = ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072"]
            _, par_plain, _ = vram_fit.fit_start(cfg, args_plain, 24 * 1024, "cuda")
            self.assertIsNone(par_plain)

    def test_auto_drafting_keeps_mtp_or_plain_when_parallel_gt_1(self):
        cfg = {
            "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s",
            "arch": "qwen4exp_q4_lite",
            "drafting": "auto",
            "parallel": 8,
            "args": ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--draft", "dflash2", "--draft-model", "qwen4-df2.pack"],
        }
        dec = drafting.apply(cfg, backend="cuda", archs=["sm_120"], vram_mib=96 * 1024, slots=8)
        self.assertIn(dec.drafter, ("mtp", "off"))
        self.assertNotEqual(dec.drafter, "dflash2")


class TestKqpParallelFixesOff(unittest.TestCase):
    """Without STRATA_KQP_PARALLEL the three changes above stay off: the 0.2.33 Control behaviour."""

    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("STRATA_KQP_PARALLEL", "STRATA_SLOT_KV_ELASTIC", "STRATA_SHARED_KV_POOL", "STRATA_BATCH_MTP"):
            os.environ.pop(name, None)

    def test_parallel_is_never_clamped(self):
        cfg = {"model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s", "arch": "qwen4exp_q4_lite", "parallel": 64}
        args = ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072", "--batch-mtp"]
        _, par, note = vram_fit.fit_start(cfg, args, 24 * 1024, "cuda")
        self.assertIsNone(par)
        self.assertNotIn("use fewer chats", note)
        self.assertFalse(vram_fit.kqp_parallel_requested())
        self.assertTrue(vram_fit.kqp_parallel_requested({"STRATA_KQP_PARALLEL": "1"}))
        self.assertFalse(vram_fit.kqp_parallel_requested({"STRATA_KQP_PARALLEL": "0"}))

    def test_auto_with_an_explicit_dflash2_pack_keeps_it_at_parallel_gt_1(self):
        cfg = {
            "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s",
            "arch": "qwen4exp_q4_lite",
            "drafting": "auto",
            "parallel": 8,
            "args": ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--draft", "dflash2", "--draft-model", "qwen4-df2.pack"],
        }
        self.assertEqual(drafting.q4_lite_draft_mode(cfg, slots=8), "dflash2")


if __name__ == "__main__":
    unittest.main()
