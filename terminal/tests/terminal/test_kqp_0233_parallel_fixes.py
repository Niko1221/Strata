"""Parallel Control/Server fixes of the kquants-parallel branch, as the owner decided them on 2026-12-16:
- Drafting Auto with a DFlash2 pack keeps MTP / plain when parallel > 1 (the default);
- per-chat MTP (--batch-mtp) that does not fit the requests is dropped; "parallel" is never lowered (the 11-02 rule);
- --batch-mtp kept in a Qwen4 start's arguments: only with STRATA_KQP_PARALLEL until the owner decides (0.2.33 otherwise).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from strata_control import drafting, qwen4_family, vram_fit


def _qwen4_cfg(tmp: str) -> dict:
    mtp_dir = Path(tmp) / "mtp-rt-blk40"
    mtp_dir.mkdir()
    (mtp_dir / "experts.bin").write_bytes(b"ok")
    (mtp_dir / "dense.bin").write_bytes(b"ok")
    (mtp_dir / "index.txt").write_text("ok", encoding="utf-8")
    return {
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


class _CleanEnv(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("STRATA_KQP_PARALLEL", "STRATA_SLOT_KV_ELASTIC", "STRATA_SHARED_KV_POOL", "STRATA_BATCH_MTP"):
            os.environ.pop(name, None)


class TestQwen4KeepsBatchMtp(_CleanEnv):
    def test_kept_with_the_kqp_switch(self):
        os.environ["STRATA_KQP_PARALLEL"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            base_cfg = _qwen4_cfg(tmp)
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

    def test_without_the_switch_the_0233_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_cfg = _qwen4_cfg(tmp)
            with mock.patch("serve.qwen4_kind.probe", return_value=None), \
                 mock.patch("strata_control.qwen4_family.mtp_files_missing", return_value=False), \
                 mock.patch("serve.server.drafting_vram_mib", return_value=96 * 1024):
                got = server.engine_args(base_cfg, announce=False)
            self.assertIn("--mtp", got)
            self.assertNotIn("--batch-mtp", got)
        self.assertFalse(vram_fit.kqp_parallel_requested())
        self.assertTrue(vram_fit.kqp_parallel_requested({"STRATA_KQP_PARALLEL": "1"}))
        self.assertFalse(vram_fit.kqp_parallel_requested({"STRATA_KQP_PARALLEL": "0"}))


class TestBatchMtpNeverFewerRequests(_CleanEnv):
    CFG = {"model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s", "arch": "qwen4exp_q4_lite", "parallel": 64}
    ARGS_128K = ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "131072", "--batch-mtp"]

    def test_per_chat_mtp_is_dropped_and_parallel_kept_on_24_and_32_gb(self):
        for gb in (24, 32):
            args, par, note = vram_fit.fit_start(dict(self.CFG), list(self.ARGS_128K), gb * 1024, "cuda")
            self.assertIsNone(par, gb)
            self.assertNotIn("--batch-mtp", args, gb)
            self.assertIn("without per-chat MTP", note, gb)
            self.assertIn("(asked 64)", note, gb)
            self.assertNotIn("clamping", note, gb)

    def test_per_chat_mtp_kept_where_it_fits(self):
        args_5k = ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "5120", "--batch-mtp"]
        args, par, note = vram_fit.fit_start(dict(self.CFG), list(args_5k), 24 * 1024, "cuda")
        self.assertIsNone(par)
        self.assertIn("--batch-mtp", args)
        self.assertNotIn("per-chat MTP", note)

    def test_without_per_chat_mtp_nothing_changes(self):
        args_plain = [a for a in self.ARGS_128K if a != "--batch-mtp"]
        _, par, note = vram_fit.fit_start(dict(self.CFG), list(args_plain), 24 * 1024, "cuda")
        self.assertIsNone(par)
        self.assertNotIn("per-chat MTP", note)

    def test_environment_setting_is_left_to_the_person(self):
        os.environ["STRATA_BATCH_MTP"] = "1"
        args_plain = [a for a in self.ARGS_128K if a != "--batch-mtp"]
        args, par, note = vram_fit.fit_start(dict(self.CFG), list(args_plain), 24 * 1024, "cuda")
        self.assertIsNone(par)
        self.assertEqual(args, args_plain)
        self.assertIn("unset it", note)


class TestAutoKeepsMtpOrPlainWhenParallel(_CleanEnv):
    def test_auto_drafting_keeps_mtp_or_plain_when_parallel_gt_1(self):
        cfg = {
            "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s",
            "arch": "qwen4exp_q4_lite",
            "drafting": "auto",
            "parallel": 8,
            "args": ["--native", "trunk40-GSQ-RCO-Q4_K_S.gguf", "--draft", "dflash2", "--draft-model", "qwen4-df2.pack"],
        }
        for par in (2, 8):
            dec = drafting.apply({**cfg, "parallel": par}, backend="cuda", archs=["sm_120"], vram_mib=96 * 1024, slots=par)
            self.assertIn(dec.drafter, ("mtp", "off"), par)
        one = drafting.apply({**cfg, "parallel": 1}, backend="cuda", archs=["sm_120"], vram_mib=96 * 1024, slots=1)
        self.assertEqual(one.drafter, "dflash2")


if __name__ == "__main__":
    unittest.main()
