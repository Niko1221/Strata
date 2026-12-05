"""Unit tests for tools/mtp_qwen4_rt.py Strix Halo MALL helpers."""
from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import mtp_qwen4_rt as m


class TestMtpQwen4Rt(unittest.TestCase):
    def test_iq4_nl_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 0.5, size=(64, 32)).astype(np.float32)
        raw = m.iq4_nl(x)
        self.assertEqual(len(raw), 64 * 18)
        deq = m.gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8), m.Q.IQ4_NL).astype(np.float32).reshape(64, 32)
        rel_err = float(np.linalg.norm(x - deq) / np.linalg.norm(x))
        self.assertLess(rel_err, 0.14)

    def test_iq4_nl_zeros(self) -> None:
        x = np.zeros(64, dtype=np.float32)
        raw = m.iq4_nl(x)
        self.assertEqual(len(raw), 2 * 18)
        deq = m.gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8), m.Q.IQ4_NL).astype(np.float32)
        self.assertTrue(np.all(deq == 0.0))

    def test_build_draft_vocab_masks_nul_188(self) -> None:
        dv = m.build_draft_vocab(1024, 512)
        self.assertEqual(dv.dtype, np.dtype("<i4"))
        self.assertEqual(len(dv), 512)
        self.assertNotIn(188, dv.tolist())
        self.assertEqual(len(set(dv.tolist())), 512)

    def test_build_draft_vocab_from_freq_bin_masks_nul_188(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "freq.bin"
            np.asarray([188, 10, 20, 188, 30, 10], dtype="<i4").tofile(fp)
            dv = m.build_draft_vocab(256, 5, fp)
            self.assertEqual(dv[:3].tolist(), [10, 20, 30])
            self.assertEqual(len(dv), 5)
            self.assertNotIn(188, dv.tolist())

    def test_resolve_mall_options_default_unchanged(self) -> None:
        ns = argparse.Namespace(strip_unused_embd=False, experts=None, draft_vocab_k=0, halo_mall=False)
        out = m.resolve_mall_options(ns)
        self.assertFalse(out.strip_unused_embd)
        self.assertEqual(out.experts, "q8_0")
        self.assertEqual(out.draft_vocab_k, 0)

    def test_resolve_mall_options_preset(self) -> None:
        ns = argparse.Namespace(strip_unused_embd=False, experts=None, draft_vocab_k=0, halo_mall=True)
        out = m.resolve_mall_options(ns)
        self.assertTrue(out.strip_unused_embd)
        self.assertEqual(out.experts, "iq4_nl")
        self.assertEqual(out.draft_vocab_k, 32768)


if __name__ == "__main__":
    unittest.main()
