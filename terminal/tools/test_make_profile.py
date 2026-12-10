"""Tests for tools/make_profile.py, without a model: synthetic profiles and routing traces.

    python -m unittest tools.test_make_profile
"""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_profile as MP  # noqa: E402

NE = 4   # a tiny "experts per layer"; the layer count is fixed at MP.N_LAYER


def write_trace(path, records):
    """One record per (layer, [expert ids]); the reader skips k weights after the k ids."""
    with open(path, "wb") as f:
        for layer, experts in records:
            f.write(struct.pack("<ii", layer, len(experts)))
            f.write(struct.pack("<%di" % len(experts), *experts))
            f.write(struct.pack("<%df" % len(experts), *([1.0] * len(experts))))


def full_base():
    """Every pair, in an order that differs from rank_profile's fill (e-major then layer)."""
    return [(layer, e) for layer in range(MP.N_LAYER) for e in range(NE)]


class RankProfile(unittest.TestCase):
    def test_a_complete_base_hides_the_trace(self):
        # the shipped profile's situation: it already ranks every pair, so the trace cannot move anything
        base = full_base()
        freq = defaultdict(int, {(5, 1): 10, (6, 2): 7})
        ranked, counts = MP.rank_profile(base, freq, NE)
        self.assertEqual(ranked, base)
        self.assertEqual(counts["trace"], 0)
        self.assertEqual(counts["base"], MP.N_LAYER * NE)

    def test_reorder_puts_the_traces_first(self):
        base = full_base()
        freq = defaultdict(int, {(5, 1): 10, (6, 2): 7})
        ranked, counts = MP.rank_profile(base, freq, NE, reorder=True)
        self.assertEqual(ranked[:2], [(5, 1), (6, 2)])
        self.assertEqual(set(ranked), set(base))                 # still every pair, once
        self.assertEqual(len(ranked), len(base))
        self.assertEqual(counts["trace"], 2)
        self.assertEqual(counts["base"], MP.N_LAYER * NE - 2)    # the base fills the rest, minus the two

    def test_frequency_and_tie_break_order_the_trace(self):
        freq = defaultdict(int, {(1, 0): 1, (2, 0): 3, (3, 0): 3})
        ranked, _ = MP.rank_profile([], freq, NE, no_base=True)  # (2,0)/(3,0) tie -> the smaller pair first
        self.assertEqual(ranked[:3], [(2, 0), (3, 0), (1, 0)])

    def test_default_appends_only(self):
        base = [(0, 0), (0, 1)]
        freq = defaultdict(int, {(0, 0): 5, (1, 3): 9})
        ranked, _ = MP.rank_profile(base, freq, NE)
        self.assertEqual(ranked[:3], [(0, 0), (0, 1), (1, 3)])   # base first; (0,0) already there, not moved

    def test_no_base_uses_the_traces_then_the_fill(self):
        base = [(0, 0), (0, 1)]
        freq = defaultdict(int, {(1, 3): 9, (0, 0): 5})
        ranked, counts = MP.rank_profile(base, freq, NE, no_base=True)
        self.assertEqual(ranked[:2], [(1, 3), (0, 0)])
        self.assertEqual(counts["base"], 0)
        self.assertEqual(len(ranked), MP.N_LAYER * NE)

    def test_reorder_without_traces_is_the_default(self):
        base = full_base()
        self.assertEqual(MP.rank_profile(base, defaultdict(int), NE, reorder=True)[0], base)


class Main(unittest.TestCase):
    def run_main(self, argv):
        old, sys.argv = sys.argv, ["make_profile.py"] + argv
        try:
            MP.main()
        finally:
            sys.argv = old

    def test_end_to_end_reorder_over_a_complete_base(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base.bin"
            out = Path(d) / "out.bin"
            trace = Path(d) / "t.bin"
            MP.write_profile(str(base), full_base(), NE)
            write_trace(str(trace), [(5, [1]), (6, [2]), (6, [2]), (6, [2])])
            self.run_main([str(trace), "--base", str(base), "--reorder", "--n-expert", str(NE), "--out", str(out)])
            ranked = MP.read_profile(str(out), NE)
            self.assertEqual(ranked[:2], [(6, 2), (5, 1)])       # most frequent first
            self.assertEqual(set(ranked), set(full_base()))
            # and without --reorder it is the base's order, untouched
            self.run_main([str(trace), "--base", str(base), "--n-expert", str(NE), "--out", str(out)])
            self.assertEqual(MP.read_profile(str(out), NE), full_base())


class KnapsackAndAudit(unittest.TestCase):
    def test_knapsack_density_beats_raw_frequency_on_heterogeneous_layers(self):
        old_nl = MP.N_LAYER
        try:
            MP.N_LAYER = 3
            freq = defaultdict(int, {(0, 0): 100, (1, 2): 90, (2, 1): 80})
            lbytes = [2_000_000, 1_000_000, 1_000_000]
            ranked, _ = MP.rank_profile([], freq, NE, no_base=True, layer_bytes=lbytes)
            # Densities: (1,2)=90/MB > (2,1)=80/MB > (0,0)=50/MB
            self.assertEqual(ranked[:3], [(1, 2), (2, 1), (0, 0)])
            raw, _ = MP.rank_profile([], freq, NE, no_base=True)
            self.assertEqual(raw[:3], [(0, 0), (1, 2), (2, 1)])
        finally:
            MP.N_LAYER = old_nl

    def test_is_identity_profile_detects_uncalibrated_table(self):
        ident = [(l, e) for l in range(3) for e in range(NE)]
        self.assertTrue(MP.is_identity_profile(ident, 3, NE))
        swapped = list(ident)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        self.assertFalse(MP.is_identity_profile(swapped, 3, NE))



    def test_interleaved_neutral_and_gguf_and_cli_validation(self):
        interleaved = [(l, e) for e in range(4) for l in range(3)]
        self.assertEqual(MP.identity_profile_kind(interleaved, n_layer=3, n_expert=4), "interleaved")
        self.assertTrue(MP.is_identity_profile(interleaved, n_layer=3, n_expert=4))

        import numpy as np
        from gguf_writer import GGUFWriter
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            gp = dp / "sample.gguf"
            w = GGUFWriter()
            w.add("qwen.block_count", 2)
            w.add("qwen.expert_count", 4)
            # Layer 0: F32 (4 B/elem), Layer 1: Q2_0 (smaller), Layer 2: auxiliary MTP block ignored
            arr3d = np.zeros((4, 32, 32), dtype=np.float32)
            arr2d = np.zeros((32 * 4, 32), dtype=np.float32)
            w.add_f32("blk.0.ffn_gate_exps.weight", arr3d)
            w.add_q2_0("blk.1.ffn_gate_exps.weight", arr2d, [32, 32, 4])
            w.add_f32("blk.2.ffn_gate_exps.weight", arr3d)
            w.write(gp)
            lbytes, nl, ne = MP.read_gguf_layer_bytes([str(dp)])
            self.assertEqual((nl, ne), (2, 4))
            self.assertGreater(lbytes[0], lbytes[1])
            self.assertGreater(lbytes[1], 0)

            trunc = dp / "trunc.bin"
            trunc.write_bytes(MP.MAGIC + struct.pack("<5I", MP.VERSION, 2, 4, 8, 8) + b"\x00" * 4)
            r_aud = subprocess.run([sys.executable, str(Path(MP.__file__)), "--audit", str(trunc)],
                                   capture_output=True, text=True)
            self.assertNotEqual(r_aud.returncode, 0)
            self.assertIn("truncated", r_aud.stderr)

            r_bad = subprocess.run([sys.executable, str(Path(MP.__file__)), "--n-layer", "3",
                                    "--layer-bytes", "1000,0,2000", "--no-base", "--out", str(dp / "o.bin")],
                                   capture_output=True, text=True)
            self.assertNotEqual(r_bad.returncode, 0)

            r_both = subprocess.run([sys.executable, str(Path(MP.__file__)), "--gguf", str(gp),
                                     "--layer-bytes", "1000,2000", "--no-base", "--out", str(dp / "o.bin")],
                                    capture_output=True, text=True)
            self.assertNotEqual(r_both.returncode, 0)
            self.assertIn("cannot pass both --gguf and --layer-bytes", r_both.stderr)

    def test_unsupported_ggml_tensor_type_exits_cleanly(self):
        from unittest import mock
        import gguf_reader

        fake_tensor = gguf_reader.TensorInfo(
            name="blk.0.ffn_gate_exps.weight",
            shape=[32, 32, 4],
            type_id=999,
            type_name="UNKNOWN_999",
            offset=0,
        )
        fake_gf = mock.Mock(metadata={"qwen.block_count": 1, "qwen.expert_count": 4}, tensors=[fake_tensor])
        with mock.patch.object(gguf_reader, "GGUFFile", return_value=fake_gf):
            with self.assertRaises(SystemExit) as ctx:
                MP.read_gguf_layer_bytes(["fake.gguf"])
            self.assertIn("UNKNOWN_999", str(ctx.exception))
            self.assertIn("id=999", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
