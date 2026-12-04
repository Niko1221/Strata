"""Tests for tools/make_profile.py, without a model: synthetic profiles and routing traces.

    python -m unittest tools.test_make_profile
"""
from __future__ import annotations

import struct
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

    def test_out_of_range_pairs_are_filtered_for_custom_n_layer(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "q4.bin"
            ranked, counts = MP.rank_profile([(40, 0)], {(40, 1): 10, (5, 2): 5}, n_expert=4, no_base=False, n_layer=40)
            self.assertEqual(counts["base"], 0)
            self.assertEqual(ranked[0], (5, 2))
            self.assertEqual(len(ranked), 40 * 4)
            MP.write_profile(str(out), ranked, n_expert=4, n_layer=40)
            self.assertEqual(MP.read_profile(str(out), n_expert=4, n_layer=40), ranked)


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

    def test_custom_n_layer_q4_lite_shape_and_trace_filter(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "q4_lite.bin"
            trace = Path(d) / "t.bin"
            # Layer 40 is outside a 40-layer trunk (0..39) and must be ignored.
            write_trace(str(trace), [(39, [7]), (40, [1]), (5, [2, 2])])
            self.run_main([str(trace), "--no-base", "--n-layer", "40", "--n-expert", "256", "--out", str(out)])
            nl_hdr, ne_hdr, slots, n = struct.unpack_from("<4I", out.read_bytes(), 8)
            self.assertEqual((nl_hdr, ne_hdr, slots, n), (40, 256, 10240, 10240))
            ranked = MP.read_profile(str(out), n_expert=256, n_layer=40)
            self.assertEqual(ranked[:2], [(5, 2), (39, 7)])
            self.assertNotIn((40, 1), ranked)
            self.assertEqual(len(ranked), 40 * 256)
            self.assertEqual(len(set(ranked)), 40 * 256)

    def test_monkey_patched_N_LAYER_still_works_when_omitted(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "patched.bin"
            old = MP.N_LAYER
            MP.N_LAYER = 12
            try:
                MP.write_profile(str(out), [(0, 0), (11, 3)], n_expert=4)
                self.assertEqual(MP.read_profile(str(out), n_expert=4), [(0, 0), (11, 3)])
            finally:
                MP.N_LAYER = old


if __name__ == "__main__":
    unittest.main()
