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

NL = MP.DEFAULT_LAYERS   # the Flash-Next default shape these tests rank against
NE = 4                   # a tiny "experts per layer"


def write_trace(path, records):
    """One record per (layer, [expert ids]); the reader skips k weights after the k ids."""
    with open(path, "wb") as f:
        for layer, experts in records:
            f.write(struct.pack("<ii", layer, len(experts)))
            f.write(struct.pack("<%di" % len(experts), *experts))
            f.write(struct.pack("<%df" % len(experts), *([1.0] * len(experts))))


def full_base():
    """Every pair, in an order that differs from rank_profile's fill (e-major then layer)."""
    return [(layer, e) for layer in range(NL) for e in range(NE)]


class Shape(unittest.TestCase):
    def test_shape_comes_from_the_packs_native_experts(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d)
            (pack / "native_experts.txt").write_text(
                "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                "[shard] (n_expert 8, total 1)\n"
                "0 12 12 0 1024 0 0 0\n"
                "1 12 12 1024 1024 0 0 0\n")
            self.assertEqual(MP.shape_from_pack(pack), (2, 8))

    def test_a_pack_without_native_experts_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                MP.shape_from_pack(Path(d))

    def test_flags_that_contradict_the_pack_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d)
            (pack / "native_experts.txt").write_text(
                "# strata native experts v3: (n_expert 8, total 1)\n0 12 12 0 1024 0 0 0\n")
            old, sys.argv = sys.argv, ["make_profile.py", "--pack", str(pack), "--n-expert", "4",
                                       "--no-base", "--out", str(Path(d) / "o.bin")]
            try:
                with self.assertRaises(SystemExit):
                    MP.main()
            finally:
                sys.argv = old


class RankProfile(unittest.TestCase):
    def test_a_complete_base_hides_the_trace(self):
        # the shipped profile's situation: it already ranks every pair, so the trace cannot move anything
        base = full_base()
        freq = defaultdict(int, {(5, 1): 10, (6, 2): 7})
        ranked, counts = MP.rank_profile(base, freq, NL, NE)
        self.assertEqual(ranked, base)
        self.assertEqual(counts["trace"], 0)
        self.assertEqual(counts["base"], NL * NE)

    def test_reorder_puts_the_traces_first(self):
        base = full_base()
        freq = defaultdict(int, {(5, 1): 10, (6, 2): 7})
        ranked, counts = MP.rank_profile(base, freq, NL, NE, reorder=True)
        self.assertEqual(ranked[:2], [(5, 1), (6, 2)])
        self.assertEqual(set(ranked), set(base))                 # still every pair, once
        self.assertEqual(len(ranked), len(base))
        self.assertEqual(counts["trace"], 2)
        self.assertEqual(counts["base"], NL * NE - 2)            # the base fills the rest, minus the two

    def test_frequency_and_tie_break_order_the_trace(self):
        freq = defaultdict(int, {(1, 0): 1, (2, 0): 3, (3, 0): 3})
        ranked, _ = MP.rank_profile([], freq, NL, NE, no_base=True)  # (2,0)/(3,0) tie -> the smaller pair first
        self.assertEqual(ranked[:3], [(2, 0), (3, 0), (1, 0)])

    def test_default_appends_only(self):
        base = [(0, 0), (0, 1)]
        freq = defaultdict(int, {(0, 0): 5, (1, 3): 9})
        ranked, _ = MP.rank_profile(base, freq, NL, NE)
        self.assertEqual(ranked[:3], [(0, 0), (0, 1), (1, 3)])   # base first; (0,0) already there, not moved

    def test_no_base_uses_the_traces_then_the_fill(self):
        base = [(0, 0), (0, 1)]
        freq = defaultdict(int, {(1, 3): 9, (0, 0): 5})
        ranked, counts = MP.rank_profile(base, freq, NL, NE, no_base=True)
        self.assertEqual(ranked[:2], [(1, 3), (0, 0)])
        self.assertEqual(counts["base"], 0)
        self.assertEqual(len(ranked), NL * NE)

    def test_reorder_without_traces_is_the_default(self):
        base = full_base()
        self.assertEqual(MP.rank_profile(base, defaultdict(int), NL, NE, reorder=True)[0], base)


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
            MP.write_profile(str(base), full_base(), NL, NE)
            write_trace(str(trace), [(5, [1]), (6, [2]), (6, [2]), (6, [2])])
            self.run_main([str(trace), "--base", str(base), "--reorder", "--n-layer", str(NL),
                           "--n-expert", str(NE), "--out", str(out)])
            ranked = MP.read_profile(str(out), NL, NE)
            self.assertEqual(ranked[:2], [(6, 2), (5, 1)])       # most frequent first
            self.assertEqual(set(ranked), set(full_base()))
            # and without --reorder it is the base's order, untouched
            self.run_main([str(trace), "--base", str(base), "--n-layer", str(NL),
                           "--n-expert", str(NE), "--out", str(out)])
            self.assertEqual(MP.read_profile(str(out), NL, NE), full_base())

    def test_a_base_of_another_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base.bin"
            MP.write_profile(str(base), full_base(), NL, NE)
            with self.assertRaises(SystemExit):
                self.run_main(["--base", str(base), "--n-layer", "40", "--n-expert", str(NE),
                               "--out", str(Path(d) / "o.bin")])


if __name__ == "__main__":
    unittest.main()
