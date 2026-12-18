#!/usr/bin/env python3
"""tools/dsv41/pack_gguf.py's dedupe_entries: a set that holds a tensor name in more than one file
keeps one entry, and a layer whose copies disagree on their routed experts' count keeps the model's.

    python tools/test_dsv41_pack_gguf_dedupe.py
"""
import contextlib
import io
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "dsv41"))
import pack_gguf  # noqa: E402

N_ROUTED = 384


def entry(fi, name, typ="IQ1_M", dims=(5120, 2304, N_ROUTED), off=0):
    """One source entry as the pack's loop sees it: (fi, g, name, typ, dims, off)."""
    return (fi, None, name, typ, list(dims), off)


def layer_tensors(il, n_exp, fi=0):
    """A layer's copy: gate/up/down experts ([out][in][n_exp] in ggml order) and two dense names."""
    return [entry(fi, "blk.%d.ffn_gate_exps.weight" % il, dims=(5120, 2304, n_exp)),
            entry(fi, "blk.%d.ffn_up_exps.weight" % il, dims=(5120, 2304, n_exp)),
            entry(fi, "blk.%d.ffn_down_exps.weight" % il, dims=(2304, 5120, n_exp)),
            entry(fi, "blk.%d.attn_norm.weight" % il, typ="F32", dims=(5120,)),
            entry(fi, "blk.%d.ffn_norm.weight" % il, typ="F32", dims=(5120,))]


def dedupe(src, n=N_ROUTED):
    with contextlib.redirect_stdout(io.StringIO()):
        return pack_gguf.dedupe_entries(src, n)


class DedupeEntries(unittest.TestCase):
    def test_without_duplicates_everything_stays(self):
        src = layer_tensors(0, N_ROUTED) + [entry(0, "output_norm.weight", typ="F32", dims=(5120,))]
        self.assertEqual(dedupe(src), src)

    def test_a_drafters_layer_loses_to_the_models(self):
        # layer 0 twice: the drafter's 128-expert copy first, then the model's 384-expert one
        src = layer_tensors(0, 128, fi=0) + layer_tensors(0, N_ROUTED, fi=1)
        out = dedupe(src)
        self.assertEqual(len(out), len(layer_tensors(0, N_ROUTED)))
        self.assertTrue(all(e[0] == 1 for e in out), out)
        self.assertEqual({e[2] for e in out}, {e[2] for e in layer_tensors(0, N_ROUTED)})

    def test_where_the_copies_agree_the_first_stays(self):
        src = layer_tensors(5, N_ROUTED, fi=0) + layer_tensors(5, N_ROUTED, fi=1)
        out = dedupe(src)
        self.assertTrue(all(e[0] == 0 for e in out), out)

    def test_each_layer_is_decided_on_its_own(self):
        src = (layer_tensors(0, 128, fi=0) + layer_tensors(0, N_ROUTED, fi=1) +
               layer_tensors(1, N_ROUTED, fi=0) + layer_tensors(1, N_ROUTED, fi=1))
        out = dedupe(src)
        self.assertTrue(all(e[0] == 1 for e in out if e[2].startswith("blk.0.")))
        self.assertTrue(all(e[0] == 0 for e in out if e[2].startswith("blk.1.")))

    def test_a_name_only_one_file_has_survives_its_layers_choice(self):
        # layer 0's model copy is the second: a name the first file lacks (one occurrence) must stay
        src = layer_tensors(0, 128, fi=0) + layer_tensors(0, N_ROUTED, fi=1)
        src.append(entry(1, "blk.0.ffn.gate.bias", typ="F32", dims=(1536, 384)))
        out = dedupe(src)
        self.assertIn("blk.0.ffn.gate.bias", {e[2] for e in out})

    def test_a_global_name_keeps_the_first(self):
        src = [entry(0, "output_norm.weight", typ="F32", dims=(5120,)),
               entry(1, "output_norm.weight", typ="F32", dims=(5120,))]
        self.assertEqual([e[0] for e in dedupe(src)], [0])


if __name__ == "__main__":
    unittest.main()
