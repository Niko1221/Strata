"""tools/test_qwen4_split_gguf.py - the 40-block trunk view of a qwen4exp file (tools/qwen4_split_gguf.py).

    python tools/test_qwen4_split_gguf.py [-v]

A tiny synthetic file carries the three merged tensors, an ordinary one, an in-file MTP block (blk.2 with
block_count 3 / nextn_predict_layers 1) and a PLE table.  The test checks the output's metadata (trunk
block_count, no nextn, the per-layer arrays cut to the trunk, no split.*) and that each merged tensor became the
canonical pair with the source rows, byte for byte - the parts are slices, never a re-quantization.  InPlace checks that
tools/iq_pack.py lists the same parts reading the file as it is (no trunk view).
"""
from __future__ import annotations

import contextlib
import gc
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import qwen4_split_gguf as SPLIT  # noqa: E402

# The synthetic geometry: state 2 x group 2 -> 4 qk values, value 8 -> qkv 16, gate 8; hc 2, low rank 4.
N, STATE, GROUP, INNER, HC, LR = 16, 2, 2, 8, 2, 4
QKV, GATE, BETA = 2 * STATE * GROUP + INNER, INNER, INNER // STATE
META = {
    "qwen4exp.block_count": 3,              # 2 trunk + the MTP block
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.embedding_length": N,
    "qwen4exp.ssm.state_size": STATE,
    "qwen4exp.ssm.group_count": GROUP,
    "qwen4exp.ssm.inner_size": INNER,
    "qwen4exp.hyper_connection.count": HC,
    "qwen4exp.hyper_connection.low_rank": LR,
}


def write_fixture(path: Path, split: bool = True) -> dict[str, np.ndarray]:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for key, val in META.items():
        w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
    # one entry per BLOCK (trunk + tail), as the published file lists them
    w.add_key_value("qwen4exp.attention.compress_ratios", [0, 4, 4], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.attention.recurrent_layers", [1, 0, 1], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    if split:
        w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT32)
        w.add_key_value("split.no", 0, gguf.GGUFValueType.UINT32)
        w.add_key_value("split.tensors.count", 5, gguf.GGUFValueType.UINT32)
    # numpy rows are the GGUF ne1 (output) rows; dim 0 (ne0) is the contiguous row width
    vals = {
        "blk.0.attn_qkv_gate.weight": np.arange(N * (QKV + GATE), dtype=np.float32).reshape(QKV + GATE, N),
        "blk.0.ssm_beta_alpha.weight": np.arange(N * 2 * BETA, dtype=np.float32).reshape(2 * BETA, N),
        "blk.0.hc_attn_down_inject.weight": np.arange(N * (LR + HC), dtype=np.float32).reshape(LR + HC, N),
        "blk.0.plain.weight": np.arange(N * 3, dtype=np.float32).reshape(3, N),
        "blk.2.mtp.weight": np.arange(N * 2, dtype=np.float32).reshape(2, N),
        "per_layer_token_embd.weight": np.arange(4 * 2, dtype=np.float32).reshape(2, 4),
    }
    for name, arr in vals.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return vals


class TrunkView(unittest.TestCase):
    def test_trunk_metadata_and_splits(self):
        # ignore_cleanup_errors: Windows cannot delete a file while a memory map of it is open (WinError 32); the maps are dropped below, this is the safety net
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out = Path(td) / "model-00001-of-00002.gguf", Path(td) / "trunk.gguf"
            vals = write_fixture(src)
            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SPLIT.main(), 0)
            finally:
                sys.argv = argv

            r = gguf.GGUFReader(str(out))
            meta = {k: f.contents() for k, f in r.fields.items()}
            self.assertEqual(meta["qwen4exp.block_count"], 2)          # 3 - nextn 1
            self.assertNotIn("qwen4exp.nextn_predict_layers", meta)
            self.assertEqual(list(meta["qwen4exp.attention.compress_ratios"]), [0, 4])
            self.assertEqual(list(meta["qwen4exp.attention.recurrent_layers"]), [1, 0])
            for key in ("split.count", "split.no", "split.tensors.count"):
                self.assertNotIn(key, meta)

            t = {x.name: x for x in r.tensors}
            self.assertNotIn("blk.0.attn_qkv_gate.weight", t)
            self.assertNotIn("blk.2.mtp.weight", t)
            self.assertNotIn("per_layer_token_embd.weight", t)
            self.assertEqual(list(t["blk.0.attn_qkv.weight"].shape), [N, QKV])
            self.assertEqual(list(t["blk.0.attn_gate.weight"].shape), [N, GATE])
            self.assertEqual(list(t["blk.0.ssm_beta.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.ssm_alpha.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.hc_attn_down.weight"].shape), [N, LR])
            self.assertEqual(list(t["blk.0.hc_attn_inject.weight"].shape), [N, HC])
            self.assertEqual(list(t["blk.0.plain.weight"].shape), [N, 3])

            # the rows are the source rows, in order (qkv rows then gate rows, beta then alpha, down then inject)
            qkv = vals["blk.0.attn_qkv_gate.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_qkv.weight"].data), qkv[:QKV])
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_gate.weight"].data), qkv[QKV:])
            ba = vals["blk.0.ssm_beta_alpha.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_beta.weight"].data), ba[:BETA])
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_alpha.weight"].data), ba[BETA:])
            hc = vals["blk.0.hc_attn_down_inject.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_down.weight"].data), hc[:LR])
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_inject.weight"].data), hc[LR:])
            # drop every reader and view of the files before the temp folder is removed (Windows keeps a mapped file open)
            del t, r
            gc.collect()



class InPlace(unittest.TestCase):
    """iq_pack reads the published file as it is (A36): the fused tensors are listed as their parts, pointing into the file, in the
    file's order - the same rows the trunk view would hold, with no file written."""

    def test_iq_pack_lists_the_parts_in_place(self):
        import iq_pack as PACK
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = Path(td) / "model.gguf"
            vals = write_fixture(src, split=False)
            m = PACK.Model(src)
            names = list(m.where)
            self.assertNotIn("blk.0.attn_qkv_gate.weight", names)
            # each pair takes its fused tensor's place
            i = names.index("blk.0.attn_qkv.weight")
            self.assertEqual(names[i + 1], "blk.0.attn_gate.weight")
            qkv, ba, hc = (vals[n] for n in ("blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.0.hc_attn_down_inject.weight"))
            for name, want in (("blk.0.attn_qkv.weight", qkv[:QKV]), ("blk.0.attn_gate.weight", qkv[QKV:]),
                               ("blk.0.ssm_beta.weight", ba[:BETA]), ("blk.0.ssm_alpha.weight", ba[BETA:]),
                               ("blk.0.hc_attn_down.weight", hc[:LR]), ("blk.0.hc_attn_inject.weight", hc[LR:])):
                t = m.where[name][1]
                self.assertEqual(list(t.shape), [N, want.shape[0]], name)
                np.testing.assert_array_equal(m.bytes(name).view(np.float32).reshape(want.shape), want)
            np.testing.assert_array_equal(m.bytes("blk.0.plain.weight").view(np.float32).reshape(3, N), vals["blk.0.plain.weight"])
            del m
            gc.collect()


if __name__ == "__main__":
    unittest.main()
