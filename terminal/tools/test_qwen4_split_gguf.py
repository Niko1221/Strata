"""tools/test_qwen4_split_gguf.py - the 40-block trunk view of a qwen4exp file (tools/qwen4_split_gguf.py).

    python tools/test_qwen4_split_gguf.py [-v]

A tiny synthetic file carries the three merged tensors, an ordinary one, an in-file MTP block (blk.2 with
block_count 3 / nextn_predict_layers 1) and a PLE table.  The test checks the output's metadata (trunk
block_count, no nextn, the per-layer arrays cut to the trunk, no split.*) and that each merged tensor became the
canonical pair with the source rows, byte for byte - the parts are slices, never a re-quantization.

The IQ1_S -> IQ1_M transcode (iq1s_to_iq1m): random IQ1_S blocks, and blocks with every one of the 65,536 fp16 scales,
dequantize (tools/strata_quants.py, bit-identical to gguf-py) to the same float32 bits as IQ1_S and as IQ1_M; in a file,
with `--iq1s-as-iq1m` only routed-expert IQ1_S tensors are written as IQ1_M; without it every tensor is copied unchanged
and the tool prints a note.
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
import strata_quants as SQ  # noqa: E402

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


def write_fixture(path: Path) -> dict[str, np.ndarray]:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for key, val in META.items():
        w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
    # one entry per BLOCK (trunk + tail), as the published file lists them
    w.add_key_value("qwen4exp.attention.compress_ratios", [0, 4, 4], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.attention.recurrent_layers", [1, 0, 1], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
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



def float_bits_differ(a: np.ndarray, b: np.ndarray) -> int:
    """float32 values whose bit patterns differ (NaN-safe: the same NaN bits count as equal)"""
    return int(np.count_nonzero(np.asarray(a, np.float32).view(np.uint32) != np.asarray(b, np.float32).view(np.uint32)))


def iq1s_blocks(n: int, rng: np.random.Generator, finite_scale: bool = True) -> np.ndarray:
    """n random IQ1_S blocks (n, 50); finite_scale: the fp16 scale a normal number of moderate size, as in a real file"""
    b = rng.integers(0, 256, size=(n, SPLIT.IQ1_S_BYTES), dtype=np.uint8)
    if finite_scale:
        d = rng.uniform(1e-4, 1e-1, size=n).astype(np.float16) * rng.choice(np.array([1, -1], np.float16), size=n)
        b[:, 0:2] = d.view(np.uint8).reshape(n, 2)
    return b


class Iq1sToIq1m(unittest.TestCase):
    def test_same_values_bit_for_bit(self):
        rng = np.random.default_rng(20261206)
        every_scale = rng.integers(0, 256, size=(65536, SPLIT.IQ1_S_BYTES), dtype=np.uint8)
        every_scale[:, 0:2] = np.arange(65536, dtype="<u2").view(np.uint8).reshape(65536, 2)   # zero, subnormal, inf and NaN too
        cases = {"real-like scales": iq1s_blocks(100_000, rng), "random bytes": iq1s_blocks(100_000, rng, finite_scale=False),
                 "every fp16 scale": every_scale}
        for label, blocks in cases.items():
            with self.subTest(label):
                m = SPLIT.iq1s_to_iq1m(blocks)
                self.assertEqual(m.shape, (len(blocks), SPLIT.IQ1_M_BYTES))
                np.testing.assert_array_equal(m[:, 0:32], blocks[:, 2:34])          # the grid indices' low bytes are kept
                with np.errstate(invalid="ignore", over="ignore"):   # the inf / NaN scales of the random cases
                    a = SQ.dequantize(blocks, gguf.GGMLQuantizationType.IQ1_S)
                    b = SQ.dequantize(m, gguf.GGMLQuantizationType.IQ1_M)
                self.assertEqual(float_bits_differ(a, b), 0)

    def test_negative_control(self):
        # a changed scale, delta sign or index bit in the IQ1_M block must show in its values: the check above can fail
        rng = np.random.default_rng(7)
        blocks = iq1s_blocks(64, rng)
        a = SQ.dequantize(blocks, gguf.GGMLQuantizationType.IQ1_S)
        for byte, bit in ((48, 0), (33, 3), (32, 0)):   # first scale of values 0-15, delta sign of values 8-15, index bit of values 0-7
            m = SPLIT.iq1s_to_iq1m(blocks)
            m[:, byte] ^= 1 << bit
            with self.subTest(byte=byte, bit=bit):
                self.assertGreater(float_bits_differ(a, SQ.dequantize(m, gguf.GGMLQuantizationType.IQ1_M)), 0)

    def test_tensor_shape_and_chunks(self):
        rng = np.random.default_rng(11)
        data = iq1s_blocks(3 * 4 * 8, rng).reshape(3, 4, 8 * SPLIT.IQ1_S_BYTES)          # (experts, rows, row bytes)
        out = SPLIT.iq1s_tensor_to_iq1m(data, chunk_blocks=5)                            # chunks that cut rows
        self.assertEqual(out.shape, (3, 4, 8 * SPLIT.IQ1_M_BYTES))
        np.testing.assert_array_equal(out.reshape(-1, SPLIT.IQ1_M_BYTES), SPLIT.iq1s_to_iq1m(data))


def write_iq1s_fixture(path: Path, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """block_count 1, no MTP: a routed gate/up/down set with IQ1_S gate and up (as ISTA-DASLab's IQ2_S file has on 3 layers) and
    an IQ2_XXS down, and a dense IQ1_S tensor that is not a routed expert (kept as it is)."""
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    meta = dict(META, **{"qwen4exp.block_count": 1, "qwen4exp.nextn_predict_layers": 0})
    for key, val in meta.items():
        w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
    # byte shapes (experts, rows, row bytes): 2 experts, gate/up 3 rows of 512 values, down 2 rows of 256 values
    q = gguf.GGMLQuantizationType
    vals = {
        "blk.0.ffn_gate_exps.weight": (iq1s_blocks(2 * 3 * 2, rng).reshape(2, 3, 2 * SPLIT.IQ1_S_BYTES), q.IQ1_S),
        "blk.0.ffn_up_exps.weight": (iq1s_blocks(2 * 3 * 2, rng).reshape(2, 3, 2 * SPLIT.IQ1_S_BYTES), q.IQ1_S),
        "blk.0.ffn_down_exps.weight": (rng.integers(0, 256, size=(2, 2, 66), dtype=np.uint8), q.IQ2_XXS),
        "blk.0.attn_output.weight": (iq1s_blocks(2, rng).reshape(2, SPLIT.IQ1_S_BYTES), q.IQ1_S),
    }
    for name, (arr, ty) in vals.items():
        w.add_tensor(name, arr, raw_dtype=ty)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {k: v[0] for k, v in vals.items()}


class TrunkViewIq1s(unittest.TestCase):
    def split(self, src: Path, out: Path, *extra: str) -> str:
        argv = sys.argv
        sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out), *extra]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                self.assertEqual(SPLIT.main(), 0)
        finally:
            sys.argv = argv
        return buf.getvalue()

    def test_routed_iq1s_becomes_iq1m(self):
        q = gguf.GGMLQuantizationType
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out, kept = Path(td) / "model.gguf", Path(td) / "trunk.gguf", Path(td) / "kept.gguf"
            vals = write_iq1s_fixture(src, np.random.default_rng(5))
            log = self.split(src, out, "--iq1s-as-iq1m")
            note = self.split(src, kept)                                                # the default: no transcode
            self.assertNotIn("note:", log)
            self.assertIn("note: 2 routed-expert tensors are IQ1_S", note)
            self.assertIn("--iq1s-as-iq1m", note)

            t = {x.name: x for x in gguf.GGUFReader(str(out)).tensors}
            for name in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"):
                with self.subTest(name):
                    self.assertEqual(t[name].tensor_type, q.IQ1_M)
                    self.assertEqual(list(t[name].shape), [512, 3, 2])                  # the same tensor, in IQ1_M blocks
                    a = SQ.dequantize(vals[name], q.IQ1_S)
                    b = SQ.dequantize(np.asarray(t[name].data), q.IQ1_M)
                    self.assertEqual(a.shape, b.shape)
                    self.assertEqual(float_bits_differ(a, b), 0)
            self.assertEqual(t["blk.0.ffn_down_exps.weight"].tensor_type, q.IQ2_XXS)
            np.testing.assert_array_equal(np.asarray(t["blk.0.ffn_down_exps.weight"].data), vals["blk.0.ffn_down_exps.weight"])
            self.assertEqual(t["blk.0.attn_output.weight"].tensor_type, q.IQ1_S)        # not a routed expert: unchanged
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_output.weight"].data), vals["blk.0.attn_output.weight"])

            k = {x.name: x for x in gguf.GGUFReader(str(kept)).tensors}
            for name, arr in vals.items():
                with self.subTest("default " + name):
                    self.assertEqual(k[name].tensor_type, q.IQ2_XXS if "down" in name else q.IQ1_S)
                    np.testing.assert_array_equal(np.asarray(k[name].data), arr)
            del t, k
            gc.collect()


class ScaleFolding(unittest.TestCase):
    def test_folds_dense_and_gu_scales_keeps_down_and_input_scale(self):
        q = gguf.GGMLQuantizationType
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out = Path(td) / "nvfp4_qat.gguf", Path(td) / "trunk.gguf"
            w = gguf.GGUFWriter(str(src), arch="qwen4exp")
            meta = dict(META, **{"qwen4exp.block_count": 1, "qwen4exp.nextn_predict_layers": 0})
            for key, val in meta.items():
                w.add_key_value(key, val, gguf.GGUFValueType.UINT32)

            # Q8_0 dense tensor: 2 rows x 32 vals (1 block of 34 bytes per row)
            q8 = np.zeros((2, 34), dtype=np.uint8)
            q8[:, 0:2] = np.array([2.0, 4.0], dtype=np.float16).view(np.uint8).reshape(2, 2)
            q8[:, 2:] = 7
            # IQ3_S routed gate_exps: 2 experts x 1 row x 256 vals (1 block of 110 bytes)
            iq3 = np.zeros((2, 1, 110), dtype=np.uint8)
            iq3[:, 0, 0:2] = np.array([8.0, 16.0], dtype=np.float16).view(np.uint8).reshape(2, 2)
            # IQ4_XS routed down_exps: 2 experts x 1 row x 256 vals (1 block of 136 bytes)
            iq4 = np.zeros((2, 1, 136), dtype=np.uint8)
            iq4[:, 0, 0:2] = np.array([1.0, 2.0], dtype=np.float16).view(np.uint8).reshape(2, 2)

            w.add_tensor("blk.0.attn_output.weight", q8, raw_dtype=q.Q8_0)
            w.add_tensor("blk.0.attn_output.scale", np.array([0.25], dtype=np.float32))
            w.add_tensor("blk.0.attn_output.input_scale", np.array([0.01], dtype=np.float32))
            w.add_tensor("blk.0.ffn_gate_exps.weight", iq3, raw_dtype=q.IQ3_S)
            w.add_tensor("blk.0.ffn_gate_exps.scale", np.array([0.5, 0.125], dtype=np.float32))
            w.add_tensor("blk.0.ffn_down_exps.weight", iq4, raw_dtype=q.IQ4_XS)
            w.add_tensor("blk.0.ffn_down_exps.scale", np.array([2e-4, 4e-4], dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(SPLIT.main(), 0)
            finally:
                sys.argv = argv
            self.assertIn("2 .scale folded", buf.getvalue())

            r = gguf.GGUFReader(str(out))
            t = {x.name: x for x in r.tensors}
            self.assertNotIn("blk.0.attn_output.scale", t)
            self.assertNotIn("blk.0.ffn_gate_exps.scale", t)
            self.assertIn("blk.0.attn_output.input_scale", t)
            self.assertIn("blk.0.ffn_down_exps.scale", t)

            q8_out = np.asarray(t["blk.0.attn_output.weight"].data).reshape(2, 34)
            d_q8 = np.frombuffer(q8_out[:, 0:2].tobytes(), dtype=np.float16)
            np.testing.assert_allclose(d_q8, [0.5, 1.0])
            np.testing.assert_array_equal(q8_out[:, 2:], q8[:, 2:])

            iq3_out = np.asarray(t["blk.0.ffn_gate_exps.weight"].data).reshape(2, 110)
            d_iq3 = np.frombuffer(iq3_out[:, 0:2].tobytes(), dtype=np.float16)
            np.testing.assert_allclose(d_iq3, [4.0, 2.0])

            # ffn_down_exps stays unchanged so FP32 post-down scaling avoids FP16 underflow
            np.testing.assert_array_equal(np.asarray(t["blk.0.ffn_down_exps.weight"].data).reshape(2, 1, 136), iq4)
            np.testing.assert_allclose(np.asarray(t["blk.0.ffn_down_exps.scale"].data), [2e-4, 4e-4])
            del t, r
            gc.collect()

    def test_merged_q8_scale_and_input_scale_and_3d_q8_experts(self):
        q = gguf.GGMLQuantizationType
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out = Path(td) / "merged.gguf", Path(td) / "trunk.gguf"
            w = gguf.GGUFWriter(str(src), arch="qwen4exp")
            meta = dict(META, **{"qwen4exp.block_count": 1, "qwen4exp.nextn_predict_layers": 0,
                                 "qwen4exp.embedding_length": 32})
            for key, val in meta.items():
                w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
            # Merged Q8_0 attn_qkv_gate (QKV + GATE rows x 32 vals = 1 block of 34B per row)
            mg = np.zeros((QKV + GATE, 34), dtype=np.uint8)
            mg[:, 0:2] = np.full(QKV + GATE, 4.0, dtype=np.float16).view(np.uint8).reshape(-1, 2)
            # 3D Q8_0 routed experts (2 experts x 1 row x 32 vals)
            ex = np.zeros((2, 1, 34), dtype=np.uint8)
            ex[:, 0, 0:2] = np.array([8.0, 8.0], dtype=np.float16).view(np.uint8).reshape(2, 2)
            w.add_tensor("blk.0.attn_qkv_gate.weight", mg, raw_dtype=q.Q8_0)
            w.add_tensor("blk.0.attn_qkv_gate.scale", np.array([0.5], dtype=np.float32))
            w.add_tensor("blk.0.attn_qkv_gate.input_scale", np.array([0.02], dtype=np.float32))
            w.add_tensor("blk.0.ffn_up_exps.weight", ex, raw_dtype=q.Q8_0)
            w.add_tensor("blk.0.ffn_up_exps.scale", np.array([0.5, 0.25], dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SPLIT.main(), 0)
            finally:
                sys.argv = argv

            r = gguf.GGUFReader(str(out))
            t = {x.name: x for x in r.tensors}
            self.assertNotIn("blk.0.attn_qkv_gate.scale", t)
            self.assertIn("blk.0.attn_qkv.input_scale", t)
            self.assertIn("blk.0.attn_gate.input_scale", t)
            d_qkv = np.frombuffer(np.asarray(t["blk.0.attn_qkv.weight"].data).reshape(QKV, 34)[:, 0:2].tobytes(), dtype=np.float16)
            d_gate = np.frombuffer(np.asarray(t["blk.0.attn_gate.weight"].data).reshape(GATE, 34)[:, 0:2].tobytes(), dtype=np.float16)
            np.testing.assert_allclose(d_qkv, 2.0)
            np.testing.assert_allclose(d_gate, 2.0)
            d_ex = np.frombuffer(np.asarray(t["blk.0.ffn_up_exps.weight"].data).reshape(2, 34)[:, 0:2].tobytes(), dtype=np.float16)
            np.testing.assert_allclose(d_ex, [4.0, 2.0])
            del t, r
            gc.collect()


if __name__ == "__main__":
    unittest.main()
