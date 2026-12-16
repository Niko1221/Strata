"""The native pack (bin/strata-prepare iq-pack) on small GGUF models: conversions, split models, experts.bin, its reuse and its resume.

    .venv/bin/python -m unittest discover -s tools -p test_iq_pack.py

The rules that need no file (the expert table of Unsloth's real sets, prism.hadamard) are tested in terminal/crates/strata-prepare.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                    # runnable from the repo root too
sys.path.insert(0, str(HERE.parent))

from _paths import gguf_lib  # noqa: E402
import gguf_reader  # noqa: E402
from strata_control import native_helpers  # noqa: E402

_gguf = gguf_lib()                               # tools/strata_gguf.py
GGUFWriter, Q, quants = _gguf.GGUFWriter, _gguf.GGMLQuantizationType, _gguf.quants


def experts(n_expert, rows=2, kind=None, scale=1.0):
    """A router and one layer of experts (block 0): the least a model needs to be packed."""
    kind = Q.Q8_0 if kind is None else kind
    values = scale * np.arange(n_expert * rows * 32, dtype=np.float32).reshape(n_expert, rows, 32) / 256
    return [("blk.0.ffn_gate_inp.weight", np.ones((n_expert, 32), np.float32), Q.BF16)] + \
           [("blk.0.ffn_%s_exps.weight" % r, values, kind) for r in ("gate", "up", "down")]


def write_gguf(path, tensors, split=None, arch=True):
    """`split` = (no, count, tensors): llama.cpp's gguf-split keys (0-based split.no)."""
    writer = GGUFWriter(path, "qwen4exp")
    if not arch:                                   # a later shard of a split: no model metadata
        writer.remove_key("general.architecture")
    if split is not None:
        writer.add_uint16("split.no", split[0])
        writer.add_uint16("split.count", split[1])
        writer.add_int32("split.tensors.count", split[2])
    for name, values, kind in tensors:
        writer.add_tensor(name, quants.quantize(values, kind), raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def run_pack(first, out, *extra):
    """bin/strata-prepare iq-pack into `out` (its tokenizer/ already there): (exit code, what it printed)."""
    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
    for n in ["vocab.json", "chat_template.jinja"]:
        (out / "tokenizer" / n).touch()
    env = {k: v for k, v in os.environ.items() if k != "STRATA_EXIT_WITH_PARENT"}
    r = subprocess.run([str(native_helpers.program("prepare")), "iq-pack", "--gguf", str(first), "--out", str(out), *extra],
                       capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


def read_index(path):
    return {f[0]: f for f in (ln.split() for ln in Path(path).read_text(encoding="utf-8").splitlines()) if f and not f[0].startswith("#")}


def pack_one(root, tensors, *flags, n_expert=2):
    """A one-file model of `tensors` (and one layer of experts) packed into `root`/pack: (rc, printed, rows, dense, conversions)."""
    source = root / "model.gguf"
    write_gguf(source, tensors + experts(n_expert))
    out = root / "pack"
    rc, log = run_pack(source, out, *(["--compat-bf16"] if flags and flags[0] else []))
    if rc:
        return rc, log, None, None, None
    return rc, log, read_index(out / "index.txt"), (out / "dense.bin").read_bytes(), json.loads((out / "conversions.json").read_text())


def stored(rows, dense, name, dtype):
    row = rows[name]
    return np.frombuffer(dense[int(row[3]):int(row[3]) + int(row[4])], dtype=dtype)


def bits(u32):
    return np.array(u32, dtype=np.uint32).view(np.float32)


def bf16_nearest_even(values):
    """A scalar oracle independent of the packer: the nearest BF16 value, the even one at exact ties."""
    out = []
    for x in np.asarray(values, np.float32).ravel():
        b = int(np.float32(x).view(np.uint32))
        out.append((b >> 16) + ((b & 65535) > 32768 or ((b & 65535) == 32768 and (b >> 16) & 1)))
    return np.array(out, dtype=np.uint16)


class CompatibilityTests(unittest.TestCase):
    def test_bf16_halfway_rounds_to_even(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            x = bits([[0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000] * 8])
            rc, log, rows, dense, _ = pack_one(Path(tmp), [("blk.0.hc_attn_down.weight", x, Q.F32)], True)
            self.assertEqual(rc, 0, log)
            np.testing.assert_array_equal(stored(rows, dense, "blk.0.hc_attn_down.weight", "<u2"), [0x3F80, 0x3F82, 0xBF80, 0xBF82] * 8)

    def test_nonfinite_conversion_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rc, log, *_ = pack_one(Path(tmp), [("blk.0.hc_attn_down.weight", bits([[0x7FC00001] * 32]), Q.F32)], True)
            self.assertEqual(rc, 1)
            self.assertIn("cannot convert non-finite weights to BF16", log)

    def test_projection_conversion_and_native_bytes(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            source = root / "model.gguf"
            values = np.linspace(-1, 1, 256, dtype=np.float32).reshape(2, 128)
            router = np.full((2, 128), 0.10001, dtype=np.float32)
            names = ["blk.0.hc_attn_down.weight", "output_hc_up.weight",
                     "blk.0.ssm_alpha.weight", "blk.3.indexer.q_proj.weight", "blk.1.ple_value.weight"]
            write_gguf(source, [(n, values, Q.Q8_0) for n in names] + [
                ("blk.1.ple_key.weight", values, Q.Q8_0),
                ("blk.0.ffn_gate_inp.weight", router, Q.F32),
                ("blk.0.attn_qkv.weight", values, Q.Q8_0),
                ("per_layer_token_embd.weight", values, Q.Q8_0),
            ] + experts(2)[1:])
            before = source.read_bytes()
            rc, log = run_pack(source, root / "pack", "--compat-bf16")
            self.assertEqual(rc, 0, log)
            rows = read_index(root / "pack" / "index.txt")
            dense = (root / "pack" / "dense.bin").read_bytes()
            expected = bf16_nearest_even(quants.dequantize(quants.quantize(values, Q.Q8_0), Q.Q8_0))
            for name in names:
                self.assertEqual(rows[name][2], "4")
                np.testing.assert_array_equal(stored(rows, dense, name, "<u2"), expected)
            for name in ["blk.0.attn_qkv.weight", "blk.1.ple_key.weight"]:   # a Q8_0 PLE key stays native
                native = rows[name]
                self.assertEqual((native[2], native[4], native[9]), ("0", "0", "8"))
            self.assertNotIn("per_layer_token_embd.weight", rows)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(len(json.loads((root / "pack" / "compat-bf16.json").read_text())["tensors"]), 6)
            conv = json.loads((root / "pack" / "conversions.json").read_text())
            self.assertEqual(sorted(r["name"] for r in conv["tensors"]), sorted(names + ["blk.0.ffn_gate_inp.weight"]))
            self.assertEqual(conv["tool"], "strata-prepare iq-pack")

    def test_default_still_refuses_inexact_f32_router(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            source = Path(tmp) / "model.gguf"
            write_gguf(source, [("blk.0.ffn_gate_inp.weight", np.full((2, 32), 0.10001, np.float32), Q.F32)] + experts(2)[1:])
            rc, log = run_pack(source, Path(tmp) / "pack")
            self.assertEqual(rc, 1)
            self.assertIn("blk.0.ffn_gate_inp.weight is F32 with values that are not BF16, but the engine requires BF16", log)

    def test_existing_bf16_pack_remains_byte_identical(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            values = np.linspace(-2, 2, 256, dtype=np.float32).reshape(2, 128)
            rc, log, rows, dense, conv = pack_one(Path(tmp), [("blk.0.hc_attn_down.weight", values, Q.BF16)])
            self.assertEqual(rc, 0, log)
            self.assertEqual(stored(rows, dense, "blk.0.hc_attn_down.weight", np.uint8).tobytes(), quants.quantize(values, Q.BF16).tobytes())
            self.assertEqual(conv["tensors"], [])

    def test_quantized_control_weights_need_explicit_conversion(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "pack").mkdir()
            (root / "pack" / "dense.bin").write_bytes(b"previous pack")
            rc, log, *_ = pack_one(root, [("blk.0.hc_attn_down.weight", np.ones((2, 32), np.float32), Q.Q8_0)])
            self.assertEqual(rc, 1)
            self.assertIn("blk.0.hc_attn_down.weight is Q8_0, but the engine requires BF16; use --compat-bf16", log)
            self.assertEqual((root / "pack" / "dense.bin").read_bytes(), b"previous pack")

    def test_ple_keys_the_engine_serves_stay_native(self):
        for kind, native in [(Q.Q2_0, True), (Q.Q8_0, True), (Q.IQ3_XXS, True), (Q.IQ4_XS, True), (Q.Q6_K, False)]:
            with self.subTest(kind=kind.name), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                root = Path(tmp)
                source = root / "model.gguf"
                bs, ts = _gguf.GGML_QUANT_SIZES[kind]
                writer = GGUFWriter(source, "qwen4exp")
                writer.add_tensor("blk.1.ple_key.weight", np.zeros((2, ts), dtype=np.uint8), raw_dtype=kind)
                writer.add_tensor("token_embd.weight", np.zeros((2, ts), dtype=np.uint8), raw_dtype=kind)
                for name, values, k in experts(2):
                    writer.add_tensor(name, quants.quantize(values, k), raw_dtype=k)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                rc, log = run_pack(source, root / "pack")
                if not native:
                    self.assertEqual(rc, 1)
                    self.assertIn("blk.1.ple_key.weight is Q6_K, but the engine requires BF16", log)
                    continue
                self.assertEqual(rc, 0, log)
                rows = read_index(root / "pack" / "index.txt")
                self.assertEqual((rows["blk.1.ple_key.weight"][2], rows["blk.1.ple_key.weight"][4]), ("0", "0"))
                self.assertEqual(rows["token_embd.weight"][2], "0")
                self.assertEqual(json.loads((root / "pack" / "conversions.json").read_text())["tensors"], [])

    def test_experts_bin_is_kept_only_with_this_ggufs_blobs(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            out = root / "pack"

            def model(name, scale):
                path = root / name
                write_gguf(path, [("blk.%d.hc_attn_down.weight" % l, np.ones((2, 32), np.float32), Q.BF16) for l in range(3)] +
                                 [("blk.%d.ffn_gate_inp.weight" % l, np.ones((4, 32), np.float32), Q.BF16) for l in range(3)] +
                                 [("blk.%d.ffn_%s_exps.weight" % (l, r),
                                   scale * np.arange(4 * 2 * 32, dtype=np.float32).reshape(4, 2, 32) / 256, Q.Q8_0)
                                  for l in range(3) for r in ("gate", "up", "down")])
                return path

            def pack(path):
                rc, log = run_pack(path, out, "--experts-bin")
                self.assertEqual(rc, 0, log)
                return log

            first = model("a.gguf", 1)
            pack(first)
            written = (out / "experts.bin").read_bytes()
            self.assertIn("not rewritten", pack(first))
            self.assertEqual((out / "experts.bin").read_bytes(), written)
            # the same geometry with other weights under the same file name: the size and the sidecar (shard names
            # and sizes, native_experts.txt) match, the contents do not
            second = model("a.gguf", -1)
            self.assertIn("not this GGUF's expert blobs", pack(second))
            rewritten = (out / "experts.bin").read_bytes()
            self.assertEqual(len(rewritten), len(written))
            self.assertNotEqual(rewritten, written)
            self.assertIn("not rewritten", pack(second))

    def test_snapshot_symlinks_keep_split_discovery(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            snap = root / "snapshot"
            snap.mkdir()
            first = snap / "model-00001-of-00002.gguf"
            second = snap / "model-00002-of-00002.gguf"
            write_gguf(root / "blob1", [
                ("blk.0.hc_attn_down.weight", np.ones((2, 32), np.float32), Q.Q8_0),
                ("blk.0.ffn_gate_inp.weight", np.ones((512, 32), np.float32), Q.BF16),
            ], split=(0, 2, 5))
            write_gguf(root / "blob2", [(f"blk.0.ffn_{r}_exps.weight", np.ones((512, 2, 32), np.float32), Q.Q8_0)
                                       for r in ("gate", "up", "down")], split=(1, 2, 5), arch=False)
            try:
                first.symlink_to(root / "blob1")
            except OSError:                              # Windows without Developer Mode or admin rights
                self.skipTest("symlinks are not available here")
            out = root / "pack"
            rc, log = run_pack(first, out, "--compat-bf16")
            self.assertEqual(rc, 1)
            self.assertIn("missing model shards", log)
            second.symlink_to(root / "blob2")
            rc, log = run_pack(first, out, "--compat-bf16")
            self.assertEqual(rc, 0, log)
            expert_index = (out / "native_experts.txt").read_text()
            self.assertIn(second.name, expert_index)
            self.assertIn("n_expert 512,", expert_index)
            (root / "blob2").write_bytes((root / "blob2").read_bytes()[:-64])
            rc, log = run_pack(first, out, "--compat-bf16")
            self.assertEqual(rc, 1)
            self.assertIn("ends past the end of the file", log)


class ConversionTests(unittest.TestCase):
    """CS2: FORM decides the engine's form; exact F32->BF16 by default, rounding only with --compat-bf16, the PLE
    conv F32 -> F16 by the loader (index kind 3), non-finite values refused, every conversion in conversions.json."""

    def test_exact_f32_to_bf16_by_default(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            x = bits(np.arange(64, dtype=np.uint32).reshape(2, 32) << 16 | 0x3F000000)   # BF16 values held as F32
            rc, log, rows, dense, conv = pack_one(Path(tmp), [("blk.0.hc_attn_inject.weight", x, Q.F32),
                                                              ("blk.0.ssm_beta.weight", x, Q.F32),
                                                              ("blk.0.ssm_norm.weight", x, Q.F32)])
            self.assertEqual(rc, 0, log)
            for name in ["blk.0.hc_attn_inject.weight", "blk.0.ssm_beta.weight"]:
                self.assertEqual(rows[name][2], "4")
                np.testing.assert_array_equal(stored(rows, dense, name, "<u2"), (x.view(np.uint32) >> 16).ravel())
            self.assertEqual(rows["blk.0.ssm_norm.weight"][2], "2")               # F32 form: as stored
            recs = {r["name"]: r for r in conv["tensors"]}
            self.assertEqual(set(recs), {"blk.0.hc_attn_inject.weight", "blk.0.ssm_beta.weight"})
            r = recs["blk.0.ssm_beta.weight"]
            self.assertEqual((r["src_type"], r["dst_type"], r["exact"], r["max_abs_err"], r["shard"]),
                             ("F32", "BF16", True, 0.0, "model.gguf"))
            self.assertEqual(r["source_sha256"], hashlib.sha256(x.tobytes()).hexdigest())
            self.assertEqual(conv["schema"], 1)
            self.assertEqual(conv["source_shards"], [{"name": "model.gguf", "size": (Path(tmp) / "model.gguf").stat().st_size}])

    def test_inexact_f32_rounds_only_with_compat(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            x = np.linspace(-1, 1, 64, dtype=np.float32).reshape(2, 32) + np.float32(1e-4)
            rc, log, *_ = pack_one(Path(tmp), [("blk.0.hc_ffn_inject.weight", x, Q.F32)])
            self.assertEqual(rc, 1)
            self.assertIn("not BF16", log)
            rc, log, rows, dense, conv = pack_one(Path(tmp), [("blk.0.hc_ffn_inject.weight", x, Q.F32)], True)
            self.assertEqual(rc, 0, log)
            got = stored(rows, dense, "blk.0.hc_ffn_inject.weight", "<u2")
            np.testing.assert_array_equal(got, bf16_nearest_even(x))
            r = conv["tensors"][0]
            back = (got.astype(np.uint32) << 16).view(np.float32)
            self.assertFalse(r["exact"])
            self.assertEqual(r["max_abs_err"], float(np.max(np.abs(back.astype(np.float64) - x.ravel()))))
            self.assertLessEqual(r["max_abs_err"], 2.0 ** -8)
            self.assertIn("--compat-bf16", r["method"])

    def test_non_finite_is_refused(self):
        for bad in (0x7FC00000, 0x7F800000, 0xFF800000):          # NaN and +-Inf: their low 16 bits are zero too
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                x = bits([[0x3F800000] * 31 + [bad]] * 2)
                pack = Path(tmp) / "pack"
                pack.mkdir()
                (pack / "dense.bin").write_bytes(b"previous pack")
                for flags in ((), (True,)):
                    rc, log, *_ = pack_one(Path(tmp), [("blk.0.ssm_alpha.weight", x, Q.F32)], *flags)
                    self.assertEqual(rc, 1, (hex(bad), flags))
                    self.assertIn("non-finite", log)
                self.assertEqual((pack / "dense.bin").read_bytes(), b"previous pack")
                self.assertFalse((pack / "dense.bin.tmp").exists())
                rc, log, *_ = pack_one(Path(tmp), [("blk.1.ple_conv1d.weight", x, Q.F32)])
                self.assertEqual(rc, 1)
                self.assertIn("non-finite", log)

    def test_ple_conv1d_f32_is_narrowed_by_the_loader(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            conv1d = np.random.default_rng(3).normal(0, 0.0062, (32, 4)).astype(np.float32)
            rc, log, rows, dense, conv = pack_one(Path(tmp), [("blk.1.ple_conv1d.weight", conv1d, Q.F32)])
            self.assertEqual(rc, 0, log)                                          # no --compat-bf16 needed
            row = rows["blk.1.ple_conv1d.weight"]
            self.assertEqual((row[2], row[4], row[6]), ("3", str(conv1d.nbytes), str(conv1d.nbytes // 2)))
            np.testing.assert_array_equal(stored(rows, dense, "blk.1.ple_conv1d.weight", "<f4"), conv1d.ravel())
            r = conv["tensors"][0]
            self.assertEqual((r["src_type"], r["dst_type"]), ("F32", "F16"))
            self.assertIn("index kind 3", r["method"])
            h = conv1d.astype(np.float16).astype(np.float32)
            self.assertEqual(r["exact"], bool(np.array_equal(h, conv1d)))
            self.assertEqual(r["max_abs_err"], float(np.max(np.abs(h.astype(np.float64) - conv1d))))
            self.assertIn("narrowed to F16 by the loader", log)
            # an F16 conv (the GSQ-RCO files) stays as it is: index kind 5, nothing recorded
            rc, log, rows, dense, conv = pack_one(Path(tmp), [("blk.1.ple_conv1d.weight", conv1d, Q.F16)])
            self.assertEqual((rows["blk.1.ple_conv1d.weight"][2], conv["tensors"]), ("5", []))
            # beyond F16's range: refused, not saturated
            rc, log, *_ = pack_one(Path(tmp), [("blk.1.ple_conv1d.weight", conv1d * 1e7, Q.F32)])
            self.assertEqual(rc, 1)
            self.assertIn("beyond F16", log)

    def test_q8_0_projections_need_compat_and_are_recorded(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            v = np.random.default_rng(4).normal(0, 0.05, (4, 64)).astype(np.float32)
            tensors = [("blk.1.ple_value.weight", v, Q.Q8_0), ("blk.2.hc_attn_up.weight", v, Q.Q8_0),
                       ("blk.1.ple_key.weight", v, Q.Q8_0)]
            rc, log, *_ = pack_one(Path(tmp), tensors)
            self.assertEqual(rc, 1)
            self.assertIn("use --compat-bf16", log)
            self.assertNotIn("ple_key", log)                                      # the Q8_0 key stays native
            rc, log, rows, dense, conv = pack_one(Path(tmp), tensors, True)
            self.assertEqual(rc, 0, log)
            self.assertEqual(rows["blk.1.ple_key.weight"][2], "0")
            recs = {r["name"]: r for r in conv["tensors"]}
            self.assertEqual(set(recs), {"blk.1.ple_value.weight", "blk.2.hc_attn_up.weight"})
            deq = quants.dequantize(quants.quantize(v, Q.Q8_0), Q.Q8_0).ravel()
            got = (stored(rows, dense, "blk.1.ple_value.weight", "<u2").astype(np.uint32) << 16).view(np.float32)
            r = recs["blk.1.ple_value.weight"]
            self.assertEqual((r["src_type"], r["dst_type"]), ("Q8_0", "BF16"))
            self.assertEqual(r["max_abs_err"], float(np.max(np.abs(got.astype(np.float64) - deq))))
            self.assertEqual(conv["compat_bf16"], True)

    def test_every_quantized_type_is_dequantized_exactly(self):
        """An F32-form tensor stored quantized: with --compat-bf16 dense.bin holds its values as float32, bit for bit what
        tools/strata_quants.py computes."""
        kinds = ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S",
                 "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "MXFP4", "NVFP4", "Q2_0"]
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            source = root / "model.gguf"
            writer = GGUFWriter(source, "qwen4exp")
            want = {}
            for i, kind in enumerate(kinds):
                bs, ts = _gguf.GGML_QUANT_SIZES[Q[kind]]
                blocks = rng.integers(0, 256, (256 // bs * 2, ts), dtype=np.uint8)
                if kind not in ("MXFP4", "NVFP4", "IQ1_M"):
                    at = {"Q2_K": 80, "Q3_K": 108, "Q6_K": 208}.get(kind, 0)
                    blocks[:, at:at + 2] = np.frombuffer(np.float16(0.03).tobytes(), np.uint8)
                    if kind in ("Q2_K", "Q4_1", "Q5_1", "Q4_K", "Q5_K"):
                        at = {"Q2_K": 82, "Q4_1": 2, "Q5_1": 2}.get(kind, 2)
                        blocks[:, at:at + 2] = np.frombuffer(np.float16(0.01).tobytes(), np.uint8)
                elif kind == "IQ1_M":
                    blocks[:, 49] &= 0x3F
                    blocks[:, 51] &= 0x3F
                    blocks[:, 53] &= 0x3F
                    blocks[:, 55] &= 0x3F
                raw = blocks.reshape(2, -1)
                name = "blk.%d.ssm_norm.weight" % i
                writer.add_tensor(name, raw, raw_dtype=Q[kind])
                want[name] = quants.dequantize(raw.reshape(-1), Q[kind]).astype(np.float32).ravel()
            for name, values, k in experts(2):
                writer.add_tensor(name, quants.quantize(values, k), raw_dtype=k)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            rc, log = run_pack(source, root / "pack", "--compat-bf16")
            self.assertEqual(rc, 0, log)
            rows = read_index(root / "pack" / "index.txt")
            dense = (root / "pack" / "dense.bin").read_bytes()
            for name, values in want.items():
                with self.subTest(name=name):
                    np.testing.assert_array_equal(stored(rows, dense, name, "<u4"), values.view(np.uint32))


# ---- split artifacts: Unsloth's UD-Q4_K_XL in miniature.  Shard 1 holds the metadata and no tensor; shard 2 the
# routers, layer 0 and layer 1's down; shard 3 layer 1's gate and up (a shard boundary inside a layer, like its
# layer 11); shard 4 one float tensor.  4 experts of 32 x 32, Q8_0 and F32.
N_EXPERT = 4


def expert(seed, shape):
    return np.random.default_rng(seed).standard_normal((N_EXPERT, *shape)).astype(np.float32)


def split_model(root, name="model", split_layer=True, dup=False, split_no=None, gate1=None, seed=0):
    """Writes the 4 shards; returns their paths."""
    gate1 = Q.Q8_0 if gate1 is None else gate1
    gu, dn = (32, 32), (32, 32)
    router = [(f"blk.{l}.ffn_gate_inp.weight", np.full((N_EXPERT, 32), 0.5, np.float32), Q.F32) for l in (0, 1)]
    l0 = [(f"blk.0.ffn_{r}_exps.weight", expert(seed + 10 + i, gu if r != "down" else dn), Q.Q8_0)
          for i, r in enumerate(("gate", "up", "down"))]
    l1_gu = [("blk.1.ffn_gate_exps.weight", expert(seed + 20, gu), gate1),
             ("blk.1.ffn_up_exps.weight", expert(seed + 21, gu), Q.Q8_0)]
    l1_d = [("blk.1.ffn_down_exps.weight", expert(seed + 22, dn), Q.F32)]
    shards = [[], router + l0 + (l1_d if split_layer else []), l1_gu + ([] if split_layer else l1_d),
              [("output_norm.weight", np.ones(32, np.float32), Q.F32)]]
    if dup:
        shards[3].append(l1_gu[1])
    total = sum(len(s) for s in shards)
    paths = []
    for i, tensors in enumerate(shards):
        p = root / f"{name}-{i + 1:05d}-of-00004.gguf"
        no = split_no.get(i, i) if split_no else i
        write_gguf(p, tensors, split=(no, 4, total), arch=i == 0)
        paths.append(p)
    return paths


def where(paths):
    """Every tensor of the shards: name -> (shard path, absolute offset, bytes)."""
    out = {}
    for p in paths:
        g = gguf_reader.GGUFFile(p)
        for t in g.tensors:
            out[t.name] = (p, g.data_start + t.offset, t.expected_bytes())
    return out


def expected_experts(paths):
    """experts.bin from first principles: per layer, per expert, gate | up | down slices."""
    found, parts = where(paths), []
    for l in (0, 1):
        roles = []
        for r in ("gate", "up", "down"):
            p, at, n = found[f"blk.{l}.ffn_{r}_exps.weight"]
            with open(p, "rb") as f:
                f.seek(at)
                roles.append(np.frombuffer(f.read(n), np.uint8).reshape(N_EXPERT, -1))
        parts.append(np.concatenate(roles, axis=1).tobytes())
    return b"".join(parts)


def interrupt(pack, keep, want_bytes=None):
    """A finished experts.bin made a packing stopped after `keep` layers (and part of the next): experts.bin.tmp, its note."""
    text = (pack / "native_experts.txt").read_text()
    side = json.loads((pack / "experts.bin.src.json").read_text())
    rows = [ln.split() for ln in text.splitlines()[1:]]
    (pack / "experts.bin.src.json").unlink()
    (pack / "experts.bin").rename(pack / "experts.bin.tmp")
    with open(pack / "experts.bin.tmp", "r+b") as f:
        f.truncate(int(rows[keep][3]) if keep < len(rows) else side["bytes"])
    if want_bytes is not None:
        side["bytes"] = want_bytes
    (pack / "experts.bin.tmp.json").write_text(json.dumps({"want": side, "layers": keep}))
    return int(rows[keep][3])


class SplitArtifactTests(unittest.TestCase):
    def test_four_shards_and_a_layer_split_per_role(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            paths = split_model(root)
            rc, log = run_pack(paths[0], root / "pack", "--experts-bin")
            self.assertEqual(rc, 0, log)
            text = (root / "pack" / "native_experts.txt").read_text()
            head, line0, line1 = text.splitlines()
            self.assertTrue(head.startswith("# strata native experts v4:"), head)
            self.assertIn("(n_expert 4,", head)
            s2, s3 = paths[1].name, paths[2].name
            self.assertEqual(line0.split()[8:], [s2])
            self.assertEqual(line1.split()[8:], [f"{s3},{s3},{s2}"])
            # every role's offset is absolute in ITS shard: shard 3's data_start for gate/up, shard 2's for down
            found = where(paths)
            for line, l in ((line0, 0), (line1, 1)):
                f = line.split()
                for r, role in enumerate(("gate", "up", "down")):
                    self.assertEqual(int(f[5 + r]), found[f"blk.{l}.ffn_{role}_exps.weight"][1])
            self.assertEqual((root / "pack" / "experts.bin").read_bytes(), expected_experts(paths))
            side = json.loads((root / "pack" / "experts.bin.src.json").read_text())
            self.assertEqual([s["name"] for s in side["shards"]], [p.name for p in paths])
            self.assertFalse(list((root / "pack").glob("*.tmp")))
            # the index: routers as BF16, nothing of the experts
            rows = read_index(root / "pack" / "index.txt")
            self.assertNotIn("blk.1.ffn_gate_exps.weight", rows)
            self.assertEqual(rows["blk.1.ffn_gate_inp.weight"][2], "4")

    def test_unsplit_layers_keep_the_v3_file(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            paths = split_model(root, split_layer=False)
            rc, log = run_pack(paths[0], root / "pack")
            self.assertEqual(rc, 0, log)
            head, line0, line1 = (root / "pack" / "native_experts.txt").read_text().splitlines()
            self.assertTrue(head.startswith("# strata native experts v3: layer gu_type d_type offset blob_bytes "
                                            "gate_off up_off down_off [shard] (n_expert 4, total "), head)
            self.assertEqual(line1.split()[8:], [paths[2].name])

    def test_shards_that_do_not_make_one_model_are_refused(self):
        cases = {"missing": ({}, "missing model shards"), "duplicate": ({"dup": True}, "duplicate tensor blk.1.ffn_up_exps.weight"),
                 "another split": ({"split_no": {2: 1}}, "does not declare itself shard 3 of 4"), "truncated": ({}, "ends past the end of the file")}
        for what, (kw, said) in cases.items():
            with self.subTest(what), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                paths = split_model(Path(tmp), **kw)
                if what == "missing":
                    paths[3].unlink()
                if what == "truncated":
                    paths[2].write_bytes(paths[2].read_bytes()[:-64])
                rc, log = run_pack(paths[0], Path(tmp) / "pack")
                self.assertEqual(rc, 1)
                self.assertIn(said, log)

    def test_wrong_type_or_shape_leaves_the_pack_alone(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            paths = split_model(root, gate1=Q.F32)            # layer 1: gate F32, up Q8_0
            pack = root / "pack"
            pack.mkdir()
            (pack / "native_experts.txt").write_text("previous pack")
            rc, log = run_pack(paths[0], pack)
            self.assertEqual(rc, 1)
            self.assertIn("layer 1: gate and up differ in type", log)
            self.assertEqual((pack / "native_experts.txt").read_text(), "previous pack")
            self.assertFalse((pack / "dense.bin").exists())

    def test_interrupted_pack_continues_at_the_next_layer(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            paths = split_model(root)
            pack = root / "pack"
            rc, log = run_pack(paths[0], pack, "--experts-bin")
            self.assertEqual(rc, 0, log)
            interrupt(pack, 1)
            with open(pack / "experts.bin.tmp", "ab") as f:      # a partial write after the recorded layer is cut off
                f.write(b"garbage")
            rc, log = run_pack(paths[0], pack, "--experts-bin")
            self.assertEqual(rc, 0, log)
            self.assertIn("keeping its first 1 of 2 layers and continuing with layer 1", log)
            want = expected_experts(paths)
            self.assertEqual((pack / "experts.bin").read_bytes(), want)
            self.assertFalse((pack / "experts.bin.tmp").exists())
            self.assertFalse((pack / "experts.bin.tmp.json").exists())
            self.assertEqual(json.loads((pack / "experts.bin.src.json").read_text())["bytes"], len(want))

    def test_interrupted_pack_of_another_model_is_not_continued(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "b").mkdir()
            other = split_model(root / "a", name="other", seed=100)
            paths = split_model(root / "b")
            pack = root / "pack"
            rc, log = run_pack(other[0], pack, "--experts-bin")
            self.assertEqual(rc, 0, log)
            interrupt(pack, 1)
            rc, log = run_pack(paths[0], pack, "--experts-bin")          # the same geometry, other weights
            self.assertEqual(rc, 0, log)
            self.assertIn("cannot be continued: starting it again", log)
            self.assertEqual((pack / "experts.bin").read_bytes(), expected_experts(paths))

    def test_a_kept_layer_that_no_longer_matches_is_not_trusted(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            paths = split_model(root)
            pack = root / "pack"
            rc, log = run_pack(paths[0], pack, "--experts-bin")
            self.assertEqual(rc, 0, log)
            interrupt(pack, 1)
            data = bytearray((pack / "experts.bin.tmp").read_bytes())
            data[0] ^= 0xFF                                               # the disk lost a bit
            (pack / "experts.bin.tmp").write_bytes(bytes(data))
            rc, log = run_pack(paths[0], pack, "--experts-bin")
            self.assertEqual(rc, 0, log)
            self.assertIn("cannot be continued", log)
            self.assertEqual((pack / "experts.bin").read_bytes(), expected_experts(paths))

    def test_stale_same_size_experts_bin(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "b").mkdir()
            other = split_model(root / "a", name="other", seed=100)
            paths = split_model(root / "b")
            pack = root / "pack"
            rc, log = run_pack(other[0], pack, "--experts-bin")    # another model, the same geometry
            self.assertEqual(rc, 0, log)
            stale = (pack / "experts.bin").read_bytes()
            want = expected_experts(paths)
            self.assertEqual(len(stale), len(want))
            self.assertNotEqual(stale, want)
            # without --experts-bin the engine would read it: refused, nothing rewritten
            rc, log = run_pack(paths[0], pack)
            self.assertEqual(rc, 1)
            self.assertIn("another source", log)
            self.assertEqual((pack / "experts.bin").read_bytes(), stale)
            # with it: rewritten, not reused by its size
            rc, log = run_pack(paths[0], pack, "--experts-bin")
            self.assertEqual(rc, 0, log)
            self.assertEqual((pack / "experts.bin").read_bytes(), want)
            # and now reused
            rc, log = run_pack(paths[0], pack, "--experts-bin")
            self.assertIn("not rewritten", log)
            # an experts.bin without its sidecar (an older packer) is rewritten too
            (pack / "experts.bin.src.json").unlink()
            (pack / "experts.bin").write_bytes(stale)
            rc, log = run_pack(paths[0], pack, "--experts-bin")
            self.assertEqual((pack / "experts.bin").read_bytes(), want)


class HadamardFileTests(unittest.TestCase):
    """prism.hadamard metadata -> hadamard.txt beside native_experts.txt v5 (the rules themselves: strata-prepare's tests)."""

    def model(self, root, **over):
        writer = GGUFWriter(root / "model.gguf", "qwen4exp")
        writer.add_uint32("prism.hadamard.version", 1)
        writer.add_uint32("prism.hadamard.block_size", 32)
        writer.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
        writer.add_string("prism.hadamard.axis", "input-last-dimension")
        writer.add_string("prism.hadamard.sign_mode", over.get("mode", "identity"))
        writer.add_array("prism.hadamard.weight_names", ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"])
        for name, values, k in experts(2):
            writer.add_tensor(name, quants.quantize(values, k), raw_dtype=k)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return root / "model.gguf"

    def test_hadamard_txt_and_a_v5_table(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rc, log = run_pack(self.model(Path(tmp)), Path(tmp) / "pack")
            self.assertEqual(rc, 0, log)
            self.assertIn("prism.hadamard: 1 layer(s) of Hadamard-folded experts (block 32, identity signs)", log)
            self.assertEqual((Path(tmp) / "pack" / "hadamard.txt").read_text().splitlines()[1:], ["block 32", "layer 0 1 1 0"])
            self.assertTrue((Path(tmp) / "pack" / "native_experts.txt").read_text().startswith("# strata native experts v5:"))

    def test_a_refusal_writes_nothing(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rc, log = run_pack(self.model(Path(tmp), mode="random"), Path(tmp) / "pack")
            self.assertEqual(rc, 1)
            self.assertIn("prism.hadamard: unsupported prism.hadamard.sign_mode 'random'", log)
            self.assertFalse((Path(tmp) / "pack" / "native_experts.txt").exists())
            self.assertFalse((Path(tmp) / "pack" / "hadamard.txt").exists())


class TokenizerTests(unittest.TestCase):
    """The pack's tokenizer/ (bin/strata-prepare tokenizer, also run by iq-pack when the pack has none)."""

    def test_vocab_merges_and_template(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            writer = GGUFWriter(root / "model.gguf", "qwen4exp")
            writer.add_string("tokenizer.ggml.model", "gpt2")
            writer.add_string("tokenizer.ggml.pre", "qwen4")
            writer.add_array("tokenizer.ggml.tokens", ["a", "b", "ab", "é\"", "<|im_end|>"])
            writer.add_array("tokenizer.ggml.merges", ["a b", "ab é\"", "a b"])
            writer.add_array("tokenizer.ggml.token_type", [1, 1, 1, 1, 3])
            writer.add_uint32("tokenizer.ggml.eos_token_id", 4)
            writer.add_string("tokenizer.chat_template", "{{ x }}\n")
            for name, values, k in experts(2):
                writer.add_tensor(name, quants.quantize(values, k), raw_dtype=k)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            env = {k: v for k, v in os.environ.items() if k != "STRATA_EXIT_WITH_PARENT"}
            r = subprocess.run([str(native_helpers.program("prepare")), "iq-pack", "--gguf", str(root / "model.gguf"), "--out", str(root / "pack")],
                               capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("tokenizer/: vocab 5, merges 2, pre qwen4, specials {'tokenizer.ggml.eos_token_id': 4}", r.stdout)
            tok = root / "pack" / "tokenizer"
            self.assertEqual((tok / "vocab.json").read_text(encoding="utf-8"), '{"a": 0, "b": 1, "ab": 2, "é\\"": 3, "<|im_end|>": 4}')
            self.assertEqual((tok / "merges.txt").read_text(encoding="utf-8"), 'ab é"\na b')    # a repeated merge keeps its last rank
            self.assertEqual((tok / "token_type.json").read_text(), "[1, 1, 1, 1, 3]")
            cfg = json.loads((tok / "tokenizer.json").read_text(encoding="utf-8"))
            self.assertEqual((cfg["pre"], cfg["ignore_merges"], cfg["n_merges"], cfg["special_ids"]), ("qwen4", True, 2, {"tokenizer.ggml.eos_token_id": 4}))
            self.assertEqual((tok / "chat_template.jinja").read_text(encoding="utf-8"), "{{ x }}\n")
            shutil.rmtree(tok)
            r = subprocess.run([str(native_helpers.program("prepare")), "tokenizer", "--gguf", str(root / "model.gguf"), "--out", str(root / "pack")],
                               capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((tok / "vocab.json").is_file())


if __name__ == "__main__":
    unittest.main()
