#!/usr/bin/env python3
"""bin/strata-prepare dflash2-pack and dflash2-selector: the DFlash2 drafter's runtime file from a small synthetic checkpoint (a .safetensors file written
by hand). The helpers here (CFG, tensors, write_safetensors, pack) also make the checkpoint and the packs of the drafting tests.

    python tools/test_dflash2_pack.py
"""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from strata_control import native_helpers  # noqa: E402

L, H, INTER, HEADS, KV, HD, RANK, VOCAB = 2, 64, 96, 2, 1, 32, 32, 128
CFG = {"num_hidden_layers": L, "hidden_size": H, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD,
       "intermediate_size": INTER, "sliding_window": 128, "rope_parameters": {"rope_theta": 1000000.0}, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
       "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 7, "selector_rank": RANK, "selector_top_k": 4,
                         "target_layer_ids": [1, 2, 3]}}


def bf16(a):
    """float32 -> BF16 bytes by truncation (what torch's .to(bfloat16) does for these values up to rounding; the test only needs a valid BF16 file)."""
    return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def tensors():
    rng = np.random.default_rng(7)
    r = lambda *shape: rng.standard_normal(shape).astype(np.float32) * 0.1
    t = {"fc.weight": r(H, H * 3), "hidden_norm.weight": r(H), "norm.weight": r(H)}
    for l in range(L):
        p = "layers.%d." % l
        t[p + "self_attn.q_proj.weight"] = r(HEADS * HD, H)
        t[p + "self_attn.k_proj.weight"] = r(KV * HD, H)
        t[p + "self_attn.v_proj.weight"] = r(KV * HD, H)
        t[p + "self_attn.o_proj.weight"] = r(H, HEADS * HD)
        t[p + "mlp.gate_proj.weight"] = r(INTER, H)
        t[p + "mlp.up_proj.weight"] = r(INTER, H)
        t[p + "mlp.down_proj.weight"] = r(H, INTER)
        t[p + "attention_conv.kernel_projection.weight"] = r(32, H)
        t[p + "mlp_conv.kernel_projection.weight"] = r(32, H)
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            t[p + n + ".weight"] = r(HD if "_norm" in n else H)
        t[p + "attention_conv.base_kernel"] = r(2, 16)
        t[p + "mlp_conv.base_kernel"] = r(2, 16)
    t["candidate_selector.hidden_projection.weight"] = r(RANK, H)
    t["candidate_selector.predecessor_codebook"] = r(VOCAB, RANK)
    t["candidate_selector.successor_codebook"] = r(VOCAB, RANK)
    return t


def write_safetensors(path, arrays):
    """A BF16 safetensors file written by hand (the format is documented: u64 header length, JSON header, raw data)."""
    header, blobs, at = {}, [], 0
    for name, a in arrays.items():
        data = bf16(a).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [at, at + len(data)]}
        blobs.append(data)
        at += len(data)
    js = json.dumps(header).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(js)) + js + b"".join(blobs))


def prepare(*args) -> subprocess.CompletedProcess:
    """One command of bin/strata-prepare."""
    return subprocess.run([str(native_helpers.program("prepare")), *map(str, args)], capture_output=True, text=True)


def pack(model, config, out, *flags) -> int:
    """The pack of a checkpoint (`flags`: --q4_0, --q4_0-selector); its size."""
    done = prepare("dflash2-pack", model, config, out, *flags)
    if done.returncode != 0:
        raise RuntimeError(done.stderr)
    return Path(out).stat().st_size


def widened(a):
    """The BF16 values of the file, as float32."""
    return (bf16(a).astype(np.uint32) << 16).view(np.float32)


def q8_0(w):
    """ggml Q8_0 of float32 [rows, cols]: d = amax / 127 as fp16, the codes round(x / d) to the nearest even."""
    rows, cols = w.shape
    b = w.reshape(rows, cols // 32, 32)
    d = np.abs(b).max(axis=-1) / np.float32(127.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    out = np.empty((rows, cols // 32, 34), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = np.rint(b * inv[..., None]).astype(np.int8).view(np.uint8)
    return out.tobytes()


def table(blob: bytes) -> tuple[dict, int, list]:
    """A pack's tensors {name: (dtype, rows, cols, offset, bytes)}, where its data starts, and its cfg lines."""
    n = struct.unpack("<I", blob[8:12])[0]
    rows, cfg = {}, []
    for line in blob[12:12 + n].decode().split("\n"):
        w = line.split()
        if w and w[0] == "t":
            rows[w[1]] = (w[2], int(w[3]), int(w[4]), int(w[5]), int(w[6]))
        elif w and w[0] == "cfg":
            cfg.append(line)
    return rows, 12 + n, cfg


class Packs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.arrays = tensors()
        cls.model, cls.config = cls.dir / "model.safetensors", cls.dir / "config.json"
        write_safetensors(cls.model, cls.arrays)
        cls.config.write_text(json.dumps(CFG))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def pack(self, name, *flags) -> bytes:
        pack(self.model, self.config, self.dir / name, *flags)
        return (self.dir / name).read_bytes()

    def test_the_file_has_the_header_the_engine_reads(self):
        done = prepare("dflash2-pack", self.model, self.config, self.dir / "out.pack")
        self.assertEqual(done.returncode, 0, done.stderr)
        data = (self.dir / "out.pack").read_bytes()
        self.assertEqual(data[:4], b"DF2P")
        version, index_len = struct.unpack("<II", data[4:12])
        self.assertEqual(version, 1)
        self.assertEqual((12 + index_len) % 4096, 0, "the data starts on a 4096 multiple")
        rows, base, cfg = table(data)
        self.assertIn("cfg hidden %d" % H, cfg)
        self.assertIn("cfg taps 1,2,3", cfg)
        self.assertIn("cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744", cfg)
        self.assertIn("end", [l.strip() for l in data[12:base].decode().splitlines()])
        self.assertEqual(len(rows), 3 + 15 * L + 3)
        self.assertEqual(rows["hidden_norm.weight"][:3], ("f32", H, 1))
        self.assertEqual(rows["candidate_selector.successor_codebook"][0], "bf16")
        self.assertTrue(all(r[3] % 256 == 0 for r in rows.values()))
        last = max(rows.values(), key=lambda r: r[3])
        self.assertEqual(len(data), base + last[3] + last[4])
        self.assertIn("wrote %s: %d tensors, %.1f MB" % (self.dir / "out.pack", len(rows), len(data) / 1e6), done.stdout)

    def test_a_matrix_is_ggml_q8_0_of_the_widened_values_and_a_codebook_its_own_bytes(self):
        data = self.pack("q8.pack")
        rows, base, _ = table(data)
        dtype, _rows, _cols, off, nbytes = rows["fc.weight"]
        self.assertEqual(dtype, "q8_0")
        self.assertEqual(data[base + off: base + off + nbytes], q8_0(widened(self.arrays["fc.weight"])))
        _dtype, _rows, _cols, off, nbytes = rows["candidate_selector.predecessor_codebook"]
        self.assertEqual(data[base + off: base + off + nbytes], bf16(self.arrays["candidate_selector.predecessor_codebook"]).tobytes())

    def test_q4_0_blocks_are_ggml_q4_0_and_only_the_matrices_change(self):
        d8, d4 = self.pack("q8b.pack"), self.pack("q4.pack", "--q4_0")
        (t8, b8, _), (t4, b4, _) = table(d8), table(d4)
        self.assertEqual(set(t8), set(t4))
        for name, r in t4.items():
            if t8[name][0] == "q8_0":
                self.assertEqual(r[0], "q4_0", name)
                self.assertEqual(r[4], r[1] * r[2] // 32 * 18, name)
            else:   # norms, conv kernels and the codebooks are byte for byte the same
                self.assertEqual(d4[b4 + r[3]: b4 + r[3] + r[4]], d8[b8 + t8[name][3]: b8 + t8[name][3] + t8[name][4]], name)
        # one matrix: dequantize the blocks and check the error is within one step of each block scale (the +8 end is clamped to 7)
        w = widened(self.arrays["fc.weight"])
        r = t4["fc.weight"]
        blocks = np.frombuffer(d4[b4 + r[3]: b4 + r[3] + r[4]], np.uint8).reshape(w.shape[0], w.shape[1] // 32, 18)
        d = blocks[..., :2].copy().view(np.float16)[..., 0].astype(np.float32)
        q = np.concatenate([blocks[..., 2:] & 15, blocks[..., 2:] >> 4], axis=-1).astype(np.float32) - 8
        deq = (q * d[..., None]).reshape(w.shape)
        step = np.abs(d)[..., None].repeat(32, -1).reshape(w.shape)
        self.assertTrue(np.all(np.abs(deq - w) <= 1.01 * step + 1e-6))

    def test_the_converted_selector_is_the_pack_made_with_it(self):
        q4 = self.dir / "q4c.pack"
        pack(self.model, self.config, q4, "--q4_0")
        done = prepare("dflash2-selector", q4, self.dir / "converted.pack")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.dir / "converted.pack").read_bytes(), self.pack("direct.pack", "--q4_0-selector"))
        self.assertEqual(table(self.dir.joinpath("converted.pack").read_bytes())[0]["candidate_selector.successor_codebook"][0], "q4_0")
        again = prepare("dflash2-selector", self.dir / "converted.pack", self.dir / "twice.pack")
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("candidate_selector.predecessor_codebook is already q4_0", again.stderr)

    def test_a_refused_checkpoint_leaves_no_file(self):
        config = self.dir / "short.json"
        config.write_text(json.dumps({**CFG, "dflash_config": {k: v for k, v in CFG["dflash_config"].items() if k != "selector_rank"}}))
        done = prepare("dflash2-pack", self.model, config, self.dir / "refused.pack")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("selector_rank", done.stderr)
        self.assertFalse((self.dir / "refused.pack").exists())


if __name__ == "__main__":
    unittest.main()
