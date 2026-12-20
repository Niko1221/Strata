"""tools/evolution/test_dense_to_moe_gguf.py - the exactness proof for dense_to_moe_gguf.

    py -m pytest tools/evolution/test_dense_to_moe_gguf.py
    py tools/evolution/test_dense_to_moe_gguf.py

What is proven here:
  * the header round trip: every metadata record outside the three expert keys, and every non-FFN
    tensor, is byte-identical;
  * the split is lossless: concatenating the expert slices (the down slices divided by E) rebuilds
    the dense tensors exactly;
  * the engine's routing math (softmax over all experts, stable top-k with ties by index, the
    renormalisation with the 2**-14 floor, read from engine/src/kernels/cuda/router_top10.cu) on
    the written router gives exactly 1/E per expert for E = 1, 2, 4;
  * the MoE forward (weights * expert outputs, combined in double as moe_combine_kernel does)
    equals the dense forward in exactly the same floating-point summation order, bit for bit;
  * for dyadic weights every product and partial sum is exact in F32, so the weighted expert sum
    equals a flat dense summation too (the strongest form of "the same float sum order");
  * a non-divisible intermediate size (the tail takes the remainder, the rest is zero-padded);
  * E = 1 is a pure rename for any tensor type, and E > 1 refuses a quantized FFN.

The engine itself is not run here: loading and generating with the expertified model is
unverified by this file.
"""
from __future__ import annotations

import math
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dense_to_moe_gguf as d2m  # noqa: E402

F32, F16, BF16, Q8_0 = 0, 1, 30, 8
Q4_K, Q5_K, Q6_K, Q2_K = 12, 13, 14, 10
_META_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


# ------------------------------------------------------------------------------------- a tiny GGUF writer

def _string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, type_id: int, value) -> bytes:
    out = _string(key) + struct.pack("<I", type_id)
    if type_id == 8:
        return out + _string(value)
    if type_id == 9:
        elem_type, items = value
        out += struct.pack("<IQ", elem_type, len(items))
        for item in items:
            out += _string(item) if elem_type == 8 else struct.pack("<" + _META_FMT[elem_type], item)
        return out
    return out + struct.pack("<" + _META_FMT[type_id], value)


def write_gguf(path: Path, metadata: list, tensors: list, alignment: int = 32) -> None:
    """A GGUF v3 file.  metadata: (key, type_id, value); tensors: (name, dims, type_id, data)."""
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, type_id, value in metadata:
        header += _kv(key, type_id, value)
    cursor = 0
    for name, dims, type_id, data in tensors:
        header += _string(name) + struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", type_id, cursor)
        cursor += (len(data) + alignment - 1) // alignment * alignment
    header += b"\x00" * ((len(header) + alignment - 1) // alignment * alignment - len(header))
    with path.open("wb") as f:
        f.write(header)
        for _name, _dims, _type, data in tensors:
            f.write(data)
            f.write(b"\x00" * ((len(data) + alignment - 1) // alignment * alignment - len(data)))


def read_tensor(path: Path, name: str) -> tuple[list[int], int, bytes]:
    hdr = d2m.GgufHeader(path)
    for t in hdr.tensors:
        if t.name == name:
            with path.open("rb") as f:
                f.seek(hdr.data_start + t.offset)
                return t.dims, t.type_id, f.read(t.nbytes())
    raise KeyError(name)


def tensor_floats(path: Path, name: str) -> tuple[list[int], list[float]]:
    dims, type_id, raw = read_tensor(path, name)
    return dims, d2m._decode_floats(raw, type_id)


def _f32_bytes(values) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _metadata(n_embd: int = 8, layers: int = 2) -> list:
    return [
        ("general.architecture", 8, "testmoe"),
        ("general.name", 8, "tiny-dense"),
        ("general.alignment", 4, 32),
        ("testmoe.block_count", 4, layers),
        ("testmoe.embedding_length", 4, n_embd),
        ("testmoe.note_float", 6, 1.5),
        ("testmoe.note_bool", 7, True),
        ("testmoe.note_int64", 11, 2 ** 40 + 3),
        ("testmoe.note_array", 9, (5, [1, -2, 3])),
        ("tokenizer.ggml.tokens", 9, (8, ["a", "b", "c"])),
    ]


_DYADIC = [0.5, 0.25, -0.5, 1.0, -1.0, 2.0, 0.125, -0.25]


def _dense_tensors(n_embd: int = 8, n_ff: int = 12, layers: int = 2, seed: int = 1,
                   dyadic: bool = False, ffn_type: int = F32) -> list:
    rng = random.Random(seed)

    def make(n: int) -> list[float]:
        return [rng.choice(_DYADIC) if dyadic else rng.uniform(-1.0, 1.0) for _ in range(n)]

    def encode(values: list[float], type_id: int) -> bytes:
        return d2m._encode_floats(values, type_id)

    tensors = [
        ("token_embd.weight", [n_embd, 5], F32, _f32_bytes(make(n_embd * 5))),
        ("output_norm.weight", [n_embd], F32, _f32_bytes(make(n_embd))),
        ("output.weight", [n_embd, 5], F32, _f32_bytes(make(n_embd * 5))),
    ]
    for layer in range(layers):
        tensors += [
            (f"blk.{layer}.attn_norm.weight", [n_embd], F32, _f32_bytes(make(n_embd))),
            (f"blk.{layer}.ffn_norm.weight", [n_embd], F32, _f32_bytes(make(n_embd))),
            (f"blk.{layer}.attn_q.weight", [n_embd, n_embd], F32, _f32_bytes(make(n_embd * n_embd))),
            (f"blk.{layer}.ffn_gate.weight", [n_embd, n_ff], ffn_type, encode(make(n_embd * n_ff), ffn_type)),
            (f"blk.{layer}.ffn_up.weight", [n_embd, n_ff], ffn_type, encode(make(n_embd * n_ff), ffn_type)),
            (f"blk.{layer}.ffn_down.weight", [n_ff, n_embd], ffn_type, encode(make(n_ff * n_embd), ffn_type)),
        ]
    return tensors


# ------------------------------------------------------------------------------------- quantized fixtures

def _q8_0_blocks(n: int, seed: int) -> bytes:
    rng = random.Random(seed)
    out = bytearray()
    for _ in range(n):
        d = rng.choice([0.5, 0.25, 0.125, 0.0625])
        out += struct.pack("<e", d) + struct.pack("<32b", *[rng.randint(-127, 127) for _ in range(32)])
    return bytes(out)


def _k_blocks(type_id: int, n: int, seed: int) -> bytes:
    """Valid Q4_K / Q5_K / Q6_K blocks: a small f16 scale, random scales and payload."""
    rng = random.Random(seed)
    out = bytearray()
    for _ in range(n):
        if type_id == Q4_K:
            out += struct.pack("<2e", 0.5, 0.25) + bytes(rng.randrange(64) for _ in range(12))
            out += bytes(rng.randrange(256) for _ in range(128))
        elif type_id == Q5_K:
            out += struct.pack("<2e", 0.5, 0.25) + bytes(rng.randrange(64) for _ in range(12))
            out += bytes(rng.randrange(256) for _ in range(32))
            out += bytes(rng.randrange(256) for _ in range(128))
        else:
            out += bytes(rng.randrange(256) for _ in range(128))
            out += bytes(rng.randrange(256) for _ in range(64))
            out += struct.pack("<16b", *[rng.randint(-8, 8) for _ in range(16)])
            out += struct.pack("<e", 0.25)
    return bytes(out)


def _quant_ffn_tensors(n_embd: int, n_ff: int, type_id: int, seed: int = 3) -> list:
    """Dense gate/up/down of one layer, all of the quantized `type_id`."""

    def make(dims: list[int], salt: int) -> bytes:
        nb = d2m.ggml_nbytes(type_id, dims) // d2m.GGML_TYPES[type_id][2]
        if type_id == Q8_0:
            return _q8_0_blocks(nb, seed + salt)
        if type_id in (Q4_K, Q5_K, Q6_K):
            return _k_blocks(type_id, nb, seed + salt)
        return random.Random(seed + salt).randbytes(nb * d2m.GGML_TYPES[type_id][2])

    return [
        ("blk.0.ffn_gate.weight", [n_embd, n_ff], type_id, make([n_embd, n_ff], 1)),
        ("blk.0.ffn_up.weight", [n_embd, n_ff], type_id, make([n_embd, n_ff], 2)),
        ("blk.0.ffn_down.weight", [n_ff, n_embd], type_id, make([n_ff, n_embd], 3)),
    ]


# ------------------------------------------------------------------------------------- float32 emulation

def f32(v: float) -> float:
    """v rounded to float32 (the engine's accumulators are float32)."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def ulp32(v: float) -> float:
    v = abs(v)
    if v == 0.0:
        return 2.0 ** -149
    return 2.0 ** (math.floor(math.log2(v)) - 23)


def silu(v: float) -> float:
    if v < -700.0:          # exp(-v) would overflow; the engine's float exp gives inf, so the result is 0
        return 0.0
    return v / (1.0 + math.exp(-v))


def dot_f32(row: list[float], x: list[float]) -> float:
    acc = 0.0
    for a, b in zip(row, x):
        acc = f32(acc + f32(a * b))
    return acc


def engine_topk(logits: list[float], k: int) -> tuple[list[int], list[float]]:
    """router_top10.cu: softmax over ALL experts (double), stable top-k (ties by index), renormalise."""
    mx = max(logits)
    ex = [math.exp(l - mx) for l in logits]
    total = 0.0
    for v in ex:
        total += v
    inv = f32(1.0 / total)
    p = [f32(v * inv) for v in ex]
    order = sorted(range(len(p)), key=lambda e: (-p[e], e))[:k]
    chosen = [p[e] for e in order]
    s = 0.0
    for w in chosen:
        s += w
    scale = max(s, 6.103515625e-05)
    return order, [f32(w / scale) for w in chosen]


def _expert_rows(values: list[float], width: int, rows: int, experts: int, expert: int) -> list[list[float]]:
    """One expert of a [width, rows, E] stack (gate/up): rows matrices of `width`."""
    base = expert * rows * width
    return [values[base + r * width: base + (r + 1) * width] for r in range(rows)]


def _expert_down_rows(values: list[float], width: int, rows: int, experts: int, expert: int) -> list[list[float]]:
    """One expert of a [rows, width, E] stack (down): width matrices of `rows`."""
    base = expert * rows * width
    return [values[base + j * rows: base + (j + 1) * rows] for j in range(width)]


def moe_forward(path: Path, x: list[float], layer: int, experts: int, sizes: list[int]) -> list[float]:
    """The engine's MoE forward for one token: uniform router weights times each expert's output."""
    n = len(x)
    stack = sizes[-1]
    _, gate = tensor_floats(path, f"blk.{layer}.ffn_gate_exps.weight")
    _, up = tensor_floats(path, f"blk.{layer}.ffn_up_exps.weight")
    _, down = tensor_floats(path, f"blk.{layer}.ffn_down_exps.weight")
    _, router = tensor_floats(path, f"blk.{layer}.ffn_gate_inp.weight")
    logits = [dot_f32(router[e * n:(e + 1) * n], x) for e in range(experts)]
    ids, weights = engine_topk(logits, experts)
    parts = []
    for e in ids:
        g = _expert_rows(gate, n, stack, experts, e)
        u = _expert_rows(up, n, stack, experts, e)
        d = _expert_down_rows(down, n, stack, experts, e)
        h = [f32(silu(dot_f32(g[o], x)) * dot_f32(u[o], x)) for o in range(stack)]
        part = []
        for j in range(n):
            acc = 0.0
            for m in range(stack):
                acc = f32(acc + f32(d[j][m] * h[m]))
            part.append(acc)
        parts.append(part)
    return [f32(sum(weights[i] * parts[i][j] for i in range(experts))) for j in range(n)]


def dense_forward_values(x: list[float], gate: list[float], up: list[float], down: list[float],
                         sizes: list[int] | None) -> list[float]:
    """The dense FFN forward on tensor values.  sizes=None: one flat accumulation; sizes: slice-blocked."""
    n = len(x)
    ff = len(gate) // n
    gate_rows = [gate[o * n:(o + 1) * n] for o in range(ff)]
    up_rows = [up[o * n:(o + 1) * n] for o in range(ff)]
    down_rows = [down[j * ff:(j + 1) * ff] for j in range(n)]
    h = [f32(silu(dot_f32(gate_rows[o], x)) * dot_f32(up_rows[o], x)) for o in range(ff)]
    out = []
    for j in range(n):
        if sizes is None:
            acc = 0.0
            for m in range(ff):
                acc = f32(acc + f32(down_rows[j][m] * h[m]))
            out.append(acc)
            continue
        partials, start = [], 0
        for size in sizes:
            acc = 0.0
            for m in range(start, start + size):
                acc = f32(acc + f32(down_rows[j][m] * h[m]))
            partials.append(acc)
            start += size
        out.append(f32(sum(partials)))
    return out


def dense_forward(path: Path, x: list[float], layer: int, sizes: list[int] | None) -> list[float]:
    """The dense FFN forward of an F32/F16/BF16 FFN.  sizes=None: flat; sizes: the slice-blocked order."""
    _, gate = tensor_floats(path, f"blk.{layer}.ffn_gate.weight")
    _, up = tensor_floats(path, f"blk.{layer}.ffn_up.weight")
    _, down = tensor_floats(path, f"blk.{layer}.ffn_down.weight")
    return dense_forward_values(x, gate, up, down, sizes)


def dense_forward_fsum(path: Path, x: list[float], layer: int) -> list[tuple[float, float]]:
    """Per output row: the exactly rounded real down sum (math.fsum) and the textbook error bound."""
    n = len(x)
    _, gate = tensor_floats(path, f"blk.{layer}.ffn_gate.weight")
    _, up = tensor_floats(path, f"blk.{layer}.ffn_up.weight")
    _, down = tensor_floats(path, f"blk.{layer}.ffn_down.weight")
    ff = len(gate) // n
    gate_rows = [gate[o * n:(o + 1) * n] for o in range(ff)]
    up_rows = [up[o * n:(o + 1) * n] for o in range(ff)]
    down_rows = [down[j * ff:(j + 1) * ff] for j in range(n)]
    h = [f32(silu(dot_f32(gate_rows[o], x)) * dot_f32(up_rows[o], x)) for o in range(ff)]
    out = []
    for j in range(n):
        terms = [f32(down_rows[j][m] * h[m]) for m in range(ff)]
        scale = sum(abs(t) for t in terms)
        out.append((math.fsum(terms), ff * 2.0 ** -24 * max(scale, 1e-30)))
    return out


# ------------------------------------------------------------------------------------- the tests

class DenseToMoe(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.src = self.dir / "dense.gguf"
        write_gguf(self.src, _metadata(), _dense_tensors())

    def tearDown(self):
        self._tmp.cleanup()

    def expertify(self, experts: int, src: Path | None = None, name: str | None = None) -> tuple[Path, dict]:
        out = self.dir / (name or f"moe-e{experts}.gguf")
        summary = d2m.expertify(src or self.src, out, experts)
        return out, summary

    # ---- the slice arithmetic

    def test_slice_sizes_tail_takes_the_remainder(self):
        self.assertEqual(d2m.slice_sizes(10, 1), [10])
        self.assertEqual(d2m.slice_sizes(10, 2), [5, 5])
        self.assertEqual(d2m.slice_sizes(10, 3), [3, 3, 4])
        self.assertEqual(d2m.slice_sizes(10, 4), [2, 2, 2, 4])
        self.assertEqual(d2m.slice_sizes(12, 4), [3, 3, 3, 3])
        self.assertEqual(sum(d2m.slice_sizes(4096, 32)), 4096)
        self.assertEqual(d2m.slice_starts([2, 2, 2, 4]), [0, 2, 4, 6])
        with self.assertRaises(ValueError):
            d2m.slice_sizes(3, 4)
        with self.assertRaises(ValueError):
            d2m.slice_sizes(10, 0)

    # ---- everything outside the FFN

    def test_everything_outside_the_ffn_is_byte_identical(self):
        out, _ = self.expertify(4)
        src_h, out_h = d2m.GgufHeader(self.src), d2m.GgufHeader(out)
        changed = {"testmoe.expert_count", "testmoe.expert_used_count", "testmoe.expert_feed_forward_length"}
        src_records, out_records = dict(src_h.records), dict(out_h.records)
        for key, raw in src_records.items():
            if key not in changed:
                self.assertEqual(raw, out_records[key], key)
        self.assertEqual(set(out_records) - set(src_records), changed)
        self.assertEqual(out_h.values["testmoe.expert_count"], 4)
        self.assertEqual(out_h.values["testmoe.expert_used_count"], 4)
        self.assertEqual(out_h.values["testmoe.expert_feed_forward_length"], 3)
        ffn = {t.name for t in src_h.tensors if d2m.FFN_RE.match(t.name)}
        self.assertEqual(len(ffn), 2 * 3)
        out_names = {t.name for t in out_h.tensors}
        for name in ffn:
            self.assertNotIn(name, out_names)
        for t in src_h.tensors:
            if t.name in ffn:
                continue
            self.assertEqual(read_tensor(self.src, t.name)[2], read_tensor(out, t.name)[2], t.name)

    # ---- the split is lossless

    def test_the_split_is_lossless(self):
        n = 8
        for experts in (1, 2, 4):
            out, _ = self.expertify(experts)
            sizes = d2m.slice_sizes(12, experts)
            stack = sizes[-1]
            for layer in range(2):
                for role in ("gate", "up"):
                    dense = tensor_floats(self.src, f"blk.{layer}.ffn_{role}.weight")[1]
                    dims, exps = tensor_floats(out, f"blk.{layer}.ffn_{role}_exps.weight")
                    self.assertEqual(dims, [n, stack, experts])
                    rebuilt = []
                    for e, size in enumerate(sizes):
                        rebuilt += [v for row in _expert_rows(exps, n, stack, experts, e)[:size] for v in row]
                    self.assertEqual(rebuilt, dense, f"blk.{layer}.ffn_{role} E={experts}")
                dense = tensor_floats(self.src, f"blk.{layer}.ffn_down.weight")[1]
                dims, exps = tensor_floats(out, f"blk.{layer}.ffn_down_exps.weight")
                self.assertEqual(dims, [stack, n, experts])
                rebuilt = []
                for j in range(n):
                    row = []
                    for e, size in enumerate(sizes):
                        row += [v / experts for v in _expert_down_rows(exps, n, stack, experts, e)[j][:size]]
                    rebuilt += row
                self.assertEqual(rebuilt, dense, f"blk.{layer}.ffn_down E={experts}")

    def test_half_precision_ffn_splits_exactly(self):
        for ffn_type in (BF16, F16):
            src = self.dir / f"dense-{ffn_type}.gguf"
            write_gguf(src, _metadata(), _dense_tensors(dyadic=True, ffn_type=ffn_type))
            out, _ = self.expertify(4, src=src, name=f"moe-{ffn_type}.gguf")
            n, sizes = 8, d2m.slice_sizes(12, 4)
            stack = sizes[-1]
            for layer in range(2):
                for role in ("gate", "up"):
                    src_raw = read_tensor(src, f"blk.{layer}.ffn_{role}.weight")[2]
                    dims, type_id, raw = read_tensor(out, f"blk.{layer}.ffn_{role}_exps.weight")
                    self.assertEqual((dims, type_id), ([n, stack, 4], ffn_type))
                    rebuilt = b"".join(raw[e * stack * n * 2:(e * stack + size) * n * 2] for e, size in enumerate(sizes))
                    self.assertEqual(rebuilt, src_raw)
                dense = d2m._decode_floats(read_tensor(src, f"blk.{layer}.ffn_down.weight")[2], ffn_type)
                stored = d2m._decode_floats(read_tensor(out, f"blk.{layer}.ffn_down_exps.weight")[2], ffn_type)
                rebuilt = []
                for j in range(n):
                    for e, size in enumerate(sizes):
                        rebuilt += [v / 4 for v in stored[e * n * stack + j * stack:e * n * stack + j * stack + size]]
                self.assertEqual(rebuilt, dense)

    # ---- the router

    def test_the_uniform_router_routes_every_expert_equally(self):
        x = [0.25, -2.0, 1.5, 0.5, -0.5, 3.0, -1.25, 0.75]
        for experts in (1, 2, 4):
            out, _ = self.expertify(experts)
            dims, router = tensor_floats(out, "blk.0.ffn_gate_inp.weight")
            self.assertEqual(dims, [8, experts])
            self.assertEqual(router, [1.0 / experts] * (8 * experts))
            logits = [dot_f32(router[e * 8:(e + 1) * 8], x) for e in range(experts)]
            self.assertEqual(len(set(logits)), 1, "identical router columns must give identical logits")
            ids, weights = engine_topk(logits, experts)
            self.assertEqual(ids, list(range(experts)))
            self.assertEqual(weights, [1.0 / experts] * experts)

    # ---- the forward

    def test_moe_forward_equals_the_dense_forward_in_the_same_sum_order(self):
        rng = random.Random(7)
        x = [rng.uniform(-2, 2) for _ in range(8)]
        for experts in (1, 2, 4):
            out, _ = self.expertify(experts)
            sizes = d2m.slice_sizes(12, experts)
            for layer in range(2):
                moe = moe_forward(out, x, layer, experts, sizes)
                blocked = dense_forward(self.src, x, layer, sizes)
                self.assertEqual(moe, blocked, f"blk.{layer} E={experts}: nonzero-route sum order differs")
                flat = dense_forward(self.src, x, layer, None)
                if experts == 1:
                    self.assertEqual(moe, flat)
                else:
                    # a flat accumulation associates differently; both must stay inside the textbook
                    # forward-error bound of the exact real sum (the blocked order is the exact one above)
                    for (exact, bound), a, b in zip(dense_forward_fsum(self.src, x, layer), moe, flat):
                        self.assertLessEqual(abs(a - exact), bound, f"blk.{layer} E={experts}: MoE off the exact sum")
                        self.assertLessEqual(abs(b - exact), bound, f"blk.{layer} E={experts}: flat off the exact sum")

    def test_the_linear_split_is_exact_in_every_sum_order(self):
        # dyadic h and down weights: every product and partial sum is exact in F32, so flat, blocked
        # and the weighted expert sum are the same bits for E = 1, 2, 4.
        rng = random.Random(11)
        n, ff = 8, 12
        h = [rng.choice(_DYADIC) for _ in range(ff)]
        down = [rng.choice(_DYADIC) for _ in range(n * ff)]      # dense [ff, n]: row j is down[j*ff:(j+1)*ff]
        for experts in (1, 2, 4):
            sizes = d2m.slice_sizes(ff, experts)
            starts = d2m.slice_starts(sizes)
            flat = []
            for j in range(n):
                acc = 0.0
                for m in range(ff):
                    acc = f32(acc + f32(down[j * ff + m] * h[m]))
                flat.append(acc)
            partials = []
            moe = []
            for j in range(n):
                parts = []
                for e, size in enumerate(sizes):
                    acc = 0.0
                    for m in range(size):
                        # the stored down value is E * the dense one
                        acc = f32(acc + f32(float(experts) * down[j * ff + starts[e] + m] * h[starts[e] + m]))
                    parts.append(acc)
                weights = [1.0 / experts] * experts
                moe.append(f32(sum(weights[e] * parts[e] for e in range(experts))))
                partials.append(parts)
            self.assertEqual(moe, flat, f"E={experts}")

    # ---- the non-divisible edge

    def test_non_divisible_intermediate_size(self):
        src = self.dir / "dense10.gguf"
        write_gguf(src, _metadata(), _dense_tensors(n_ff=10))
        out, summary = self.expertify(4, src=src)
        self.assertEqual(summary["slice_sizes"], [(2, 2, 2, 4)])
        self.assertEqual(d2m.GgufHeader(out).values["testmoe.expert_feed_forward_length"], 4)
        self.assertEqual(read_tensor(out, "blk.0.ffn_gate_exps.weight")[0], [8, 4, 4])
        self.assertEqual(read_tensor(out, "blk.0.ffn_down_exps.weight")[0], [4, 8, 4])
        rng = random.Random(3)
        x = [rng.uniform(-1, 1) for _ in range(8)]
        sizes = [2, 2, 2, 4]
        for layer in range(2):
            self.assertEqual(moe_forward(out, x, layer, 4, sizes), dense_forward(src, x, layer, sizes))
        # the padded rows are exactly zero in gate/up and add nothing
        dims, gate = tensor_floats(out, "blk.0.ffn_gate_exps.weight")
        for e in range(3):
            rows = _expert_rows(gate, 8, 4, 4, e)
            self.assertEqual(rows[2:], [[0.0] * 8] * 2)

    def test_non_power_of_two_e_is_close_but_not_bit_exact(self):
        # documented limit: for E = 3 the engine's renormalisation keeps 0.3333333_ not exactly 1/3,
        # so the average is E-scaled only to within a few ULP.
        out, _ = self.expertify(3)
        _, router = tensor_floats(out, "blk.0.ffn_gate_inp.weight")
        x = [0.5, -1.0, 2.0, 0.25, 1.5, -0.75, 0.125, 1.0]
        logits = [dot_f32(router[e * 8:(e + 1) * 8], x) for e in range(3)]
        _, weights = engine_topk(logits, 3)
        self.assertNotEqual(weights, [1.0 / 3] * 3)
        self.assertAlmostEqual(sum(weights), 1.0, places=6)
        sizes = d2m.slice_sizes(12, 3)
        moe = moe_forward(out, x, 0, 3, sizes)
        blocked = dense_forward(self.src, x, 0, sizes)
        for a, b in zip(moe, blocked):
            self.assertLessEqual(abs(a - b), 8 * ulp32(max(abs(a), abs(b))))

    # ---- quantized FFN sources (dequantized, then split)

    def test_the_dequantizers_follow_the_reference_formulas(self):
        # Q8_0: one block, d = 0.5, q = -16..15
        raw = struct.pack("<e", 0.5) + struct.pack("<32b", *range(-16, 16))
        self.assertEqual(d2m._dequantize_blocks_np(Q8_0, raw).tolist(), [0.5 * q for q in range(-16, 16)])
        # Q4_K: one block, d = 1, dmin = 0; sub-block 0 scale 1, sub-block 1 scale 2; q[0] = 0x35
        scales, qs = bytearray(12), bytearray(128)
        scales[0], scales[1], qs[0] = 1, 2, 0x35
        raw = struct.pack("<2e", 1.0, 0.0) + bytes(scales) + bytes(qs)
        vals = d2m._dequantize_blocks_np(Q4_K, raw).tolist()
        self.assertEqual(vals[0], 5.0)             # low nibble, scale 1
        self.assertEqual(vals[32], 2 * 3.0)        # high nibble, scale 2
        self.assertEqual(sum(1 for v in vals if v != 0.0), 2)
        # Q5_K: the high bit adds 16 to the low nibble, sub-block 0 scale 1
        scales, qh, ql = bytearray(12), bytearray(32), bytearray(128)
        scales[0], qh[0], ql[0] = 1, 1, 3
        raw = struct.pack("<2e", 1.0, 0.0) + bytes(scales) + bytes(qh) + bytes(ql)
        vals = d2m._dequantize_blocks_np(Q5_K, raw).tolist()
        self.assertEqual(vals[0], 19.0)            # (3 + 16) * 1
        # Q6_K: d = 1, scales[0] = 1, ql[0] = 2 -> position 0 is (2 - 32) * 1
        scales, ql = [0] * 16, bytearray(128)
        scales[0], ql[0] = 1, 2
        raw = bytes(ql) + bytes(64) + struct.pack("<16b", *scales) + struct.pack("<e", 1.0)
        vals = d2m._dequantize_blocks_np(Q6_K, raw).tolist()
        self.assertEqual(vals[0], -30.0)
        self.assertEqual(vals[1], -32.0)           # same scale, empty payload
        # sc[0] covers the 16 lanes l = 0..15 of the first half; the second half reads sc[8..15] = 0
        self.assertEqual(sum(1 for v in vals if v != 0.0), 16)

    def test_q8_0_ffn_is_dequantized_and_split(self):
        self._check_quantized_ffn(Q8_0, n_embd=64, n_ff=128)

    def test_q4_K_ffn_is_dequantized_and_split(self):
        self._check_quantized_ffn(Q4_K, n_embd=256, n_ff=512)

    def test_q5_K_and_q6_K_ffn_are_dequantized_and_split(self):
        self._check_quantized_ffn(Q5_K, n_embd=256, n_ff=256)
        self._check_quantized_ffn(Q6_K, n_embd=256, n_ff=256, seed=5)

    def _check_quantized_ffn(self, type_id: int, n_embd: int, n_ff: int, seed: int = 3):
        src = self.dir / f"dense-{type_id}.gguf"
        tensors = _quant_ffn_tensors(n_embd, n_ff, type_id, seed)
        tensors.append(("output_norm.weight", [n_embd], F32, _f32_bytes([0.5] * n_embd)))
        write_gguf(src, _metadata(n_embd=n_embd, layers=1), tensors)
        experts = 4
        out, _ = self.expertify(experts, src=src, name=f"moe-{type_id}.gguf")
        sizes = d2m.slice_sizes(n_ff, experts)
        stack = sizes[-1]
        dims, out_type, _ = read_tensor(out, "blk.0.ffn_gate_exps.weight")
        self.assertEqual((dims, out_type), ([n_embd, stack, experts], F16))
        self.assertEqual(read_tensor(out, "blk.0.ffn_gate_inp.weight")[:2], ([n_embd, experts], F32))
        dense = {role: d2m._dequantize_blocks_np(type_id, read_tensor(src, f"blk.0.ffn_{role}.weight")[2])
                 for role in ("gate", "up", "down")}
        _, gate_stack = tensor_floats(out, "blk.0.ffn_gate_exps.weight")
        for e, size in enumerate(sizes):
            for o, row in enumerate(_expert_rows(gate_stack, n_embd, stack, experts, e)[:size]):
                for i, got in enumerate(row):
                    want = float(dense["gate"][(e * size + o) * n_embd + i])
                    self.assertTrue(math.isclose(got, want, rel_tol=1e-3, abs_tol=1e-6), (e, o, i, got, want))
        # the MoE forward equals the dense forward of the dequantized weights, to the F16 tolerance
        rng = random.Random(seed)
        x = [rng.uniform(-1, 1) for _ in range(n_embd)]
        moe = moe_forward(out, x, 0, experts, sizes)
        dense_out = dense_forward_values(x, dense["gate"].tolist(), dense["up"].tolist(),
                                         dense["down"].tolist(), sizes)
        for a, b in zip(moe, dense_out):
            self.assertTrue(math.isclose(a, b, rel_tol=5e-3, abs_tol=1e-4), (a, b))

    def test_unsupported_quantized_ffn_is_refused(self):
        src = self.dir / "dense-q2k.gguf"
        write_gguf(src, _metadata(n_embd=256, layers=1), _quant_ffn_tensors(256, 512, Q2_K))
        with self.assertRaisesRegex(ValueError, "dequantizes"):
            d2m.expertify(src, self.dir / "nope.gguf", 4)

    def test_quantized_ffn_is_a_pure_rename_for_one_expert(self):
        src = self.dir / "dense-q8.gguf"
        n_embd, n_ff = 64, 128
        write_gguf(src, _metadata(n_embd=n_embd, layers=1), _quant_ffn_tensors(n_embd, n_ff, Q8_0))
        out, _ = self.expertify(1, src=src, name="rename.gguf")
        gate_raw = read_tensor(src, "blk.0.ffn_gate.weight")[2]
        self.assertEqual(read_tensor(out, "blk.0.ffn_gate_exps.weight"), ([n_embd, n_ff, 1], Q8_0, gate_raw))

    def test_an_already_moe_input_is_refused(self):
        src = self.dir / "moe.gguf"
        tensors = [("blk.0.ffn_gate_exps.weight", [8, 12, 4], F32, _f32_bytes([0.0] * 384))]
        write_gguf(src, _metadata(), tensors)
        with self.assertRaisesRegex(ValueError, "already an MoE tensor"):
            d2m.expertify(src, self.dir / "out.gguf", 4)

    def test_a_missing_ffn_partner_is_refused(self):
        src = self.dir / "half.gguf"
        tensors = [("blk.0.ffn_gate.weight", [8, 12], F32, _f32_bytes([0.0] * 96))]
        write_gguf(src, _metadata(), tensors)
        with self.assertRaisesRegex(ValueError, "ffn_down.weight is missing"):
            d2m.expertify(src, self.dir / "out.gguf", 4)

    # ---- the command line

    def test_cli_writes_the_output(self):
        out = self.dir / "cli.gguf"
        self.assertEqual(d2m.main([str(self.src), "--experts", "2", "--out", str(out), "--quiet"]), 0)
        self.assertEqual(d2m.GgufHeader(out).values["testmoe.expert_count"], 2)
        self.assertEqual(d2m.main([str(self.src), "--out", str(self.src), "--quiet"]), 1)


if __name__ == "__main__":
    unittest.main()
