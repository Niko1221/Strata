"""tools/evolution/dense_to_moe_gguf.py - split a dense GGUF's feed-forward blocks into MoE expert stacks.

WHAT THIS DOES
    For every block that has blk.N.ffn_{gate,up,down}.weight, this tool splits the intermediate
    dimension into `--experts E` contiguous slices, writes them as the engine's MoE tensors
    (blk.N.ffn_{gate,up,down}_exps.weight) and writes a router (blk.N.ffn_gate_inp.weight) that sends
    every token to every expert with the same weight.  Every other tensor is streamed unchanged
    (16 MiB chunks) and every other metadata record is copied byte for byte.

WHY IT IS EXACT
    The engine's MoE block (read, not changed: engine/sycl/src/core/layer.cpp `moe_route`,
    engine/src/kernels/cuda/shared_expert.cu `moe_combine_kernel`,
    engine/include/strata/core/family_layout.hpp) computes

        logits = W_router @ bf16(x)
        w      = renormalise(top_k(softmax(logits)))       # k weights, sum 1 (2**-14 floor)
        out    = sum_e w[e] * expert_e(x)                  # double accumulation

    With k = E and a router whose E columns are identical, all logits are equal, so softmax is
    1/E per expert and the renormalisation (sum exactly 1 for E = 1, 2, 4) keeps exactly 1/E.
    The combine is therefore the average of the experts.  Each expert holds one contiguous slice
    of the dense FFN, so sum_e slice_e(x) is the dense FFN; to make the average equal that sum the
    down slice is stored multiplied by E (gate/up stay the exact slices).  For a power-of-two E the
    stored values and the 1/E weights cancel bit for bit in floating point; for any E they cancel
    in exact arithmetic (the stored values are correctly rounded for other E).

    The router tensor is F32, [n_embd, E], every entry 1/E (all ones when E = 1): identical columns
    is what makes the logits equal for every token, whatever the engine's rounding.

WHAT IS WRITTEN
    blk.N.ffn_gate_inp.weight   [n_embd, E]        F32, uniform
    blk.N.ffn_gate_exps.weight  [n_embd, sl_e, E]  the gate rows of slice e (same type as the source)
    blk.N.ffn_up_exps.weight    [n_embd, sl_e, E]
    blk.N.ffn_down_exps.weight  [sl_e, n_embd, E]  the down columns of slice e, multiplied by E
    <arch>.expert_count = E, <arch>.expert_used_count = E,
    <arch>.expert_feed_forward_length = the widest slice

    Slices are contiguous and in order; the last slice takes the remainder when E does not divide
    the intermediate size, and the shorter slices are zero-padded to the widest one (a stack is one
    tensor with one width).  The padding is exactly zero: silu(0) * 0 feeds a zero row to the down
    projection, so it adds nothing.  The expert is the slowest GGUF dimension, so each expert is
    one contiguous matrix, as the engine's layout table expects.

SUPPORTED FFN TYPES
    F32, F16 and BF16 (the types whose split and E scale are exact).  E = 1 is a pure rename and
    accepts any type.  Non-FFN tensors are copied whatever their type.

LIMITS (what this does not claim)
    * This is a placement enabler: the output computes the same dense function, split so the
      engine's expert placement (VRAM / RAM / NVMe / CPU lane) can hold pieces that do not fit one
      card.  It is not a sparse MoE and it does not make experts specialise: that needs training,
      and this tool does not claim it.
    * The engine caps the router: top-k is 1..64 in moe_route (1..16 in the compiled Qwen
      geometry) and the Qwen geometry wants expert_count a multiple of 32.  E must also be small
      enough for the intermediate slices to stay useful (slices are padded to the widest one).
    * The output keeps the source architecture and all its other tensors: the target family's
      remaining layout entries (shared expert, norms, ...) and metadata are the deployment's work.
    * Running the expertified model on the engine is not covered by this tool's tests.
"""
from __future__ import annotations

import argparse
import logging
import re
import struct
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger("dense_to_moe_gguf")

GGUF_MAGIC = b"GGUF"
CHUNK_BYTES = 16 << 20      # the streaming copy size of tools/hakua/dsv41_split_gguf.py
DEFAULT_ALIGNMENT = 32

# ggml type id -> (name, values a block, bytes a block).  These are the format's own numbers (ggml.h),
# the same table tools/gguf_reader.py checks tensors with.  A type not listed is refused by id: this
# tool never guesses a byte size.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 42: ("Q2_0", 64, 18), 43: ("MXFP8", 32, 33),
    67: ("MXFP8", 32, 33),
    144: ("TQ2_T", 128, 34), 145: ("TQK6", 128, 26), 146: ("TQK7", 128, 30), 147: ("TQP5", 128, 42),
    148: ("TQP6", 128, 50), 149: ("TQP7", 128, 58), 1001: ("PQ2_0", 128, 34), 1002: ("PTQ1_0", 128, 28),
    2001: ("TQ4_1S", 32, 20), 2002: ("TQ3_0S", 32, 15),
}
FLOAT_TYPES = frozenset({0, 1, 30})                    # F32, F16, BF16: split exactly
FLOAT_BYTES = {0: 4, 1: 2, 30: 2}

# GGUF metadata value type -> struct format (string 8 and array 9 are read by hand)
KV_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

FFN_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)\.weight$")


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def ggml_nbytes(type_id: int, dims: list[int] | tuple[int, ...]) -> int:
    """The tensor's data size from its ggml type and GGUF dimensions (dim 0 contiguous)."""
    elements = 1
    for d in dims:
        elements *= int(d)
    if type_id not in GGML_TYPES:
        raise ValueError(f"ggml type {type_id} is not in this tool's type table (never guess a size)")
    _name, per_block, bytes_block = GGML_TYPES[type_id]
    if elements % per_block:
        raise ValueError(f"{elements} values is not a whole number of {_name} blocks ({per_block})")
    return elements // per_block * bytes_block


def slice_sizes(intermediate: int, experts: int) -> list[int]:
    """The E contiguous slice widths: equal where E divides the width, the remainder in the tail."""
    if experts < 1:
        raise ValueError("--experts must be at least 1")
    if intermediate < experts:
        raise ValueError(f"cannot split an intermediate size of {intermediate} into {experts} slices")
    base, remainder = divmod(intermediate, experts)
    return [base] * (experts - 1) + [base + remainder]


def slice_starts(sizes: list[int]) -> list[int]:
    out, at = [], 0
    for s in sizes:
        out.append(at)
        at += s
    return out


# --------------------------------------------------------------------------------------------- GGUF header

@dataclass
class TensorInfo:
    """One GGUF tensor directory entry; `offset` is relative to the data section."""
    name: str
    dims: list[int]
    type_id: int
    offset: int

    def nbytes(self) -> int:
        return ggml_nbytes(self.type_id, self.dims)

    def type_name(self) -> str:
        return GGML_TYPES.get(self.type_id, (f"type{self.type_id}",))[0]


@dataclass(frozen=True)
class GgufArray:
    """An array metadata value: its element type and length (the elements are not kept)."""
    elem_type: int
    count: int


class GgufHeader:
    """A GGUF's metadata records (raw bytes, in file order) and tensor directory; data stays on disk."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.records: list[tuple[str, bytes]] = []      # (key, key + type + value, exactly as in the file)
        self.values: dict[str, object] = {}
        self.tensors: list[TensorInfo] = []
        self.version = 0
        self.alignment = DEFAULT_ALIGNMENT
        self.data_start = 0
        self._size = self.path.stat().st_size
        with self.path.open("rb") as fh:
            buf = bytearray()
            pos = 0

            def take(n: int) -> bytes:
                nonlocal buf, pos
                while pos + n > len(buf):
                    more = fh.read(max(64 << 20, n))
                    if not more:
                        raise ValueError(f"{self.path.name}: the header ends early")
                    buf += more
                out = bytes(buf[pos:pos + n])
                pos += n
                return out

            def string() -> str:
                return take(struct.unpack("<Q", take(8))[0]).decode("utf-8", "replace")

            def value(t: int):
                if t in KV_FMT:
                    return struct.unpack("<" + KV_FMT[t], take(struct.calcsize(KV_FMT[t])))[0]
                if t == 8:
                    return string()
                if t == 9:
                    elem_type, count = struct.unpack("<IQ", take(12))
                    if elem_type == 8:
                        for _ in range(count):
                            string()
                    elif elem_type in KV_FMT:
                        take(count * struct.calcsize(KV_FMT[elem_type]))
                    else:
                        raise ValueError(f"{self.path.name}: metadata array of type {elem_type}")
                    return GgufArray(elem_type, count)
                raise ValueError(f"{self.path.name}: metadata value type {t}")

            if take(4) != GGUF_MAGIC:
                raise ValueError(f"{self.path.name}: not a GGUF file")
            self.version = struct.unpack("<I", take(4))[0]
            if self.version not in (2, 3):
                raise ValueError(f"{self.path.name}: GGUF v{self.version}, this tool reads v2 and v3")
            n_tensors, n_kv = struct.unpack("<QQ", take(16))
            for _ in range(n_kv):
                start = pos
                key = string()
                t = struct.unpack("<I", take(4))[0]
                self.values[key] = value(t)
                self.records.append((key, bytes(buf[start:pos])))
            for _ in range(n_tensors):
                name = string()
                n_dims = struct.unpack("<I", take(4))[0]
                dims = list(struct.unpack(f"<{n_dims}Q", take(8 * n_dims)))
                type_id, offset = struct.unpack("<IQ", take(12))
                self.tensors.append(TensorInfo(name, dims, type_id, offset))
            if "general.alignment" in self.values:
                self.alignment = int(self.values["general.alignment"])
                if self.alignment <= 0 or self.alignment % 8:
                    raise ValueError(f"{self.path.name}: general.alignment must be a positive multiple of 8")
            self.data_start = _align_up(pos, self.alignment)
        if self.data_start > self._size:
            raise ValueError(f"{self.path.name}: the header is longer than the file")
        for t in self.tensors:
            if self.data_start + t.offset + t.nbytes() > self._size:
                raise ValueError(f"{self.path.name}: {t.name} runs past the end of the file (a truncated download?)")


# --------------------------------------------------------------------------------------------- metadata edits

def _encode_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encode_kv_int(key: str, value: int) -> bytes:
    if 0 <= value <= 0xFFFFFFFF:
        return _encode_string(key) + struct.pack("<II", 4, value)          # UINT32
    if value >= 0:
        return _encode_string(key) + struct.pack("<I", 10) + struct.pack("<Q", value)   # UINT64
    raise ValueError(f"{key}: cannot encode a negative value ({value})")


def _kv_int(raw: bytes, value: int) -> bytes:
    """The KV record `raw` with an integer value replaced, in the record's own type when it fits."""
    key_len = struct.unpack("<Q", raw[:8])[0]
    type_id = struct.unpack("<I", raw[8 + key_len:12 + key_len])[0]
    fmt = KV_FMT.get(type_id)
    if fmt is not None:
        try:
            return raw[:12 + key_len] + struct.pack("<" + fmt, value)
        except struct.error:
            pass
    key = raw[8:8 + key_len].decode("utf-8", "replace")
    return _encode_kv_int(key, value)


def _set_int_kv(records: list[tuple[str, bytes]], key: str, value: int) -> None:
    for i, (k, raw) in enumerate(records):
        if k == key:
            records[i] = (k, _kv_int(raw, value))
            return
    records.append((key, _encode_kv_int(key, value)))


# --------------------------------------------------------------------------------------------- tensor values

def _bf16_to_float(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", h << 16))[0]


def _float_to_bf16(v: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF      # round to nearest even on the 16 dropped bits


def _decode_floats(raw: bytes, type_id: int) -> list[float]:
    n = len(raw) // FLOAT_BYTES[type_id]
    if type_id == 0:
        return list(struct.unpack(f"<{n}f", raw))
    if type_id == 1:
        return list(struct.unpack(f"<{n}e", raw))
    return [_bf16_to_float(h) for h in struct.unpack(f"<{n}H", raw)]


def _encode_floats(values: list[float], type_id: int) -> bytes:
    if type_id == 0:
        return struct.pack(f"<{len(values)}f", *values)
    if type_id == 1:
        return struct.pack(f"<{len(values)}e", *values)
    return struct.pack(f"<{len(values)}H", *[_float_to_bf16(v) for v in values])


def _scale_floats(raw: bytes, type_id: int, factor: float) -> bytes:
    if factor == 1.0:
        return raw
    return _encode_floats([v * factor for v in _decode_floats(raw, type_id)], type_id)


def uniform_router_bytes(n_embd: int, experts: int) -> bytes:
    """The router matrix [n_embd, E] as F32: every entry 1/E (all ones for E = 1).

    Identical expert columns make every logit equal for every token, which is what pins the
    softmax to exactly 1/E; the value itself only has to be finite.
    """
    return struct.pack(f"<{n_embd * experts}f", *([1.0 / experts] * (n_embd * experts)))


# --------------------------------------------------------------------------------------------- the transform

@dataclass
class PlannedTensor:
    name: str
    dims: list[int]
    type_id: int
    offset: int = 0
    source: TensorInfo | None = None       # copied verbatim
    dense: TensorInfo | None = None        # the dense FFN tensor this stack came from
    role: str = ""                        # "gate" / "up" / "down" / "router"
    layer: int = -1
    sizes: tuple[int, ...] = ()            # each expert's slice width, in order
    starts: tuple[int, ...] = ()           # where each slice starts in the dense intermediate dimension
    stack_ff: int = 0                     # the stored width (the widest slice)
    full_ff: int = 0
    n_embd: int = 0
    experts: int = 1


def _copy_range(src, src_off: int, dst, nbytes: int, chunk: int = CHUNK_BYTES) -> None:
    """Stream `nbytes` from one open file to another in `chunk` pieces (16 MiB by default)."""
    src.seek(src_off)
    left = nbytes
    while left > 0:
        piece = src.read(min(left, chunk))
        if not piece:
            raise EOFError(f"the source ended {left} bytes early")
        dst.write(piece)
        left -= len(piece)


def _plan(src: GgufHeader, experts: int) -> tuple[list[PlannedTensor], dict[int, tuple[int, int, list[int]]]]:
    """The output tensor list, in source order with the FFN tensors replaced, and each layer's geometry."""
    for t in src.tensors:
        if t.name.endswith("_exps.weight") or t.name.endswith("ffn_gate_inp.weight"):
            raise ValueError(f"{t.name}: already an MoE tensor; this tool takes a dense FFN")
    layers: dict[int, dict[str, TensorInfo]] = {}
    for t in src.tensors:
        m = FFN_RE.match(t.name)
        if m:
            layers.setdefault(int(m.group(1)), {})[m.group(2)] = t
    if not layers:
        raise ValueError("no blk.N.ffn_{gate,up,down}.weight tensors: nothing to expertify")
    geometry: dict[int, tuple[int, int, list[int]]] = {}
    for layer, roles in sorted(layers.items()):
        missing = sorted({"gate", "up", "down"} - set(roles))
        if missing:
            raise ValueError(f"blk.{layer}: ffn_{missing[0]}.weight is missing (need gate, up and down)")
        gate, up, down = roles["gate"], roles["up"], roles["down"]
        if len(gate.dims) != 2 or len(up.dims) != 2 or len(down.dims) != 2:
            raise ValueError(f"blk.{layer}: the FFN tensors are not 2-D")
        n_embd, intermediate = gate.dims
        if up.dims != [n_embd, intermediate] or down.dims != [intermediate, n_embd]:
            raise ValueError(f"blk.{layer}: ffn_gate {gate.dims}, ffn_up {up.dims} and ffn_down {down.dims} disagree")
        if experts > 1:
            for t in (gate, up, down):
                if t.type_id not in FLOAT_TYPES:
                    raise ValueError(
                        f"{t.name} is {t.type_name()}: splitting with the exact E scale needs F32, F16 or BF16 "
                        "(convert the FFN tensors first), or use --experts 1 for a pure rename")
        sizes = slice_sizes(intermediate, experts)
        geometry[layer] = (n_embd, intermediate, sizes)
        if len(set(sizes)) != 1:
            LOGGER.warning("blk.%d: intermediate %d does not divide by %d: slices %s (the engine assumes equal widths)",
                           layer, intermediate, experts, sizes)
    planned: list[PlannedTensor] = []
    for t in src.tensors:
        m = FFN_RE.match(t.name)
        if not m:
            planned.append(PlannedTensor(t.name, list(t.dims), t.type_id, source=t))
            continue
        layer, role = int(m.group(1)), m.group(2)
        n_embd, intermediate, sizes = geometry[layer]
        starts = slice_starts(sizes)
        if role == "gate":
            planned.append(PlannedTensor(f"blk.{layer}.ffn_gate_inp.weight", [n_embd, experts], 0, role="router",
                                         layer=layer, n_embd=n_embd, experts=experts))
        stack_ff = sizes[-1]                       # the tail carries the remainder and is the widest
        dims = [n_embd, stack_ff, experts] if role in ("gate", "up") else [stack_ff, n_embd, experts]
        planned.append(PlannedTensor(f"blk.{layer}.ffn_{role}_exps.weight", dims, t.type_id, dense=t,
                                     role=role, layer=layer, sizes=tuple(sizes), starts=tuple(starts),
                                     stack_ff=stack_ff, full_ff=intermediate, n_embd=n_embd, experts=experts))
    return planned, geometry


def _write_expert(src_f, dst_f, data_start: int, t: PlannedTensor, chunk: int) -> None:
    """One dense FFN tensor as its expert stack, in the engine's layout: expert e's whole matrix, in order."""
    assert t.dense is not None
    base = data_start + t.dense.offset
    if t.experts == 1:
        # [.., 1] is the source tensor itself: the same bytes under the new name, whatever the type
        _copy_range(src_f, base, dst_f, t.dense.nbytes(), chunk)
        return
    esize = FLOAT_BYTES[t.type_id]
    if t.role in ("gate", "up"):
        # slice along the out rows: each row is n_embd values, so every slice is a contiguous run of rows
        row = t.n_embd * esize
        for start, size in zip(t.starts, t.sizes):
            _copy_range(src_f, base + start * row, dst_f, size * row, chunk)
            if t.stack_ff > size:
                dst_f.write(b"\x00" * ((t.stack_ff - size) * row))
        return
    # down: slice along the in columns of every out row, and store it multiplied by E (see the docstring)
    row = t.full_ff * esize
    batch_rows = max(1, min(t.n_embd, (8 << 20) // row))
    for start, size in zip(t.starts, t.sizes):
        pad = t.stack_ff - size
        for r0 in range(0, t.n_embd, batch_rows):
            rows = min(batch_rows, t.n_embd - r0)
            src_f.seek(base + r0 * row)
            block = src_f.read(rows * row)
            if len(block) != rows * row:
                raise EOFError(f"{t.dense.name}: the source ended inside a row")
            out = bytearray()
            for r in range(rows):
                seg = block[r * row + start * esize:r * row + (start + size) * esize]
                out += _scale_floats(seg, t.type_id, float(t.experts))
                out += b"\x00" * (pad * esize)
            dst_f.write(out)


def _write(src_path: Path, out_path: Path, src: GgufHeader, records: list[tuple[str, bytes]],
           planned: list[PlannedTensor], chunk: int) -> None:
    alignment = src.alignment
    cursor = 0
    for t in planned:
        t.offset = cursor
        cursor = _align_up(cursor + ggml_nbytes(t.type_id, t.dims), alignment)

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", src.version, len(planned), len(records))
    for _key, raw in records:
        header += raw
    for t in planned:
        header += _encode_string(t.name)
        header += struct.pack("<I", len(t.dims))
        for d in t.dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", t.type_id, t.offset)
    header += b"\x00" * (_align_up(len(header), alignment) - len(header))

    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        with src_path.open("rb") as src_f, tmp.open("wb") as dst_f:
            dst_f.write(header)
            for t in planned:
                nbytes = ggml_nbytes(t.type_id, t.dims)
                if t.source is not None:
                    _copy_range(src_f, src.data_start + t.source.offset, dst_f, nbytes, chunk)
                elif t.role == "router":
                    dst_f.write(uniform_router_bytes(t.n_embd, t.experts))
                else:
                    _write_expert(src_f, dst_f, src.data_start, t, chunk)
                pad = _align_up(nbytes, alignment) - nbytes
                if pad:
                    dst_f.write(b"\x00" * pad)
        tmp.replace(out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def expertify(src_path: Path | str, out_path: Path | str, experts: int = 4, chunk: int = CHUNK_BYTES) -> dict:
    """Rewrite a dense GGUF's FFN blocks as E-expert MoE stacks; returns a small summary."""
    src_path, out_path = Path(src_path), Path(out_path)
    if experts < 1:
        raise ValueError("--experts must be at least 1")
    if out_path.resolve() == src_path.resolve():
        raise ValueError("--out must differ from the input file")
    if chunk <= 0:
        raise ValueError("the copy chunk must be positive")
    src = GgufHeader(src_path)
    arch = src.values.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ValueError(f"{src_path.name}: no general.architecture string")
    planned, geometry = _plan(src, experts)
    records = list(src.records)
    widths = [sizes[-1] for _n, _ff, sizes in geometry.values()]
    _set_int_kv(records, f"{arch}.expert_count", experts)
    _set_int_kv(records, f"{arch}.expert_used_count", experts)
    _set_int_kv(records, f"{arch}.expert_feed_forward_length", max(widths))
    _write(src_path, out_path, src, records, planned, chunk)
    return {"layers": len(geometry), "experts": experts, "tensors": len(planned),
            "slice_sizes": sorted({tuple(sizes) for _n, _ff, sizes in geometry.values()})}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="the dense GGUF file")
    parser.add_argument("--experts", type=int, default=4, help="experts per FFN (default 4)")
    parser.add_argument("--out", type=Path, required=True, help="the MoE GGUF to write")
    parser.add_argument("--quiet", action="store_true", help="no progress log")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        summary = expertify(args.input, args.out, args.experts)
    except (ValueError, EOFError, OSError) as error:
        LOGGER.error("%s", error)
        return 1
    LOGGER.info("expertified %d layer(s) into %d experts: %s (%d tensors)", summary["layers"],
                summary["experts"], args.out, summary["tensors"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
