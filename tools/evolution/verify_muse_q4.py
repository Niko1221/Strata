"""Check the compact expert layout by reversing the block reordering exactly."""
from pathlib import Path
from muse_weight_io import model_io
import argparse
import hashlib
import numpy as np
from dense_to_moe_gguf import GgufHeader, uniform_router_bytes, _set_int_kv
from muse_q4_experts import BLOCKS


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("short tensor read")
    return data


def unpack_down(stream, base, rows):
    # Reassemble rows in Dense order without materializing a full expert.
    for row in range(0, rows, 64):
        n = min(64, rows-row)
        result = np.empty((n, sum(BLOCKS), 144), dtype=np.uint8)
        col = 0
        for e, width in enumerate(BLOCKS):
            stride = max(BLOCKS) * 144
            stream.seek(base + (e * rows + row) * stride)
            part = np.frombuffer(read_exact(stream, n*stride), dtype=np.uint8).reshape(n, max(BLOCKS), 144)
            if part[:, width:].any():
                raise ValueError("nonzero down padding")
            result[:, col:col+width] = part[:, :width]
            col += width
        scales = result[:, :, :4].view("<f2")
        saved = scales.copy()
        scales *= 0.25
        if not np.isfinite(scales).all() or not np.array_equal(scales * 4, saved):
            raise ValueError("non-reversible Q4_K down scale")
        yield result.tobytes()


def unpack_rows(stream, base, channels):
    stream.seek(base)
    size = channels * 144
    for width in BLOCKS:
        for _ in range(width):
            yield read_exact(stream, size)
        if any(read_exact(stream, (max(BLOCKS)-width)*size)):
            raise ValueError("nonzero gate/up padding")


@model_io()
def verify(dense, packed, expected_sha256):
    src, dst = GgufHeader(dense), GgufHeader(packed)
    target = {t.name: t for t in dst.tensors}
    records = list(src.records)
    for key, value in (("expert_count", 4), ("expert_used_count", 4), ("expert_feed_forward_length", 5120)):
        if dst.values.get("muse-glimmer." + key) != value:
            raise ValueError(key)
        _set_int_kv(records, "muse-glimmer." + key, value)
    if records != dst.records or len(target) != len(dst.tensors):
        raise ValueError("metadata changed or duplicate tensor")
    end = 0
    for tensor in sorted(dst.tensors, key=lambda t: t.offset):
        if tensor.offset != end:
            raise ValueError("overlapping or non-contiguous packed data")
        end += tensor.nbytes()
    if dst.data_start + end != packed.stat().st_size:
        raise ValueError("unexpected packed length")
    with dense.open("rb") as a, packed.open("rb") as b:
        def read(f, h, t):
            f.seek(h.data_start + t.offset)
            return f.read(t.nbytes())
        header = a.read(src.data_start)
        recovered = hashlib.sha256(header)
        original = hashlib.sha256(header)
        for t in sorted(src.tensors, key=lambda t: t.offset):
            if a.tell() != src.data_start + t.offset:
                raise ValueError("expected contiguous source tensors")
            name = t.name
            if name.endswith(("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")):
                u = target.pop(name.replace(".weight", "_exps.weight"))
                if t.type_id != 12 or u.type_id != 12:
                    raise ValueError(name)
                down = name.endswith("ffn_down.weight")
                expected = [5120, 6656, 4] if down else [6656, 5120, 4]
                if u.dims != expected:
                    raise ValueError(name)
                base = dst.data_start + u.offset
                chunks = unpack_down(b, base, 6656) if down else unpack_rows(b, base, 6656)
                for restored in chunks:
                    x = read_exact(a, len(restored))
                    original.update(x)
                    recovered.update(restored)
                    if x != restored:
                        raise ValueError(f"{name}: recovered bytes differ at stripe ending {a.tell()}")
            else:
                u = target.pop(name)
                if u.dims != t.dims or u.type_id != t.type_id:
                    raise ValueError(name)
                a.seek(src.data_start + t.offset)
                b.seek(dst.data_start + u.offset)
                for off in range(0, t.nbytes(), 1<<20):
                    n = min(1<<20, t.nbytes()-off)
                    x, y = read_exact(a, n), read_exact(b, n)
                    original.update(x)
                    recovered.update(y)
                    if x != y:
                        raise ValueError(f"{name}: bytes differ in chunk starting {off}")
        if a.tell() != dense.stat().st_size:
            raise ValueError("unexpected source length")
        for i in range(52):
            router = target.pop(f"blk.{i}.ffn_gate_inp.weight")
            if router.type_id or router.dims != [6656,4] or read(b,dst,router) != uniform_router_bytes(6656,4):
                raise ValueError(router.name)
    if target:
        raise ValueError(list(target))
    print("Dense", original.hexdigest(), "recovered", recovered.hexdigest(), flush=True)
    if original.digest() != recovered.digest():
        raise ValueError("Dense and recovered SHA-256 differ")
    if original.hexdigest() != expected_sha256.lower():
        raise ValueError("source SHA-256 does not match pinned reference")
    print("All source tensor bytes recovered, padding zero, 52 all-active routers verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dense", type=Path)
    ap.add_argument("packed", type=Path)
    ap.add_argument("--expected-sha256", required=True)
    args = ap.parse_args()
    verify(args.dense, args.packed, args.expected_sha256)
