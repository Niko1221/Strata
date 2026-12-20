"""Convert the Muse 30B Q4_K FFN to four block-aligned, all-active experts."""
import argparse
from pathlib import Path
from muse_weight_io import model_io

import numpy as np

from dense_to_moe_gguf import (GgufHeader, _plan, _set_int_kv, _write, _estimate_bytes,
                               _copy_range, GGML_TYPES)

BLOCKS = (20, 20, 19, 19)


def write_stack(src, dst, data_start, t, chunk):
    base = data_start + t.dense.offset
    if t.role in ("gate", "up"):
        row = t.n_embd // 256 * 144
        for start, size in zip(t.starts, t.sizes):
            _copy_range(src, base + start * row, dst, size * row, chunk)
            dst.write(bytes((t.stack_ff - size) * row))
        return
    # In Q4_K only d and dmin need scaling. Keep the packed scales and codes.
    # Write a bounded stripe to each expert. The GGUF layout is expert-major.
    src.seek(base)
    first = dst.tell()
    stride = max(BLOCKS) * 144
    rows = max(1, min(64, chunk // (sum(BLOCKS) * 144)))
    for row in range(0, t.n_embd, rows):
        count = min(rows, t.n_embd - row)
        size = count * sum(BLOCKS) * 144
        buf = bytearray(src.read(size))
        if len(buf) != size:
            raise EOFError("truncated down projection")
        raw = np.frombuffer(buf, dtype=np.uint8).reshape(count, sum(BLOCKS), 144)
        scales = raw[:, :, :4].view("<f2")
        with np.errstate(over="raise", invalid="raise"):
            scales *= 4
        if not np.isfinite(scales).all():
            raise ValueError("non-finite down projection scale")
        start = 0
        for expert, blocks in enumerate(BLOCKS):
            out = np.zeros((count, max(BLOCKS), 144), dtype=np.uint8)
            out[:, :blocks] = raw[:, start:start+blocks]
            dst.seek(first + (expert * t.n_embd + row) * stride)
            dst.write(out.tobytes())
            start += blocks
    dst.seek(first + len(BLOCKS) * t.n_embd * stride)


@model_io()
def convert(source, output, dry_run=False):
    if not dry_run:
        from muse_compare import DENSE_SHA, digest
        if digest(source) != DENSE_SHA:
            raise ValueError("source differs from pinned Muse-Glimmer Q4_K")
    _convert(source, output, dry_run, layers=52, embedding=6656)
    if not dry_run:
        from verify_muse_q4 import verify
        verify(source, output, DENSE_SHA)


@model_io()
def _convert(source, output, dry_run, *, layers, embedding):
    src = GgufHeader(source)
    if src.values.get("general.architecture") != "muse-glimmer":
        raise ValueError("expected Muse-Glimmer")
    planned, geometry = _plan(src, 4, 1)
    if set(geometry) != set(range(layers)) or any(g[:2] != (embedding, 19968) for g in geometry.values()):
        raise ValueError(f"expected {layers} layers of {embedding} x 19968")
    width = max(BLOCKS) * 256
    for t in planned:
        if t.dense is None:
            continue
        if GGML_TYPES[t.dense.type_id][0] != "Q4_K":
            raise ValueError(t.name + " must be Q4_K")
        t.type_id = t.dense.type_id
        t.sizes = tuple(n * 256 for n in BLOCKS)
        t.starts = tuple(sum(t.sizes[:i]) for i in range(4))
        t.stack_ff = width
        t.dims[0 if t.role == "down" else 1] = width
    records = list(src.records)
    for key, value in (("expert_count", 4), ("expert_used_count", 4), ("expert_feed_forward_length", width)):
        _set_int_kv(records, "muse-glimmer." + key, value)
    size = _estimate_bytes(records, planned, src.alignment)
    print("Planned bytes", size, flush=True)
    if dry_run:
        return
    if output.exists() or output.with_name(output.name + ".tmp").exists():
        raise FileExistsError(output)
    _write(source, output, src, records, planned, 1 << 20, stack_writer=write_stack)
    if output.stat().st_size != size:
        raise ValueError("output size mismatch")
    GgufHeader(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    convert(args.source, args.output, args.dry_run)
