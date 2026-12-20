"""Convert the Muse 30B Q4_K FFN to four block-aligned, all-active experts."""
import argparse
from pathlib import Path

import numpy as np

from dense_to_moe_gguf import (GgufHeader, _plan, _set_int_kv, _write, _estimate_bytes,
                               _copy_range, GGML_TYPES, CHUNK_BYTES)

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
    src.seek(base)
    raw = np.frombuffer(bytearray(src.read(t.dense.nbytes())), dtype=np.uint8).reshape(t.n_embd, sum(BLOCKS), 144)
    scales = raw[:, :, :4].view("<f2")
    with np.errstate(over="raise", invalid="raise"):
        scales *= 4
    if not np.isfinite(scales).all():
        raise ValueError("non-finite down projection scale")
    start = 0
    for blocks in BLOCKS:
        out = np.zeros((t.n_embd, max(BLOCKS), 144), dtype=np.uint8)
        out[:, :blocks] = raw[:, start:start+blocks]
        dst.write(out.tobytes())
        start += blocks


def convert(source, output, dry_run=False):
    src = GgufHeader(source)
    if src.values.get("general.architecture") != "muse-glimmer":
        raise ValueError("expected Muse-Glimmer")
    planned, geometry = _plan(src, 4, 1)
    if set(geometry) != set(range(52)) or any(g[:2] != (6656, 19968) for g in geometry.values()):
        raise ValueError("expected 52 layers of 6656 x 19968")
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
    _write(source, output, src, records, planned, CHUNK_BYTES, stack_writer=write_stack)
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
