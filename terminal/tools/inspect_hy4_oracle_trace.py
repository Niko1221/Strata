#!/usr/bin/env python3
"""Validate and summarize a HY4ORCL1 or Q4EXORC1 Qwen4 Oracle trace (stdlib only)."""
from __future__ import annotations

import argparse
import collections
import json
import math
import struct
import sys
from pathlib import Path


MAGICS = {b"HY4ORCL1", b"Q4EXORC1"}
ENDIAN_MARKER = 0x01020304


def read_exact(stream, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"truncated trace: expected {size} bytes, got {len(data)}")
    return data


def inspect(path: Path) -> dict:
    by_block: collections.Counter[int] = collections.Counter()
    by_expert: collections.Counter[int] = collections.Counter()
    positions: set[int] = set()
    records = invalid_ids = nonfinite = 0
    with path.open("rb") as stream:
        magic = read_exact(stream, 8)
        if magic not in MAGICS:
            raise ValueError("not a HY4ORCL1 or Q4EXORC1 trace")
        raw = read_exact(stream, 20)
        little = struct.unpack("<5I", raw)
        if little[1] == ENDIAN_MARKER:
            endian, fields = "<", little
        else:
            big = struct.unpack(">5I", raw)
            if big[1] != ENDIAN_MARKER:
                raise ValueError("invalid endian marker")
            endian, fields = ">", big
        version, _marker, n_embd, n_experts, top_k = fields
        if version != 1:
            raise ValueError(f"unsupported trace version: {version}")
        if not (0 < n_embd <= 1_000_000 and 0 < n_experts <= 1_000_000 and 0 < top_k <= n_experts):
            raise ValueError("implausible tensor geometry in header")
        record_header = struct.Struct(endian + "4I")
        float_fmt = struct.Struct(endian + f"{n_embd}f")
        ids_fmt = struct.Struct(endian + f"{top_k}i")
        while True:
            raw_header = stream.read(record_header.size)
            if not raw_header:
                break
            if len(raw_header) != record_header.size:
                raise ValueError("truncated record header")
            block, position, feature_count, route_count = record_header.unpack(raw_header)
            if feature_count != n_embd or route_count != top_k:
                raise ValueError(f"record {records}: shape differs from file header")
            features = read_exact(stream, float_fmt.size)
            values = float_fmt.unpack(features)
            nonfinite += sum(not math.isfinite(value) for value in values)
            ids = ids_fmt.unpack(read_exact(stream, ids_fmt.size))
            invalid_ids += sum(expert < 0 or expert >= n_experts for expert in ids)
            by_expert.update(expert for expert in ids if 0 <= expert < n_experts)
            by_block[block] += 1
            positions.add(position)
            records += 1
    return {
        "format": magic.decode("ascii"),
        "version": version,
        "endianness": "little" if endian == "<" else "big",
        "n_embd": n_embd,
        "n_experts": n_experts,
        "top_k": top_k,
        "records": records,
        "unique_positions": len(positions),
        "position_min": min(positions) if positions else None,
        "position_max": max(positions) if positions else None,
        "records_by_block": dict(sorted(by_block.items())),
        "most_common_experts": [
            {"expert": expert, "selections": count}
            for expert, count in by_expert.most_common(20)
        ],
        "invalid_expert_ids": invalid_ids,
        "nonfinite_feature_values": nonfinite,
        "valid": records > 0 and invalid_ids == 0 and nonfinite == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="path written by HY4_FLASH_ORACLE_TRACE or STRATA_QWEN4_ORACLE_TRACE")
    args = parser.parse_args()
    try:
        result = inspect(args.trace)
    except (OSError, ValueError, struct.error) as exc:
        print(f"trace validation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
