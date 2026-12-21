#!/usr/bin/env python3
"""Extract a calibrated Qwen4-35B-A3B STRP v1 (81,944-byte) expert profile from a real `.strata` container.

Reads `sq.expert_profile_strp` from Section 1 of any Qwen4-35B-A3B `.strata` v1.1/v1.2 file (Compact, Balanced, or
Ultra) and writes an 81,944-byte STRP v1 file matching `engine/src/core/expert_cache.cpp:read_expert_profile` and
`terminal/strata_control/qwen4_family.py:write_uniform_profile`.

Real `.strata` data only: no synthetic fallback is ever generated.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

N_LAYER = 40
N_EXPERT = 256
N_TOTAL = N_LAYER * N_EXPERT
STRP_V1_BYTES = 4 + 20 + N_TOTAL * 4 + N_TOTAL * 4   # 81,944 bytes


def _decompress_zstd(data: bytes) -> bytes:
    try:
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(data).read()
    except ImportError:
        from compression import zstd
        return zstd.decompress(data)


def extract_records(strata_path: Path, n_layer: int = N_LAYER, n_expert: int = N_EXPERT) -> list[tuple[int, int, float, float, int]]:
    """Return `[(layer, expert, p_hit, p_hit_per_byte, slab_bytes), ...]` from Section 1 `sq.expert_profile_strp`."""
    strata_path = Path(strata_path)
    if not strata_path.is_file():
        raise FileNotFoundError(f".strata file not found: {strata_path}")

    with open(strata_path, "rb") as f:
        hdr = f.read(1024)
        if len(hdr) < 256 or not hdr.startswith(b"STRATA\x00"):
            raise ValueError(f"not a valid .strata container header: {strata_path}")
        s0_off, s0_ln = struct.unpack_from("<QQ", hdr, 0x20)
        s1_off, s1_ln = struct.unpack_from("<QQ", hdr, 0x20 + 64)
        if s0_ln == 0 or s1_ln == 0:
            raise ValueError(f"missing Section 0 or Section 1 in {strata_path}")
        f.seek(s0_off)
        man = json.loads(_decompress_zstd(f.read(s0_ln)).decode("utf-8"))
        t_strp = next((x for x in man.get("trunk_tensors", []) if x.get("name") == "sq.expert_profile_strp"), None)
        if t_strp is None:
            raise ValueError(f"sq.expert_profile_strp not found in {strata_path}")
        t_off, t_bytes = int(t_strp["offset"]), int(t_strp["bytes"])
        if t_off + t_bytes > s1_ln:
            raise ValueError(f"sq.expert_profile_strp runs past Section 1 in {strata_path}")
        f.seek(s1_off + t_off)
        raw = f.read(t_bytes)

    want = n_layer * n_expert
    if len(raw) < 8:
        raise ValueError(f"sq.expert_profile_strp payload truncated ({len(raw)} bytes)")
    magic, cnt = struct.unpack_from("<4sI", raw, 0)
    if magic != b"STRP" or cnt != want or len(raw) != 8 + cnt * 16:
        raise ValueError(f"unexpected STRP payload: magic={magic!r} cnt={cnt} len={len(raw)} (expected {want} records)")
    recs = [struct.unpack_from("<HHffI", raw, 8 + i * 16) for i in range(cnt)]
    seen: set[tuple[int, int]] = set()
    for l, e, _p, _pb, _b in recs:
        if not (0 <= l < n_layer and 0 <= e < n_expert):
            raise ValueError(f"out-of-range record ({l}, {e}) for {n_layer}x{n_expert}")
        if (l, e) in seen:
            raise ValueError(f"duplicate record ({l}, {e})")
        seen.add((l, e))
    return recs


def build_strp_v1(
    recs: list[tuple[int, int, float, float, int]],
    *,
    sort_by: str = "p_hit",
    n_layer: int = N_LAYER,
    n_expert: int = N_EXPERT,
) -> bytes:
    """Encode ranked records as an 81,944-byte STRP v1 binary (`expert_cache.cpp:read_expert_profile`)."""
    want = n_layer * n_expert
    if len(recs) != want:
        raise ValueError(f"expected {want} records, got {len(recs)}")
    if sort_by == "p_hit":
        ordered = sorted(recs, key=lambda r: (-r[2], r[0], r[1]))
    elif sort_by == "per_byte":
        ordered = sorted(recs, key=lambda r: (-r[3], r[0], r[1]))
    else:
        raise ValueError(f"unknown sort_by {sort_by!r} (expected 'p_hit' or 'per_byte')")

    table = [[-1] * n_expert for _ in range(n_layer)]
    ranked: list[tuple[int, int]] = []
    for slot, (l, e, _p, _pb, _b) in enumerate(ordered):
        ranked.append((l, e))
        table[l][e] = slot

    buf = bytearray()
    buf += b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, want, want)
    for l, e in ranked:
        buf += struct.pack("<HH", l, e)
    for l in range(n_layer):
        buf += struct.pack(f"<{n_expert}i", *table[l])
    return bytes(buf)


def verify_strp_v1(raw: bytes, n_layer: int = N_LAYER, n_expert: int = N_EXPERT) -> list[tuple[int, int]]:
    """Validate an STRP v1 blob identically to `expert_cache.cpp:read_expert_profile` plus inverse table consistency."""
    want = n_layer * n_expert
    expected_len = 24 + want * 4 + want * 4
    if len(raw) != expected_len:
        raise ValueError(f"expected {expected_len} bytes, got {len(raw)}")
    magic, ver, nl, ne, slots, n_ranked = struct.unpack_from("<4s5I", raw, 0)
    if magic != b"STRP" or ver != 1 or nl != n_layer or ne != n_expert or slots != want or n_ranked != want:
        raise ValueError(f"invalid STRP v1 header: {(magic, ver, nl, ne, slots, n_ranked)}")
    ranked = [struct.unpack_from("<HH", raw, 24 + i * 4) for i in range(n_ranked)]
    if len(set(ranked)) != want:
        raise ValueError("ranked list is not a bijection")
    table_off = 24 + want * 4
    for slot, (l, e) in enumerate(ranked):
        if not (0 <= l < n_layer and 0 <= e < n_expert):
            raise ValueError(f"out-of-range pair {(l, e)} at slot {slot}")
        got = struct.unpack_from("<i", raw, table_off + (l * n_expert + e) * 4)[0]
        if got != slot:
            raise ValueError(f"table[{l}][{e}]={got} != slot {slot}")
    return ranked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract calibrated Qwen4 STRP v1 profile from a real .strata file.")
    ap.add_argument("--strata", type=Path, help="Path to a Qwen4-35B-A3B-*.strata file")
    ap.add_argument("--out", type=Path, help="Output path for the 81,944-byte STRP v1 file")
    ap.add_argument("--sort", choices=("p_hit", "per_byte"), default="p_hit", help="Ranking key (default: p_hit)")
    ap.add_argument("--verify", type=Path, help="Verify an existing STRP v1 file and exit")
    args = ap.parse_args(argv)

    if args.verify is not None:
        raw = args.verify.read_bytes()
        ranked = verify_strp_v1(raw)
        print(f"OK: {args.verify} ({len(raw)} bytes, STRP v1 {N_LAYER}x{N_EXPERT}, top-3={ranked[:3]})")
        return 0

    if not args.strata or not args.out:
        ap.error("--strata and --out are required unless --verify is given")

    recs = extract_records(args.strata)
    raw = build_strp_v1(recs, sort_by=args.sort)
    ranked = verify_strp_v1(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(raw)

    tot_p = sum(r[2] for r in recs)
    p_map = {(r[0], r[1]): r[2] for r in recs}
    hit75 = sum(p_map[pair] for pair in ranked[: int(N_TOTAL * 0.75)]) / tot_p
    hit85 = sum(p_map[pair] for pair in ranked[: int(N_TOTAL * 0.85)]) / tot_p
    print(f"Wrote {args.out} ({len(raw)} bytes, sort={args.sort}, hit@75%={hit75*100:.2f}%, hit@85%={hit85*100:.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
