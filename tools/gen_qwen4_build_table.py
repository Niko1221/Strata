#!/usr/bin/env python3
"""C2: Single generated Qwen4-35B-A3B build table from GGUF metadata & family catalog.

Computes exact VRAM need (GiB) using the Section 3 / C2 rule:
    need_gib = (weights_without_embd_and_blk40_gib) + 2.49 + draft_gib
where draft_gib = 0.56 (in-file blk.40) or 0.90 (fetched BF16 MTP), and adjusts for
context > 32K GPU-resident KV (+1.1 GiB at 128K) and card-class offsets (-0.6 GiB on 16 GB).

Usage:
    python tools/gen_qwen4_build_table.py --out terminal/data/qwen4-builds.json
    python tools/gen_qwen4_build_table.py --check terminal/data/qwen4-builds.json
    python tools/gen_qwen4_build_table.py --from-gguf path/to/model.gguf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = ROOT / "terminal"
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

GIB = 1 << 30
OVERHEAD_GIB = 2.49
DRAFT_IN_FILE_GIB = 0.56
DRAFT_FETCHED_GIB = 0.90
KV_EXTRA_128K_GIB = 1.10


def estimate_need_gib_from_gguf(gguf_path: Path, *, mtp_in_file: bool = False) -> dict:
    """Compute exact C2 VRAM need (GiB) from a local GGUF file's header metadata without reading weights."""
    tools_dir = TERMINAL / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import gguf_reader as G  # noqa: E402

    with open(gguf_path, "rb") as f:
        hdr = G.read_header(f)
    total_bytes = 0
    excluded_bytes = 0
    n_tensors = len(hdr.tensors)
    has_blk40 = False
    has_ple = False
    for t in hdr.tensors:
        nbytes = int(getattr(t, "nbytes", 0) or 0)
        name = str(t.name)
        if name.startswith("blk.40."):
            has_blk40 = True
            excluded_bytes += nbytes
            continue
        if name in ("per_layer_token_embd.weight", "token_embd.weight"):
            if name == "per_layer_token_embd.weight":
                has_ple = True
            excluded_bytes += nbytes
            continue
        total_bytes += nbytes
    weights_gib = total_bytes / GIB
    draft_gib = DRAFT_IN_FILE_GIB if (mtp_in_file or has_blk40) else DRAFT_FETCHED_GIB
    need_gib = round(weights_gib + OVERHEAD_GIB + draft_gib, 1)
    return {
        "file": gguf_path.name,
        "tensors": n_tensors,
        "has_blk40": has_blk40,
        "single_file_bundle": has_ple,
        "weights_gib": round(weights_gib, 2),
        "need_gib_32k_kv": need_gib,
        "need_gib_128k_kv": round(need_gib + KV_EXTRA_128K_GIB, 1),
    }


def build_table() -> dict:
    """Build the canonical Qwen4 GGUF catalog table from qwen4_family.GGUF_QUANTS."""
    from strata_control import qwen4_family as F  # noqa: E402

    rows = []
    for name, row in F.GGUF_QUANTS.items():
        shard1 = row["shard1"]
        ple_kind = row.get("ple") or F.GGUF_DEFAULT_PLE
        ple_info = F.GGUF_PLE_SHARDS.get(ple_kind, F.GGUF_PLE_SHARDS[F.GGUF_DEFAULT_PLE])
        repo, rev = F.gguf_source(name, "shard1")
        remote = row.get("remote") or f"{name}/{shard1[0]}"
        rows.append({
            "build": name,
            "title": row.get("title") or name,
            "hint": row.get("hint") or "",
            "menu": row.get("menu", True) is not False,
            "maker": row.get("maker") or ("ISTA-DASLab" if name in F.GSQ_BUILDS else "Unsloth"),
            "shard1_name": shard1[0],
            "shard1_bytes": int(shard1[1]),
            "shard1_sha256": str(shard1[2]),
            "ple_kind": ple_kind,
            "ple_bytes": int(ple_info[1]),
            "vram_min_gib": float(row["vram_min_gib"]),
            "extra_gb": float(row.get("extra_gb") or 0.0),
            "mtp_in_file": bool(row.get("mtp_in_file")),
            "top1": row.get("top1"),
            "kl": row.get("kl"),
            "backends": list(row.get("backends") or ("cuda", "hip", "sycl", "metal")),
            "repo": repo,
            "revision": rev,
            "remote": remote,
        })
    return {
        "schema_version": 1,
        "family": F.FAMILY,
        "formula": {
            "overhead_gib": OVERHEAD_GIB,
            "draft_in_file_gib": DRAFT_IN_FILE_GIB,
            "draft_fetched_gib": DRAFT_FETCHED_GIB,
            "kv_extra_128k_gib": KV_EXTRA_128K_GIB,
        },
        "builds": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate or verify the single Qwen4-35B-A3B build table (C2).")
    ap.add_argument("--out", type=Path, help="Write generated JSON build table to PATH.")
    ap.add_argument("--check", type=Path, help="Verify PATH matches the generated build table (exit 1 on drift).")
    ap.add_argument("--from-gguf", type=Path, help="Compute exact C2 VRAM need from a GGUF file header.")
    args = ap.parse_args(argv)

    if args.from_gguf:
        print(json.dumps(estimate_need_gib_from_gguf(args.from_gguf), indent=2))
        return 0

    rendered = json.dumps(build_table(), indent=2) + "\n"
    if args.check:
        if not args.check.is_file():
            print(f"MISSING: {args.check}", file=sys.stderr)
            return 1
        have = args.check.read_text(encoding="utf-8")
        if have != rendered:
            print(f"DRIFT: {args.check} is out of sync with qwen4_family.GGUF_QUANTS; regenerate with tools/gen_qwen4_build_table.py --out {args.check}", file=sys.stderr)
            return 1
        print(f"OK: {args.check} matches generated Qwen4 build table ({len(json.loads(rendered)['builds'])} builds)")
        return 0

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"Wrote {args.out} ({len(json.loads(rendered)['builds'])} builds)")
        return 0

    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
