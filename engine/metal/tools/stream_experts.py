#!/usr/bin/env python3
"""stream_experts.py: the routed experts of a GGUF re-laid for SSD streaming - every expert's gate, up and down rows
next to each other, so the Metal engine reads a missed expert with one request instead of three (the M4 Mac mini's
SSD: 2.97 GB/s for one 1.75 MB read per expert against 2.30 GB/s for three 0.58 MB reads, 6 threads, F_NOCACHE).

    python3 metal/tools/stream_experts.py --gguf <model shard 1 or the repacked -metal.gguf> [--out <gguf>.experts] [--verify]

The file: a 64-byte header ("STRX", version 1, 48 layers, 512 experts, the source GGUF's size), then per layer its
offset in this file and the three slice sizes (4 x u64 each), then the experts, layer by layer, expert by expert:
gate slice, up slice, down slice - each byte for byte the GGUF's.  --verify compares every expert with the GGUF.
The engine (metal/src/engine/stream.cpp) uses it when it sits beside the GGUF as <gguf>.experts and its header
matches; otherwise it reads the GGUF as before.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metal_repack as R  # noqa: E402

ALIGN = 16384


def detect_dims(tab: dict) -> tuple[int, int]:
    """Detect (n_layers, n_experts) from blk.<l>.ffn_gate_exps.weight tensors."""
    nl = 0
    while f"blk.{nl}.ffn_gate_exps.weight" in tab:
        nl += 1
    if nl == 0:
        raise KeyError("blk.0.ffn_gate_exps.weight")
    g0 = tab["blk.0.ffn_gate_exps.weight"]
    dims = g0.get("dims") or g0.get("shape") or ()
    ne = int(dims[2]) if len(dims) >= 3 and int(dims[2]) > 0 else 512
    return nl, ne


def plan(gguf: Path):
    """The reader, (nl, ne), each layer's (gate, up, down, slice sizes), each layer's offset in the file, the file's size, the
    first data offset."""
    rd = R.Reader(gguf)
    tab = {t["name"]: t for t in rd.tensors}
    nl, ne = detect_dims(tab)
    lay = []
    for l in range(nl):
        g, u, d = (tab[f"blk.{l}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down"))
        lay.append((g, u, d, g["bytes"] // ne, u["bytes"] // ne, d["bytes"] // ne))
    head_len = 64 + nl * 32
    data0 = (head_len + ALIGN - 1) // ALIGN * ALIGN
    offs, at = [], data0
    for g, u, d, gs, us, ds in lay:
        offs.append(at)
        at += ne * (gs + us + ds)
        at = (at + ALIGN - 1) // ALIGN * ALIGN
    return rd, nl, ne, lay, offs, at, data0


def size_bytes(gguf: Path) -> int:
    """The size the file for this GGUF will have (setup checks the free disk with it)."""
    rd, _, _, _, _, at, _ = plan(gguf)
    rd.f.close()
    return at


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    out = a.out or a.gguf.with_name(a.gguf.name + ".experts")
    rd, nl, ne, lay, offs, at, data0 = plan(a.gguf)
    head = struct.pack("<4sIIIQ", b"STRX", 1, nl, ne, os.path.getsize(a.gguf)).ljust(64, b"\0")
    for (g, u, d, gs, us, ds), o in zip(lay, offs):
        head += struct.pack("<QQQQ", o, gs, us, ds)
    tmp = out.with_name(out.name + ".part")
    src = rd.f
    with open(tmp, "wb") as f:
        f.write(head.ljust(data0, b"\0"))
        for l, ((g, u, d, gs, us, ds), o) in enumerate(zip(lay, offs)):
            src.seek(g["abs"]); G = src.read(g["bytes"])
            src.seek(u["abs"]); U = src.read(u["bytes"])
            src.seek(d["abs"]); D = src.read(d["bytes"])
            f.seek(o)
            f.write(b"".join(G[e * gs:(e + 1) * gs] + U[e * us:(e + 1) * us] + D[e * ds:(e + 1) * ds] for e in range(ne)))
            print(f"\r  layer {l + 1} / {nl}", end="", flush=True)
        f.truncate(at)
    print()
    if a.verify:
        with open(tmp, "rb") as f:
            for l, ((g, u, d, gs, us, ds), o) in enumerate(zip(lay, offs)):
                h1, h2 = hashlib.sha256(), hashlib.sha256()
                for t in (g, u, d):
                    src.seek(t["abs"])
                    h1.update(src.read(t["bytes"]))
                f.seek(o)
                blob = f.read(ne * (gs + us + ds))
                step = gs + us + ds
                for part, size, base in ((0, gs, 0), (1, us, gs), (2, ds, gs + us)):
                    h2.update(b"".join(blob[e * step + base:e * step + base + size] for e in range(ne)))
                if h1.digest() != h2.digest():
                    tmp.unlink()
                    sys.exit(f"verify FAILED at layer {l} (output removed)")
        print(f"verify: {nl} layers x {ne} experts identical to the GGUF")
    os.replace(tmp, out)
    print(f"{out}: {at / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
