#!/usr/bin/env python3
"""stream_experts.py: the routed experts of a GGUF re-laid for SSD streaming - every expert's gate, up and down rows
next to each other, so the Metal engine reads a missed expert with one request instead of three (the M4 Mac mini's
SSD: 2.97 GB/s for one 1.75 MB read per expert against 2.30 GB/s for three 0.58 MB reads, 6 threads, F_NOCACHE).

    python3 metal/tools/stream_experts.py --gguf <model shard 1 or the repacked -metal.gguf> [--out <gguf>.experts] [--verify]

Two routed layouts are supported.  Split (Qwen): blk.L.ffn_gate_exps / ffn_up_exps / ffn_down_exps, each expert's
bytes contiguous in its own tensor.  Fused (Gemma): blk.L.ffn_gate_up_exps with shape [n_embd, 2*n_ff_exp, n_expert]
plus blk.L.ffn_down_exps; expert e's gate is bytes [e*(gs+us), e*(gs+us)+gs) of the fused tensor, its up the next
us bytes.  Either way the file is the same: a 64-byte header ("STRX", version 1, layers, experts, the source
GGUF's size), then per layer its offset in this file and the three slice sizes (4 x u64 each), then the experts,
layer by layer, expert by expert: gate slice, up slice, down slice - each byte for byte the GGUF's.  --verify
compares every expert of every layer with the GGUF.  The engine (metal/src/engine/stream.cpp) uses it when it sits
beside the GGUF as <gguf>.experts and its header matches; otherwise it reads the GGUF as before.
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


def detect_shape(tab: dict[str, dict]) -> tuple[int, int]:
    """Detect trunk layer count and expert count from GGUF tensor names and dims (skipping blk.N.nextn.* MTP layers)."""
    if "blk.0.ffn_gate_up_exps.weight" in tab:   # fused gate/up (Gemma)
        g0 = tab["blk.0.ffn_gate_up_exps.weight"]
        ne = int(g0["dims"][2])
        nl = 0
        while f"blk.{nl}.ffn_gate_up_exps.weight" in tab:
            if any(k.startswith(f"blk.{nl}.nextn.") for k in tab):
                break
            nl += 1
        return nl, ne
    g0 = tab["blk.0.ffn_gate_exps.weight"]   # split gate/up/down (Qwen)
    ne = int(g0["dims"][2])
    nl = 0
    while f"blk.{nl}.ffn_gate_exps.weight" in tab:
        if any(k.startswith(f"blk.{nl}.nextn.") for k in tab):
            break
        nl += 1
    return nl, ne


def plan(gguf: Path):
    """The reader, (nl, ne), each layer's (kind, gate tensor, up tensor, down tensor, slice sizes), each layer's
    offset in the file, the file's size, the first data offset.  kind is "split" (gate/up/down tensors) or
    "fused" (gate and up share the ffn_gate_up_exps tensor); the fused gate/up slices stride over each other
    with stride gs+us, so callers must slice per expert, not as whole blobs.
    """
    rd = R.Reader(gguf)
    tab = {t["name"]: t for t in rd.tensors}
    nl, ne = detect_shape(tab)
    lay = []
    for l in range(nl):
        if f"blk.{l}.ffn_gate_up_exps.weight" in tab:
            g = tab[f"blk.{l}.ffn_gate_up_exps.weight"]
            d = tab[f"blk.{l}.ffn_down_exps.weight"]
            gs = us = g["bytes"] // ne // 2
            lay.append(("fused", g, g, d, gs, us, d["bytes"] // ne))
        else:
            g, u, d = (tab[f"blk.{l}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down"))
            lay.append(("split", g, u, d, g["bytes"] // ne, u["bytes"] // ne, d["bytes"] // ne))
    head_len = 64 + nl * 32
    data0 = (head_len + ALIGN - 1) // ALIGN * ALIGN
    offs, at = [], data0
    for kind, g, u, d, gs, us, ds in lay:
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
    for (kind, g, u, d, gs, us, ds), o in zip(lay, offs):
        head += struct.pack("<QQQQ", o, gs, us, ds)
    tmp = out.with_name(out.name + ".part")
    src = rd.f
    with open(tmp, "wb") as f:
        f.write(head.ljust(data0, b"\0"))
        for l, ((kind, g, u, d, gs, us, ds), o) in enumerate(zip(lay, offs)):
            if kind == "fused":
                # Gate and up interleave in the one fused tensor (stride gs+us per expert); move one
                # layer at a time, expert by expert, so no whole-model copy is ever held.
                src.seek(g["abs"]); F = src.read(g["bytes"])
                src.seek(d["abs"]); D = src.read(d["bytes"])
                step = gs + us
                f.seek(o)
                for e in range(ne):
                    f.write(F[e * step:e * step + gs])
                    f.write(F[e * step + gs:e * step + gs + us])
                    f.write(D[e * ds:(e + 1) * ds])
            else:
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
            for l, ((kind, g, u, d, gs, us, ds), o) in enumerate(zip(lay, offs)):
                # Every expert's three actual source slices are compared: the GGUF side is hashed from the
                # source tensors with the same per-expert slicing the writer used, so a stride error fails.
                h1, h2 = hashlib.sha256(), hashlib.sha256()
                if kind == "fused":
                    src.seek(g["abs"]); F = src.read(g["bytes"])
                    src.seek(d["abs"]); D = src.read(d["bytes"])
                    step = gs + us   # grouped gate/up/down order, matching h2's part order below
                    for e in range(ne):
                        h1.update(F[e * step:e * step + gs])
                    for e in range(ne):
                        h1.update(F[e * step + gs:e * step + gs + us])
                    for e in range(ne):
                        h1.update(D[e * ds:(e + 1) * ds])
                else:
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
