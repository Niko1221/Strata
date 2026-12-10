"""tools/make_profile.py - the expert-cache profile (`data/expert-profile.bin`): every (layer, expert) pair, ranked.

`--expert-cache auto` fills the VRAM slots it can afford with the profile's pairs in order, so the ranking decides
which experts start resident (the adaptive tier then swaps in what a conversation routes most).  A profile that
ranks fewer pairs than a card can hold caps the cache (issue #46: a 32 GB card stopped at 8,000 slots); this tool
writes one that ranks all 24,576.

The order: the base profile's ranking (default: the shipped data/expert-profile.bin), then the pairs your routing
traces used, most frequent first, then every pair still missing, interleaved across the layers.  The base is only
*appended to*, never reordered - and the shipped profile already ranks all 24,576 pairs, so with it a trace is a
no-op.  `--reorder` ranks the traces first and lets the base fill the rest, which is how a workload's trace decides
the top; `--no-base` drops the base entirely.

WATCH THE BASE: `take()` skips a pair it has already ranked, and the shipped base ranks all 24,576, so a plain
`--base` run cannot be moved by any trace - the output is the base again.  `--reorder` (traces first) or
`--no-base` is what makes a trace decide the top.  Which ordering is in use is not cosmetic: the layer-split cost
model reads this RANKING as if it were a frequency curve, and the coverage curve in src/program/generate.cpp
carries the measured hit rates that say how far off that goes (94.9% claimed against 69.2% measured at 5,805 pairs
held, on the IQ3_S 4-way rig).

    python tools/make_profile.py [TRACE ...] [--base data/expert-profile.bin | --no-base] [--reorder] [--out PATH]
                                 [--n-expert 256]      (a pruned model: GSQ-RCO Coder keeps 256 of 512)

A routing trace comes from a one-shot engine run with `--dump-routing FILE` (a prompt typical of your use; the
routed experts of every layer and position are written).  Point the model config's `--expert-profile` at the result.
"""
import argparse
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_LAYER, N_EXPERT = 48, 512
MAGIC, VERSION = b"STRP", 1


def read_profile(path, n_expert=N_EXPERT):
    blob = Path(path).read_bytes()
    if blob[:4] != MAGIC:
        raise SystemExit(f"{path}: not a Strata profile")
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    if (nl, ne) != (N_LAYER, n_expert):
        raise SystemExit(f"{path}: {nl}x{ne}, not {N_LAYER}x{n_expert}")
    return [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def read_trace(path, n_expert=N_EXPERT):
    """(layer, k, k expert ids, k weights) records, as `--dump-routing` writes them."""
    blob = Path(path).read_bytes()
    off, freq = 0, defaultdict(int)
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        for e in struct.unpack_from("<%di" % k, blob, off):
            if 0 <= layer < N_LAYER and 0 <= e < n_expert:
                freq[(layer, e)] += 1
        off += 8 * k                                    # the ids and the weights
    return freq


def write_profile(path, ranked, n_expert=N_EXPERT):
    table = [[-1] * n_expert for _ in range(N_LAYER)]
    for slot, (layer, e) in enumerate(ranked):
        table[layer][e] = slot
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<5I", VERSION, N_LAYER, n_expert, len(ranked), len(ranked)))
        for layer, e in ranked:
            f.write(struct.pack("<HH", layer, e))
        for layer in range(N_LAYER):
            f.write(struct.pack("<%di" % n_expert, *table[layer]))


def identity_profile_kind(pairs, n_layer=None, n_expert=N_EXPERT):
    """Return `'layer-major'` or `'interleaved'` when `pairs` is an uncalibrated neutral table, else `None`."""
    nl = N_LAYER if n_layer is None else n_layer
    if nl <= 0 or n_expert <= 0 or len(pairs) != nl * n_expert:
        return None
    n = nl * n_expert
    if all(pairs[i] == (i // n_expert, i % n_expert) for i in range(n)):
        return "layer-major"
    if all(pairs[i] == (i % nl, i // nl) for i in range(n)):
        return "interleaved"
    return None


def is_identity_profile(pairs, n_layer=None, n_expert=N_EXPERT):
    """True when `pairs` is an uncalibrated layer-major or interleaved neutral table."""
    return identity_profile_kind(pairs, n_layer=n_layer, n_expert=n_expert) is not None


_SIDECAR_GGUF_RE = re.compile(r"(?:^|[-_.])(ple|mtp|mmproj|draft)(?:[-_.]|$)", re.IGNORECASE)
_SHARD_GGUF_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _knapsack_active(layer_bytes, n_layer):
    return (
        layer_bytes is not None
        and len(layer_bytes) >= n_layer
        and n_layer > 0
        and min(layer_bytes[:n_layer]) > 0
        and min(layer_bytes[:n_layer]) != max(layer_bytes[:n_layer])
    )


def read_gguf_layer_bytes(paths, n_layer=None, n_expert=None):
    """Extract per-layer single-expert byte sizes from one or more GGUF shards (header-only via gguf_reader).

    Returns `(layer_bytes, n_layer, n_expert)`. Raises SystemExit on unreadable/unsupported/ambiguous inputs.
    """
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from gguf_reader import GGUFFile

    ggufs = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            cands = sorted(x for x in p.glob("*.gguf") if not _SIDECAR_GGUF_RE.search(x.stem))
            shards = [x for x in cands if _SHARD_GGUF_RE.search(x.name)]
            if shards:
                ggufs.extend(shards)
            elif len(cands) > 1:
                raise SystemExit(
                    f"read_gguf_layer_bytes: multiple non-sharded .gguf files in {p}; pass explicit shard path(s)"
                )
            else:
                ggufs.extend(cands)
        else:
            ggufs.append(p)
    if not ggufs:
        raise SystemExit("read_gguf_layer_bytes: no .gguf files found")

    pat = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")
    per_layer = defaultdict(int)
    seen_tensors = set()
    meta_nl, meta_ne = n_layer, n_expert
    for gp in ggufs:
        try:
            gf = GGUFFile(gp)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"read_gguf_layer_bytes: cannot read {gp}: {exc}") from exc
        for k, v in gf.metadata.items():
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                if meta_nl is None and k.endswith(".block_count"):
                    meta_nl = v
                elif meta_ne is None and k.endswith(".expert_count"):
                    meta_ne = v
        for t in gf.tensors:
            m = pat.match(t.name)
            if not m:
                continue
            if t.name in seen_tensors:
                raise SystemExit(
                    f"read_gguf_layer_bytes: duplicate expert tensor {t.name!r} across input GGUFs; "
                    "pass shards of one model only"
                )
            seen_tensors.add(t.name)
            nb = t.expected_bytes()
            if nb is None:
                raise SystemExit(
                    f"read_gguf_layer_bytes: unsupported GGML tensor type {t.type_name} (id={t.type_id}, shape={t.shape}) for {t.name!r} in {gp}"
                )
            per_layer[int(m.group(1))] += nb
            if meta_ne is None and len(t.shape) >= 3:
                meta_ne = int(t.shape[-1])
    if not per_layer:
        raise SystemExit("read_gguf_layer_bytes: no blk.L.ffn_{gate,up,down,gate_up}_exps.weight tensors found")
    # Exclude auxiliary MTP blocks (e.g. blk.40.* when block_count == 40) when block_count metadata is known.
    if n_layer is None and meta_nl is not None:
        moe_blocks = sorted(b for b in per_layer.keys() if b < meta_nl)
    else:
        moe_blocks = sorted(per_layer.keys())
    nl = n_layer if n_layer is not None else len(moe_blocks)
    ne = meta_ne if meta_ne is not None else N_EXPERT
    if len(moe_blocks) == nl:
        layer_bytes = [per_layer[b] // ne for b in moe_blocks]
    else:
        layer_bytes = [per_layer.get(l, 0) // ne for l in range(nl)]
    if any(b <= 0 for b in layer_bytes):
        missing = [l for l, b in enumerate(layer_bytes) if b <= 0]
        raise SystemExit(f"read_gguf_layer_bytes: missing expert tensor sizes for layer(s) {missing[:8]}")
    return layer_bytes, nl, ne


def rank_profile(base_pairs, trace_freq, n_expert=N_EXPERT, no_base=False, reorder=False, layer_bytes=None):
    """The ranked (layer, expert) list and the counts it was built from (`base`, `trace`, `fill`).

    Default: the base's order, then the traces' pairs most frequent first, then the fill.  With `reorder` (or
    `no_base`) the traces' pairs come first, so a base that already ranks every pair no longer hides them; the base
    (unless `no_base`) and then the fill follow.  When `layer_bytes` carries heterogeneous per-layer expert blob sizes,
    trace pairs are ranked by byte-normalized density (`hits / layer_bytes[layer]`, knapsack hits per MiB)."""
    ranked, seen, counts = [], set(), defaultdict(int)

    def take(pairs, key):
        for p in pairs:
            p = (int(p[0]), int(p[1]))
            if p not in seen:
                seen.add(p)
                ranked.append(p)
                counts[key] += 1

    use_knapsack = _knapsack_active(layer_bytes, N_LAYER)
    if use_knapsack:
        trace_pairs = [
            p for p, _ in sorted(
                trace_freq.items(),
                key=lambda kv: (-(kv[1] / float(layer_bytes[kv[0][0]])) if 0 <= kv[0][0] < len(layer_bytes) else 0.0, -kv[1], kv[0]),
            )
        ]
    else:
        trace_pairs = [p for p, _ in sorted(trace_freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    if no_base or reorder:
        take(trace_pairs, "trace")
    if not no_base:
        take(base_pairs, "base")
    if not (no_base or reorder):
        take(trace_pairs, "trace")
    take(((layer, e) for e in range(n_expert) for layer in range(N_LAYER)), "fill")
    return ranked, counts


def main():
    global N_LAYER
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="*", help="routing traces from --dump-routing")
    ap.add_argument("--base", default=str(ROOT / "data" / "expert-profile.bin"), help="ranking to keep first")
    ap.add_argument("--no-base", action="store_true", help="rank by the traces only")
    ap.add_argument("--reorder", action="store_true",
                    help="rank the traces' pairs before the base's (the base, then the fill, follow); needed with a "
                         "base that already ranks every pair, where --base alone cannot change the order")
    ap.add_argument("--out", default=str(ROOT / "data" / "expert-profile.bin"))
    ap.add_argument("--n-expert", type=int, default=None, help="experts per layer (default 512, or read from --gguf)")
    ap.add_argument("--n-layer", type=int, default=None, help="routing layers (default 48; q4_lite is 40, or read from --gguf)")
    ap.add_argument("--gguf", nargs="+", default=None,
                    help="model GGUF shard(s) or directory: reads per-layer expert blob sizes for knapsack (hits/MiB) ranking")
    ap.add_argument("--layer-bytes", default="",
                    help="comma-separated per-layer expert byte sizes for knapsack (hits/MiB) ranking")
    ap.add_argument("--no-knapsack", action="store_true",
                    help="disable byte-density ranking even when --gguf or --layer-bytes is supplied")
    ap.add_argument("--audit", default="",
                    help="inspect an existing STRP profile and report whether it is a dummy identity table, then exit")
    a = ap.parse_args()

    if a.audit:
        blob = Path(a.audit).read_bytes()
        if len(blob) < 24 or blob[:4] != MAGIC:
            raise SystemExit(f"{a.audit}: not a Strata profile")
        ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
        if ver != VERSION:
            raise SystemExit(f"{a.audit}: unsupported Strata profile version {ver} (expected {VERSION})")
        if len(blob) < 24 + 4 * n:
            raise SystemExit(f"{a.audit}: truncated Strata profile ({len(blob)} bytes, need >= {24 + 4 * n})")
        pairs = [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]
        kind = identity_profile_kind(pairs, nl, ne)
        dummy = kind is not None
        kind_suffix = f" ({kind})" if kind else ""
        print(f"{a.audit}: {nl}x{ne} ({n} ranked, slots={slots}) | identity_dummy={dummy}{kind_suffix}")
        return

    if a.gguf and a.layer_bytes:
        ap.error("cannot pass both --gguf and --layer-bytes")

    layer_bytes = None
    inferred_nl, inferred_ne = None, None
    if a.gguf:
        layer_bytes, inferred_nl, inferred_ne = read_gguf_layer_bytes(a.gguf, n_layer=a.n_layer, n_expert=a.n_expert)
    elif a.layer_bytes:
        try:
            layer_bytes = [int(x.strip()) for x in a.layer_bytes.split(",") if x.strip()]
        except ValueError as exc:
            ap.error(f"--layer-bytes must be comma-separated positive integers: {exc}")
        if not layer_bytes or any(b <= 0 for b in layer_bytes):
            ap.error("--layer-bytes must contain positive integers")
        inferred_nl = len(layer_bytes)

    nl = a.n_layer if a.n_layer is not None else (inferred_nl if inferred_nl is not None else N_LAYER)
    ne = a.n_expert if a.n_expert is not None else (inferred_ne if inferred_ne is not None else N_EXPERT)
    if nl <= 0 or ne <= 0:
        ap.error("--n-layer and --n-expert must be positive")
    if layer_bytes is not None and len(layer_bytes) != nl:
        ap.error(f"--layer-bytes has {len(layer_bytes)} entries but --n-layer is {nl}")
    N_LAYER = nl

    if a.no_knapsack:
        layer_bytes = None

    freq = defaultdict(int)
    for t in a.traces:
        for p, c in read_trace(t, ne).items():
            freq[p] += c
    base_pairs = [] if a.no_base else read_profile(a.base, ne)
    base_kind = identity_profile_kind(base_pairs, nl, ne) if base_pairs else None
    if base_kind is not None and not (a.no_base or a.reorder):
        print(f"warning: {a.base} is an uncalibrated {base_kind} neutral table; "
              "pass --reorder or --no-base so traces override it", file=sys.stderr)
    ranked, counts = rank_profile(base_pairs, freq, ne, no_base=a.no_base, reorder=a.reorder, layer_bytes=layer_bytes)
    write_profile(a.out, ranked, ne)
    assert read_profile(a.out, ne) == ranked, "the profile did not survive the round trip"
    mode = "knapsack hits/byte" if _knapsack_active(layer_bytes, nl) else "raw frequency"
    print(f"wrote {a.out}: {len(ranked)} ranked pairs ({counts['base']} from the base, {counts['trace']} from the "
          f"traces, {counts['fill']} filled in; {mode})")


if __name__ == "__main__":
    main()
