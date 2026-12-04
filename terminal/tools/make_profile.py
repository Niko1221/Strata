"""tools/make_profile.py - the expert-cache profile (`data/expert-profile.bin`): every (layer, expert) pair, ranked.

`--expert-cache auto` fills the VRAM slots it can afford with the profile's pairs in order, so the ranking decides
which experts start resident (the adaptive tier then swaps in what a conversation routes most).  A profile that
ranks fewer pairs than a card can hold caps the cache (issue #46: a 32 GB card stopped at 8,000 slots); this tool
writes one that ranks every pair of the model it is told about.

The order: the base profile's ranking (default: the shipped data/expert-profile.bin), then the pairs your routing
traces used, most frequent first, then every pair still missing, interleaved across the layers.  The base is only
*appended to*, never reordered - and a base that already ranks every pair makes a trace a no-op.  `--reorder` ranks
the traces first and lets the base fill the rest, which is how a workload's trace decides the top; `--no-base` drops
the base entirely.

WATCH THE BASE: `take()` skips a pair it has already ranked, so a base that ranks every pair cannot be moved by any
trace - the output is the base again.  `--reorder` (traces first) or `--no-base` is what makes a trace decide the
top.  Which ordering is in use is not cosmetic: the layer-split cost model reads this RANKING as if it were a
frequency curve, and the coverage curve in src/program/generate.cpp carries the measured hit rates that say how far
off that goes (94.9% claimed against 69.2% measured at 5,805 pairs held, on the IQ3_S 4-way rig).

THE SHAPE (layers x experts) belongs to the model, not to this file.  It was two module constants (48 x 512,
Flash-Next), so any other shape - Qwen4-35B-A3B is 40 x 256 - had to be patched into the source, and a run that
forgot the patch wrote a header claiming one shape with another's table.  Give it with `--pack` (read from the
pack's native_experts.txt: the layer rows, and the `(n_expert N)` field the packer records) or with
`--n-layer`/`--n-expert`; with none of them the Flash-Next default 48 x 512 is used, which is what the shipped
data/expert-profile.bin is.  A base whose shape differs from the requested one is an error, not a conversion.

    python tools/make_profile.py [TRACE ...] [--pack PACK | --n-layer 40 --n-expert 256]
                                 [--base data/expert-profile.bin | --no-base] [--reorder] [--out PATH]

A routing trace comes from a one-shot engine run with `--dump-routing FILE` (a prompt typical of your use; the
routed experts of every layer and position are written).  Point the model config's `--expert-profile` at the result.
"""
import argparse
import re
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LAYERS, DEFAULT_EXPERTS = 48, 512      # Flash-Next, the shape of the shipped profile
MAGIC, VERSION = b"STRP", 1


def shape_from_pack(pack_dir):
    """(layers, experts) from a pack's native_experts.txt: one row per trunk layer, header carries n_expert.

    A pack without that file (a Q2_0 pack, or a model whose experts are not native) cannot describe its shape
    here; say so instead of guessing the Flash-Next default.
    """
    path = Path(pack_dir) / "native_experts.txt"
    if not path.is_file():
        raise SystemExit(f"{path}: no native_experts.txt, so the pack does not name its layers and experts; "
                         f"pass --n-layer/--n-expert instead")
    layers, experts = 0, None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = re.search(r"\(n_expert (\d+)", line)
            if m:
                experts = int(m.group(1))
            continue
        layers += 1
    if layers <= 0:
        raise SystemExit(f"{path}: no layer rows")
    if experts is None:
        raise SystemExit(f"{path}: the header names no n_expert; pass --n-expert")
    return layers, experts


def read_profile(path, n_layer, n_expert):
    blob = Path(path).read_bytes()
    if blob[:4] != MAGIC:
        raise SystemExit(f"{path}: not a Strata profile")
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    if (nl, ne) != (n_layer, n_expert):
        raise SystemExit(f"{path}: {nl}x{ne}, not {n_layer}x{n_expert} (the model's shape; pass --pack or "
                         f"--n-layer/--n-expert to change what is expected)")
    return [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def read_trace(path, n_layer, n_expert):
    """(layer, k, k expert ids, k weights) records, as `--dump-routing` writes them."""
    blob = Path(path).read_bytes()
    off, freq = 0, defaultdict(int)
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        if k < 0 or off + 8 * k > len(blob):
            raise SystemExit(f"{path}: truncated record at byte {off - 8} (k={k})")
        for e in struct.unpack_from("<%di" % k, blob, off):
            if 0 <= layer < n_layer and 0 <= e < n_expert:
                freq[(layer, e)] += 1
        off += 8 * k                                    # the ids and the weights
    return freq


def write_profile(path, ranked, n_layer, n_expert):
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (layer, e) in enumerate(ranked):
        if 0 <= layer < n_layer and 0 <= e < n_expert:
            table[layer][e] = slot
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<5I", VERSION, n_layer, n_expert, len(ranked), len(ranked)))
        for layer, e in ranked:
            f.write(struct.pack("<HH", layer, e))
        for layer in range(n_layer):
            f.write(struct.pack("<%di" % n_expert, *table[layer]))


def rank_profile(base_pairs, trace_freq, n_layer, n_expert, no_base=False, reorder=False):
    """The ranked (layer, expert) list and the counts it was built from (`base`, `trace`, `fill`).

    Default: the base's order, then the traces' pairs most frequent first, then the fill.  With `reorder` (or
    `no_base`) the traces' pairs come first, so a base that already ranks every pair no longer hides them; the base
    (unless `no_base`) and then the fill follow.  A base is never reordered against itself - it only ever fills."""
    ranked, seen, counts = [], set(), defaultdict(int)

    def take(pairs, key):
        for p in pairs:
            p = (int(p[0]), int(p[1]))
            if 0 <= p[0] < n_layer and 0 <= p[1] < n_expert and p not in seen:
                seen.add(p)
                ranked.append(p)
                counts[key] += 1

    trace_pairs = [p for p, _ in sorted(trace_freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    if no_base or reorder:
        take(trace_pairs, "trace")
    if not no_base:
        take(base_pairs, "base")
    if not (no_base or reorder):
        take(trace_pairs, "trace")
    take(((layer, e) for e in range(n_expert) for layer in range(n_layer)), "fill")
    return ranked, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="*", help="routing traces from --dump-routing")
    ap.add_argument("--pack", help="a pack directory: read the shape from its native_experts.txt")
    ap.add_argument("--n-layer", type=int, help=f"trunk layers (default: the pack's, else {DEFAULT_LAYERS})")
    ap.add_argument("--n-expert", type=int, help=f"experts per layer (default: the pack's, else {DEFAULT_EXPERTS})")
    ap.add_argument("--base", default=str(ROOT / "data" / "expert-profile.bin"), help="ranking to keep first")
    ap.add_argument("--no-base", action="store_true", help="rank by the traces only")
    ap.add_argument("--reorder", action="store_true",
                    help="rank the traces' pairs before the base's (the base, then the fill, follow); needed with a "
                         "base that already ranks every pair, where --base alone cannot change the order")
    ap.add_argument("--out", default=str(ROOT / "data" / "expert-profile.bin"))
    a = ap.parse_args()

    pack_layers, pack_experts = shape_from_pack(a.pack) if a.pack else (None, None)
    n_layer = a.n_layer or pack_layers or DEFAULT_LAYERS
    n_expert = a.n_expert or pack_experts or DEFAULT_EXPERTS
    if a.pack and ((a.n_layer and a.n_layer != pack_layers) or (a.n_expert and a.n_expert != pack_experts)):
        raise SystemExit(f"--pack {a.pack} is {pack_layers}x{pack_experts}, but --n-layer/--n-expert say "
                         f"{n_layer}x{n_expert}: one of them is wrong")

    freq = defaultdict(int)
    for t in a.traces:
        for p, c in read_trace(t, n_layer, n_expert).items():
            freq[p] += c
    base_pairs = [] if a.no_base else read_profile(a.base, n_layer, n_expert)
    ranked, counts = rank_profile(base_pairs, freq, n_layer, n_expert, no_base=a.no_base, reorder=a.reorder)
    write_profile(a.out, ranked, n_layer, n_expert)
    assert read_profile(a.out, n_layer, n_expert) == ranked, "the profile did not survive the round trip"
    print(f"wrote {a.out}: {n_layer}x{n_expert}, {len(ranked)} ranked pairs ({counts['base']} from the base, "
          f"{counts['trace']} from the traces, {counts['fill']} filled in)")


if __name__ == "__main__":
    main()
