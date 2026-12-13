"""Build a Qwen4 STRP profile from a measured ranking and two expert budgets.

This offline tool needs SciPy >= 1.9. It never opens the weights for writing.
The engine chooses the final cut points at load time and can adapt them later.
"""
import argparse
import json
from pathlib import Path
import struct


def read_layout(layout, profile):
    raw = profile.read_bytes()
    magic, version, layers, experts, slots, count = struct.unpack_from("<4s5I", raw)
    if (magic, version, layers, experts) != (b"STRP", 1, 40, 256):
        raise ValueError("Expected a 40-layer, 256-expert Qwen4 STRP v1 ranking")
    if slots > count or count != layers * experts or len(raw) != 24 + count * 8:
        raise ValueError("A complete expert ranking is required")
    pairs = list(struct.iter_unpack("<HH", raw[24:24 + count * 4]))
    if len(set(pairs)) != count or any(i >= layers or j >= experts for i, j in pairs):
        raise ValueError("Invalid or duplicate expert coordinates")
    sizes = {}
    for line in layout.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if len(fields) < 8:
            raise ValueError("Expected native_experts.txt v3")
        layer, size = int(fields[0]), int(fields[4])
        if layer in sizes or not 0 <= layer < layers or size <= 0:
            raise ValueError("Invalid layer or expert size")
        sizes[layer] = size
    if len(sizes) != layers:
        raise ValueError("Missing layer sizes")
    return pairs, [sizes[layer] for layer, _ in pairs]


def place(sizes, vram, ram, file_mbps, host_mbps):
    """Multiple knapsack with one VRAM and one RAM bit per expert.

    The saved STRP contains ranks, not access counts. Use decreasing linear
    rank weights as a proxy. A RAM hit avoids the file read, a VRAM hit also
    avoids the host transfer. Compute and overlapping I/O are not modelled.
    """
    import numpy as np
    from scipy import sparse
    from scipy.optimize import LinearConstraint, milp

    if min(vram, ram) < 0 or not 0 < file_mbps < host_mbps or not np.isfinite(host_mbps):
        raise ValueError("Check the expert budgets and measured transfer rates")
    n = len(sizes)
    size = np.asarray(sizes, dtype=float) / 1024
    rank_value = np.arange(n, 0, -1, dtype=float) / n
    benefit = size * rank_value
    # For each item x+y<=1. With both bits zero it stays in the original GGUF.
    eye = sparse.eye(n, format="csc")
    matrix = sparse.vstack([sparse.hstack([eye, eye]), sparse.block_diag([size[None, :]] * 2)])
    constraints = LinearConstraint(matrix, 0, np.r_[np.ones(n), vram / 1024, ram / 1024])
    objective = np.r_[benefit * (1 + file_mbps / host_mbps), benefit]
    result = milp(-objective, integrality=1, bounds=(0, 1), constraints=constraints,
                  options={"time_limit": 30, "mip_rel_gap": 0.0001})
    if result.x is None and result.status != 1:
        raise RuntimeError(result.message)
    # A time limit can expire before the first integer solution. In that
    # case start empty and pack in rank order. Report no solver gap.
    bits = np.zeros(2 * n, dtype=int) if result.x is None else np.rint(result.x).astype(int)
    x, y = bits.reshape(2, n)
    if (x + y > 1).any() or x @ sizes > vram or y @ sizes > ram:
        raise ValueError("Solver returned an infeasible assignment")
    # The relative tolerance may leave a low-ranked item out even when it fits.
    free = [vram - x @ sizes, ram - y @ sizes]
    for i in np.flatnonzero(1 - x - y):
        for j, mask in enumerate((x, y)):
            if sizes[i] <= free[j]:
                mask[i] = 1
                free[j] -= sizes[i]
                break
    tiers = [np.flatnonzero(mask).tolist() for mask in (x, y, 1 - x - y)]
    return tiers, result.mip_gap if result.x is not None else None


def write_profile(path, pairs, tiers):
    order = [pairs[i] for tier in tiers for i in tier]
    table = [-1] * len(order)
    for slot, (layer, expert) in enumerate(order):
        table[layer * 256 + expert] = slot
    if -1 in table:
        raise ValueError("Incomplete placement")
    with path.open("xb") as out:
        out.write(struct.pack("<4s5I", b"STRP", 1, 40, 256, len(order), len(order)))
        out.write(b"".join(struct.pack("<HH", *pair) for pair in order))
        out.write(struct.pack(f"<{len(table)}i", *table))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("layout", "ranking", "output"):
        parser.add_argument(name, type=Path)
    for name in ("vram-mib", "ram-mib", "file-mbps", "host-mbps"):
        parser.add_argument("--" + name, type=int, required=True)
    args = parser.parse_args()
    pairs, sizes = read_layout(args.layout, args.ranking)
    tiers, gap = place(sizes, args.vram_mib << 20, args.ram_mib << 20, args.file_mbps, args.host_mbps)
    write_profile(args.output, pairs, tiers)
    report = {name: {"count": len(tier), "bytes": sum(sizes[i] for i in tier)}
              for name, tier in zip(("vram", "ram", "gguf"), tiers)}
    print(json.dumps({"estimated": report, "relative_gap": gap}))


if __name__ == "__main__":
    main()
