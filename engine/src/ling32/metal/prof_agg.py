#!/usr/bin/env python3
"""prof_agg.py PROFILE.txt N POS0 [NKDA NMLA]: totals the per-dispatch profile of one KDA layer and one MLA layer (prof_prefill.sh) over NKDA (35) and NMLA (7) layers, by kernel, for ONE chunk of N tokens that starts at
position POS0 (the profile is taken at the end of the prompt).  Prints the top kernels with ms per chunk, the share, and where the work is known the achieved TFLOP/s (matrix products counted as the 2 fp16 products
hi / lo that are actually run).  Owner PC, stdlib only."""
import re
import sys
from collections import defaultdict

path, N, POS0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
NK = int(sys.argv[4]) if len(sys.argv) > 4 else 35
NM = int(sys.argv[5]) if len(sys.argv) > 5 else 7
D, I_MOE, TOPK = 2560, 768, 8

blocks = {}
cur = None
for line in open(path):
    m = re.match(r"\[layer \d+ \((KDA|MLA)\)", line)
    if m:
        cur = m.group(1)
        blocks[cur] = []
        continue
    m = re.match(r"  (\w+) +([0-9.]+) us +grid (\d+) x (\d+) x (\d+)", line)
    if m and cur:
        blocks[cur].append((m.group(1), float(m.group(2)), int(m.group(3)), int(m.group(4))))

# K of the dense matrix-unit GEMMs by order inside a layer (rows = grid x * 64)
def gemm_flops(entries):
    out = []
    seen40 = 0
    for name, us, gx, gy in entries:
        if not name.startswith("mm_dense"):
            out.append(0.0)
            continue
        rows = gx * 64
        if rows in (20480, 6144, 576, 768):
            K = D
        elif rows == 2560:
            K = 4096 if seen40 == 0 else I_MOE
            seen40 += 1
        else:
            K = D
        out.append(2.0 * 2.0 * N * rows * K)   # 2 products (hi, lo) x 2 flops per multiply-add
    return out


rows_out = defaultdict(lambda: [0.0, 0.0])   # name -> [ms per chunk, flops per chunk]
for kind, cnt in (("KDA", NK), ("MLA", NM)):
    ent = blocks.get(kind, [])
    fl = gemm_flops(ent)
    for (name, us, gx, gy), f in zip(ent, fl):
        key = name
        rows_out[key][0] += us / 1000.0 * cnt
        rows_out[key][1] += f * cnt
        if name == "moe_mm_gu_16_2":
            rows_out[key][1] += 2.0 * 2.0 * N * TOPK * (2 * I_MOE) * D * cnt
        if name == "moe_mm_dn_16_2":
            rows_out[key][1] += 2.0 * 2.0 * N * TOPK * D * I_MOE * cnt
        if name == "mla_attn_mpp":
            keys = N * (POS0 + N / 2.0)   # causal: the sum of the key counts of the chunk's tokens
            rows_out[key][1] += keys * 32 * (576 + 512) * 2 * 3 * cnt   # 32 heads, S = Q K^T (576) and O = P V (512), 3 fp16 products each
total = sum(v[0] for v in rows_out.values())
print("chunk of %d tokens at position %d: %d KDA + %d MLA layers, profiled sum %.0f ms = %.0f tok/s (the sidecar layer and gaps between command buffers are not in it)" % (N, POS0, NK, NM, total, N / (total / 1000.0)))
print("%-22s %9s %6s %12s" % ("kernel", "ms/chunk", "share", "TFLOP/s"))
for name, (ms, fl) in sorted(rows_out.items(), key=lambda kv: -kv[1][0])[:10]:
    tf = "%.1f" % (fl / (ms / 1000.0) / 1e12) if fl > 0 else "-"
    print("%-22s %9.1f %5.1f%% %12s" % (name, ms, 100.0 * ms / total, tf))
