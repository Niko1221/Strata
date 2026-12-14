#!/usr/bin/env python3
"""cmp_dump.py REF_DIR ENGINE_DIR N D V NL : compares the --dump files of ling32-metal with the ling32_pyref.py reference (float64 NumPy).
Prints per layer the max-abs and relative error of the residual, the routing agreement, and the logits error / top-1 agreement."""
import os
import sys

import numpy as np

ref, eng = sys.argv[1], sys.argv[2]
N, D, V, NL = (int(a) for a in sys.argv[3:7])


def ld(d, name, dt, shape):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    return np.fromfile(p, dtype=dt).reshape(shape)


e = ld(ref, "embed.f32", np.float32, (N, D)), ld(eng, "embed.f32", np.float32, (N, D))
print("embed  maxabs %.3e" % np.abs(e[0] - e[1]).max())
for il in range(NL):
    a, b = ld(ref, f"x_out_{il}.f32", np.float32, (N, D)), ld(eng, f"x_out_{il}.f32", np.float32, (N, D))
    if a is None or b is None:
        print(f"layer {il}: missing")
        continue
    err = np.abs(a - b).max()
    rel = err / max(1e-12, np.abs(a).max())
    ri, ei = ld(ref, f"route_idx_{il}.i32", np.int32, (N, 8)), ld(eng, f"route_idx_{il}.i32", np.int32, (N, 8))
    msg = ""
    if ri is not None and ei is not None:
        same_sets = sum(set(ri[t]) == set(ei[t]) for t in range(N))
        same_order = int((ri == ei).all(axis=1).sum())
        rw, ew = ld(ref, f"route_w_{il}.f32", np.float32, (N, 8)), ld(eng, f"route_w_{il}.f32", np.float32, (N, 8))
        msg = f"  routes: sets {same_sets}/{N} order {same_order}/{N} w maxabs {np.abs(rw - ew).max():.2e}"
    print(f"layer {il}: maxabs {err:.3e} rel {rel:.3e}{msg}")
nr = min(N, 8)
a = ld(ref, "logits.f32", np.float32, (-1, V))[-nr:]
b = ld(eng, "logits.f32", np.float32, (-1, V))[-nr:]
print("logits maxabs %.3e  top-1 agree %d/%d (last rows)" % (np.abs(a - b).max(), int((a.argmax(1) == b.argmax(1)).sum()), nr))
