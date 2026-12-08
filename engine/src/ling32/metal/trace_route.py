#!/usr/bin/env python3
"""trace_route.py MODEL.strata TRACE.f32: per MoE layer, the router of one traced token recomputed in float64 from the engine's own router input:
logit error of the engine's gate GEMV, whether float64 picks the same 8 experts, and the gap between the 8th and 9th candidate (and between the 4th and 5th group)."""
import sys

import numpy as np

sys.path.insert(0, "C:/w-ling32-metal/engine/tests/ling32")
from ling32_pyref import StrataV11  # noqa: E402

m = StrataV11(sys.argv[1])
tr = np.fromfile(sys.argv[2], dtype=np.float32)
D, E, NL = 2560, 512, 42
stride = D + E + 16
tr = tr.reshape(NL, stride)
for il in range(2, NL):
    row = tr[il]
    cur = row[:D].astype(np.float64)
    rlog = row[D:D + E].astype(np.float64)
    idx = row[D + E:D + E + 8].view(np.int32)
    w = m.tensor(f"model.layers.{il}.mlp.gate.weight").astype(np.float64).reshape(E, D)
    bias = m.tensor(f"model.layers.{il}.mlp.gate.expert_bias").astype(np.float64)
    lg = w @ cur
    sig = 1.0 / (1.0 + np.exp(-lg))
    sc = sig + bias
    g = sc.reshape(8, 64)
    gs = np.sort(g, axis=1)[:, -2:].sum(axis=1)
    og = np.argsort(-gs)
    gap_g = gs[og[3]] - gs[og[4]]
    keep = og[:4]
    cand = np.concatenate([np.arange(64) + 64 * k for k in keep])
    o = cand[np.argsort(-sc[cand])]
    sel64 = set(o[:8].tolist())
    gap8 = sc[o[7]] - sc[o[8]]
    eng = set(int(i) for i in idx)
    print(f"layer {il:2d}: logit err (engine vs fp64 on its own input) {np.abs(lg - rlog).max():.2e}  same experts {eng == sel64}  gap 8/9 {gap8:.2e}  group gap 4/5 {gap_g:.2e}")
