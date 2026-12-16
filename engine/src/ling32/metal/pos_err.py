#!/usr/bin/env python3
"""pos_err.py GOLDEN_DIR ENGINE_OUT_DIR ID [BUCKET]: top-1 agreement and top-64 logit error of one job, bucketed by position."""
import struct
import sys

import numpy as np

g, e, pid = sys.argv[1], sys.argv[2], sys.argv[3]
bucket = int(sys.argv[4]) if len(sys.argv) > 4 else 256
z = np.load(f"{g}/{pid}.npz")
b = open(f"{e}/{pid}.tf.bin", "rb").read()
P, K = struct.unpack_from("<ii", b, 0)
off = 8
eid = np.frombuffer(b, np.int32, P * K, off).reshape(P, K)
off += P * K * 4
evl = np.frombuffer(b, np.float32, P * K, off).reshape(P, K)
gid, glg = z["tf_top_ids"][:P], z["tf_top_logits"][:P]
n = min(P, len(gid))
t1 = (eid[:n, 0] == gid[:n, 0])
err = np.zeros(n)
for p in range(n):
    m = dict(zip(eid[p].tolist(), evl[p].tolist()))
    d = [abs(m[int(t)] - float(l)) for t, l in zip(gid[p], glg[p]) if int(t) in m]
    err[p] = max(d) if d else 99
print("positions", n, "top1 mismatches", int((~t1).sum()))
for s in range(0, n, bucket):
    sl = slice(s, min(n, s + bucket))
    print(f"[{s:5d},{min(n, s + bucket):5d}) top1 miss {int((~t1[sl]).sum()):3d}  err median {np.median(err[sl]):.2e}  p90 {np.percentile(err[sl], 90):.2e}  max {err[sl].max():.2e}")
bad = np.where(~t1)[0]
print("first mismatches:", bad[:30].tolist())
