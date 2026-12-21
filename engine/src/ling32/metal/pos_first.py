#!/usr/bin/env python3
"""pos_first.py GOLDEN_DIR ENGINE_OUT_DIR ID THRESH: the first positions whose max top-64 logit error exceeds THRESH, with the error profile around the first one."""
import struct
import sys

import numpy as np

g, e, pid, th = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
z = np.load(f"{g}/{pid}.npz")
b = open(f"{e}/{pid}.tf.bin", "rb").read()
P, K = struct.unpack_from("<ii", b, 0)
off = 8
eid = np.frombuffer(b, np.int32, P * K, off).reshape(P, K)
off += P * K * 4
evl = np.frombuffer(b, np.float32, P * K, off).reshape(P, K)
gid, glg = z["tf_top_ids"][:P], z["tf_top_logits"][:P]
n = min(P, len(gid))
err = np.zeros(n)
for p in range(n):
    m = dict(zip(eid[p].tolist(), evl[p].tolist()))
    d = [abs(m[int(t)] - float(l)) for t, l in zip(gid[p], glg[p]) if int(t) in m]
    err[p] = max(d) if d else 99
bad = np.where(err > th)[0]
print("positions with err >", th, ":", len(bad), "first:", bad[:20].tolist())
if len(bad):
    f = int(bad[0])
    for p in range(max(0, f - 6), min(n, f + 8)):
        print(p, f"{err[p]:.3e}")
