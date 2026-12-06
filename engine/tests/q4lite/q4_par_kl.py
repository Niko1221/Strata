#!/usr/bin/env python3
"""KL and top-1 agreement between two teacher-forced golden runs of strata-q4-lite (the DIR/<id>.tf.bin files: int32 rows, K; ids [rows, K]; logits [rows, K]; lse [rows]).

  python3 q4_par_kl.py DIR_A DIR_B      A = the reference run (e.g. the lone run), B = the run under test (e.g. batched slots)

Per row: KL(A || B) over A's top-K tokens with log-probs logit - lse (a token missing from B's top-K gets B's smallest logged probability minus 1 nat), plus whether the arg max agrees.
Prints the mean over all rows and the share of rows whose top-1 differs.  Standard library + numpy.
"""
import os, sys
import numpy as np


def load(path):
    with open(path, "rb") as f:
        rows, k = np.frombuffer(f.read(8), dtype="<i4")
        ids = np.frombuffer(f.read(rows * k * 4), dtype="<i4").reshape(rows, k)
        lg = np.frombuffer(f.read(rows * k * 4), dtype="<f4").reshape(rows, k)
        lse = np.frombuffer(f.read(rows * 4), dtype="<f4")
    return ids, lg - lse[:, None]


def main():
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    kls, flips, rows_n = [], 0, 0
    worst = (0.0, "")
    for name in sorted(os.listdir(a_dir)):
        if not name.endswith(".tf.bin"):
            continue
        pb = os.path.join(b_dir, name)
        if not os.path.exists(pb):
            continue
        ia, la = load(os.path.join(a_dir, name))
        ib, lb = load(pb)
        for r in range(len(ia)):
            pa = np.exp(la[r].astype(np.float64))
            d = dict(zip(ib[r].tolist(), lb[r].tolist()))
            floor = float(lb[r].min()) - 1.0
            lbr = np.array([d.get(t, floor) for t in ia[r].tolist()], dtype=np.float64)
            kl = float(np.sum(pa * (la[r].astype(np.float64) - lbr)))
            kls.append(kl)
            if worst[0] < kl:
                worst = (kl, "%s row %d" % (name, r))
            if int(ia[r][int(np.argmax(la[r]))]) != int(ib[r][int(np.argmax(lb[r]))]):
                flips += 1
            rows_n += 1
    kls = np.array(kls)
    print("rows %d  mean KL(A||B) %.6f  median %.6f  p99 %.6f  max %.6f (%s)  top-1 differs on %d rows (%.3f %%)" % (
        rows_n, kls.mean(), np.median(kls), np.percentile(kls, 99), kls.max(), worst[1], flips, 100.0 * flips / max(rows_n, 1)))


main()
