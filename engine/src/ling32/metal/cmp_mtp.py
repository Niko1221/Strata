#!/usr/bin/env python3
"""cmp_mtp.py FILE_A FILE_B D: compares two L32_MTP_DUMP files (float32 rows of D): max abs diff / rms of A, mean abs diff / rms, the worst row, and the same per row-block.  Owner PC (numpy)."""
import sys

import numpy as np

D = int(sys.argv[3])
a = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, D)
b = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, D)
n = min(len(a), len(b))
a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
rms = float(np.sqrt((a ** 2).mean()))
d = np.abs(a - b)
print("rows %d, rms(A) %.4e" % (n, rms))
print("max abs diff / rms: %.3e   mean abs diff / rms: %.3e" % (d.max() / rms, d.mean() / rms))
rowmax = d.max(axis=1) / np.sqrt((a ** 2).mean(axis=1) + 1e-30)
w = int(np.argmax(rowmax))
print("worst row %d: max abs diff / its rms %.3e; rows with that ratio above 1e-3: %d of %d" % (w, rowmax[w], int((rowmax > 1e-3).sum()), n))
print("nan in A: %d, in B: %d" % (int(np.isnan(a).sum()), int(np.isnan(b).sum())))
