#!/usr/bin/env python3
"""cmp_layers.py GOLDEN_DIR ENGINE_OUT_DIR ID: per-layer residual at the last prompt position, engine (<id>.layers.f32) against the golden's layer_out_last."""
import sys

import numpy as np

g, e, pid = sys.argv[1], sys.argv[2], sys.argv[3]
ref = np.load(f"{g}/{pid}.npz")["layer_out_last"].astype(np.float64)
eng = np.fromfile(f"{e}/{pid}.layers.f32", dtype=np.float32).reshape(42, 2560).astype(np.float64)
for il in range(42):
    d = np.abs(ref[il] - eng[il]).max()
    print(f"layer {il:2d}: maxabs {d:.3e}  rel {d / np.abs(ref[il]).max():.3e}")
