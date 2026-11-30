#!/usr/bin/env python3
"""dfly_attn_mass.py FILE.strata DUMPDIR [pos] - where the drafter's block queries attend on real taps: softmax mass on the context rows (the target-conditioned prefix) versus the block's own rows,
per draft layer; and the size of each layer's attention / MLP residual update relative to the stream.  Usage: python -I -B dfly_attn_mass.py FILE DIR [pos]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ling32_dflyref as R
from dfly_offline import Row  # noqa: E402  (importing runs nothing: main() is guarded below)


def main():
    path, d = sys.argv[1], sys.argv[2]
    pos = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    r = R.DflyRef(path)
    rows = Row(path)
    ids = np.fromfile(f"{d}/ids.i32", np.int32)
    T = len(ids)
    taps = np.fromfile(f"{d}/taps.f32", np.float32).reshape(T, r.nt, r.D).astype(np.float64)
    hfin = np.fromfile(f"{d}/hfin.f32", np.float32).reshape(T, r.D).astype(np.float64)
    lo = max(0, pos + 1 - 64)
    tp = taps[lo:pos + 1]
    print(f"position {pos}, ctx rows {len(tp)}; tap rms per tap:", np.round(np.sqrt((tp ** 2).mean((0, 2))), 3))
    g = r.conditioning(tp)
    z0 = np.concatenate([R.rms(rows.row("model.word_embeddings.weight", ids[pos + 1]), r.enorm), R.rms(hfin[pos], r.hnorm)]) @ r.eh.T
    z = z0[None, :] + r.slot
    H, KL, NOPE, ROPE, VH, B = r.H, r.KL, r.NOPE, r.ROPE, r.VH, r.B
    Ctx = len(tp)
    print(f"z0 rms {np.sqrt((z0**2).mean()):.3f}, slot_pos rms {np.sqrt((r.slot**2).mean()):.3f}")
    for i, w in enumerate(r.L):
        gi = g[i]
        zn = R.rms(z, w["ln1"])
        cp = gi[-1] @ w["cond"].T
        zc = zn + cp[None, :]
        q = (zc @ w["q"].T).reshape(B, H, NOPE + ROPE)
        kv_src = np.concatenate([gi, zc], 0)
        kva = kv_src @ w["kva"].T
        kvc = R.rms(kva[:, :KL], w["kvln"])
        kpe = kva[:, KL:]
        kvx = (kvc @ w["kvb"].T).reshape(-1, H, NOPE + VH)
        k = np.concatenate([kvx[..., :NOPE], np.broadcast_to(kpe[:, None, :], (kvx.shape[0], H, ROPE))], -1)
        v = kvx[..., NOPE:]
        s = np.einsum("bhd,khd->hbk", q, k) / np.sqrt(NOPE + ROPE)
        s -= s.max(-1, keepdims=True)
        pr = np.exp(s)
        pr /= pr.sum(-1, keepdims=True)
        mass_ctx = pr[:, :, :Ctx].sum(-1).mean()
        att = np.einsum("hbk,khv->bhv", pr, v) * R.sigmoid(zc @ w["g"].T)[:, :, None]
        da = att.reshape(B, H * VH) @ w["dense"].T
        z = z + da
        z2 = R.rms(z, w["ln2"])
        dm = (R.silu(z2 @ w["gate"].T) * (z2 @ w["up"].T)) @ w["down"].T
        z = z + dm
        rz = lambda a: float(np.sqrt((a ** 2).mean()))
        print(f"layer {i}: attention mass on the {Ctx} context rows {mass_ctx:.3f}; |cond_proj(g)| / |zn| {rz(cp)/rz(zn):.3f}; |attn update| / |z| {rz(da)/rz(z):.3f}; |mlp update| / |z| {rz(dm)/rz(z):.3f}")


main()
