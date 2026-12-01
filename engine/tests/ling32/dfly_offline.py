#!/usr/bin/env python3
"""dfly_offline.py FILE.strata DUMPDIR [first] [count] - offline drafter experiments on real target taps (from `strata-ling32 --spec dfly --dump-taps DIR --tokens prompt+continuation`).
Teacher-forced per-slot top-1 accuracy of the drafter (top-64 screen candidates rescored with lm_head, as the engine does) against the true continuation, for variants of how the
drafter is fed (context window, conditioning zeroed, rotary on the rope part, anchor offset).  The real file is only read for the drafter, the embedding rows and the lm_head rows used.
Usage: python -I -B dfly_offline.py FILE.strata DIR [first_pos] [n_pos]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ling32_dflyref as R
import ling32_pyref as P


def rope(x, pos, theta=6.0e6):
    """pair-interleaved rotary on the last dim (64) of x [..., 64] at integer positions pos (broadcast over x's leading dims)."""
    d = x.shape[-1]
    inv = 1.0 / theta ** (np.arange(0, d, 2) / d)
    ang = np.asarray(pos, np.float64)[..., None] * inv
    c, s = np.cos(ang), np.sin(ang)
    y = np.empty_like(x)
    y[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    y[..., 1::2] = x[..., 1::2] * c + x[..., 0::2] * s
    return y


class Row:
    def __init__(self, path):
        self.f = P.StrataV11(path)
        self.t = self.f.trunk
        self.raw = np.memmap(path, dtype=np.uint8, mode="r")
        D = self.f.cfg["hidden_size"]
        self.rowb = (D // 256) * 262

    def row(self, name, i):
        t = self.t[name]
        base = self.f.sec[1]["off"] + t["offset"] + int(i) * self.rowb
        return P.decode_sk(bytes(self.raw[base:base + self.rowb]), 8).astype(np.float64)


def backbone(r, taps, h_final, anchor_emb, rope_mode=0, p0=0, zero_taps=False):
    """the drafter block with optional rotary on the rope part: ctx rows at positions p0 .. p0 + Ctx - 1, block rows at Ctx + b (rope_mode 1)."""
    if zero_taps:
        taps = np.zeros_like(taps)
    g = r.conditioning(taps)
    z0 = np.concatenate([R.rms(anchor_emb, r.enorm), R.rms(h_final, r.hnorm)]) @ r.eh.T
    z = z0[None, :] + r.slot
    H, KL, NOPE, ROPE, VH, B = r.H, r.KL, r.NOPE, r.ROPE, r.VH, r.B
    Ctx = taps.shape[0]
    for i, w in enumerate(r.L):
        gi = g[i]
        zn = R.rms(z, w["ln1"])
        zc = zn + (gi[-1] @ w["cond"].T)[None, :]
        q = (zc @ w["q"].T).reshape(B, H, NOPE + ROPE)
        kv_src = np.concatenate([gi, zc], 0)
        kva = kv_src @ w["kva"].T
        kvc = R.rms(kva[:, :KL], w["kvln"])
        kpe = kva[:, KL:]
        if rope_mode:
            q = q.copy()
            q[..., NOPE:] = rope(q[..., NOPE:], (Ctx + np.arange(B))[:, None] + p0)
            kpe = rope(kpe, np.arange(Ctx + B) + p0)
        kvx = (kvc @ w["kvb"].T).reshape(-1, H, NOPE + VH)
        k = np.concatenate([kvx[..., :NOPE], np.broadcast_to(kpe[:, None, :], (kvx.shape[0], H, ROPE))], -1)
        v = kvx[..., NOPE:]
        s = np.einsum("bhd,khd->hbk", q, k) / np.sqrt(NOPE + ROPE)
        s -= s.max(-1, keepdims=True)
        pr = np.exp(s)
        pr /= pr.sum(-1, keepdims=True)
        att = np.einsum("hbk,khv->bhv", pr, v) * R.sigmoid(zc @ w["g"].T)[:, :, None]
        z = z + att.reshape(B, H * VH) @ w["dense"].T
        z2 = R.rms(z, w["ln2"])
        z = z + (R.silu(z2 @ w["gate"].T) * (z2 @ w["up"].T)) @ w["down"].T
    return z


def main():
    path, d = sys.argv[1], sys.argv[2]
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    r = R.DflyRef(path)
    rows = Row(path)
    D = r.D
    ids = np.fromfile(f"{d}/ids.i32", np.int32)
    T = len(ids)
    taps = np.fromfile(f"{d}/taps.f32", np.float32).reshape(T, r.nt, D).astype(np.float64)
    hfin = np.fromfile(f"{d}/hfin.f32", np.float32).reshape(T, D).astype(np.float64)
    B = r.B
    emb = {}

    def E(t):
        t = int(t)
        if t not in emb:
            emb[t] = rows.row("model.word_embeddings.weight", t)
        return emb[t]
    head = {}

    def Hrow(t):
        t = int(t)
        if t not in head:
            head[t] = rows.row("lm_head.weight", t)
        return head[t]
    variants = {
        "as the engine (ctx 64)": dict(W=96),
        "ctx 8": dict(W=8),
        "ctx 1 (anchor row only)": dict(W=1),
        "ctx 256": dict(W=256),
        "taps zeroed (no conditioning)": dict(W=64, zero=True),
        "rotary on the rope part": dict(W=64, rope=1),
        "every tap RMS-normalised": dict(W=64, norm=True),
        "tap 41 through the final norm": dict(W=64, lastnorm=True),
        "conditioning lags one position": dict(W=64, shift=True),
        "anchor hidden = pre-final-norm residual": dict(W=64, hpre=True),
    }
    positions = [p for p in range(first, min(T - B - 3, first + count))]
    print(f"{len(positions)} positions {positions[0]}..{positions[-1]} of {T}")
    only = sys.argv[5] if len(sys.argv) > 5 else None
    for name, v in variants.items():
        if only and only not in name:
            continue
        hit = np.zeros(B)
        tot = 0
        top5 = np.zeros(B)
        for p in positions:
            W = v["W"]
            lo = max(0, p + 1 - W)
            tp = taps[lo:p + 1]
            if v.get("norm"):     # every tap row through an RMSNorm without a weight (the scale of a normalised hidden state)
                tp = tp / np.sqrt((tp ** 2).mean(-1, keepdims=True) + 1e-6)
            if v.get("lastnorm"):  # tap 41 through the target's final RMSNorm
                tp = tp.copy()
                tp[:, 4] = R.rms(tp[:, 4], r.f.tensor("model.norm.weight"))
            if v.get("shift"):    # the anchor row of the conditioning is the PREVIOUS position (a one-token lag)
                tp = taps[max(0, lo - 1):p]
            hf = taps[p, 4] if v.get("hpre") else hfin[p]    # hpre: the anchor hidden is the residual BEFORE the final norm (what an MTP head normally reads)
            z = backbone(r, tp, hf, E(ids[p + 1]), rope_mode=v.get("rope", 0), p0=lo, zero_taps=v.get("zero", False))
            pred = np.stack([E(ids[p + 1 + k]) for k in range(B)])
            h, conf = r.correct(z, pred)
            scr = r.screen_logits(h)
            for k in range(B):
                cand = np.argsort(-scr[k], kind="stable")[:64]
                gid = r.screen_ids[cand]
                ex = np.array([Hrow(g) @ h[k] for g in gid])
                top = gid[np.argsort(-ex, kind="stable")]
                want = ids[p + 2 + k]
                hit[k] += top[0] == want
                top5[k] += want in top[:5]
            tot += 1
        print(f"{name:<34} top-1 per slot: " + " ".join(f"{x/tot:.2f}" for x in hit) + "   | top-5 slot0 %.2f" % (top5[0] / tot), flush=True)


if __name__ == "__main__":
    main()
