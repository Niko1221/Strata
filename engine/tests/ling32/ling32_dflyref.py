#!/usr/bin/env python3
"""ling32_dflyref.py - the DFly-L5-B8 drafter of Ling-3.2-Air: fixture tensors and a float64 NumPy reference.

The maths is the hand-off pack's python_golden_ref/ling32_squant_dfly_drafter.py (LingDFlyDrafter.forward_parallel_backbone,
apply_hidden_correction, DFlyBlockLayer.forward_block_train), written here from that file for the `.strata v1.1` tensor names
(model.dfly.*) and with the S4_K weights decoded to float.  The reference uses the EXPANDED attention (kv_b_proj applied to every
context row), the engine uses the absorbed form; the two agree to float rounding.

    from ling32_dflyref import DflyRef
    r = DflyRef("file.strata")
    z = r.backbone(taps_ctx [Ctx, 5, D], h_final [D], anchor_emb [D])           # [B, D]
    h_out, conf = r.correct(z, pred_embs [B, D])
"""
from __future__ import annotations

import numpy as np

import ling32_pyref as P

DFLY_LAYERS = 5
DFLY_TAPS_FIXTURE = [1, 2, 3, 4, 5]     # the fixture has 6 layers; the real model taps [5, 17, 23, 29, 41]


def fixture_tensors(rng: np.random.Generator, c: dict, inter: int = 512, block: int = 8, vs: int = 256):
    """[(name, fmt, array)] of the 80 model.dfly.* tensors (Section 1) and [(name, fmt, array)] of the screen head (Section 2)."""
    D, H = c["hidden_size"], c["num_attention_heads"]
    KL, NOPE, ROPE, VH = c["kv_lora_rank"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    V = c["vocab_size"]
    nt = 5

    def rn(*shape, s=0.02):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def nw(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    t = []
    p = "model.dfly."
    t.append((p + "fc_proj.weight", "S4_K", rn(D, nt * D, s=0.03)))
    t.append((p + "fc_proj.bias", "F32", rn(D, s=0.02)))
    t.append((p + "w_fuse", "F32", rn(DFLY_LAYERS, nt, s=0.8)))
    for i in range(DFLY_LAYERS):
        t.append((p + f"cond_norms.{i}.weight", "F32", nw(D)))
    t.append((p + "enorm.weight", "F32", nw(D)))
    t.append((p + "hnorm.weight", "F32", nw(D)))
    t.append((p + "eh_proj.weight", "S4_K", rn(D, 2 * D, s=0.04)))
    t.append((p + "slot_pos_emb", "S4_K", rn(block, D, s=0.2)))
    for i in range(DFLY_LAYERS):
        q = p + f"layers.{i}."
        t.append((q + "input_layernorm.weight", "F32", nw(D)))
        t.append((q + "cond_proj.weight", "S4_K", rn(D, D, s=0.03)))
        t.append((q + "q_proj.weight", "S4_K", rn(H * (NOPE + ROPE), D, s=0.06)))
        t.append((q + "kv_a_proj_with_mqa.weight", "S4_K", rn(KL + ROPE, D, s=0.06)))
        t.append((q + "kv_a_layernorm.weight", "F32", nw(KL)))
        t.append((q + "kv_b_proj.weight", "S4_K" if KL % 256 == 0 else "F32", rn(H * (NOPE + VH), KL, s=0.1)))
        t.append((q + "g_proj.weight", "S4_K", rn(H, D, s=0.1)))
        t.append((q + "dense.weight", "S4_K", rn(D, H * VH, s=0.05)))
        t.append((q + "post_attention_layernorm.weight", "F32", nw(D)))
        t.append((q + "gate_proj.weight", "S4_K", rn(inter, D, s=0.06)))
        t.append((q + "up_proj.weight", "S4_K", rn(inter, D, s=0.06)))
        t.append((q + "down_proj.weight", "S4_K", rn(D, inter, s=0.05)))
    t.append((p + "hc_z_norm.weight", "F32", nw(D)))
    t.append((p + "hc_e_norm.weight", "F32", nw(D)))
    t.append((p + "hc_gate_proj.weight", "S4_K", rn(D, 2 * D, s=0.04)))
    t.append((p + "hc_up_proj.weight", "S4_K", rn(D, 2 * D, s=0.04)))
    t.append((p + "hc_down_proj.weight", "S4_K", rn(D, D, s=0.03)))
    t.append((p + "final_norm.weight", "F32", nw(D)))
    t.append((p + "conf_proj.weight", "S4_K", rn(1, D, s=0.2)))
    t.append((p + "conf_proj.bias", "F32", np.array([0.3], np.float32)))
    assert len(t) == 80, len(t)
    # Section 2: the 64K screen head (here vs rows): vocab_ids = a sorted random subset of the vocabulary, weight = those rows of a head
    ids = np.sort(rng.choice(V, size=vs, replace=False)).astype(np.int32)
    s2 = [("dfly_screen_head.vocab_ids", "I32", ids), ("dfly_screen_head.weight", "S4_K", rn(vs, D, s=0.1))]
    return t, s2


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rms(x, w, eps=1e-6):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * np.asarray(w, np.float64)


class DflyRef:
    def __init__(self, path: str):
        self.f = P.StrataV11(path)
        c = self.f.cfg
        self.D, self.H = c["hidden_size"], c["num_attention_heads"]
        self.KL, self.NOPE, self.ROPE, self.VH = c["kv_lora_rank"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        d = self.f.manifest["drafter"]
        self.taps, self.B = d["tap_layers"], d["block_size"]
        self.nt = len(self.taps)

        def T(n, sec=1):
            return self.f.tensor(n, sec).astype(np.float64)
        p = "model.dfly."
        self.fc_w, self.fc_b, self.w_fuse = T(p + "fc_proj.weight"), T(p + "fc_proj.bias"), T(p + "w_fuse")
        self.cond_norms = [T(p + f"cond_norms.{i}.weight") for i in range(DFLY_LAYERS)]
        self.enorm, self.hnorm, self.eh = T(p + "enorm.weight"), T(p + "hnorm.weight"), T(p + "eh_proj.weight")
        self.slot = T(p + "slot_pos_emb")
        self.L = []
        for i in range(DFLY_LAYERS):
            q = p + f"layers.{i}."
            self.L.append({k: T(q + n) for k, n in dict(ln1="input_layernorm.weight", cond="cond_proj.weight", q="q_proj.weight", kva="kv_a_proj_with_mqa.weight",
                                                      kvln="kv_a_layernorm.weight", kvb="kv_b_proj.weight", g="g_proj.weight", dense="dense.weight",
                                                      ln2="post_attention_layernorm.weight", gate="gate_proj.weight", up="up_proj.weight", down="down_proj.weight").items()})
        self.hc_z, self.hc_e = T(p + "hc_z_norm.weight"), T(p + "hc_e_norm.weight")
        self.hc_gate, self.hc_up, self.hc_down = T(p + "hc_gate_proj.weight"), T(p + "hc_up_proj.weight"), T(p + "hc_down_proj.weight")
        self.final_norm, self.conf_w, self.conf_b = T(p + "final_norm.weight"), T(p + "conf_proj.weight"), T(p + "conf_proj.bias")
        self.screen_ids = self.f.tensor("dfly_screen_head.vocab_ids", 2)
        self.screen_w = T("dfly_screen_head.weight", 2)

    def conditioning(self, taps):
        """taps [Ctx, nt, D] -> list of g^(i) [Ctx, D] (Eq. 10-12)."""
        Ctx = taps.shape[0]
        c = taps.reshape(Ctx, -1) @ self.fc_w.T + self.fc_b
        al = np.exp(self.w_fuse - self.w_fuse.max(-1, keepdims=True))
        al /= al.sum(-1, keepdims=True)
        return [rms(c + np.einsum("t,ctd->cd", al[i], taps), self.cond_norms[i]) for i in range(DFLY_LAYERS)]

    def backbone(self, taps, h_final, anchor_emb, return_layers=False):
        g = self.conditioning(np.asarray(taps, np.float64))
        z0 = np.concatenate([rms(anchor_emb, self.enorm), rms(h_final, self.hnorm)]) @ self.eh.T
        z = z0[None, :] + self.slot
        H, KL, NOPE, ROPE, VH, B = self.H, self.KL, self.NOPE, self.ROPE, self.VH, self.B
        outs = []
        for i, w in enumerate(self.L):
            gi = g[i]
            zn = rms(z, w["ln1"])
            zc = zn + (gi[-1] @ w["cond"].T)[None, :]
            q = (zc @ w["q"].T).reshape(B, H, NOPE + ROPE)
            kv_src = np.concatenate([gi, zc], 0)
            kva = kv_src @ w["kva"].T
            kvc = rms(kva[:, :KL], w["kvln"])
            kpe = kva[:, KL:]
            kvx = (kvc @ w["kvb"].T).reshape(-1, H, NOPE + VH)
            k = np.concatenate([kvx[..., :NOPE], np.broadcast_to(kpe[:, None, :], (kvx.shape[0], H, ROPE))], -1)
            v = kvx[..., NOPE:]
            s = np.einsum("bhd,khd->hbk", q, k) / np.sqrt(NOPE + ROPE)
            s -= s.max(-1, keepdims=True)
            pr = np.exp(s)
            pr /= pr.sum(-1, keepdims=True)
            att = np.einsum("hbk,khv->bhv", pr, v)
            gate = sigmoid(zc @ w["g"].T)
            att = (att * gate[:, :, None]).reshape(B, H * VH)
            z = z + att @ w["dense"].T
            z = z + (silu(rms(z, w["ln2"]) @ w["gate"].T) * (rms(z, w["ln2"]) @ w["up"].T)) @ w["down"].T
            outs.append(z.copy())
        return (z, outs) if return_layers else z

    def correct(self, z, pred_embs):
        """z [B, D], pred_embs [B, D] -> (h_out [B, D], conf [B])."""
        cat = np.concatenate([rms(z, self.hc_z), rms(pred_embs, self.hc_e)], -1)
        zh = z + (silu(cat @ self.hc_gate.T) * (cat @ self.hc_up.T)) @ self.hc_down.T
        h = rms(zh, self.final_norm)
        conf = sigmoid(h @ self.conf_w[0] + self.conf_b[0])
        return h, conf

    def screen_logits(self, h):
        return h @ self.screen_w.T
