#!/usr/bin/env python3
"""Torch reference + test-data generator + comparator for the Qwen4 token mixers (GDN, QSA attention + indexer).

Imports NO transformers internals: the functions below are pure-torch extractions of
phaseA-tests/qwen4/ref/modeling_qwen4_moe.py (torch_recurrent_gated_delta_rule, torch_chunk_gated_delta_rule, RMSNorm (1 + w), the gated RMSNorm,
causal_conv1d_update/fn, rotate_half / apply_rotary_pos_emb, the QSA indexer with prepare_compression_groups / select_compression_indices, eager attention
with the sigmoid output gate), reduced to the single-sequence, unpadded case (attention mask = the plain causal count).

  gen --scenario gdn|attn --n N | --ctx L --out DIR [--seed S]     write random-weight inputs at the REAL shapes + the float64 reference outputs
  cmp --dir DIR                                                     compare DIR/gpu/* (written by q4_attn_test) with the reference, print the error table
  selftest                                                          recurrent vs chunk reference agree; fp32 vs fp64 noise floor

Shapes (Qwen4-35B-A3B): GDN 16 key heads, 32 value heads, S = 128, conv 4; attention 16 q heads, 2 kv heads, head dim 256, partial rope 64, theta 1e7;
indexer 4 query heads + 1 key head of dim 128, group 4, budget 2048 tokens (512 groups).
Data files are raw little-endian float32 / int32 with a manifest.json (shapes), written next to the plan.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

DT = torch.float64   # the reference runs in float64: it is the truth the float32 GPU kernels are measured against

HK, HV, S, CONVK = 16, 32, 128, 4
CONV_DIM = 2 * HK * S + HV * S      # 8192
VAL_DIM = HV * S                    # 4096
NH, NKV, HD, NROT = 16, 2, 256, 64
IXH, IXD, IXB, IXBUDGET = 4, 128, 4, 2048
THETA = 1e7
EPS = 1e-6


# ------------------------------------------------------------------ extracted reference functions
def l2norm(x, dim=-1, eps=1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False):
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
    query, key, value, beta, decay = [x.transpose(1, 2).to(DT, memory_format=torch.contiguous_format) for x in (query, key, value, beta, decay)]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query / (query.shape[-1] ** 0.5)
    if initial_state is None:
        last_recurrent_state = torch.zeros((batch_size, num_v_heads, k_head_dim, v_head_dim), dtype=value.dtype, device=value.device)
    else:
        last_recurrent_state = initial_state.to(value)
    core_attn_out = torch.zeros_like(value)
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_recurrent_state = last_recurrent_state * decay_t
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False):
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
    decay = g
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
    query, key, value, beta, decay = [x.transpose(1, 2).to(DT, memory_format=torch.contiguous_format) for x in (query, key, value, beta, decay)]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    scaling = query.shape[-1] ** -0.5
    query = query * scaling
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))
    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        last_recurrent_state = initial_state.to(new_values)
    core_attn_out = torch.zeros_like(new_values)
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, last_recurrent_state


def rms_1pw(x, w, eps=EPS):
    """Qwen4MoeTextRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w)"""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w)


def rms_gated(x, gate, w, eps=EPS):
    """Qwen4MoeTextRMSNormGated with activation sigmoid (config output_gate_type): w * norm(x) * sigmoid(gate)"""
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x * torch.sigmoid(gate)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def rope_cos_sin(pos, rot=NROT, theta=THETA):
    """text positions (all three mrope streams equal): cos/sin [len(pos), rot]"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=DT) / rot))
    freqs = pos.to(DT)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """x [..., T, heads, D]: rotates the first cos.shape[-1] dims (partial rope), cos/sin [T, rot]"""
    rot = cos.shape[-1]
    c, s = cos[:, None, :], sin[:, None, :]
    xr, xp = x[..., :rot], x[..., rot:]
    xr = xr * c + rotate_half(xr) * s
    return torch.cat([xr, xp], dim=-1)


# ------------------------------------------------------------------ GDN layer core (everything between the projections)
def gdn_ref(qkv, z, a, b, conv_w, A_log, dt_bias, norm_w, conv_state, S_state, chunk=False):
    """qkv [N, 8192], z [N, 4096], a, b [N, 32] (projection outputs); conv_w [8192, 4]; conv_state [8192, 3]; S_state [32, 128, 128] (h, k, v).
    Returns y [N, 4096] (gated norm output), new conv_state, new S_state."""
    N = qkv.shape[0]
    x = torch.cat([conv_state, qkv.t()], dim=1)                       # [C, 3 + N]
    out = F.conv1d(x[None], conv_w[:, None, :], None, padding=0, groups=CONV_DIM)[0]   # [C, N]
    out = F.silu(out)
    new_conv = x[:, -(CONVK - 1):].clone()
    mixed = out.t()                                                    # [N, C]
    q, k, v = torch.split(mixed, [HK * S, HK * S, HV * S], dim=-1)
    q = q.reshape(1, N, HK, S)
    k = k.reshape(1, N, HK, S)
    v = v.reshape(1, N, HV, S)
    beta = b.sigmoid()[None]
    g = (-A_log.exp() * F.softplus(a + dt_bias))[None]
    fn = torch_chunk_gated_delta_rule if chunk else torch_recurrent_gated_delta_rule
    core, S_new = fn(q, k, v, g=g, beta=beta, initial_state=S_state[None], output_final_state=True, use_qk_l2norm_in_kernel=True)
    core = core.reshape(-1, S)
    zz = z.reshape(-1, S)
    y = rms_gated(core, zz, norm_w).reshape(N, VAL_DIM)
    return y, new_conv, S_new[0]


# ------------------------------------------------------------------ QSA attention + indexer (single sequence, whole stream at once)
def attn_ref(q_proj, k_proj, v_proj, idx_qk, q_w, k_w, iq_w, ik_w, with_sel=True, override=None):
    """The stream of L tokens at positions 0..L-1 -> out [L, 4096] (attention * sigmoid(gate), before o_proj), plus per-query selection data.
    q_proj [L, 16*512] per head [q | gate], k_proj, v_proj [L, 512], idx_qk [L, 640]; *_w are the RAW norm weights (the norms apply 1 + w)."""
    L = q_proj.shape[0]
    pos = torch.arange(L)
    cos, sin = rope_cos_sin(pos)
    qg = q_proj.reshape(L, NH, 2 * HD)
    q, gate = qg[..., :HD], qg[..., HD:]
    q = apply_rope(rms_1pw(q, q_w), cos, sin)                                   # [L, 16, 256]
    k = apply_rope(rms_1pw(k_proj.reshape(L, NKV, HD), k_w), cos, sin)          # [L, 2, 256]
    v = v_proj.reshape(L, NKV, HD)
    # indexer
    qi = idx_qk[:, :IXH * IXD].reshape(L, IXH, IXD)
    raw = idx_qk[:, IXH * IXD:]                                                 # [L, 128]
    qi = apply_rope(rms_1pw(qi, iq_w), cos, sin)                                # [L, 4, 128]
    G = L // IXB                                                                # complete groups of the whole stream
    pooled = None
    if G > 0:
        mean = raw[: G * IXB].reshape(G, IXB, IXD).mean(dim=1)                  # mean of the 4 raw keys
        kn = rms_1pw(mean, ik_w)
        cg, sg = cos[::IXB][:G], sin[::IXB][:G]                                 # rope at the group's FIRST position
        pooled = apply_rope(kn[:, None, :], cg, sg)[:, 0, :]                    # [G, 128]
    out = torch.zeros(L, NH * HD, dtype=DT)
    width = IXBUDGET // IXB
    sel = torch.full((L, IXBUDGET + IXB - 1), -1, dtype=torch.int32)
    cut = torch.zeros(L, 2, dtype=DT)
    gscore = [None] * L
    scale = HD ** -0.5
    rep = NH // NKV
    for p in range(L):
        n_kv = p + 1
        cg_ = n_kv // IXB                                                       # complete groups visible to this query
        toks = []
        if cg_ > 0:
            sc = F.relu(torch.einsum("hd,gd->hg", qi[p], pooled[:cg_])).sum(0) / math.sqrt(IXD)
            kk = min(width, cg_)
            top = torch.sort(sc, descending=True, stable=True).indices[:kk]   # HF select_topk_indices(deterministic=True): ties -> lowest index (what the GPU does)
            srt = torch.sort(sc, descending=True).values
            cut[p, 0] = srt[kk - 1]
            cut[p, 1] = srt[kk] if kk < cg_ else float("-inf")
            gscore[p] = sc
            grp = torch.sort(top).values
            toks = (grp[:, None] * IXB + torch.arange(IXB)[None, :]).reshape(-1).tolist()
        toks += list(range(cg_ * IXB, n_kv))                                    # the unfinished group's tokens
        if override is not None and p in override:
            toks = override[p]
        t = torch.tensor(toks, dtype=torch.long)
        sel[p, : len(toks)] = t.to(torch.int32)
        kt = k[t]                                                               # [T, 2, 256]
        vt = v[t]
        kh = kt.repeat_interleave(rep, dim=1)                                   # [T, 16, 256]  (repeat_kv: head h -> kv head h // rep)
        vh = vt.repeat_interleave(rep, dim=1)
        s_ = torch.einsum("hd,thd->ht", q[p], kh) * scale
        w_ = torch.softmax(s_, dim=-1)
        o = torch.einsum("ht,thd->hd", w_, vh)
        out[p] = (o * torch.sigmoid(gate[p])).reshape(-1)
    return out, sel, cut, gscore


# ------------------------------------------------------------------ data files
def wr(d, name, arr):
    a = np.ascontiguousarray(arr)
    a.tofile(os.path.join(d, name))


def rd(d, name, dtype, shape=None):
    a = np.fromfile(os.path.join(d, name), dtype=dtype)
    return a.reshape(shape) if shape is not None else a


def make_ops(total, style):
    """list of (kind, n, keep): the first `keep` rows of an op are real stream tokens ('run': all n); a verify keeps k <= n of its n rows."""
    ops = []
    left = total
    pat = [("run", 1, 1), ("run", 1, 1), ("verify", 8, 5), ("run", 4, 4), ("verify", 16, 16), ("run", 1, 1), ("verify", 4, 0), ("run", 16, 16), ("verify", 16, 11), ("run", 1, 1)]
    i = 0
    if style[0] == "chunks":
        big = style[1]
        while left > big + 80:
            ops.append(("run", big, big))
            left -= big
    elif style[0] == "first":
        ops.append(("run", style[1], style[1]))
        left -= style[1]
    while left > 0:
        kind, n, keep = pat[i % len(pat)]
        i += 1
        if kind == "run":
            n = keep = min(n, left)
        else:
            keep = min(keep, left)
        ops.append((kind, n, keep))
        left -= keep
    return ops


def gen(args):
    out = args.out
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    f32 = np.float32
    man = {"scenario": args.scenario, "ops": []}
    if args.scenario == "gdn":
        n = args.n
        ops = [("run", n, n)] + [("run", 1, 1)] * 3 + [("verify", 8, 5), ("run", n, n), ("verify", 16, 16), ("run", 1, 1), ("verify", 4, 0), ("run", 1, 1), ("run", 3, 3), ("run", 70, 70)]
        if n == 1:
            ops = [("run", 1, 1)] * 6 + [("verify", 8, 5), ("run", 1, 1), ("verify", 16, 16), ("run", 1, 1), ("verify", 4, 0), ("run", 1, 1), ("run", 3, 3)]
        total = sum(k for _, _, k in ops)
        conv_w = (rng.standard_normal((CONV_DIM, CONVK)) * 0.5).astype(f32)
        A_log = np.log(rng.uniform(0.01, 16, HV)).astype(f32)
        dt_bias = (1.0 + 0.3 * rng.standard_normal(HV)).astype(f32)
        norm_w = (1.0 + 0.1 * rng.standard_normal(S)).astype(f32)
        for nm, arr in (("conv", conv_w), ("A_log", A_log), ("dt_bias", dt_bias), ("norm", norm_w)):
            wr(out, f"w.{nm}.f32", arr)
        # the stream
        qkv = rng.standard_normal((total, CONV_DIM)).astype(f32)
        z = rng.standard_normal((total, VAL_DIM)).astype(f32)
        a = rng.standard_normal((total, HV)).astype(f32)
        b = rng.standard_normal((total, HV)).astype(f32)
        t = lambda x: torch.from_numpy(x.astype(np.float64))
        yref = np.zeros((total, VAL_DIM), np.float64)
        conv_state = torch.zeros(CONV_DIM, CONVK - 1, dtype=DT)
        S_state = torch.zeros(HV, S, S, dtype=DT)
        row = 0
        for i, (kind, nn, keep) in enumerate(ops):
            def pick(arr, width):   # rows of this op: real stream rows then garbage
                blk = np.empty((nn, width), f32)
                blk[:keep] = arr[row:row + keep]
                if nn > keep:
                    blk[keep:] = rng.standard_normal((nn - keep, width)).astype(f32)
                return blk
            for nm, arr, w_ in (("qkv", qkv, CONV_DIM), ("z", z, VAL_DIM), ("a", a, HV), ("b", b, HV)):
                wr(out, f"op{i}.{nm}.f32", pick(arr, w_))
            if keep > 0:
                y, conv_state, S_state = gdn_ref(t(qkv[row:row + keep]), t(z[row:row + keep]), t(a[row:row + keep]), t(b[row:row + keep]), t(conv_w), t(A_log), t(dt_bias),
                                                 t(norm_w), conv_state, S_state)
                yref[row:row + keep] = y.numpy()
            wr(out, f"op{i}.yref.f64", yref[row:row + keep])
            man["ops"].append({"kind": kind, "n": nn, "keep": keep, "row": row})
            row += keep
        wr(out, "final.S.f64", S_state.numpy())          # [h][k][v]
        wr(out, "final.hist.f64", conv_state.numpy())    # [C][3]
        man["total"] = total
    else:
        total = args.ctx
        ops = make_ops(total, ("chunks", args.chunk or 1000) if (total > 1100 or args.chunk) else ("first", min(256, total - 80)))
        qw = (0.1 * rng.standard_normal(HD)).astype(f32)
        kw = (0.1 * rng.standard_normal(HD)).astype(f32)
        iqw = (0.1 * rng.standard_normal(IXD)).astype(f32)
        ikw = (0.1 * rng.standard_normal(IXD)).astype(f32)
        for nm, arr in (("q_norm", qw), ("k_norm", kw), ("ix_q_ln", iqw), ("ix_k_ln", ikw)):
            wr(out, f"w.{nm}.f32", arr)
        q_proj = rng.standard_normal((total, NH * 2 * HD)).astype(f32)
        k_proj = rng.standard_normal((total, NKV * HD)).astype(f32)
        v_proj = rng.standard_normal((total, NKV * HD)).astype(f32)
        idx_qk = rng.standard_normal((total, (IXH + 1) * IXD)).astype(f32)
        t = lambda x: torch.from_numpy(x.astype(np.float64))
        o_ref, sel, cut, gscore = attn_ref(t(q_proj), t(k_proj), t(v_proj), t(idx_qk), t(qw), t(kw), t(iqw), t(ikw))
        row = 0
        for i, (kind, nn, keep) in enumerate(ops):
            for nm, arr in (("q", q_proj), ("k", k_proj), ("v", v_proj), ("idx", idx_qk)):
                w_ = arr.shape[1]
                blk = np.empty((nn, w_), f32)
                blk[:keep] = arr[row:row + keep]
                if nn > keep:
                    blk[keep:] = rng.standard_normal((nn - keep, w_)).astype(f32)
                wr(out, f"op{i}.{nm}.f32", blk)
            wr(out, f"op{i}.yref.f64", o_ref[row:row + keep].numpy())
            wr(out, f"op{i}.selref.i32", sel[row:row + keep].numpy())
            wr(out, f"op{i}.cut.f64", cut[row:row + keep].numpy())
            # group scores of the queries of this op (needed to explain selection mismatches): [keep][Gmax] float32, -inf padded
            gmax = max(1, (row + keep) // IXB)
            gs = np.full((keep, gmax), -np.inf, np.float32)
            for r in range(keep):
                g_ = gscore[row + r]
                if g_ is not None:
                    gs[r, : g_.shape[0]] = g_.numpy()
            wr(out, f"op{i}.gscore.f32", gs)
            man["ops"].append({"kind": kind, "n": nn, "keep": keep, "row": row, "gmax": gmax})
            row += keep
        man["total"] = total
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f)
    print(f"gen {args.scenario}: {len(man['ops'])} ops, {man['total']} stream tokens -> {out}")


def err_line(name, got, ref):
    got = got.astype(np.float64)
    ref = ref.astype(np.float64)
    d = np.abs(got - ref)
    scale = np.abs(ref).max() + 1e-30
    rel_rms = np.sqrt((d ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-30)
    return d.max(), d.max() / scale, rel_rms


def cmp_(args):
    d = args.dir
    man = json.load(open(os.path.join(d, "manifest.json")))
    g = os.path.join(d, "gpu")
    worst = [0.0, 0.0, 0.0]
    per_kind = {}
    tie_expl = real = total_q = 0
    sel_mism_q = 0
    for i, op in enumerate(man["ops"]):
        n, keep = op["n"], op["keep"]
        if keep == 0:
            continue
        if man["scenario"] == "gdn":
            width = VAL_DIM
        else:
            width = NH * HD
        yref = rd(d, f"op{i}.yref.f64", np.float64, (keep, width))
        ygpu = rd(g, f"op{i}.y.f32", np.float32, (n, width))[:keep]
        if not np.isfinite(ygpu).all():
            print(f"op{i} {op['kind']} n={n}: NON-FINITE OUTPUT")
            worst = [float("inf")] * 3
            continue
        same = np.ones(keep, bool)   # attention: queries whose selected token set equals the reference's (the others are listed, not averaged in)
        if man["scenario"] == "attn":
            cap = 2051
            selref = rd(d, f"op{i}.selref.i32", np.int32, (keep, IXBUDGET + IXB - 1))
            selg = rd(g, f"op{i}.sel.i32", np.int32, (n, cap))[:keep]
            gs = rd(d, f"op{i}.gscore.f32", np.float32, (keep, op["gmax"]))
            cut = rd(d, f"op{i}.cut.f64", np.float64, (keep, 2))
            for r in range(keep):
                p = op["row"] + r
                n_kv = p + 1
                wd = min(n_kv, IXBUDGET + n_kv % IXB)
                a_ = set(selg[r, :wd].tolist())
                b_ = set(x for x in selref[r].tolist() if x >= 0)
                total_q += 1
                if a_ != b_:
                    sel_mism_q += 1
                    same[r] = False
                    diff = a_.symmetric_difference(b_)
                    groups = {x // IXB for x in diff}
                    # explained by a tie (or a near tie within the key rounding / TF32 score noise: the GPU's pooled keys come from fp16 raw keys) at the cut-off
                    tol = 2e-3 * max(1.0, abs(cut[r, 0]))
                    ok = all(abs(float(gs[r, gi]) - cut[r, 0]) <= tol or abs(float(gs[r, gi]) - cut[r, 1]) <= tol for gi in groups if gi < gs.shape[1]) and all(
                        (x // IXB) < gs.shape[1] for x in diff)
                    if ok:
                        tie_expl += 1
                    else:
                        real += 1
                        if real <= 5:
                            print(f"  REAL selection mismatch op{i} q{p}: only-gpu {sorted(a_ - b_)[:8]} only-ref {sorted(b_ - a_)[:8]} cut={cut[r]} ")
        if same.any():
            e = err_line("y", ygpu[same], yref[same])
            if os.environ.get("CMP_VERBOSE"):
                print(f"  op{i} {op['kind']:6s} n={n:4d} keep={keep:4d} rows {op['row']}..{op['row'] + keep - 1} rms_rel={e[2]:.2e} max_abs={e[0]:.2e} (rows compared {int(same.sum())})")
            key = (op["kind"], n if n in (1, 4, 16, 64, 1000) else "other")
            cur = per_kind.setdefault(key, [0.0, 0.0, 0.0])
            for j in range(3):
                cur[j] = max(cur[j], e[j])
                worst[j] = max(worst[j], e[j])
    print("---- error table: max abs, max abs / max|ref|, rms / rms(ref)")
    for key in sorted(per_kind, key=str):
        e = per_kind[key]
        print(f"  {man['scenario']} {key[0]:7s} n={str(key[1]):6s} max_abs={e[0]:.3e} max_rel={e[1]:.3e} rms_rel={e[2]:.3e}")
    print(f"  WORST max_abs={worst[0]:.3e} max_rel={worst[1]:.3e} rms_rel={worst[2]:.3e}")
    if man["scenario"] == "gdn":
        S_ref = rd(d, "final.S.f64", np.float64, (HV, S, S))           # [h][k][v]
        S_gpu = rd(g, "final.S.f32", np.float32, (S, HV, S)).astype(np.float64).transpose(1, 0, 2)   # engine layout [k][h][v] -> [h][k][v]
        h_ref = rd(d, "final.hist.f64", np.float64, (CONV_DIM, 3))
        h_gpu = rd(g, "final.hist.f32", np.float32, (CONV_DIM, 3))
        es = np.abs(S_gpu - S_ref).max()
        eh = np.abs(h_gpu - h_ref).max()
        print(f"  final state: S max_abs={es:.3e} (max|ref|={np.abs(S_ref).max():.3e}), conv history max_abs={eh:.3e}")
        worst_state = max(es / (np.abs(S_ref).max() + 1e-30), eh)
        ok = worst[2] < 2e-4 and worst_state < 2e-4
    else:
        print(f"  selection: {total_q} queries, {sel_mism_q} with a different token set: {tie_expl} explained by a (near) tie at the cut-off, {real} REAL")
        ok = worst[2] < 5e-4 and real == 0
    print("RESULT", "PASS" if ok else "FAIL", man["scenario"])
    return 0 if ok else 1


def selftest(args):
    rng = np.random.default_rng(1)
    N = 200
    t = lambda x: torch.from_numpy(x.astype(np.float64))
    qkv = t(rng.standard_normal((N, CONV_DIM)))
    z = t(rng.standard_normal((N, VAL_DIM)))
    a = t(rng.standard_normal((N, HV)))
    b = t(rng.standard_normal((N, HV)))
    cw = t(rng.standard_normal((CONV_DIM, CONVK)) * 0.5)
    A = t(np.log(rng.uniform(0.01, 16, HV)))
    dtb = t(1.0 + 0.3 * rng.standard_normal(HV))
    nw = t(1.0 + 0.1 * rng.standard_normal(S))
    c0 = torch.zeros(CONV_DIM, 3, dtype=DT)
    s0 = torch.zeros(HV, S, S, dtype=DT)
    y1, c1, s1 = gdn_ref(qkv, z, a, b, cw, A, dtb, nw, c0, s0, chunk=False)
    y2, c2, s2 = gdn_ref(qkv, z, a, b, cw, A, dtb, nw, c0, s0, chunk=True)
    print("recurrent vs chunk reference: y", float((y1 - y2).abs().max()), "S", float((s1 - s2).abs().max()))
    # split in two calls: state continuation
    ya, ca, sa = gdn_ref(qkv[:77], z[:77], a[:77], b[:77], cw, A, dtb, nw, c0, s0)
    yb, cb, sb = gdn_ref(qkv[77:], z[77:], a[77:], b[77:], cw, A, dtb, nw, ca, sa)
    print("continuation: y", float((torch.cat([ya, yb]) - y1).abs().max()), "S", float((sb - s1).abs().max()))
    ok = float((y1 - y2).abs().max()) < 1e-9 and float((torch.cat([ya, yb]) - y1).abs().max()) < 1e-12
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--scenario", choices=["gdn", "attn"], required=True)
    g.add_argument("--n", type=int, default=1)
    g.add_argument("--ctx", type=int, default=300)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--chunk", type=int, default=0, help="attn: prefill chunk size (default 1000 for long contexts)")
    c = sub.add_parser("cmp")
    c.add_argument("--dir", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "gen":
        gen(args)
    elif args.cmd == "cmp":
        sys.exit(cmp_(args))
    else:
        sys.exit(selftest(args))


if __name__ == "__main__":
    main()
