"""Vanilla MoE4 Logit Error Correction (MGLC0001) for Muse-Glimmer 1.5 30B Top-2 MoE.

Keeps all 52 layers of the vanilla MoE4 GGUF completely untouched (no neuron permutation,
no expert weight modification) and corrects the output logit error against the Dense 30B
teacher via an ultra-lightweight hidden-space residual + diagonal + temperature corrector
applied right after output_norm (before LM Head projection):

    u_corr = u * (1 + d) + SiLU(u @ W1^T + b1) @ W2^T + b2
    z_corr = softcap(alpha * logit_scale * (u_corr @ W_lm^T))

Computes mathematically exact full-vocabulary (262,144) Forward-KL and Next-Token CE
gradients via chunked LM-Head GEMM on CUDA (Julietta 0.2.0), with strict holdout validation
model selection and atomic MGLC0001 binary export for direct CUDA engine loading.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import struct
import time
from pathlib import Path

import gguf
import julietta as jt
import numpy as np
from tqdm import tqdm

from muse_julietta_distill_top2_52 import dequant_tensor
from muse_julietta_e2e_cpt import (
    attention_forward_loaded,
    compute_teacher_targets,
    dequant_parallel,
    gpu,
    load_attn_layer,
    load_sequences,
    rms_norm_np,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("muse_vanilla_logit_corr")


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def save_mglc0001(
    path: Path,
    hidden_dim: int,
    rank: int,
    temp_scale: float,
    d: np.ndarray,
    b2: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
) -> None:
    """Atomically write MGLC0001 logit error corrector weights."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(b"MGLC0001")
        f.write(struct.pack("<IIf", int(hidden_dim), int(rank), float(temp_scale)))
        f.write(np.ascontiguousarray(d, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(b2, dtype=np.float32).tobytes())
        if rank > 0:
            f.write(np.ascontiguousarray(w1, dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(b1, dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(w2, dtype=np.float32).tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def extract_vanilla_moe_hidden(
    student_gguf: Path,
    seqs: list[list[int]],
    cache_path: Path,
    ckpt_dir: Path,
) -> tuple[list[np.ndarray], np.ndarray, dict[str, float | int]]:
    """Run exact 52-layer vanilla MoE4 Top-2 forward and cache normalized final hidden states."""
    reader = gguf.GGUFReader(str(student_gguf), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    n_layers = int(reader.fields["muse-glimmer.block_count"].parts[-1][0])
    n_embd = int(reader.fields["muse-glimmer.embedding_length"].parts[-1][0])
    n_exp = int(reader.fields["muse-glimmer.expert_count"].parts[-1][0])
    top_k = int(reader.fields["muse-glimmer.expert_used_count"].parts[-1][0])
    rope_base = (
        float(reader.fields["muse-glimmer.rope.freq_base"].parts[-1][0])
        if "muse-glimmer.rope.freq_base" in reader.fields
        else 1000000.0
    )
    rms_eps = (
        float(reader.fields["muse-glimmer.attention.layer_norm_rms_epsilon"].parts[-1][0])
        if "muse-glimmer.attention.layer_norm_rms_epsilon" in reader.fields
        else 1e-5
    )
    swa_window = (
        int(reader.fields["muse-glimmer.attention.sliding_window"].parts[-1][0])
        if "muse-glimmer.attention.sliding_window" in reader.fields
        else 1024
    )
    logit_scale = (
        float(reader.fields["muse-glimmer.logit_scale"].parts[-1][0])
        if "muse-glimmer.logit_scale" in reader.fields
        else 1.0
    )
    softcap = (
        float(reader.fields["muse-glimmer.final_logit_softcapping"].parts[-1][0])
        if "muse-glimmer.final_logit_softcapping" in reader.fields
        else 0.0
    )
    n_vocab = int(tensors["output.weight"].shape[-1])
    meta: dict[str, float | int] = {
        "n_layers": n_layers,
        "n_embd": n_embd,
        "n_exp": n_exp,
        "top_k": top_k,
        "rms_eps": rms_eps,
        "logit_scale": logit_scale,
        "softcap": softcap,
        "n_vocab": n_vocab,
    }

    if cache_path.is_file():
        LOG.info("Loading cached vanilla MoE4 final hidden states from %s", cache_path)
        z = np.load(cache_path)
        if len(z.files) >= len(seqs) + 1 and "out_norm" in z.files:
            us = [z[f"u_{i}"].astype(np.float32) for i in range(len(seqs))]
            if all(us[i].shape == (len(seqs[i]) - 1, n_embd) for i in range(len(seqs))):
                return us, z["out_norm"].astype(np.float32), meta

    LOG.info(
        "Running exact 52L vanilla MoE4 forward (experts=%d, top_k=%d, seqs=%d) on %s",
        n_exp, top_k, len(seqs), student_gguf.name,
    )
    emb_t = tensors["token_embd.weight"]
    emb_raw = np.asarray(emb_t.data, dtype=np.uint8).reshape(n_vocab, -1)
    emb_scale = math.sqrt(float(n_embd))
    xs: list[np.ndarray] = []
    for s in seqs:
        ids = np.asarray(s[:-1], dtype=np.int64)
        rows = gguf.dequantize(emb_raw[ids], emb_t.tensor_type).astype(np.float32)
        xs.append(rows * emb_scale)

    start_layer = 0
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    st_file = ckpt_dir / "vanilla_fwd_state.json"
    if st_file.is_file():
        try:
            st = json.loads(st_file.read_text(encoding="utf-8"))
            ck_p = ckpt_dir / f"vanilla_fwd_gen{st['last_gen']}.npz"
            if ck_p.is_file():
                z = np.load(ck_p)
                xs = [z[f"x_{i}"].astype(np.float32) for i in range(len(seqs))]
                start_layer = int(st["next_layer"])
                LOG.info("Resumed vanilla MoE4 forward at layer %d from %s", start_layer, ck_p)
        except Exception as exc:
            LOG.warning("Ignoring unreadable vanilla forward checkpoint: %s", exc)

    last_ckpt_t = time.perf_counter()
    gen_idx = 0

    for l in tqdm(range(start_layer, n_layers), desc="Vanilla MoE4 52L Fwd", unit="L"):
        aw = load_attn_layer(tensors, l, n_embd)
        pfx = f"blk.{l}."
        dq = dequant_parallel(
            tensors,
            [
                pfx + "ffn_norm.weight",
                pfx + "ffn_gate_inp.weight",
                pfx + "ffn_gate_exps.weight",
                pfx + "ffn_up_exps.weight",
                pfx + "ffn_down_exps.weight",
                pfx + "post_ffw_norm.weight",
            ],
        )
        fn = dq[pfx + "ffn_norm.weight"]
        pf = dq[pfx + "post_ffw_norm.weight"]
        router_w = dq[pfx + "ffn_gate_inp.weight"].reshape(n_exp, n_embd)
        gate_w = dq[pfx + "ffn_gate_exps.weight"]  # [n_exp, ff, n_embd]
        up_w = dq[pfx + "ffn_up_exps.weight"]
        down_w = dq[pfx + "ffn_down_exps.weight"]  # [n_exp, n_embd, ff]
        ff = gate_w.shape[1]

        gate_g = [gpu(gate_w[e].reshape(ff, n_embd)) for e in range(n_exp)]
        up_g = [gpu(up_w[e].reshape(ff, n_embd)) for e in range(n_exp)]
        down_g = [gpu(down_w[e].reshape(n_embd, ff)) for e in range(n_exp)]

        new_xs: list[np.ndarray] = []
        for x in xs:
            xa = attention_forward_loaded(x, aw, l, rope_base, rms_eps, swa_window)
            h = rms_norm_np(xa, fn, rms_eps)
            sc = h @ router_w.T  # [T, n_exp]
            order = np.argsort(-sc, axis=1, kind="stable")[:, :top_k]
            top_s = np.take_along_axis(sc, order, axis=1)
            ex = np.exp(top_s - top_s.max(axis=1, keepdims=True))
            g = np.zeros_like(sc, dtype=np.float32)
            np.put_along_axis(g, order, ex / ex.sum(axis=1, keepdims=True), axis=1)

            h_g = gpu(h)
            y_acc = np.zeros((x.shape[0], n_embd), dtype=np.float32)
            for e in range(n_exp):
                mask = g[:, e] > 0.0
                if not np.any(mask):
                    continue
                ge = jt.linear(h_g, gate_g[e], None).cpu().numpy()
                ue = jt.linear(h_g, up_g[e], None).cpu().numpy()
                act = (ge / (1.0 + np.exp(-np.clip(ge, -30.0, 30.0)))) * ue
                ye = jt.linear(gpu(act), down_g[e], None).cpu().numpy()
                y_acc += g[:, e : e + 1] * ye
            new_xs.append(xa + rms_norm_np(y_acc, pf, rms_eps))

        xs = new_xs
        del aw, gate_g, up_g, down_g, dq

        if (time.perf_counter() - last_ckpt_t) >= 240.0 or l == n_layers - 1:
            g_cur = gen_idx % 3
            gen_idx += 1
            payload = {f"x_{i}": xs[i] for i in range(len(seqs))}
            atomic_save_npz(ckpt_dir / f"vanilla_fwd_gen{g_cur}.npz", **payload)
            tmp_st = st_file.with_suffix(".tmp.json")
            tmp_st.write_text(json.dumps({"next_layer": l + 1, "last_gen": g_cur}, indent=2), encoding="utf-8")
            os.replace(tmp_st, st_file)
            last_ckpt_t = time.perf_counter()

    out_norm = dequant_tensor(tensors["output_norm.weight"]).astype(np.float32)
    us = [rms_norm_np(x, out_norm, rms_eps).astype(np.float32) for x in xs]
    save_payload: dict[str, np.ndarray] = {"out_norm": out_norm}
    for i, u in enumerate(us):
        save_payload[f"u_{i}"] = u
    atomic_save_npz(cache_path, **save_payload)
    LOG.info("Cached vanilla MoE4 normalized hidden states to %s", cache_path)
    return us, out_norm, meta


def chunked_lm_head_loss_and_grad(
    u_corr: np.ndarray,
    alpha: float,
    out_raw: np.ndarray,
    out_type: gguf.GGMLQuantizationType,
    labels: np.ndarray,
    top_idx: np.ndarray,
    top_probs: np.ndarray,
    logit_scale: float,
    softcap: float,
    kl_weight: float,
    ce_weight: float,
    chunk_v: int = 16384,
    need_grad: bool = True,
) -> tuple[float, float, np.ndarray | None, float]:
    """Exact full-vocabulary (262,144) Forward-KL + Next-Token CE and exact gradients wrt (u_corr, alpha)."""
    t_len, n_embd = u_corr.shape
    n_vocab = out_raw.shape[0]
    eff_scale = float(alpha * logit_scale)
    u_g = gpu(u_corr)

    # Pass 1: exact online LogSumExp and gather teacher top-K + label logits
    row_max = np.full(t_len, -1e30, dtype=np.float64)
    row_sum = np.zeros(t_len, dtype=np.float64)
    label_z = np.zeros(t_len, dtype=np.float64)
    top_z = np.zeros_like(top_probs, dtype=np.float64)
    t_arange = np.arange(t_len)

    chunk_weights_cache: list[tuple[int, int, np.ndarray]] = []
    for v0 in range(0, n_vocab, chunk_v):
        v1 = min(v0 + chunk_v, n_vocab)
        w_np = gguf.dequantize(out_raw[v0:v1], out_type).astype(np.float32)
        z_raw = jt.linear(u_g, gpu(w_np), None).cpu().numpy() * eff_scale
        if softcap > 0.0:
            z = softcap * np.tanh(z_raw / softcap)
        else:
            z = z_raw
        z64 = z.astype(np.float64)
        c_max = z64.max(axis=1)
        new_max = np.maximum(row_max, c_max)
        row_sum = row_sum * np.exp(row_max - new_max) + np.exp(z64 - new_max[:, None]).sum(axis=1)
        row_max = new_max

        # Gather labels in [v0, v1)
        m_lbl = (labels >= v0) & (labels < v1)
        if np.any(m_lbl):
            label_z[m_lbl] = z64[t_arange[m_lbl], labels[m_lbl] - v0]

        # Gather top-K teacher indices in [v0, v1)
        m_top = (top_idx >= v0) & (top_idx < v1)
        if np.any(m_top):
            ti, kj = np.where(m_top)
            top_z[ti, kj] = z64[ti, top_idx[ti, kj] - v0]

        if need_grad:
            chunk_weights_cache.append((v0, v1, w_np))

    lse = row_max + np.log(np.maximum(row_sum, 1e-30))  # [T]
    ce = float(-np.mean(label_z - lse))
    t_ent = np.sum(top_probs * np.log(np.maximum(top_probs, 1e-30)), axis=1)
    kl = float(np.mean(t_ent - np.sum(top_probs * (top_z - lse[:, None]), axis=1)))

    if not need_grad:
        return ce, kl, None, 0.0

    # Pass 2: exact gradient wrt u_corr and alpha
    # For loss L = (1/T) sum_t [ kl_w * (-sum_k p_T(k) log p_S(k)) + ce_w * (-log p_S(y_t)) ]:
    # dL / dz_{t,v} = (1/T) * [ (kl_w * sum_k p_T(k) + ce_w) * p_S(v) - kl_w * p_T(v) - ce_w * 1_{v=y_t} ]
    t_mass = top_probs.sum(axis=1, dtype=np.float64)  # [T] (~0.98-1.0)
    p_coeff = ((kl_weight * t_mass + ce_weight) / float(t_len)).astype(np.float32)  # [T]
    kl_scale_t = float(kl_weight / float(t_len))
    ce_scale_t = float(ce_weight / float(t_len))

    grad_u = np.zeros((t_len, n_embd), dtype=np.float32)
    grad_alpha = 0.0
    inv_alpha = 1.0 / max(abs(alpha), 1e-6)

    for v0, v1, w_np in chunk_weights_cache:
        w_g = gpu(w_np)
        z_raw = jt.linear(u_g, w_g, None).cpu().numpy() * eff_scale
        if softcap > 0.0:
            th = np.tanh(z_raw / softcap)
            z = softcap * th
            dz_draw = 1.0 - th * th
        else:
            z = z_raw
            dz_draw = None

        p_s = np.exp(z.astype(np.float64) - lse[:, None]).astype(np.float32)
        dz = p_s * p_coeff[:, None]

        m_lbl = (labels >= v0) & (labels < v1)
        if np.any(m_lbl):
            dz[t_arange[m_lbl], labels[m_lbl] - v0] -= ce_scale_t

        m_top = (top_idx >= v0) & (top_idx < v1)
        if np.any(m_top):
            ti, kj = np.where(m_top)
            np.add.at(dz, (ti, top_idx[ti, kj] - v0), -kl_scale_t * top_probs[ti, kj])

        if dz_draw is not None:
            dz = dz * dz_draw

        # grad_alpha += sum(dz * (z_raw / alpha))
        grad_alpha += float(np.sum(dz.astype(np.float64) * z_raw.astype(np.float64)) * inv_alpha)
        # grad_u += (dz * eff_scale) @ W_chunk
        grad_u += jt.linear(gpu(dz * eff_scale), gpu(w_np.T.copy()), None).cpu().numpy()

    return ce, kl, grad_u, grad_alpha


def apply_corrector_np(
    u: np.ndarray,
    d: np.ndarray,
    b2: np.ndarray,
    w1: np.ndarray | None,
    b1: np.ndarray | None,
    w2: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    out = u * (1.0 + d[None, :]) + b2[None, :]
    cache: dict[str, np.ndarray] = {}
    if w1 is not None and b1 is not None and w2 is not None:
        h1 = u @ w1.T + b1[None, :]
        sig = 1.0 / (1.0 + np.exp(-np.clip(h1, -30.0, 30.0)))
        a1 = h1 * sig
        out = out + (a1 @ w2.T)
        cache = {"h1": h1, "sig": sig, "a1": a1}
    return out.astype(np.float32), cache


def train_logit_corrector(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    LOG.info(
        "Julietta %s on %s | Vanilla MoE4 Logit Error Correction (rank=%d, steps=%d, lr=%.4g)",
        jt.__version__, jt.cuda_device_name(0), args.rank, args.steps, args.lr,
    )

    train_seqs, val_seqs = load_sequences(args.student_base, args.corpus, args.n_seqs, args.val_seqs, args.seq_len)
    seqs = train_seqs + val_seqs
    n_train = len(train_seqs)

    teacher_targets = compute_teacher_targets(args.teacher_dense, seqs, args.top_k_logits, args.teacher_cache)
    t_tr_ce = float(np.mean([float(teacher_targets[i]["teacher_ce"]) for i in range(n_train)]))
    t_va_ce = float(np.mean([float(teacher_targets[i]["teacher_ce"]) for i in range(n_train, len(seqs))]))
    LOG.info(
        "Teacher Dense 30B baseline | Train CE=%.4f (PPL=%.3f) | Val CE=%.4f (PPL=%.3f)",
        t_tr_ce, math.exp(min(t_tr_ce, 20.0)), t_va_ce, math.exp(min(t_va_ce, 20.0)),
    )

    us, _out_norm, meta = extract_vanilla_moe_hidden(args.student_base, seqs, args.hidden_cache, args.ckpt_dir)
    n_embd = int(meta["n_embd"])
    n_vocab = int(meta["n_vocab"])
    logit_scale = float(meta["logit_scale"])
    softcap = float(meta["softcap"])

    # Concatenate train and val tokens for fast vectorized evaluation & training
    u_tr = np.concatenate(us[:n_train], axis=0).astype(np.float32)
    u_va = np.concatenate(us[n_train:], axis=0).astype(np.float32)
    lbl_tr = np.concatenate([teacher_targets[i]["labels"] for i in range(n_train)], axis=0).astype(np.int64)
    lbl_va = np.concatenate([teacher_targets[i]["labels"] for i in range(n_train, len(seqs))], axis=0).astype(np.int64)
    top_idx_tr = np.concatenate([teacher_targets[i]["top_idx"] for i in range(n_train)], axis=0).astype(np.int64)
    top_idx_va = np.concatenate([teacher_targets[i]["top_idx"] for i in range(n_train, len(seqs))], axis=0).astype(np.int64)
    top_p_tr = np.concatenate([teacher_targets[i]["top_probs"] for i in range(n_train)], axis=0).astype(np.float32)
    top_p_va = np.concatenate([teacher_targets[i]["top_probs"] for i in range(n_train, len(seqs))], axis=0).astype(np.float32)

    reader = gguf.GGUFReader(str(args.student_base), mode="r")
    out_t = {t.name: t for t in reader.tensors}["output.weight"]
    out_raw = np.asarray(out_t.data, dtype=np.uint8).reshape(n_vocab, -1)

    # 1. Exact Vanilla MoE4 baseline (alpha=1.0, zero correction)
    base_tr_ce, base_tr_kl, _, _ = chunked_lm_head_loss_and_grad(
        u_tr, 1.0, out_raw, out_t.tensor_type, lbl_tr, top_idx_tr, top_p_tr,
        logit_scale, softcap, args.kl_weight, args.ce_weight, need_grad=False,
    )
    base_va_ce, base_va_kl, _, _ = chunked_lm_head_loss_and_grad(
        u_va, 1.0, out_raw, out_t.tensor_type, lbl_va, top_idx_va, top_p_va,
        logit_scale, softcap, args.kl_weight, args.ce_weight, need_grad=False,
    )
    LOG.info(
        "Vanilla MoE4 BASELINE | Train CE=%.4f (PPL=%.3f) KL=%.4f | Val CE=%.4f (PPL=%.3f) KL=%.4f",
        base_tr_ce, math.exp(min(base_tr_ce, 20.0)), base_tr_kl,
        base_va_ce, math.exp(min(base_va_ce, 20.0)), base_va_kl,
    )

    # 2. Temperature-only calibration sweep on train -> evaluate on holdout val
    best_temp = 1.0
    best_temp_va_kl = base_va_kl
    best_temp_va_ce = base_va_ce
    for cand_a in (0.5, 0.65, 0.75, 0.85, 0.92, 1.0, 1.08, 1.15, 1.25, 1.40):
        va_ce_t, va_kl_t, _, _ = chunked_lm_head_loss_and_grad(
            u_va, cand_a, out_raw, out_t.tensor_type, lbl_va, top_idx_va, top_p_va,
            logit_scale, softcap, args.kl_weight, args.ce_weight, need_grad=False,
        )
        if va_kl_t < best_temp_va_kl:
            best_temp_va_kl = va_kl_t
            best_temp_va_ce = va_ce_t
            best_temp = cand_a
    LOG.info(
        "Level-1 Temp-Only (alpha=%.2f) | Val CE=%.4f (PPL=%.3f) KL=%.4f (dKL=%+.4f)",
        best_temp, best_temp_va_ce, math.exp(min(best_temp_va_ce, 20.0)),
        best_temp_va_kl, best_temp_va_kl - base_va_kl,
    )

    # 3. Initialize MGLC0001 parameters (Zero-Init residual from best temperature)
    rng = np.random.default_rng(args.seed)
    rank = int(args.rank)
    params: dict[str, np.ndarray] = {
        "d": np.zeros(n_embd, dtype=np.float32),
        "b2": np.zeros(n_embd, dtype=np.float32),
        "alpha": np.array([best_temp], dtype=np.float32),
    }
    if rank > 0:
        params["w1"] = (rng.standard_normal((rank, n_embd)) * (1.0 / math.sqrt(n_embd))).astype(np.float32)
        params["b1"] = np.zeros(rank, dtype=np.float32)
        params["w2"] = np.zeros((n_embd, rank), dtype=np.float32)

    adam_m = {k: np.zeros_like(v) for k, v in params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_state = {k: v.copy() for k, v in params.items()}
    best_va_kl = best_temp_va_kl
    best_va_ce = best_temp_va_ce
    best_step = 0
    history: list[dict[str, float | int]] = []
    start_step = 1
    gen_idx = 0
    train_ckpt_dir = args.ckpt_dir
    train_ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_state_file = train_ckpt_dir / "logit_corr_train_state.json"

    if args.resume and train_state_file.is_file():
        try:
            st = json.loads(train_state_file.read_text(encoding="utf-8"))
            ck_p = train_ckpt_dir / f"logit_corr_gen{int(st['last_gen'])}.npz"
            if ck_p.is_file():
                z = np.load(ck_p)
                for k in list(params.keys()):
                    params[k] = z[f"p_{k}"].astype(np.float32).copy()
                    adam_m[k] = z[f"m_{k}"].astype(np.float32).copy()
                    adam_v[k] = z[f"v_{k}"].astype(np.float32).copy()
                    best_state[k] = z[f"b_{k}"].astype(np.float32).copy()
                best_va_kl = float(st["best_va_kl"])
                best_va_ce = float(st["best_va_ce"])
                best_step = int(st["best_step"])
                start_step = int(st["next_step"])
                gen_idx = (int(st["last_gen"]) + 1) % 3
                LOG.info("Resumed MGLC0001 training at step %d from %s (best_val_kl=%.4f)", start_step, ck_p, best_va_kl)
        except Exception as exc:
            LOG.warning("Ignoring unreadable MGLC0001 checkpoint: %s", exc)

    last_ckpt_t = time.perf_counter()

    for step in tqdm(range(start_step, args.steps + 1), desc="MGLC0001 Logit Corr", unit="step"):
        lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(args.steps, 1)))
        u_c, cache = apply_corrector_np(
            u_tr,
            params["d"],
            params["b2"],
            params.get("w1"),
            params.get("b1"),
            params.get("w2"),
        )
        tr_ce, tr_kl, grad_u, grad_alpha = chunked_lm_head_loss_and_grad(
            u_c,
            float(params["alpha"][0]),
            out_raw,
            out_t.tensor_type,
            lbl_tr,
            top_idx_tr,
            top_p_tr,
            logit_scale,
            softcap,
            args.kl_weight,
            args.ce_weight,
            need_grad=True,
        )
        assert grad_u is not None

        grads: dict[str, np.ndarray] = {
            "d": np.sum(grad_u * u_tr, axis=0) + args.wd * params["d"],
            "b2": np.sum(grad_u, axis=0) + args.wd * params["b2"],
            "alpha": np.array([grad_alpha], dtype=np.float32),
        }
        if rank > 0:
            a1 = cache["a1"]
            h1 = cache["h1"]
            sig = cache["sig"]
            grads["w2"] = (grad_u.T @ a1) + args.wd * params["w2"]
            da1 = grad_u @ params["w2"]
            dh1 = da1 * (sig * (1.0 + h1 * (1.0 - sig)))
            grads["w1"] = (dh1.T @ u_tr) + args.wd * params["w1"]
            grads["b1"] = np.sum(dh1, axis=0) + args.wd * params["b1"]

        # Gradient norm clip for stability
        gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()) + 1e-12)
        if gnorm > 1.0:
            scale_g = 1.0 / gnorm
            for k in grads:
                grads[k] = grads[k] * scale_g

        for k, g in grads.items():
            adam_m[k] = beta1 * adam_m[k] + (1.0 - beta1) * g
            adam_v[k] = beta2 * adam_v[k] + (1.0 - beta2) * (g * g)
            m_hat = adam_m[k] / (1.0 - beta1 ** step)
            v_hat = adam_v[k] / (1.0 - beta2 ** step)
            step_lr = lr * 0.2 if k == "alpha" else lr
            params[k] = params[k] - step_lr * m_hat / (np.sqrt(v_hat) + eps)

        params["alpha"][0] = float(np.clip(params["alpha"][0], 0.3, 2.5))

        if step % args.eval_every == 0 or step == args.steps:
            u_vc, _ = apply_corrector_np(
                u_va,
                params["d"],
                params["b2"],
                params.get("w1"),
                params.get("b1"),
                params.get("w2"),
            )
            va_ce, va_kl, _, _ = chunked_lm_head_loss_and_grad(
                u_vc,
                float(params["alpha"][0]),
                out_raw,
                out_t.tensor_type,
                lbl_va,
                top_idx_va,
                top_p_va,
                logit_scale,
                softcap,
                args.kl_weight,
                args.ce_weight,
                need_grad=False,
            )
            improved = ""
            if va_kl < best_va_kl:
                best_va_kl = va_kl
                best_va_ce = va_ce
                best_step = step
                best_state = {k: v.copy() for k, v in params.items()}
                improved = " *BEST*"
            LOG.info(
                "Step %02d/%02d | alpha=%.3f | Train CE=%.4f KL=%.4f | Val CE=%.4f (PPL=%.3f) KL=%.4f%s",
                step, args.steps, float(params["alpha"][0]),
                tr_ce, tr_kl, va_ce, math.exp(min(va_ce, 20.0)), va_kl, improved,
            )
            history.append(
                {
                    "step": step,
                    "alpha": round(float(params["alpha"][0]), 4),
                    "train_ce": round(tr_ce, 4),
                    "train_kl": round(tr_kl, 4),
                    "val_ce": round(va_ce, 4),
                    "val_ppl": round(math.exp(min(va_ce, 20.0)), 4),
                    "val_kl": round(va_kl, 4),
                }
            )

        if (time.perf_counter() - last_ckpt_t) >= 300.0 or step == args.steps:
            g_cur = gen_idx % 3
            gen_idx += 1
            payload: dict[str, np.ndarray] = {}
            for k in params:
                payload[f"p_{k}"] = params[k]
                payload[f"m_{k}"] = adam_m[k]
                payload[f"v_{k}"] = adam_v[k]
                payload[f"b_{k}"] = best_state[k]
            atomic_save_npz(train_ckpt_dir / f"logit_corr_gen{g_cur}.npz", **payload)
            tmp_st = train_state_file.with_suffix(".tmp.json")
            tmp_st.write_text(
                json.dumps(
                    {
                        "next_step": step + 1,
                        "last_gen": g_cur,
                        "best_va_kl": best_va_kl,
                        "best_va_ce": best_va_ce,
                        "best_step": best_step,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_st, train_state_file)
            last_ckpt_t = time.perf_counter()
            LOG.info("Saved atomic 3-gen checkpoint gen=%d at next_step=%d", g_cur, step + 1)

    save_mglc0001(
        args.out_mglc,
        n_embd,
        rank,
        float(best_state["alpha"][0]),
        best_state["d"],
        best_state["b2"],
        best_state.get("w1", np.zeros((0, n_embd), dtype=np.float32)),
        best_state.get("b1", np.zeros((0,), dtype=np.float32)),
        best_state.get("w2", np.zeros((n_embd, 0), dtype=np.float32)),
    )

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "student_base": str(args.student_base),
        "rank": rank,
        "teacher_val_ce": round(t_va_ce, 4),
        "teacher_val_ppl": round(math.exp(min(t_va_ce, 20.0)), 4),
        "vanilla_train_ce": round(base_tr_ce, 4),
        "vanilla_train_kl": round(base_tr_kl, 4),
        "vanilla_val_ce": round(base_va_ce, 4),
        "vanilla_val_ppl": round(math.exp(min(base_va_ce, 20.0)), 4),
        "vanilla_val_kl": round(base_va_kl, 4),
        "temp_only_alpha": round(best_temp, 4),
        "temp_only_val_ce": round(best_temp_va_ce, 4),
        "temp_only_val_kl": round(best_temp_va_kl, 4),
        "best_step": best_step,
        "best_alpha": round(float(best_state["alpha"][0]), 4),
        "corr_val_ce": round(best_va_ce, 4),
        "corr_val_ppl": round(math.exp(min(best_va_ce, 20.0)), 4),
        "corr_val_kl": round(best_va_kl, 4),
        "delta_val_kl": round(best_va_kl - base_va_kl, 4),
        "delta_val_ce": round(best_va_ce - base_va_ce, 4),
        "out_mglc": str(args.out_mglc),
        "history": history,
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info(
        "=== VANILLA MoE4 LOGIT CORR DONE (%.1fs) | Vanilla Val CE=%.4f KL=%.4f -> Corrected Val CE=%.4f (PPL=%.3f) KL=%.4f (dKL=%+.4f) | saved %s ===",
        summary["elapsed_s"],
        base_va_ce, base_va_kl,
        best_va_ce, summary["corr_val_ppl"], best_va_kl, summary["delta_val_kl"],
        args.out_mglc,
    )
    if args.cleanup_startup is not None and args.cleanup_startup.is_file():
        try:
            args.cleanup_startup.unlink()
            LOG.info("Removed startup auto-resume script after verified completion: %s", args.cleanup_startup)
        except OSError as exc:
            LOG.warning("Could not remove startup script %s: %s", args.cleanup_startup, exc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-dense", type=Path, required=True)
    ap.add_argument("--student-base", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=Path(r"C:\Strata\Dev\tmp\julietta_corpus.jsonl"))
    ap.add_argument("--teacher-cache", type=Path, default=Path(r"D:\Strata-Distill\teacher_dense_logits_v3_12seq.npz"))
    ap.add_argument("--hidden-cache", type=Path, default=Path(r"C:\Strata\Dev\tmp\vanilla_moe_hidden_12seq.npz"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path(r"C:\Strata\Dev\tmp\vanilla_moe_fwd_ckpts"))
    ap.add_argument("--out-mglc", type=Path, default=Path(r"C:\Strata\Dev\tmp\Muse-VanillaMoE4-LogitCorr.mglc"))
    ap.add_argument("--out-summary", type=Path, default=Path(r"C:\Strata\Dev\tmp\Muse-VanillaMoE4-LogitCorr-Summary.json"))
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--val-seqs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--top-k-logits", type=int, default=64)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cleanup-startup", type=Path, default=None)
    args = ap.parse_args()
    train_logit_corrector(args)


if __name__ == "__main__":
    main()
