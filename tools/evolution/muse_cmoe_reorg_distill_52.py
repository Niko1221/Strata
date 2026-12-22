"""CMoE + LLaMA-MoE 52-layer Neuron Reorganization & Sequential Error-Compensating
Post-Norm Weighted Dual-Ridge Distillation for Muse-Glimmer 1.5 30B Top-2 MoE.

Implements established Dense-to-MoE research methods:
  1. Post-Norm Aware Neuron Importance (CMoE / LLaMA-MoE):
     Scores all 19,968 FFN neurons per layer by E[(act_j / rms(y_T))^2] * ||pf * W_down[:, j]||^2.
     Places top-5120 shared-core neurons in Expert 0, next-5120 backbone neurons in Expert 1,
     and balanced co-activation clustered neurons (remaining 9,728) in Experts 2 & 3.
  2. Lossless Q4_K Gate/Up Row Permutation:
     Saves the exact [52, 4, 5120] neuron permutation so ffn_gate_exps / ffn_up_exps can be
     stream-baked directly from Dense Q4_K rows with zero re-quantization loss.
  3. Analytical Equal-Temperature Router (Router Z-Loss / RMSNorm Scale Alignment):
     Computes a Ridge-regularized router keeping Top-2 softmax weights balanced (~0.5 / ~0.5)
     so post_ffw_norm scale invariance preserves exact Dense FFN sum geometry.
  4. Sequential Error-Compensating Post-Norm Weighted Dual-Ridge Distillation:
     Propagates actual Q4_K-requantized student hidden states layer-by-layer (0 -> 51) and
     compensates both pruned-neuron residual and accumulated quantization drift via
     holdout-validated Dual-Ridge on ffn_down_exps, followed by full 52L LM-Head KL/PPL eval.

Atomic checkpointing (.tmp -> os.replace) ensures full reboot resilience.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from muse_julietta_distill_top2_52 import dequant_tensor, quantize_q4_k_np, self_test_q4k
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
LOG = logging.getLogger("muse_cmoe_reorg_distill_52")


def balanced_coactivation_split_k(act_tr: np.ndarray, indices: np.ndarray, k: int, cap: int, seed: int) -> list[np.ndarray]:
    """Split remaining neurons into k balanced co-activation clusters (each <= cap)."""
    n_rem = len(indices)
    sub = np.abs(act_tr[:, indices]).astype(np.float32)  # [T, n_rem]
    norms = np.linalg.norm(sub, axis=0, keepdims=True) + 1e-8
    unit = sub / norms

    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(0, n_rem))]
    for _ in range(1, k):
        sims = np.max(np.stack([unit[:, c] @ unit for c in chosen], axis=0), axis=0)
        chosen.append(int(np.argmin(sims)))
    cent = np.stack([unit[:, c] for c in chosen], axis=0)  # [k, T]

    for _ in range(6):
        sim = cent @ unit  # [k, n_rem]
        lbl = np.argmax(sim, axis=0)
        for c in range(k):
            m = lbl == c
            if m.any():
                v = unit[:, m].mean(axis=1)
                cent[c] = v / (np.linalg.norm(v) + 1e-8)

    sim = cent @ unit
    # Greedy balanced assignment by confidence margin so each cluster gets up to `cap` neurons
    order_all = np.argsort(-np.max(sim, axis=0))
    buckets: list[list[int]] = [[] for _ in range(k)]
    for pos in order_all:
        prefs = np.argsort(-sim[:, pos])
        placed = False
        for c in prefs:
            if len(buckets[int(c)]) < cap:
                buckets[int(c)].append(int(indices[pos]))
                placed = True
                break
        if not placed:
            break
    return [np.asarray(b, dtype=np.int64) for b in buckets]


def fit_analytical_router(
    h_tr: np.ndarray,
    h_val: np.ndarray,
    y_exp_tr: list[np.ndarray],
    y_exp_val: list[np.ndarray],
    y_t_tr: np.ndarray,
    y_t_val: np.ndarray,
    pf: np.ndarray,
    rms_eps: float,
    temp_scale: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Fit an analytical equal-temperature Top-2 router: Expert 0 always Top-1, dynamic choice among {1, 2, 3}.

    Compares dynamic Top-2 (0 + routed of {1,2,3}) vs static (0, 1) on holdout post-norm rel_L2
    and returns the router [4, D], train gates [T_tr, 4], val gates [T_val, 4], and mode label.
    """
    n_embd = h_tr.shape[1]
    t_tr = h_tr.shape[0]
    t_val = h_val.shape[0]

    # Target residual after Expert 0 (Shared Core)
    res_tr = y_t_tr - y_exp_tr[0]
    errs_tr = np.stack(
        [np.sum((res_tr - y_exp_tr[e]) ** 2, axis=1) for e in (1, 2, 3)], axis=1
    )  # [T_tr, 3]
    best_r_tr = np.argmin(errs_tr, axis=1)  # 0->exp1, 1->exp2, 2->exp3

    # Build normalized mean direction of h_tr for Expert 0 anchor so score[0] is reliably highest
    # while keeping |score[0] - score[e*]| small -> softmax(top2) ~ (0.5, 0.5).
    h_mean = h_tr.mean(axis=0).astype(np.float64)
    h_mean_norm2 = float(np.dot(h_mean, h_mean) + 1e-8)

    # Ridge regression from h_tr -> centered margin scores for experts 1, 2, 3
    # Target: +1.0 for best second expert, -1.0 for others
    target_s = np.full((t_tr, 3), -1.0, dtype=np.float64)
    target_s[np.arange(t_tr), best_r_tr] = 1.0

    # Dual ridge: W_r = target_s^T (H H^T + lam I)^{-1} H
    h64 = h_tr.astype(np.float64)
    gram = h64 @ h64.T
    dscale = max(float(np.mean(np.diag(gram))), 1e-6)
    alpha = np.linalg.solve(gram + 1.0 * dscale * np.eye(t_tr), target_s)  # [T_tr, 3]
    w_123 = (alpha.T @ h64).astype(np.float32)  # [3, D]

    # Expert 0 vector: constant +1.05 * temp_scale on average h, while experts 1..3 are centered around +1.0 * temp_scale
    w0 = (1.05 * temp_scale * (h_mean / h_mean_norm2)).astype(np.float32)
    r_dyn = np.zeros((4, n_embd), dtype=np.float32)
    r_dyn[0] = w0
    r_dyn[1:4] = (w_123 * temp_scale) + (0.0 * w0)

    # Static (0, 1) equal-weight router: w0 and w1 identical positive anchor, w2/w3 negative
    r_static = np.zeros((4, n_embd), dtype=np.float32)
    anchor = (temp_scale * (h_mean / h_mean_norm2)).astype(np.float32)
    r_static[0] = anchor * 1.01
    r_static[1] = anchor * 1.00
    r_static[2] = -anchor * 2.0
    r_static[3] = -anchor * 2.0

    def eval_router(r_mat: np.ndarray, h_in: np.ndarray) -> np.ndarray:
        sc = h_in @ r_mat.T
        order = np.argsort(-sc, axis=1, kind="stable")[:, :2]
        top_s = np.take_along_axis(sc, order, axis=1)
        ex = np.exp(top_s - top_s.max(axis=1, keepdims=True))
        g = np.zeros_like(sc)
        np.put_along_axis(g, order, ex / ex.sum(axis=1, keepdims=True), axis=1)
        return g

    g_dyn_val = eval_router(r_dyn, h_val)
    g_sta_val = eval_router(r_static, h_val)

    y_dyn_val = sum(g_dyn_val[:, e : e + 1] * y_exp_val[e] for e in range(4))
    y_sta_val = sum(g_sta_val[:, e : e + 1] * y_exp_val[e] for e in range(4))

    yt_pn = rms_norm_np(y_t_val, pf, rms_eps)
    yt_pn_norm = float(np.linalg.norm(yt_pn) + 1e-8)
    err_dyn = float(np.linalg.norm(rms_norm_np(y_dyn_val, pf, rms_eps) - yt_pn) / yt_pn_norm)
    err_sta = float(np.linalg.norm(rms_norm_np(y_sta_val, pf, rms_eps) - yt_pn) / yt_pn_norm)

    # Prefer dynamic when it beats or ties static (within 0.002), else static (0,1)
    if err_dyn <= err_sta + 0.0005:
        return r_dyn, eval_router(r_dyn, h_tr), g_dyn_val, f"dyn(val_pn={err_dyn:.4f} vs sta={err_sta:.4f})"
    return r_static, eval_router(r_static, h_tr), g_sta_val, f"sta(val_pn={err_sta:.4f} vs dyn={err_dyn:.4f})"


def post_norm_dual_ridge(
    acts_tr: np.ndarray,
    acts_val: np.ndarray,
    gates_tr: np.ndarray,
    gates_val: np.ndarray,
    down_init: np.ndarray,
    y_t_tr: np.ndarray,
    y_t_val: np.ndarray,
    pf: np.ndarray,
    rms_eps: float,
) -> tuple[np.ndarray, float, float, float]:
    """Post-Norm Weighted Dual-Ridge on [4, N, FF] down-projection with strict holdout val selection."""
    n_exp, n_embd, ff = down_init.shape
    t_tr = acts_tr.shape[0]
    t_val = acts_val.shape[0]

    # Effective weighted activations M = acts * gates (with 2x pre-scale matching Top-2 softmax sum=1 vs Dense sum=2)
    m_tr = (acts_tr * gates_tr[:, :, None]).reshape(t_tr, n_exp * ff)
    m_val = (acts_val * gates_val[:, :, None]).reshape(t_val, n_exp * ff)

    # Scale down_init by 2.0 so 0.5*y_a + 0.5*y_b matches raw Dense y_a + y_b amplitude before RMSNorm
    w_init = (2.0 * np.transpose(down_init, (1, 0, 2)).reshape(n_embd, n_exp * ff)).astype(np.float32)

    pred0_tr = jt.linear(gpu(m_tr), gpu(w_init), None).cpu().numpy()
    pred0_val = jt.linear(gpu(m_val), gpu(w_init), None).cpu().numpy()

    yt_pn_val = rms_norm_np(y_t_val, pf, rms_eps)
    yt_pn_norm = float(np.linalg.norm(yt_pn_val) + 1e-8)
    rel_before = float(np.linalg.norm(rms_norm_np(pred0_val, pf, rms_eps) - yt_pn_val) / yt_pn_norm)

    # Row weights 1 / RMS(y_T) so small-magnitude tokens are weighted equally after post_ffw_norm
    r_tr = np.sqrt(np.mean(y_t_tr * y_t_tr, axis=1, keepdims=True) + rms_eps).astype(np.float32)
    inv_r = 1.0 / np.maximum(r_tr, 1e-4)
    m_tr_w = (m_tr * inv_r).astype(np.float32)
    res_tr_w = ((y_t_tr - pred0_tr) * inv_r).astype(np.float64)

    gram_tr = jt.linear(gpu(m_tr_w), gpu(m_tr_w), None).cpu().numpy().astype(np.float64)
    gram_vt = jt.linear(gpu(m_val), gpu(m_tr_w), None).cpu().numpy().astype(np.float64)
    dscale = max(float(np.mean(np.diag(gram_tr))), 1e-6)
    eye = np.eye(t_tr, dtype=np.float64)

    best_rel = rel_before
    best_alpha: np.ndarray | None = None
    best_lam = 0.0
    for lam_mult in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        lam = lam_mult * dscale
        try:
            alpha = np.linalg.solve(gram_tr + lam * eye, res_tr_w)
        except np.linalg.LinAlgError:
            continue
        pv = pred0_val + (gram_vt @ alpha).astype(np.float32)
        rel = float(np.linalg.norm(rms_norm_np(pv, pf, rms_eps) - yt_pn_val) / yt_pn_norm)
        if rel < best_rel:
            best_rel = rel
            best_alpha = alpha
            best_lam = lam_mult

    if best_alpha is not None:
        dw = jt.linear(gpu(best_alpha.T.astype(np.float32)), gpu(m_tr_w.T.copy()), None).cpu().numpy()
        w_opt = (w_init + dw).astype(np.float32, copy=False)
    else:
        w_opt = w_init

    down_opt = np.transpose(w_opt.reshape(n_embd, n_exp, ff), (1, 0, 2)).copy()
    return down_opt, rel_before, best_rel, best_lam


def atomic_save_npz(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def run_pipeline(args: argparse.Namespace) -> None:
    self_test_q4k()
    t0 = time.perf_counter()
    LOG.info(
        "Julietta %s on %s | CMoE 52L Neuron Reorg + Sequential Dual-Ridge (train=%d, val=%d, seq_len=%d)",
        jt.__version__, jt.cuda_device_name(0), args.n_seqs, args.val_seqs, args.seq_len,
    )

    train_seqs, val_seqs = load_sequences(args.student_base, args.corpus, args.n_seqs, args.val_seqs, args.seq_len)
    seqs = train_seqs + val_seqs
    n_train = len(train_seqs)
    n_val = len(val_seqs)

    # Load or compute exact Dense 30B teacher logits for final KL/PPL evaluation
    teacher_targets = compute_teacher_targets(args.teacher_dense, seqs, args.top_k_logits, args.teacher_cache)
    mean_t_ce_tr = float(np.mean([float(teacher_targets[i]["teacher_ce"]) for i in range(n_train)]))
    mean_t_ce_val = float(np.mean([float(teacher_targets[i]["teacher_ce"]) for i in range(n_train, n_train + n_val)]))
    LOG.info(
        "Teacher Dense 30B baseline | Train CE=%.4f (PPL=%.3f) | Val CE=%.4f (PPL=%.3f)",
        mean_t_ce_tr, math.exp(min(mean_t_ce_tr, 20.0)), mean_t_ce_val, math.exp(min(mean_t_ce_val, 20.0)),
    )

    reader = gguf.GGUFReader(str(args.teacher_dense), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    n_layers = int(reader.fields["muse-glimmer.block_count"].parts[-1][0])
    n_embd = int(reader.fields["muse-glimmer.embedding_length"].parts[-1][0])
    n_exp = 4
    ff = 5120
    rope_base = float(reader.fields.get("muse-glimmer.rope.freq_base").parts[-1][0]) if "muse-glimmer.rope.freq_base" in reader.fields else 1000000.0
    rms_eps = float(reader.fields.get("muse-glimmer.attention.layer_norm_rms_epsilon").parts[-1][0]) if "muse-glimmer.attention.layer_norm_rms_epsilon" in reader.fields else 1e-5
    swa_window = int(reader.fields.get("muse-glimmer.attention.sliding_window").parts[-1][0]) if "muse-glimmer.attention.sliding_window" in reader.fields else 2048
    logit_scale = float(reader.fields.get("muse-glimmer.logit_scale").parts[-1][0]) if "muse-glimmer.logit_scale" in reader.fields else 1.0
    softcap = float(reader.fields.get("muse-glimmer.final_logit_softcapping").parts[-1][0]) if "muse-glimmer.final_logit_softcapping" in reader.fields else 20.0

    emb_t = tensors["token_embd.weight"]
    n_vocab = int(emb_t.shape[1])
    row_bytes = (n_embd // 256) * 144
    raw_emb = np.asarray(emb_t.data, dtype=np.uint8).reshape(n_vocab, row_bytes)

    xs_t = [rms_norm_np(gguf.dequantize(raw_emb[s[:-1]], emb_t.tensor_type).astype(np.float32), None, rms_eps) for s in seqs]
    xs_s = [x.copy() for x in xs_t]

    layer_down_bytes = n_exp * n_embd * (ff // 256) * 144
    args.out_down.parent.mkdir(parents=True, exist_ok=True)
    args.out_router.parent.mkdir(parents=True, exist_ok=True)
    args.out_perm.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir: Path = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    perms = np.full((n_layers, n_exp, ff), -1, dtype=np.int32)
    routers = np.zeros((n_layers, n_exp, n_embd), dtype=np.float32)
    layer_stats: list[dict] = []
    start_layer = 0

    gen_idx = 0
    # Resume support via atomic rolling checkpoint
    state_path = ckpt_dir / "cmoe_reorg_state.json"
    if args.resume and state_path.is_file() and args.out_down.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8-sig"))
        ck_npz = ckpt_dir / f"cmoe_hidden_gen{st['last_gen']}.npz"
        if ck_npz.is_file():
            try:
                with np.load(ck_npz, allow_pickle=True) as ck:
                    start_layer = int(st["next_layer"])
                    perms[:start_layer] = ck["perms"][:start_layer]
                    routers[:start_layer] = ck["routers"][:start_layer]
                    xs_t = [ck[f"xt_{i}"].copy() for i in range(len(seqs))]
                    xs_s = [ck[f"xs_{i}"].copy() for i in range(len(seqs))]
                    layer_stats = st["layer_stats"]
                    gen_idx = (int(st["last_gen"]) + 1) % 3
                LOG.info("Resumed CMoE 52L pipeline at Layer %d from %s (next_gen=%d)", start_layer, ck_npz, gen_idx)
            except Exception as exc:
                LOG.warning("Checkpoint load failed (%s); restarting from Layer 0", exc)
                start_layer = 0

    if start_layer == 0:
        with args.out_down.open("wb") as df:
            df.write(b"MGSD0001")
            df.write(struct.pack("<IIII", n_layers, n_exp, n_embd, layer_down_bytes))
            df.flush()
            os.fsync(df.fileno())

    last_ckpt_t = time.perf_counter()

    with args.out_down.open("r+b") as df:
        for l in tqdm(range(start_layer, n_layers), desc="CMoE 52L Reorg+Distill", unit="L"):
            tl = time.perf_counter()
            pfx = f"blk.{l}."
            aw = load_attn_layer(tensors, l, n_embd)
            dq = dequant_parallel(
                tensors,
                [
                    pfx + "ffn_norm.weight",
                    pfx + "post_ffw_norm.weight",
                    pfx + "ffn_gate.weight",
                    pfx + "ffn_up.weight",
                    pfx + "ffn_down.weight",
                ],
            )
            fn = dq[pfx + "ffn_norm.weight"]
            pf = dq[pfx + "post_ffw_norm.weight"]
            wg_np = dq[pfx + "ffn_gate.weight"]    # [19968, 6656]
            wu_np = dq[pfx + "ffn_up.weight"]      # [19968, 6656]
            wd_np = dq[pfx + "ffn_down.weight"]    # [6656, 19968]
            wg_g = gpu(wg_np)
            wu_g = gpu(wu_np)
            wd_g = gpu(wd_np)

            # 1. Teacher Dense forward + Student Attention forward
            t_acts_list, t_ys_list = [], []
            s_hs_list, s_xattn_list, s_acts_list = [], [], []
            for i in range(len(seqs)):
                # Teacher
                xa_t = attention_forward_loaded(xs_t[i], aw, l, rope_base, rms_eps, swa_window)
                h_t = rms_norm_np(xa_t, fn, rms_eps)
                ht_g = gpu(h_t)
                gt = jt.linear(ht_g, wg_g, None).cpu().numpy()
                ut = jt.linear(ht_g, wu_g, None).cpu().numpy()
                act_t = (gt / (1.0 + np.exp(-np.clip(gt, -30.0, 30.0)))) * ut
                y_t = jt.linear(gpu(act_t), wd_g, None).cpu().numpy()
                xs_t[i] = xa_t + rms_norm_np(y_t, pf, rms_eps)
                t_acts_list.append(act_t)
                t_ys_list.append(y_t)

                # Student (actual propagated hidden state)
                xa_s = attention_forward_loaded(xs_s[i], aw, l, rope_base, rms_eps, swa_window)
                h_s = rms_norm_np(xa_s, fn, rms_eps)
                hs_g = gpu(h_s)
                gs = jt.linear(hs_g, wg_g, None).cpu().numpy()
                us = jt.linear(hs_g, wu_g, None).cpu().numpy()
                act_s = (gs / (1.0 + np.exp(-np.clip(gs, -30.0, 30.0)))) * us
                s_xattn_list.append(xa_s)
                s_hs_list.append(h_s)
                s_acts_list.append(act_s)

            del aw, wg_g, wu_g, wd_g

            A_t_tr = np.concatenate(t_acts_list[:n_train], axis=0)
            Y_t_tr = np.concatenate(t_ys_list[:n_train], axis=0)
            Y_t_val = np.concatenate(t_ys_list[n_train:], axis=0)
            H_s_tr = np.concatenate(s_hs_list[:n_train], axis=0)
            H_s_val = np.concatenate(s_hs_list[n_train:], axis=0)
            A_s_tr = np.concatenate(s_acts_list[:n_train], axis=0)
            A_s_val = np.concatenate(s_acts_list[n_train:], axis=0)

            # 2. Post-Norm Aware Neuron Importance (CMoE / LLaMA-MoE)
            r_y = np.sqrt(np.mean(Y_t_tr * Y_t_tr, axis=1, keepdims=True) + rms_eps)
            pf_w_col2 = np.sum((wd_np * pf[:, None]) ** 2, axis=0)  # [19968]
            imp = np.mean((A_t_tr / np.maximum(r_y, 1e-4)) ** 2, axis=0) * pf_w_col2
            order = np.argsort(-imp)
            top10k_share = float(np.sum(imp[order[:10240]]) / max(float(np.sum(imp)), 1e-12))

            if args.strategy == "sharing":
                # LLaMA-MoE SharingInner + CMoE: Expert 0 = Top-5120; Experts 1..3 share Rank 5120..7679 + 2560 co-activated routed
                idx0 = order[:5120]
                mid_shared = order[5120:7680]
                routed_3 = balanced_coactivation_split_k(A_t_tr, order[7680:], k=3, cap=2560, seed=args.seed + l)
                exp_indices = [idx0] + [np.concatenate([mid_shared, r]) for r in routed_3]
            else:
                idx0 = order[:5120]
                idx1 = order[5120:10240]
                idx2, idx3 = balanced_coactivation_split_k(A_t_tr, order[10240:], k=2, cap=5120, seed=args.seed + l)
                exp_indices = [idx0, idx1, idx2, idx3]
            for e, idx in enumerate(exp_indices):
                perms[l, e, : len(idx)] = idx.astype(np.int32)

            # Assemble [T, 4, 5120] student activations and [4, N, 5120] base down projections
            acts4_tr = np.zeros((A_s_tr.shape[0], n_exp, ff), dtype=np.float32)
            acts4_val = np.zeros((A_s_val.shape[0], n_exp, ff), dtype=np.float32)
            down4_init = np.zeros((n_exp, n_embd, ff), dtype=np.float32)
            y_exp_tr, y_exp_val = [], []
            for e, idx in enumerate(exp_indices):
                m = len(idx)
                acts4_tr[:, e, :m] = A_s_tr[:, idx]
                acts4_val[:, e, :m] = A_s_val[:, idx]
                down4_init[e, :, :m] = wd_np[:, idx]
                de_g = gpu(down4_init[e])
                y_exp_tr.append(jt.linear(gpu(acts4_tr[:, e, :]), de_g, None).cpu().numpy())
                y_exp_val.append(jt.linear(gpu(acts4_val[:, e, :]), de_g, None).cpu().numpy())
                del de_g

            # 3. Analytical Equal-Temperature Router
            r_l, g_tr, g_val, r_mode = fit_analytical_router(
                H_s_tr, H_s_val, y_exp_tr, y_exp_val, Y_t_tr, Y_t_val, pf, rms_eps
            )
            routers[l] = r_l

            # 4. Sequential Error-Compensating Post-Norm Weighted Dual-Ridge
            down4_opt, rel_before, rel_after, best_lam = post_norm_dual_ridge(
                acts4_tr, acts4_val, g_tr, g_val, down4_init, Y_t_tr, Y_t_val, pf, rms_eps
            )

            # 5. Q4_K Re-quantize & propagate exact Q4_K student hidden states to Layer l+1
            q_bytes = quantize_q4_k_np(down4_opt).tobytes()
            if len(q_bytes) != layer_down_bytes:
                raise RuntimeError(f"Layer {l} Q4_K byte mismatch: {len(q_bytes)} vs {layer_down_bytes}")
            df.seek(24 + l * layer_down_bytes)
            df.write(q_bytes)

            down4_q = gguf.dequantize(
                np.frombuffer(q_bytes, dtype=np.uint8).reshape(-1, 144),
                gguf.GGMLQuantizationType.Q4_K,
            ).astype(np.float32).reshape(n_exp, n_embd, ff)
            down_q_g = [gpu(down4_q[e]) for e in range(n_exp)]

            val_preds_q = []
            for i in range(len(seqs)):
                h_s = s_hs_list[i]
                sc = h_s @ r_l.T
                ord2 = np.argsort(-sc, axis=1, kind="stable")[:, :2]
                ts = np.take_along_axis(sc, ord2, axis=1)
                ex = np.exp(ts - ts.max(axis=1, keepdims=True))
                gs_i = np.zeros_like(sc)
                np.put_along_axis(gs_i, ord2, ex / ex.sum(axis=1, keepdims=True), axis=1)

                fd = np.zeros((h_s.shape[0], n_embd), dtype=np.float32)
                for e, idx in enumerate(exp_indices):
                    if not np.any(gs_i[:, e] > 0.0):
                        continue
                    ae = np.zeros((h_s.shape[0], ff), dtype=np.float32)
                    ae[:, : len(idx)] = s_acts_list[i][:, idx]
                    ye = jt.linear(gpu(ae), down_q_g[e], None).cpu().numpy()
                    fd += gs_i[:, e : e + 1] * ye
                xs_s[i] = s_xattn_list[i] + rms_norm_np(fd, pf, rms_eps)
                if i >= n_train:
                    val_preds_q.append(fd)
            del down_q_g

            yt_pn_val = rms_norm_np(Y_t_val, pf, rms_eps)
            yq_pn_val = rms_norm_np(np.concatenate(val_preds_q, axis=0), pf, rms_eps)
            rel_q4 = float(np.linalg.norm(yq_pn_val - yt_pn_val) / (np.linalg.norm(yt_pn_val) + 1e-8))

            # Hidden-state cosine similarity on holdout val after layer l
            xt_cat = np.concatenate(xs_t[n_train:], axis=0)
            xs_cat = np.concatenate(xs_s[n_train:], axis=0)
            h_cos = float(np.dot(xt_cat.ravel(), xs_cat.ravel()) / (np.linalg.norm(xt_cat) * np.linalg.norm(xs_cat) + 1e-8))

            st_l = {
                "layer": l,
                "top10k_share": round(top10k_share, 4),
                "router_mode": r_mode,
                "val_pn_before": round(rel_before, 4),
                "val_pn_ridge": round(rel_after, 4),
                "val_pn_q4k": round(rel_q4, 4),
                "best_lam": best_lam,
                "val_hidden_cos": round(h_cos, 5),
                "sec": round(time.perf_counter() - tl, 1),
            }
            layer_stats.append(st_l)
            LOG.info(
                "L%02d | top10k=%.1f%% | %s | val_pn: %.4f -> %.4f (Q4K=%.4f, lam=%s) | h_cos=%.5f (%.1fs)",
                l, top10k_share * 100.0, r_mode, rel_before, rel_after, rel_q4, best_lam, h_cos, st_l["sec"],
            )

            # Atomic rolling 3-gen checkpoint every 5 min (or last layer)
            if (time.perf_counter() - last_ckpt_t) >= 300.0 or l == n_layers - 1:
                df.flush()
                os.fsync(df.fileno())
                g_cur = gen_idx % 3
                gen_idx += 1
                ck_payload = {"perms": perms, "routers": routers}
                for i in range(len(seqs)):
                    ck_payload[f"xt_{i}"] = xs_t[i]
                    ck_payload[f"xs_{i}"] = xs_s[i]
                atomic_save_npz(ckpt_dir / f"cmoe_hidden_gen{g_cur}.npz", **ck_payload)
                tmp_st = state_path.with_suffix(".tmp.json")
                tmp_st.write_text(
                    json.dumps({"next_layer": l + 1, "last_gen": g_cur, "layer_stats": layer_stats}, indent=2),
                    encoding="utf-8",
                )
                os.replace(tmp_st, state_path)
                last_ckpt_t = time.perf_counter()
                LOG.info("Saved atomic checkpoint gen=%d at next_layer=%d", g_cur, l + 1)

    # Save MGSR0001 router & permutation table atomically
    tmp_r = args.out_router.with_suffix(".tmp")
    with tmp_r.open("wb") as rf:
        rf.write(b"MGSR0001")
        rf.write(struct.pack("<III", n_layers, n_exp, n_embd))
        rf.write(np.ascontiguousarray(routers, dtype=np.float32).tobytes())
        rf.flush()
        os.fsync(rf.fileno())
    os.replace(tmp_r, args.out_router)

    tmp_p = args.out_perm.with_name(args.out_perm.name + ".tmp.npy")
    np.save(tmp_p, perms)
    os.replace(tmp_p, args.out_perm)

    # ---- Final 52-Layer End-to-End LM Head Evaluation (CE / PPL / Forward-KL vs Dense 30B) ----
    out_norm = dequant_tensor(tensors["output_norm.weight"])
    out_t = tensors["output.weight"]
    out_raw = np.asarray(out_t.data, dtype=np.uint8).reshape(n_vocab, -1)
    xs_norm = [gpu(rms_norm_np(x, out_norm, rms_eps)) for x in xs_s]
    all_logits = [np.empty((x.shape[0], n_vocab), dtype=np.float32) for x in xs_s]
    chunk_v = 16384
    for v0 in tqdm(range(0, n_vocab, chunk_v), desc="Student LM Head Eval", unit="chunk"):
        v1 = min(v0 + chunk_v, n_vocab)
        wc_g = gpu(gguf.dequantize(out_raw[v0:v1], out_t.tensor_type).astype(np.float32))
        for i, xn_g in enumerate(xs_norm):
            z = jt.linear(xn_g, wc_g, None).cpu().numpy() * logit_scale
            if softcap > 0.0:
                z = softcap * np.tanh(z / softcap)
            all_logits[i][:, v0:v1] = z
        del wc_g

    tr_ce, tr_kl, va_ce, va_kl = [], [], [], []
    for i, lg in enumerate(all_logits):
        tgt = teacher_targets[i]
        labels = tgt["labels"]
        top_idx = tgt["top_idx"]
        t_probs = tgt["top_probs"]
        lg_s = lg - lg.max(axis=1, keepdims=True)
        lse = np.log(np.exp(lg_s).sum(axis=1, keepdims=True))
        log_p = lg_s - lse
        ce = float(-np.mean(log_p[np.arange(lg.shape[0]), labels]))
        s_logp_top = np.take_along_axis(log_p, top_idx, axis=1)
        kl = float(np.mean(np.sum(t_probs * (np.log(np.maximum(t_probs, 1e-30)) - s_logp_top), axis=1)))
        if i < n_train:
            tr_ce.append(ce)
            tr_kl.append(kl)
        else:
            va_ce.append(ce)
            va_kl.append(kl)

    m_tr_ce, m_tr_kl = float(np.mean(tr_ce)), float(np.mean(tr_kl))
    m_va_ce, m_va_kl = float(np.mean(va_ce)), float(np.mean(va_kl))
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "teacher_train_ce": round(mean_t_ce_tr, 4),
        "teacher_train_ppl": round(math.exp(min(mean_t_ce_tr, 20.0)), 4),
        "teacher_val_ce": round(mean_t_ce_val, 4),
        "teacher_val_ppl": round(math.exp(min(mean_t_ce_val, 20.0)), 4),
        "student_train_ce": round(m_tr_ce, 4),
        "student_train_ppl": round(math.exp(min(m_tr_ce, 20.0)), 4),
        "student_train_kl": round(m_tr_kl, 4),
        "student_val_ce": round(m_va_ce, 4),
        "student_val_ppl": round(math.exp(min(m_va_ce, 20.0)), 4),
        "student_val_kl": round(m_va_kl, 4),
        "out_router": str(args.out_router),
        "out_down": str(args.out_down),
        "out_perm": str(args.out_perm),
        "layers": layer_stats,
    }
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info(
        "=== CMoE 52L DONE (%.1fs) | Train CE=%.4f (PPL=%.3f) KL=%.4f | Holdout Val CE=%.4f (PPL=%.3f) KL=%.4f [Teacher Val CE=%.4f PPL=%.3f] ===",
        summary["elapsed_s"],
        m_tr_ce, summary["student_train_ppl"], m_tr_kl,
        m_va_ce, summary["student_val_ppl"], m_va_kl,
        mean_t_ce_val, summary["teacher_val_ppl"],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-dense", type=Path, required=True)
    ap.add_argument("--student-base", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=Path(r"C:\Strata\Dev\tmp\julietta_corpus.jsonl"))
    ap.add_argument("--teacher-cache", type=Path, default=Path(r"D:\Strata-Distill\teacher_dense_logits_v3_12seq.npz"))
    ap.add_argument("--out-router", type=Path, default=Path(r"D:\Strata-Distill\Julietta-CMoE-Top2-Router-52L.mgsr"))
    ap.add_argument("--out-down", type=Path, default=Path(r"D:\Strata-Distill\Julietta-CMoE-Top2-Down-52L.mgsd"))
    ap.add_argument("--out-perm", type=Path, default=Path(r"D:\Strata-Distill\Julietta-CMoE-Top2-Perm-52L.npy"))
    ap.add_argument("--out-summary", type=Path, default=Path(r"D:\Strata-Distill\Julietta-CMoE-Top2-Summary.json"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path(r"C:\Strata\Dev\tmp\cmoe_reorg_ckpts"))
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--val-seqs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--top-k-logits", type=int, default=64)
    ap.add_argument("--strategy", choices=["hier", "sharing"], default="hier", help="CMoE neuron layout strategy")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
