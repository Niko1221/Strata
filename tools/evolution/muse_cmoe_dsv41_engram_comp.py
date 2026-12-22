"""Measure Holdout Val KL / PPL recovery when compensating Muse-Glimmer 1.5 30B Top-2 MoE
(Strategy A CMoE) final hidden states with frozen DeepSeek-V4.1-Flash-1214 DSE1 Engram (n-gram) layers.

Performs a strict 4-arm ablation on exact 262,144-vocab LM-Head Forward-KL and CE:
  - Arm 0 (Baseline): Strategy A CMoE Top-2 unmodified
  - Arm 1 (DSV4.1 Engram Ridge): Closed-form Ridge residual u_S + f_engram @ W_eg -> u_T - u_S
  - Arm 2 (DSV4.1 Engram Gated KL): Zero-init gated Engram residual trained on exact LM-Head KL+CE
  - Arm 3 (Negative Control): Same gated adapter with row-permuted Engram features (proves true n-gram gain)

Uses the hardened Ds4EngramSpec / Ds4Q8EngramReader (dynamic GGUF verification, retry, NaN guard).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import gguf
import julietta as jt
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "ds4_to_qwen4_engram"))

from ds4_engram_hash import DS4_ENGRAM_LAYERS, Ds4EngramSpec, Ds4Q8EngramReader
from muse_engram_cache import pack_tokenizer
from muse_julietta_distill_top2_52 import dequant_tensor
from muse_julietta_e2e_cpt import compute_teacher_targets, gpu, load_sequences, rms_norm_np
from muse_vanilla_logit_corr import chunked_lm_head_loss_and_grad

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("muse_cmoe_dsv41_engram_comp")


def extract_dsv41_engram_features(
    seqs: list[list[int]],
    muse_gguf: Path,
    ds4_pack: Path,
    ds4_shard3: Path,
    feat_cache: Path,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract causal DSV4.1 Layer 1 & Layer 14 Engram features aligned to each Muse token position.

    Returns:
        feats_per_seq: list of [T_i, 1536] float32 (2 layers x 3 n-gram orders x 256D head-averaged RMSNorm)
        valid_mask_per_seq: list of [T_i] float32 (1.0 when causal DSV4.1 alignment succeeded, else 0.0)
    """
    if feat_cache.is_file():
        LOG.info("Loading cached DSV4.1 Engram features from %s", feat_cache)
        z = np.load(feat_cache)
        if len(z.files) >= 2 * len(seqs):
            feats = [z[f"f_{i}"].astype(np.float32) for i in range(len(seqs))]
            masks = [z[f"m_{i}"].astype(np.float32) for i in range(len(seqs))]
            if all(feats[i].shape[0] == len(seqs[i]) - 1 for i in range(len(seqs))):
                return feats, masks

    from strata_tokenizer import Tokenizer

    LOG.info("Extracting DSV4.1 Engram (L1 & L14) features from %s", ds4_shard3)
    muse_tok = Tokenizer.from_gguf(muse_gguf)
    ds_tok = pack_tokenizer(ds4_pack / "tokenizer")
    spec = Ds4EngramSpec.from_engram_bin(ds4_pack / "engram.bin")

    # Compute row addresses for all valid positions across all sequences
    seq_locs: list[np.ndarray] = []
    seq_masks: list[np.ndarray] = []
    hit_count = 0
    total_pos = 0

    for s in seqs:
        t_len = len(s) - 1
        locs = np.full((t_len, len(DS4_ENGRAM_LAYERS), spec.cols), -1, dtype=np.int64)
        mask = np.zeros(t_len, dtype=np.float32)
        for pos in range(t_len):
            total_pos += 1
            # Causal local suffix of up to 4 Muse tokens ending at pos
            w0 = max(0, pos - 3)
            window = s[w0 : pos + 1]
            if any(muse_tok.token_types and muse_tok.token_types[j] in (3, 4) for j in window):
                continue
            try:
                text = muse_tok.decode(window, errors="strict")
            except UnicodeDecodeError:
                continue
            if not text:
                continue
            ds_ids = ds_tok.encode(text, parse_special=False)
            if not ds_ids:
                continue
            if any(ds_tok.token_types and ds_tok.token_types[j] in (3, 4) for j in ds_ids):
                continue
            ctoks = spec.compress_tokens(ds_ids[-spec.ngram :])
            for li in range(len(DS4_ENGRAM_LAYERS)):
                locs[pos, li] = spec.hash_rows(ctoks, li)[-1]
            mask[pos] = 1.0
            hit_count += 1
        seq_locs.append(locs)
        seq_masks.append(mask)

    LOG.info(
        "Causal DSV4.1 alignment coverage: %d/%d positions (%.1f%%)",
        hit_count, total_pos, 100.0 * hit_count / max(total_pos, 1),
    )

    # Gather unique rows sorted per layer from NVMe shard3 using hardened Ds4Q8EngramReader
    feats_per_seq: list[np.ndarray] = [
        np.zeros((len(s) - 1, len(DS4_ENGRAM_LAYERS) * (spec.ngram - 1) * spec.hd), dtype=np.float32)
        for s in seqs
    ]
    with Ds4Q8EngramReader(ds4_shard3, cache_rows=65536, verify_gguf_layout=True) as reader:
        for li, lid in enumerate(DS4_ENGRAM_LAYERS):
            all_rids = np.concatenate([loc[:, li, :].reshape(-1) for loc in seq_locs])
            valid_rids = np.unique(all_rids[all_rids >= 0])
            LOG.info("Reading %d unique Q8_0 Engram rows for DSV4.1 layer %d...", len(valid_rids), lid)
            row_map: dict[int, np.ndarray] = {}
            for rid in tqdm(valid_rids, desc=f"DSV4.1 L{lid} Q8_0 Read", unit="row"):
                row_map[int(rid)] = reader._read_q8_row(lid, int(rid))

            # Pool 8 heads per n-gram order (2-gram, 3-gram, 4-gram) -> 3 * 256 = 768D per layer (1536D total)
            n_orders = spec.ngram - 1
            for si, loc in enumerate(seq_locs):
                t_len = loc.shape[0]
                layer_feat = np.zeros((t_len, n_orders, spec.hd), dtype=np.float32)
                for pos in range(t_len):
                    if seq_masks[si][pos] <= 0.0:
                        continue
                    for o in range(n_orders):
                        acc = np.zeros(spec.hd, dtype=np.float32)
                        for h in range(spec.heads):
                            rid = int(loc[pos, li, o * spec.heads + h])
                            if rid >= 0:
                                acc += row_map[rid]
                        acc /= float(spec.heads)
                        layer_feat[pos, o] = acc
                # Per-order RMSNorm so scale is unit-variance and stable
                norm = np.sqrt(np.mean(layer_feat * layer_feat, axis=-1, keepdims=True) + 1e-5)
                layer_feat = np.where(seq_masks[si][:, None, None] > 0.0, layer_feat / norm, 0.0)
                c0 = li * n_orders * spec.hd
                c1 = c0 + n_orders * spec.hd
                feats_per_seq[si][:, c0:c1] = layer_feat.reshape(t_len, n_orders * spec.hd)

        LOG.info(
            "DSV4.1 reader stats: hits=%d misses=%d retries=%d",
            reader.hits, reader.misses, reader.retries,
        )

    feat_cache.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for i in range(len(seqs)):
        payload[f"f_{i}"] = feats_per_seq[i]
        payload[f"m_{i}"] = seq_masks[i]
    tmp = feat_cache.with_name(feat_cache.name + ".tmp.npz")
    np.savez(tmp, **payload)
    os.replace(tmp, feat_cache)
    LOG.info("Cached DSV4.1 Engram features to %s", feat_cache)
    return feats_per_seq, seq_masks


def train_gated_engram_kl(
    u_tr: np.ndarray,
    u_va: np.ndarray,
    f_tr: np.ndarray,
    f_va: np.ndarray,
    m_tr: np.ndarray,
    m_va: np.ndarray,
    out_raw: np.ndarray,
    out_type: gguf.GGMLQuantizationType,
    lbl_tr: np.ndarray,
    lbl_va: np.ndarray,
    tidx_tr: np.ndarray,
    tidx_va: np.ndarray,
    tp_tr: np.ndarray,
    tp_va: np.ndarray,
    logit_scale: float,
    softcap: float,
    rank: int,
    steps: int,
    lr: float,
    wd: float,
    seed: int,
    label: str,
) -> dict[str, float | int]:
    """Train Zero-Init Gated DSV4.1 Engram residual u_corr = u_S + mask * gate(u_S) * (SiLU(f W1^T) W2^T) on exact KL+CE."""
    n_embd = u_tr.shape[1]
    f_dim = f_tr.shape[1]
    rng = np.random.default_rng(seed)

    # Zero-init w2 so step 0 is exact Strategy A baseline; gate initialized near 0.5 (sigmoid(0))
    params: dict[str, np.ndarray] = {
        "w1": (rng.standard_normal((rank, f_dim)) * (1.0 / math.sqrt(f_dim))).astype(np.float32),
        "b1": np.zeros(rank, dtype=np.float32),
        "w2": np.zeros((n_embd, rank), dtype=np.float32),
        "wg": np.zeros((1, n_embd), dtype=np.float32),
        "bg": np.zeros((1,), dtype=np.float32),
    }
    adam_m = {k: np.zeros_like(v) for k, v in params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(u: np.ndarray, f: np.ndarray, m: np.ndarray):
        h1 = f @ params["w1"].T + params["b1"][None, :]
        sig1 = 1.0 / (1.0 + np.exp(-np.clip(h1, -30.0, 30.0)))
        a1 = h1 * sig1
        delta = a1 @ params["w2"].T  # [T, N]
        g_lin = u @ params["wg"].T + params["bg"][None, :]  # [T, 1]
        gate = 1.0 / (1.0 + np.exp(-np.clip(g_lin, -30.0, 30.0)))  # [T, 1]
        eff_g = gate * m[:, None]
        u_corr = (u + eff_g * delta).astype(np.float32)
        return u_corr, {"h1": h1, "sig1": sig1, "a1": a1, "delta": delta, "gate": gate, "eff_g": eff_g}

    best_va_kl = 1e9
    best_va_ce = 1e9
    best_step = 0

    for step in tqdm(range(1, steps + 1), desc=f"{label} KL Train", unit="step"):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        u_c, cache = forward(u_tr, f_tr, m_tr)
        tr_ce, tr_kl, grad_u, _ = chunked_lm_head_loss_and_grad(
            u_c, 1.0, out_raw, out_type, lbl_tr, tidx_tr, tp_tr,
            logit_scale, softcap, 1.0, 0.25, need_grad=True,
        )
        assert grad_u is not None

        eff_g = cache["eff_g"]
        gate = cache["gate"]
        delta = cache["delta"]
        a1 = cache["a1"]
        h1 = cache["h1"]
        sig1 = cache["sig1"]

        d_delta = grad_u * eff_g  # [T, N]
        d_eff_g = np.sum(grad_u * delta, axis=1, keepdims=True)  # [T, 1]
        d_glin = d_eff_g * m_tr[:, None] * gate * (1.0 - gate)

        grads: dict[str, np.ndarray] = {
            "wg": (d_glin.T @ u_tr) + wd * params["wg"],
            "bg": np.sum(d_glin, axis=0) + wd * params["bg"],
            "w2": (d_delta.T @ a1) + wd * params["w2"],
        }
        da1 = d_delta @ params["w2"]
        dh1 = da1 * (sig1 * (1.0 + h1 * (1.0 - sig1)))
        grads["w1"] = (dh1.T @ f_tr) + wd * params["w1"]
        grads["b1"] = np.sum(dh1, axis=0) + wd * params["b1"]

        gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()) + 1e-12)
        if gnorm > 1.0:
            s_g = 1.0 / gnorm
            for k in grads:
                grads[k] = grads[k] * s_g

        for k, g in grads.items():
            adam_m[k] = beta1 * adam_m[k] + (1.0 - beta1) * g
            adam_v[k] = beta2 * adam_v[k] + (1.0 - beta2) * (g * g)
            m_hat = adam_m[k] / (1.0 - beta1 ** step)
            v_hat = adam_v[k] / (1.0 - beta2 ** step)
            params[k] = params[k] - cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        if step % 5 == 0 or step == steps:
            u_vc, _ = forward(u_va, f_va, m_va)
            va_ce, va_kl, _, _ = chunked_lm_head_loss_and_grad(
                u_vc, 1.0, out_raw, out_type, lbl_va, tidx_va, tp_va,
                logit_scale, softcap, 1.0, 0.25, need_grad=False,
            )
            tag = ""
            if va_kl < best_va_kl:
                best_va_kl = va_kl
                best_va_ce = va_ce
                best_step = step
                tag = " *BEST*"
            LOG.info(
                "[%s] Step %02d/%02d | Train CE=%.4f KL=%.4f | Val CE=%.4f (PPL=%.3f) KL=%.4f%s",
                label, step, steps, tr_ce, tr_kl, va_ce, math.exp(min(va_ce, 20.0)), va_kl, tag,
            )

    return {
        "best_step": best_step,
        "val_ce": round(best_va_ce, 4),
        "val_ppl": round(math.exp(min(best_va_ce, 20.0)), 4),
        "val_kl": round(best_va_kl, 4),
    }


def run_ablation(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    train_seqs, val_seqs = load_sequences(args.student_base, args.corpus, args.n_seqs, args.val_seqs, args.seq_len)
    seqs = train_seqs + val_seqs
    n_train = len(train_seqs)

    feats_list, masks_list = extract_dsv41_engram_features(
        seqs, args.student_base, args.ds4_pack, args.ds4_shard3, args.feat_cache,
    )
    if args.extract_only:
        LOG.info("Extraction complete (--extract-only); exiting.")
        return

    LOG.info("Julietta %s on %s | Muse CMoE + DSV4.1 Engram Residual Compensation Ablation",
             jt.__version__, jt.cuda_device_name(0))
    teacher_targets = compute_teacher_targets(args.teacher_dense, seqs, args.top_k_logits, args.teacher_cache)

    reader = gguf.GGUFReader(str(args.student_base), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    rms_eps = (
        float(reader.fields["muse-glimmer.attention.layer_norm_rms_epsilon"].parts[-1][0])
        if "muse-glimmer.attention.layer_norm_rms_epsilon" in reader.fields
        else 1e-5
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
    out_norm = dequant_tensor(tensors["output_norm.weight"]).astype(np.float32)
    out_t = tensors["output.weight"]
    n_vocab = int(out_t.shape[-1])
    out_raw = np.asarray(out_t.data, dtype=np.uint8).reshape(n_vocab, -1)

    ck = np.load(args.hidden_ckpt, allow_pickle=True)
    us_s = [rms_norm_np(ck[f"xs_{i}"].astype(np.float32), out_norm, rms_eps) for i in range(len(seqs))]
    us_t = [rms_norm_np(ck[f"xt_{i}"].astype(np.float32), out_norm, rms_eps) for i in range(len(seqs))]

    u_tr = np.concatenate(us_s[:n_train], axis=0)
    u_va = np.concatenate(us_s[n_train:], axis=0)
    ut_tr = np.concatenate(us_t[:n_train], axis=0)
    f_tr = np.concatenate(feats_list[:n_train], axis=0)
    f_va = np.concatenate(feats_list[n_train:], axis=0)
    m_tr = np.concatenate(masks_list[:n_train], axis=0)
    m_va = np.concatenate(masks_list[n_train:], axis=0)

    lbl_tr = np.concatenate([teacher_targets[i]["labels"] for i in range(n_train)], axis=0).astype(np.int64)
    lbl_va = np.concatenate([teacher_targets[i]["labels"] for i in range(n_train, len(seqs))], axis=0).astype(np.int64)
    tidx_tr = np.concatenate([teacher_targets[i]["top_idx"] for i in range(n_train)], axis=0).astype(np.int64)
    tidx_va = np.concatenate([teacher_targets[i]["top_idx"] for i in range(n_train, len(seqs))], axis=0).astype(np.int64)
    tp_tr = np.concatenate([teacher_targets[i]["top_probs"] for i in range(n_train)], axis=0).astype(np.float32)
    tp_va = np.concatenate([teacher_targets[i]["top_probs"] for i in range(n_train, len(seqs))], axis=0).astype(np.float32)

    # Arm 0: Strategy A CMoE Baseline
    base_ce, base_kl, _, _ = chunked_lm_head_loss_and_grad(
        u_va, 1.0, out_raw, out_t.tensor_type, lbl_va, tidx_va, tp_va, logit_scale, softcap, 1.0, 0.25, need_grad=False,
    )
    LOG.info("Arm 0 [Strategy A Baseline] | Val CE=%.4f (PPL=%.3f) KL=%.4f",
             base_ce, math.exp(min(base_ce, 20.0)), base_kl)

    # Arm 1: Closed-form Ridge on DSV4.1 Engram features predicting u_T - u_S
    res_tr = (ut_tr - u_tr).astype(np.float64)
    f_tr64 = (f_tr * m_tr[:, None]).astype(np.float64)
    f_va64 = (f_va * m_va[:, None]).astype(np.float64)
    gram = f_tr64 @ f_tr64.T
    dscale = max(float(np.mean(np.diag(gram))), 1e-6)
    eye = np.eye(len(f_tr64), dtype=np.float64)
    best_ridge = {"lam": 0.0, "val_ce": base_ce, "val_kl": base_kl, "val_ppl": math.exp(min(base_ce, 20.0))}
    for lam_m in (1.0, 3.0, 10.0, 30.0, 100.0):
        alpha = np.linalg.solve(gram + lam_m * dscale * eye, res_tr)
        pred_delta = (f_va64 @ f_tr64.T @ alpha).astype(np.float32)
        ce_r, kl_r, _, _ = chunked_lm_head_loss_and_grad(
            u_va + pred_delta, 1.0, out_raw, out_t.tensor_type, lbl_va, tidx_va, tp_va,
            logit_scale, softcap, 1.0, 0.25, need_grad=False,
        )
        LOG.info("Arm 1 [Ridge Engram lam=%.1f] | Val CE=%.4f (PPL=%.3f) KL=%.4f (dKL=%+.4f)",
                 lam_m, ce_r, math.exp(min(ce_r, 20.0)), kl_r, kl_r - base_kl)
        if kl_r < best_ridge["val_kl"]:
            best_ridge = {
                "lam": lam_m,
                "val_ce": round(ce_r, 4),
                "val_ppl": round(math.exp(min(ce_r, 20.0)), 4),
                "val_kl": round(kl_r, 4),
                "delta_kl": round(kl_r - base_kl, 4),
            }

    # Arm 2: Zero-Init Gated DSV4.1 Engram KL Adapter
    arm2 = train_gated_engram_kl(
        u_tr, u_va, f_tr, f_va, m_tr, m_va, out_raw, out_t.tensor_type,
        lbl_tr, lbl_va, tidx_tr, tidx_va, tp_tr, tp_va,
        logit_scale, softcap, args.rank, args.steps, args.lr, args.wd, args.seed, "DSV41-Engram",
    )
    arm2["delta_kl"] = round(float(arm2["val_kl"]) - base_kl, 4)

    # Arm 3: Negative Control (permuted Engram rows)
    rng_neg = np.random.default_rng(args.seed + 999)
    f_tr_perm = f_tr[rng_neg.permutation(len(f_tr))]
    f_va_perm = f_va[rng_neg.permutation(len(f_va))]
    arm3 = train_gated_engram_kl(
        u_tr, u_va, f_tr_perm, f_va_perm, m_tr, m_va, out_raw, out_t.tensor_type,
        lbl_tr, lbl_va, tidx_tr, tidx_va, tp_tr, tp_va,
        logit_scale, softcap, args.rank, args.steps, args.lr, args.wd, args.seed, "Permuted-Ctrl",
    )
    arm3["delta_kl"] = round(float(arm3["val_kl"]) - base_kl, 4)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "baseline": {
            "val_ce": round(base_ce, 4),
            "val_ppl": round(math.exp(min(base_ce, 20.0)), 4),
            "val_kl": round(base_kl, 4),
        },
        "arm1_ridge_engram": best_ridge,
        "arm2_gated_dsv41_engram": arm2,
        "arm3_permuted_control": arm3,
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info("=== ABLATION DONE (%.1fs) ===\n%s", summary["elapsed_s"], json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hidden-ckpt", type=Path, default=Path(r"C:\Strata\Dev\tmp\cmoe_reorg_ckpts\cmoe_hidden_gen0.npz"))
    ap.add_argument("--teacher-dense", type=Path, default=Path(r"C:\Strata\models\muse-recovery-20261221\Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf"))
    ap.add_argument("--student-base", type=Path, default=Path(r"C:\Strata\models\muse-recovery-20261221\Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf"))
    ap.add_argument("--ds4-pack", type=Path, default=Path(r"C:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\hakua-ds4"))
    ap.add_argument("--ds4-shard3", type=Path, default=Path(r"C:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf"))
    ap.add_argument("--corpus", type=Path, default=Path(r"C:\Strata\Dev\tmp\julietta_corpus.jsonl"))
    ap.add_argument("--teacher-cache", type=Path, default=Path(r"D:\Strata-Distill\teacher_dense_logits_v3_12seq.npz"))
    ap.add_argument("--feat-cache", type=Path, default=Path(r"C:\Strata\Dev\tmp\dsv41_engram_12seq_feats.npz"))
    ap.add_argument("--out-summary", type=Path, default=Path(r"C:\Strata\Dev\tmp\Muse-CMoE-DSV41Engram-Summary.json"))
    ap.add_argument("--extract-only", action="store_true", help="Only extract and cache DSV4.1 Engram features (CPU/NVMe)")
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--val-seqs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--top-k-logits", type=int, default=64)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
