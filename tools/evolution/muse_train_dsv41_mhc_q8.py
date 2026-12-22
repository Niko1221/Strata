r"""Train & export DSV4.1 DSE1 N-gram + mHC-Q8 (MGEC0001) Top-2 Error Corrector with Dual-Tokenizer Alignment.

Aligns Muse-Glimmer 1.5 30B (262,144 vocab) and DeepSeek-V4.1-Flash-1214 (129,280 vocab + engram.bin ctok):
  1. Decodes causal Muse token suffix -> encodes with DSV4.1 tokenizer -> compresses via engram.bin `token_map`
     -> computes exact DSV4.1 Layer 1 & Layer 14 8-head 2/3/4-gram Engram features ([T, 3, 512], per-order RMSNorm).
     Matches C++ runtime using `d4q4_qwen4_ngram.h` (`muse_to_ds4_q4d4.bin`) + `d4q4_nvme_cache.hpp` (O(1) 4-way).
  2. Connects the 3 aligned n-gram streams (2-gram, 3-gram, 4-gram) to Muse Top-2 hidden state s0 = u*(1+d)+b2 via
     a 4-stream Birkhoff-polytope doubly-stochastic Sinkhorn-Knopp mHC manifold (6 iterations) with Q8_0 QAT.
  3. Trains on exact 262,144-vocab LM-Head Forward-KL + CE against Dense 30B teacher targets.
  4. Exports quantized Q8_0 weights to MGEC0001 binary (`D:\Strata-Distill\Julietta-CMoE-Top2-DSV41-mHC-Q8.mgec`).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import struct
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

from muse_cmoe_dsv41_engram_comp import extract_dsv41_engram_features
from muse_julietta_distill_top2_52 import dequant_tensor
from muse_julietta_e2e_cpt import compute_teacher_targets, load_sequences, rms_norm_np
from muse_vanilla_logit_corr import chunked_lm_head_loss_and_grad

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("muse_train_dsv41_mhc_q8")

K_ORDERS = 3
K_STREAMS = 4
K_ORDER_DIM = 512
K_Q8_BLOCK = 32


def reorder_aligned_features(feats_flat: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
    """Convert [T, 1536] (L1: 3x256, L14: 3x256) into [T, 3, 512] (order o: [L1_o(256), L14_o(256)])
    with per-order RMSNorm matching C++ `MhcEngramCorrector::upload_features`."""
    out_list: list[np.ndarray] = []
    for f, m in zip(feats_flat, masks):
        t_len = f.shape[0]
        f_layers = f.reshape(t_len, 2, K_ORDERS, 256)
        f_orders = np.transpose(f_layers, (0, 2, 1, 3)).reshape(t_len, K_ORDERS, K_ORDER_DIM)
        inv = 1.0 / np.sqrt(np.mean(f_orders * f_orders, axis=-1, keepdims=True) + 1e-5)
        f_orders = np.where(m[:, None, None] > 0.0, f_orders * inv, 0.0).astype(np.float32)
        out_list.append(f_orders)
    return out_list


def quantize_q8_0_bytes(mat: np.ndarray) -> bytes:
    """Pack float32 tensor with last dim multiple of 32 into exact Q8_0 bytes (fp16 scale + 32 int8)."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    assert arr.shape[-1] % K_Q8_BLOCK == 0, f"Last dim {arr.shape[-1]} must be multiple of 32"
    blocks = arr.reshape(-1, K_Q8_BLOCK)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f16 = (amax / 127.0).astype(np.float32).astype(np.float16)
    d = scales_f16.astype(np.float32)[:, None]
    inv_d = np.zeros_like(d)
    np.divide(1.0, d, out=inv_d, where=d > 0.0)
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def fake_quant_q8_0(mat: np.ndarray) -> np.ndarray:
    """Straight-through Q8_0 simulation matching exact fp16 scale + int8 rounding (warning-free)."""
    orig_shape = mat.shape
    blocks = mat.reshape(-1, K_Q8_BLOCK)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16).astype(np.float32)[:, None]
    inv_d = np.zeros_like(d)
    np.divide(1.0, d, out=inv_d, where=d > 0.0)
    qs = np.clip(np.rint(blocks * inv_d), -127, 127)
    return (qs * d).reshape(orig_shape).astype(np.float32)


def mhc_sinkhorn_np(raw_16: np.ndarray) -> np.ndarray:
    """6-iteration Sinkhorn-Knopp projection for [T, 16] -> [T, 4, 4] matching CUDA k_mhc_q8_gate."""
    m = np.exp(np.clip(raw_16.reshape(-1, K_STREAMS, K_STREAMS), -12.0, 12.0)).astype(np.float64)
    for _ in range(6):
        m = m / (np.sum(m, axis=2, keepdims=True) + 1e-8)
        m = m / (np.sum(m, axis=1, keepdims=True) + 1e-8)
    return m.astype(np.float32)


def export_mgec_gguf(
    path: Path,
    diag: np.ndarray,
    b2: np.ndarray,
    mhc_w_q8: bytes,
    mhc_b: np.ndarray,
    w1_q8: bytes,
    b1: np.ndarray,
    w2_q8: bytes,
    n_embd: int,
    rank: int,
    temp_scale: float,
    q4d4_map_path: Path | None = None,
) -> None:
    """Export standalone GGUF v3 containing all Q8_0/F32 mHC-Q8 tensors and optional embedded Q4D4 v2 map."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    w = gguf.GGUFWriter(str(tmp), arch="muse-glimmer-mhc-engram")
    w.add_name("Julietta-CMoE-Top2-DSV41-mHC-Q8")
    w.add_uint32("mhc_engram.hidden_dim", int(n_embd))
    w.add_uint32("mhc_engram.order_dim", int(K_ORDER_DIM))
    w.add_uint32("mhc_engram.n_orders", int(K_ORDERS))
    w.add_uint32("mhc_engram.rank", int(rank))
    w.add_float32("mhc_engram.temp_scale", float(temp_scale))
    w.add_bool("mhc_engram.dual_tokenizer_aligned", True)

    w.add_tensor("mhc_engram.diag", np.ascontiguousarray(diag, dtype=np.float32))
    w.add_tensor("mhc_engram.b2", np.ascontiguousarray(b2, dtype=np.float32))
    w.add_tensor(
        "mhc_engram.mhc_w",
        np.frombuffer(mhc_w_q8, dtype=np.uint8).reshape(20, (n_embd // K_Q8_BLOCK) * 34),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    w.add_tensor("mhc_engram.mhc_b", np.ascontiguousarray(mhc_b, dtype=np.float32))
    w.add_tensor(
        "mhc_engram.w1",
        np.frombuffer(w1_q8, dtype=np.uint8).reshape(K_ORDERS, rank, (K_ORDER_DIM // K_Q8_BLOCK) * 34),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    w.add_tensor("mhc_engram.b1", np.ascontiguousarray(b1, dtype=np.float32))
    w.add_tensor(
        "mhc_engram.w2",
        np.frombuffer(w2_q8, dtype=np.uint8).reshape(K_ORDERS, n_embd, (rank // K_Q8_BLOCK) * 34),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    if q4d4_map_path is not None and q4d4_map_path.is_file():
        q4d4_raw = np.frombuffer(q4d4_map_path.read_bytes(), dtype=np.int8)
        w.add_tensor("mhc_engram.q4d4_map", q4d4_raw, raw_dtype=gguf.GGMLQuantizationType.I8)
        LOG.info("Embedded Q4D4 v2 dual-tokenizer map %s (%.2f MB) into GGUF",
                 q4d4_map_path, len(q4d4_raw) / (1024 * 1024))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, path)
    LOG.info("Exported standalone GGUF mHC-Q8 corrector to %s (%.2f MB)", path, path.stat().st_size / (1024 * 1024))


def convert_mgec_to_gguf(mgec_path: Path, out_gguf: Path, q4d4_map_path: Path | None) -> None:
    """Convert an existing MGEC0001 binary + optional Q4D4 v2 map into a single standalone GGUF v3 file."""
    with mgec_path.open("rb") as f:
        magic = f.read(8)
        if magic != b"MGEC0001":
            raise ValueError(f"Invalid MGEC0001 magic in {mgec_path}")
        n_embd, f_order, n_orders, rank, q8_blk, _flags, temp_scale = struct.unpack("<IIIIIIf", f.read(28))
        if f_order != K_ORDER_DIM or n_orders != K_ORDERS or q8_blk != K_Q8_BLOCK:
            raise ValueError("Unsupported MGEC0001 geometry")
        diag = np.frombuffer(f.read(n_embd * 4), dtype=np.float32).copy()
        b2 = np.frombuffer(f.read(n_embd * 4), dtype=np.float32).copy()
        mhc_w_q8 = f.read(20 * (n_embd // 32) * 34)
        mhc_b = np.frombuffer(f.read(20 * 4), dtype=np.float32).copy()
        w1_q8 = f.read(K_ORDERS * rank * (K_ORDER_DIM // 32) * 34)
        b1 = np.frombuffer(f.read(K_ORDERS * rank * 4), dtype=np.float32).reshape(K_ORDERS, rank).copy()
        w2_q8 = f.read(K_ORDERS * n_embd * (rank // 32) * 34)
    export_mgec_gguf(out_gguf, diag, b2, mhc_w_q8, mhc_b, w1_q8, b1, w2_q8, n_embd, rank, temp_scale, q4d4_map_path)


def export_mgec(path: Path, params: dict[str, np.ndarray], n_embd: int, rank: int, temp_scale: float,
                q4d4_map_path: Path | None = None) -> None:
    if path.suffix.lower() == ".gguf":
        export_mgec_gguf(
            path, params["diag"], params["b2"], quantize_q8_0_bytes(params["mhc_w"]),
            params["mhc_b"], quantize_q8_0_bytes(params["w1"]), params["b1"],
            quantize_q8_0_bytes(params["w2"]), n_embd, rank, temp_scale, q4d4_map_path,
        )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(b"MGEC0001")
        f.write(struct.pack("<IIIIIIf", n_embd, K_ORDER_DIM, K_ORDERS, rank, K_Q8_BLOCK, 3, float(temp_scale)))
        f.write(np.ascontiguousarray(params["diag"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(params["b2"], dtype=np.float32).tobytes())
        f.write(quantize_q8_0_bytes(params["mhc_w"]))
        f.write(np.ascontiguousarray(params["mhc_b"], dtype=np.float32).tobytes())
        f.write(quantize_q8_0_bytes(params["w1"]))
        f.write(np.ascontiguousarray(params["b1"], dtype=np.float32).tobytes())
        f.write(quantize_q8_0_bytes(params["w2"]))
    os.replace(tmp, path)
    LOG.info("Exported MGEC0001 dual-tokenizer mHC-Q8 corrector to %s (%.2f MB)", path, path.stat().st_size / (1024 * 1024))


def train_mhc_q8(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    train_seqs, val_seqs = load_sequences(args.student_base, args.corpus, args.n_seqs, args.val_seqs, args.seq_len)
    seqs = train_seqs + val_seqs
    n_train = len(train_seqs)

    # Dual-tokenizer aligned DSV4.1 Layer 1 & Layer 14 8-head 2/3/4-gram Engram features
    feats_flat, masks_list = extract_dsv41_engram_features(
        seqs, args.student_base, args.ds4_pack, args.ds4_shard3, args.feat_cache,
    )
    feats_list = reorder_aligned_features(feats_flat, masks_list)

    LOG.info(
        "Julietta %s on %s | Dual-Tokenizer Aligned DSV4.1 N-gram + mHC-Q8 Training (rank=%d, steps=%d)",
        jt.__version__, jt.cuda_device_name(0), args.rank, args.steps,
    )
    teacher_targets = compute_teacher_targets(args.teacher_dense, seqs, args.top_k_logits, args.teacher_cache)

    reader = gguf.GGUFReader(str(args.student_base), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    rms_eps = float(reader.fields["muse-glimmer.attention.layer_norm_rms_epsilon"].parts[-1][0])
    logit_scale = float(reader.fields["muse-glimmer.logit_scale"].parts[-1][0])
    softcap = float(reader.fields["muse-glimmer.final_logit_softcapping"].parts[-1][0])
    out_norm = dequant_tensor(tensors["output_norm.weight"]).astype(np.float32)
    out_t = tensors["output.weight"]
    n_vocab = int(out_t.shape[-1])
    out_raw = np.asarray(out_t.data, dtype=np.uint8).reshape(n_vocab, -1)

    ck = np.load(args.hidden_ckpt, allow_pickle=True)
    us_s = [rms_norm_np(ck[f"xs_{i}"].astype(np.float32), out_norm, rms_eps) for i in range(len(seqs))]

    u_tr = np.concatenate(us_s[:n_train], axis=0)
    u_va = np.concatenate(us_s[n_train:], axis=0)
    f_tr = np.concatenate(feats_list[:n_train], axis=0)  # [T_tr, 3, 512]
    f_va = np.concatenate(feats_list[n_train:], axis=0)  # [T_va, 3, 512]
    m_tr = np.concatenate(masks_list[:n_train], axis=0).astype(np.float32)
    m_va = np.concatenate(masks_list[n_train:], axis=0).astype(np.float32)

    lbl_tr = np.concatenate([teacher_targets[i]["labels"] for i in range(n_train)], axis=0).astype(np.int64)
    lbl_va = np.concatenate([teacher_targets[i]["labels"] for i in range(n_train, len(seqs))], axis=0).astype(np.int64)
    tidx_tr = np.concatenate([teacher_targets[i]["top_idx"] for i in range(n_train)], axis=0).astype(np.int64)
    tidx_va = np.concatenate([teacher_targets[i]["top_idx"] for i in range(n_train, len(seqs))], axis=0).astype(np.int64)
    tp_tr = np.concatenate([teacher_targets[i]["top_probs"] for i in range(n_train)], axis=0).astype(np.float32)
    tp_va = np.concatenate([teacher_targets[i]["top_probs"] for i in range(n_train, len(seqs))], axis=0).astype(np.float32)

    n_embd = u_tr.shape[1]
    rank = args.rank

    base_ce, base_kl, _, _ = chunked_lm_head_loss_and_grad(
        u_va, 1.0, out_raw, out_t.tensor_type, lbl_va, tidx_va, tp_va, logit_scale, softcap, 1.0, 0.25, need_grad=False
    )
    LOG.info(
        "Baseline CMoE Top-2 | Val CE=%.4f (PPL=%.3f) KL=%.4f | Aligned coverage tr=%.1f%% va=%.1f%%",
        base_ce, math.exp(min(base_ce, 20.0)), base_kl, 100.0 * float(np.mean(m_tr)), 100.0 * float(np.mean(m_va)),
    )

    rng = np.random.default_rng(args.seed)
    mhc_b_init = np.zeros(20, dtype=np.float32)
    for i in range(K_STREAMS):
        mhc_b_init[i * K_STREAMS + i] = 4.0
    mhc_b_init[16:] = -2.0

    params: dict[str, np.ndarray] = {
        "diag": np.zeros(n_embd, dtype=np.float32),
        "b2": np.zeros(n_embd, dtype=np.float32),
        "mhc_w": (rng.standard_normal((20, n_embd)) * (0.01 / math.sqrt(n_embd))).astype(np.float32),
        "mhc_b": mhc_b_init,
        "w1": (rng.standard_normal((K_ORDERS, rank, K_ORDER_DIM)) * (1.0 / math.sqrt(K_ORDER_DIM))).astype(np.float32),
        "b1": np.zeros((K_ORDERS, rank), dtype=np.float32),
        "w2": np.zeros((K_ORDERS, n_embd, rank), dtype=np.float32),
    }
    adam_m = {k: np.zeros_like(v) for k, v in params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(u: np.ndarray, f: np.ndarray, vm: np.ndarray, quantize: bool):
        mhc_w = fake_quant_q8_0(params["mhc_w"]) if quantize else params["mhc_w"]
        w1 = fake_quant_q8_0(params["w1"]) if quantize else params["w1"]
        w2 = fake_quant_q8_0(params["w2"]) if quantize else params["w2"]

        u_inv_rms = 1.0 / np.sqrt(np.mean(u * u, axis=1, keepdims=True) + 1e-5)
        u_norm = u * u_inv_rms
        logits = u_norm @ mhc_w.T + params["mhc_b"][None, :]
        h_res = mhc_sinkhorn_np(logits[:, :16])
        lp = np.clip(logits[:, 17:20], -30.0, 30.0)
        h_post = 1.0 / (1.0 + np.exp(-lp))

        vm_col = vm[:, None]
        w0 = np.where(vm_col > 0.0, h_res[:, 0, 0:1], 1.0)
        wo = vm_col * (h_res[:, 0, 1:4] + 0.25 * h_post)

        s0 = u * (1.0 + params["diag"][None, :]) + params["b2"][None, :]
        out = w0 * s0

        h1_list, sig1_list, a1_list, s_list = [], [], [], []
        for o in range(K_ORDERS):
            h1 = f[:, o, :] @ w1[o].T + params["b1"][o][None, :]
            sig1 = 1.0 / (1.0 + np.exp(-np.clip(h1, -30.0, 30.0)))
            a1 = h1 * sig1
            so = a1 @ w2[o].T
            out = out + wo[:, o : o + 1] * so
            h1_list.append(h1)
            sig1_list.append(sig1)
            a1_list.append(a1)
            s_list.append(so)

        cache = {
            "u_norm": u_norm, "h_res": h_res, "h_post": h_post, "w0": w0, "wo": wo,
            "s0": s0, "h1": h1_list, "sig1": sig1_list, "a1": a1_list, "s": s_list,
            "w1_eff": w1, "w2_eff": w2, "vm_col": vm_col,
        }
        return out.astype(np.float32), cache

    best_va_kl = base_kl
    best_va_ce = base_ce
    best_step = 0
    best_params = {k: v.copy() for k, v in params.items()}

    for step in tqdm(range(1, args.steps + 1), desc="Aligned-DSV41-mHC-Q8", unit="step"):
        cur_lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(args.steps, 1)))
        u_c, cache = forward(u_tr, f_tr, m_tr, quantize=True)
        tr_ce, tr_kl, grad_u, _ = chunked_lm_head_loss_and_grad(
            u_c, 1.0, out_raw, out_t.tensor_type, lbl_tr, tidx_tr, tp_tr,
            logit_scale, softcap, 1.0, 0.25, need_grad=True,
        )
        assert grad_u is not None

        w0 = cache["w0"]
        wo = cache["wo"]
        s0 = cache["s0"]
        h_post = cache["h_post"]
        h_res = cache["h_res"]
        u_norm = cache["u_norm"]
        vm_col = cache["vm_col"]

        d_s0 = grad_u * w0
        grads: dict[str, np.ndarray] = {
            "diag": np.sum(d_s0 * u_tr, axis=0) + args.wd * params["diag"],
            "b2": np.sum(d_s0, axis=0) + args.wd * params["b2"],
            "w1": np.zeros_like(params["w1"]),
            "b1": np.zeros_like(params["b1"]),
            "w2": np.zeros_like(params["w2"]),
        }

        d_wo = np.zeros((u_tr.shape[0], K_ORDERS), dtype=np.float32)
        for o in range(K_ORDERS):
            so = cache["s"][o]
            a1 = cache["a1"][o]
            h1 = cache["h1"][o]
            sig1 = cache["sig1"][o]
            d_wo[:, o] = np.sum(grad_u * so, axis=1)
            d_so = grad_u * wo[:, o : o + 1]
            grads["w2"][o] = (d_so.T @ a1) + args.wd * params["w2"][o]
            da1 = d_so @ cache["w2_eff"][o]
            dh1 = da1 * (sig1 * (1.0 + h1 * (1.0 - sig1)))
            grads["w1"][o] = (dh1.T @ f_tr[:, o, :]) + args.wd * params["w1"][o]
            grads["b1"][o] = np.sum(dh1, axis=0) + args.wd * params["b1"][o]

        d_w0 = np.sum(grad_u * s0, axis=1, keepdims=True) * vm_col
        d_wo_m = d_wo * vm_col
        d_h0 = np.concatenate([d_w0, d_wo_m], axis=1)
        h0 = h_res[:, 0, :]
        dot_h0 = np.sum(d_h0 * h0, axis=1, keepdims=True)
        d_logits = np.zeros((u_tr.shape[0], 20), dtype=np.float32)
        d_logits[:, 0:4] = h0 * (d_h0 - dot_h0)
        d_logits[:, 17:20] = d_wo_m * 0.25 * h_post * (1.0 - h_post)

        grads["mhc_w"] = (d_logits.T @ u_norm) + args.wd * params["mhc_w"]
        grads["mhc_b"] = np.sum(d_logits, axis=0) + args.wd * params["mhc_b"]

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

        if step % 5 == 0 or step == args.steps:
            u_vc, c_va = forward(u_va, f_va, m_va, quantize=True)
            va_ce, va_kl, _, _ = chunked_lm_head_loss_and_grad(
                u_vc, 1.0, out_raw, out_t.tensor_type, lbl_va, tidx_va, tp_va,
                logit_scale, softcap, 1.0, 0.25, need_grad=False,
            )
            tag = ""
            if va_kl < best_va_kl:
                best_va_kl = va_kl
                best_va_ce = va_ce
                best_step = step
                best_params = {k: v.copy() for k, v in params.items()}
                tag = " *BEST*"
            LOG.info(
                "Step %02d/%02d | w0=%.3f wo=[%.3f,%.3f,%.3f] | Train CE=%.4f KL=%.4f | Val CE=%.4f (PPL=%.3f) KL=%.4f (dKL=%+.4f)%s",
                step, args.steps,
                float(np.mean(c_va["w0"])),
                float(np.mean(c_va["wo"][:, 0])),
                float(np.mean(c_va["wo"][:, 1])),
                float(np.mean(c_va["wo"][:, 2])),
                tr_ce, tr_kl, va_ce, math.exp(min(va_ce, 20.0)), va_kl, va_kl - base_kl, tag,
            )

    export_mgec(args.out_mgec, best_params, n_embd, rank, 1.0, args.q4d4_map)
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "dual_tokenizer_aligned": True,
        "out_mgec": str(args.out_mgec),
        "rank": rank,
        "baseline": {"val_ce": round(base_ce, 4), "val_ppl": round(math.exp(min(base_ce, 20.0)), 4), "val_kl": round(base_kl, 4)},
        "mhc_q8_best": {
            "best_step": best_step,
            "val_ce": round(best_va_ce, 4),
            "val_ppl": round(math.exp(min(best_va_ce, 20.0)), 4),
            "val_kl": round(best_va_kl, 4),
            "delta_kl": round(best_va_kl - base_kl, 4),
        },
    }
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info("=== DONE (%.1fs) ===\n%s", summary["elapsed_s"], json.dumps(summary, indent=2))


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
    ap.add_argument("--out-mgec", type=Path, default=Path(r"D:\Strata-Distill\Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf"))
    ap.add_argument("--q4d4-map", type=Path, default=Path(r"D:\Strata-Distill\muse_to_ds4_q4d4.bin"))
    ap.add_argument("--convert-mgec", type=Path, default=None, help="Convert existing MGEC0001 file to standalone GGUF and exit")
    ap.add_argument("--out-summary", type=Path, default=Path(r"C:\Strata\Dev\tmp\Muse-CMoE-DSV41-mHC-Q8-Summary.json"))
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--val-seqs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--top-k-logits", type=int, default=64)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.convert_mgec is not None:
        convert_mgec_to_gguf(args.convert_mgec, args.out_mgec, args.q4d4_map)
        return
    train_mhc_q8(args)


if __name__ == "__main__":
    main()
