"""End-to-end 52-layer + LM Head Continued Pretraining & Logit KL Distillation (CPT + KD)
for Muse-Glimmer 1.5 30B Top-2 MoE using Julietta 0.2.0 on CUDA with Activation Checkpointing.

Propagates full sequences through ALL 52 layers (exact GQA Attention + Q/K RMSNorm + iRoPE +
Attention Gate + Post-Norm + Top-2 MoE FFN + LM Head):
  1. Teacher pass: runs the original unmodified Dense 30B GGUF to capture exact top-K next-token
     probability distributions (teacher logits).
  2. Student E2E CPT+KD pass: runs full 52-layer forward with per-layer activation checkpointing,
     computes Next-Token Cross-Entropy + Teacher Logit KL loss at the LM Head, and backpropagates
     gradients from LM Head all the way from Layer 51 down to Layer 0 into:
       - All 52 layers' Top-2 routers (ffn_gate_inp.weight)
       - All 52 layers' 4-expert down-projection LoRA adapters (A_l, B_l, rank r)
     using AdamW with cosine LR and best-validation checkpointing.
  3. Merges trained LoRA adapters into ffn_down_exps, re-quantizes to Q4_K, and writes updated
     MGSR0001 + MGSD0001 artifacts ready for GGUF baking.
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("muse_julietta_e2e_cpt")


def gpu(x: np.ndarray, grad: bool = False):
    return jt.from_numpy(np.ascontiguousarray(x, dtype=np.float32), "cuda", grad)


def full_attention_layer(l: int) -> bool:
    return (l + 1) % 4 == 0


def rms_norm_jt(x, w_g, eps: float):
    # x: [T, D], w_g: [D] or None
    ms = (x * x).mean(dim=-1, keepdim=True)
    y = x * ((ms + eps) ** -0.5)
    return y * w_g if w_g is not None else y


def rms_norm_np(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    y = x * inv
    return y * w if w is not None else y


def rope_np(x: np.ndarray, base: float) -> np.ndarray:
    # Interleaved rotation (llama.cpp NORM style, matching forward.hpp): pairs (2i, 2i+1).
    # x: [T, H, D]
    t, h, d = x.shape
    pos = np.arange(t, dtype=np.float32)[:, None]
    inv_freq = 1.0 / (base ** (np.arange(0, d, 2, dtype=np.float32) / float(d)))
    angles = pos * inv_freq[None, :]  # [T, D/2]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x0 = x[:, :, 0::2]
    x1 = x[:, :, 1::2]
    out = np.empty_like(x)
    out[:, :, 0::2] = x0 * cos - x1 * sin
    out[:, :, 1::2] = x0 * sin + x1 * cos
    return out


def causal_gqa_attention_np(q: np.ndarray, k: np.ndarray, v: np.ndarray, window: int) -> np.ndarray:
    # q: [T, 32, 128], k: [T, 2, 128], v: [T, 2, 128]
    t, nh, d = q.shape
    kvh = k.shape[1]
    rep = nh // kvh
    k_rep = np.repeat(k, rep, axis=1)  # [T, 32, 128]
    v_rep = np.repeat(v, rep, axis=1)  # [T, 32, 128]
    scale = 1.0 / math.sqrt(float(d))
    # [H, T, D] @ [H, D, T] -> [H, T, T]
    qt = np.transpose(q, (1, 0, 2))
    kt = np.transpose(k_rep, (1, 2, 0))
    vt = np.transpose(v_rep, (1, 0, 2))
    scores = np.matmul(qt, kt) * scale
    i_idx = np.arange(t)[:, None]
    j_idx = np.arange(t)[None, :]
    mask = j_idx > i_idx
    if window > 0:
        mask = mask | ((i_idx - j_idx) >= window)
    scores[:, mask] = -1e9
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-30)
    out = np.matmul(probs, vt)  # [H, T, D]
    return np.transpose(out, (1, 0, 2)).reshape(t, nh * d).astype(np.float32)


_DEQUANT_POOL = ThreadPoolExecutor(max_workers=6)


def dequant_parallel(tensors: dict, names: list[str]) -> dict[str, np.ndarray]:
    futs = {name: _DEQUANT_POOL.submit(dequant_tensor, tensors[name]) for name in names}
    return {name: fut.result() for name, fut in futs.items()}


def load_attn_layer(tensors: dict, l: int, n_embd: int) -> dict:
    pfx = f"blk.{l}."
    names = [
        pfx + "attn_norm.weight",
        pfx + "attn_q.weight",
        pfx + "attn_k.weight",
        pfx + "attn_v.weight",
        pfx + "attn_gate.weight",
        pfx + "attn_q_norm.weight",
        pfx + "attn_k_norm.weight",
        pfx + "attn_output.weight",
        pfx + "post_attention_norm.weight",
    ]
    dq = dequant_parallel(tensors, names)
    return {
        "an": dq[pfx + "attn_norm.weight"],
        "wq": gpu(dq[pfx + "attn_q.weight"].reshape(4096, n_embd)),
        "wk": gpu(dq[pfx + "attn_k.weight"].reshape(256, n_embd)),
        "wv": gpu(dq[pfx + "attn_v.weight"].reshape(256, n_embd)),
        "wz": gpu(dq[pfx + "attn_gate.weight"].reshape(4096, n_embd)),
        "qn": dq[pfx + "attn_q_norm.weight"],
        "kn": dq[pfx + "attn_k_norm.weight"],
        "wo": gpu(dq[pfx + "attn_output.weight"].reshape(n_embd, 4096)),
        "pa": dq[pfx + "post_attention_norm.weight"],
    }


def attention_forward_loaded(x: np.ndarray, aw: dict, l: int, rope_base: float, rms_eps: float, swa_window: int) -> np.ndarray:
    t = x.shape[0]
    ha = rms_norm_np(x, aw["an"], rms_eps)
    ha_g = gpu(ha)
    q = jt.linear(ha_g, aw["wq"], None).cpu().numpy().reshape(t, 32, 128)
    k = jt.linear(ha_g, aw["wk"], None).cpu().numpy().reshape(t, 2, 128)
    v = jt.linear(ha_g, aw["wv"], None).cpu().numpy().reshape(t, 2, 128)
    z = jt.linear(ha_g, aw["wz"], None).cpu().numpy()
    q = rms_norm_np(q, aw["qn"], rms_eps)
    k = rms_norm_np(k, aw["kn"], rms_eps)
    if not full_attention_layer(l):
        q = rope_np(q, rope_base)
        k = rope_np(k, rope_base)
    window = 0 if full_attention_layer(l) else swa_window
    o = causal_gqa_attention_np(q, k, v, window)
    o = o / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    aout = jt.linear(gpu(o), aw["wo"], None).cpu().numpy()
    return x + rms_norm_np(aout, aw["pa"], rms_eps)


def attention_forward_np(x: np.ndarray, tensors: dict, l: int, rope_base: float, rms_eps: float, swa_window: int) -> np.ndarray:
    aw = load_attn_layer(tensors, l, x.shape[1])
    return attention_forward_loaded(x, aw, l, rope_base, rms_eps, swa_window)


def load_sequences(
    model_path: Path, corpus_path: Path | None, n_seqs: int, val_seqs: int, seq_len: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    import sys as _sys
    repo_root = Path(__file__).resolve().parents[2]
    _sys.path.insert(0, str(repo_root / "terminal" / "tools"))
    from strata_tokenizer import Tokenizer

    tk = Tokenizer.from_gguf(model_path)
    bos = int(tk.special_ids["tokenizer.ggml.bos_token_id"])
    builtin_texts: list[str] = [
        "円周率 π が 3.05 より大きいことを正十二角形を用いて証明する。半径1の円に内接する正十二角形の周長は 12 * 2 * sin(15°) = 6(√6 - √2) である。2.44^2 = 5.9536 < 6 より √6 > 2.44、1.42^2 = 2.0164 > 2 より √2 < 1.42。よって π > 3(2.44 - 1.42) = 3.06 > 3.05。",
        "π^e と e^π の大小を比較するため、両辺の自然対数を取ると e ln(π) と π ln(e) の比較、すなわち (ln π)/π と (ln e)/e の比較に帰着する。f(x) = (ln x)/x を微分すると f'(x) = (1 - ln x)/x^2 となり、x = e で極大かつ最大をとる。π > e なので f(π) < f(e)、よって e^π > π^e である。",
        "Generate an SVG of a pelican riding a bicycle: <svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 600'><circle cx='250' cy='420' r='80' fill='none' stroke='#333' stroke-width='8'/></svg>",
        "def parking_fee(minutes: int) -> int:\n    if minutes < 0:\n        return -1\n    days = minutes // 1440\n    rem = minutes % 1440\n    if rem <= 15:\n        day_fee = 0\n    else:\n        blocks = (rem - 15 + 29) // 30\n        day_fee = min(1500, blocks * 200)\n    return days * 1500 + day_fee\n",
    ]
    train_list: list[np.ndarray] = []
    val_list: list[np.ndarray] = []
    for text in builtin_texts:
        ids = [bos] + tk.encode(text[:4096], parse_special=False)
        if len(ids) >= seq_len + 1:
            train_list.append(np.asarray(ids[: seq_len + 1], dtype=np.int64))
        elif len(ids) >= 32:
            train_list.append(np.asarray(ids, dtype=np.int64))

    if corpus_path and corpus_path.is_file():
        with corpus_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if len(train_list) >= n_seqs and len(val_list) >= val_seqs:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                split = obj.get("split", "train")
                raw_ids = obj.get("ids")
                if isinstance(raw_ids, list) and len(raw_ids) >= seq_len:
                    ids = raw_ids[: seq_len + 1] if raw_ids[0] == bos else ([bos] + raw_ids[:seq_len])
                    arr = np.asarray(ids[: seq_len + 1], dtype=np.int64)
                    if split == "holdout" and len(val_list) < val_seqs:
                        val_list.append(arr)
                    elif split != "holdout" and len(train_list) < n_seqs:
                        train_list.append(arr)
                else:
                    t = obj.get("text") or obj.get("prompt") or obj.get("content") or ""
                    if len(t) >= 80 and len(train_list) < n_seqs:
                        ids = [bos] + tk.encode(t[:4096], parse_special=False)
                        if len(ids) >= 32:
                            train_list.append(np.asarray(ids[: seq_len + 1], dtype=np.int64))

    train_list = train_list[:n_seqs]
    val_list = val_list[:val_seqs]
    LOG.info(
        "Prepared %d train + %d holdout val sequences (len=%d..%d) for E2E KL=0 Backprop",
        len(train_list), len(val_list),
        min(len(s) for s in train_list + val_list),
        max(len(s) for s in train_list + val_list),
    )
    return train_list, val_list


def compute_teacher_targets(
    dense_path: Path,
    seqs: list[np.ndarray],
    top_k_logits: int,
    cache_path: Path,
) -> list[dict[str, np.ndarray]]:
    if cache_path.is_file():
        data = np.load(cache_path, allow_pickle=True)
        cached = list(data["targets"])
        if len(cached) == len(seqs) and all(len(cached[i]["labels"]) == len(seqs[i]) - 1 for i in range(len(seqs))):
            LOG.info("Loading cached Dense 30B teacher targets (%d seqs) from %s", len(cached), cache_path)
            return cached
        LOG.info("Teacher cache %s shape mismatch (%d vs %d seqs); recomputing", cache_path, len(cached), len(seqs))

    LOG.info("Running unmodified Dense 30B teacher forward on %d sequences...", len(seqs))
    reader = gguf.GGUFReader(str(dense_path), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    n_layers = int(reader.fields["muse-glimmer.block_count"].parts[-1][0])
    n_embd = int(reader.fields["muse-glimmer.embedding_length"].parts[-1][0])
    rope_base = float(reader.fields.get("muse-glimmer.rope.freq_base").parts[-1][0]) if "muse-glimmer.rope.freq_base" in reader.fields else 1000000.0
    rms_eps = float(reader.fields.get("muse-glimmer.attention.layer_norm_rms_epsilon").parts[-1][0]) if "muse-glimmer.attention.layer_norm_rms_epsilon" in reader.fields else 1e-5
    swa_window = int(reader.fields.get("muse-glimmer.attention.sliding_window").parts[-1][0]) if "muse-glimmer.attention.sliding_window" in reader.fields else 2048
    logit_scale = float(reader.fields.get("muse-glimmer.logit_scale").parts[-1][0]) if "muse-glimmer.logit_scale" in reader.fields else 1.0
    softcap = float(reader.fields.get("muse-glimmer.final_logit_softcapping").parts[-1][0]) if "muse-glimmer.final_logit_softcapping" in reader.fields else 20.0

    emb_t = tensors["token_embd.weight"]
    n_vocab = int(emb_t.shape[1])
    row_bytes = (n_embd // 256) * 144
    raw_emb = np.asarray(emb_t.data, dtype=np.uint8).reshape(n_vocab, row_bytes)

    xs: list[np.ndarray] = []
    for s in seqs:
        inp = s[:-1]
        e = gguf.dequantize(raw_emb[inp], emb_t.tensor_type).astype(np.float32)
        xs.append(rms_norm_np(e, None, rms_eps))

    for l in tqdm(range(n_layers), desc="Teacher Dense 30B (52L)", unit="layer"):
        pfx = f"blk.{l}."
        aw = load_attn_layer(tensors, l, n_embd)
        dq = dequant_parallel(tensors, [
            pfx + "ffn_norm.weight",
            pfx + "post_ffw_norm.weight",
            pfx + "ffn_gate.weight",
            pfx + "ffn_up.weight",
            pfx + "ffn_down.weight",
        ])
        fn = dq[pfx + "ffn_norm.weight"]
        pf = dq[pfx + "post_ffw_norm.weight"]
        wg_g = gpu(dq[pfx + "ffn_gate.weight"])
        wu_g = gpu(dq[pfx + "ffn_up.weight"])
        wd_g = gpu(dq[pfx + "ffn_down.weight"])
        for i in range(len(xs)):
            x = attention_forward_loaded(xs[i], aw, l, rope_base, rms_eps, swa_window)
            h = rms_norm_np(x, fn, rms_eps)
            h_g = gpu(h)
            g_out = jt.linear(h_g, wg_g, None).cpu().numpy()
            u_out = jt.linear(h_g, wu_g, None).cpu().numpy()
            act = (g_out / (1.0 + np.exp(-np.clip(g_out, -30.0, 30.0)))) * u_out
            fd = jt.linear(gpu(act), wd_g, None).cpu().numpy()
            xs[i] = x + rms_norm_np(fd, pf, rms_eps)
        del aw, wg_g, wu_g, wd_g

    out_norm = dequant_tensor(tensors["output_norm.weight"])
    out_t = tensors["output.weight"]
    # Chunked LM head matmul so 202048 x 6656 never exceeds VRAM
    targets: list[dict[str, np.ndarray]] = []
    out_raw = np.asarray(out_t.data, dtype=np.uint8).reshape(n_vocab, -1)
    chunk_v = 16384
    all_logits = [np.empty((x.shape[0], n_vocab), dtype=np.float32) for x in xs]
    xs_norm = [gpu(rms_norm_np(x, out_norm, rms_eps)) for x in xs]
    for v0 in tqdm(range(0, n_vocab, chunk_v), desc="Teacher LM Head", unit="chunk"):
        v1 = min(v0 + chunk_v, n_vocab)
        w_chunk = gguf.dequantize(out_raw[v0:v1], out_t.tensor_type).astype(np.float32)
        wc_g = gpu(w_chunk)
        for i, xn_g in enumerate(xs_norm):
            z = jt.linear(xn_g, wc_g, None).cpu().numpy() * logit_scale
            if softcap > 0.0:
                z = softcap * np.tanh(z / softcap)
            all_logits[i][:, v0:v1] = z
        del wc_g

    teacher_ces = []
    for i, lg in enumerate(all_logits):
        labels = seqs[i][1:].astype(np.int32)
        lg_s = lg - lg.max(axis=1, keepdims=True)
        lse = np.log(np.exp(lg_s).sum(axis=1, keepdims=True))
        t_ce = float(-np.mean(lg_s[np.arange(lg.shape[0]), labels] - lse[:, 0]))
        teacher_ces.append(t_ce)
        top_idx = np.argpartition(-lg, top_k_logits, axis=1)[:, :top_k_logits]
        top_val = np.take_along_axis(lg, top_idx, axis=1)
        top_val = top_val - top_val.max(axis=1, keepdims=True)
        probs = np.exp(top_val)
        probs = (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)
        targets.append({"top_idx": top_idx.astype(np.int32), "top_probs": probs, "labels": labels, "teacher_ce": np.float32(t_ce)})
    mean_t_ce = float(np.mean(teacher_ces))
    LOG.info("Teacher Dense 30B exact baseline | mean CE=%.4f | PPL=%.3f", mean_t_ce, math.exp(min(mean_t_ce, 20.0)))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, targets=np.array(targets, dtype=object))
    LOG.info("Saved Dense 30B teacher targets to %s", cache_path)
    return targets


def run_e2e_cpt(args: argparse.Namespace) -> None:
    self_test_q4k()
    t0 = time.perf_counter()
    LOG.info(
        "Julietta %s on %s | E2E 52L Top-%d Backprop (rank=%d, epochs=%d, ce_w=%.2f, kl_w=%.2f, lr=%.2e)",
        jt.__version__, jt.cuda_device_name(0), args.top_k, args.rank, args.epochs, args.ce_weight, args.kl_weight, args.lr,
    )

    train_seqs, val_seqs = load_sequences(args.student, args.corpus, args.n_seqs, args.val_seqs, args.seq_len)
    seqs = train_seqs + val_seqs
    n_train = len(train_seqs)
    n_val = len(val_seqs)
    targets = compute_teacher_targets(args.teacher_dense, seqs, args.top_k_logits, args.teacher_cache)

    reader = gguf.GGUFReader(str(args.student), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    n_layers = int(reader.fields["muse-glimmer.block_count"].parts[-1][0])
    n_embd = int(reader.fields["muse-glimmer.embedding_length"].parts[-1][0])
    n_exp = int(reader.fields["muse-glimmer.expert_count"].parts[-1][0])
    ff = int(reader.fields["muse-glimmer.expert_feed_forward_length"].parts[-1][0])
    rope_base = float(reader.fields.get("muse-glimmer.rope.freq_base").parts[-1][0]) if "muse-glimmer.rope.freq_base" in reader.fields else 1000000.0
    rms_eps = float(reader.fields.get("muse-glimmer.attention.layer_norm_rms_epsilon").parts[-1][0]) if "muse-glimmer.attention.layer_norm_rms_epsilon" in reader.fields else 1e-5
    swa_window = int(reader.fields.get("muse-glimmer.attention.sliding_window").parts[-1][0]) if "muse-glimmer.attention.sliding_window" in reader.fields else 2048
    logit_scale = float(reader.fields.get("muse-glimmer.logit_scale").parts[-1][0]) if "muse-glimmer.logit_scale" in reader.fields else 1.0
    softcap = float(reader.fields.get("muse-glimmer.final_logit_softcapping").parts[-1][0]) if "muse-glimmer.final_logit_softcapping" in reader.fields else 20.0

    dense_tensors = None
    if args.init_down_from_dense:
        dense_reader = gguf.GGUFReader(str(args.teacher_dense), mode="r")
        dense_tensors = {t.name: t for t in dense_reader.tensors}
        LOG.info("Initializing base ffn_down_exps from unmodified Dense 30B weights (clean split 5120/5120/4864/4864)")

    def load_base_down_4(l_idx: int) -> np.ndarray:
        if dense_tensors is not None:
            wd = dequant_tensor(dense_tensors[f"blk.{l_idx}.ffn_down.weight"])  # [N, 19968]
            out = np.zeros((n_exp, n_embd, ff), dtype=np.float32)
            spans = [(0, 5120), (5120, 10240), (10240, 15104), (15104, 19968)]
            for e, (c0, c1) in enumerate(spans):
                out[e, :, : c1 - c0] = wd[:, c0:c1]
            return out
        return dequant_tensor(tensors[f"blk.{l_idx}.ffn_down_exps.weight"]).reshape(n_exp, n_embd, ff)

    # Initialize trainable parameters in CPU RAM:
    #   routers[l]: [4, N] initialized from baked student GGUF ffn_gate_inp.weight
    #   lora_A[l]:  [4, r, FF] Kaiming init, lora_B[l]: [4, N, r] zero init (starts exact at student!)
    rng = np.random.default_rng(args.seed)
    routers = [dequant_tensor(tensors[f"blk.{l}.ffn_gate_inp.weight"]).reshape(n_exp, n_embd).copy() for l in range(n_layers)]
    lora_A = [(rng.standard_normal((n_exp, args.rank, ff)).astype(np.float32) * (1.0 / math.sqrt(ff))) for _ in range(n_layers)]
    lora_B = [np.zeros((n_exp, n_embd, args.rank), dtype=np.float32) for _ in range(n_layers)]
    # AdamW moments in CPU RAM
    m_r = [np.zeros_like(w) for w in routers]
    v_r = [np.zeros_like(w) for w in routers]
    m_A = [np.zeros_like(w) for w in lora_A]
    v_A = [np.zeros_like(w) for w in lora_A]
    m_B = [np.zeros_like(w) for w in lora_B]
    v_B = [np.zeros_like(w) for w in lora_B]

    emb_t = tensors["token_embd.weight"]
    n_vocab = int(emb_t.shape[1])
    row_bytes = (n_embd // 256) * 144
    raw_emb = np.asarray(emb_t.data, dtype=np.uint8).reshape(n_vocab, row_bytes)
    out_norm = dequant_tensor(tensors["output_norm.weight"])
    out_t = tensors["output.weight"]
    out_raw = np.asarray(out_t.data, dtype=np.uint8).reshape(n_vocab, -1)

    init_xs = [rms_norm_np(gguf.dequantize(raw_emb[s[:-1]], emb_t.tensor_type).astype(np.float32), None, rms_eps) for s in seqs]

    def adam_step(param, grad, m, v, lr_cur, step_idx, wd=0.0):
        b1, b2, eps = 0.9, 0.999, 1e-8
        m[:] = b1 * m + (1.0 - b1) * grad
        v[:] = b2 * v + (1.0 - b2) * (grad * grad)
        mh = m / (1.0 - b1 ** step_idx)
        vh = v / (1.0 - b2 ** step_idx)
        if wd > 0.0:
            param *= (1.0 - lr_cur * wd)
        param -= lr_cur * mh / (np.sqrt(vh) + eps)

    batch_size = max(1, min(args.batch_size, n_train))
    batches = [list(range(i, min(i + batch_size, n_train))) for i in range(0, n_train, batch_size)]
    val_indices = list(range(n_train, n_train + n_val))
    total_steps = args.epochs * len(batches)
    global_step = 0
    start_epoch = 0
    best_loss = float("inf")
    best_kl = float("inf")
    best_routers = [w.copy() for w in routers]
    best_A = [w.copy() for w in lora_A]
    best_B = [w.copy() for w in lora_B]

    ckpt_dir: Path = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_gen = 0

    def save_ckpt(ep_done: int) -> None:
        nonlocal ckpt_gen
        gen = ckpt_gen % 3
        p = ckpt_dir / f"e2e_cpt_gen{gen}.npz"
        tmp_p = ckpt_dir / f"e2e_cpt_gen{gen}.tmp.npz"
        ckpt_gen += 1
        np.savez(
            tmp_p,
            ep_done=np.int32(ep_done),
            global_step=np.int32(global_step),
            best_loss=np.float32(best_loss),
            routers=np.stack(routers, axis=0),
            lora_A=np.stack(lora_A, axis=0),
            lora_B=np.stack(lora_B, axis=0),
            best_routers=np.stack(best_routers, axis=0),
            best_A=np.stack(best_A, axis=0),
            best_B=np.stack(best_B, axis=0),
            m_r=np.stack(m_r, axis=0),
            v_r=np.stack(v_r, axis=0),
            m_A=np.stack(m_A, axis=0),
            v_A=np.stack(v_A, axis=0),
            m_B=np.stack(m_B, axis=0),
            v_B=np.stack(v_B, axis=0),
        )
        os.replace(tmp_p, p)
        LOG.info("Saved atomic rolling checkpoint (gen %d) to %s (epoch=%d best_loss=%.4f)", gen, p, ep_done, best_loss)

    if args.resume:
        ckpts = sorted(ckpt_dir.glob("e2e_cpt_gen*.npz"), key=lambda q: q.stat().st_mtime, reverse=True)
        if ckpts:
            LOG.info("Resuming from checkpoint %s", ckpts[0])
            ck = np.load(ckpts[0])
            start_epoch = int(ck["ep_done"])
            global_step = int(ck["global_step"])
            best_loss = float(ck["best_loss"])
            routers = [ck["routers"][l].copy() for l in range(n_layers)]
            lora_A = [ck["lora_A"][l].copy() for l in range(n_layers)]
            lora_B = [ck["lora_B"][l].copy() for l in range(n_layers)]
            best_routers = [ck["best_routers"][l].copy() for l in range(n_layers)]
            best_A = [ck["best_A"][l].copy() for l in range(n_layers)]
            best_B = [ck["best_B"][l].copy() for l in range(n_layers)]
            m_r = [ck["m_r"][l].copy() for l in range(n_layers)]
            v_r = [ck["v_r"][l].copy() for l in range(n_layers)]
            m_A = [ck["m_A"][l].copy() for l in range(n_layers)]
            v_A = [ck["v_A"][l].copy() for l in range(n_layers)]
            m_B = [ck["m_B"][l].copy() for l in range(n_layers)]
            v_B = [ck["v_B"][l].copy() for l in range(n_layers)]

    last_ckpt_t = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        epoch_ce, epoch_kl = 0.0, 0.0
        val_ce, val_kl = 0.0, 0.0
        for b_idx, batch in enumerate(batches):
            global_step += 1
            frac = 0.5 * (1.0 + math.cos(math.pi * (global_step - 1) / max(total_steps, 1)))
            lr_cur = args.lr * (0.05 + 0.95 * frac)

            # Piggyback holdout val sequences on the first batch of each epoch so val KL costs ZERO extra dequantization
            include_val = (b_idx == 0 and n_val > 0)
            run_indices = batch + (val_indices if include_val else [])
            n_b = len(batch)

            xs_b = [init_xs[s_idx].copy() for s_idx in run_indices]
            # Cache fp16 h, acts_4, base_ye for train seqs so 52L backward needs ZERO dequantization!
            ckpt_h: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
            ckpt_acts: list[list[list[np.ndarray]]] = [[] for _ in range(n_layers)]
            ckpt_base_ye: list[list[list[np.ndarray]]] = [[] for _ in range(n_layers)]
            ckpt_pf: list[np.ndarray] = [None] * n_layers  # type: ignore

            # ---- E2E Forward across all 52 layers (6-core parallel dequant, batched per layer) ----
            for l in tqdm(range(n_layers), desc=f"Ep{epoch+1} B{b_idx+1} Fwd", unit="L", leave=False):
                pfx = f"blk.{l}."
                aw = load_attn_layer(tensors, l, n_embd)
                dq_names = [
                    pfx + "ffn_norm.weight",
                    pfx + "post_ffw_norm.weight",
                    pfx + "ffn_gate_exps.weight",
                    pfx + "ffn_up_exps.weight",
                ]
                if dense_tensors is None:
                    dq_names.append(pfx + "ffn_down_exps.weight")
                dq = dequant_parallel(tensors, dq_names)
                fn = dq[pfx + "ffn_norm.weight"]
                pf = dq[pfx + "post_ffw_norm.weight"]
                ckpt_pf[l] = pf
                gate_4 = dq[pfx + "ffn_gate_exps.weight"].reshape(n_exp, ff, n_embd)
                up_4 = dq[pfx + "ffn_up_exps.weight"].reshape(n_exp, ff, n_embd)
                down_4 = dq[pfx + "ffn_down_exps.weight"].reshape(n_exp, n_embd, ff) if dense_tensors is None else load_base_down_4(l)
                gate_g = [gpu(gate_4[e]) for e in range(n_exp)]
                up_g = [gpu(up_4[e]) for e in range(n_exp)]
                down_g = [gpu(down_4[e]) for e in range(n_exp)]

                for k, x in enumerate(xs_b):
                    x_attn = attention_forward_loaded(x, aw, l, rope_base, rms_eps, swa_window)
                    t_len = x_attn.shape[0]
                    h = rms_norm_np(x_attn, fn, rms_eps)
                    h_g = gpu(h)
                    scores = h @ routers[l].T  # [T, 4]
                    order = np.argsort(-scores, axis=1, kind="stable")[:, : args.top_k]
                    top_s = np.take_along_axis(scores, order, axis=1)
                    ex = np.exp(top_s - top_s.max(axis=1, keepdims=True))
                    gates = np.zeros_like(scores)
                    np.put_along_axis(gates, order, ex / ex.sum(axis=1, keepdims=True), axis=1)

                    fd = np.zeros((t_len, n_embd), dtype=np.float32)
                    acts_k: list[np.ndarray] = []
                    base_k: list[np.ndarray] = []
                    for e in range(n_exp):
                        ge = jt.linear(h_g, gate_g[e], None).cpu().numpy()
                        ue = jt.linear(h_g, up_g[e], None).cpu().numpy()
                        act = (ge / (1.0 + np.exp(-np.clip(ge, -30.0, 30.0)))) * ue
                        ye_base = jt.linear(gpu(act), down_g[e], None).cpu().numpy()
                        if k < n_b:
                            acts_k.append(act.astype(np.float16))
                            base_k.append(ye_base.astype(np.float16))
                        ye = ye_base + (act @ lora_A[l][e].T) @ lora_B[l][e].T
                        fd += gates[:, e : e + 1] * ye
                    if k < n_b:
                        ckpt_h[l].append(h.astype(np.float16))
                        ckpt_acts[l].append(acts_k)
                        ckpt_base_ye[l].append(base_k)
                    xs_b[k] = x_attn + rms_norm_np(fd, pf, rms_eps)
                del aw, gate_g, up_g, down_g

            # ---- LM Head Loss (CE + Teacher Top-K KL) & Exact dx_52 Gradient ----
            xs_norm_b = [rms_norm_np(x, out_norm, rms_eps) for x in xs_b]
            xn_g_b = [gpu(xn) for xn in xs_norm_b]
            logits_pre_b = [np.empty((x.shape[0], n_vocab), dtype=np.float32) for x in xs_b]
            chunk_v = 16384
            for v0 in range(0, n_vocab, chunk_v):
                v1 = min(v0 + chunk_v, n_vocab)
                wc_g = gpu(gguf.dequantize(out_raw[v0:v1], out_t.tensor_type).astype(np.float32))
                for k, xn_g in enumerate(xn_g_b):
                    logits_pre_b[k][:, v0:v1] = jt.linear(xn_g, wc_g, None).cpu().numpy() * logit_scale
                del wc_g
            del xn_g_b

            dlogits_b: list[np.ndarray] = []
            batch_ce, batch_kl = 0.0, 0.0
            for k, s_idx in enumerate(run_indices):
                t_len = xs_b[k].shape[0]
                logits_pre = logits_pre_b[k]
                if softcap > 0.0:
                    tanh_z = np.tanh(logits_pre / softcap)
                    logits = softcap * tanh_z
                else:
                    tanh_z = None
                    logits = logits_pre

                lg_shift = logits - logits.max(axis=1, keepdims=True)
                exp_lg = np.exp(lg_shift)
                probs = exp_lg / exp_lg.sum(axis=1, keepdims=True)
                log_probs = lg_shift - np.log(exp_lg.sum(axis=1, keepdims=True))

                tgt = targets[s_idx]
                labels = tgt["labels"]
                ce_loss = float(-np.mean(log_probs[np.arange(t_len), labels]))
                top_idx = tgt["top_idx"]
                t_probs = tgt["top_probs"]
                s_logp_top = np.take_along_axis(log_probs, top_idx, axis=1)
                kl_loss = float(np.mean(np.sum(t_probs * (np.log(np.maximum(t_probs, 1e-30)) - s_logp_top), axis=1)))

                if k >= n_b:
                    val_ce += ce_loss
                    val_kl += kl_loss
                    continue

                batch_ce += ce_loss
                batch_kl += kl_loss
                epoch_ce += ce_loss
                epoch_kl += kl_loss

                dlogits = np.zeros_like(probs)
                if args.ce_weight > 0.0:
                    d_ce = probs.copy()
                    d_ce[np.arange(t_len), labels] -= 1.0
                    dlogits += (args.ce_weight / float(t_len)) * d_ce
                if args.kl_weight > 0.0:
                    d_kl = probs.copy()
                    np.add.at(d_kl, (np.arange(t_len)[:, None], top_idx), -t_probs)
                    dlogits += (args.kl_weight / float(t_len)) * d_kl
                if tanh_z is not None:
                    dlogits *= (1.0 - tanh_z * tanh_z)
                dlogits *= logit_scale
                dlogits_b.append(dlogits)
            del logits_pre_b

            dx_norm_b = [np.zeros_like(xs_norm_b[k]) for k in range(n_b)]
            for v0 in range(0, n_vocab, chunk_v):
                v1 = min(v0 + chunk_v, n_vocab)
                wc_t_g = gpu(gguf.dequantize(out_raw[v0:v1], out_t.tensor_type).astype(np.float32).T.copy())
                for k in range(n_b):
                    dx_norm_b[k] += jt.linear(gpu(dlogits_b[k][:, v0:v1]), wc_t_g, None).cpu().numpy()
                del wc_t_g
            del dlogits_b

            dx_b: list[np.ndarray] = []
            out_norm_g = gpu(out_norm)
            for k in range(n_b):
                x_leaf = gpu(xs_b[k], True)
                y_out = rms_norm_jt(x_leaf, out_norm_g, rms_eps)
                (y_out * gpu(dx_norm_b[k])).sum().backward()
                dx_b.append(x_leaf.grad.cpu().numpy())
                del x_leaf, y_out
            del out_norm_g, dx_norm_b

            # ---- E2E Backward from Layer 51 down to Layer 0 (ZERO dequantization, uses cached fp16 acts/base_ye!) ----
            inv_b = 1.0 / float(n_b)
            for l in tqdm(range(n_layers - 1, -1, -1), desc=f"Ep{epoch+1} B{b_idx+1} Bwd", unit="L", leave=False):
                pf_g = gpu(ckpt_pf[l])
                acc_r = np.zeros_like(routers[l])
                acc_a = [np.zeros_like(lora_A[l][e]) for e in range(n_exp)]
                acc_b = [np.zeros_like(lora_B[l][e]) for e in range(n_exp)]

                for k in range(n_b):
                    h_g = gpu(ckpt_h[l][k].astype(np.float32))
                    r_g = gpu(routers[l], True)
                    a_gs = [gpu(lora_A[l][e], True) for e in range(n_exp)]
                    b_gs = [gpu(lora_B[l][e], True) for e in range(n_exp)]

                    scores_g = jt.linear(h_g, r_g, None)
                    scores_np = scores_g.cpu().numpy()
                    order = np.argsort(-scores_np, axis=1, kind="stable")[:, : args.top_k]
                    mask_np = np.full_like(scores_np, -1e9)
                    np.put_along_axis(mask_np, order, 0.0, axis=1)
                    gates_g = jt.softmax(scores_g + gpu(mask_np))

                    fd_g = None
                    for e in range(n_exp):
                        act_g = gpu(ckpt_acts[l][k][e].astype(np.float32))
                        ye_g = gpu(ckpt_base_ye[l][k][e].astype(np.float32)) + jt.linear(jt.linear(act_g, a_gs[e], None), b_gs[e], None)
                        oh = np.zeros((1, n_exp), dtype=np.float32)
                        oh[0, e] = 1.0
                        ge_col = jt.linear(gates_g, gpu(oh), None)
                        term = ye_g * ge_col
                        fd_g = term if fd_g is None else (fd_g + term)

                    fd_norm_g = rms_norm_jt(fd_g, pf_g, rms_eps)
                    loss_g = (fd_norm_g * gpu(dx_b[k])).sum()
                    # LLaMA-MoE / Switch Load-Balancing Aux Loss (alpha * E * sum f_e P_e) + ST-MoE Router Z-Loss
                    if args.aux_weight > 0.0:
                        full_p_g = jt.softmax(scores_g)
                        f_np = np.zeros((1, n_exp), dtype=np.float32)
                        for e_idx in range(n_exp):
                            f_np[0, e_idx] = float(np.mean(order == e_idx)) * float(n_exp) * float(args.aux_weight) / float(scores_np.shape[0])
                        loss_g = loss_g + (full_p_g * gpu(f_np)).sum()
                    if args.z_weight > 0.0:
                        # Penalize squared router score magnitude to keep softmax(top2) well-conditioned (ST-MoE Z-loss)
                        z_scale = float(args.z_weight) / float(scores_np.size)
                        loss_g = loss_g + (scores_g * scores_g).sum() * z_scale
                    loss_g.backward()

                    acc_r += r_g.grad.cpu().numpy() * inv_b
                    for e in range(n_exp):
                        acc_a[e] += a_gs[e].grad.cpu().numpy() * inv_b
                        acc_b[e] += b_gs[e].grad.cpu().numpy() * inv_b
                    del r_g, a_gs, b_gs, scores_g, gates_g, fd_g, fd_norm_g

                g_r = np.clip(acc_r, -1.0, 1.0)
                adam_step(routers[l], g_r, m_r[l], v_r[l], lr_cur * 0.3, global_step)
                for e in range(n_exp):
                    g_a = np.clip(acc_a[e], -1.0, 1.0)
                    g_b = np.clip(acc_b[e], -1.0, 1.0)
                    adam_step(lora_A[l][e], g_a, m_A[l][e], v_A[l][e], lr_cur, global_step, wd=1e-4)
                    adam_step(lora_B[l][e], g_b, m_B[l][e], v_B[l][e], lr_cur, global_step, wd=1e-4)
                del pf_g
                ckpt_h[l].clear()
                ckpt_acts[l].clear()
                ckpt_base_ye[l].clear()

            b_ce = batch_ce * inv_b
            b_kl = batch_kl * inv_b
            LOG.info("Epoch %d/%d Batch %d/%d (%d seqs) | Train CE=%.4f KL=%.4f Total=%.4f lr=%.2e",
                     epoch + 1, args.epochs, b_idx + 1, len(batches), n_b, b_ce, b_kl,
                     args.ce_weight * b_ce + args.kl_weight * b_kl, lr_cur)

        mean_ce = epoch_ce / n_train
        mean_kl = epoch_kl / n_train
        tot = args.ce_weight * mean_ce + args.kl_weight * mean_kl
        if n_val > 0:
            v_ce = val_ce / n_val
            v_kl = val_kl / n_val
            LOG.info(
                "=== Epoch %d/%d Complete | Train CE=%.4f KL=%.4f | Holdout Val CE=%.4f KL=%.4f ===",
                epoch + 1, args.epochs, mean_ce, mean_kl, v_ce, v_kl,
            )
            score_sel = v_kl if args.ce_weight == 0.0 else (args.ce_weight * v_ce + args.kl_weight * v_kl)
        else:
            v_kl = mean_kl
            LOG.info("=== Epoch %d/%d Complete | Train CE=%.4f KL=%.4f Total=%.4f ===",
                     epoch + 1, args.epochs, mean_ce, mean_kl, tot)
            score_sel = tot

        if score_sel < best_loss:
            best_loss = score_sel
            best_kl = v_kl
            best_routers = [w.copy() for w in routers]
            best_A = [w.copy() for w in lora_A]
            best_B = [w.copy() for w in lora_B]
        if (time.perf_counter() - last_ckpt_t) >= 300.0 or (epoch + 1) == args.epochs or score_sel == best_loss:
            save_ckpt(epoch + 1)
            last_ckpt_t = time.perf_counter()
        if mean_kl <= args.target_kl and v_kl <= args.target_kl:
            LOG.info("Reached target KL <= %.4f (train_kl=%.4f, val_kl=%.4f); stopping early!", args.target_kl, mean_kl, v_kl)
            break

    # Export updated MGSR0001 router and merged Q4_K MGSD0001 down-projection sidecar
    args.out_router.parent.mkdir(parents=True, exist_ok=True)
    with args.out_router.open("wb") as rf:
        rf.write(b"MGSR0001")
        rf.write(struct.pack("<III", n_layers, n_exp, n_embd))
        rf.write(np.ascontiguousarray(np.stack(best_routers, axis=0), dtype=np.float32).tobytes())

    layer_down_bytes = tensors["blk.0.ffn_down_exps.weight"].n_bytes
    args.out_down.parent.mkdir(parents=True, exist_ok=True)
    with args.out_down.open("wb") as df:
        df.write(b"MGSD0001")
        df.write(struct.pack("<IIII", n_layers, n_exp, n_embd, layer_down_bytes))
        for l in tqdm(range(n_layers), desc="Merging & Q4_K quantizing 52L", unit="layer"):
            down_4 = load_base_down_4(l)
            for e in range(n_exp):
                down_4[e] += best_B[l][e] @ best_A[l][e]
            q_bytes = quantize_q4_k_np(down_4).tobytes()
            if len(q_bytes) != layer_down_bytes:
                raise RuntimeError(f"Layer {l} Q4_K byte mismatch")
            df.write(q_bytes)
        df.flush()
        os.fsync(df.fileno())

    LOG.info("E2E 52L CPT+KD finished in %.1fs | best_loss=%.4f | router=%s | down=%s",
             time.perf_counter() - t0, best_loss, args.out_router, args.out_down)
    if args.cleanup_startup is not None and args.cleanup_startup.is_file():
        try:
            args.cleanup_startup.unlink()
            LOG.info("Removed startup auto-resume script after verified completion: %s", args.cleanup_startup)
        except OSError as exc:
            LOG.warning("Could not remove startup script %s: %s", args.cleanup_startup, exc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-dense", type=Path, required=True, help="Original unmodified Dense 30B GGUF")
    ap.add_argument("--student", type=Path, required=True, help="Baked Top-2 student GGUF")
    ap.add_argument("--corpus", type=Path, default=Path(r"C:\Strata\Dev\tmp\julietta_corpus.jsonl"))
    ap.add_argument("--teacher-cache", type=Path, default=Path(r"D:\Strata-Distill\teacher_dense_logits_v2.npz"))
    ap.add_argument("--out-router", type=Path, default=Path(r"D:\Strata-Distill\Julietta-E2E-CPT-Router-52L.mgsr"))
    ap.add_argument("--out-down", type=Path, default=Path(r"D:\Strata-Distill\Julietta-E2E-CPT-Down-52L.mgsd"))
    ap.add_argument("--init-down-from-dense", action="store_true", help="Initialize base ffn_down_exps from clean Dense 30B instead of student GGUF")
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--val-seqs", type=int, default=4, help="Holdout validation sequences for unseen KL tracking")
    ap.add_argument("--batch-size", type=int, default=8, help="Sequences per batched layer dequantization step")
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--target-kl", type=float, default=0.01, help="Early-stop when both train & val KL <= target")
    ap.add_argument("--ckpt-dir", type=Path, default=Path(r"C:\Strata\Dev\tmp\e2e_cpt_ckpts"))
    ap.add_argument("--resume", action="store_true", help="Resume from latest rolling checkpoint in --ckpt-dir")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.01, help="LLaMA-MoE load-balancing aux loss weight")
    ap.add_argument("--z-weight", type=float, default=0.001, help="ST-MoE router z-loss weight")
    ap.add_argument("--top-k-logits", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cleanup-startup", type=Path, default=None)
    args = ap.parse_args()
    run_e2e_cpt(args)


if __name__ == "__main__":
    main()
