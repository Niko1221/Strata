"""Full 52-layer Top-2 down-projection KL + MSE distillation for Muse-Glimmer 1.5 30B using Julietta 0.2.0 on CUDA.

Takes the MoE-4 Q4_K GGUF and the trained 52-layer MGSR0001 sparse router, propagates calibration
hidden states through all 52 layers, distills each layer's ffn_down_exps.weight on GPU so that
Top-2 routed FFN outputs match the 4/4 teacher under MSE + channel KL loss, re-quantizes each
distilled layer to Q4_K, and patches it into a new GGUF copy (never modifying the source model).
Supports automatic per-layer checkpoint/resume for reboot resilience.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import struct
import time
from pathlib import Path

import gguf
import julietta as jt
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("muse_julietta_distill_top2_52")


def gpu(x: np.ndarray, grad: bool = False):
    return jt.from_numpy(np.ascontiguousarray(x, dtype=np.float32), "cuda", grad)


def dequant_tensor(tensor) -> np.ndarray:
    arr = tensor.data
    if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
        return np.asarray(arr, dtype=np.float32)
    return gguf.dequantize(arr, tensor.tensor_type).astype(np.float32, copy=False)


def rms_norm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)
    y = x * inv
    return y * w if w is not None else y


def silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def quantize_q4_k_np(w: np.ndarray) -> np.ndarray:
    """Cleanroom vectorized FP32 -> Q4_K (144 bytes per 256 elements) block quantizer."""
    flat = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 256)
    nb = flat.shape[0]
    sb = flat.reshape(nb, 8, 32)

    sb_min = sb.min(axis=2)  # (nb, 8)
    sb_max = sb.max(axis=2)  # (nb, 8)
    mins = np.maximum(-sb_min, 0.0)  # positive offset for Q4_K formula: val = d*sc*q - dmin*m
    spans = np.maximum(sb_max + mins, 0.0)
    scales = spans / 15.0  # (nb, 8)

    max_sc = scales.max(axis=1)  # (nb,)
    max_m = mins.max(axis=1)  # (nb,)
    d = (max_sc / 63.0).astype(np.float16)
    dmin = (max_m / 63.0).astype(np.float16)
    d_f32 = d.astype(np.float32)[:, None]
    dmin_f32 = dmin.astype(np.float32)[:, None]

    sc_q = np.where(d_f32 > 0.0, np.clip(np.rint(scales / np.maximum(d_f32, 1e-30)), 0, 63), 0).astype(np.uint8)
    m_q = np.where(dmin_f32 > 0.0, np.clip(np.rint(mins / np.maximum(dmin_f32, 1e-30)), 0, 63), 0).astype(np.uint8)

    eff_sc = (d_f32 * sc_q.astype(np.float32))[:, :, None]  # (nb, 8, 1)
    eff_m = (dmin_f32 * m_q.astype(np.float32))[:, :, None]
    q = np.where(eff_sc > 0.0, np.clip(np.rint((sb + eff_m) / np.maximum(eff_sc, 1e-30)), 0, 15), 0).astype(np.uint8)

    # Pack 12-byte 6-bit scales/mins header (standard GGUF Q4_K layout)
    packed_sc = np.zeros((nb, 12), dtype=np.uint8)
    packed_sc[:, 0:4] = (sc_q[:, 0:4] & 0x3F) | ((sc_q[:, 4:8] >> 4) << 6)
    packed_sc[:, 4:8] = (m_q[:, 0:4] & 0x3F) | ((m_q[:, 4:8] >> 4) << 6)
    packed_sc[:, 8:12] = (sc_q[:, 4:8] & 0x0F) | ((m_q[:, 4:8] & 0x0F) << 4)

    # Pack 128-byte 4-bit nibbles: 4 pairs of 32-elem sub-blocks (low nibble = even sub-block, high = odd)
    q_pairs = q.reshape(nb, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << 4)).reshape(nb, 128)

    out = np.empty((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(nb, 2)
    out[:, 4:16] = packed_sc
    out[:, 16:144] = qs
    return out.reshape(-1)


def self_test_q4k() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 5120)).astype(np.float32) * 0.05
    q = quantize_q4_k_np(x)
    y = gguf.dequantize(q.reshape(16, -1), gguf.GGMLQuantizationType.Q4_K).astype(np.float32)
    cos = float(np.dot(x.ravel(), y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y)))
    rel = float(np.linalg.norm(x - y) / np.linalg.norm(x))
    LOG.info("Q4_K self-test: cosine=%.6f rel_l2=%.6f bytes=%d", cos, rel, q.size)
    if cos < 0.990:
        raise RuntimeError(f"Q4_K quantizer self-test failed: cos={cos}")


def route_top_k(h: np.ndarray, router: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    scores = (h @ router.T).astype(np.float32)
    mix = (255.0 / 256.0) * np.eye(4, dtype=np.float32) + np.ones((4, 4), dtype=np.float32) / 1024.0
    scores = scores @ mix
    order = np.argsort(-scores, axis=1, kind="stable")
    weights = np.zeros_like(scores)
    keep = order[:, :top_k]
    top_s = np.take_along_axis(scores, keep, axis=1)
    ex = np.exp(top_s - top_s.max(axis=1, keepdims=True))
    norm_w = ex / ex.sum(axis=1, keepdims=True)
    np.put_along_axis(weights, keep, norm_w, axis=1)
    return weights, order


def load_calibration_tokens(
    reader: gguf.GGUFReader,
    corpus_path: Path | None,
    n_samples: int,
    n_vocab: int,
    seed: int,
) -> np.ndarray:
    """Sample diverse calibration token IDs from a real corpus (when provided) or vocab fallback."""
    rng = np.random.default_rng(seed)
    if corpus_path and corpus_path.exists():
        import sys as _sys
        tools_dir = str(Path(__file__).resolve().parents[1])
        if tools_dir not in _sys.path:
            _sys.path.insert(0, tools_dir)
        import strata_tokenizer as ST

        toks_f = reader.fields["tokenizer.ggml.tokens"]
        tokens = [bytes(toks_f.parts[i]).decode("utf-8", "replace") for i in toks_f.data]
        merges_f = reader.fields.get("tokenizer.ggml.merges")
        merges = [bytes(merges_f.parts[i]).decode("utf-8", "replace") for i in merges_f.data] if merges_f else []
        types_f = reader.fields.get("tokenizer.ggml.token_type")
        types = [int(types_f.parts[i][0]) for i in types_f.data] if types_f else [1] * len(tokens)
        tok = ST.Tokenizer(tokens, merges, types)

        pool: list[int] = []
        with corpus_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if len(pool) >= n_samples * 16:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("prompt") or obj.get("content") or ""
                except Exception:
                    text = line
                if not text:
                    continue
                ids = [t for t in tok.encode(text[:2048]) if 0 <= t < n_vocab]
                pool.extend(ids)
        if len(pool) >= n_samples:
            chosen = rng.choice(np.asarray(pool, dtype=np.int64), size=n_samples, replace=False)
            LOG.info("Sampled %d real-corpus calibration tokens from %s (pool=%d)", n_samples, corpus_path, len(pool))
            return chosen
    LOG.info("Sampling %d fallback vocab calibration tokens", n_samples)
    return np.sort(rng.choice(min(n_vocab, 150000), size=n_samples, replace=False))


def distill_layer_down(
    acts_4: np.ndarray,
    down_4: np.ndarray,
    gates: np.ndarray,
    y_teacher: np.ndarray,
    steps: int,
    lr: float,
    kl_weight: float,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float, float, float]:
    """Distill [4, N, FF] down-projection on GPU under Top-K masked activations.

    Stage 1: Exact dual ridge-regularized least squares anchored at W_init, with lambda selected
    strictly on a 20% holdout validation split so unseen-token error never worsens.
    Stage 2: Julietta 0.2.0 CUDA cosine-LR proximal KL+MSE refinement with best-validation guard.
    """
    n_tok, n_exp, ff = acts_4.shape
    n_embd = down_4.shape[1]
    masked = (acts_4 * gates[:, :, None]).reshape(n_tok, n_exp * ff)
    w_init = np.transpose(down_4, (1, 0, 2)).reshape(n_embd, n_exp * ff)

    # Deterministic 80/20 train/val split to prevent overfitting 136M down-proj weights
    perm = rng.permutation(n_tok)
    n_val = max(32, n_tok // 5)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    m_tr, y_tr = masked[tr_idx], y_teacher[tr_idx]
    m_val, y_val = masked[val_idx], y_teacher[val_idx]

    y_tr_norm = float(np.linalg.norm(y_tr) + 1e-8)
    y_val_norm = float(np.linalg.norm(y_val) + 1e-8)

    pred0_tr = jt.linear(gpu(m_tr), gpu(w_init), None).cpu().numpy()
    pred0_val = jt.linear(gpu(m_val), gpu(w_init), None).cpu().numpy()
    rel_tr_before = float(np.linalg.norm(pred0_tr - y_tr) / y_tr_norm)
    rel_val_before = float(np.linalg.norm(pred0_val - y_val) / y_val_norm)

    # Stage 1: Dual ridge closed-form solution: dW^T = M_tr^T (M_tr M_tr^T + lam I)^{-1} (Y_tr - M_tr W_init^T)
    res_tr = (y_tr - pred0_tr).astype(np.float64)
    gram_tr = jt.linear(gpu(m_tr), gpu(m_tr), None).cpu().numpy().astype(np.float64)
    gram_val_tr = jt.linear(gpu(m_val), gpu(m_tr), None).cpu().numpy().astype(np.float64)
    diag_scale = max(float(np.mean(np.diag(gram_tr))), 1e-6)
    eye = np.eye(m_tr.shape[0], dtype=np.float64)

    best_val_rel = rel_val_before
    best_alpha: np.ndarray | None = None
    for lam_mult in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        lam = lam_mult * diag_scale
        try:
            alpha = np.linalg.solve(gram_tr + lam * eye, res_tr)
        except np.linalg.LinAlgError:
            continue
        val_pred = pred0_val + (gram_val_tr @ alpha).astype(np.float32)
        val_rel = float(np.linalg.norm(val_pred - y_val) / y_val_norm)
        if val_rel < best_val_rel:
            best_val_rel = val_rel
            best_alpha = alpha

    if best_alpha is not None:
        # Compute dW = (M_tr^T @ alpha)^T = alpha^T @ M_tr on GPU
        dw = jt.linear(gpu(best_alpha.T.astype(np.float32)), gpu(m_tr.T.copy()), None).cpu().numpy()
        w_best = (w_init + dw).astype(np.float32, copy=False)
    else:
        w_best = w_init.copy()

    # Stage 2: Gentle Julietta CUDA cosine-LR proximal KL+MSE refinement with strict val guard
    if steps > 0 and lr > 0.0:
        w = gpu(w_best, True)
        w_anchor = gpu(w_best, False)
        opt = jt.AdamW([w], lr=lr, weight_decay=0.0)
        y_scale = float(np.mean(y_tr * y_tr) + 1e-8)
        n_tr = m_tr.shape[0]
        bs = min(batch_size, n_tr)
        eval_every = max(4, steps // 4)
        for step in range(steps):
            # Cosine decay from lr down to 0.05 * lr
            frac = 0.5 * (1.0 + np.cos(np.pi * step / max(steps, 1)))
            opt.lr = float(lr * (0.05 + 0.95 * frac))
            idx = rng.choice(n_tr, bs, replace=False)
            opt.zero_grad()
            pred = jt.linear(gpu(m_tr[idx]), w, None)
            target = gpu(y_tr[idx])
            diff = pred - target
            loss = (diff * diff).mean() / y_scale
            if kl_weight > 0.0:
                inv_np = np.broadcast_to(
                    0.25 / np.maximum(np.sqrt(np.mean(y_tr[idx] ** 2, axis=1, keepdims=True)), 1e-8),
                    y_tr[idx].shape,
                ).copy()
                inv = gpu(inv_np)
                teacher_p = jt.softmax(target * inv)
                student_p = jt.softmax(pred * inv)
                # Normalized per-channel KL (stable across all layers)
                kl = (teacher_p * (jt.log(teacher_p + 1e-30) - jt.log(student_p + 1e-30))).mean() * 64.0
                loss = loss + kl * kl_weight
            # Proximal anchor prevents drift in directions orthogonal to calibration batch
            delta_w = w - w_anchor
            loss = loss + (delta_w * delta_w).mean() * 0.5
            loss.backward()
            opt.step()
            del loss, diff, delta_w
            if (step + 1) % eval_every == 0 or step == steps - 1:
                w_cand = w.cpu().numpy()
                val_p = jt.linear(gpu(m_val), gpu(w_cand), None).cpu().numpy()
                val_rel = float(np.linalg.norm(val_p - y_val) / y_val_norm)
                if np.isfinite(val_rel) and val_rel < best_val_rel:
                    best_val_rel = val_rel
                    w_best = w_cand.copy()
        del w, w_anchor, opt

    pred1_tr = jt.linear(gpu(m_tr), gpu(w_best), None).cpu().numpy()
    rel_tr_after = float(np.linalg.norm(pred1_tr - y_tr) / y_tr_norm)
    down_out = np.transpose(w_best.reshape(n_embd, n_exp, ff), (1, 0, 2))
    return down_out, rel_tr_before, rel_tr_after, rel_val_before, best_val_rel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Only run Q4_K quantizer self-test")
    ap.add_argument("--model", type=Path, help="Source Muse-Glimmer MoE-4 Q4_K GGUF")
    ap.add_argument("--router", type=Path, help="Trained 52L MGSR0001 router path")
    ap.add_argument("--out", type=Path, help="Output MGSD0001 52-layer distilled Q4_K down-projection sidecar (~3.82 GB)")
    ap.add_argument("--top-k", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--corpus", type=Path, default=None, help="Optional JSONL corpus for real-token calibration")
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=16, help="Julietta CUDA proximal KL+MSE refinement steps per layer")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-weight", type=float, default=0.25)
    ap.add_argument("--start-layer", type=int, default=0, help="First layer index to distill (inclusive)")
    ap.add_argument("--end-layer", type=int, default=52, help="Last layer index to distill (exclusive)")
    ap.add_argument("--state-suffix", type=str, default=".distill_state.json", help="Checkpoint state filename suffix")
    ap.add_argument("--force", action="store_true", help="Re-distill layers in [start_layer, end_layer) even if already recorded")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    self_test_q4k()
    if args.self_test:
        return
    if not (args.model and args.router and args.out):
        ap.error("--model, --router, and --out are required")

    t0 = time.perf_counter()
    LOG.info("Julietta %s on %s", jt.__version__, jt.cuda_device_name(0))

    # Load MGSR0001 52-layer router
    with args.router.open("rb") as f:
        magic = f.read(8)
        if magic != b"MGSR0001":
            raise ValueError("Invalid MGSR0001 magic")
        n_layers, n_exp, n_embd = struct.unpack("<III", f.read(12))
        routers = np.frombuffer(f.read(), dtype=np.float32).reshape(n_layers, n_exp, n_embd).copy()
    LOG.info("Loaded router %s: layers=%d experts=%d hidden=%d", args.router, n_layers, n_exp, n_embd)

    reader = gguf.GGUFReader(str(args.model), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    layer_down_bytes = tensors["blk.0.ffn_down_exps.weight"].n_bytes
    header_bytes = 24  # magic(8) + n_layers(4) + n_exp(4) + n_embd(4) + layer_bytes(4)
    total_sidecar_bytes = header_bytes + n_layers * layer_down_bytes

    state_path = args.out.with_suffix(args.state_suffix)
    done_layers: dict[str, dict[str, float]] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.out.exists() or args.out.stat().st_size != total_sidecar_bytes:
        LOG.info("Initializing MGSD0001 sidecar %s (%.2f GiB)...", args.out, total_sidecar_bytes / (1024**3))
        with args.out.open("wb") as f:
            f.write(b"MGSD0001")
            f.write(struct.pack("<IIII", n_layers, n_exp, n_embd, layer_down_bytes))
            f.seek(total_sidecar_bytes - 1)
            f.write(b"\x00")
    if state_path.exists():
        done_layers = json.loads(state_path.read_text(encoding="utf-8")).get("layers", {})
        LOG.info("Resuming distillation [%d..%d): %d layers already completed",
                 args.start_layer, args.end_layer, len(done_layers))

    emb_t = tensors["token_embd.weight"]
    n_vocab = int(emb_t.shape[1])
    rng = np.random.default_rng(args.seed)
    tok_ids = load_calibration_tokens(reader, args.corpus, args.samples, n_vocab, args.seed)
    row_bytes = (n_embd // 256) * 144
    raw_2d = np.asarray(emb_t.data, dtype=np.uint8).reshape(n_vocab, row_bytes)
    x = gguf.dequantize(raw_2d[tok_ids], emb_t.tensor_type).astype(np.float32)
    x = rms_norm(x, None, 1e-5)

    with args.out.open("r+b") as out_f:
        for l in tqdm(range(min(args.end_layer, n_layers)), desc=f"Distilling [{args.start_layer}..{args.end_layer}) Top-{args.top_k}", unit="layer"):
            pfx = f"blk.{l}."
            an = dequant_tensor(tensors[pfx + "attn_norm.weight"])
            wv = dequant_tensor(tensors[pfx + "attn_v.weight"]).reshape(256, n_embd)
            wz = dequant_tensor(tensors[pfx + "attn_gate.weight"]).reshape(4096, n_embd)
            wo = dequant_tensor(tensors[pfx + "attn_output.weight"]).reshape(n_embd, 4096)
            pa = dequant_tensor(tensors[pfx + "post_attention_norm.weight"])
            fn = dequant_tensor(tensors[pfx + "ffn_norm.weight"])
            pf = dequant_tensor(tensors[pfx + "post_ffw_norm.weight"])

            ha = rms_norm(x, an, 1e-5)
            ha_g = gpu(ha)
            v = jt.linear(ha_g, gpu(wv), None).cpu().numpy().reshape(args.samples, 2, 128)
            z = jt.linear(ha_g, gpu(wz), None).cpu().numpy()
            o = np.repeat(v, 16, axis=1).reshape(args.samples, 4096) / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            aout = jt.linear(gpu(o), gpu(wo), None).cpu().numpy()
            x = x + rms_norm(aout, pa, 1e-8)

            h_ffn = rms_norm(x, fn, 1e-5)
            h_g = gpu(h_ffn)

            gate_w = dequant_tensor(tensors[pfx + "ffn_gate_exps.weight"])
            up_w = dequant_tensor(tensors[pfx + "ffn_up_exps.weight"])
            down_t = tensors[pfx + "ffn_down_exps.weight"]
            down_w = dequant_tensor(down_t)
            ff = gate_w.shape[0] // n_exp if gate_w.ndim == 2 else gate_w.shape[1]
            gate_4 = gate_w.reshape(n_exp, ff, n_embd)
            up_4 = up_w.reshape(n_exp, ff, n_embd)
            down_4 = down_w.reshape(n_exp, n_embd, ff)

            acts_4 = np.empty((args.samples, n_exp, ff), dtype=np.float32)
            y_teacher = np.zeros((args.samples, n_embd), dtype=np.float32)
            for e in range(n_exp):
                ge = jt.linear(h_g, gpu(gate_4[e]), None).cpu().numpy()
                ue = jt.linear(h_g, gpu(up_4[e]), None).cpu().numpy()
                act = silu_np(ge) * ue
                acts_4[:, e, :] = act
                ye = jt.linear(gpu(act), gpu(down_4[e]), None).cpu().numpy()
                y_teacher += 0.25 * ye

            if l >= args.start_layer and (args.force or str(l) not in done_layers):
                gates, _ = route_top_k(h_ffn, routers[l], args.top_k)
                down_distilled, rel_b, rel_a, val_b, val_a = distill_layer_down(
                    acts_4, down_4, gates, y_teacher,
                    steps=args.steps, lr=args.lr, kl_weight=args.kl_weight,
                    batch_size=256, rng=rng,
                )
                q_bytes = quantize_q4_k_np(down_distilled).tobytes()
                if len(q_bytes) != layer_down_bytes:
                    raise RuntimeError(f"Layer {l} Q4_K byte mismatch: {len(q_bytes)} != {layer_down_bytes}")
                out_f.seek(header_bytes + l * layer_down_bytes)
                out_f.write(q_bytes)
                out_f.flush()
                done_layers[str(l)] = {
                    "rel_l2_before": round(rel_b, 5),
                    "rel_l2_after": round(rel_a, 5),
                    "val_rel_l2_before": round(val_b, 5),
                    "val_rel_l2_after": round(val_a, 5),
                }
                tmp_state = state_path.with_suffix(state_path.suffix + ".tmp")
                with tmp_state.open("w", encoding="utf-8") as sf:
                    sf.write(json.dumps({"top_k": args.top_k, "layers": done_layers}, indent=2))
                    sf.flush()
                    os.fsync(sf.fileno())
                os.replace(tmp_state, state_path)
                if l in (0, 12, 25, 26, 38, 51) or l % 10 == 0:
                    LOG.info("Layer %2d | Top-%d train rel_L2: %.4f -> %.4f | val rel_L2: %.4f -> %.4f",
                             l, args.top_k, rel_b, rel_a, val_b, val_a)

            # Propagate teacher residual so every layer distills against exact pre-FFN distribution
            x = x + rms_norm(y_teacher, pf, 1e-8)

    elapsed = time.perf_counter() - t0
    if done_layers:
        mean_b = float(np.mean([v["rel_l2_before"] for v in done_layers.values()]))
        mean_a = float(np.mean([v["rel_l2_after"] for v in done_layers.values()]))
        mean_vb = float(np.mean([v.get("val_rel_l2_before", v["rel_l2_before"]) for v in done_layers.values()]))
        mean_va = float(np.mean([v.get("val_rel_l2_after", v["rel_l2_after"]) for v in done_layers.values()]))
        LOG.info(
            "Completed [%d..%d) Top-%d distillation in %.1fs | train rel_L2: %.4f -> %.4f | val rel_L2: %.4f -> %.4f | %s",
            args.start_layer, args.end_layer, args.top_k, elapsed, mean_b, mean_a, mean_vb, mean_va, args.out,
        )


if __name__ == "__main__":
    main()
