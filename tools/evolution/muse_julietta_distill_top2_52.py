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
) -> tuple[np.ndarray, float, float]:
    """Distill [4, N, FF] down-projection on GPU under Top-2 masked activations with MSE + channel KL."""
    n_tok, n_exp, ff = acts_4.shape
    n_embd = down_4.shape[1]
    # Flatten masked expert activations into [n_tok, 4*ff] and down into [n_embd, 4*ff]
    masked = (acts_4 * gates[:, :, None]).reshape(n_tok, n_exp * ff)
    w_init = np.transpose(down_4, (1, 0, 2)).reshape(n_embd, n_exp * ff)

    # Measure pre-distillation relative L2 error
    pred0 = jt.linear(gpu(masked), gpu(w_init), None).cpu().numpy()
    rel_before = float(np.linalg.norm(pred0 - y_teacher) / (np.linalg.norm(y_teacher) + 1e-8))

    w = gpu(w_init, True)
    opt = jt.AdamW([w], lr=lr, weight_decay=0.0)
    y_scale = float(np.mean(y_teacher * y_teacher) + 1e-8)

    for _ in range(steps):
        idx = rng.choice(n_tok, min(batch_size, n_tok), replace=False)
        opt.zero_grad()
        pred = jt.linear(gpu(masked[idx]), w, None)
        target = gpu(y_teacher[idx])
        diff = pred - target
        loss = (diff * diff).mean() / y_scale
        if kl_weight > 0.0:
            inv_np = np.broadcast_to(
                0.25 / np.maximum(np.sqrt(np.mean(y_teacher[idx] ** 2, axis=1, keepdims=True)), 1e-8),
                y_teacher[idx].shape,
            ).copy()
            inv = gpu(inv_np)
            teacher_p = jt.softmax(target * inv)
            student_p = jt.softmax(pred * inv)
            kl = (teacher_p * (jt.log(teacher_p + 1e-30) - jt.log(student_p + 1e-30))).mean() * n_embd
            loss = loss + kl * kl_weight
        loss.backward()
        opt.step()
        del loss, diff

    w_out = w.cpu().numpy().copy()
    pred1 = jt.linear(gpu(masked), gpu(w_out), None).cpu().numpy()
    rel_after = float(np.linalg.norm(pred1 - y_teacher) / (np.linalg.norm(y_teacher) + 1e-8))
    del w, opt
    # Reshape back to expert-major [4, n_embd, ff]
    down_out = np.transpose(w_out.reshape(n_embd, n_exp, ff), (1, 0, 2))
    return down_out, rel_before, rel_after


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Only run Q4_K quantizer self-test")
    ap.add_argument("--model", type=Path, help="Source Muse-Glimmer MoE-4 Q4_K GGUF")
    ap.add_argument("--router", type=Path, help="Trained 52L MGSR0001 router path")
    ap.add_argument("--out", type=Path, help="Output MGSD0001 52-layer distilled Q4_K down-projection sidecar (~3.82 GB)")
    ap.add_argument("--top-k", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--samples", type=int, default=384)
    ap.add_argument("--steps", type=int, default=48, help="Julietta AdamW steps per layer")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-weight", type=float, default=16.0)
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

    state_path = args.out.with_suffix(".distill_state.json")
    done_layers: dict[str, dict[str, float]] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.out.exists() or args.out.stat().st_size != total_sidecar_bytes:
        LOG.info("Initializing MGSD0001 sidecar %s (%.2f GiB)...", args.out, total_sidecar_bytes / (1024**3))
        with args.out.open("wb") as f:
            f.write(b"MGSD0001")
            f.write(struct.pack("<IIII", n_layers, n_exp, n_embd, layer_down_bytes))
            f.seek(total_sidecar_bytes - 1)
            f.write(b"\x00")
    elif state_path.exists():
        done_layers = json.loads(state_path.read_text(encoding="utf-8")).get("layers", {})
        LOG.info("Resuming distillation: %d/%d layers already completed", len(done_layers), n_layers)

    emb_t = tensors["token_embd.weight"]
    n_vocab = int(emb_t.shape[1])
    rng = np.random.default_rng(args.seed)
    tok_ids = np.sort(rng.choice(min(n_vocab, 150000), size=args.samples, replace=False))
    row_bytes = (n_embd // 256) * 144
    raw_2d = np.asarray(emb_t.data, dtype=np.uint8).reshape(n_vocab, row_bytes)
    x = gguf.dequantize(raw_2d[tok_ids], emb_t.tensor_type).astype(np.float32)
    x = rms_norm(x, None, 1e-5)

    with args.out.open("r+b") as out_f:
        for l in tqdm(range(n_layers), desc=f"Distilling 52L Top-{args.top_k} Down-Proj (KL+MSE)", unit="layer"):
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

            if str(l) not in done_layers:
                gates, _ = route_top_k(h_ffn, routers[l], args.top_k)
                down_distilled, rel_b, rel_a = distill_layer_down(
                    acts_4, down_4, gates, y_teacher,
                    steps=args.steps, lr=args.lr, kl_weight=args.kl_weight,
                    batch_size=192, rng=rng,
                )
                q_bytes = quantize_q4_k_np(down_distilled).tobytes()
                if len(q_bytes) != layer_down_bytes:
                    raise RuntimeError(f"Layer {l} Q4_K byte mismatch: {len(q_bytes)} != {layer_down_bytes}")
                out_f.seek(header_bytes + l * layer_down_bytes)
                out_f.write(q_bytes)
                out_f.flush()
                done_layers[str(l)] = {"rel_l2_before": round(rel_b, 5), "rel_l2_after": round(rel_a, 5)}
                state_path.write_text(json.dumps({"top_k": args.top_k, "layers": done_layers}, indent=2), encoding="utf-8")
                if l in (0, 12, 25, 38, 51):
                    LOG.info("Layer %2d | Top-%d rel_L2: %.4f -> %.4f", l, args.top_k, rel_b, rel_a)

            # Propagate teacher residual so every layer distills against exact pre-FFN distribution
            x = x + rms_norm(y_teacher, pf, 1e-8)

    elapsed = time.perf_counter() - t0
    mean_b = float(np.mean([v["rel_l2_before"] for v in done_layers.values()]))
    mean_a = float(np.mean([v["rel_l2_after"] for v in done_layers.values()]))
    LOG.info(
        "Completed 52L Top-%d KL+MSE distillation in %.1fs | mean rel_L2: %.4f -> %.4f | %s",
        args.top_k, elapsed, mean_b, mean_a, args.out,
    )


if __name__ == "__main__":
    main()
