"""Train a 52-layer 4-way sparse MoE router for Muse-Glimmer 1.5 30B using Julietta 0.2.0 on CUDA.

Reads the local MoE-4 Q4_K GGUF layer-by-layer, propagates real token embeddings through each layer
to obtain pre-FFN hidden states h_l, measures each expert's true L2 output energy on GPU, and trains
a 4x6656 linear router W_l per layer with Julietta AdamW. Exports compact MGSR0001 sidecar (5.54 MB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import struct
import time
from pathlib import Path

import gguf
import julietta as jt
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("muse_julietta_sparse_router_52")

MAGIC = b"MGSR0001"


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


def train_layer_router(
    h_train: np.ndarray,
    h_val: np.ndarray,
    log_energy_train: np.ndarray,
    log_energy_val: np.ndarray,
    steps: int,
    lr: float,
) -> tuple[np.ndarray, dict[str, float]]:
    scale = float(np.sqrt(np.mean(h_train * h_train)) + 1e-8)
    x_tr = gpu(h_train / scale)
    y_tr = gpu(log_energy_train)
    router = gpu(np.zeros((4, h_train.shape[1]), dtype=np.float32), True)
    opt = jt.AdamW([router], lr=lr, weight_decay=1e-4)

    for _ in range(steps):
        opt.zero_grad()
        pred = jt.linear(x_tr, router, None)
        diff = pred - y_tr
        loss = (diff * diff).mean()
        loss.backward()
        opt.step()

    w_np = (router.cpu().numpy().copy() / scale).astype(np.float32)
    # Evaluate Top-2 and Top-1 recall on held-out validation tokens
    val_scores = h_val @ w_np.T
    true_order = np.argsort(-log_energy_val, axis=1)
    pred_order = np.argsort(-val_scores, axis=1)
    top1_acc = float(np.mean(true_order[:, 0] == pred_order[:, 0]))
    top2_hits = [
        len(set(true_order[i, :2].tolist()) & set(pred_order[i, :2].tolist())) / 2.0
        for i in range(len(h_val))
    ]
    top2_recall = float(np.mean(top2_hits))
    usage_top2 = np.bincount(pred_order[:, :2].ravel(), minlength=4).tolist()
    return w_np, {
        "top1_acc": round(top1_acc, 4),
        "top2_recall": round(top2_recall, 4),
        "usage_top2": usage_top2,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="Muse-Glimmer MoE-4 Q4_K GGUF path")
    ap.add_argument("--out", type=Path, required=True, help="Output MGSR0001 binary path")
    ap.add_argument("--samples", type=int, default=512, help="Number of calibration token embeddings")
    ap.add_argument("--steps", type=int, default=120, help="Julietta AdamW steps per layer")
    ap.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    LOG.info("Julietta %s on %s", jt.__version__, jt.cuda_device_name(0))
    LOG.info("Opening GGUF: %s", args.model)
    reader = gguf.GGUFReader(str(args.model), mode="r")
    tensors = {t.name: t for t in reader.tensors}

    emb_t = tensors["token_embd.weight"]
    n_vocab, n_embd = int(emb_t.shape[1]), int(emb_t.shape[0])
    # GGUF stores shape in reverse order: [n_embd, n_vocab]
    LOG.info("Embedding shape: vocab=%d, hidden=%d", n_vocab, n_embd)

    rng = np.random.default_rng(args.seed)
    n_total = args.samples
    n_train = int(n_total * 0.8)
    # Sample diverse vocabulary tokens (common + mid-frequency + Japanese/code range)
    tok_ids = np.sort(rng.choice(min(n_vocab, 150000), size=n_total, replace=False))

    # Dequantize only the sampled embedding rows
    raw_emb = emb_t.data
    row_bytes = (n_embd // 256) * 144
    raw_2d = np.asarray(raw_emb, dtype=np.uint8).reshape(n_vocab, row_bytes)
    x = gguf.dequantize(raw_2d[tok_ids], emb_t.tensor_type).astype(np.float32)
    x = rms_norm(x, None, 1e-5)

    n_layers = 52
    n_exp = 4
    routers = np.zeros((n_layers, n_exp, n_embd), dtype=np.float32)
    layer_stats: list[dict[str, object]] = []

    for l in tqdm(range(n_layers), desc="Training 52L Julietta Sparse Routers", unit="layer"):
        pfx = f"blk.{l}."
        an = dequant_tensor(tensors[pfx + "attn_norm.weight"])
        wv = dequant_tensor(tensors[pfx + "attn_v.weight"]).reshape(256, n_embd)
        wz = dequant_tensor(tensors[pfx + "attn_gate.weight"]).reshape(4096, n_embd)
        wo = dequant_tensor(tensors[pfx + "attn_output.weight"]).reshape(n_embd, 4096)
        pa = dequant_tensor(tensors[pfx + "post_attention_norm.weight"])
        fn = dequant_tensor(tensors[pfx + "ffn_norm.weight"])
        pf = dequant_tensor(tensors[pfx + "post_ffw_norm.weight"])

        # Single-position attention residual update (independent token states)
        ha = rms_norm(x, an, 1e-5)
        ha_g = gpu(ha)
        v = jt.linear(ha_g, gpu(wv), None).cpu().numpy().reshape(n_total, 2, 128)
        z = jt.linear(ha_g, gpu(wz), None).cpu().numpy()
        o = np.repeat(v, 16, axis=1).reshape(n_total, 4096) / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        aout = jt.linear(gpu(o), gpu(wo), None).cpu().numpy()
        x = x + rms_norm(aout, pa, 1e-8)

        h_ffn = rms_norm(x, fn, 1e-5)
        h_g = gpu(h_ffn)

        # Evaluate true L2 output energy of all 4 experts on GPU
        gate_w = dequant_tensor(tensors[pfx + "ffn_gate_exps.weight"])
        up_w = dequant_tensor(tensors[pfx + "ffn_up_exps.weight"])
        down_w = dequant_tensor(tensors[pfx + "ffn_down_exps.weight"])
        ff = gate_w.shape[0] // n_exp if gate_w.ndim == 2 else gate_w.shape[1]
        gate_4 = gate_w.reshape(n_exp, ff, n_embd)
        up_4 = up_w.reshape(n_exp, ff, n_embd)
        down_4 = down_w.reshape(n_exp, n_embd, ff)

        energies = np.zeros((n_total, n_exp), dtype=np.float32)
        ffn_sum = np.zeros((n_total, n_embd), dtype=np.float32)
        for e in range(n_exp):
            ge = jt.linear(h_g, gpu(gate_4[e]), None).cpu().numpy()
            ue = jt.linear(h_g, gpu(up_4[e]), None).cpu().numpy()
            act = silu_np(ge) * ue
            ye = jt.linear(gpu(act), gpu(down_4[e]), None).cpu().numpy()
            energies[:, e] = np.linalg.norm(ye, axis=1)
            ffn_sum += 0.25 * ye

        log_e = np.log(np.maximum(energies, 1e-8))
        log_e -= log_e.mean(axis=1, keepdims=True)

        w_r, st = train_layer_router(
            h_ffn[:n_train], h_ffn[n_train:], log_e[:n_train], log_e[n_train:], args.steps, args.lr
        )
        routers[l] = w_r
        layer_stats.append({"layer": l, **st})

        # Propagate residual to next layer
        x = x + rms_norm(ffn_sum, pf, 1e-8)
        if l in (0, 12, 25, 38, 51):
            LOG.info("Layer %2d | top1=%.3f top2_recall=%.3f usage=%s",
                     l, st["top1_acc"], st["top2_recall"], st["usage_top2"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", n_layers, n_exp, n_embd))
        f.write(routers.tobytes())

    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    mean_top1 = float(np.mean([s["top1_acc"] for s in layer_stats]))
    mean_top2 = float(np.mean([s["top2_recall"] for s in layer_stats]))
    elapsed = time.perf_counter() - t0
    summary = {
        "out": str(args.out),
        "bytes": args.out.stat().st_size,
        "sha256": digest,
        "layers": n_layers,
        "mean_top1_acc": round(mean_top1, 4),
        "mean_top2_recall": round(mean_top2, 4),
        "elapsed_sec": round(elapsed, 2),
        "per_layer": layer_stats,
    }
    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info(
        "Done in %.1fs | mean_top1=%.4f mean_top2_recall=%.4f | saved %s (%d bytes, sha256=%s)",
        elapsed, mean_top1, mean_top2, args.out, summary["bytes"], digest[:16],
    )


if __name__ == "__main__":
    main()
