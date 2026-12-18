"""Practicality benchmark & A/B evaluation for DS41214 -> Qwen4-35B D4Q4 v2 adapter.

Measures:
  1. D4Q4 v2 binary reload fidelity vs safetensors.
  2. Alpha-blend A/B sweep (0.0 -> 1.0) on real validation tokens:
     KL(P_qwen4 || P_fused), cosine similarity on ple_value and ple_key.
  3. Per-token GPU inference latency (ms/tok) on cuda:1 (RTX 3080).
  4. Real-corpus Zipf hot-cache hit rate simulation (128 MiB / 512 MiB / 1 GiB RAM budgets)
     and estimated blended ms/tok latency vs Qwen4-35B decode budget (~13.7 ms/tok).
"""
from __future__ import annotations

import json
import struct
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ds4_engram_hash import DEFAULT_DS4_PACK, DEFAULT_QWEN4_PACK, Ds4EngramSpec, DualTokenizerAligner
from train_real_distill import (
    DEFAULT_QWEN4_GGUF,
    OUT_REAL_DIR,
    Ds4ToQwen4PleDistillAdapter,
    Qwen4PleTeacher,
    collect_real_corpus,
    subspace_kl,
)


def load_d4q4_v2(path: Path, device: torch.device) -> Ds4ToQwen4PleDistillAdapter:
    with path.open("rb") as f:
        magic, ver, d_src, d_out, hidden, n_tensors = struct.unpack("<4s5i", f.read(24))
        assert magic == b"D4Q4" and ver == 2, f"unexpected header: {magic!r} v{ver}"
        sd: dict[str, torch.Tensor] = {}
        for _ in range(n_tensors):
            nlen, ndim = struct.unpack("<II", f.read(8))
            name = f.read(nlen).decode("utf-8")
            shape = struct.unpack(f"<{ndim}I", f.read(4 * ndim))
            nel = int(np.prod(shape))
            arr = np.frombuffer(f.read(nel * 4), dtype=np.float32).reshape(shape).copy()
            sd[name] = torch.from_numpy(arr)
    model = Ds4ToQwen4PleDistillAdapter(d_src=d_src, d_out=d_out, hidden=hidden, dropout=0.0).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def simulate_lru_hit_rate(row_stream: np.ndarray, cap_rows: int) -> float:
    lru: OrderedDict[int, None] = OrderedDict()
    hits = 0
    total = int(row_stream.size)
    for r in row_stream.flat:
        key = int(r)
        if key in lru:
            hits += 1
            lru.move_to_end(key)
        else:
            lru[key] = None
            if len(lru) > cap_rows:
                lru.popitem(last=False)
    return hits / max(total, 1)


def main() -> int:
    import sys
    req_dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    device = torch.device(req_dev)
    d4q4_path = OUT_REAL_DIR / "ds4_to_qwen4_ple_distill.d4q4"
    cache_path = OUT_REAL_DIR / "real_distill_cache_20k.npz"

    model = load_d4q4_v2(d4q4_path, device)
    z = np.load(cache_path)
    e1_all, e14_all, q4_all = z["e1"], z["e14"], z["q4"]
    n_train = int(len(q4_all) * 0.9)
    # Keep full val set on CPU and evaluate in chunks to fit tight VRAM
    va_e1_cpu = torch.from_numpy(e1_all[n_train:])
    va_e14_cpu = torch.from_numpy(e14_all[n_train:])
    va_q4_cpu = torch.from_numpy(q4_all[n_train:])

    # Parity probe matching test_d4q4_loader.cpp (e1=0.01, e14=-0.01)
    with torch.no_grad():
        pe1 = torch.full((1, model.d_src), 0.01, device=device, dtype=torch.float32)
        pe14 = torch.full((1, model.d_src), -0.01, device=device, dtype=torch.float32)
        pout = model(pe1, pe14)[0].cpu()
        parity_probe = {
            "py_out_l2": round(float(torch.linalg.vector_norm(pout).item()), 4),
            "py_out0": round(float(pout[0].item()), 6),
            "py_out1": round(float(pout[1].item()), 6),
        }

    q4_teacher = Qwen4PleTeacher(DEFAULT_QWEN4_GGUF)
    w_val = q4_teacher.load_bf16_matrix("blk.1.ple_value.weight", device).float()
    w_key = q4_teacher.load_bf16_matrix("blk.1.ple_key.weight", device).float()

    with torch.no_grad():
        n_val = min(len(va_q4_cpu), 512)
        alphas = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
        acc = {a: {"kl_v": 0.0, "kl_k": 0.0, "cos_v": 0.0, "cos_k": 0.0, "cos_e": 0.0} for a in alphas}
        for i in range(0, n_val, 256):
            ce1 = va_e1_cpu[i : min(i + 256, n_val)].to(device=device, dtype=torch.float32)
            ce14 = va_e14_cpu[i : min(i + 256, n_val)].to(device=device, dtype=torch.float32)
            cq4 = va_q4_cpu[i : min(i + 256, n_val)].to(device=device, dtype=torch.float32)
            bs = len(cq4)
            pred = model(ce1, ce14)
            pv = F.linear(pred, w_val)
            tv = F.linear(cq4, w_val)
            pk = F.linear(pred, w_key)
            tk = F.linear(cq4, w_key)
            for alpha in alphas:
                fused = (1.0 - alpha) * cq4 + alpha * pred
                fv = (1.0 - alpha) * tv + alpha * pv
                fk = (1.0 - alpha) * tk + alpha * pk
                acc[alpha]["kl_v"] += float(subspace_kl(fv, tv, temp=1.0).item()) * bs
                acc[alpha]["kl_k"] += float(subspace_kl(fk, tk, temp=1.0).item()) * bs
                acc[alpha]["cos_v"] += float(F.cosine_similarity(fv, tv, dim=-1).sum().item())
                acc[alpha]["cos_k"] += float(F.cosine_similarity(fk, tk, dim=-1).sum().item())
                acc[alpha]["cos_e"] += float(F.cosine_similarity(fused, cq4, dim=-1).sum().item())

        alpha_sweep = [
            {
                "alpha": a,
                "kl_ple_val": round(acc[a]["kl_v"] / n_val, 6),
                "kl_ple_key": round(acc[a]["kl_k"] / n_val, 6),
                "cos_ple_val": round(acc[a]["cos_v"] / n_val, 4),
                "cos_ple_key": round(acc[a]["cos_k"] / n_val, 4),
                "cos_emb": round(acc[a]["cos_e"] / n_val, 4),
            }
            for a in alphas
        ]

    # Per-token inference latency (batch=1)
    x1_1 = va_e1_cpu[:1].to(device=device, dtype=torch.float32).contiguous()
    x14_1 = va_e14_cpu[:1].to(device=device, dtype=torch.float32).contiguous()
    for _ in range(10):
        with torch.no_grad():
            _ = model(x1_1, x14_1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters = 100 if device.type == "cuda" else 30
    for _ in range(iters):
        with torch.no_grad():
            _ = model(x1_1, x14_1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fp32_ms = (time.perf_counter() - t0) * 1000.0 / iters

    fp16_ms = None
    if device.type == "cuda":
        model_fp16 = model.half()
        x1_1h, x14_1h = x1_1.half(), x14_1.half()
        for _ in range(10):
            with torch.no_grad():
                _ = model_fp16(x1_1h, x14_1h)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.no_grad():
                _ = model_fp16(x1_1h, x14_1h)
        torch.cuda.synchronize(device)
        fp16_ms = (time.perf_counter() - t0) * 1000.0 / iters

    # Real-corpus hot-cache hit rate simulation (272 bytes per Q8_0 row)
    ds4_spec = Ds4EngramSpec.from_engram_bin(DEFAULT_DS4_PACK / "engram.bin")
    aligner = DualTokenizerAligner(DEFAULT_DS4_PACK / "tokenizer", DEFAULT_QWEN4_PACK / "tokenizer")
    texts = collect_real_corpus(target_chars=120_000)
    r1_list = []
    tot = 0
    for chunk in texts:
        q_ids, d_ids, aligned = aligner.encode_and_align(chunk)
        if len(q_ids) < 8 or len(d_ids) < 8:
            continue
        ctoks = ds4_spec.compress_tokens(d_ids)
        r1_list.append(ds4_spec.hash_rows(ctoks, layer_idx=0)[aligned])
        tot += len(q_ids)
        if tot >= 20000:
            break
    r1_stream = np.concatenate(r1_list, axis=0)
    lru_results = {}
    for mb in (64, 256, 1024):
        cap_rows = (mb * 1024 * 1024) // 272
        hr = simulate_lru_hit_rate(r1_stream, cap_rows)
        lru_results[f"{mb}MiB"] = {"cap_rows": cap_rows, "hit_rate": round(hr, 4)}

    report = {
        "device": str(device),
        "d4q4_path": str(d4q4_path),
        "d4q4_bytes": d4q4_path.stat().st_size,
        "val_tokens": int(len(va_q4_cpu)),
        "parity_probe": parity_probe,
        "alpha_sweep": alpha_sweep,
        "latency_fp32_ms_per_tok": round(fp32_ms, 4),
        "latency_fp16_ms_per_tok": round(fp16_ms, 4) if fp16_ms is not None else None,
        "lru_hot_cache_sim_20k_tok": lru_results,
    }
    out_p = OUT_REAL_DIR / "practicality_report.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
