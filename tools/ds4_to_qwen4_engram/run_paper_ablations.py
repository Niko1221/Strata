"""Controlled ablation suite for paper viability & novelty-gap analysis.

Runs on RTX 3080 (cuda:1) using cached 20,043-token real dataset (real_distill_cache_20k.npz):
  - Ablation A: Layer & Addressing Controls (L1+L14 vs L1-only vs L14-only vs Permuted-Keys)
  - Ablation B: Data-Scaling Curve (2k / 5k / 10k / 18,038 train tokens on fixed 2,005 val tokens)
  - Ablation C: Heterogeneous Tokenizer Boundary & Script Breakdown on the 2,005 val tokens
                using the saved 30-epoch D4Q4 v2 checkpoint.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ds4_engram_hash import DEFAULT_DS4_PACK, DEFAULT_QWEN4_PACK, DualTokenizerAligner
from eval_practicality import load_d4q4_v2
from train_real_distill import (
    DEFAULT_QWEN4_GGUF,
    OUT_REAL_DIR,
    Ds4ToQwen4PleDistillAdapter,
    Qwen4PleTeacher,
    collect_real_corpus,
    subspace_kl,
)


def train_and_eval(
    tr_e1: torch.Tensor,
    tr_e14: torch.Tensor,
    tr_q4: torch.Tensor,
    va_e1: torch.Tensor,
    va_e14: torch.Tensor,
    va_q4: torch.Tensor,
    w_val: torch.Tensor,
    w_key: torch.Tensor,
    device: torch.device,
    *,
    mode: str = "both",
    epochs: int = 20,
    batch_size: int = 512,
    hidden: int = 512,
    lr: float = 4e-4,
    weight_decay: float = 5e-2,
    dropout: float = 0.15,
    seed: int = 42,
) -> dict[str, float | int | str]:
    torch.manual_seed(seed)
    model = Ds4ToQwen4PleDistillAdapter(d_src=6144, d_out=2048, hidden=hidden, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_train = len(tr_q4)
    n_val = len(va_q4)
    steps_per_ep = (n_train + batch_size - 1) // batch_size
    total_steps = max(epochs * steps_per_ep, 1)
    warmup_steps = max(int(total_steps * 0.1), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"

    def mask_inputs(e1: torch.Tensor, e14: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if mode == "l1_only":
            return e1, torch.zeros_like(e14)
        if mode == "l14_only":
            return torch.zeros_like(e1), e14
        return e1, e14

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        model.eval()
        mse_e = cos_e = mse_v = cos_v = cos_k = kl_v = kl_k = 0.0
        for i in range(0, n_val, 512):
            ce1, ce14 = mask_inputs(va_e1[i : i + 512].float(), va_e14[i : i + 512].float())
            cq4 = va_q4[i : i + 512].float()
            bs = len(cq4)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(ce1, ce14).float()
            pv, tv = F.linear(pred, w_val), F.linear(cq4, w_val)
            pk, tk = F.linear(pred, w_key), F.linear(cq4, w_key)
            mse_e += float(F.mse_loss(pred, cq4).item()) * bs
            cos_e += float(F.cosine_similarity(pred, cq4, dim=-1).sum().item())
            mse_v += float(F.mse_loss(pv, tv).item()) * bs
            cos_v += float(F.cosine_similarity(pv, tv, dim=-1).sum().item())
            cos_k += float(F.cosine_similarity(pk, tk, dim=-1).sum().item())
            kl_v += float(subspace_kl(pv, tv, temp=1.0).item()) * bs
            kl_k += float(subspace_kl(pk, tk, temp=1.0).item()) * bs
        model.train()
        return {
            "val_score": round((mse_e + mse_v + kl_v) / n_val, 6),
            "ple_subspace_softmax_kl_val": round(kl_v / n_val, 6),
            "ple_subspace_softmax_kl_key": round(kl_k / n_val, 6),
            "mse_emb": round(mse_e / n_val, 6),
            "cos_emb": round(cos_e / n_val, 4),
            "mse_ple_val": round(mse_v / n_val, 6),
            "cos_ple_val": round(cos_v / n_val, 4),
            "cos_ple_key": round(cos_k / n_val, 4),
        }

    t0 = time.perf_counter()
    best_score = float("inf")
    best_ep = 0
    best_metrics: dict[str, float] = {}
    perm_gen = torch.Generator(device=device).manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=perm_gen, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            be1, be14 = mask_inputs(tr_e1[idx].float(), tr_e14[idx].float())
            bq4 = tr_q4[idx].float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(be1, be14)
                pv, tv = F.linear(pred, w_val), F.linear(bq4, w_val)
                pk, tk = F.linear(pred, w_key), F.linear(bq4, w_key)
            pf, pvf, tvf, pkf, tkf = pred.float(), pv.float(), tv.float(), pk.float(), tk.float()
            loss = (
                F.mse_loss(pf, bq4) + 0.5 * (1.0 - F.cosine_similarity(pf, bq4, dim=-1).mean())
                + F.mse_loss(pvf, tvf) + 0.5 * (1.0 - F.cosine_similarity(pvf, tvf, dim=-1).mean())
                + 0.5 * F.mse_loss(pkf, tkf) + 0.25 * (1.0 - F.cosine_similarity(pkf, tkf, dim=-1).mean())
                + 2.0 * subspace_kl(pvf, tvf, temp=1.0) + 1.0 * subspace_kl(pkf, tkf, temp=1.0)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if ep % 5 == 0 or ep == epochs:
            ev = eval_val()
            if ev["val_score"] < best_score:
                best_score = ev["val_score"]
                best_ep = ep
                best_metrics = ev

    return {
        "mode": mode,
        "n_train": n_train,
        "epochs": epochs,
        "best_epoch": best_ep,
        "train_s": round(time.perf_counter() - t0, 2),
        **best_metrics,
    }


def analyze_tokenizer_boundaries(
    va_e1: torch.Tensor,
    va_e14: torch.Tensor,
    va_q4: torch.Tensor,
    w_val: torch.Tensor,
    n_train: int,
    n_total: int,
    device: torch.device,
) -> dict:
    aligner = DualTokenizerAligner(DEFAULT_DS4_PACK / "tokenizer", DEFAULT_QWEN4_PACK / "tokenizer")
    texts = collect_real_corpus(target_chars=20000 * 6)
    exact_flags: list[bool] = []
    cjk_flags: list[bool] = []
    total_toks = 0
    for chunk in texts:
        q_enc = aligner.qwen4_tok.encode(chunk)
        d_enc = aligner.ds4_tok.encode(chunk)
        q_ids, d_ids = q_enc.ids, d_enc.ids
        if len(q_ids) < 8 or len(d_ids) < 8:
            continue
        q_off = q_enc.offsets
        d_off = d_enc.offsets
        _, _, aligned = aligner.encode_and_align(chunk)
        for qi, di in enumerate(aligned):
            qs, qe = q_off[qi]
            ds, de = d_off[int(di)]
            exact_flags.append((qs == ds) and (qe == de))
            piece = chunk[qs:qe]
            cjk_flags.append(any(ord(ch) > 0x2E80 for ch in piece))
        total_toks += len(q_ids)
        if total_toks >= 20000:
            break

    if len(exact_flags) != n_total:
        return {"error": f"token count mismatch: reconstructed={len(exact_flags)} vs cache={n_total}"}

    val_exact = np.array(exact_flags[n_train:], dtype=bool)
    val_cjk = np.array(cjk_flags[n_train:], dtype=bool)

    model = load_d4q4_v2(OUT_REAL_DIR / "ds4_to_qwen4_ple_distill.d4q4", device)
    n_val = len(va_q4)
    per_mse_v = np.empty(n_val, dtype=np.float32)
    per_cos_v = np.empty(n_val, dtype=np.float32)
    per_cos_e = np.empty(n_val, dtype=np.float32)
    per_kl_v = np.empty(n_val, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_val, 512):
            ce1 = va_e1[i : i + 512].float()
            ce14 = va_e14[i : i + 512].float()
            cq4 = va_q4[i : i + 512].float()
            pred = model(ce1, ce14)
            pv, tv = F.linear(pred, w_val), F.linear(cq4, w_val)
            p_true = F.softmax(tv, dim=-1)
            log_p_pred = F.log_softmax(pv, dim=-1)
            kl_vec = F.kl_div(log_p_pred, p_true, reduction="none").sum(dim=-1)
            per_mse_v[i : i + len(cq4)] = ((pv - tv) ** 2).mean(dim=-1).cpu().numpy()
            per_cos_v[i : i + len(cq4)] = F.cosine_similarity(pv, tv, dim=-1).cpu().numpy()
            per_cos_e[i : i + len(cq4)] = F.cosine_similarity(pred, cq4, dim=-1).cpu().numpy()
            per_kl_v[i : i + len(cq4)] = kl_vec.cpu().numpy()

    def bucket_stats(mask: np.ndarray) -> dict[str, float | int]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"count": 0}
        return {
            "count": cnt,
            "share": round(cnt / n_val, 4),
            "ple_subspace_softmax_kl_val": round(float(per_kl_v[mask].mean()), 6),
            "mse_ple_val": round(float(per_mse_v[mask].mean()), 6),
            "cos_ple_val": round(float(per_cos_v[mask].mean()), 4),
            "cos_emb": round(float(per_cos_e[mask].mean()), 4),
        }

    return {
        "n_val": n_val,
        "exact_span_match": bucket_stats(val_exact),
        "split_boundary_mismatch": bucket_stats(~val_exact),
        "cjk_tokens": bucket_stats(val_cjk),
        "ascii_code_tokens": bucket_stats(~val_cjk),
    }


def main() -> int:
    req_dev = sys.argv[1] if len(sys.argv) > 1 else "cuda:1"
    device = torch.device(req_dev if torch.cuda.is_available() else "cpu")
    cache_path = OUT_REAL_DIR / "real_distill_cache_20k.npz"
    out_path = OUT_REAL_DIR / "ablation_report.json"

    z = np.load(cache_path)
    e1_all, e14_all, q4_all = z["e1"], z["e14"], z["q4"]
    n_total = len(q4_all)
    n_train = int(n_total * 0.9)

    q4_teacher = Qwen4PleTeacher(DEFAULT_QWEN4_GGUF)
    w_val = q4_teacher.load_bf16_matrix("blk.1.ple_value.weight", device).float()
    w_key = q4_teacher.load_bf16_matrix("blk.1.ple_key.weight", device).float()

    tr_e1 = torch.from_numpy(e1_all[:n_train]).to(device=device, dtype=torch.float16)
    tr_e14 = torch.from_numpy(e14_all[:n_train]).to(device=device, dtype=torch.float16)
    tr_q4 = torch.from_numpy(q4_all[:n_train]).to(device=device, dtype=torch.float16)
    va_e1 = torch.from_numpy(e1_all[n_train:]).to(device=device, dtype=torch.float16)
    va_e14 = torch.from_numpy(e14_all[n_train:]).to(device=device, dtype=torch.float16)
    va_q4 = torch.from_numpy(q4_all[n_train:]).to(device=device, dtype=torch.float16)

    report: dict = {
        "device": str(device),
        "n_total": n_total,
        "n_train": n_train,
        "n_val": n_total - n_train,
        "ablation_a_layer_and_addressing": {},
        "ablation_b_data_scaling": [],
        "ablation_c_tokenizer_boundaries": {},
    }

    print("[Ablation C] Tokenizer Boundary & Script Breakdown (30-epoch checkpoint)...", flush=True)
    report["ablation_c_tokenizer_boundaries"] = analyze_tokenizer_boundaries(
        va_e1, va_e14, va_q4, w_val, n_train, n_total, device
    )
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  {json.dumps(report['ablation_c_tokenizer_boundaries'])}", flush=True)

    print("[Ablation A] Layer & Addressing Controls (20 epochs, batch=512)...", flush=True)
    for m in ("both", "l1_only", "l14_only"):
        res = train_and_eval(tr_e1, tr_e14, tr_q4, va_e1, va_e14, va_q4, w_val, w_key, device, mode=m, epochs=20)
        report["ablation_a_layer_and_addressing"][m] = res
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  {m:14s}: kl_val={res['ple_subspace_softmax_kl_val']:.6f} cos_val={res['cos_ple_val']:.4f} cos_emb={res['cos_emb']:.4f} ({res['train_s']}s)", flush=True)

    g_tr = torch.Generator(device=device).manual_seed(999)
    g_va = torch.Generator(device=device).manual_seed(1000)
    p_tr = torch.randperm(n_train, generator=g_tr, device=device)
    p_va = torch.randperm(len(va_q4), generator=g_va, device=device)
    res_perm = train_and_eval(
        tr_e1[p_tr], tr_e14[p_tr], tr_q4,
        va_e1[p_va], va_e14[p_va], va_q4,
        w_val, w_key, device, mode="permuted_keys", epochs=20
    )
    report["ablation_a_layer_and_addressing"]["permuted_keys"] = res_perm
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  {'permuted_keys':14s}: kl_val={res_perm['ple_subspace_softmax_kl_val']:.6f} cos_val={res_perm['cos_ple_val']:.4f} cos_emb={res_perm['cos_emb']:.4f} ({res_perm['train_s']}s)", flush=True)

    print("[Ablation B] Data-Scaling Curve (20 epochs, batch=512)...", flush=True)
    for n_sub in (2000, 5000, 10000, n_train):
        if n_sub == n_train:
            res = dict(report["ablation_a_layer_and_addressing"]["both"])
        else:
            res = train_and_eval(
                tr_e1[:n_sub], tr_e14[:n_sub], tr_q4[:n_sub],
                va_e1, va_e14, va_q4,
                w_val, w_key, device, mode="both", epochs=20
            )
        report["ablation_b_data_scaling"].append(res)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  n_train={n_sub:5d}: kl_val={res['ple_subspace_softmax_kl_val']:.6f} cos_val={res['cos_ple_val']:.4f} cos_emb={res['cos_emb']:.4f} ({res['train_s']}s)", flush=True)

    print(f"DONE: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
