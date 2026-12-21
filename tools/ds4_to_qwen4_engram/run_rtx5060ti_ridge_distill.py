"""RTX 5060 Ti (sm_120, PyTorch 2.16.0+cu135) Closed-Form Ridge Warm-Start + Residual MLP
and 512 MiB VRAM Q8_0 Resident Cache Benchmark for DS41214 -> Qwen4-35B-A3B PLE."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\downl\AppData\Local\Programs\Strata\control\tools\dsv41")
from pack_gguf import Gguf  # type: ignore[import-not-found]

DEFAULT_QWEN4_GGUF = Path(
    r"H:\Strata\models\huihui-qwen4-jp-iq4nl\Huihui-Qwen4-35B-A3B-abliterated-JP-UD-IQ4_NL.gguf"
)
DEFAULT_DS4_SHARD3 = Path(
    r"H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf"
)
OUT_REAL_DIR = Path(r"H:\Strata\tools\ds4_to_qwen4_engram\out_real")
DS4_ENGRAM_LAYOUT = {14: {"offset": 104449677888, "row_bytes": 272}}


def subspace_kl(pred_proj: torch.Tensor, true_proj: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    p_true = F.softmax(true_proj / temp, dim=-1)
    log_p_pred = F.log_softmax(pred_proj / temp, dim=-1)
    return F.kl_div(log_p_pred, p_true, reduction="batchmean")


class Qwen4PleTeacher:
    def __init__(self, gguf_path: Path = DEFAULT_QWEN4_GGUF):
        self.path = gguf_path
        g = Gguf(gguf_path)
        self.data_start = g.data_start
        self.tensors = {name: (typ, dims, off) for name, typ, dims, off in g.tensors}

    def load_bf16_matrix(self, name: str, device: torch.device) -> torch.Tensor:
        typ, dims, rel_off = self.tensors[name]
        assert typ == 30
        n_in, n_out = int(dims[0]), int(dims[1])
        with self.path.open("rb") as fp:
            fp.seek(self.data_start + rel_off)
            raw = fp.read(n_in * n_out * 2)
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(n_out, n_in).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).to(device=device)


def eval_predictions(
    pred_q4: torch.Tensor,
    true_q4: torch.Tensor,
    w_val: torch.Tensor,
    w_key: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, float]:
    kl_sum = 0.0
    mse_v_sum = 0.0
    cos_v_sum = 0.0
    cos_k_sum = 0.0
    cos_e_sum = 0.0
    n = len(true_q4)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            p = pred_q4[s:e].to(device, dtype=torch.float32)
            t = true_q4[s:e].to(device, dtype=torch.float32)
            pv = p @ w_val.T
            tv = t @ w_val.T
            pk = p @ w_key.T
            tk = t @ w_key.T
            b = e - s
            kl_sum += subspace_kl(pv, tv).item() * b
            mse_v_sum += F.mse_loss(pv, tv).item() * b
            cos_v_sum += F.cosine_similarity(pv, tv, dim=-1).sum().item()
            cos_k_sum += F.cosine_similarity(pk, tk, dim=-1).sum().item()
            cos_e_sum += F.cosine_similarity(p, t, dim=-1).sum().item()
    return {
        "kl_val": round(kl_sum / n, 6),
        "mse_ple_val": round(mse_v_sum / n, 6),
        "cos_ple_val": round(cos_v_sum / n, 4),
        "cos_ple_key": round(cos_k_sum / n, 4),
        "cos_emb": round(cos_e_sum / n, 4),
    }


def solve_ridge_gpu(
    x_tr_cpu: torch.Tensor,
    y_tr_cpu: torch.Tensor,
    lambdas: list[float],
    device: torch.device,
    chunk: int = 2048,
) -> tuple[dict[float, tuple[torch.Tensor, torch.Tensor]], float]:
    """Accumulate X^T X and X^T Y on RTX 5060 Ti in streaming chunks (low VRAM),
    then solve (X^T X + lam * I) W = X^T Y via Cholesky for each lambda."""
    t0 = time.perf_counter()
    n, d_in = x_tr_cpu.shape
    d_out = y_tr_cpu.shape[1]

    # Center X and Y for exact intercept handling without inflating gram matrix
    x_mean = x_tr_cpu.float().mean(dim=0).to(device)
    y_mean = y_tr_cpu.float().mean(dim=0).to(device)

    xtx = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
    xty = torch.zeros((d_in, d_out), device=device, dtype=torch.float32)

    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            xb = x_tr_cpu[s:e].to(device, dtype=torch.float32) - x_mean
            yb = y_tr_cpu[s:e].to(device, dtype=torch.float32) - y_mean
            xtx.addmm_(xb.T, xb)
            xty.addmm_(xb.T, yb)
    torch.cuda.synchronize(device)
    t_gram = time.perf_counter() - t0

    sols: dict[float, tuple[torch.Tensor, torch.Tensor]] = {}
    diag_idx = torch.arange(d_in, device=device)
    for lam in lambdas:
        a = xtx.clone()
        a[diag_idx, diag_idx] += lam
        L = torch.linalg.cholesky(a)
        w = torch.cholesky_solve(xty, L)  # (d_in, d_out)
        b = y_mean - x_mean @ w
        sols[lam] = (w.cpu(), b.cpu())
        del a, L, w, b
    torch.cuda.synchronize(device)
    return sols, t_gram


class RidgeResidualMLP(nn.Module):
    """Closed-form Ridge linear skip + compact SwiGLU residual adapter."""

    def __init__(self, w_init: torch.Tensor, b_init: torch.Tensor, hidden: int = 512, dropout: float = 0.15):
        super().__init__()
        d_in, d_out = w_init.shape
        self.register_buffer("w_ridge", w_init.float())
        self.register_buffer("b_ridge", b_init.float())
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_out)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = x @ self.w_ridge + self.b_ridge
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = self.drop(F.silu(u) * v)
        return base + self.res_scale * self.fc2(h)


def _dequant_and_proj(idx: torch.Tensor, vram_cache: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    raw = vram_cache[idx]  # (B, 24, 272)
    blocks = raw.view(idx.shape[0], 24, 8, 34)
    scales = blocks[..., :2].contiguous().view(torch.float16).to(torch.bfloat16)
    quants = blocks[..., 2:].view(torch.int8).to(torch.bfloat16)
    emb = (quants * scales).reshape(idx.shape[0], 6144)
    return emb @ proj

def bench_vram_q8_cache_5060ti(device: torch.device, budget_mib: int = 512, n_tokens: int = 2048) -> dict[str, float]:
    """Benchmark 512 MiB Q8_0 resident VRAM cache + on-GPU dequant on RTX 5060 Ti (sm_120)."""
    meta = DS4_ENGRAM_LAYOUT[14]
    base_off = meta["offset"]
    rb = meta["row_bytes"]  # 272 bytes = 8 * 34
    n_slots = (budget_mib * 1024 * 1024) // rb

    rng = np.random.default_rng(42)
    # Zipf-like hot working set of 4096 unique rows (24 heads/token)
    hot_rows = rng.integers(0, 384_000_000, size=4096, dtype=np.int64)
    hot_rows.sort()

    t0 = time.perf_counter()
    raw_host = np.empty((len(hot_rows), rb), dtype=np.uint8)
    with DEFAULT_DS4_SHARD3.open("rb") as fp:
        for i, r in enumerate(hot_rows):
            fp.seek(base_off + int(r) * rb)
            raw_host[i] = np.frombuffer(fp.read(rb), dtype=np.uint8)
    cold_s = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats(device)
    vram_cache = torch.empty((n_slots, rb), device=device, dtype=torch.uint8)
    vram_cache[: len(hot_rows)].copy_(torch.from_numpy(raw_host), non_blocking=False)
    torch.cuda.synchronize(device)

    # Random token head indices into the resident VRAM cache
    idx_b64 = torch.randint(0, len(hot_rows), (64, 24), device=device)
    idx_b1 = torch.randint(0, len(hot_rows), (1, 24), device=device)
    proj = torch.randn(6144, 2048, device=device, dtype=torch.bfloat16)

    # Warmup
    for _ in range(10):
        _ = _dequant_and_proj(idx_b64, vram_cache, proj)
        _ = _dequant_and_proj(idx_b1, vram_cache, proj)
    torch.cuda.synchronize(device)

    t1 = time.perf_counter()
    iters_64 = max(1, n_tokens // 64)
    for _ in range(iters_64):
        _ = _dequant_and_proj(idx_b64, vram_cache, proj)
    torch.cuda.synchronize(device)
    b64_ms_per_tok = ((time.perf_counter() - t1) * 1000.0) / (iters_64 * 64)

    t2 = time.perf_counter()
    for _ in range(256):
        _ = _dequant_and_proj(idx_b1, vram_cache, proj)
    torch.cuda.synchronize(device)
    b1_ms_per_tok = ((time.perf_counter() - t2) * 1000.0) / 256.0

    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    del vram_cache, idx_b64, idx_b1, proj
    torch.cuda.empty_cache()
    return {
        "vram_budget_mib": budget_mib,
        "resident_slots": int(n_slots),
        "cold_4096_rows_nvme_s": round(cold_s, 3),
        "warm_b64_ms_per_tok": round(b64_ms_per_tok, 4),
        "warm_b64_tok_per_s": round(1000.0 / b64_ms_per_tok, 1),
        "warm_b1_ms_per_tok": round(b1_ms_per_tok, 4),
        "peak_vram_mib": round(peak_mib, 1),
    }


def main() -> int:
    device = torch.device("cuda:0")
    print(f"[RTX 5060 Ti] torch={torch.__version__} cuda={torch.version.cuda} dev={torch.cuda.get_device_name(0)} sm={torch.cuda.get_device_capability(0)}", flush=True)
    free_b, tot_b = torch.cuda.mem_get_info(0)
    print(f"              free_vram={free_b/1048576:.1f} / {tot_b/1048576:.1f} MiB", flush=True)

    # 1. Load cached 20k real dataset
    cache_path = OUT_REAL_DIR / "real_distill_cache_20k.npz"
    z = np.load(cache_path)
    e1_all = torch.from_numpy(z["e1"])
    e14_all = torch.from_numpy(z["e14"])
    q4_all = torch.from_numpy(z["q4"])
    n_total = len(q4_all)
    n_train = int(n_total * 0.9)

    q4_teacher = Qwen4PleTeacher(DEFAULT_QWEN4_GGUF)
    w_val = q4_teacher.load_bf16_matrix("blk.1.ple_value.weight", device).float()
    w_key = q4_teacher.load_bf16_matrix("blk.1.ple_key.weight", device).float()

    # Use L14-only (6144-d) for closed-form Cholesky so Gram matrix is 6144x6144 = 144 MiB VRAM!
    x_tr = e14_all[:n_train]
    y_tr = q4_all[:n_train]
    x_va = e14_all[n_train:]
    y_va = q4_all[n_train:]

    lambdas = [100.0, 500.0, 2000.0, 10000.0]
    print("[1/3] Closed-form Ridge on RTX 5060 Ti (L14 6144->2048, zero backprop)...", flush=True)
    t_r0 = time.perf_counter()
    sols, t_gram = solve_ridge_gpu(x_tr, y_tr, lambdas, device)
    t_ridge_total = time.perf_counter() - t_r0

    ridge_results = {}
    best_lam = None
    best_kl = 1e9
    for lam, (w, b) in sols.items():
        with torch.no_grad():
            pred = x_va.float() @ w + b
        m = eval_predictions(pred, y_va, w_val, w_key, device)
        ridge_results[str(lam)] = m
        print(f"      lam={lam:>7.1f} -> kl={m['kl_val']:.6f} cos_v={m['cos_ple_val']:.4f} cos_k={m['cos_ple_key']:.4f} cos_e={m['cos_emb']:.4f}", flush=True)
        if m["kl_val"] < best_kl:
            best_kl = m["kl_val"]
            best_lam = lam

    w_best, b_best = sols[best_lam]
    print(f"      best_lam={best_lam} (gram={t_gram:.3f}s, total_4lam={t_ridge_total:.3f}s)", flush=True)

    # 2. Hybrid Ridge Warm-Start + Residual SwiGLU MLP on RTX 5060 Ti (BF16 AMP)
    print("[2/3] Training Ridge Warm-Start + Residual MLP on RTX 5060 Ti (BF16 AMP, 15 ep)...", flush=True)
    model = RidgeResidualMLP(w_best, b_best, hidden=512, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-2)
    epochs = 15
    bs = 512
    steps_per_ep = (n_train + bs - 1) // bs
    total_steps = epochs * steps_per_ep

    def lr_fn(step: int) -> float:
        prog = float(step) / float(max(total_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    t_tr0 = time.perf_counter()
    ep_snapshots = {}
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for s in range(0, n_train, bs):
            idx = perm[s : s + bs]
            xb = x_tr[idx].to(device, dtype=torch.float32)
            yb = y_tr[idx].to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb)
                pv = pred @ w_val.T
                tv = yb @ w_val.T
                pk = pred @ w_key.T
                tk = yb @ w_key.T
                loss = (
                    subspace_kl(pv, tv)
                    + 0.5 * F.mse_loss(pv, tv)
                    + 0.25 * F.mse_loss(pk, tk)
                    + 0.5 * F.mse_loss(pred, yb)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if ep in (1, 5, 10, 15):
            model.eval()
            preds = []
            with torch.no_grad():
                for s in range(0, len(x_va), bs):
                    xb = x_va[s : s + bs].to(device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        preds.append(model(xb).float().cpu())
            m = eval_predictions(torch.cat(preds, dim=0), y_va, w_val, w_key, device)
            m["elapsed_s"] = round(time.perf_counter() - t_tr0, 2)
            ep_snapshots[f"ep{ep}"] = m
            print(f"      ep{ep:02d} ({m['elapsed_s']:.2f}s) -> kl={m['kl_val']:.6f} cos_v={m['cos_ple_val']:.4f} cos_k={m['cos_ple_key']:.4f} cos_e={m['cos_emb']:.4f}", flush=True)

    del model, opt, sched, w_val, w_key
    torch.cuda.empty_cache()

    # 3. 512 MiB VRAM Q8_0 Resident Cache + On-GPU Dequant on RTX 5060 Ti
    print("[3/3] Benchmarking 512 MiB VRAM Q8_0 Cache + On-GPU Dequant on RTX 5060 Ti...", flush=True)
    vram_bench = bench_vram_q8_cache_5060ti(device, budget_mib=512, n_tokens=2048)
    print(f"      {vram_bench}", flush=True)

    report = {
        "hardware": {
            "device": torch.cuda.get_device_name(0),
            "sm": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "dataset": {"n_train": n_train, "n_val": n_total - n_train, "feature": "ds4_l14_6144d"},
        "closed_form_ridge": {
            "gram_s": round(t_gram, 3),
            "total_4lam_s": round(t_ridge_total, 3),
            "best_lambda": best_lam,
            "sweep": ridge_results,
        },
        "ridge_plus_residual_mlp": ep_snapshots,
        "vram_q8_cache_5060ti": vram_bench,
    }
    out_path = OUT_REAL_DIR / "rtx5060ti_ridge_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
