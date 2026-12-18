"""Real Cross-Model Representation Distillation (KL->0 objective):
DS41214 Engram (194.56 GiB, Q8_0) -> Qwen4-35B-A3B Native PLE Space (IQ4_NL + BF16 ple_value / ple_key).

Features:
  - 8-thread parallel sorted-offset direct file reading (deduplicated unique rows)
  - Persistent FP16 cache (real_distill_cache.npz) so re-runs skip disk extraction
  - Regularized Dual-Branch SwiGLU Adapter (Dropout + AdamW weight decay + Warmup Cosine LR)
  - Joint Embedding + Real Qwen4 ple_value/ple_key Subspace + Subspace KL->0 Loss
  - Strict 90/10 held-out validation with Best-Val Checkpoint selection (zero overfitting export)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
from safetensors.torch import save_file as save_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\downl\AppData\Local\Programs\Strata\control\tools\dsv41")
from pack_gguf import Gguf  # type: ignore[import-not-found]

from ds4_engram_hash import (
    DEFAULT_DS4_PACK,
    DEFAULT_DS4_SHARD3,
    DEFAULT_QWEN4_PACK,
    DS4_ENGRAM_LAYOUT,
    Ds4EngramSpec,
    DualTokenizerAligner,
)

DEFAULT_QWEN4_GGUF = Path(
    r"H:\Strata\models\huihui-qwen4-jp-iq4nl\Huihui-Qwen4-35B-A3B-abliterated-JP-UD-IQ4_NL.gguf"
)
OUT_REAL_DIR = Path(r"H:\Strata\tools\ds4_to_qwen4_engram\out_real")

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def parallel_read_ds4_q8_unique(
    shard3_path: Path,
    layer_id: int,
    unique_rows: np.ndarray,
    num_workers: int = 8,
) -> np.ndarray:
    meta = DS4_ENGRAM_LAYOUT[layer_id]
    base_off = meta["offset"]
    rb = meta["row_bytes"]
    u = len(unique_rows)
    out = np.empty((u, 256), dtype=np.float16)
    chunks = np.array_split(np.arange(u), num_workers)

    def worker(idxs: np.ndarray) -> None:
        if len(idxs) == 0:
            return
        with shard3_path.open("rb") as fp:
            raw = np.empty((len(idxs), rb), dtype=np.uint8)
            for j, pos in enumerate(idxs):
                fp.seek(base_off + int(unique_rows[pos]) * rb)
                raw[j] = np.frombuffer(fp.read(rb), dtype=np.uint8)
        blocks = raw.reshape(len(idxs), 8, 34)
        scales = blocks[:, :, :2].copy().view(np.float16).astype(np.float32)
        quants = blocks[:, :, 2:].view(np.int8).astype(np.float32)
        out[idxs] = (quants * scales).reshape(len(idxs), 256).astype(np.float16)

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        list(ex.map(worker, chunks))
    return out


class Qwen4PleTeacher:
    def __init__(self, gguf_path: Path = DEFAULT_QWEN4_GGUF):
        self.path = gguf_path
        g = Gguf(gguf_path)
        self.data_start = g.data_start
        kv = g.kv
        self.ngram = int(kv["qwen4exp.ple.ngram_size"])
        self.heads_per = int(kv["qwen4exp.ple.heads_per_ngram"])
        self.n_heads = (self.ngram - 1) * self.heads_per
        self.hd = int(kv["qwen4exp.embedding_length_per_layer_input"])
        self.eos = int(kv["qwen4exp.ple.eos_token_id"])
        self.mult = [int(x) for x in kv["qwen4exp.ple.layer_multipliers"]]
        self.vocab = [int(x) for x in kv["qwen4exp.ple.head_vocab_sizes"]]
        self.offset = [int(x) for x in kv["qwen4exp.ple.head_offsets"]]
        self.tensors = {name: (typ, dims, off) for name, typ, dims, off in g.tensors}
        typ, dims, rel_off = self.tensors["per_layer_token_embd.weight"]
        assert typ == 20 and dims[0] == 128
        self.ple_off = self.data_start + rel_off
        self.row_bytes = (128 // 32) * 18

    def load_bf16_matrix(self, name: str, device: torch.device) -> torch.Tensor:
        typ, dims, rel_off = self.tensors[name]
        assert typ == 30
        n_in, n_out = int(dims[0]), int(dims[1])
        with self.path.open("rb") as fp:
            fp.seek(self.data_start + rel_off)
            raw = fp.read(n_in * n_out * 2)
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(n_out, n_in).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).to(device=device)

    def hash_rows(self, tok_ids: list[int]) -> np.ndarray:
        n = len(tok_ids)
        c = self.ngram - 1
        hist = [self.eos] * c + list(tok_ids)
        out = np.empty((n, self.n_heads), dtype=np.int64)
        mask64 = 0xFFFFFFFFFFFFFFFF
        for i in range(n):
            p = c + i
            sh = [0] * self.ngram
            for s in range(self.ngram):
                ok = (p - s) >= 0
                if ok:
                    for q in range(p - s, p):
                        if hist[q] == self.eos:
                            ok = False
                            break
                sh[s] = hist[p - s] if ok else self.eos
            for g in range(2, self.ngram + 1):
                mixed = (sh[0] * self.mult[0]) & mask64
                for pos in range(1, g):
                    mixed ^= (sh[pos] * self.mult[pos]) & mask64
                for hh in range(self.heads_per):
                    head = (g - 2) * self.heads_per + hh
                    out[i, head] = (mixed % self.vocab[head]) + self.offset[head]
        return out

    def parallel_read_unique(self, unique_rows: np.ndarray, num_workers: int = 8) -> np.ndarray:
        u = len(unique_rows)
        rb = self.row_bytes
        base_off = self.ple_off
        out = np.empty((u, 128), dtype=np.float16)
        chunks = np.array_split(np.arange(u), num_workers)

        def worker(idxs: np.ndarray) -> None:
            if len(idxs) == 0:
                return
            with self.path.open("rb") as fp:
                raw = np.empty((len(idxs), rb), dtype=np.uint8)
                for j, pos in enumerate(idxs):
                    fp.seek(base_off + int(unique_rows[pos]) * rb)
                    raw[j] = np.frombuffer(fp.read(rb), dtype=np.uint8)
            blocks = raw.reshape(len(idxs), 4, 18)
            d = blocks[:, :, :2].copy().view(np.float16).astype(np.float32)
            qs = blocks[:, :, 2:]
            lo = KVALUES_IQ4NL[qs & 0x0F]
            hi = KVALUES_IQ4NL[qs >> 4]
            vals = np.concatenate([lo, hi], axis=2) * d
            out[idxs] = vals.reshape(len(idxs), 128).astype(np.float16)

        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            list(ex.map(worker, chunks))
        return out


class Ds4ToQwen4PleDistillAdapter(nn.Module):
    """Regularized Dual-Branch SwiGLU MLP mapping DS41214 (L1+L14) -> Qwen4-35B PLE space (2048)."""

    def __init__(self, d_src: int = 6144, d_out: int = 2048, hidden: int = 512, dropout: float = 0.15):
        super().__init__()
        self.d_src = d_src
        self.d_out = d_out
        self.hidden = hidden

        self.norm1 = nn.RMSNorm(d_src, eps=1e-6)
        self.fc1_a = nn.Linear(d_src, hidden, bias=False)
        self.fc1_g = nn.Linear(d_src, hidden, bias=False)
        self.drop1 = nn.Dropout(dropout)
        self.fc1_o = nn.Linear(hidden, d_out, bias=False)

        self.norm14 = nn.RMSNorm(d_src, eps=1e-6)
        self.fc14_a = nn.Linear(d_src, hidden, bias=False)
        self.fc14_g = nn.Linear(d_src, hidden, bias=False)
        self.drop14 = nn.Dropout(dropout)
        self.fc14_o = nn.Linear(hidden, d_out, bias=False)

        self.out_norm = nn.RMSNorm(d_out, eps=1e-6)
        self.out_proj = nn.Linear(d_out, d_out, bias=True)

    def forward(self, e1: torch.Tensor, e14: torch.Tensor) -> torch.Tensor:
        x1 = self.norm1(e1)
        h1 = self.fc1_o(self.drop1(F.silu(self.fc1_g(x1)) * self.fc1_a(x1)))
        x14 = self.norm14(e14)
        h14 = self.fc14_o(self.drop14(F.silu(self.fc14_g(x14)) * self.fc14_a(x14)))
        fused = h1 + h14
        return fused + self.out_proj(self.out_norm(fused))

    def export_d4q4_v2(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = self.state_dict()
        with out_path.open("wb") as f:
            f.write(struct.pack("<4s5i", b"D4Q4", 2, self.d_src, self.d_out, self.hidden, len(sd)))
            for name, tensor in sd.items():
                nb = name.encode("utf-8")
                arr = tensor.detach().cpu().to(torch.float32).numpy()
                f.write(struct.pack("<II", len(nb), arr.ndim))
                f.write(nb)
                f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
                f.write(arr.tobytes())
        return out_path


def collect_real_corpus(target_chars: int = 150_000) -> list[str]:
    texts: list[str] = []
    total_chars = 0
    roots = [
        Path(r"H:\Strata\_docs"),
        Path(r"C:\Users\downl\Documents\ChatGPT\Strata\docs"),
        Path(r"H:\Strata\Memory45\docs"),
        Path(r"C:\Users\downl\Documents\ChatGPT\Strata"),
    ]
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        files = list(root.glob("*.md")) if root.name == "Strata" else list(root.rglob("*.md"))
        for p in sorted(files):
            if p in seen or not p.is_file():
                continue
            seen.add(p)
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            if len(txt) < 200:
                continue
            for i in range(0, len(txt), 1200):
                chunk = txt[i : i + 1200].strip()
                if len(chunk) >= 120:
                    texts.append(chunk)
                    total_chars += len(chunk)
                    if total_chars >= target_chars:
                        return texts
    return texts


def subspace_kl(pred_proj: torch.Tensor, true_proj: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """Symmetric-anchored KL(P_true || P_pred) over Qwen4 PLE projected subspace activations."""
    p_true = F.softmax(true_proj / temp, dim=-1)
    log_p_pred = F.log_softmax(pred_proj / temp, dim=-1)
    return F.kl_div(log_p_pred, p_true, reduction="batchmean")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-tokens", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-2)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=OUT_REAL_DIR / "real_distill_cache_20k.npz")
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_REAL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    q4_teacher = Qwen4PleTeacher(DEFAULT_QWEN4_GGUF)

    if args.cache.is_file():
        print(f"[1-2/4] Loading cached real dataset: {args.cache}", flush=True)
        t_ext = time.perf_counter()
        z = np.load(args.cache)
        e1_all, e14_all, q4_all = z["e1"], z["e14"], z["q4"]
        n_total = len(q4_all)
        ext_s = time.perf_counter() - t_ext
        u_counts = {"cached": True}
    else:
        print(f"[1/4] Collecting real JP/EN/Code corpus (target ~{args.target_tokens} tokens)...", flush=True)
        texts = collect_real_corpus(target_chars=args.target_tokens * 6)
        print(f"      collected {len(texts)} chunks ({sum(len(x) for x in texts):,} chars)", flush=True)

        print("[2/4] Parallel sorted-offset extraction (DS41214 Q8_0 + Qwen4 IQ4_NL)...", flush=True)
        t_ext = time.perf_counter()
        ds4_spec = Ds4EngramSpec.from_engram_bin(DEFAULT_DS4_PACK / "engram.bin")
        aligner = DualTokenizerAligner(DEFAULT_DS4_PACK / "tokenizer", DEFAULT_QWEN4_PACK / "tokenizer")

        r1_list, r14_list, q4_list = [], [], []
        total_toks = 0
        for chunk in texts:
            q_ids, d_ids, aligned = aligner.encode_and_align(chunk)
            if len(q_ids) < 8 or len(d_ids) < 8:
                continue
            ctoks = ds4_spec.compress_tokens(d_ids)
            r1_list.append(ds4_spec.hash_rows(ctoks, layer_idx=0)[aligned])
            r14_list.append(ds4_spec.hash_rows(ctoks, layer_idx=1)[aligned])
            q4_list.append(q4_teacher.hash_rows(q_ids))
            total_toks += len(q_ids)
            if total_toks >= args.target_tokens:
                break

        r1_all = np.concatenate(r1_list, axis=0)
        r14_all = np.concatenate(r14_list, axis=0)
        q4_rows_all = np.concatenate(q4_list, axis=0)
        n_total = len(q4_rows_all)

        u1, inv1 = np.unique(r1_all, return_inverse=True)
        u14, inv14 = np.unique(r14_all, return_inverse=True)
        uq4, invq4 = np.unique(q4_rows_all, return_inverse=True)
        u_counts = {"ds4_l1": int(len(u1)), "ds4_l14": int(len(u14)), "qwen4": int(len(uq4))}
        print(f"      tokens={n_total:,} unique_rows={u_counts}", flush=True)

        tab1 = parallel_read_ds4_q8_unique(DEFAULT_DS4_SHARD3, 1, u1, num_workers=args.workers)
        tab14 = parallel_read_ds4_q8_unique(DEFAULT_DS4_SHARD3, 14, u14, num_workers=args.workers)
        tabq4 = q4_teacher.parallel_read_unique(uq4, num_workers=args.workers)

        e1_all = tab1[inv1].reshape(n_total, 24 * 256)
        e14_all = tab14[inv14].reshape(n_total, 24 * 256)
        q4_all = tabq4[invq4].reshape(n_total, 16 * 128)
        np.savez(args.cache, e1=e1_all, e14=e14_all, q4=q4_all)
        ext_s = time.perf_counter() - t_ext
        print(f"      extraction + cache saved in {ext_s:.2f}s", flush=True)

    print("[3/4] Training regularized adapter on RTX 3080 (KL->0 + Subspace Alignment)...", flush=True)
    w_val = q4_teacher.load_bf16_matrix("blk.1.ple_value.weight", device).float()
    w_key = q4_teacher.load_bf16_matrix("blk.1.ple_key.weight", device).float()

    n_train = int(n_total * 0.9)
    tr_e1 = torch.from_numpy(e1_all[:n_train])
    tr_e14 = torch.from_numpy(e14_all[:n_train])
    tr_q4 = torch.from_numpy(q4_all[:n_train])

    # Keep validation tensors on CPU to stay well under tight VRAM (<850 MiB free on cuda:1)
    va_e1 = torch.from_numpy(e1_all[n_train:])
    va_e14 = torch.from_numpy(e14_all[n_train:])
    va_q4 = torch.from_numpy(q4_all[n_train:])

    model = Ds4ToQwen4PleDistillAdapter(
        d_src=6144, d_out=2048, hidden=args.hidden, dropout=args.dropout
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_ep = (n_train + args.batch_size - 1) // args.batch_size
    total_steps = max(args.epochs * steps_per_ep, 1)
    warmup_steps = max(int(total_steps * 0.1), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        model.eval()
        n_val = len(va_q4)
        mse_emb_s = cos_emb_s = mse_val_s = cos_val_s = cos_key_s = kl_val_s = kl_key_s = 0.0
        for i in range(0, n_val, 256):
            ce1 = va_e1[i : i + 256].to(device=device, dtype=torch.float32)
            ce14 = va_e14[i : i + 256].to(device=device, dtype=torch.float32)
            cq4 = va_q4[i : i + 256].to(device=device, dtype=torch.float32)
            bs = len(cq4)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(ce1, ce14).float()
            pv, tv = F.linear(pred, w_val), F.linear(cq4, w_val)
            pk, tk = F.linear(pred, w_key), F.linear(cq4, w_key)
            mse_emb_s += float(F.mse_loss(pred, cq4).item()) * bs
            cos_emb_s += float(F.cosine_similarity(pred, cq4, dim=-1).sum().item())
            mse_val_s += float(F.mse_loss(pv, tv).item()) * bs
            cos_val_s += float(F.cosine_similarity(pv, tv, dim=-1).sum().item())
            cos_key_s += float(F.cosine_similarity(pk, tk, dim=-1).sum().item())
            kl_val_s += float(subspace_kl(pv, tv, temp=1.0).item()) * bs
            kl_key_s += float(subspace_kl(pk, tk, temp=1.0).item()) * bs
        mse_emb = mse_emb_s / n_val
        cos_emb = cos_emb_s / n_val
        mse_val = mse_val_s / n_val
        cos_val = cos_val_s / n_val
        cos_key = cos_key_s / n_val
        kl_val = kl_val_s / n_val
        kl_key = kl_key_s / n_val
        score = mse_emb + mse_val + kl_val
        model.train()
        return {
            "val_score": round(score, 6),
            "val_kl_ple_val": round(kl_val, 6),
            "val_kl_ple_key": round(kl_key, 6),
            "val_mse_emb": round(mse_emb, 6),
            "val_cos_emb": round(cos_emb, 4),
            "val_mse_ple_val": round(mse_val, 6),
            "val_cos_ple_val": round(cos_val, 4),
            "val_cos_ple_key": round(cos_key, 4),
        }

    init_eval = eval_val()
    print(f"      Epoch 00 (init): {init_eval}", flush=True)

    best_score = float("inf")
    best_epoch = 0
    best_eval = init_eval
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t_tr = time.perf_counter()
    history = [{"epoch": 0, **init_eval}]
    perm_gen = torch.Generator().manual_seed(42)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=perm_gen)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, n_train, args.batch_size):
            idx = perm[i : i + args.batch_size]
            be1 = tr_e1[idx].to(device=device, dtype=torch.float32)
            be14 = tr_e14[idx].to(device=device, dtype=torch.float32)
            bq4 = tr_q4[idx].to(device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(be1, be14)
                pv, tv = F.linear(pred, w_val), F.linear(bq4, w_val)
                pk, tk = F.linear(pred, w_key), F.linear(bq4, w_key)
            pred_f, pv_f, tv_f, pk_f, tk_f = pred.float(), pv.float(), tv.float(), pk.float(), tk.float()

            loss_emb = F.mse_loss(pred_f, bq4) + 0.5 * (1.0 - F.cosine_similarity(pred_f, bq4, dim=-1).mean())
            loss_val = F.mse_loss(pv_f, tv_f) + 0.5 * (1.0 - F.cosine_similarity(pv_f, tv_f, dim=-1).mean())
            loss_key = 0.5 * F.mse_loss(pk_f, tk_f) + 0.25 * (1.0 - F.cosine_similarity(pk_f, tk_f, dim=-1).mean())
            loss_kl = 2.0 * subspace_kl(pv_f, tv_f, temp=1.0) + 1.0 * subspace_kl(pk_f, tk_f, temp=1.0)
            loss = loss_emb + loss_val + loss_key + loss_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_batches += 1

        ev = eval_val()
        ev["train_loss"] = round(ep_loss / max(n_batches, 1), 6)
        if ev["val_score"] < best_score:
            best_score = ev["val_score"]
            best_epoch = ep
            best_eval = ev
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 5, 10, 15, 20, 25, args.epochs):
            history.append({"epoch": ep, **ev})
            print(f"      Epoch {ep:02d}/{args.epochs} (best={best_epoch:02d}): {ev}", flush=True)

    tr_s = time.perf_counter() - t_tr

    # Restore best-validation checkpoint before export
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    print(f"[4/4] Exporting BEST-VAL checkpoint (epoch {best_epoch})...", flush=True)
    d4q4_path = model.export_d4q4_v2(OUT_REAL_DIR / "ds4_to_qwen4_ple_distill.d4q4")
    st_path = OUT_REAL_DIR / "ds4_to_qwen4_ple_distill.safetensors"
    save_safetensors({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(st_path))

    summary = {
        "device": str(device),
        "params": n_params,
        "hidden": args.hidden,
        "lr": args.lr,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "total_tokens": n_total,
        "train_tokens": n_train,
        "val_tokens": n_total - n_train,
        "unique_rows": u_counts,
        "extract_s": round(ext_s, 2),
        "train_s": round(tr_s, 2),
        "total_s": round(time.perf_counter() - t0, 2),
        "init_val": init_eval,
        "best_epoch": best_epoch,
        "best_val": best_eval,
        "d4q4_path": str(d4q4_path),
        "d4q4_bytes": d4q4_path.stat().st_size,
        "safetensors_path": str(st_path),
        "history": history,
    }
    (OUT_REAL_DIR / "train_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("REAL_TRAINING_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback
        OUT_REAL_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_REAL_DIR / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
