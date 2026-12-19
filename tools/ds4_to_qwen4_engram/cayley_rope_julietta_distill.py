#!/usr/bin/env python3
"""
Dual-Tokenizer (transformers) + Cayley-Transform RoPE Alignment + Fast KL->0 Distillation
for DeepSeek-V4.1 (DSV41) Engram -> Qwen4 Layer-1 PLE.

Key features:
  1. Loads BOTH DeepSeek-V4.1 & Qwen4 tokenizers via `transformers` (`AutoTokenizer` with
     automatic `GPT2TokenizerFast(vocab_file, merges_file)` fallback for raw BPE dirs).
  2. Absorbs RoPE basis/phase/layout differences strictly on SO(d) via:
     (a) Exact 2x2 Givens/Cayley RoPE relative-phase pre-alignment:
         R(dtheta) = (I - t*J)(I + t*J)^{-1}, t = tan(dtheta / 2)
     (b) Learned Low-Rank Woodbury Cayley Transform Q(A) = (I - A)(I + A)^{-1} in SO(d):
         A = U V^T - V U^T = B J B^T  ==>  Q(A) x = x - 2 B (-J + B^T B)^{-1} B^T x
         Strictly orthogonal (Q^T Q = I, det Q = +1) at every training step in O(d*r + r^3).
  3. Supports BOTH full end-to-end training and lightweight `--freeze-ridge` CPU mode
     (trains Cayley SO(2048) + Residual SwiGLU directly on precomputed 2048-d Ridge outputs,
     then fuses W_ridge * R_rope^T * Q_cayley^T into a single inference matrix).
  4. Exports fused weights to BOTH standard GGUF v3 (.gguf) and Safetensors (.safetensors).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from typing import Any, Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Dual Tokenizer Loader via `transformers`
# ---------------------------------------------------------------------------
def load_tokenizer_transformers(path_or_repo: str) -> Any:
    """Load tokenizer via `transformers` (AutoTokenizer -> GPT2TokenizerFast fallback)."""
    from transformers import AutoTokenizer, GPT2TokenizerFast  # type: ignore

    try:
        return AutoTokenizer.from_pretrained(path_or_repo, trust_remote_code=True)
    except Exception:
        vocab_file = os.path.join(path_or_repo, "vocab.json")
        merges_file = os.path.join(path_or_repo, "merges.txt")
        if os.path.isfile(vocab_file) and os.path.isfile(merges_file):
            return GPT2TokenizerFast(vocab_file=vocab_file, merges_file=merges_file)
        raise


def load_dual_tokenizers(ds4_tok_path: str, qwen4_tok_path: str) -> Tuple[Any, Any]:
    return load_tokenizer_transformers(ds4_tok_path), load_tokenizer_transformers(qwen4_tok_path)


# ---------------------------------------------------------------------------
# 2. Exact Cayley Transform Math (Analytic 2x2 RoPE + Low-Rank Woodbury SO(d))
# ---------------------------------------------------------------------------
def rope_relative_phase_cayley_2x2(
    dim: int,
    theta_src: float = 10000.0,
    theta_dst: float = 1000000.0,
    pos_ref: float = 1.0,
    src_interleaved: bool = True,
    dst_interleaved: bool = False,
) -> np.ndarray:
    """
    Construct the exact orthogonal matrix R_rope in SO(dim) aligning src RoPE phase/layout
    to dst RoPE phase/layout via the 2x2 Cayley transform:
        t_k = tan((phi_dst_k - phi_src_k) / 2)
        C_k = (1 / (1 + t_k^2)) * [[1 - t_k^2, -2 t_k], [2 t_k, 1 - t_k^2]]
    plus exact pair-layout permutation (interleaved <-> split-half).
    """
    if dim % 2 != 0:
        raise ValueError(f"RoPE dim must be even, got {dim}")
    half = dim // 2
    idx = np.arange(half, dtype=np.float64)
    freq_src = 1.0 / (theta_src ** (2.0 * idx / dim))
    freq_dst = 1.0 / (theta_dst ** (2.0 * idx / dim))
    dphi = (freq_dst - freq_src) * pos_ref

    P_src = np.zeros((dim, dim), dtype=np.float64)
    P_dst = np.zeros((dim, dim), dtype=np.float64)
    for k in range(half):
        if src_interleaved:
            P_src[2 * k, 2 * k] = 1.0
            P_src[2 * k + 1, 2 * k + 1] = 1.0
        else:
            P_src[2 * k, k] = 1.0
            P_src[2 * k + 1, half + k] = 1.0
        if dst_interleaved:
            P_dst[2 * k, 2 * k] = 1.0
            P_dst[2 * k + 1, 2 * k + 1] = 1.0
        else:
            P_dst[k, 2 * k] = 1.0
            P_dst[half + k, 2 * k + 1] = 1.0

    C = np.zeros((dim, dim), dtype=np.float64)
    for k in range(half):
        ang = ((dphi[k] + math.pi) % (2.0 * math.pi)) - math.pi
        if abs(abs(ang) - math.pi) < 1e-12:
            c_val, s_val = -1.0, 0.0
        else:
            t = math.tan(0.5 * ang)
            inv = 1.0 / (1.0 + t * t)
            c_val = (1.0 - t * t) * inv
            s_val = (2.0 * t) * inv
        C[2 * k, 2 * k] = c_val
        C[2 * k, 2 * k + 1] = -s_val
        C[2 * k + 1, 2 * k] = s_val
        C[2 * k + 1, 2 * k + 1] = c_val

    return (P_dst @ C @ P_src).astype(np.float32)


def woodbury_cayley_apply_np(x: np.ndarray, U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Exact orthogonal Cayley transform Q(A) = (I - A)(I + A)^{-1} for skew-symmetric
    A = U V^T - V U^T = B J B^T, B = [U, V] in R^{d x 2r}, J = [[0, I], [-I, 0]].
    Row-batched x [N, d]: y = x @ Q(A)^T = x - 2 (x B M^{-T}) B^T, M = -J + B^T B.
    """
    d, r = U.shape
    B = np.concatenate([U, V], axis=1)
    M = B.T @ B
    M[:r, r:] -= np.eye(r, dtype=M.dtype)
    M[r:, :r] += np.eye(r, dtype=M.dtype)
    xb = x @ B
    z = np.linalg.solve(M, xb.T).T
    return x - 2.0 * (z @ B.T)


def woodbury_cayley_matrix_np(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Materialize dense Q(A) in SO(d) so row-vector y = x @ Q^T equals woodbury_cayley_apply_np(x, U, V)."""
    d, r = U.shape
    B = np.concatenate([U, V], axis=1)
    M = B.T @ B
    M[:r, r:] -= np.eye(r, dtype=M.dtype)
    M[r:, :r] += np.eye(r, dtype=M.dtype)
    invM_BT = np.linalg.solve(M, B.T)
    return np.eye(d, dtype=B.dtype) - 2.0 * (B @ invM_BT)


def infer_fused_np(x: np.ndarray, tensors: Dict[str, np.ndarray]) -> np.ndarray:
    """Reference zero-PyTorch inference using the exported fused tensors."""
    h = x.astype(np.float32) @ tensors["ridge.weight_fused_cayley"] + tensors["ridge.bias_fused_cayley"]
    fc1_w = tensors["mlp.fc1.weight"]  # [2*H, d_out]
    fc1_b = tensors["mlp.fc1.bias"]    # [2*H]
    half = fc1_w.shape[0] // 2
    g = h @ fc1_w[:half].T + fc1_b[:half]
    u = h @ fc1_w[half:].T + fc1_b[half:]
    silu_g = g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))
    res = (silu_g * u) @ tensors["mlp.fc2.weight"].T + tensors["mlp.fc2.bias"]
    return h + res


# ---------------------------------------------------------------------------
# 3. GGUF v3 + Safetensors Exporter
# ---------------------------------------------------------------------------
def _align32(n: int) -> int:
    return (n + 31) & ~31


def export_safetensors(path: str, tensors: Dict[str, np.ndarray], metadata: Dict[str, str]) -> int:
    header: Dict[str, Any] = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    chunks: List[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    return os.path.getsize(path)


def export_gguf_v3(path: str, tensors: Dict[str, np.ndarray], metadata: Dict[str, Any]) -> int:
    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_chunks: List[bytes] = []
    for k, v in metadata.items():
        if isinstance(v, bool):
            kv_chunks.append(pstr(k) + struct.pack("<IB", 7, 1 if v else 0))
        elif isinstance(v, int):
            kv_chunks.append(pstr(k) + struct.pack("<Ii", 5, v))
        elif isinstance(v, float):
            kv_chunks.append(pstr(k) + struct.pack("<If", 6, v))
        else:
            kv_chunks.append(pstr(k) + struct.pack("<I", 8) + pstr(str(v)))

    t_infos: List[bytes] = []
    t_blobs: List[bytes] = []
    cur_off = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        dims = list(reversed(a.shape))  # GGML stores ne[0] = innermost dim
        info = pstr(name) + struct.pack("<I", len(dims))
        for d_val in dims:
            info += struct.pack("<Q", int(d_val))
        info += struct.pack("<IQ", 0, cur_off)  # GGML_TYPE_F32 = 0
        t_infos.append(info)
        t_blobs.append(raw)
        cur_off = _align32(cur_off + len(raw))

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kv_chunks)))
        for c in kv_chunks:
            f.write(c)
        for info in t_infos:
            f.write(info)
        pos = f.tell()
        pad0 = _align32(pos) - pos
        if pad0:
            f.write(b"\x00" * pad0)
        for raw in t_blobs:
            f.write(raw)
            pad = _align32(len(raw)) - len(raw)
            if pad:
                f.write(b"\x00" * pad)
    return os.path.getsize(path)


# ---------------------------------------------------------------------------
# 4. Fast Distillation Engine (Ridge Warm-Start + Cayley SO(d) + Residual SwiGLU -> KL=0)
# ---------------------------------------------------------------------------
def distill_cayley_kl_zero(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    cayley_rank: int = 64,
    mlp_hidden: int = 512,
    max_epochs: int = 40,
    batch_size: int = 1024,
    lr: float = 3e-3,
    target_kl: float = 1e-4,
    ridge_lambda: float = 2000.0,
    temp: float = 1.0,
    theta_src: float = 10000.0,
    theta_dst: float = 1000000.0,
    device_str: str = "auto",
    freeze_ridge: bool = False,
    verbose: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Distill X -> Y using:
      1. Closed-form Cholesky Ridge warm-start (W_ridge, b_ridge)
      2. Analytic 2x2 RoPE Cayley pre-alignment R_rope in SO(d_out)
      3. Learned Low-Rank Woodbury Cayley orthogonal transform Q(A) in SO(d_out)
      4. Residual SwiGLU MLP trained with KL + MSE loss until KL <= target_kl or max_epochs.

    When `freeze_ridge=True` (lightweight CPU mode), H0 = X @ W_ridge + b_ridge is precomputed
    once in 2048-d, and only Cayley SO(2048) + Residual SwiGLU are optimized (10x faster on CPU),
    then fused back into W_fused = W_ridge @ Q_cayley^T.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t_start = time.perf_counter()
    if device_str == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_str)

    N_tr, d_in = X_train.shape
    d_out = Y_train.shape[1]

    # Step 1: Closed-form Cholesky Ridge warm-start
    t_r0 = time.perf_counter()
    Xt = torch.from_numpy(X_train.astype(np.float32)).to(dev)
    Yt = torch.from_numpy(Y_train.astype(np.float32)).to(dev)
    Xv = torch.from_numpy(X_val.astype(np.float32)).to(dev)
    Yv = torch.from_numpy(Y_val.astype(np.float32)).to(dev)

    x_mean = Xt.mean(dim=0, keepdim=True)
    y_mean = Yt.mean(dim=0, keepdim=True)
    Xc = Xt - x_mean
    Yc = Yt - y_mean
    gram = Xc.T @ Xc
    gram.diagonal().add_(ridge_lambda)
    rhs = Xc.T @ Yc
    L_chol, info = torch.linalg.cholesky_ex(gram)
    if int(info.item()) == 0:
        W_ridge = torch.cholesky_solve(rhs, L_chol)
    else:
        W_ridge = torch.linalg.solve(gram, rhs)
    b_ridge = (y_mean - x_mean @ W_ridge).squeeze(0)
    del gram, rhs, L_chol, Xc, Yc

    R_rope_np = rope_relative_phase_cayley_2x2(
        d_out, theta_src=theta_src, theta_dst=theta_dst, src_interleaved=True, dst_interleaved=False
    )
    R_rope = torch.from_numpy(R_rope_np).to(dev)

    W_init = W_ridge @ R_rope
    b_init = b_ridge @ R_rope

    if freeze_ridge:
        H0_tr = (Xt @ W_ridge + b_ridge).detach()
        H0_va = (Xv @ W_ridge + b_ridge).detach()
        del Xt, Xv

    if verbose:
        print(
            f"RIDGE_SOLVED dev={dev} freeze_ridge={freeze_ridge} d_in={d_in} d_out={d_out} "
            f"ridge_s={time.perf_counter() - t_r0:.2f}",
            flush=True,
        )

    class CayleySwiGLUDistiller(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if not freeze_ridge:
                self.W_lin = nn.Parameter(W_init.clone())
                self.b_lin = nn.Parameter(b_init.clone())
                self.register_buffer("R_rope_T", R_rope.T.contiguous())
            self.U = nn.Parameter(torch.zeros(d_out, cayley_rank, device=dev))
            self.V = nn.Parameter(torch.randn(d_out, cayley_rank, device=dev) * 1e-4)
            self.register_buffer("eye_r", torch.eye(cayley_rank, device=dev))
            self.fc1_gate = nn.Linear(d_out, mlp_hidden, bias=True, device=dev)
            self.fc1_up = nn.Linear(d_out, mlp_hidden, bias=True, device=dev)
            self.fc2 = nn.Linear(mlp_hidden, d_out, bias=True, device=dev)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def cayley_apply(self, h: torch.Tensor) -> torch.Tensor:
            B = torch.cat([self.U, self.V], dim=1)
            M = B.T @ B
            r = cayley_rank
            M[:r, r:] = M[:r, r:] - self.eye_r
            M[r:, :r] = M[r:, :r] + self.eye_r
            hb = h @ B
            z = torch.linalg.solve(M, hb.T).T
            return h - 2.0 * (z @ B.T)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            h0 = inp if freeze_ridge else (inp @ self.W_lin + self.b_lin) @ self.R_rope_T
            h_rot = self.cayley_apply(h0)
            res = self.fc2(F.silu(self.fc1_gate(h_rot)) * self.fc1_up(h_rot))
            return h_rot + res

    model = CayleySwiGLUDistiller()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs), eta_min=lr * 1e-2)

    X_tr_feed = H0_tr if freeze_ridge else Xt
    X_va_feed = H0_va if freeze_ridge else Xv

    # Precompute target softmax / log_softmax once (saves huge CPU time!)
    with torch.no_grad():
        P_tr = F.softmax(Yt / temp, dim=-1)
        LP_tr = F.log_softmax(Yt / temp, dim=-1)
        P_va = F.softmax(Yv / temp, dim=-1)
        LP_va = F.log_softmax(Yv / temp, dim=-1)

    def eval_kl_mse(x_in: torch.Tensor, y_in: torch.Tensor, p_prob: torch.Tensor, log_p: torch.Tensor) -> Tuple[float, float, float]:
        with torch.no_grad():
            pred = model(x_in)
            log_q = F.log_softmax(pred / temp, dim=-1)
            kl = float(torch.mean(torch.sum(p_prob * (log_p - log_q), dim=-1)).item())
            mse = float(F.mse_loss(pred, y_in).item())
            cos = float(F.cosine_similarity(pred, y_in, dim=-1).mean().item())
            return kl, mse, cos

    init_tr_kl, init_tr_mse, init_tr_cos = eval_kl_mse(X_tr_feed, Yt, P_tr, LP_tr)
    init_va_kl, init_va_mse, init_va_cos = eval_kl_mse(X_va_feed, Yv, P_va, LP_va)
    if verbose:
        print(
            f"EPOCH 0 (Ridge) train_kl={init_tr_kl:.6f} val_kl={init_va_kl:.6f} "
            f"val_mse={init_va_mse:.6f} val_cos={init_va_cos:.4f}",
            flush=True,
        )

    best_va_kl = init_va_kl
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history: List[Dict[str, Any]] = []

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=dev)
        for i in range(0, N_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr_feed[idx]
            yb = Yt[idx]
            pb = P_tr[idx]
            lpb = LP_tr[idx]
            pred = model(xb)
            log_q = F.log_softmax(pred / temp, dim=-1)
            kl_loss = torch.mean(torch.sum(pb * (lpb - log_q), dim=-1))
            mse_loss = F.mse_loss(pred, yb)
            loss = kl_loss + 0.25 * mse_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        tr_kl, tr_mse, tr_cos = eval_kl_mse(X_tr_feed, Yt, P_tr, LP_tr)
        va_kl, va_mse, va_cos = eval_kl_mse(X_va_feed, Yv, P_va, LP_va)
        if va_kl < best_va_kl:
            best_va_kl = va_kl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == max_epochs or tr_kl <= target_kl or va_kl <= target_kl:
            rec = {
                "epoch": ep,
                "train_kl": round(tr_kl, 6),
                "val_kl": round(va_kl, 6),
                "val_mse": round(va_mse, 6),
                "val_cos": round(va_cos, 4),
            }
            history.append(rec)
            if verbose:
                print(
                    f"EPOCH {ep:3d}/{max_epochs} train_kl={tr_kl:.6f} val_kl={va_kl:.6f} "
                    f"val_mse={va_mse:.6f} val_cos={va_cos:.4f} elapsed_s={time.perf_counter() - t_start:.1f}",
                    flush=True,
                )
        if tr_kl <= target_kl and va_kl <= target_kl:
            break

    model.load_state_dict(best_state)
    model.eval()
    final_tr_kl, final_tr_mse, final_tr_cos = eval_kl_mse(X_tr_feed, Yt, P_tr, LP_tr)
    final_va_kl, final_va_mse, final_va_cos = eval_kl_mse(X_va_feed, Yv, P_va, LP_va)

    U_np = model.U.detach().cpu().numpy().astype(np.float64)
    V_np = model.V.detach().cpu().numpy().astype(np.float64)
    Q_cayley = woodbury_cayley_matrix_np(U_np, V_np)
    ortho_err = float(np.max(np.abs(Q_cayley.T @ Q_cayley - np.eye(d_out))))

    if freeze_ridge:
        W_lin_np = W_init.detach().cpu().numpy().astype(np.float64)
        b_lin_np = b_init.detach().cpu().numpy().astype(np.float64)
    else:
        W_lin_np = model.W_lin.detach().cpu().numpy().astype(np.float64)
        b_lin_np = model.b_lin.detach().cpu().numpy().astype(np.float64)

    R_total_T = R_rope_np.astype(np.float64).T @ Q_cayley.T
    W_fused = (W_lin_np @ R_total_T).astype(np.float32)
    b_fused = (b_lin_np @ R_total_T).astype(np.float32)

    fc1_w = np.concatenate([
        model.fc1_gate.weight.detach().cpu().numpy(),
        model.fc1_up.weight.detach().cpu().numpy(),
    ], axis=0).astype(np.float32)
    fc1_b = np.concatenate([
        model.fc1_gate.bias.detach().cpu().numpy(),
        model.fc1_up.bias.detach().cpu().numpy(),
    ], axis=0).astype(np.float32)
    fc2_w = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
    fc2_b = model.fc2.bias.detach().cpu().numpy().astype(np.float32)

    tensors = {
        "ridge.weight_fused_cayley": W_fused,
        "ridge.bias_fused_cayley": b_fused,
        "cayley.U": U_np.astype(np.float32),
        "cayley.V": V_np.astype(np.float32),
        "cayley.R_rope": R_rope_np.astype(np.float32),
        "mlp.fc1.weight": fc1_w,
        "mlp.fc1.bias": fc1_b,
        "mlp.fc2.weight": fc2_w,
        "mlp.fc2.bias": fc2_b,
    }
    # Adversarial fused-weight parity check on validation subset
    with torch.no_grad():
        pred_model_va = model(X_va_feed[:64]).detach().cpu().numpy()
    pred_fused_va = infer_fused_np(X_val[:64], tensors)
    fused_parity_max_err = float(np.max(np.abs(pred_model_va - pred_fused_va)))

    report = {
        "device": str(dev),
        "freeze_ridge": freeze_ridge,
        "d_in": d_in,
        "d_out": d_out,
        "cayley_rank": cayley_rank,
        "mlp_hidden": mlp_hidden,
        "cayley_ortho_max_err": ortho_err,
        "fused_parity_max_err": fused_parity_max_err,
        "init_train_kl": init_tr_kl,
        "init_val_kl": init_va_kl,
        "final_train_kl": final_tr_kl,
        "final_val_kl": final_va_kl,
        "final_val_mse": final_va_mse,
        "final_val_cos": final_va_cos,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "history": history,
    }
    return tensors, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds4-tok", default=r"H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\hakua-ds4\tokenizer")
    ap.add_argument("--qwen4-tok", default=r"H:\Strata\models\huihui-qwen4-jp-iq4nl\pack\tokenizer")
    ap.add_argument("--cache-npz", default=r"H:\Strata\tools\ds4_to_qwen4_engram\out_real\real_distill_cache_20k.npz")
    ap.add_argument("--out-prefix", default=r"H:\Strata\tools\ds4_to_qwen4_engram\out_real\ds4_to_qwen4_cayley_rope")
    ap.add_argument("--feature", choices=["e14", "e1_e14"], default="e14")
    ap.add_argument("--cayley-rank", type=int, default=64)
    ap.add_argument("--mlp-hidden", type=int, default=512)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ridge-lambda", type=float, default=2000.0)
    ap.add_argument("--target-kl", type=float, default=1e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--freeze-ridge", action="store_true")
    args = ap.parse_args()

    ds4_tok, q4_tok = load_dual_tokenizers(args.ds4_tok, args.qwen4_tok)
    print(f"TOKENIZERS_LOADED ds4_vocab={len(ds4_tok)} qwen4_vocab={len(q4_tok)}", flush=True)

    z = np.load(args.cache_npz)
    if args.feature == "e1_e14" and "e1" in z and "e14" in z:
        X = np.concatenate([z["e1"], z["e14"]], axis=1).astype(np.float32)
    else:
        X = z["e14"].astype(np.float32)
    Y = z["q4"].astype(np.float32)
    n_val = max(1, int(len(X) * 0.1))
    X_tr, Y_tr = X[:-n_val], Y[:-n_val]
    X_va, Y_va = X[-n_val:], Y[-n_val:]

    tensors, report = distill_cayley_kl_zero(
        X_tr, Y_tr, X_va, Y_va,
        cayley_rank=args.cayley_rank,
        mlp_hidden=args.mlp_hidden,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        ridge_lambda=args.ridge_lambda,
        target_kl=args.target_kl,
        device_str=args.device,
        freeze_ridge=args.freeze_ridge,
    )
    meta = {
        "general.architecture": "strata_ds4_to_qwen4_cayley_rope",
        "engram.ds4_vocab": len(ds4_tok),
        "engram.qwen4_vocab": len(q4_tok),
        "engram.cayley_rank": args.cayley_rank,
        "engram.freeze_ridge": args.freeze_ridge,
        "engram.final_val_kl": float(report["final_val_kl"]),
        "engram.final_train_kl": float(report["final_train_kl"]),
        "engram.cayley_ortho_err": float(report["cayley_ortho_max_err"]),
        "engram.fused_parity_err": float(report["fused_parity_max_err"]),
    }
    gguf_path = args.out_prefix + ".gguf"
    st_path = args.out_prefix + ".safetensors"
    rep_path = args.out_prefix + "_report.json"
    gguf_sz = export_gguf_v3(gguf_path, tensors, meta)
    st_sz = export_safetensors(st_path, tensors, {k: str(v) for k, v in meta.items()})
    report["gguf_path"] = gguf_path
    report["gguf_bytes"] = gguf_sz
    report["safetensors_path"] = st_path
    report["safetensors_bytes"] = st_sz
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        f"CAYLEY_DISTILL_OK val_kl={report['final_val_kl']:.6f} train_kl={report['final_train_kl']:.6f} "
        f"val_cos={report['final_val_cos']:.4f} ortho_err={report['cayley_ortho_max_err']:.2e} "
        f"fused_err={report['fused_parity_max_err']:.2e} gguf_bytes={gguf_sz} st_bytes={st_sz}",
        flush=True,
    )


if __name__ == "__main__":
    main()
