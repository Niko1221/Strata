"""Train RTX 5060 Ti (sm_120, cu135) Ridge Warm-Start + Residual SwiGLU Adapter
and export BOTH standard GGUF v3 (.gguf) and Hugging Face Safetensors (.safetensors)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"H:\Strata\tools\ds4_to_qwen4_engram")
sys.path.insert(0, r"C:\Users\downl\AppData\Local\Programs\Strata\control\tools\dsv41")
from pack_gguf import Gguf  # type: ignore[import-not-found]
from run_rtx5060ti_ridge_distill import (
    DEFAULT_QWEN4_GGUF,
    OUT_REAL_DIR,
    Qwen4PleTeacher,
    RidgeResidualMLP,
    eval_predictions,
    solve_ridge_gpu,
    subspace_kl,
)

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30
GGUF_ALIGN = 32


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf_v3(
    path: Path,
    kv_items: list[tuple[str, str, object]],
    tensors: list[tuple[str, torch.Tensor]],
) -> None:
    """Write a standard 32-byte aligned GGUF v3 file (F32 and BF16 tensors)."""
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_items))

    for key, kind, val in kv_items:
        header += _gguf_str(key)
        if kind == "str":
            header += struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str(str(val))
        elif kind == "u32":
            header += struct.pack("<II", GGUF_TYPE_UINT32, int(val))
        elif kind == "f32":
            header += struct.pack("<If", GGUF_TYPE_FLOAT32, float(val))
        else:
            raise ValueError(f"Unsupported KV kind: {kind}")

    blobs: list[bytes] = []
    rel_offset = 0
    for name, ten in tensors:
        t_cpu = ten.detach().cpu().contiguous()
        if t_cpu.dtype == torch.bfloat16:
            ggml_type = GGML_TYPE_BF16
            raw = t_cpu.view(torch.uint16).numpy().tobytes()
        elif t_cpu.dtype == torch.float32:
            ggml_type = GGML_TYPE_F32
            raw = t_cpu.numpy().tobytes()
        else:
            raise ValueError(f"Unsupported tensor dtype: {t_cpu.dtype}")

        # GGUF stores dimensions in ggml order (ne[0] = innermost / fastest-varying)
        dims_ggml = list(reversed(t_cpu.shape))
        header += _gguf_str(name)
        header += struct.pack("<I", len(dims_ggml))
        for d in dims_ggml:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", ggml_type, rel_offset)

        pad = (GGUF_ALIGN - (len(raw) % GGUF_ALIGN)) % GGUF_ALIGN
        blobs.append(raw + (b"\x00" * pad))
        rel_offset += len(raw) + pad

    pad_hdr = (GGUF_ALIGN - (len(header) % GGUF_ALIGN)) % GGUF_ALIGN
    header += b"\x00" * pad_hdr

    with path.open("wb") as fp:
        fp.write(header)
        for blob in blobs:
            fp.write(blob)


def write_safetensors(
    path: Path,
    tensors: list[tuple[str, torch.Tensor]],
    metadata: dict[str, str],
) -> None:
    """Write a standard Hugging Face .safetensors file (zero external dependencies)."""
    hdr: dict[str, object] = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    blobs: list[bytes] = []
    offset = 0
    for name, ten in tensors:
        t_cpu = ten.detach().cpu().contiguous()
        if t_cpu.dtype == torch.bfloat16:
            dtype_str = "BF16"
            raw = t_cpu.view(torch.uint16).numpy().tobytes()
        elif t_cpu.dtype == torch.float32:
            dtype_str = "F32"
            raw = t_cpu.numpy().tobytes()
        else:
            raise ValueError(f"Unsupported dtype: {t_cpu.dtype}")
        hdr[name] = {
            "dtype": dtype_str,
            "shape": list(t_cpu.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for blob in blobs:
            fp.write(blob)


def verify_safetensors_readback(path: Path, expected_tensors: list[tuple[str, torch.Tensor]]) -> None:
    with path.open("rb") as fp:
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        for name, ten in expected_tensors:
            info = hdr[name]
            assert info["shape"] == list(ten.shape), f"shape mismatch for {name}"
            s, e = info["data_offsets"]
            fp.seek(data_start + s)
            raw = fp.read(e - s)
            t_cpu = ten.detach().cpu().contiguous()
            exp_raw = (
                t_cpu.view(torch.uint16).numpy().tobytes()
                if t_cpu.dtype == torch.bfloat16
                else t_cpu.numpy().tobytes()
            )
            assert raw == exp_raw, f"byte mismatch in safetensors for {name}"


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    cache_path = OUT_REAL_DIR / "real_distill_cache_20k.npz"
    z = np.load(cache_path)
    e14_all = torch.from_numpy(z["e14"])
    q4_all = torch.from_numpy(z["q4"])
    n_total = len(q4_all)
    n_train = int(n_total * 0.9)

    q4_teacher = Qwen4PleTeacher(DEFAULT_QWEN4_GGUF)
    w_val = q4_teacher.load_bf16_matrix("blk.1.ple_value.weight", device).float()
    w_key = q4_teacher.load_bf16_matrix("blk.1.ple_key.weight", device).float()

    x_tr, y_tr = e14_all[:n_train], q4_all[:n_train]
    x_va, y_va = e14_all[n_train:], q4_all[n_train:]

    print("[1/3] Solving closed-form Ridge (lam=10000) on RTX 5060 Ti...", flush=True)
    sols, t_gram = solve_ridge_gpu(x_tr, y_tr, [10000.0], device)
    w_best, b_best = sols[10000.0]

    print("[2/3] Fine-tuning Ridge + Residual SwiGLU MLP (15 ep, BF16 AMP)...", flush=True)
    model = RidgeResidualMLP(w_best, b_best, hidden=512, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-2)
    epochs, bs = 15, 512
    total_steps = epochs * ((n_train + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * s / max(total_steps, 1)))
    )
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        for s in range(0, n_train, bs):
            idx = perm[s : s + bs]
            xb = x_tr[idx].to(device, dtype=torch.float32)
            yb = y_tr[idx].to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb)
                pv, tv = pred @ w_val.T, yb @ w_val.T
                pk, tk = pred @ w_key.T, yb @ w_key.T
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

    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(x_va), bs):
            xb = x_va[s : s + bs].to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds.append(model(xb).float().cpu())
    metrics = eval_predictions(torch.cat(preds, dim=0), y_va, w_val, w_key, device)
    print(f"      final metrics: {metrics}", flush=True)

    # Export tensors in canonical row-major layout:
    # ridge.weight: [6144, 2048] BF16 (so C++ cuBLAS col-major [2048, 6144] reads it directly!)
    export_tensors: list[tuple[str, torch.Tensor]] = [
        ("ridge.weight", model.w_ridge.to(torch.bfloat16)),
        ("ridge.bias", model.b_ridge.to(torch.float32)),
        ("mlp.norm.weight", model.norm.weight.to(torch.float32)),
        ("mlp.norm.bias", model.norm.bias.to(torch.float32)),
        ("mlp.fc1.weight", model.fc1.weight.to(torch.bfloat16)),
        ("mlp.fc1.bias", model.fc1.bias.to(torch.float32)),
        ("mlp.fc2.weight", model.fc2.weight.to(torch.bfloat16)),
        ("mlp.fc2.bias", model.fc2.bias.to(torch.float32)),
        ("mlp.res_scale", model.res_scale.detach().reshape(1).to(torch.float32)),
    ]

    gguf_path = OUT_REAL_DIR / "ds4_to_qwen4_ple_ridge.gguf"
    st_path = OUT_REAL_DIR / "ds4_to_qwen4_ple_ridge.safetensors"

    print(f"[3/3] Writing GGUF v3 ({gguf_path.name}) & Safetensors ({st_path.name})...", flush=True)
    kv_items = [
        ("general.architecture", "str", "strata_engram_bridge"),
        ("general.name", "str", "ds41214_l14_to_qwen4_35b_ple_ridge_mlp"),
        ("strata.engram.src_dim", "u32", 6144),
        ("strata.engram.dst_dim", "u32", 2048),
        ("strata.engram.hidden_dim", "u32", 512),
        ("strata.engram.ridge_lambda", "f32", 10000.0),
        ("strata.engram.kl_val", "f32", metrics["kl_val"]),
        ("strata.engram.cos_ple_val", "f32", metrics["cos_ple_val"]),
        ("strata.engram.cos_ple_key", "f32", metrics["cos_ple_key"]),
        ("strata.engram.cos_emb", "f32", metrics["cos_emb"]),
    ]
    write_gguf_v3(gguf_path, kv_items, export_tensors)
    write_safetensors(
        st_path,
        export_tensors,
        metadata={
            "architecture": "strata_engram_bridge",
            "source_model": "DeepSeek-V4.1-Flash-1214-L14-Q8_0",
            "target_model": "Qwen4-35B-A3B-Layer1-PLE",
            "kl_val": str(metrics["kl_val"]),
            "cos_ple_val": str(metrics["cos_ple_val"]),
            "cos_ple_key": str(metrics["cos_ple_key"]),
            "cos_emb": str(metrics["cos_emb"]),
        },
    )

    # Strict round-trip verification for BOTH GGUF v3 (via pack_gguf.Gguf) and Safetensors!
    g = Gguf(gguf_path)
    assert g.kv["general.architecture"] == "strata_engram_bridge"
    assert len(g.tensors) == len(export_tensors)
    verify_safetensors_readback(st_path, export_tensors)

    summary = {
        "gguf_path": str(gguf_path),
        "gguf_bytes": gguf_path.stat().st_size,
        "safetensors_path": str(st_path),
        "safetensors_bytes": st_path.stat().st_size,
        "n_tensors": len(export_tensors),
        "metrics": metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "verified_roundtrip": True,
    }
    (OUT_REAL_DIR / "export_gguf_safetensors_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"EXPORT_GGUF_SAFETENSORS_OK: gguf={summary['gguf_bytes']:,}B st={summary['safetensors_bytes']:,}B elapsed={summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
