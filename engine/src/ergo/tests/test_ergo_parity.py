#!/usr/bin/env python3
"""End-to-end numerical parity and 12 GB VRAM verification for strata-ergo (Amazon-FMR/Ergo).

Generates a multi-shard Mini-Ergo MXFP4 safetensors checkpoint with the exact Amazon-FMR/Ergo
tensor schema (transposed gate/shared projections, OCP MXFP4 E2M1+UE8M0 routed experts, per-expert
RMSNorm, residual gates, 3:1 SWA+RoPE / Global NoPE attention) and verifies:
  1. Independent NumPy ground-truth forward pass vs strata-ergo --cpu
  2. strata-ergo --cpu vs strata-ergo CUDA (FP16 KV and FP8 KV)
  3. Full 1.1T-scale CUDA VRAM budget compliance (<= 11.0 GiB on 12 GB budget)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("test_ergo_parity")

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> 16) & 1
    u32_rounded = u32 + np.uint32(0x7FFF) + lsb
    return (u32_rounded >> 16).astype(np.uint16)


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def ue8m0_to_f32(e: np.ndarray) -> np.ndarray:
    u32 = e.astype(np.uint32) << np.uint32(23)
    out = u32.view(np.float32)
    out = np.where(e == 255, 0.0, out)
    out = np.where(e == 0, np.float32(2.0**-127), out)
    return out


def quantize_mxfp4(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [..., cols] float32 (cols % 32 == 0) into OCP MXFP4 (packed U8, UE8M0 scale U8)."""
    orig_shape = mat.shape
    cols = orig_shape[-1]
    assert cols % 32 == 0
    flat = mat.reshape(-1, cols // 32, 32).astype(np.float32)
    amax = np.max(np.abs(flat), axis=-1)
    desired = np.maximum(amax / 6.0, 1e-30)
    exp_i = np.clip(np.ceil(np.log2(desired)).astype(np.int32) + 127, 1, 254)
    exp_u8 = np.where(amax > 0.0, exp_i, 127).astype(np.uint8)
    scale = ue8m0_to_f32(exp_u8)[..., None]
    scaled = flat / scale

    sign = (scaled < 0.0).astype(np.uint8) << 3
    a = np.abs(scaled)
    code = np.zeros_like(sign)
    code = np.where(a >= 0.25, 1, code)
    code = np.where(a >= 0.75, 2, code)
    code = np.where(a >= 1.25, 3, code)
    code = np.where(a >= 1.75, 4, code)
    code = np.where(a >= 2.50, 5, code)
    code = np.where(a >= 3.50, 6, code)
    code = np.where(a >= 5.00, 7, code)
    nib = (sign | code).reshape(-1, cols // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).astype(np.uint8)
    return packed.reshape(*orig_shape[:-1], cols // 2), exp_u8.reshape(*orig_shape[:-1], cols // 32)


def dequantize_mxfp4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    orig_shape = packed.shape
    cols = orig_shape[-1] * 2
    p = packed.reshape(-1, cols // 32, 16)
    lo = E2M1_LUT[p & 0x0F]
    hi = E2M1_LUT[(p >> 4) & 0x0F]
    vals = np.empty((p.shape[0], cols // 32, 32), dtype=np.float32)
    vals[..., 0::2] = lo
    vals[..., 1::2] = hi
    sc = ue8m0_to_f32(scales.reshape(-1, cols // 32))[..., None]
    return (vals * sc).reshape(*orig_shape[:-1], cols)


def write_safetensors(path: Path, tensors: Dict[str, Tuple[str, np.ndarray]]) -> None:
    header: Dict[str, object] = {}
    blobs: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype_str, arr = tensors[name]
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(ms + eps)).astype(np.float32)) * w


def apply_rope_neox(x: np.ndarray, pos: int, theta: float) -> np.ndarray:
    # x: [n_heads, head_dim]
    hd = x.shape[-1]
    half = hd // 2
    idx = np.arange(half, dtype=np.float64)
    freqs = 1.0 / (theta ** (2.0 * idx / hd))
    ang = pos * freqs
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    x0 = x[..., :half]
    x1 = x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


def residual_gate(branch: np.ndarray, post_norm_w: np.ndarray, res_w: np.ndarray, residual: np.ndarray, eps: float) -> np.ndarray:
    wd = res_w.astype(np.float64)
    sig = 1.0 / (1.0 + np.exp(-wd))
    sp = np.where(wd > 20.0, wd, np.log1p(np.exp(wd)))
    branch_scale = sig.astype(np.float32)
    resid_scale = (np.sqrt(1.0 + sig) * np.exp(-0.5 * sp)).astype(np.float32)
    return rmsnorm(branch, post_norm_w * branch_scale, eps) + residual * resid_scale


def generate_mini_ergo(out_dir: Path, seed: int = 42) -> Tuple[dict, Dict[str, Tuple[str, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    cfg = {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "first_dense_intermediate_size": 256,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "head_dim": 32,
        "hidden_size": 128,
        "intermediate_size": 64,
        "local_attention_window": 4,
        "max_position_embeddings": 1024,
        "model_flavor": "mini-test",
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_intermediate_size": 64,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": math.sqrt(4.0),
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 4,
        "num_dense_blocks": 1,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "quantization_config": {"quant_method": "mxfp4"},
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 128,
        "source_tp_size": 1,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 256,
    }

    H = cfg["hidden_size"]
    V = cfg["vocab_size"]
    Q = cfg["num_attention_heads"] * cfg["head_dim"]
    KV = cfg["num_key_value_heads"] * cfg["head_dim"]
    QKV = Q + 2 * KV
    HD = cfg["head_dim"]
    E = cfg["num_experts"]
    I_d = cfg["first_dense_intermediate_size"]
    I_m = cfg["moe_intermediate_size"]
    SH = cfg["shared_intermediate_size"]

    def rand_f32(shape, scale=0.1):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def rand_bf16(shape, scale=0.05):
        return f32_to_bf16_u16(rand_f32(shape, scale))

    all_t: Dict[str, Tuple[str, np.ndarray]] = {}
    all_t["tok_embeddings.weight"] = ("F32", rand_f32((V, H), 0.2))
    all_t["norm.weight"] = ("F32", 1.0 + rand_f32((H,), 0.05))
    all_t["output.weight"] = ("BF16", rand_bf16((V, H), 0.05))

    for il in range(cfg["num_hidden_layers"]):
        p = f"layers.{il}."
        all_t[p + "attention_norm.weight"] = ("F32", 1.0 + rand_f32((H,), 0.05))
        all_t[p + "attention.wqkv.weight"] = ("BF16", rand_bf16((QKV, H), 0.05))
        all_t[p + "attention.q_norm.weight"] = ("F32", 1.0 + rand_f32((HD,), 0.05))
        all_t[p + "attention.k_norm.weight"] = ("F32", 1.0 + rand_f32((HD,), 0.05))
        all_t[p + "attention.wo.weight"] = ("BF16", rand_bf16((H, Q), 0.05))
        all_t[p + "post_attention_norm.weight"] = ("F32", 1.0 + rand_f32((H,), 0.05))
        all_t[p + "post_attention_residual.scale"] = ("F32", rand_f32((H,), 0.5))
        all_t[p + "ffn_norm.weight"] = ("F32", 1.0 + rand_f32((H,), 0.05))
        all_t[p + "post_ffn_norm.weight"] = ("F32", 1.0 + rand_f32((H,), 0.05))
        all_t[p + "post_ffn_residual.scale"] = ("F32", rand_f32((H,), 0.5))

        if il < cfg["num_dense_blocks"]:
            all_t[p + "feed_forward.up.weight"] = ("BF16", rand_bf16((I_d, H), 0.05))
            all_t[p + "feed_forward.down.weight"] = ("BF16", rand_bf16((H, I_d), 0.05))
        else:
            # Stored as [in, out] per Amazon-FMR/Ergo checkpoint convention
            all_t[p + "feed_forward.gate_kernel"] = ("BF16", rand_bf16((H, E), 0.1))
            all_t[p + "feed_forward.router_bias"] = ("F32", rand_f32((E,), 0.2))
            all_t[p + "feed_forward.shared_up_proj"] = ("BF16", rand_bf16((H, SH), 0.05))
            all_t[p + "feed_forward.shared_down_proj"] = ("BF16", rand_bf16((SH, H), 0.05))
            all_t[p + "feed_forward.shared_expert_output_norm.scale"] = ("F32", 1.0 + rand_f32((H,), 0.05))
            all_t[p + "feed_forward.expert_output_norm.scale"] = ("F32", 1.0 + rand_f32((E, H), 0.05))

            up_p, up_s = quantize_mxfp4(rand_f32((E, I_m, H), 0.1))
            dn_p, dn_s = quantize_mxfp4(rand_f32((E, H, I_m), 0.1))
            all_t[p + "feed_forward.up_proj"] = ("U8", up_p)
            all_t[p + "feed_forward.up_proj_scale"] = ("U8", up_s)
            all_t[p + "feed_forward.down_proj"] = ("U8", dn_p)
            all_t[p + "feed_forward.down_proj_scale"] = ("U8", dn_s)

    # Split across 2 shards to exercise multi-shard model.safetensors.index.json loading
    shard1, shard2 = {}, {}
    weight_map = {}
    for k, v in all_t.items():
        if k.startswith(("layers.2.", "layers.3.")):
            shard2[k] = v
            weight_map[k] = "model-00002-of-00002.safetensors"
        else:
            shard1[k] = v
            weight_map[k] = "model-00001-of-00002.safetensors"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    write_safetensors(out_dir / "model-00001-of-00002.safetensors", shard1)
    write_safetensors(out_dir / "model-00002-of-00002.safetensors", shard2)
    return cfg, all_t


def numpy_ergo_forward(cfg: dict, tensors: Dict[str, Tuple[str, np.ndarray]], token_ids: List[int]) -> np.ndarray:
    H = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    NH = cfg["num_attention_heads"]
    NKV = cfg["num_key_value_heads"]
    HD = cfg["head_dim"]
    GRP = NH // NKV
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    swa_win = cfg["local_attention_window"]
    every_n = cfg["global_attention_every_n_layers"]

    kv_k: List[List[np.ndarray]] = [[] for _ in range(L)]
    kv_v: List[List[np.ndarray]] = [[] for _ in range(L)]

    def get_f32(name: str) -> np.ndarray:
        dt, arr = tensors[name]
        return bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)

    emb_table = get_f32("tok_embeddings.weight")
    logits = np.zeros(cfg["vocab_size"], dtype=np.float32)

    for pos, tid in enumerate(token_ids):
        x = emb_table[tid].copy()
        for il in range(L):
            p = f"layers.{il}."
            cur = rmsnorm(x, get_f32(p + "attention_norm.weight"), eps)
            qkv = get_f32(p + "attention.wqkv.weight") @ cur
            q = qkv[: NH * HD].reshape(NH, HD)
            k = qkv[NH * HD : NH * HD + NKV * HD].reshape(NKV, HD)
            v = qkv[NH * HD + NKV * HD :].reshape(NKV, HD)

            q = rmsnorm(q, get_f32(p + "attention.q_norm.weight"), eps)
            k = rmsnorm(k, get_f32(p + "attention.k_norm.weight"), eps)

            is_swa = ((il + 1) % every_n) != 0
            if is_swa:
                q = apply_rope_neox(q, pos, theta)
                k = apply_rope_neox(k, pos, theta)

            kv_k[il].append(k)
            kv_v[il].append(v)

            start_p = max(0, pos - swa_win + 1) if is_swa else 0
            k_seq = np.stack(kv_k[il][start_p : pos + 1], axis=0)  # [T, NKV, HD]
            v_seq = np.stack(kv_v[il][start_p : pos + 1], axis=0)

            attn_out = np.zeros((NH, HD), dtype=np.float32)
            scale = 1.0 / math.sqrt(HD)
            for h in range(NH):
                kvh = h // GRP
                sc = (k_seq[:, kvh, :] @ q[h]) * scale
                sc = sc - np.max(sc)
                w = np.exp(sc)
                w = w / np.sum(w)
                attn_out[h] = w @ v_seq[:, kvh, :]

            branch = get_f32(p + "attention.wo.weight") @ attn_out.reshape(-1)
            ffn_inp = residual_gate(
                branch,
                get_f32(p + "post_attention_norm.weight"),
                get_f32(p + "post_attention_residual.scale"),
                x,
                eps,
            )

            cur = rmsnorm(ffn_inp, get_f32(p + "ffn_norm.weight"), eps)
            if il < cfg["num_dense_blocks"]:
                hid = np.maximum(0.0, get_f32(p + "feed_forward.up.weight") @ cur) ** 2
                ffn_out = get_f32(p + "feed_forward.down.weight") @ hid
            else:
                gate_w = get_f32(p + "feed_forward.gate_kernel").T  # [E, H]
                rbias = get_f32(p + "feed_forward.router_bias")
                rlogits = gate_w @ cur
                rscores = 1.0 / (1.0 + np.exp(-rlogits))
                K = cfg["num_experts_per_tok"]
                top_idx = np.argsort(-(rscores + rbias))[:K]
                top_w = rscores[top_idx]
                top_w = (top_w / np.sum(top_w)) * cfg["moe_routed_scaling_factor"]

                up_p = tensors[p + "feed_forward.up_proj"][1]
                up_s = tensors[p + "feed_forward.up_proj_scale"][1]
                dn_p = tensors[p + "feed_forward.down_proj"][1]
                dn_s = tensors[p + "feed_forward.down_proj_scale"][1]
                exp_norms = get_f32(p + "feed_forward.expert_output_norm.scale")

                ffn_out = np.zeros(H, dtype=np.float32)
                for idx_k, eid in enumerate(top_idx):
                    wu = dequantize_mxfp4(up_p[eid], up_s[eid])
                    wd = dequantize_mxfp4(dn_p[eid], dn_s[eid])
                    eh = np.maximum(0.0, wu @ cur) ** 2
                    eo = wd @ eh
                    eo = rmsnorm(eo, exp_norms[eid], eps)
                    ffn_out += top_w[idx_k] * eo

                sh_up = get_f32(p + "feed_forward.shared_up_proj").T
                sh_dn = get_f32(p + "feed_forward.shared_down_proj").T
                sh_h = np.maximum(0.0, sh_up @ cur) ** 2
                sh_o = rmsnorm(sh_dn @ sh_h, get_f32(p + "feed_forward.shared_expert_output_norm.scale"), eps)
                ffn_out += sh_o

            x = residual_gate(
                ffn_out,
                get_f32(p + "post_ffn_norm.weight"),
                get_f32(p + "post_ffn_residual.scale"),
                ffn_inp,
                eps,
            )

        x = rmsnorm(x, get_f32("norm.weight"), eps)
        logits = get_f32("output.weight") @ x
    return logits


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0.0 else 0.0


def run_cmd(cmd: List[str]) -> str:
    LOGGER.info("Running: %s", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        LOGGER.error("STDOUT:\n%s", res.stdout)
        LOGGER.error("STDERR:\n%s", res.stderr)
        raise RuntimeError(f"Command failed with rc={res.returncode}: {' '.join(cmd)}")
    return res.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", required=True, help="Path to strata-ergo executable")
    parser.add_argument("--skip-cuda", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    exe = str(Path(args.bin).resolve())

    # 1. Built-in C++ self-tests
    out = run_cmd([exe, "--self-test"])
    LOGGER.info("Self-test output:\n%s", out.strip())

    # 2. Multi-shard Mini-Ergo MXFP4 numerical parity test (6 tokens -> exercises SWA-4 eviction + Global NoPE)
    tokens = [2, 17, 42, 99, 13, 201]
    tok_arg = ",".join(str(t) for t in tokens)

    with tempfile.TemporaryDirectory(prefix="strata_ergo_test_") as td:
        tdir = Path(td)
        model_dir = tdir / "mini_ergo"
        cfg, tensors = generate_mini_ergo(model_dir)
        ref_logits = numpy_ergo_forward(cfg, tensors, tokens)
        ref_top1 = int(np.argmax(ref_logits))
        LOGGER.info("NumPy reference top-1 token=%d (logit=%.6f)", ref_top1, float(ref_logits[ref_top1]))

        # CPU parity
        cpu_dump = tdir / "cpu_logits.bin"
        run_cmd([exe, "--model", str(model_dir), "--tokens", tok_arg, "--cpu", "--ctx", "64", "--dump-logits", str(cpu_dump)])
        cpu_logits = np.fromfile(cpu_dump, dtype=np.float32)
        cos_cpu = cosine_sim(ref_logits, cpu_logits)
        max_cpu = float(np.max(np.abs(ref_logits - cpu_logits)))
        cpu_top1 = int(np.argmax(cpu_logits))
        LOGGER.info("NumPy vs CPU: cosine=%.7f max_abs=%.6e top1=%d (ref=%d)", cos_cpu, max_cpu, cpu_top1, ref_top1)
        assert cos_cpu > 0.99999 and max_cpu < 1e-3 and cpu_top1 == ref_top1, "CPU parity failed!"

        if not args.skip_cuda:
            for kv_dtype, cos_thresh in [("fp16", 0.9999), ("fp8", 0.995)]:
                gpu_dump = tdir / f"gpu_{kv_dtype}_logits.bin"
                gpu_out = run_cmd([
                    exe, "--model", str(model_dir), "--tokens", tok_arg,
                    "--device", str(args.device), "--ctx", "64",
                    "--kv-dtype", kv_dtype, "--vram-budget-mib", "11264",
                    "--dump-logits", str(gpu_dump),
                ])
                LOGGER.info("CUDA (%s) output:\n%s", kv_dtype, gpu_out.strip())
                gpu_logits = np.fromfile(gpu_dump, dtype=np.float32)
                cos_g = cosine_sim(ref_logits, gpu_logits)
                max_g = float(np.max(np.abs(ref_logits - gpu_logits)))
                g_top1 = int(np.argmax(gpu_logits))
                LOGGER.info("NumPy vs CUDA(%s): cosine=%.7f max_abs=%.6e top1=%d (ref=%d)", kv_dtype, cos_g, max_g, g_top1, ref_top1)
                assert cos_g > cos_thresh and g_top1 == ref_top1, f"CUDA({kv_dtype}) parity failed!"

            # 3. Full 1.1T-scale 12 GB VRAM real GPU allocation & kernel benchmark
            bench_out = run_cmd([
                exe, "--bench-full-scale",
                "--device", str(args.device),
                "--vram-budget-mib", "11264",
                "--ctx", "32768",
                "--kv-dtype", "fp8",
            ])
            LOGGER.info("Full 1.1T-scale 12 GB VRAM benchmark:\n%s", bench_out.strip())
            assert "PASS (STRICTLY WITHIN VRAM BUDGET)" in bench_out, "Full-scale 12 GB VRAM check failed!"

    LOGGER.info("ALL ERGO PARITY & 12 GB VRAM TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
