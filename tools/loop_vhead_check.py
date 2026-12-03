#!/usr/bin/env python3
"""tools/loop_vhead_check.py - which GDN value-head order a looped-Qwen LoRA needs on the llama.cpp GGUF.

    python tools/loop_vhead_check.py --cache DIR       (needs numpy; downloads about 200 MB by HTTP range)

Reads layer 16's GDN tensors from a pinned Unsloth UD-IQ4_XS GGUF (shard 3: Q8_0 / F32), the same tensors from the
original BF16 checkpoint, and both published adapters' core_steps.0 LoRAs. It then
  A. checks that the GGUF holds value heads TILED (llama.cpp's _reorder_v_heads), the F32 tensors exactly;
  B. runs one GDN layer over 12 random tokens: the HF math (grouped heads, LoRA as trained) against the engine's
     (tiled weights, key head v % HK) with the LoRA reordered (loop_adapter.cu's default) and as-is
     (STRATA_LOOP_VHEAD_ORDER=asis, the upload before the fix);
  C. checks the map in loop_adapter.cu's vhead_reorder() against the converter's permutation.
See docs/LOOPED_ADAPTER.md, "GDN value-head order".
"""
import argparse
import sys, json, struct, pathlib, urllib.request
import warnings
import numpy as np
# numpy 2.0 on macOS Accelerate flags finite matmuls as overflow / divide by zero; every result here is finite
warnings.filterwarnings("ignore", message=".*encountered in matmul")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "terminal" / "tools"))
from gguf_reader import GGUFFile
ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); OUT = pathlib.Path(ap.parse_args().cache)
OUT.mkdir(parents=True, exist_ok=True)
def rng(url, a, b):  # inclusive-exclusive
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b-1}", "User-Agent": "range-fetch"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = r.read()
    assert len(d) == b - a, (url, a, b, len(d)); return d
# --- GGUF shard 3
GU = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/766911a6b7369840a91dbcd95f9f997acaab6cd6/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf"
head = OUT / "shard3.head"
if not head.exists(): head.write_bytes(rng(GU, 0, 16 << 20))   # the header (54 KB) and then some
g = GGUFFile(head); ts = {t.name: t for t in (g.tensors if isinstance(g.tensors, list) else g.tensors.values())}
def q8_0(raw, n):
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    q = blk[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)[:n]
need = not (OUT / "titus.out_proj.lora_b.npy").exists()
for n in [] if not need else ["attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_a", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight"]:
    t = ts["blk.16." + n]; ne = t.shape; cnt = int(np.prod(ne))
    nb = cnt * 4 if t.type_name == "F32" else cnt // 32 * 34
    raw = rng(GU, g.data_start + t.offset, g.data_start + t.offset + nb)
    arr = np.frombuffer(raw, dtype=np.float32).copy() if t.type_name == "F32" else q8_0(raw, cnt)
    arr = arr.reshape(list(reversed(ne)))   # ggml ne0 is the fastest axis -> numpy [rows, cols]
    np.save(OUT / f"gguf.{n}.npy", arr); print("gguf", n, arr.shape)
# --- HF BF16 shard 49
HU = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d43b917e7706784d8bb445c9af86a3540/model-00049-of-00131.safetensors"
if need: hl = struct.unpack("<Q", rng(HU, 0, 8))[0]; hdr = json.loads(rng(HU, 8, 8 + hl)); base = 8 + hl
for n in [] if not need else ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "out_proj.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight"]:
    e = hdr["model.language_model.layers.16.linear_attn." + n]; a, b = e["data_offsets"]
    raw = rng(HU, base + a, base + b)
    if e["dtype"] == "BF16":
        arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif e["dtype"] == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    else: raise SystemExit("dtype " + e["dtype"])
    arr = arr.reshape(e["shape"]); np.save(OUT / f"hf.{n}.npy", arr); print("hf", n, e["dtype"], arr.shape)
# --- adapters, core_steps.0 (= layer 16, pass 0)
for who, repo in [] if not need else [("alesha", "alesha-pro"), ("titus", "sliderforthewin")]:
    AU = f"https://huggingface.co/{repo}/Looped-Qwen3.8-Flash-Next/resolve/main/ckpt_final.safetensors"
    hl = struct.unpack("<Q", rng(AU, 0, 8))[0]; hdr = json.loads(rng(AU, 8, 8 + hl)); base = 8 + hl
    for k, e in hdr.items():
        if k.startswith("core_steps.0.layer.linear_attn."):
            a, b = e["data_offsets"]; assert e["dtype"] == "F32"
            arr = np.frombuffer(rng(AU, base + a, base + b), dtype=np.float32).reshape(e["shape"])
            np.save(OUT / f"{who}.{k[len('core_steps.0.layer.linear_attn.'):]}.npy", arr)
    print(who, "ok", json.dumps(hdr.get("__metadata__", {}))[:200])

D = OUT; L = lambda n: np.load(D / f"{n}.npy").astype(np.float64)
HK, HV, S, H = 16, 48, 128, 2560; R = HV // HK; KD = HK * S
# converter permutation (conversion/qwen.py _reorder_v_heads): tiled slot t = r*HK + k holds HF grouped head k*R + r
perm = np.arange(HV).reshape(HK, R).T.reshape(-1)            # perm[t] = HF head at tiled slot t
def rows(m, hd, off=0):                                     # reorder a head-blocked row range, HF -> tiled
    idx = (perm[:, None] * hd + np.arange(hd)).reshape(-1) + off
    out = m.copy(); out[off:off + HV * hd] = m[idx]; return out
def corr(a, b): a, b = a.ravel(), b.ravel(); return float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))
print("== A. Is the GGUF tiled? (exact F32 tensors and Q8_0 correlation, layer 16)")
dt_h, dt_g = L("hf.dt_bias"), L("gguf.ssm_dt.bias")
print(f"  ssm_dt.bias  max|g - hf|      as-is {np.abs(dt_g - dt_h).max():.3e}   tiled {np.abs(dt_g - dt_h[perm]).max():.3e}")
a_h, a_g = -np.exp(L("hf.A_log")), L("gguf.ssm_a")
print(f"  ssm_a        max|g + exp(A)|  as-is {np.abs(a_g - a_h).max():.3e}   tiled {np.abs(a_g - a_h[perm]).max():.3e}")
for g, h in [("ssm_alpha.weight", "in_proj_a.weight"), ("ssm_beta.weight", "in_proj_b.weight")]:
    G, Hh = L("gguf." + g), L("hf." + h)
    print(f"  {g:17s}max|g - hf|      as-is {np.abs(G - Hh).max():.3e}   tiled {np.abs(G - Hh[perm]).max():.3e}")
Z_g, Z_h = L("gguf.attn_gate.weight"), L("hf.in_proj_z.weight")
print(f"  attn_gate (z) Q8_0 corr       as-is {corr(Z_g, Z_h):.4f}   tiled {corr(Z_g, rows(Z_h, S)):.4f}")
Q_g, Q_h = L("gguf.attn_qkv.weight"), L("hf.in_proj_qkv.weight")
print(f"  attn_qkv V    Q8_0 corr       as-is {corr(Q_g[2*KD:], Q_h[2*KD:]):.4f}   tiled {corr(Q_g[2*KD:], rows(Q_h, S, 2*KD)[2*KD:]):.4f}  (q,k rows: {corr(Q_g[:2*KD], Q_h[:2*KD]):.4f})")
O_g, O_h = L("gguf.ssm_out.weight"), L("hf.out_proj.weight")
print(f"  ssm_out cols  Q8_0 corr       as-is {corr(O_g, O_h):.4f}   tiled {corr(O_g, rows(O_h.T, S).T):.4f}")

print("== B. One GDN layer forward (layer 16 + adapter core_steps.0 LoRAs), 12 tokens")
def silu(x): return x / (1 + np.exp(-x))
def softplus(x): return np.log1p(np.exp(x))
def gdn(Wqkv, Wz, Wa, Wb, Wo, conv, A, dt, nw, X, kmap):
    T = X.shape[0]; qkv = X @ Wqkv.T; z = X @ Wz.T; a = X @ Wa.T; b = X @ Wb.T
    pad = np.vstack([np.zeros((3, qkv.shape[1])), qkv]); c = np.stack([(pad[t:t+4] * conv.T).sum(0) for t in range(T)])
    c = silu(c); q, k, v = c[:, :KD].reshape(T, HK, S), c[:, KD:2*KD].reshape(T, HK, S), c[:, 2*KD:].reshape(T, HV, S)
    q = q / np.sqrt((q*q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(S); k = k / np.sqrt((k*k).sum(-1, keepdims=True) + 1e-6)
    beta = 1 / (1 + np.exp(-b)); g = A[None] * softplus(a + dt[None])
    St = np.zeros((HV, S, S)); o = np.zeros((T, HV, S))
    for t in range(T):
        for j in range(HV):
            kh = kmap(j); St[j] *= np.exp(g[t, j]); kv = St[j].T @ k[t, kh]
            St[j] += np.outer(k[t, kh], (v[t, j] - kv) * beta[t, j]); o[t, j] = St[j].T @ q[t, kh]
    o = o / np.sqrt((o*o).mean(-1, keepdims=True) + 1e-6) * nw * silu(z.reshape(T, HV, S))
    return o.reshape(T, -1) @ Wo.T
rng = np.random.default_rng(0); X = rng.standard_normal((12, H))   # RMS-normed-like input
hf_conv = L("hf.conv1d.weight")[:, 0, :]; hf_A = -np.exp(L("hf.A_log")); grouped = lambda j: j // R; tiled = lambda j: j % HK
base_hf = dict(Wqkv=Q_h, Wz=Z_h, Wa=L("hf.in_proj_a.weight"), Wb=L("hf.in_proj_b.weight"), Wo=O_h, conv=hf_conv, A=hf_A, dt=dt_h, nw=L("hf.norm.weight"))
# the converter's tiled copy of the exact HF weights, and the real (Q8_0) GGUF
base_tl = dict(Wqkv=rows(Q_h, S, 2*KD), Wz=rows(Z_h, S), Wa=base_hf["Wa"][perm], Wb=base_hf["Wb"][perm], Wo=rows(O_h.T, S).T,
               conv=rows(hf_conv, S, 2*KD), A=hf_A[perm], dt=dt_h[perm], nw=base_hf["nw"])
base_gg = dict(Wqkv=Q_g, Wz=Z_g, Wa=L("gguf.ssm_alpha.weight"), Wb=L("gguf.ssm_beta.weight"), Wo=O_g,
               conv=L("gguf.ssm_conv1d.weight"), A=L("gguf.ssm_a"), dt=dt_g, nw=L("gguf.ssm_norm.weight"))
y_base = gdn(**base_hf, X=X, kmap=grouped)
def rel(a, b): return float(np.linalg.norm(a - b) / np.linalg.norm(b))
print(f"  sanity: tiled weights + tiled kernel vs HF, no LoRA: exact {rel(gdn(**base_tl, X=X, kmap=tiled), y_base):.2e}, Q8_0 GGUF {rel(gdn(**base_gg, X=X, kmap=tiled), y_base):.2e}")
for who in ["alesha", "titus"]:
    scale = 32.0 / L(f"{who}.in_proj_qkv.lora_a").shape[0]   # lora_alpha / rank
    dW = {t: L(f"{who}.{t}.lora_b") @ L(f"{who}.{t}.lora_a") * scale for t in ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]}
    def add(base, order):
        d = dict(base)
        r = (lambda m, hd, off=0: rows(m, hd, off)) if order == "tiled" else (lambda m, hd, off=0: m)
        d["Wqkv"] = base["Wqkv"] + r(dW["in_proj_qkv"], S, 2*KD); d["Wz"] = base["Wz"] + r(dW["in_proj_z"], S)
        d["Wa"] = base["Wa"] + r(dW["in_proj_a"], 1); d["Wb"] = base["Wb"] + r(dW["in_proj_b"], 1)
        d["Wo"] = base["Wo"] + (rows(dW["out_proj"].T, S).T if order == "tiled" else dW["out_proj"]); return d
    y_ref = gdn(**add(base_hf, "asis"), X=X, kmap=grouped)                       # HF math: LoRA as trained
    print(f"  {who}: LoRA changes the HF output by {rel(y_base, y_ref):.3e} (rel)")
    for lbl, base in [("exact tiled", base_tl), ("Q8_0 GGUF", base_gg)]:
        e_t = rel(gdn(**add(base, "tiled"), X=X, kmap=tiled), y_ref); e_a = rel(gdn(**add(base, "asis"), X=X, kmap=tiled), y_ref)
        print(f"    {lbl:11s}: error vs HF+LoRA  reordered (default) {e_t:.3e}   as-is (old upload) {e_a:.3e}")
# the C++ loader's map (loop_adapter.cu vhead_reorder): HF head v -> tiled slot (v % R) * HK + v / R
cpp = np.array([(v % R) * HK + v // R for v in range(HV)])
print("== C. loop_adapter.cu vhead_reorder uses the converter's permutation:", bool(np.all(perm[cpp] == np.arange(HV))))
