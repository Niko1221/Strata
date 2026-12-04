"""strata_to_gguf.py - Qwen4-35B-A3B .strata (Compact / Balanced / Ultra) -> the dense half of a qwen4exp GGUF for the Metal window.

The dense tensors are decoded, un-rotated (the file stores W @ H128 on the K axis), put in the layer layout the Unsloth qwen4exp file has
(GDN value heads in tiled order, norm weights as 1 + w, fused-name tensors as separate ones) and written as BF16 / F32.  The routed experts
stay in the .strata (read by the window through the path in the key qwen4exp.strata_experts); tiny placeholder tensors keep the window's
tensor lookups happy.   usage: strata_to_gguf.py <pydir with q4s.py> <gguf-py dir> <strata> <template gguf (Unsloth trunk view)> <out gguf> [layers]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import qwen4_strata_reader as q4s
import gguf
from gguf.quants import quantize
gguf.GGUFWriter.ggml_pad = staticmethod(lambda x, n: ((int(x) + n - 1) // n) * n)   # numpy uint32 nbytes wrapped the offsets past 4 GiB

S = q4s.Strata(sys.argv[3])
TPL = gguf.GGUFReader(sys.argv[4])
OUT = sys.argv[5]
NL = int(sys.argv[6]) if len(sys.argv) > 6 else 40
LM = "model.language_model."
JP = np.array([2 * (p % 16) + p // 16 for p in range(32)])   # GGUF (tiled) value head p holds HF head JP[p]


def bf16(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


def unrot(w):
    return q4s.fwht128_cols(w)


w = gguf.GGUFWriter(OUT, arch="qwen4exp")
w.data_alignment = int(TPL.alignment)
for key, f in TPL.fields.items():
    if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
        continue
    vtype = gguf.GGUFValueType(f.types[0])
    subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
    w.add_key_value(key, f.contents(), vtype, subtype)
w.add_key_value("qwen4exp.strata_experts", os.path.abspath(sys.argv[3]), gguf.GGUFValueType.STRING)
w.add_key_value("qwen4exp.strata_tier", S.manifest.get("tier", ""), gguf.GGUFValueType.STRING)

keep = []     # arrays must outlive write_tensors_to_file
n_t = 0


def put_bf16(name, a):
    global n_t
    a = np.asarray(a, dtype=np.float32)
    b = bf16(a)
    b8 = np.ascontiguousarray(b).view(np.uint8).reshape(a.shape[:-1] + (a.shape[-1] * 2,))
    keep.append(b8)
    w.add_tensor(name, b8, raw_dtype=gguf.GGMLQuantizationType.BF16)
    n_t += 1


DENSE = os.environ.get("Q4S_DENSE", "auto")   # bf16, q8_0 (the big matrices as GGML Q8_0: half the bytes, the window's tuned kernels) or auto: BF16 for Ultra (its KL is small enough that Q8_0 dense costs 12 %: gate +-10 %), Q8_0 for the other tiers
if DENSE == "auto":
    DENSE = "bf16" if S.manifest.get("tier", "") == "ultra" else "q8_0"


def put_mat(name, a, q8=False):   # q8: this tensor as Q8_0 whatever the dense format (the engine's native head wants a Q8_0 / K-quant output.weight)
    global n_t
    a = np.ascontiguousarray(a, dtype=np.float32)
    if (DENSE == "q8_0" or q8) and a.shape[-1] % 32 == 0:
        q = np.ascontiguousarray(quantize(a, gguf.GGMLQuantizationType.Q8_0))
        keep.append(q)
        w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        n_t += 1
    else:
        put_bf16(name, a)


def put_f32(name, a):
    global n_t
    a = np.ascontiguousarray(a, dtype=np.float32)
    keep.append(a)
    w.add_tensor(name, a)
    n_t += 1


def put_placeholder(name):
    global n_t
    z = np.zeros((256, 1, 144), dtype=np.uint8)   # ne = [256, 1, 256]: 256 whole Q4_K blocks of one row for 256 experts (iq_pack wants [*, *, 256]); a few KB
    keep.append(z)
    w.add_tensor(name, z, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    n_t += 1


def dense(name):
    return unrot(S.get(LM + name))


t0 = time.time()
for L in range(NL):
    p = "layers.%d." % L
    b = "blk.%d." % L
    for hf, gg in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        put_f32(b + gg + "_norm.weight", 1.0 + S.get(LM + p + hf + ".hc_norm.weight"))
        put_mat(b + gg + "_down.weight", dense(p + hf + ".input_mix_weight_down.weight"))
        put_mat(b + gg + "_up.weight", dense(p + hf + ".input_mix_weight_up.weight"))
        put_mat(b + gg + "_inject.weight", dense(p + hf + ".block_inject_weight.weight"))
    put_f32(b + "ffn_gate_inp.weight", S.get(LM + p + "mlp.gate.weight"))
    put_f32(b + "ffn_gate_inp_shexp.weight", S.get(LM + p + "mlp.shared_expert_gate.weight").reshape(-1))
    put_mat(b + "ffn_gate_shexp.weight", dense(p + "mlp.shared_expert.gate_proj.weight"))
    put_mat(b + "ffn_up_shexp.weight", dense(p + "mlp.shared_expert.up_proj.weight"))
    put_mat(b + "ffn_down_shexp.weight", dense(p + "mlp.shared_expert.down_proj.weight"))
    if (L + 1) % 4 != 0:   # GDN
        q = p + "linear_attn."
        qkv = dense(q + "in_proj_qkv.weight")
        qkv = np.concatenate([qkv[:4096], qkv[4096:].reshape(32, 128, -1)[JP].reshape(4096, -1)], axis=0)
        put_mat(b + "attn_qkv.weight", qkv)
        put_mat(b + "attn_gate.weight", dense(q + "in_proj_z.weight").reshape(32, 128, -1)[JP].reshape(4096, -1))
        put_mat(b + "ssm_out.weight", dense(q + "out_proj.weight").reshape(2048, 32, 128)[:, JP, :].reshape(2048, 4096))
        put_mat(b + "ssm_alpha.weight", S.get(LM + q + "in_proj_a.weight")[JP])
        put_mat(b + "ssm_beta.weight", S.get(LM + q + "in_proj_b.weight")[JP])
        put_f32(b + "ssm_a", (-np.exp(S.get(LM + q + "A_log")))[JP])
        put_f32(b + "ssm_dt.bias", S.get(LM + q + "dt_bias")[JP])
        cv = S.get(LM + q + "conv1d.weight").reshape(8192, 4)
        cv = np.concatenate([cv[:4096], cv[4096:].reshape(32, 128, 4)[JP].reshape(4096, 4)], axis=0)
        put_f32(b + "ssm_conv1d.weight", cv)
        put_f32(b + "ssm_norm.weight", S.get(LM + q + "norm.weight"))
    else:
        a = p + "self_attn."
        put_mat(b + "attn_q.weight", dense(a + "q_proj.weight"))
        put_mat(b + "attn_k.weight", dense(a + "k_proj.weight"))
        put_mat(b + "attn_v.weight", dense(a + "v_proj.weight"))
        put_mat(b + "attn_output.weight", dense(a + "o_proj.weight"))
        put_f32(b + "attn_q_norm.weight", 1.0 + S.get(LM + a + "q_norm.weight"))
        put_f32(b + "attn_k_norm.weight", 1.0 + S.get(LM + a + "k_norm.weight"))
        ix = dense(a + "indexer.index_qk_proj.weight")
        put_mat(b + "indexer.q_proj.weight", ix[:512])
        put_mat(b + "indexer.k_proj.weight", ix[512:])
        put_f32(b + "indexer.q_norm.weight", 1.0 + S.get(LM + a + "indexer.q_layernorm.weight"))
        put_f32(b + "indexer.k_norm.weight", 1.0 + S.get(LM + a + "indexer.k_layernorm.weight"))
    if L == 1:
        pp = LM + p + "ple."
        put_bf16(b + "ple_key.weight", unrot(S.get(pp + "key_proj.weight")))
        put_bf16(b + "ple_value.weight", unrot(S.get(pp + "value_proj.weight")))
        put_f32(b + "ple_conv1d.weight", S.get(pp + "conv1d.weight").reshape(8192, 4))
        for n in ("norm_key", "norm_query", "norm_conv"):
            put_f32(b + "ple_" + n + ".weight", 1.0 + S.get(pp + n + ".weight"))
    for g in ("gate", "up", "down"):
        put_placeholder(b + "ffn_%s_exps.weight" % g)
    print("layer %d done, %.0f s" % (L, time.time() - t0), flush=True)
m = LM + "hyper_connection_mixer."
put_f32("output_hc_norm.weight", 1.0 + S.get(m + "hc_norm.weight"))
put_mat("output_hc_down.weight", unrot(S.get(m + "input_mix_weight_down.weight")))
put_mat("output_hc_up.weight", unrot(S.get(m + "input_mix_weight_up.weight")))
put_bf16("token_embd.weight", unrot(S.get(LM + "embed_tokens.weight")))
print("embed done %.0f s" % (time.time() - t0), flush=True)
put_mat("output.weight", unrot(S.get("lm_head.weight")), q8=True)
print("head done %.0f s" % (time.time() - t0), flush=True)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote %s: %d tensors, %.0f s" % (OUT, n_t, time.time() - t0))
