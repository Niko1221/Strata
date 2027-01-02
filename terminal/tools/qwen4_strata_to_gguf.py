"""qwen4_strata_to_gguf.py - Qwen4-35B-A3B .strata (Compact / Balanced / Ultra) -> the dense half of a qwen4exp GGUF for the Metal window.

The dense tensors are decoded, un-rotated (the file stores W @ H128 on the K axis), put in the layer layout the Unsloth qwen4exp file has
(GDN value heads in tiled order, norm weights as 1 + w, fused-name tensors as separate ones) and written as BF16 / F32 / Q8_0.  The routed experts
stay in the .strata (read by the window through the path in the key qwen4exp.strata_experts); tiny placeholder tensors keep the window's
tensor lookups happy.  The GGUF header (model facts, tokenizer, PLE hash tables) is written by qwen4_gguf_meta.py from the .strata's own config,
the Hugging Face repo's tokenizer-compat files and the PLE GGUF: no Unsloth file is needed.

Q4S_ROT=1 keeps the dense matrices of the activation GEMMs (GDN qkv / z / out, attention q / k / v / o, the indexer, the shared expert, the router and the
small gates) in the file's own rotated domain, W H128 on K, as EXACT Q8_0 blocks (the file's integer codes and group scales; the scale rounded to fp16) and
writes the GGUF key qwen4exp.dense_rot = 1: the Metal window then FWHT-128 rotates every prepared activation they read (q4m_act_rot), the prompt chain
de-rotates the fp16 weights per chunk (q4m_unrot_f16).  Ultra: Q8_0 bytes instead of BF16 at the file's own numbers.  Not with the Loop adapter.

    python qwen4_strata_to_gguf.py --strata Qwen4-35B-A3B-Compact.strata --hf-dir HFDIR --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --out Compact.gguf
        [--check-template UNSLOTH_TRUNK.gguf]   compare the header key by key with another qwen4exp GGUF and stop when anything differs
        [--layers N] [--alignment 16384] [--manifest manifest.json]   (the manifest is read from the file with zstandard, or from this JSON)
HFDIR holds tokenizer-compat/{tokenizer.json, tokenizer_config.json, chat_template.jinja} and generation_config.json of Qwen/Qwen4-35B-A3B.
"""
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--strata", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--hf-dir", required=True)
ap.add_argument("--ple-gguf", required=True)
ap.add_argument("--layers", type=int, default=40)
ap.add_argument("--alignment", type=int, default=16384)
ap.add_argument("--relative-experts", action="store_true",
                help="store qwen4exp.strata_experts relative to the output GGUF directory (portable across Windows/WSL bind mounts, #12438)")
ap.add_argument("--check-template")
ap.add_argument("--manifest", help="manifest JSON (when zstandard is not installed)")
ap.add_argument("--gguf-py", help="a gguf-py directory (default: the vendored copy)")
A = ap.parse_args()
if A.manifest:
    os.environ["Q4S_MANIFEST"] = A.manifest
if A.gguf_py:
    sys.path.insert(0, A.gguf_py)
else:
    from _paths import add_gguf_py
    add_gguf_py()
import qwen4_strata_reader as q4s
import qwen4_gguf_meta as meta
import gguf
from gguf.quants import quantize
gguf.GGUFWriter.ggml_pad = staticmethod(lambda x, n: ((int(x) + n - 1) // n) * n)   # numpy uint32 nbytes wrapped the offsets past 4 GiB

S = q4s.Strata(A.strata)
OUT = A.out
TMP_OUT = OUT + ".part"
NL = A.layers
LM = "model.language_model."
JP = np.array([2 * (p % 16) + p // 16 for p in range(32)])   # GGUF (tiled) value head p holds HF head JP[p]


def bf16(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


def unrot(w):
    return q4s.fwht128_cols(w)


ents = meta.entries(S.manifest, A.hf_dir, A.ple_gguf, S.manifest.get("tier", ""), A.alignment, gguf)
if A.check_template:
    bad = meta.diff_template(ents, A.check_template, gguf)
    for line in bad:
        print("HEADER DIFFERENCE:", line)
    if bad:
        sys.exit("the header differs from the template in %d keys" % len(bad))
    print("header: every key equals the template's (%d keys)" % len(ents))
def _strata_experts_meta_value(strata_path: str, out_path: str, *, relative: bool = False) -> str:
    """Path recorded in `qwen4exp.strata_experts`: relative POSIX path when requested and on the same drive (#12438), else absolute."""
    abs_strata = os.path.abspath(strata_path)
    if not relative:
        return abs_strata
    try:
        rel = os.path.relpath(abs_strata, os.path.dirname(os.path.abspath(out_path)))
        return rel.replace("\\", "/")
    except ValueError:
        return abs_strata


w = gguf.GGUFWriter(TMP_OUT, arch="qwen4exp")
w.data_alignment = int(A.alignment)
meta.write(w, ents)
w.add_key_value("qwen4exp.strata_experts", _strata_experts_meta_value(A.strata, OUT, relative=A.relative_experts), gguf.GGUFValueType.STRING)
w.add_key_value("qwen4exp.strata_tier", S.manifest.get("tier", ""), gguf.GGUFValueType.STRING)
# Q4S_ROT=1: the dense matrices the activations of a prepared-activation GEMM group read stay in the file's own rotated domain (W H128 on K: exact, Q8_0 blocks of the
# file's integer codes and group scales) instead of being un-rotated and widened; the engine then FWHT-128 rotates those activations (window.cpp act_rot).
ROT = os.environ.get("Q4S_ROT", "0") == "1"
if ROT:
    w.add_key_value("qwen4exp.dense_rot", "1", gguf.GGUFValueType.STRING)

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


# Q4S_Q8=gdn,qsa,shared,hc: those classes of dense matrices as Q8_0 even where DENSE is bf16 (a per-class trade of bytes against KL, for Ultra)
Q8CLS = set(c for c in os.environ.get("Q4S_Q8", "").split(",") if c)
# (no class is Q8_0 by default for Ultra until the exact route lands: Q4S_Q8=gdn,qsa,shared gives decode 79 -> 96 tok/s at golden KL +3.3 % -> +8.1 %)


def cls_of(name):
    if "hc_" in name:
        return "hc"
    if "shexp" in name:
        return "shared"
    if "attn_qkv" in name or "attn_gate" in name or "ssm_" in name:
        return "gdn"
    return "qsa"


def put_mat(name, a, q8=False):   # q8: this tensor as Q8_0 whatever the dense format (the engine's native head wants a Q8_0 / K-quant output.weight)
    global n_t
    a = np.ascontiguousarray(a, dtype=np.float32)
    if (DENSE == "q8_0" or q8 or cls_of(name) in Q8CLS) and a.shape[-1] % 32 == 0:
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


def sk_rt(name):   # a trunk tensor in the file's own (rotated) domain: ("q", qi int8 [R, K], dd [R, K / 64]) for an S_K tensor (weight = qi * dd), else ("f", float array)
    t = S.tensors[LM + name]
    if t["format"] in q4s.SB_BYTES and t["format"] != "S2_E8P":
        qi, dd = q4s.decode_sk_parts(S.raw(LM + name), t["format"])
        R, K = t["shape"]
        return ("q", qi.reshape(R, K), dd.reshape(R, K // 64))
    return ("f", S.get(LM + name))


def put_rt(name, x):   # exact Q8_0: blocks of 32 codes, each with its 64-group's scale rounded to fp16
    global n_t
    if x[0] != "q":
        put_mat(name, x[1])
        return
    qi, dd = x[1], x[2]
    R, K = qi.shape
    d16 = np.repeat(dd, 2, axis=1).astype(np.float16).view(np.uint8).reshape(R, K // 32, 2)
    blk = np.concatenate([d16, qi.reshape(R, K // 32, 32).view(np.uint8)], axis=2).reshape(R, K // 32 * 34)
    blk = np.ascontiguousarray(blk)
    keep.append(blk)
    w.add_tensor(name, blk, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    n_t += 1


def mat(gname, fname, f=None):   # one dense matrix: rotated domain (ROT) or un-rotated
    if ROT:
        x = sk_rt(fname)
        if f is not None:
            x = ("q", f(x[1]), f(x[2])) if x[0] == "q" else ("f", f(x[1]))
        put_rt(gname, x)
    else:
        a = dense(fname)
        put_mat(gname, f(a) if f is not None else a)


def rotk(a):   # a plain (not rotated in the file) tensor read by a rotated activation: W H128 on K
    return q4s.fwht128_cols(a) if ROT else a


t0 = time.time()
for L in range(NL):
    p = "layers.%d." % L
    b = "blk.%d." % L
    for hf, gg in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        put_f32(b + gg + "_norm.weight", 1.0 + S.get(LM + p + hf + ".hc_norm.weight"))
        put_mat(b + gg + "_down.weight", dense(p + hf + ".input_mix_weight_down.weight"))
        put_mat(b + gg + "_up.weight", dense(p + hf + ".input_mix_weight_up.weight"))
        put_mat(b + gg + "_inject.weight", dense(p + hf + ".block_inject_weight.weight"))
    put_f32(b + "ffn_gate_inp.weight", rotk(S.get(LM + p + "mlp.gate.weight")))
    put_f32(b + "ffn_gate_inp_shexp.weight", rotk(S.get(LM + p + "mlp.shared_expert_gate.weight").reshape(-1)))
    mat(b + "ffn_gate_shexp.weight", p + "mlp.shared_expert.gate_proj.weight")
    mat(b + "ffn_up_shexp.weight", p + "mlp.shared_expert.up_proj.weight")
    mat(b + "ffn_down_shexp.weight", p + "mlp.shared_expert.down_proj.weight")
    if (L + 1) % 4 != 0:   # GDN
        q = p + "linear_attn."
        mat(b + "attn_qkv.weight", q + "in_proj_qkv.weight",
            lambda a: np.concatenate([a[:4096], a[4096:].reshape(32, 128, -1)[JP].reshape(4096, -1)], axis=0))
        mat(b + "attn_gate.weight", q + "in_proj_z.weight", lambda a: a.reshape(32, 128, -1)[JP].reshape(4096, -1))
        mat(b + "ssm_out.weight", q + "out_proj.weight", lambda a: a.reshape(2048, 32, -1)[:, JP, :].reshape(2048, -1))   # (the 128-blocks of K by head)
        put_mat(b + "ssm_alpha.weight", rotk(S.get(LM + q + "in_proj_a.weight")[JP]))
        put_mat(b + "ssm_beta.weight", rotk(S.get(LM + q + "in_proj_b.weight")[JP]))
        put_f32(b + "ssm_a", (-np.exp(S.get(LM + q + "A_log")))[JP])
        put_f32(b + "ssm_dt.bias", S.get(LM + q + "dt_bias")[JP])
        cv = S.get(LM + q + "conv1d.weight").reshape(8192, 4)
        cv = np.concatenate([cv[:4096], cv[4096:].reshape(32, 128, 4)[JP].reshape(4096, 4)], axis=0)
        put_f32(b + "ssm_conv1d.weight", cv)
        put_f32(b + "ssm_norm.weight", S.get(LM + q + "norm.weight"))
    else:
        a = p + "self_attn."
        mat(b + "attn_q.weight", a + "q_proj.weight")
        mat(b + "attn_k.weight", a + "k_proj.weight")
        mat(b + "attn_v.weight", a + "v_proj.weight")
        mat(b + "attn_output.weight", a + "o_proj.weight")
        put_f32(b + "attn_q_norm.weight", 1.0 + S.get(LM + a + "q_norm.weight"))
        put_f32(b + "attn_k_norm.weight", 1.0 + S.get(LM + a + "k_norm.weight"))
        mat(b + "indexer.q_proj.weight", a + "indexer.index_qk_proj.weight", lambda x: x[:512])
        mat(b + "indexer.k_proj.weight", a + "indexer.index_qk_proj.weight", lambda x: x[512:])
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
try:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(TMP_OUT, OUT)
except BaseException:
    try:
        w.close()
    except Exception:
        pass
    try:
        if os.path.exists(TMP_OUT):
            os.remove(TMP_OUT)
    except OSError:
        pass
    raise
finally:
    try:
        S.mm.close()
    except Exception:
        pass
    try:
        S.f.close()
    except Exception:
        pass
print("wrote %s: %d tensors, %.0f s" % (OUT, n_t, time.time() - t0))
