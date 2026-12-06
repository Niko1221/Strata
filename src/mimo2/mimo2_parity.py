#!/usr/bin/env python3
# src/mimo2/mimo2_parity.py - the W2/W3 parity gate's teacher side (MIMO-PORT-PLAN.md R1).
#
# Builds a miniature MiMo-V2.6-Flash (the whole unusual anatomy, scaled: asymmetric q/k 48 / v 32 head dims,
# partial RoPE 16 of 48 (the 0.334 factor), SWA window 16 with sink biases on the SWA layers only, value_scale
# 0.707, dual rope bases 1e7 full / 1e4 SWA, sigmoid noaux_tc routing with the exp_probs_b bias, top-8 of 16
# experts, one dense layer and one full-attention MoE layer, an MTP block the graph must skip), writes it as a
# mimo2 GGUF (the W1 loader's contract: the same metadata keys and tensor naming as the 93.8 GB source), runs the
# HF remote-code model on CPU as the teacher, and dumps the reference: the prefill logits plus one decode step
# per later token (the engine's ring state walks the same positions through HF's cache).
#
#   mimo2_parity.py make OUT_DIR            # the tiny GGUFs (F32 and BF16 lanes) + the reference dumps
#
# Weights are seeded; both runs use the SAME init (the F32 file and the BF16 file share the fp32 master copy).
import json
import os
import struct
import sys

import numpy as np
import torch

OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/opencode/mimo2-parity"
SRC = "/data/workspace/archive_210/model_meta/mxfp4"   # the remote-code teacher (modeling_mimo_v2.py)

# ---- the miniature anatomy (all the mimo2-unusual parts, nothing else) -------------------------
V = 512          # vocab
D = 64           # hidden
NH = 8           # heads
DK = 48          # q/k head dim (the source's 192 / 4)
DV = 32          # v head dim (128 / 4)
ROPE = 16        # partial rope dims (int(48 * 0.334), the source's 64 of 192)
WIN = 16         # sliding window (the source's 128 / 8)
N_EXP = 16       # routed experts (256 / 16)
TOPK = 8         # top-8, as the source
FFE = 32         # expert ff (2048 * D / 4096)
FF = 256         # dense ff (16384 * D / 4096)
PATTERN = [0, 1, 1, 0, 1]      # full at 0 and 3, SWA elsewhere (the trunk)
KV_FULL, KV_SWA = 2, 4        # GQA widths (the source's 4 and 8, halved)
N_MTP = 1                      # one MTP block the graph must skip
SEQ = 40                       # 32 prefill + 8 decode steps
PREFILL = 32
THETA_FULL, THETA_SWA = 1e7, 1e4
V_SCALE, EPS = 0.707, 1e-6
SEED = 260125

def model_dir():
    d = os.path.join(OUT, "hf_teacher")
    os.makedirs(d, exist_ok=True)
    for f in ("modeling_mimo_v2.py", "configuration_mimo_v2.py"):
        dst = os.path.join(d, f)
        if not os.path.exists(dst):
            with open(os.path.join(SRC, f), "rb") as a, open(dst, "wb") as b:
                b.write(a.read())
    return d

def tiny_config():
    cfg = {
        "architectures": ["MiMoV2ForCausalLM"],
        "model_type": "mimo_v2",
        "auto_map": {
            "AutoConfig": "configuration_mimo_v2.MiMoV2Config",
            "AutoModelForCausalLM": "modeling_mimo_v2.MiMoV2ForCausalLM",
        },
        "vocab_size": V, "hidden_size": D,
        "intermediate_size": FF,
        "num_hidden_layers": len(PATTERN),
        "num_attention_heads": NH, "num_key_value_heads": KV_FULL,
        "head_dim": DK, "v_head_dim": DV,
        "swa_num_attention_heads": NH, "swa_num_key_value_heads": KV_SWA,
        "swa_head_dim": DK, "swa_v_head_dim": DV,
        "swa_rope_theta": THETA_SWA,
        "rope_theta": THETA_FULL,
        "rope_parameters": {"rope_type": "default", "rope_theta": THETA_FULL,
                            "partial_rotary_factor": ROPE / DK},
        "partial_rotary_factor": ROPE / DK,
        "sliding_window": WIN, "sliding_window_size": WIN,
        "add_full_attention_sink_bias": False, "add_swa_attention_sink_bias": True,
        "hybrid_layer_pattern": PATTERN,
        "attention_bias": False, "attention_value_scale": V_SCALE,
        "attention_projection_layout": "fused_qkv",
        "attention_chunk_size": 16,
        "hidden_act": "silu", "layernorm_epsilon": EPS,
        "max_position_embeddings": 4096,
        "n_routed_experts": N_EXP, "moe_intermediate_size": FFE,
        "num_experts_per_tok": TOPK, "norm_topk_prob": True,
        "scoring_func": "sigmoid", "topk_method": "noaux_tc",
        "n_group": 1, "topk_group": 1, "routed_scaling_factor": None,
        "moe_layer_freq": [i != 0 for i in range(len(PATTERN))],
        "num_nextn_predict_layers": N_MTP,
        "tie_word_embeddings": False, "use_cache": True,
        "torch_dtype": "float32",
        "initializer_range": 0.1,
    }
    with open(os.path.join(model_dir(), "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return cfg

# ---- the weights (one seeded master copy, fp32 numpy) -------------------------------------------
def master_weights():
    g = torch.Generator().manual_seed(SEED)
    def r(*shape, s=0.1):
        return torch.randn(*shape, generator=g) * s
    def rn(*shape, s=0.02):
        return torch.randn(*shape, generator=g) * s + 1.0
    W = {}
    W["token_embd.weight"] = r(V, D, s=0.2)
    W["output.weight"] = r(V, D)
    W["output_norm.weight"] = rn(D)
    for l in range(len(PATTERN)):
        w = PATTERN[l] == 1
        kv = KV_SWA if w else KV_FULL
        width = NH * DK + kv * DK + kv * DV
        W[f"blk.{l}.attn_qkv.weight"] = r(width, D)
        W[f"blk.{l}.attn_output.weight"] = r(D, NH * DV)   # the o_proj: [out=D, in=heads*dv] (the GGUF's ne flips)
        W[f"blk.{l}.attn_norm.weight"] = rn(D)
        W[f"blk.{l}.ffn_norm.weight"] = rn(D)
        if w:
            W[f"blk.{l}.attn_sinks.weight"] = r(NH, s=0.5)
        if l == 0:
            W[f"blk.{l}.ffn_gate.weight"] = r(FF, D)
            W[f"blk.{l}.ffn_up.weight"] = r(FF, D)
            W[f"blk.{l}.ffn_down.weight"] = r(D, FF)
        else:
            W[f"blk.{l}.ffn_gate_inp.weight"] = r(N_EXP, D, s=0.5)
            W[f"blk.{l}.exp_probs_b.bias"] = r(N_EXP, s=0.25)
            W[f"blk.{l}.ffn_gate_exps.weight"] = r(N_EXP, FFE, D)
            W[f"blk.{l}.ffn_up_exps.weight"] = r(N_EXP, FFE, D)
            W[f"blk.{l}.ffn_down_exps.weight"] = r(N_EXP, D, FFE)
    for m in range(N_MTP):   # the MTP block: present, skipped by the graph
        l = len(PATTERN) + m
        W[f"blk.{l}.attn_qkv.weight"] = r(NH * DK + KV_SWA * DK + KV_SWA * DV, D)
        W[f"blk.{l}.attn_output.weight"] = r(NH * DV, D)
        W[f"blk.{l}.attn_norm.weight"] = rn(D)
        W[f"blk.{l}.ffn_norm.weight"] = rn(D)
        W[f"blk.{l}.attn_sinks.weight"] = r(NH, s=0.5)
        W[f"blk.{l}.ffn_gate.weight"] = r(FF, D)
        W[f"blk.{l}.ffn_up.weight"] = r(FF, D)
        W[f"blk.{l}.ffn_down.weight"] = r(D, FF)
        W[f"blk.{l}.nextn.eh_proj.weight"] = r(D, 2 * D)   # Linear(2D -> D): [out=D, in=2D]
        W[f"blk.{l}.nextn.enorm.weight"] = rn(D)
        W[f"blk.{l}.nextn.hnorm.weight"] = rn(D)
        W[f"blk.{l}.layer_output_norm.weight"] = rn(D)
    return W

# ---- the GGUF writer (v3, the W1 reader's dialect) ----------------------------------------------
T_F32, T_BF16 = 0, 30
KU32, KF32, KSTR, KARR = 4, 6, 8, 9
AT_U32, AT_F32, AT_STR = 4, 6, 8

def gguf_key(t, v):
    if t == KSTR:
        b = v.encode()
        return struct.pack("<Q", len(b)) + b
    if t == KU32:
        return struct.pack("<I", v)
    if t == KF32:
        return struct.pack("<f", v)
    raise ValueError(t)

def gguf_kv(name, t, v):
    b = name.encode()
    return struct.pack("<Q", len(b)) + b + struct.pack("<I", t) + gguf_key(t, v)

def gguf_arr(name, elem, items):
    out = struct.pack("<Q", len(name.encode())) + name.encode() + struct.pack("<I", KARR)
    out += struct.pack("<I", elem) + struct.pack("<Q", len(items))
    for it in items:
        out += gguf_key(elem, it)
    return out

def bf16_bytes(t):
    f = torch.from_numpy(np.ascontiguousarray(t, dtype=np.float32)).reshape(-1)
    return f.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()   # bf16 bits as u16 (numpy has no bfloat16)

# the tensors the GGUF keeps as F32 on a bf16 model: the real conversion stores the source's bf16 values as
# F32 - bf16-exact numbers - so the engine's F32 read sees what the teacher's bf16 module holds
F32_TENSORS = ("norm", "ffn_gate_inp", "exp_probs_b", "attn_sinks")

def f32_bytes(t, name, bf16=False):
    f = torch.from_numpy(np.ascontiguousarray(t, dtype=np.float32))
    if bf16 and any(k in name for k in F32_TENSORS):
        f = f.to(torch.bfloat16).to(torch.float32)
    return f.numpy().tobytes()

def tensor_type(name, bf16):
    # the matmul weights take the bf16 lane; the norms / router / bias / sinks stay F32 (the real file's lanes)
    if bf16 and not any(k in name for k in F32_TENSORS):
        return T_BF16
    return T_F32

def write_gguf(path, W, meta, bf16=False):
    tensors = []
    for name, t in W.items():
        sh = list(t.shape)
        tensors.append((name, sh, t))
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(meta))   # magic, version, tensor count, kv count
    for m in meta:
        head += m
    off = 0
    align = 32
    infos, blobs = [], []
    for name, sh, t in tensors:
        sh_gguf = sh[::-1]                       # ne0 first: [out, in] -> {in, out}
        ty = tensor_type(name, bf16)
        data = bf16_bytes(t) if ty == T_BF16 else f32_bytes(t, name, bf16)
        nb = len(name.encode())
        info = struct.pack("<Q", nb) + name.encode() + struct.pack("<I", len(sh_gguf))
        info += b"".join(struct.pack("<Q", d) for d in sh_gguf)
        info += struct.pack("<IQ", ty, off)
        pad = (-off) % align
        off += pad + len(data)
        infos.append(info)
        blobs.append(b"\x00" * pad + data)
    with open(path, "wb") as f:
        f.write(head)
        for i in infos:
            f.write(i)
        data_start = (len(head) + sum(len(i) for i in infos) + align - 1) // align * align
        f.write(b"\x00" * (data_start - len(head) - sum(len(i) for i in infos)))
        for b in blobs:
            f.write(b)

def build_meta():
    kv_all = [KV_SWA if u == 1 else KV_FULL for u in PATTERN] + [KV_SWA] * N_MTP
    pat_all = PATTERN + [1] * N_MTP
    meta = [
        gguf_kv("general.architecture", KSTR, "mimo2"),
        gguf_kv("mimo2.block_count", KU32, len(PATTERN) + N_MTP),
        gguf_kv("mimo2.nextn_predict_layers", KU32, N_MTP),
        gguf_kv("mimo2.context_length", KU32, 4096),
        gguf_kv("mimo2.embedding_length", KU32, D),
        gguf_kv("mimo2.feed_forward_length", KU32, FF),
        gguf_kv("mimo2.attention.head_count", KU32, NH),
        gguf_arr("mimo2.attention.head_count_kv", AT_U32, kv_all),
        gguf_kv("mimo2.attention.key_length", KU32, DK),
        gguf_kv("mimo2.attention.value_length", KU32, DV),
        gguf_kv("mimo2.attention.sliding_window", KU32, WIN),
        gguf_arr("mimo2.attention.sliding_window_pattern", AT_U32, pat_all),
        gguf_kv("mimo2.attention.value_scale", KF32, V_SCALE),
        gguf_kv("mimo2.attention.layer_norm_rms_epsilon", KF32, EPS),
        gguf_kv("mimo2.rope.dimension_count", KU32, ROPE),
        gguf_kv("mimo2.rope.freq_base", KF32, THETA_FULL),
        gguf_kv("mimo2.rope.freq_base_swa", KF32, THETA_SWA),
        gguf_kv("mimo2.expert_count", KU32, N_EXP),
        gguf_kv("mimo2.expert_used_count", KU32, TOPK),
        gguf_kv("mimo2.expert_feed_forward_length", KU32, FFE),
        gguf_kv("mimo2.expert_gating_func", KSTR, "sigmoid"),
        gguf_kv("mimo2.expert_group_count", KU32, 1),
        gguf_kv("mimo2.expert_group_used_count", KU32, 1),
        gguf_arr("tokenizer.ggml.tokens", AT_STR, [f"<t{i}>" for i in range(V)]),
    ]
    return meta

# ---- the teacher (the HF remote-code model, CPU) -------------------------------------------------
def teacher(W, dtype):
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    d = model_dir()
    # the master copy as the HF naming (the GGUF's own tensors come from the same master), saved so
    # from_pretrained has weights to read; the remote code builds the module shapes
    n_layers = len(PATTERN)
    sd = {}
    sd["model.embed_tokens.weight"] = W["token_embd.weight"]
    sd["lm_head.weight"] = W["output.weight"]
    sd["model.norm.weight"] = W["output_norm.weight"]
    for l in range(n_layers):
        p = f"model.layers.{l}."
        w = PATTERN[l] == 1
        kv = KV_SWA if w else KV_FULL
        qkv = W[f"blk.{l}.attn_qkv.weight"]
        assert qkv.shape[0] == NH * DK + kv * DK + kv * DV
        sd[p + "self_attn.qkv_proj.weight"] = qkv
        sd[p + "self_attn.o_proj.weight"] = W[f"blk.{l}.attn_output.weight"]
        sd[p + "input_layernorm.weight"] = W[f"blk.{l}.attn_norm.weight"]
        sd[p + "post_attention_layernorm.weight"] = W[f"blk.{l}.ffn_norm.weight"]
        if w:
            sd[p + "self_attn.attention_sink_bias"] = W[f"blk.{l}.attn_sinks.weight"]
        if l == 0:
            sd[p + "mlp.gate_proj.weight"] = W[f"blk.{l}.ffn_gate.weight"]
            sd[p + "mlp.up_proj.weight"] = W[f"blk.{l}.ffn_up.weight"]
            sd[p + "mlp.down_proj.weight"] = W[f"blk.{l}.ffn_down.weight"]
        else:
            sd[p + "mlp.gate.weight"] = W[f"blk.{l}.ffn_gate_inp.weight"]
            sd[p + "mlp.gate.e_score_correction_bias"] = W[f"blk.{l}.exp_probs_b.bias"]
            for e in range(N_EXP):
                sd[p + f"mlp.experts.{e}.gate_proj.weight"] = W[f"blk.{l}.ffn_gate_exps.weight"][e]
                sd[p + f"mlp.experts.{e}.up_proj.weight"] = W[f"blk.{l}.ffn_up_exps.weight"][e]
                sd[p + f"mlp.experts.{e}.down_proj.weight"] = W[f"blk.{l}.ffn_down_exps.weight"][e]
    st_path = os.path.join(d, "model.safetensors")
    if not os.path.exists(st_path):
        save_file({k: v.contiguous() for k, v in sd.items()}, st_path)
    m = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, torch_dtype=torch.float32,
                                             attn_implementation="eager")
    m.eval()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    bad = [k for k in missing if "audio" not in k and "rotary" not in k]
    if bad:
        raise SystemExit(f"state_dict missing: {bad[:6]}")
    if unexpected:
        raise SystemExit(f"state_dict unexpected: {unexpected[:6]}")
    m = m.to(dtype)
    g = torch.Generator().manual_seed(SEED + 1)
    ids = torch.randint(0, V, (1, SEQ), generator=g)
    hidden = {}

    def hook(name):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] == PREFILL:   # the prefill pass's rows (the decode steps' would overwrite them)
                hidden[name] = h.detach().float().numpy().astype(np.float32)
        return f

    for l, layer in enumerate(m.model.layers[:n_layers]):
        layer.register_forward_hook(hook(f"layer{l}"))
    with torch.no_grad():
        # prefill: one pass over the first PREFILL tokens (the trace is this pass's)
        out = m(input_ids=ids[:, :PREFILL], use_cache=True)
        pre_logits = out.logits.detach().float().numpy().astype(np.float32)
        past = out.past_key_values
        dec_logits = []
        dec_hidden = []
        for s in range(PREFILL, SEQ):
            out = m(input_ids=ids[:, s:s + 1], past_key_values=past, use_cache=True)
            dec_logits.append(out.logits.detach().float().numpy().astype(np.float32))
            dec_hidden.append(None)
        return ids.numpy().astype(np.int32), pre_logits, np.concatenate(dec_logits, axis=1), hidden

# ---- the reference dump (one .bin the C++ test reads) --------------------------------------------
REF_MAGIC = 0x324F4D4D   # "MMO2"

def write_ref(path, ids, pre_logits, dec_logits, hidden):
    n_layers = len(PATTERN)
    with open(path, "wb") as f:
        f.write(struct.pack("<IIIIIII", REF_MAGIC, 1, SEQ, PREFILL, n_layers, D, V))
        f.write(ids.astype("<i4").tobytes())
        # the prefill pass's per-layer hidden [n_layers][PREFILL][D]
        for l in range(n_layers):
            f.write(np.ascontiguousarray(hidden[f"layer{l}"][0]).astype("<f4").tobytes())
        # the logits: prefill [PREFILL][V] then one row per decode step
        f.write(np.ascontiguousarray(pre_logits[0]).astype("<f4").tobytes())
        for s in range(dec_logits.shape[1]):
            f.write(np.ascontiguousarray(dec_logits[0, s]).astype("<f4").tobytes())

def main():
    os.makedirs(OUT, exist_ok=True)
    tiny_config()
    W = master_weights()
    write_gguf(os.path.join(OUT, "mimo2_tiny_f32.gguf"), W, build_meta(), bf16=False)
    write_gguf(os.path.join(OUT, "mimo2_tiny_bf16.gguf"), W, build_meta(), bf16=True)
    ids, pre_logits, dec_logits, hidden = teacher(W, torch.float32)
    write_ref(os.path.join(OUT, "ref_f32.bin"), ids, pre_logits, dec_logits, hidden)
    ids, pre_logits, dec_logits, hidden = teacher(W, torch.bfloat16)
    write_ref(os.path.join(OUT, "ref_bf16.bin"), ids, pre_logits, dec_logits, hidden)
    print(f"parity teacher done: {OUT}")
    print(f"  ids: {ids[0][:12].tolist()} ...  seq {SEQ} (prefill {PREFILL} + {SEQ - PREFILL} decode)")

if __name__ == "__main__":
    main()
