"""tools/qwen4_fused.py - where llama.cpp's fused qwen4exp tensors part, in rows of the output dimension (GGUF ne1).

The published Qwen4-35B-A3B GGUF (llama.cpp's layout, src/models/qwen4exp.cpp `create_merged`) stores three pairs of
projections as one tensor each: attn_qkv_gate = qkv then gate, ssm_beta_alpha = beta then alpha, hc_{attn,ffn}_down_inject
= down then inject.  Strata reads them apart.  A quantized row is self-contained (every GGUF type blocks along ne0), so a
part is a run of whole rows: tools/qwen4_split_gguf.py writes the parts to a trunk-view file, tools/iq_pack.py reads them
in place, and the engine (strata::GgufFile, q4_lite builds) splits the tensor directory the same way.  No dependencies.
"""
from __future__ import annotations


def trunk_layers(meta: dict) -> int:
    """block_count less the in-file MTP block(s): the layers the engine runs."""
    p = "qwen4exp."
    return int(meta[p + "block_count"]) - int(meta.get(p + "nextn_predict_layers", 0) or 0)


def fused_parts(meta: dict) -> dict:
    """fused name -> [(part name, first row, end row)] for every trunk layer, from the model's metadata (shard 1)."""
    p = "qwen4exp."
    state = int(meta[p + "ssm.state_size"])
    group = int(meta[p + "ssm.group_count"])
    inner = int(meta[p + "ssm.inner_size"])
    hc = int(meta[p + "hyper_connection.count"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    out = {}
    for l in range(trunk_layers(meta)):
        b = "blk.%d." % l
        out[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, qkv_w),
            (b + "attn_gate.weight", qkv_w, qkv_w + gate_w),
        ]
        out[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, beta_w),
            (b + "ssm_alpha.weight", beta_w, 2 * beta_w),
        ]
        out[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        out[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    return out
