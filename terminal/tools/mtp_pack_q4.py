"""tools/mtp_pack_q4.py - Qwen4-35B-A3B's in-file MTP block (blk.40 + nextn.*) as the Metal MTP GGUF.

    python tools/mtp_pack_q4.py --gguf <model>-00001-of-00002.gguf --out <mtp dir>

The Metal decode window runs the draft layer from a GGUF of its own (tools/mtp_pack.py packs Flash-Next's `mtp.*`
tensors).  Qwen4 keeps its MTP block INSIDE the model file - blk.<n_layers> is a nextn block whose tensors are named
for the trunk - so the CUDA drafter's runtime files (tools/mtp_rt_q4.py) map it onto Flash-Next's *math*.  This tool
maps the same block onto Flash-Next's *Metal GGUF*: the names, shapes and types the window's mtp_* kernels read.

    nextn.eh_proj [2N,N]      -> fc_embedding (input cols 0..N) + fc_hidden (input cols N..2N)
    nextn.enorm / hnorm       -> pre_fc_norm_embedding / pre_fc_norm_hidden, F32, RAW
    blk.40.attn_q/k/v/output  -> self_attn.q/k/v/o_proj (attn_q keeps the q+gate width NH*2*HD)
    blk.40.indexer.q/k_proj   -> self_attn.indexer.index_qk_proj (q rows, then k rows)
    blk.40.hc_attn_*          -> attn_hyper_connection.*  (down_inject: hc_lr rows + block_inject rows)
    blk.40.hc_ffn_*           -> mlp_hyper_connection.*
    nextn.hc_head_*           -> hyper_connection_mixer.*
    blk.40.ffn_gate_inp[_shexp] -> mlp.gate / mlp.shared_expert_gate, BF16
    blk.40.ffn_*_shexp        -> mlp.shared_expert.*, as in the model
    blk.40.ffn_*_exps (Q5_K)  -> experts.gate_up_proj (gate rows then up rows per expert) + down_proj, Q2_0

Norms stay RAW (`strata.mtp.norm_fold = 0`): the Metal loader adds vLLM's Gemma "+1" to every F32 tensor of an MTP
GGUF, which is right for Flash-Next and wrong for Qwen4's RMSNorm weights.

The expert tensors are the one place this packer quantizes: Q5_K -> Q2_0 with the tested MSE scale search, the same
format and quantizer as tools/mtp_pack.py --experts q2_0, because the gate/up MoE kernels are instantiated for the
non-K formats (the trunk's down experts are the only K-quant ones).  The file is ~0.9 GB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import gguf_lib  # noqa: E402
from mtp_pack import q2_0  # noqa: E402  (the tested ggml-reference quantizer)
from mtp_rt_q4 import bf16_bytes, f32_of  # noqa: E402
import gguf_reader as G  # noqa: E402

gguf = gguf_lib()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's (first) GGUF file: its blk.<N> nextn block")
    ap.add_argument("--out", required=True, help="directory for mtp-q2_0.gguf (the --mtp folder's parent, beside rt/)")
    ap.add_argument("--layer", type=int, default=None, help="the nextn block (default: block_count - nextn_predict_layers)")
    a = ap.parse_args()

    md = G.GGUFFile(Path(a.gguf)).metadata
    p = "qwen4exp."
    N = int(md[p + "embedding_length"])
    FF = int(md[p + "expert_feed_forward_length"])
    NE = int(md[p + "expert_count"])
    HC = int(md[p + "hyper_connection.count"])
    HCLR = int(md[p + "hyper_connection.low_rank"])
    HD = N * HC
    L = a.layer if a.layer is not None else int(md[p + "block_count"]) - int(md.get(p + "nextn_predict_layers", 0))

    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    pre = f"blk.{L}."

    def T(s):
        return tens[pre + s]

    def ggml_dims(t) -> list[int]:
        return [int(x) for x in t.shape]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "mtp-q2_0.gguf"
    w = gguf.GGUFWriter(str(dst), "qwen4exp-mtp")
    w.add_string("strata.mtp.source", str(Path(a.gguf).name) + f" blk.{L} (nextn) + nextn.*")
    w.add_string("strata.mtp.arch", "qwen4-35b-a3b")
    w.add_string("strata.mtp.expert_format", "q2_0")
    w.add_string("strata.mtp.expert_quantizer", "per-block MSE scale search")
    # Flash-Next's MTP GGUF holds vLLM GemmaRMSNorm weights (raw w) and the loader folds 1 + w.  Qwen4's are raw w.
    w.add_uint32("strata.mtp.norm_fold", 0)
    report = []

    def note(name, kind, nbytes):
        report.append({"tensor": name, "format": kind, "bytes": int(nbytes)})

    def f32(name, t):
        v = f32_of(t).astype(np.float32)
        w.add_tensor(name, v)
        note(name, "F32", v.nbytes)

    def bf16(name, values):
        blob = np.frombuffer(bf16_bytes(values), dtype=np.uint8)
        ne0 = int(values.shape[-1]) if values.ndim > 1 else int(values.size)
        rows = int(np.prod(values.shape[:-1])) if values.ndim > 1 else 1
        w.add_tensor(name, blob, raw_shape=[rows, ne0 * 2], raw_dtype=gguf.GGMLQuantizationType.BF16)
        note(name, "BF16", blob.size)

    def bf16_of(t):
        ne0 = ggml_dims(t)[0]
        return f32_of(t).reshape(-1, ne0)

    def same(name, t):
        """Write a tensor's own blocks/values unchanged (the model's Q5_K dense weights, F32 norms)."""
        data = np.asarray(t.data)
        if data.dtype == np.uint8:                        # quantized: (outer..., ne1, row_bytes)
            w.add_tensor(name, data.reshape(-1), raw_shape=list(data.shape), raw_dtype=t.tensor_type)
            note(name, f"ggml type {int(t.tensor_type)}", data.size)
        elif data.dtype == np.float32:                    # F32: (outer..., ne1, ne0)
            w.add_tensor(name, data)
            note(name, "F32", data.size * 4)
        else:
            raise TypeError(f"{name}: unsupported source dtype {data.dtype}")

    # ---- the two input projections: eh_proj's 2N inputs are [embedding N | hidden N], i.e. the two halves of ne0
    eh = T("nextn.eh_proj.weight")
    ne0, ne1 = ggml_dims(eh)[0], ggml_dims(eh)[1]
    if ne0 != 2 * N:
        raise ValueError(f"nextn.eh_proj ne0 {ne0} is not 2 * n_embd {2 * N}")
    data = np.asarray(eh.data)
    if data.dtype != np.uint8:
        raise TypeError("nextn.eh_proj is not quantized")
    # blocks of the fused row: ne0 values per row, row bytes = ne0 / 256 * 176 for Q5_K (the split is 2048-aligned)
    rb = data.shape[-1]
    half = rb * N // ne0
    if half * 2 != rb:
        raise ValueError(f"nextn.eh_proj row split is not block-aligned ({rb} bytes, {half})")
    type_eh = eh.tensor_type
    for name, sl in (("mtp.fc_embedding.weight", slice(0, half)), ("mtp.fc_hidden.weight", slice(half, rb))):
        part = np.ascontiguousarray(data[..., sl])
        w.add_tensor(name, part.reshape(-1), raw_shape=list(part.shape), raw_dtype=type_eh)
        note(name, f"ggml type {int(type_eh)}", part.size)

    f32("mtp.pre_fc_norm_embedding.weight", T("nextn.enorm.weight"))
    f32("mtp.pre_fc_norm_hidden.weight", T("nextn.hnorm.weight"))

    # ---- attention
    same("mtp.layers.0.self_attn.q_proj.weight", T("attn_q.weight"))
    same("mtp.layers.0.self_attn.k_proj.weight", T("attn_k.weight"))
    same("mtp.layers.0.self_attn.v_proj.weight", T("attn_v.weight"))
    same("mtp.layers.0.self_attn.o_proj.weight", T("attn_output.weight"))
    f32("mtp.layers.0.self_attn.q_norm.weight", T("attn_q_norm.weight"))
    f32("mtp.layers.0.self_attn.k_norm.weight", T("attn_k_norm.weight"))

    # ---- the indexer: q rows then k rows in one tensor (the window reads both from it)
    qp, kp = T("indexer.q_proj.weight"), T("indexer.k_proj.weight")
    fused = np.concatenate([bf16_of(qp), bf16_of(kp)], axis=0)
    bf16("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", fused)
    f32("mtp.layers.0.self_attn.indexer.q_layernorm.weight", T("indexer.q_norm.weight"))
    f32("mtp.layers.0.self_attn.indexer.k_layernorm.weight", T("indexer.k_norm.weight"))

    # ---- the hyper-connections.  BF16, not the source's Q5_K: the window's gr_read_m runs the Q8_0 pair of kernels
    # (gr_down_q8_8_8 / gr_up_q8) after its own BF16 -> Q8_0 conversion, which is the path the trunk's Q8_0 hc
    # tensors exercise; the non-q8 pair is written for BF16/F32 inject rows and misreads a Q5_K tensor (NaN).
    def bf16_t(name, t):
        ne0 = ggml_dims(t)[0]
        bf16(name, f32_of(t).reshape(-1, ne0))

    for src, name in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
        di = T(src + "_down_inject.weight")
        rows = ggml_dims(di)[1]
        if rows != HCLR + HC:
            raise ValueError(f"{pre}{src}_down_inject has {rows} rows, expected hc_lr {HCLR} + hc {HC}")
        d = f32_of(di).reshape(rows, HD)                       # [hc_lr + hc, HD]
        bf16(f"mtp.layers.0.{name}.input_mix_weight_down.weight", d[:HCLR])
        bf16(f"mtp.layers.0.{name}.block_inject_weight.weight", d[HCLR:])
        bf16_t(f"mtp.layers.0.{name}.input_mix_weight_up.weight", T(src + "_up.weight"))
        f32(f"mtp.layers.0.{name}.hc_norm.weight", T(src + "_norm.weight"))

    # ---- the draft head's mixer (final: no block_inject)
    bf16_t("mtp.hyper_connection_mixer.input_mix_weight_down.weight", T("nextn.hc_head_down.weight"))
    bf16_t("mtp.hyper_connection_mixer.input_mix_weight_up.weight", T("nextn.hc_head_up.weight"))
    f32("mtp.hyper_connection_mixer.hc_norm.weight", T("nextn.hc_head_norm.weight"))

    # ---- router / shared expert: BF16, so the loader's own Q8_0 conversion (half the bytes) picks them up
    bf16("mtp.layers.0.mlp.gate.weight", bf16_of(T("ffn_gate_inp.weight")))
    sg = f32_of(T("ffn_gate_inp_shexp.weight")).astype(np.float32).reshape(1, N)
    bf16("mtp.layers.0.mlp.shared_expert_gate.weight", sg)
    same("mtp.layers.0.mlp.shared_expert.gate_proj.weight", T("ffn_gate_shexp.weight"))
    same("mtp.layers.0.mlp.shared_expert.up_proj.weight", T("ffn_up_shexp.weight"))
    same("mtp.layers.0.mlp.shared_expert.down_proj.weight", T("ffn_down_shexp.weight"))

    # ---- the routed experts, Q5_K -> Q2_0, [gate rows | up rows] per expert (the window's gu offsets)
    gate = f32_of(T("ffn_gate_exps.weight")).reshape(NE, FF, N)
    up = f32_of(T("ffn_up_exps.weight")).reshape(NE, FF, N)
    down = f32_of(T("ffn_down_exps.weight")).reshape(NE, N, FF)
    gu_parts, dn_parts = [], []
    for e in range(NE):
        g = np.asarray(q2_0(gate[e]), dtype=np.uint8).reshape(FF, N // 64, 18)
        u = np.asarray(q2_0(up[e]), dtype=np.uint8).reshape(FF, N // 64, 18)
        d = np.asarray(q2_0(down[e]), dtype=np.uint8).reshape(N, FF // 64, 18)
        gu_parts.append(np.concatenate([g, u], axis=0))
        dn_parts.append(d)
    gu = np.concatenate(gu_parts).reshape(-1)
    dn = np.concatenate(dn_parts).reshape(-1)
    w.add_tensor("mtp.layers.0.mlp.experts.gate_up_proj", gu,
                 raw_shape=[NE, 2 * FF, N // 64 * 18], raw_dtype=gguf.GGMLQuantizationType.Q2_0)
    w.add_tensor("mtp.layers.0.mlp.experts.down_proj", dn,
                 raw_shape=[NE, N, FF // 64 * 18], raw_dtype=gguf.GGMLQuantizationType.Q2_0)
    note("mtp.layers.0.mlp.experts.gate_up_proj", "Q2_0", gu.size)
    note("mtp.layers.0.mlp.experts.down_proj", "Q2_0", dn.size)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    total = sum(x["bytes"] for x in report)
    (out / "mtp-q2_0.report.json").write_text(
        __import__("json").dumps({"layer": L, "total_bytes": total, "tensors": report}, indent=1))
    print(f"nextn blk.{L} -> {dst}: {total / 1e9:.3f} GB, {len(report)} tensors")
    for x in report:
        print(f"  {x['tensor']:62s} {x['format']:14s} {x['bytes'] / 1e6:8.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
