"""tools/xing4_convert.py - Xing4.0-29B-A4B Hugging Face safetensors -> a Strata xing4_0 GGUF.

    python tools/xing4_convert.py --model HFDIR --out Xing4.0-29B-A4B-Q6_K.gguf [--outtype q6_k]
    python tools/xing4_convert.py --model HFDIR --check Xing4.0-29B-A4B-Q6_K.gguf

The early port reads the official GGUF directly; this is the later half of the plan (docs/XING4_STRATA_PORT_PLAN.md
§6.3, M4): a fine-tune, a pruned copy or a re-trained checkpoint has no official GGUF, so it must be converted.

The mapping was checked against the official xing4_0-29b-q6_k.gguf tensor by tensor (977 names and shapes, 0 extra,
0 missing): every HF linear weight keeps its torch [out, in] orientation and the writer stores ggml's reversed
[in, out]; the 64 experts of a MoE layer stack to [64, out, in] (bytes [in, out, 64]); kv_b_proj splits per head into
k [heads, kv_lora, nope] and v [heads, v, kv_lora] (bytes [nope, kv_lora, heads] / [kv_lora, v, heads]).  The MTP
block is HF layer 40: it has no attn_hc / ffn_hc (the checkpoint ships no such tensors) and adds the nextn tensors.

The tokenizer is the model's SentencePiece file (tokenizer.model), or the arrays of an existing GGUF with
--tokenizer-from.  The Hugging Face tree's chat_template.jinja is copied to tokenizer.chat_template.

Q6_K, Q4_K and IQ4_XS are encoded by tools/xing4_quant.py: gguf-py ships their decoders but not their encoders, and
the official Q6_K file is the size that matters.  All three encoders are ports of ggml's reference functions and match
them byte for byte (test_xing4_quant.py holds the hashes).

What this file does not do: it does not decide whether a fine-tune is numerically close to the official model, and
it does not run the engine.  `--check` compares the plan with a golden GGUF (names, shapes, tokenizer size); a real
conversion is validated by the engine smoke run, not here.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from xing4_quant import quantize_tensor as quantize_kquant  # noqa: E402  (needs HERE on sys.path first)

ARCH = "xing4_0"
MAX_LAYERS = 40

#: The GGUF types the Xing4 engine reads natively.  IQ4_NL / Q5_0 stay absent: the mmvq whitelist
#: (engine/include/strata/xing4_gguf/own_decode.hpp) has no row path for them.
OUTTYPES = ("bf16", "f16", "q8_0", "q6_k", "q4_k", "iq4_xs")


def read_config(model_dir: str | os.PathLike) -> dict:
    """The fields the mapping reads, with the checks that make a wrong checkpoint fail here and not in the engine."""
    with open(pathlib.Path(model_dir) / "config.json", encoding="utf-8") as fh:
        cfg = json.load(fh)
    required = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
                "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size", "n_shared_experts",
                "first_k_dense_replace", "num_nextn_predict_layers", "max_position_embeddings",
                "rms_norm_eps", "rope_theta", "rope_scaling", "hc_mult", "hc_sinkhorn_iters", "hc_eps",
                "routed_scaling_factor", "scoring_func", "norm_topk_prob", "vocab_size")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise SystemExit("config.json: missing %s" % ", ".join(missing))
    if cfg.get("model_type") not in (None, ARCH) or (cfg.get("architectures") is not None
                                                     and cfg["architectures"] != ["Xing4_0ForCausalLM"]):
        raise SystemExit("config.json: not an xing4_0 model (model_type=%r, architectures=%r)"
                         % (cfg.get("model_type"), cfg.get("architectures")))
    if cfg["num_nextn_predict_layers"] != 1:
        raise SystemExit("config.json: num_nextn_predict_layers=%d; this port implements one MTP block"
                         % cfg["num_nextn_predict_layers"])
    return cfg


@dataclasses.dataclass(frozen=True)
class Part:
    """One source tensor and how it becomes (part of) a GGUF tensor.  The arrays stay in torch orientation."""
    hf: str
    op: str = "weight"          # weight | copy | kv_k | kv_v | expert


@dataclasses.dataclass(frozen=True)
class Target:
    name: str
    parts: tuple[Part, ...]
    kind: str                   # norm | hcfn | bias | router | k_b | weight


def _wt(hf: str, gguf: str, kind: str = "weight") -> Target:
    return Target(gguf, (Part(hf),), kind)


def _cp(hf: str, gguf: str, kind: str = "norm") -> Target:
    return Target(gguf, (Part(hf, "copy"),), kind)


def _layer_targets(i: int, cfg: dict, hc: bool = True) -> list[Target]:
    b = f"model.layers.{i}."
    p = f"blk.{i}."
    out = [
        _cp(b + "input_layernorm.weight", p + "attn_norm.weight"),
        _cp(b + "post_attention_layernorm.weight", p + "ffn_norm.weight"),
        _wt(b + "self_attn.q_a_proj.weight", p + "attn_q_a.weight"),
        _cp(b + "self_attn.q_a_layernorm.weight", p + "attn_q_a_norm.weight"),
        _wt(b + "self_attn.q_b_proj.weight", p + "attn_q_b.weight"),
        _wt(b + "self_attn.kv_a_proj_with_mqa.weight", p + "attn_kv_a_mqa.weight"),
        _cp(b + "self_attn.kv_a_layernorm.weight", p + "attn_kv_a_norm.weight"),
        Target(p + "attn_k_b.weight", (Part(b + "self_attn.kv_b_proj.weight", "kv_k"),), "k_b"),
        Target(p + "attn_v_b.weight", (Part(b + "self_attn.kv_b_proj.weight", "kv_v"),), "weight"),
        _wt(b + "self_attn.o_proj.weight", p + "attn_output.weight"),
    ]
    if hc:
        for k in ("attn", "ffn"):
            out += [
                _wt(b + f"{k}_hc.hc_fn", p + f"hc_{k}_fn.weight", "hcfn"),
                _cp(b + f"{k}_hc.hc_base", p + f"hc_{k}_base.weight", "bias"),
                _cp(b + f"{k}_hc.hc_scale", p + f"hc_{k}_scale.weight", "bias"),
            ]
    return out


def _moe_targets(i: int, cfg: dict) -> list[Target]:
    b = f"model.layers.{i}."
    p = f"blk.{i}."
    n = int(cfg["n_routed_experts"])
    out = [
        _wt(b + "mlp.gate.weight", p + "ffn_gate_inp.weight", "router"),
        _cp(b + "mlp.gate.e_score_correction_bias", p + "exp_probs_b.bias", "bias"),
    ]
    for role in ("gate", "up", "down"):
        out.append(Target(p + f"ffn_{role}_exps.weight",
                          tuple(Part(b + f"mlp.experts.{j}.{role}_proj.weight", "expert") for j in range(n)),
                          "weight"))
        out.append(_wt(b + f"mlp.shared_experts.{role}_proj.weight", p + f"ffn_{role}_shexp.weight"))
    return out


def _dense_targets(i: int) -> list[Target]:
    b = f"model.layers.{i}."
    p = f"blk.{i}."
    return [_wt(b + f"mlp.{role}_proj.weight", p + f"ffn_{role}.weight") for role in ("gate", "up", "down")]


def tensor_targets(cfg: dict, layers: int | None = None) -> list[Target]:
    """Every GGUF tensor of the full model (977) or of the first `layers` blocks, plus head/tokenizer tensors."""
    n = int(cfg["num_hidden_layers"])
    dense = int(cfg["first_k_dense_replace"])
    keep = n if layers is None else max(1, min(int(layers), n))
    out: list[Target] = []
    for i in range(keep):
        out += _layer_targets(i, cfg)
        out += _dense_targets(i) if i < dense else _moe_targets(i, cfg)
    if layers is None:
        i = n                                    # HF layer 40: the MTP block, no hyper-connections in the checkpoint
        out += _layer_targets(i, cfg, hc=False)
        out += _moe_targets(i, cfg)
        b, p = f"model.layers.{i}.", f"blk.{i}.nextn."
        out += [
            _wt(b + "eh_proj.weight", p + "eh_proj.weight"),
            _cp(b + "enorm.weight", p + "enorm.weight"),
            _cp(b + "hnorm.weight", p + "hnorm.weight"),
            _wt(b + "shared_head.head.weight", p + "shared_head_head.weight"),
            _cp(b + "shared_head.norm.weight", p + "shared_head_norm.weight"),
            _wt(b + "embed_tokens.weight", p + "embed_tokens.weight"),
        ]
    out += [
        _wt("model.embed_tokens.weight", "token_embd.weight"),
        _wt("lm_head.weight", "output.weight"),
        _cp("model.norm.weight", "output_norm.weight"),
    ]
    return out


def target_shape(target: Target, source_shapes: dict[str, tuple[int, ...]], cfg: dict) -> tuple[int, ...]:
    """The tensor's shape as the GGUF directory shows it (ggml order)."""
    first = target.parts[0]
    if first.op == "expert":
        s = source_shapes[first.hf]
        return (s[1], s[0], len(target.parts))
    if first.op == "kv_k":
        return (int(cfg["qk_nope_head_dim"]), int(cfg["kv_lora_rank"]), int(cfg["num_attention_heads"]))
    if first.op == "kv_v":
        return (int(cfg["kv_lora_rank"]), int(cfg["v_head_dim"]), int(cfg["num_attention_heads"]))
    return tuple(reversed(source_shapes[first.hf]))


def gguf_type_for(target: Target, outtype: str, gguf) -> object:
    """The type a tensor is written as.  Norms, bases, scales and the router bias are F32 (the official file and the
    engine's small-projection reads); hc_fn is F16; attn_k_b is Q8_0; everything else takes the outtype."""
    T = gguf.GGMLQuantizationType
    if target.kind in ("norm", "bias", "router"):
        return T.F32
    if target.kind == "hcfn":
        return T.F16
    if outtype in ("bf16", "f16"):
        return T.BF16 if outtype == "bf16" else T.F16
    if target.kind == "k_b":
        return T.Q8_0
    return {"q8_0": T.Q8_0, "q6_k": T.Q6_K, "q4_k": T.Q4_K, "iq4_xs": T.IQ4_XS}[outtype]


def metadata_entries(cfg: dict, gen: dict, outtype: str, name: str, basename: str, size_label: str,
                     version: str, gguf) -> list[tuple[str, object, object, object]]:
    """The xing4_0 header the official file carries, rebuilt from config.json / generation_config.json."""
    V = gguf.GGUFValueType
    rs = cfg["rope_scaling"]
    f32 = lambda x: float(np.float32(x))
    ftype = {"bf16": gguf.LlamaFileType.MOSTLY_BF16, "f16": gguf.LlamaFileType.MOSTLY_F16,
             "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0, "q6_k": gguf.LlamaFileType.MOSTLY_Q6_K,
             "q4_k": gguf.LlamaFileType.MOSTLY_Q4_K_M, "iq4_xs": gguf.LlamaFileType.MOSTLY_IQ4_XS}[outtype]
    rms = f32(cfg["rms_norm_eps"])
    nope, rope = int(cfg["qk_nope_head_dim"]), int(cfg["qk_rope_head_dim"])
    kv = int(cfg["kv_lora_rank"])
    return [
        ("general.architecture", ARCH, V.STRING, None),
        ("general.basename", basename, V.STRING, None),
        ("general.file_type", int(ftype), V.UINT32, None),
        ("general.name", name, V.STRING, None),
        ("general.quantization_version", 2, V.UINT32, None),
        ("general.sampling.penalty_repeat", f32(gen.get("repetition_penalty", 1.05)), V.FLOAT32, None),
        ("general.sampling.temp", f32(gen.get("temperature", 1.0)), V.FLOAT32, None),
        ("general.sampling.top_p", f32(gen.get("top_p", 0.95)), V.FLOAT32, None),
        ("general.size_label", size_label, V.STRING, None),
        ("general.type", "model", V.STRING, None),
        ("general.version", version, V.STRING, None),
        (ARCH + ".attention.head_count", int(cfg["num_attention_heads"]), V.UINT32, None),
        (ARCH + ".attention.head_count_kv", 1, V.UINT32, None),
        (ARCH + ".attention.key_length", kv + rope, V.UINT32, None),
        (ARCH + ".attention.key_length_mla", nope + rope, V.UINT32, None),
        (ARCH + ".attention.kv_lora_rank", kv, V.UINT32, None),
        (ARCH + ".attention.layer_norm_rms_epsilon", rms, V.FLOAT32, None),
        (ARCH + ".attention.q_lora_rank", int(cfg["q_lora_rank"]), V.UINT32, None),
        (ARCH + ".attention.value_length", kv, V.UINT32, None),
        (ARCH + ".attention.value_length_mla", int(cfg["v_head_dim"]), V.UINT32, None),
        # the MTP block is one more block: the official file says 41 for 40 trunk layers + 1 nextn block
        (ARCH + ".block_count", int(cfg["num_hidden_layers"]) + int(cfg["num_nextn_predict_layers"]), V.UINT32, None),
        (ARCH + ".context_length", int(cfg["max_position_embeddings"]), V.UINT32, None),
        (ARCH + ".embedding_length", int(cfg["hidden_size"]), V.UINT32, None),
        (ARCH + ".expert_count", int(cfg["n_routed_experts"]), V.UINT32, None),
        (ARCH + ".expert_feed_forward_length", int(cfg["moe_intermediate_size"]), V.UINT32, None),
        (ARCH + ".expert_gating_func", 2, V.UINT32, None),           # sigmoid
        (ARCH + ".expert_group_count", int(cfg.get("n_group", 1)), V.UINT32, None),
        (ARCH + ".expert_group_used_count", int(cfg.get("topk_group", 1)), V.UINT32, None),
        (ARCH + ".expert_shared_count", int(cfg["n_shared_experts"]), V.UINT32, None),
        (ARCH + ".expert_used_count", int(cfg["num_experts_per_tok"]), V.UINT32, None),
        (ARCH + ".expert_weights_norm", bool(cfg["norm_topk_prob"]), V.BOOL, None),
        (ARCH + ".expert_weights_scale", f32(cfg["routed_scaling_factor"]), V.FLOAT32, None),
        (ARCH + ".feed_forward_length", int(cfg["intermediate_size"]), V.UINT32, None),
        (ARCH + ".hyper_connection.count", int(cfg["hc_mult"]), V.UINT32, None),
        (ARCH + ".hyper_connection.epsilon", f32(cfg["hc_eps"]), V.FLOAT32, None),
        (ARCH + ".hyper_connection.sinkhorn_iterations", int(cfg["hc_sinkhorn_iters"]), V.UINT32, None),
        (ARCH + ".leading_dense_block_count", int(cfg["first_k_dense_replace"]), V.UINT32, None),
        (ARCH + ".nextn_predict_layers", int(cfg["num_nextn_predict_layers"]), V.UINT32, None),
        (ARCH + ".rope.dimension_count", rope, V.UINT32, None),
        (ARCH + ".rope.freq_base", f32(cfg["rope_theta"]), V.FLOAT32, None),
        (ARCH + ".rope.scaling.factor", f32(rs["factor"]), V.FLOAT32, None),
        (ARCH + ".rope.scaling.original_context_length", int(rs["original_max_position_embeddings"]), V.UINT32, None),
        (ARCH + ".rope.scaling.type", str(rs["type"]), V.STRING, None),
        (ARCH + ".rope.scaling.yarn_beta_fast", f32(rs["beta_fast"]), V.FLOAT32, None),
        (ARCH + ".rope.scaling.yarn_beta_slow", f32(rs["beta_slow"]), V.FLOAT32, None),
        # the HF file carries only mscale / mscale_all_dim; llama.cpp's DeepSeek family writes 0.1 * mscale_all_dim.
        (ARCH + ".rope.scaling.yarn_log_multiplier", f32(0.1 * float(rs.get("mscale_all_dim", 1.0))), V.FLOAT32, None),
        (ARCH + ".vocab_size", int(cfg["vocab_size"]), V.UINT32, None),
    ]


def tokenizer_arrays(model_dir: str | os.PathLike):
    """(tokens, scores, types, special_ids, chat_template) from tokenizer.model, or from a GGUF with --tokenizer-from."""
    src = pathlib.Path(model_dir)
    try:
        import sentencepiece as spm
    except ImportError:
        raise SystemExit("tokenizer.model needs the 'sentencepiece' package, or pass --tokenizer-from an existing "
                         "xing4_0 GGUF")
    sp = spm.SentencePieceProcessor(model_file=str(src / "tokenizer.model"))
    n = sp.get_piece_size()
    tokens = [sp.id_to_piece(i) for i in range(n)]
    types = [3 if sp.is_control(i) else 2 if sp.is_unknown(i) else 6 if sp.is_byte(i) else 1 for i in range(n)]
    ids = {t: i for i, t in enumerate(tokens)}
    with open(src / "tokenizer_config.json", encoding="utf-8") as fh:
        tc = json.load(fh)
    # The file's added specials (added_tokens_decoder with special=true) get -1000 so they never win a merge;
    # SentencePiece reports 0 for them.  Other control pieces keep their learned score (the official file does).
    frozen = {int(k) for k, v in (tc.get("added_tokens_decoder") or {}).items()
              if isinstance(v, dict) and v.get("special")}
    scores = [-1000.0 if i in frozen else float(sp.get_score(i)) for i in range(n)]
    special = {}
    for role in ("bos", "eos", "unk", "pad"):
        piece = tc.get(role + "_token")
        if isinstance(piece, dict):
            piece = piece.get("content")
        if piece in ids:
            special[role] = ids[piece]
    tpl = ""
    tpl_path = src / "chat_template.jinja"
    if tpl_path.is_file():
        with open(tpl_path, encoding="utf-8", newline="") as fh:
            tpl = fh.read().replace("\r\n", "\n")
    return tokens, scores, types, special, tpl


def _tokenizer_from_gguf(path: str | os.PathLike):
    from gguf_reader import GGUFFile
    g = GGUFFile(path)
    m = g.metadata
    tokens = list(m["tokenizer.ggml.tokens"])
    scores = list(m["tokenizer.ggml.scores"])
    types = list(m["tokenizer.ggml.token_type"])
    special = {}
    for role in ("bos", "eos", "unk", "pad"):
        key = f"tokenizer.ggml.{role}_token_id"
        if key in m:
            special[role] = int(m[key])
    return tokens, scores, types, special, str(m.get("tokenizer.chat_template") or "")


def tokenizer_entries(tokens, scores, types, special, tpl, gguf):
    V = gguf.GGUFValueType
    return [
        ("tokenizer.chat_template", tpl, V.STRING, None),
        ("tokenizer.ggml.add_bos_token", False, V.BOOL, None),
        ("tokenizer.ggml.add_eos_token", False, V.BOOL, None),
        ("tokenizer.ggml.bos_token_id", special.get("bos", 1), V.UINT32, None),
        ("tokenizer.ggml.eos_token_id", special.get("eos", 2), V.UINT32, None),
        ("tokenizer.ggml.model", "llama", V.STRING, None),
        ("tokenizer.ggml.pre", "default", V.STRING, None),
        ("tokenizer.ggml.scores", scores, V.ARRAY, V.FLOAT32),
        ("tokenizer.ggml.token_type", types, V.ARRAY, V.INT32),
        ("tokenizer.ggml.tokens", tokens, V.ARRAY, V.STRING),
    ]


def _source_reader(model_dir: str | os.PathLike, index: dict):
    """(name -> SafeTensors file) reader.  The numpy-only reader handles BF16 exactly, and no torch is needed."""
    from dflash2_pack import SafeTensors
    root = pathlib.Path(model_dir)
    cache: dict[str, object] = {}
    def get(name: str):
        shard = index[name]
        if shard not in cache:
            cache[shard] = SafeTensors(root / shard)
        return cache[shard].get_float32(name)
    def shape(name: str):
        shard = index[name]
        if shard not in cache:
            cache[shard] = SafeTensors(root / shard)
        return tuple(cache[shard].header[name]["shape"])
    return get, shape


def build_array(target: Target, get, cfg: dict) -> np.ndarray:
    first = target.parts[0]
    if first.op == "expert":
        # torch [n_expert, out, in] -> bytes [in, out, n_expert], the official ffn_*_exps layout
        return np.stack([get(p.hf) for p in target.parts], axis=0)
    a = get(first.hf)
    if first.op == "kv_k":
        h = int(cfg["num_attention_heads"])
        nope, v = int(cfg["qk_nope_head_dim"]), int(cfg["v_head_dim"])
        kv = a.reshape(h, nope + v, a.shape[-1])[:, :nope, :].transpose(0, 2, 1)
        return np.ascontiguousarray(kv)
    if first.op == "kv_v":
        h = int(cfg["num_attention_heads"])
        nope, v = int(cfg["qk_nope_head_dim"]), int(cfg["v_head_dim"])
        return np.ascontiguousarray(a.reshape(h, nope + v, a.shape[-1])[:, nope:, :])
    return a


def plan_report(cfg: dict, source_shapes: dict[str, tuple[int, ...]], layers: int | None, golden=None) -> dict:
    """The audit: every target's name and GGUF shape, held against a golden GGUF when one is given."""
    targets = tensor_targets(cfg, layers)
    plan = {t.name: target_shape(t, source_shapes, cfg) for t in targets}
    if len(plan) != len(targets):
        dup = sorted({t.name for t in targets if sum(1 for x in targets if x.name == t.name) > 1})
        raise SystemExit("duplicate GGUF tensor names: %s" % ", ".join(dup[:5]))
    out = {"tensors": len(plan), "plan": plan}
    if golden is not None:
        got = {t.name: tuple(t.shape) for t in golden.tensors}
        out["golden"] = len(got)
        out["missing"] = sorted(set(got) - set(plan))
        out["extra"] = sorted(set(plan) - set(got))
        out["shape_mismatches"] = [(k, plan[k], got[k]) for k in sorted(set(plan) & set(got)) if plan[k] != got[k]]
    return out


def convert(args) -> int:
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf
    from gguf.quants import quantize
    from gguf_reader import GGUFFile

    cfg = read_config(args.model)
    root = pathlib.Path(args.model)
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    get, shape = _source_reader(args.model, index)

    if args.check:
        golden = GGUFFile(args.check)
        rep = plan_report(cfg, {k: shape(k) for k in index}, args.layers, golden)
        print("xing4_convert --check: %d tensors planned, %d in the golden file" % (rep["tensors"], rep["golden"]))
        print("  missing: %d, extra: %d, shape mismatches: %d"
              % (len(rep["missing"]), len(rep["extra"]), len(rep["shape_mismatches"])))
        for k in rep["missing"][:8]:
            print("  missing  ", k)
        for k in rep["extra"][:8]:
            print("  extra    ", k)
        for k, a, b in rep["shape_mismatches"][:8]:
            print("  shape    ", k, a, "!=", b)
        tokens, scores, types, special, tpl = (_tokenizer_from_gguf(golden.path) if args.tokenizer_from
                                               else tokenizer_arrays(args.model))
        gt = list(golden.metadata.get("tokenizer.ggml.tokens", []))
        gs = np.asarray(golden.metadata.get("tokenizer.ggml.scores", []), dtype=np.float32)
        gty = list(golden.metadata.get("tokenizer.ggml.token_type", []))
        same_tokens = tokens == gt
        same_scores = len(scores) == len(gs) and np.array_equal(np.asarray(scores, dtype=np.float32), gs)
        same_types = list(types) == gty
        print("  tokenizer: %d pieces; golden: %d; tokens=%s scores=%s types=%s"
              % (len(tokens), len(gt), same_tokens, same_scores, same_types))
        ok = (not rep["missing"] and not rep["extra"] and not rep["shape_mismatches"]
              and same_tokens and same_scores and same_types)
        return 0 if ok else 1

    if args.tokenizer_from:
        tokens, scores, types, special, tpl = _tokenizer_from_gguf(args.tokenizer_from)
    else:
        tokens, scores, types, special, tpl = tokenizer_arrays(args.model)
    gen_path = root / "generation_config.json"
    gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
    out = pathlib.Path(args.out)
    tmp = out.with_suffix(out.suffix + ".part")
    # Stream each tensor to a spooled temp file: the writer otherwise holds every array until the end (27+ GiB here).
    w = gguf.GGUFWriter(str(tmp), arch=ARCH, use_temp_file=True)
    for key, val, vtype, sub in metadata_entries(cfg, gen, args.outtype, args.name, args.basename,
                                                 args.size_label, args.version, gguf):
        if key == "general.architecture":      # GGUFWriter(arch=...) has already written it
            continue
        w.add_key_value(key, val, vtype, sub)
    for key, val, vtype, sub in tokenizer_entries(tokens, scores, types, special, tpl, gguf):
        w.add_key_value(key, val, vtype, sub)

    targets = tensor_targets(cfg, args.layers)
    shapes = {k: shape(k) for k in index}
    for at, t in enumerate(targets, 1):
        arr = build_array(t, get, cfg)
        qtype = gguf_type_for(t, args.outtype, gguf)
        if qtype == gguf.GGMLQuantizationType.F32:
            data = np.ascontiguousarray(arr, dtype=np.float32)
        elif qtype == gguf.GGMLQuantizationType.F16:
            data = np.ascontiguousarray(arr, dtype=np.float16)
        else:
            arr32 = np.ascontiguousarray(arr, dtype=np.float32)
            # gguf-py has no encoder for the 256-element K-quants; xing4_quant ports ggml's reference ones.
            data = (quantize_kquant(arr32, qtype)
                    if qtype in (gguf.GGMLQuantizationType.Q6_K, gguf.GGMLQuantizationType.Q4_K,
                                 gguf.GGMLQuantizationType.IQ4_XS)
                    else quantize(arr32, qtype))
        w.add_tensor(t.name, data, raw_dtype=qtype)
        if at % 100 == 0 or at == len(targets):
            print("  %d/%d tensors" % (at, len(targets)), flush=True)
    try:
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        os.replace(tmp, out)
    except BaseException:
        try:
            w.close()
        except Exception:
            pass
        raise
    print("wrote %s (%d tensors, %.2f GiB)" % (out, len(targets), out.stat().st_size / (1 << 30)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a Hugging Face Xing4.0-29B-A4B directory (config.json, index, shards, tokenizer.model)")
    ap.add_argument("--out", help="the GGUF to write")
    ap.add_argument("--check", metavar="GOLDEN", help="compare the tensor plan with a golden xing4_0 GGUF and exit")
    ap.add_argument("--outtype", choices=OUTTYPES, default="q6_k")
    ap.add_argument("--layers", type=int, help="convert only the first N blocks (a test file; not runnable)")
    ap.add_argument("--tokenizer-from", help="copy the tokenizer arrays from an existing xing4_0 GGUF")
    ap.add_argument("--name", default="Xing4.0 29B A4B")
    ap.add_argument("--basename", default="Xing4.0")
    ap.add_argument("--size-label", default="29B-A4B")
    ap.add_argument("--version", default="")
    A = ap.parse_args(argv)
    if not A.check and not A.out:
        ap.error("--out is required unless --check is given")
    return convert(A)


if __name__ == "__main__":
    sys.exit(main())
