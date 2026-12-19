"""qwen4_gguf_meta.py - the qwen4exp GGUF header (metadata and tokenizer keys) of Qwen4-35B-A3B, written from what ships with the owner's files:

  * the model facts: the config embedded in the .strata manifest (Hugging Face config.json, text_config);
  * the tokenizer: the Hugging Face repo's tokenizer-compat/tokenizer.json (BPE vocabulary, merges, added tokens) and tokenizer-compat/chat_template.jinja,
    tokenizer_config.json (eos), generation_config.json (sampling defaults);
  * the PLE hash tables (head vocabulary sizes, offsets, multipliers): the keys of the PLE GGUF (Qwen4-35B-A3B-PLE-Q4.gguf / -Q8_0.gguf).

No Unsloth file is needed.  The keys and their order are the ones of Unsloth's UD-Q4_K_XL trunk view (checked key by key against it:
`qwen4_strata_to_gguf.py --check-template FILE`), minus Unsloth's own quantization bookkeeping (quantize.imatrix.*, quantized_by, repo_url, tags).
"""
from __future__ import annotations

import json
import os

import numpy as np


def _tc(manifest: dict) -> dict:
    cfg = manifest["config"]
    tc = dict(cfg["text_config"])
    tc.setdefault("image_token_id", cfg.get("image_token_id", 248056))
    return tc


def tokenizer_arrays(hf_dir: str):
    """(tokens, token_types, merges) as llama.cpp stores them for Qwen4: ids below 248044 from the BPE vocabulary (type 1), the added tokens by id (type 3, control),
    and the unused ids up to the 248320-entry embedding as "[PAD<id>]" (type 5)."""
    p = os.path.join(hf_dir, "tokenizer-compat", "tokenizer.json")
    with open(p, encoding="utf-8") as f:
        t = json.load(f)
    vocab = t["model"]["vocab"]
    n_base = len(vocab)
    tokens = [None] * 248320
    for s, i in vocab.items():
        tokens[i] = s
    types = [1] * 248320
    for a in t["added_tokens"]:
        tokens[a["id"]] = a["content"]
        types[a["id"]] = 3
    for i in range(248320):
        if tokens[i] is None:
            tokens[i] = "[PAD%d]" % i
            types[i] = 5
    merges = [m if isinstance(m, str) else " ".join(m) for m in t["model"]["merges"]]
    if n_base != 248044:
        raise SystemExit("tokenizer.json: %d base tokens, expected 248044" % n_base)
    return tokens, types, merges


def ple_keys(ple_gguf: str, gguf):
    reader = gguf.GGUFReader(ple_gguf)
    fields = reader.fields
    prefix = "qwen4exp.ple."
    keys = ("head_offsets", "head_vocab_sizes", "layer_multipliers")
    missing = [prefix + key for key in keys if prefix + key not in fields]
    if missing:
        name = os.path.basename(ple_gguf)
        raise SystemExit(f"{name} is missing required PLE metadata: {', '.join(missing)}. "
                         "Use the PLE companion for this model and tensor layout.")
    out = {}
    for key in keys:
        out[key] = [int(value) for value in fields[prefix + key].contents()]
    return out


def entries(manifest: dict, hf_dir: str, ple_gguf: str, tier: str, alignment: int, gguf):
    """[(key, value, GGUFValueType, sub-type or None)] in the template's order."""
    V = gguf.GGUFValueType
    tc = _tc(manifest)
    gen = {}
    gp = os.path.join(hf_dir, "generation_config.json")
    if os.path.exists(gp):
        gen = json.load(open(gp, encoding="utf-8"))
    tcfg = json.load(open(os.path.join(hf_dir, "tokenizer-compat", "tokenizer_config.json"), encoding="utf-8"))
    chat = open(os.path.join(hf_dir, "tokenizer-compat", "chat_template.jinja"), encoding="utf-8", newline="").read().replace("\r\n", "\n")   # the repo file has CRLF line ends; llama.cpp stores LF
    tokens, types, merges = tokenizer_arrays(hf_dir)
    ple = ple_keys(ple_gguf, gguf)
    n = int(tc["num_hidden_layers"])
    lt = tc["layer_types"]
    ratio = int(tc["indexer_compress_ratio"])
    eos = tcfg.get("eos_token")
    eos_id = tokens.index(eos) if isinstance(eos, str) and eos in tokens else 248046
    rp = tc["rope_parameters"]
    head_dim = int(tc["head_dim"])
    rope_dim = int(round(head_dim * float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))))
    sec = [int(x) for x in rp["mrope_section"]] + [0]
    u32, i32, f32, st, bo, u64 = V.UINT32, V.INT32, V.FLOAT32, V.STRING, V.BOOL, V.UINT64
    arr = V.ARRAY
    top_p = float(gen.get("top_p", 0.95))
    e = [
        ("general.alignment", alignment, u32, None),
        ("general.name", "Qwen4-35B-A3B-%s" % tier.capitalize() if tier else "Qwen4-35B-A3B", st, None),
        ("general.type", "model", st, None),
        ("general.license", "apache-2.0", st, None),
        ("general.quantization_version", 2, u32, None),
        ("general.size_label", "256x23B", st, None),
        ("general.sampling.temp", float(gen.get("temperature", 1.0)), f32, None),
        ("general.sampling.top_k", int(gen.get("top_k", 20)), i32, None),
        ("general.sampling.top_p", top_p, f32, None),
        ("qwen4exp.attention.compress_ratios", [ratio if x == "full_attention" else 0 for x in lt], arr, i32),
        ("qwen4exp.attention.head_count", int(tc["num_attention_heads"]), u32, None),
        ("qwen4exp.attention.head_count_kv", int(tc["num_key_value_heads"]), u32, None),
        ("qwen4exp.attention.indexer.head_count", int(tc["indexer_n_heads"]), u32, None),
        ("qwen4exp.attention.indexer.key_length", int(tc["indexer_head_dim"]), u32, None),
        ("qwen4exp.attention.indexer.top_k", int(tc["indexer_budget"]), u32, None),
        ("qwen4exp.attention.key_length", head_dim, u32, None),
        ("qwen4exp.attention.layer_norm_rms_epsilon", float(np.float32(tc["rms_norm_eps"])), f32, None),
        ("qwen4exp.attention.recurrent_layers", [x == "linear_attention" for x in lt], arr, bo),
        ("qwen4exp.attention.value_length", head_dim, u32, None),
        ("qwen4exp.block_count", n, u32, None),
        ("qwen4exp.context_length", int(tc["max_position_embeddings"]), u32, None),
        ("qwen4exp.embedding_length", int(tc["hidden_size"]), u32, None),
        ("qwen4exp.embedding_length_per_layer_input", int(tc["ple_embed_dim"]) // (int(tc["ngram_size"]) - 1) // int(tc["heads_per_ngram"]), u32, None),
        ("qwen4exp.expert_count", int(tc["num_experts"]), u32, None),
        ("qwen4exp.expert_feed_forward_length", int(tc["moe_intermediate_size"]), u32, None),
        ("qwen4exp.expert_shared_feed_forward_length", int(tc["shared_expert_intermediate_size"]), u32, None),
        ("qwen4exp.expert_used_count", int(tc["num_experts_per_tok"]), u32, None),
        ("qwen4exp.full_attention_interval", int(tc["full_attention_interval"]), u32, None),
        ("qwen4exp.hyper_connection.count", int(tc["hc_count"]), u32, None),
        ("qwen4exp.hyper_connection.low_rank", int(tc["hc_lowrank"]), u32, None),
        ("qwen4exp.ple.conv_kernel", int(tc["ple_conv_kernel_size"]), u32, None),
        ("qwen4exp.ple.eos_token_id", int(tc["eos_token_id"]), u32, None),
        ("qwen4exp.ple.head_offsets", ple["head_offsets"], arr, u64),
        ("qwen4exp.ple.head_vocab_sizes", ple["head_vocab_sizes"], arr, u64),
        ("qwen4exp.ple.heads_per_ngram", int(tc["heads_per_ngram"]), u32, None),
        ("qwen4exp.ple.image_token_id", int(tc["image_token_id"]), u32, None),
        ("qwen4exp.ple.layer_multipliers", ple["layer_multipliers"], arr, u64),
        ("qwen4exp.ple.layers", [int(x) - 1 for x in tc["ple_layer_ids"]], arr, i32),
        ("qwen4exp.ple.ngram_size", int(tc["ngram_size"]), u32, None),
        ("qwen4exp.rope.dimension_count", rope_dim, u32, None),
        ("qwen4exp.rope.dimension_sections", sec, arr, i32),
        ("qwen4exp.rope.freq_base", float(np.float32(rp["rope_theta"])), f32, None),
        ("qwen4exp.ssm.conv_kernel", int(tc["linear_conv_kernel_dim"]), u32, None),
        ("qwen4exp.ssm.group_count", int(tc["linear_num_key_heads"]), u32, None),
        ("qwen4exp.ssm.inner_size", int(tc["linear_num_value_heads"]) * int(tc["linear_value_head_dim"]), u32, None),
        ("qwen4exp.ssm.state_size", int(tc["linear_key_head_dim"]), u32, None),
        ("qwen4exp.ssm.time_step_rank", int(tc["linear_num_value_heads"]), u32, None),
        ("tokenizer.chat_template", chat, st, None),
        ("tokenizer.ggml.add_bos_token", False, bo, None),
        ("tokenizer.ggml.add_eos_token", False, bo, None),
        ("tokenizer.ggml.clean_spaces", False, bo, None),
        ("tokenizer.ggml.eos_token_id", eos_id, u32, None),
        ("tokenizer.ggml.merges", merges, arr, st),
        ("tokenizer.ggml.model", "gpt2", st, None),
        ("tokenizer.ggml.padding_token_id", int(tc.get("pad_token_id") or tc["eos_token_id"]), u32, None),
        ("tokenizer.ggml.pre", "qwen4", st, None),
        ("tokenizer.ggml.token_type", types, arr, i32),
        ("tokenizer.ggml.tokens", tokens, arr, st),
    ]
    return e


def write(w, ents):
    for k, v, t, sub in ents:
        w.add_key_value(k, v, t, sub)


def diff_template(ents, template_gguf: str, gguf):
    """Key-by-key comparison with another GGUF's header (type and value); returns a list of problems (empty = every written key equals the template's)."""
    r = gguf.GGUFReader(template_gguf)
    bad = []
    mine = {k: (v, t, sub) for k, v, t, sub in ents}
    for k, (v, t, sub) in mine.items():
        # the alignment is the caller's choice, the name carries the tier, and Unsloth's file carries an older revision of the repo's chat template
        # (the current one writes the <think> prefix of a prefilled reply differently; it is not read by the engine)
        if k in ("general.alignment", "general.name", "tokenizer.chat_template"):
            continue
        f = r.fields.get(k)
        if f is None:
            bad.append("%s: not in the template" % k)
            continue
        tv = f.contents()
        if isinstance(v, list):
            same = [str(x) for x in list(tv)] == [str(x) for x in v]
            if k.endswith("recurrent_layers"):
                same = [bool(x) for x in tv] == [bool(x) for x in v]
        elif isinstance(v, float):
            same = abs(float(tv) - v) < 1e-12 + 1e-7 * abs(v)
        else:
            same = tv == v
        if not same:
            bad.append("%s: %r vs %r" % (k, str(v)[:60], str(tv)[:60]))
        want_types = [t.name] if sub is None else [t.name, sub.name]
        got = [x.name for x in f.types]
        if want_types != got:
            bad.append("%s: type %s vs %s" % (k, want_types, got))
    skipped = [k for k in r.fields if not k.startswith("GGUF.") and k not in mine and not k.startswith("quantize.") and k not in (
        "general.architecture", "general.file_type", "general.quantized_by", "general.repo_url", "general.tags")]
    for k in skipped:
        bad.append("%s: in the template, not written" % k)
    return bad
