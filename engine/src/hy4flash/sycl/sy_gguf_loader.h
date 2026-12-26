// SPDX-License-Identifier: MIT
// sy_gguf_loader.h - Native 2-shard GGUF loader for AngelSlim/Hy4.1-flash-GGUF (Q4_K_M, IQ2_AH, IQ2_CH, Q3_K)
// on Intel Arc SYCL (Xe2 bmg-g31/bmg-g21 + Alchemist acm-g10 / spir64 fallback).
// Auto-detects GGUF vs legacy .strata while keeping 100% read-only legacy .strata compatibility!
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "hy4_manifest.h"
#include "strata/artifact/gguf_reader.hpp"
#include "sy_common.h"
#include "sy_xe2_esimd.hpp"

namespace hy4s {

// Detect whether a file starts with the 4-byte "GGUF" magic.
inline bool is_gguf_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4] = {};
    const size_t n = std::fread(magic, 1, 4, f);
    std::fclose(f);
    return n == 4 && std::memcmp(magic, "GGUF", 4) == 0;
}

// Auto-discover companion Engram file (`*-00002-of-00002.gguf` or sibling `ngram.gguf`) from trunk GGUF if --engram omitted.
inline std::string discover_gguf_shard2(const std::string& shard1_path) {
    const std::string needle = "-00001-of-00002.gguf";
    const size_t pos = shard1_path.rfind(needle);
    if (pos != std::string::npos) {
        std::string cand = shard1_path.substr(0, pos) + "-00002-of-00002.gguf";
        if (std::filesystem::exists(cand)) return cand;
    }
    // Check sibling un-numbered Engram table (GSQ-RCO `ngram.gguf`) and deduplicated shared Hy4.1 shard 2
    const std::filesystem::path dir = std::filesystem::path(shard1_path).parent_path();
    for (const char* name : {
             "ngram.gguf",
             "engram.gguf",
             "Hy4.1-flash-ngram.gguf",
             "Hy4.1-flash-Engram-00002-of-00002.gguf",
             "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf",
             "Hy4.1-flash-IQ2_AH-00002-of-00002.gguf",
             "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf",
             "Hy4.1-flash-Q3_K-00002-of-00002.gguf"}) {
        const std::filesystem::path p = dir / name;
        if (std::filesystem::exists(p)) return p.string();
    }
    return {};
}

inline const char* gguf_fmt_name(int fmt) {
    switch (fmt) {
        case FMT_GGUF_F32:     return "F32";
        case FMT_GGUF_F16:     return "F16";
        case FMT_GGUF_Q8_0:    return "Q8_0";
        case FMT_GGUF_Q1_0:    return "Q1_0";
        case FMT_GGUF_Q2_K:    return "Q2_K";
        case FMT_GGUF_Q3_K:    return "Q3_K";
        case FMT_GGUF_Q4_K:    return "Q4_K";
        case FMT_GGUF_Q5_K:    return "Q5_K";
        case FMT_GGUF_Q6_K:    return "Q6_K";
        case FMT_GGUF_IQ2_XXS: return "IQ2_XXS";
        case FMT_GGUF_IQ2_XS:  return "IQ2_XS";
        case FMT_GGUF_IQ2_S:   return "IQ2_S";
        case FMT_GGUF_IQ3_XXS: return "IQ3_XXS";
        case FMT_GGUF_IQ3_S:   return "IQ3_S";
        case FMT_GGUF_IQ4_NL:  return "IQ4_NL";
        case FMT_GGUF_IQ4_XS:  return "IQ4_XS";
        case FMT_GGUF_BF16:    return "BF16";
        default:               return "UNKNOWN";
    }
}

// GGUF-specific Engram metadata parsed from Shard 1 `hy_v4_flash.ple.*` & `hy_v4_flash.engram.*` KV keys.
struct GgufEngramMeta {
    int32_t layers[4] = {1, 11, 21, 31};
    int32_t ngram_size = 3;
    int32_t heads_per_ngram = 8;
    int32_t head_dim = 96;
    int32_t pad_token = 120002;
    uint64_t total_rows = 0;
    std::vector<int32_t> token_map;          // [120832]
    std::vector<uint64_t> layer_multipliers; // [4 * 3 = 12]
    std::vector<uint64_t> head_offsets;      // [4 * 16 = 64]
    std::vector<uint64_t> head_vocab_sizes;  // [4 * 16 = 64]
    bool valid = false;
};

// Descriptor for one routed expert bank layer `blk.{L}.ffn_{gate,up,down}_exps.weight` in trunk GGUF.
// Supports arbitrary per-layer mixed (gate_fmt, up_fmt, dn_fmt) quant assignments (e.g. GSQ-RCO packs).
struct GgufExpertLayerDesc {
    int layer_id = 0;           // 1..41 (or 42 for MTP)
    int gate_fmt = 0;           // FMT_GGUF_* for ffn_gate_exps.weight
    int up_fmt = 0;             // FMT_GGUF_* for ffn_up_exps.weight (may differ from gate_fmt!)
    int dn_fmt = 0;             // FMT_GGUF_* for ffn_down_exps.weight
    int gu_fmt = 0;             // legacy alias == gate_fmt
    uint64_t gate_off = 0;      // absolute file byte offset in trunk GGUF
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    size_t gate_exp_bytes = 0;  // bytes per single expert [1536, 1536]
    size_t up_exp_bytes = 0;
    size_t down_exp_bytes = 0;
    int n_experts = 512;
    int dim = 1536;
    int ff = 1536;
};

struct GgufModelInfo {
    std::string shard1_path;
    std::string shard2_path;
    std::unique_ptr<strata::GgufFile> gf;
    GgufEngramMeta engram_meta;
    std::vector<GgufExpertLayerDesc> expert_layers;  // [41] for target layers 1..41
    bool has_blk42_mtp = false;
    GgufExpertLayerDesc blk42_experts;
    float swiglu_clamp = 10.0f;
    float default_temp = 0.9f;
    float default_top_p = 1.0f;
    int default_top_k = -1;
    bool add_bos_token = false;
    std::string chat_template;
    std::string quant_label;    // e.g. "IQ2_CH", "IQ2_AH", "Q4_K_M", "Q3_K"
};

// Direct GGUF v3 scanner to extract a full int32/uint32 metadata array (e.g. 120,832-entry `hy_v4_flash.engram.token_map`)
// without hitting GgufFile's 64-item sample cap on large arrays!
inline bool read_gguf_full_i32_array(const std::string& path, const std::string& target_key, std::vector<int32_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    auto rd_bytes = [&](void* dst, size_t n) -> bool { return std::fread(dst, 1, n, f) == n; };
    auto skip_bytes = [&](uint64_t n) -> bool {
#ifdef _WIN32
        return _fseeki64(f, static_cast<long long>(n), SEEK_CUR) == 0;
#else
        return fseeko(f, static_cast<off_t>(n), SEEK_CUR) == 0;
#endif
    };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_bytes(&magic, 4) || !rd_bytes(&ver, 4) || !rd_bytes(&n_tensors, 8) || !rd_bytes(&n_kv, 8) || magic != 0x46554747u) {
        std::fclose(f);
        return false;
    }
    auto scalar_sz = [](uint32_t t) -> size_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    auto skip_val = [&](auto&& self, uint32_t t) -> bool {
        if (t == 8) {
            uint64_t len = 0;
            return rd_bytes(&len, 8) && skip_bytes(len);
        }
        if (t == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd_bytes(&et, 4) || !rd_bytes(&cnt, 8)) return false;
            const size_t ssz = scalar_sz(et);
            if (ssz > 0) return skip_bytes(cnt * ssz);
            for (uint64_t i = 0; i < cnt; ++i) if (!self(self, et)) return false;
            return true;
        }
        const size_t ssz = scalar_sz(t);
        return ssz > 0 && skip_bytes(ssz);
    };
    bool found = false;
    for (uint64_t k = 0; k < n_kv; ++k) {
        uint64_t klen = 0;
        if (!rd_bytes(&klen, 8) || klen > (1ull << 20)) break;
        std::string key(static_cast<size_t>(klen), '\0');
        if (!rd_bytes(key.data(), key.size())) break;
        uint32_t vtype = 0;
        if (!rd_bytes(&vtype, 4)) break;
        if (key == target_key && vtype == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (rd_bytes(&et, 4) && rd_bytes(&cnt, 8) && (et == 4 || et == 5) && cnt <= (1ull << 24)) {
                out.resize(static_cast<size_t>(cnt));
                found = rd_bytes(out.data(), static_cast<size_t>(cnt) * 4);
            }
            break;
        }
        if (!skip_val(skip_val, vtype)) break;
    }
    std::fclose(f);
    return found;
}

inline bool parse_gguf_hy41_geometry(const strata::GgufFile& f, hy4::Manifest& man,
                                     GgufModelInfo& info, std::string& err) {
    auto get_s = [&](const char* k) -> std::string {
        const auto* v = f.get(k);
        return v ? v->s : std::string();
    };
    auto get_u = [&](const char* k, uint64_t def = 0) -> uint64_t {
        const auto* v = f.get(k);
        return (v && v->is_num()) ? v->u : def;
    };
    auto get_f = [&](const char* k, double def = 0.0) -> double {
        const auto* v = f.get(k);
        return (v && v->is_num()) ? v->num() : def;
    };
    auto get_arr = [&](const char* k) -> std::vector<uint64_t> {
        std::vector<uint64_t> out;
        const auto* v = f.get(k);
        if (!v) return out;
        out.reserve(v->items.size());
        for (const auto& e : v->items) out.push_back(e.u);
        return out;
    };
    auto get_iarr = [&](const char* k) -> std::vector<int32_t> {
        std::vector<int32_t> out;
        const auto* v = f.get(k);
        if (!v) return out;
        if (v->count > v->items.size() && !f.path().empty()) {
            if (read_gguf_full_i32_array(f.path(), k, out)) return out;
        }
        out.reserve(v->items.size());
        for (const auto& e : v->items) out.push_back(static_cast<int32_t>(e.u));
        return out;
    };

    const std::string arch = get_s("general.architecture");
    if (arch != "hy_v4_flash") {
        err = "GGUF architecture is '" + arch + "', expected 'hy_v4_flash'";
        return false;
    }

    auto& c = man.c;
    const int block_count = static_cast<int>(get_u("hy_v4_flash.block_count", 43));
    const int default_mtp = (block_count > 42) ? (block_count - 42) : 0;
    const int n_mtp = static_cast<int>(get_u("hy_v4_flash.nextn_predict_layers", static_cast<uint64_t>(default_mtp)));
    c.n_layers = block_count - n_mtp;  // 42 target layers
    c.hidden = static_cast<int>(get_u("hy_v4_flash.embedding_length", 3072));
    c.vocab = static_cast<int>(get_u("hy_v4_flash.vocab_size", 120832));
    c.n_experts = static_cast<int>(get_u("hy_v4_flash.expert_count", 512));
    c.top_k = static_cast<int>(get_u("hy_v4_flash.expert_used_count", 16));
    c.q_lora = static_cast<int>(get_u("hy_v4_flash.attention.q_lora_rank", 1024));
    c.kv_lora = static_cast<int>(get_u("hy_v4_flash.attention.kv_lora_rank", 512));
    c.window = static_cast<int>(get_u("hy_v4_flash.attention.sliding_window", 512));
    c.kpool = static_cast<int>(get_u("hy_v4_flash.attention.indexer.kpool", 4));
    c.rms_eps = static_cast<float>(get_f("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5));
    c.hc_eps = static_cast<float>(get_f("hy_v4_flash.hyper_connection.epsilon", 1e-6));
    c.hc_mag = static_cast<float>(get_f("hy_v4_flash.hyper_connection.magnitude", 2.0));
    c.routed_scale = static_cast<float>(get_f("hy_v4_flash.expert_weights_scale", 3.998));
    c.theta_sparse = get_f("hy_v4_flash.rope.freq_base", 10000000.0);
    c.theta_swa = get_f("hy_v4_flash.rope.freq_base_swa", 10000.0);
    c.eos = static_cast<int>(get_u("tokenizer.ggml.eos_token_id", 120025));

    // Sampling & BOS defaults from official model card / GGUF KV
    info.default_temp = static_cast<float>(get_f("general.sampling.temp", 0.9));
    info.default_top_p = static_cast<float>(get_f("general.sampling.top_p", 1.0));
    info.default_top_k = static_cast<int>(get_f("general.sampling.top_k", -1.0));
    info.add_bos_token = (get_u("tokenizer.ggml.add_bos_token", 0) != 0);
    info.chat_template = get_s("tokenizer.chat_template");
    man.chat_template = info.chat_template;

    // SwiGLU clamp (official Hy4.1 = 10.0 across all 43 blocks)
    info.swiglu_clamp = 10.0f;
    if (const auto* scv = f.get("hy_v4_flash.swiglu_clamp_exp")) {
        if (!scv->items.empty()) info.swiglu_clamp = static_cast<float>(scv->items[0].num());
        else if (scv->is_num()) info.swiglu_clamp = static_cast<float>(scv->num());
    }

    // Per-layer SWA pattern and head counts
    const auto swa_pat = get_arr("hy_v4_flash.attention.sliding_window_pattern");
    const auto head_cnt = get_arr("hy_v4_flash.attention.head_count");
    c.is_swa.assign(c.n_layers, 0);
    c.heads_sparse = 32;
    c.heads_swa = 64;
    for (int il = 0; il < c.n_layers; ++il) {
        const bool swa = (il < static_cast<int>(swa_pat.size())) ? (swa_pat[il] != 0)
                                                                 : !(il == 0 || il == 1 || ((il - 1) % 4 == 0));
        c.is_swa[il] = swa ? 1 : 0;
        if (il < static_cast<int>(head_cnt.size())) {
            if (swa) c.heads_swa = static_cast<int>(head_cnt[il]);
            else c.heads_sparse = static_cast<int>(head_cnt[il]);
        }
    }

    // Parse Engram metadata (`hy_v4_flash.ple.*` & `hy_v4_flash.engram.*`)
    auto& em = info.engram_meta;
    em.ngram_size = static_cast<int32_t>(get_u("hy_v4_flash.ple.ngram_size", 3));
    em.heads_per_ngram = static_cast<int32_t>(get_u("hy_v4_flash.ple.heads_per_ngram", 8));
    em.head_dim = static_cast<int32_t>(get_u("hy_v4_flash.embedding_length_per_layer_input", 96));
    em.pad_token = static_cast<int32_t>(get_u("hy_v4_flash.engram.pad_token_id", 120002));
    const auto pl = get_arr("hy_v4_flash.ple.layers");
    if (pl.size() == 4) {
        for (int i = 0; i < 4; ++i) em.layers[i] = static_cast<int32_t>(pl[i]);
    }
    em.layer_multipliers = get_arr("hy_v4_flash.ple.layer_multipliers");
    em.head_offsets = get_arr("hy_v4_flash.ple.head_offsets");
    em.head_vocab_sizes = get_arr("hy_v4_flash.ple.head_vocab_sizes");
    em.token_map = get_iarr("hy_v4_flash.engram.token_map");
    if (em.token_map.empty()) em.token_map = get_iarr("hy_v4_flash.ple.token_map");
    uint64_t total_rows = 0;
    for (uint64_t v : em.head_vocab_sizes) total_rows += v;
    em.total_rows = total_rows;
    em.valid = (em.layer_multipliers.size() == static_cast<size_t>(4 * em.ngram_size) &&
                em.head_offsets.size() == 64 && em.head_vocab_sizes.size() == 64 && total_rows > 0);

    // Record routed expert layers 1..41 (+ blk.42 MTP if present)
    info.expert_layers.clear();
    const uint64_t data_start = f.data_start();
    for (int il = 1; il < c.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const auto* tg = f.find(p + "ffn_gate_exps.weight");
        const auto* tu = f.find(p + "ffn_up_exps.weight");
        const auto* td = f.find(p + "ffn_down_exps.weight");
        if (!tg || !tu || !td) {
            err = "GGUF missing routed expert tensors at layer " + std::to_string(il);
            return false;
        }
        GgufExpertLayerDesc d;
        d.layer_id = il;
        d.gate_fmt = gguf_type_to_fmt(static_cast<int>(tg->type));
        d.up_fmt = gguf_type_to_fmt(static_cast<int>(tu->type));
        d.dn_fmt = gguf_type_to_fmt(static_cast<int>(td->type));
        d.gu_fmt = d.gate_fmt;
        d.gate_off = data_start + tg->offset;
        d.up_off = data_start + tu->offset;
        d.down_off = data_start + td->offset;
        d.dim = static_cast<int>(tg->shape.size() >= 1 ? tg->shape[0] : 1536);
        d.ff = static_cast<int>(tg->shape.size() >= 2 ? tg->shape[1] : 1536);
        d.n_experts = static_cast<int>(tg->shape.size() >= 3 ? tg->shape[2] : 512);
        d.gate_exp_bytes = static_cast<size_t>(d.ff) * gguf_row_bytes(d.gate_fmt, d.dim);
        d.up_exp_bytes = static_cast<size_t>(d.ff) * gguf_row_bytes(d.up_fmt, d.dim);
        d.down_exp_bytes = static_cast<size_t>(d.dim) * gguf_row_bytes(d.dn_fmt, d.ff);
        info.expert_layers.push_back(d);
    }

    // Classify quant tier label for user-facing INFO/stderr logs
    if (!info.expert_layers.empty()) {
        const int g0 = info.expert_layers[0].gate_fmt;
        const int u0 = info.expert_layers[0].up_fmt;
        const int d0 = info.expert_layers[0].dn_fmt;
        bool uniform = (g0 == u0);
        for (const auto& el : info.expert_layers) {
            if (el.gate_fmt != g0 || el.up_fmt != u0 || el.dn_fmt != d0) { uniform = false; break; }
        }
        if (!uniform) {
            info.quant_label = std::string("MIXED(") + gguf_fmt_name(g0) + "/" + gguf_fmt_name(d0) + ")";
        } else if (g0 == FMT_GGUF_IQ2_XXS && d0 == FMT_GGUF_IQ3_XXS) info.quant_label = "IQ2_CH";
        else if (g0 == FMT_GGUF_IQ2_XXS && d0 == FMT_GGUF_Q4_K) info.quant_label = "IQ2_AH";
        else if (g0 == FMT_GGUF_Q4_K) info.quant_label = "Q4_K_M";
        else if (g0 == FMT_GGUF_Q3_K) info.quant_label = "Q3_K";
        else info.quant_label = gguf_fmt_name(g0);
    }

    // Check blk.42 built-in MTP
    if (n_mtp > 0) {
        const auto* tg = f.find("blk.42.ffn_gate_exps.weight");
        const auto* tu = f.find("blk.42.ffn_up_exps.weight");
        const auto* td = f.find("blk.42.ffn_down_exps.weight");
        if (tg && tu && td) {
            info.has_blk42_mtp = true;
            auto& d = info.blk42_experts;
            d.layer_id = 42;
            d.gate_fmt = gguf_type_to_fmt(static_cast<int>(tg->type));
            d.up_fmt = gguf_type_to_fmt(static_cast<int>(tu->type));
            d.dn_fmt = gguf_type_to_fmt(static_cast<int>(td->type));
            d.gu_fmt = d.gate_fmt;
            d.gate_off = data_start + tg->offset;
            d.up_off = data_start + tu->offset;
            d.down_off = data_start + td->offset;
            d.dim = static_cast<int>(tg->shape[0]);
            d.ff = static_cast<int>(tg->shape[1]);
            d.n_experts = static_cast<int>(tg->shape[2]);
            d.gate_exp_bytes = static_cast<size_t>(d.ff) * gguf_row_bytes(d.gate_fmt, d.dim);
            d.up_exp_bytes = static_cast<size_t>(d.ff) * gguf_row_bytes(d.up_fmt, d.dim);
            d.down_exp_bytes = static_cast<size_t>(d.dim) * gguf_row_bytes(d.dn_fmt, d.ff);
        }
    }
    return true;
}

// Map a GGUF tensor name in Shard 1 to Strata's canonical internal name used by Runner (sy_graph.h).
// Returns empty string for routed expert banks (`ffn_*_exps.weight`) which are handled by SyGgufExperts.
inline std::string map_gguf_trunk_name(const std::string& gname) {
    if (gname == "token_embd.weight") return "model.embed_tokens.weight";
    if (gname == "output.weight") return "lm_head.weight";
    if (gname == "output_norm.weight") return "model.norm.weight";
    if (gname == "output_hc_base.weight") return "model.hc_head.hc_head_base";
    if (gname == "output_hc_fn.weight") return "model.hc_head.hc_head_fn";
    if (gname == "output_hc_scale.weight") return "model.hc_head.hc_head_scale";
    if (gname.rfind("blk.", 0) != 0) return {};

    const size_t dot1 = gname.find('.', 4);
    if (dot1 == std::string::npos) return {};
    const int il = std::atoi(gname.substr(4, dot1 - 4).c_str());
    const std::string rest = gname.substr(dot1 + 1);

    // Routed experts are managed separately by SyGgufExperts (4-tier VRAM/RAM/SSD pool)
    if (rest == "ffn_gate_exps.weight" || rest == "ffn_up_exps.weight" || rest == "ffn_down_exps.weight") {
        return {};
    }

    const std::string L = "model.layers." + std::to_string(il);
    const std::string pa = L + ".self_attn";
    const std::string pm = L + ".mlp";
    const std::string pi = L + ".self_attn.compressed_indexer";
    const std::string pe = L + ".engram_layer";

    // Norms & iHC
    if (rest == "attn_norm.weight") return L + ".input_layernorm.weight";
    if (rest == "post_attention_norm.weight") return pa + ".post_proj_norm.weight";
    if (rest == "ffn_norm.weight") return L + ".post_attention_layernorm.weight";
    if (rest == "post_ffw_norm.weight") return il == 0 ? (pm + ".post_fc2_norm.weight") : (pm + ".combine_output_norm.weight");
    if (rest == "hc_attn_base.weight") return L + ".hc_attn_layer.hc_pre.hc_base";
    if (rest == "hc_attn_fn.weight") return L + ".hc_attn_layer.hc_pre.hc_fn";
    if (rest == "hc_attn_scale.weight") return L + ".hc_attn_layer.hc_pre.hc_scale";
    if (rest == "hc_ffn_base.weight") return L + ".hc_mlp_layer.hc_pre.hc_base";
    if (rest == "hc_ffn_fn.weight") return L + ".hc_mlp_layer.hc_pre.hc_fn";
    if (rest == "hc_ffn_scale.weight") return L + ".hc_mlp_layer.hc_pre.hc_scale";

    // MLA Attention
    if (rest == "attn_q_a_norm.weight") return pa + ".q_a_layernorm.weight";
    if (rest == "attn_kv_a_norm.weight") return pa + ".kv_a_layernorm.weight";
    if (rest == "attn_sinks.weight") return pa + ".learnable_sink_param";
    if (rest == "attn_q_a.weight") return pa + ".q_a_proj.weight";
    if (rest == "attn_q_b.weight") return pa + ".q_b_proj.weight";
    if (rest == "attn_kv_a_mqa.weight") return pa + ".kv_a_proj_with_mqa.weight";
    if (rest == "attn_k_b.weight") return pa + ".attn_k_b.weight";
    if (rest == "attn_v_b.weight") return pa + ".attn_v_b.weight";
    if (rest == "attn_gate.weight") return pa + ".linear_gate.weight";
    if (rest == "attn_output.weight") return pa + ".o_proj.weight";

    // Dense MLP (blk.0) & LatentMoE shared / bottleneck / router (blk.1..42)
    if (rest == "ffn_gate.weight") return pm + ".gate_proj.weight";
    if (rest == "ffn_up.weight") return pm + ".up_proj.weight";
    if (rest == "ffn_down.weight") return pm + ".down_proj.weight";
    if (rest == "ffn_gate_inp.weight") return pm + ".gate.weight";
    if (rest == "exp_probs_b.bias") return pm + ".gate.e_score_correction_bias";
    if (rest == "ffn_routed_down.weight") return pm + ".routed_expert_down_proj.weight";
    if (rest == "ffn_routed_up.weight") return pm + ".routed_expert_up_proj.weight";
    if (rest == "ffn_gate_shexp.weight") return pm + ".shared_experts.gate_proj.weight";
    if (rest == "ffn_up_shexp.weight") return pm + ".shared_experts.up_proj.weight";
    if (rest == "ffn_down_shexp.weight") return pm + ".shared_experts.down_proj.weight";

    // DSA Indexer
    if (rest == "indexer.attn_k.weight") return pi + ".token_key_projection.weight";
    if (rest == "indexer.k_norm.weight") return pi + ".token_key_norm.weight";
    if (rest == "indexer_compressor_value.weight") return pi + ".key_value_projection.weight";
    if (rest == "indexer_compressor_gate.weight") return pi + ".key_gate_projection.weight";
    if (rest == "indexer_compressor_ape.weight") return pi + ".intra_group_ape";
    if (rest == "indexer_compressor_norm.weight") return pi + ".key_norm.weight";
    if (rest == "indexer.attn_q_b.weight") return pi + ".query_projection.weight";
    if (rest == "indexer.proj.weight") return pi + ".head_weight_projection.weight";

    // Engram (layers 1, 11, 21, 31)
    if (rest == "engram_kv.weight") return pe + ".engram_kv.weight";
    if (rest == "engram_kv_b.weight") return pe + ".engram_kv_b.weight";
    if (rest == "engram_gate.weight") return pe + ".engram_gate.weight";
    if (rest == "engram_hc_scale.weight") return pe + ".engram_hc_scale.weight";
    if (rest == "engram_lookup_norm.weight") return pe + ".engram_lookup_norm.weight";
    if (rest == "engram_pre_gamma.weight") return pe + ".engram_pre_gamma.weight";

    // Block 42 NextN MTP projection tensors
    if (rest == "nextn.eh_proj.weight") return "blk.42.nextn.eh_proj.weight";
    if (rest == "nextn.enorm.weight") return "blk.42.nextn.enorm.weight";
    if (rest == "nextn.hnorm.weight") return "blk.42.nextn.hnorm.weight";
    if (rest == "nextn.shared_head_norm.weight") return "blk.42.nextn.shared_head_norm.weight";

    return {};
}

// Compute exact byte size of a GGUF tensor given shape and type (supports Q1_0 type 41 & all cleanroom formats).
inline uint64_t gguf_tensor_byte_size(const strata::TensorInfo& t) {
    const int fmt = gguf_type_to_fmt(static_cast<int>(t.type));
    int elems = gguf_block_elems(fmt);
    int bytes = gguf_block_bytes(fmt);
    if (elems <= 0 || bytes <= 0) {
        if (!strata::block_geometry(t.type, elems, bytes) || elems <= 0) return 0;
    }
    uint64_t total = 1;
    for (uint64_t d : t.shape) total *= d;
    return (total / static_cast<uint64_t>(elems)) * static_cast<uint64_t>(bytes);
}

// Export tokenizer & chat template from a GGUF file (writes chat_template.jinja and vocab summary).
inline bool export_gguf_tokenizer(const std::string& gguf_path, const std::string& dir, std::string& err) {
    try {
        strata::GgufFile f(gguf_path);
        const auto* ct = f.get("tokenizer.chat_template");
        if (ct && !ct->s.empty()) {
            const std::string p = dir + "/chat_template.jinja";
            FILE* fp = std::fopen(p.c_str(), "wb");
            if (!fp || std::fwrite(ct->s.data(), 1, ct->s.size(), fp) != ct->s.size()) {
                if (fp) std::fclose(fp);
                err = "cannot write " + p;
                return false;
            }
            std::fclose(fp);
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Canonicalize DFly2.1 GGUF v2 tensor names across both AngelSlim (`dfly_logit_correction_*`)
// and compact GSQ-RCO (`dfly_correction_*` + `dfly_correction_scale.weight`) schemas.
inline std::string canonical_dfly21_tensor_name(const std::string& name) {
    if (name == "dfly_correction_hnorm.weight") return "dfly_logit_correction_hnorm.weight";
    if (name == "dfly_correction_enorm.weight") return "dfly_logit_correction_enorm.weight";
    if (name == "dfly_correction_gate.weight")  return "dfly_logit_correction_gate.weight";
    if (name == "dfly_correction_up.weight")    return "dfly_logit_correction_up.weight";
    if (name == "dfly_correction_down.weight")  return "dfly_logit_correction_down.weight";
    if (name == "dfly_correction_out.weight")   return "dfly_logit_correction_out.weight";
    if (name == "dfly_correction_scale.weight") return "dfly_logit_correction_slot_scale.weight";
    return name;
}

struct Dfly21GgufMeta {
    bool compact_v2 = false;
    int schema_version = 2;
    int block_size = 8;
    int n_embd = 3072;
    int dfly_ff = 9216;
    int lc_rank = 128;
    int lc_len = 3072;
    int lc_slots = 7;
    bool has_lc = true;
    bool conf_with_lc = true;
    bool sample_from_anchor = true;
    int mask_id = 120009;
    int target_layers[5] = {25, 29, 33, 37, 41};
};

// DFly2.1 v2 (`sample_from_anchor=true`) predicts draft slot j (1..K) from backbone hidden row Hf[j - 1];
// legacy v1 (`sample_from_anchor=false`) predicts draft slot j (1..K) from Hf[j].
inline constexpr size_t dfly_hidden_slot_index(int j, bool sample_from_anchor) {
    return sample_from_anchor ? static_cast<size_t>(j - 1) : static_cast<size_t>(j);
}

// Parse & validate standalone DFly2.1 GGUF v2 metadata + tensor directory (AngelSlim v2 & compact GSQ-RCO v2).
// Handles omitted shape-inferable metadata keys and ARR[I32]/ARR[U32]/ARR[I64]/ARR[U64] layer arrays.
inline bool parse_dfly21_gguf_meta(const strata::GgufFile& gf, Dfly21GgufMeta& out, std::string& err) {
    out = Dfly21GgufMeta{};
    const auto* arch = gf.get("general.architecture");
    if (!arch || arch->s != "hy_v4_next_dfly") {
        err = "DFly2.1 GGUF general.architecture must be 'hy_v4_next_dfly'";
        return false;
    }
    const auto is_int_type = [](strata::MetaType mt) {
        return mt == strata::MetaType::U8 || mt == strata::MetaType::I8 ||
               mt == strata::MetaType::U16 || mt == strata::MetaType::I16 ||
               mt == strata::MetaType::U32 || mt == strata::MetaType::I32 ||
               mt == strata::MetaType::U64 || mt == strata::MetaType::I64;
    };
    const auto is_signed_type = [](strata::MetaType mt) {
        return mt == strata::MetaType::I8 || mt == strata::MetaType::I16 ||
               mt == strata::MetaType::I32 || mt == strata::MetaType::I64;
    };
    const auto get_u_opt = [&](const char* k, uint64_t def, bool& bad) -> uint64_t {
        const auto* v = gf.get(k);
        if (!v) return def;
        if (!is_int_type(v->type)) { bad = true; err = std::string("DFly2.1 GGUF key ") + k + " is not an integer"; return 0; }
        if (is_signed_type(v->type) && static_cast<int64_t>(v->u) < 0) {
            bad = true; err = std::string("DFly2.1 GGUF key ") + k + " is negative"; return 0;
        }
        return v->u;
    };
    const auto get_b_opt = [&](const char* k, bool def, bool& bad) -> bool {
        const auto* v = gf.get(k);
        if (!v) return def;
        if (v->type != strata::MetaType::BOOL && !is_int_type(v->type)) {
            bad = true; err = std::string("DFly2.1 GGUF key ") + k + " is not bool/int"; return false;
        }
        return v->u != 0;
    };

    bool bad = false;
    const auto* sv = gf.get("hy_v4_next_dfly.schema_version");
    if (!sv || !is_int_type(sv->type) || sv->u != 2) {
        err = "DFly2.1 GGUF requires hy_v4_next_dfly.schema_version == 2";
        return false;
    }
    out.schema_version = 2;

    std::unordered_map<std::string, const strata::TensorInfo*> canon_map;
    canon_map.reserve(gf.tensors().size() * 2 + 16);
    for (const auto& t : gf.tensors()) {
        canon_map[canonical_dfly21_tensor_name(t.name)] = &t;
    }
    out.compact_v2 = (gf.find("dfly_correction_out.weight") != nullptr &&
                      gf.find("dfly_logit_correction_out.weight") == nullptr);

    auto find_c = [&](const char* cname) -> const strata::TensorInfo* {
        auto it = canon_map.find(cname);
        return (it != canon_map.end()) ? it->second : nullptr;
    };

    // Validate target_kv_layers (and target_index_layers if present), supporting ARR[U32/I32/U64/I64]
    auto read_layer_arr = [&](const char* k, int dst[5], bool required) -> bool {
        const auto* v = gf.get(k);
        if (!v) return !required;
        if (v->type != strata::MetaType::ARRAY || !is_int_type(v->elem) || v->items.size() != 5) {
            err = std::string("DFly2.1 GGUF ") + k + " must be a 5-element integer array";
            return false;
        }
        for (int i = 0; i < 5; ++i) {
            if (is_signed_type(v->elem) && static_cast<int64_t>(v->items[i].u) < 0) {
                err = std::string("DFly2.1 GGUF ") + k + " contains a negative layer index";
                return false;
            }
            dst[i] = static_cast<int>(v->items[i].u);
        }
        return true;
    };
    if (!read_layer_arr("hy_v4_next_dfly.target_kv_layers", out.target_layers, false)) return false;
    int ix_layers[5] = {25, 29, 33, 37, 41};
    if (gf.get("hy_v4_next_dfly.target_index_layers")) {
        if (!read_layer_arr("hy_v4_next_dfly.target_index_layers", ix_layers, true)) return false;
        for (int i = 0; i < 5; ++i) {
            if (ix_layers[i] != out.target_layers[i]) {
                err = "DFly2.1 GGUF target_index_layers differs from target_kv_layers";
                return false;
            }
        }
    }

    // Infer shape-derivable metadata when omitted (compact GSQ-RCO dfly-Q8_0.gguf / dfly-BF16.gguf)
    uint64_t infer_embd = 3072;
    if (const auto* on_t = find_c("output_norm.weight"); on_t && !on_t->shape.empty()) infer_embd = on_t->shape[0];
    out.n_embd = static_cast<int>(get_u_opt("hy_v4_next_dfly.embedding_length", infer_embd, bad));
    if (bad) return false;

    uint64_t infer_ff = 9216;
    if (const auto* fg_t = find_c("blk.0.ffn_gate.weight"); fg_t && fg_t->shape.size() >= 2) infer_ff = fg_t->shape[1];
    out.dfly_ff = static_cast<int>(get_u_opt("hy_v4_next_dfly.feed_forward_length", infer_ff, bad));
    if (bad) return false;

    uint64_t infer_rank = 128;
    if (const auto* cd_t = find_c("dfly_logit_correction_down.weight"); cd_t && cd_t->shape.size() >= 2) infer_rank = cd_t->shape[1];
    else if (const auto* co_t = find_c("dfly_logit_correction_out.weight"); co_t && !co_t->shape.empty()) infer_rank = co_t->shape[0];
    out.lc_rank = static_cast<int>(get_u_opt("hy_v4_next_dfly.logit_correction_rank", infer_rank, bad));
    if (bad) return false;
    if (out.lc_rank <= 0 || out.lc_rank > 256 || (out.lc_rank % 32) != 0) {
        err = "DFly2.1 GGUF logit_correction_rank must be a positive multiple of 32 (<= 256)";
        return false;
    }

    uint64_t infer_corr = static_cast<uint64_t>(out.n_embd);
    if (const auto* cg_t = find_c("dfly_logit_correction_gate.weight"); cg_t && cg_t->shape.size() >= 2) infer_corr = cg_t->shape[1];
    out.lc_len = static_cast<int>(get_u_opt("hy_v4_next_dfly.logit_correction_length", infer_corr, bad));
    if (bad) return false;

    uint64_t infer_slots = 7;
    if (const auto* sc_t = find_c("dfly_logit_correction_slot_scale.weight"); sc_t && !sc_t->shape.empty()) infer_slots = sc_t->shape[0];
    out.lc_slots = static_cast<int>(get_u_opt("hy_v4_next_dfly.logit_correction_num_slots", infer_slots, bad));
    if (bad || out.lc_slots < 1) {
        if (!bad) err = "DFly2.1 GGUF logit_correction_num_slots must be >= 1";
        return false;
    }

    out.block_size = static_cast<int>(get_u_opt("hy_v4_next_dfly.block_size", static_cast<uint64_t>(out.lc_slots + 1), bad));
    if (bad || out.block_size < 2) {
        if (!bad) err = "DFly2.1 GGUF block_size must be >= 2";
        return false;
    }

    const bool infer_has_lc = (find_c("dfly_logit_correction_out.weight") != nullptr && out.lc_rank > 0);
    out.has_lc = get_b_opt("hy_v4_next_dfly.has_logit_correction", infer_has_lc, bad);
    if (bad || !out.has_lc) {
        if (!bad) err = "DFly2.1 GGUF schema v2 requires logit_correction tensors";
        return false;
    }

    bool infer_conf_lc = true;
    if (const auto* cw_t = find_c("dfly_confidence.weight"); cw_t && !cw_t->shape.empty()) {
        infer_conf_lc = (cw_t->shape[0] == static_cast<uint64_t>(out.n_embd + out.lc_rank));
    }
    out.conf_with_lc = get_b_opt("hy_v4_next_dfly.confidence_head_with_lc", infer_conf_lc, bad);
    if (bad) return false;

    out.sample_from_anchor = get_b_opt("hy_v4_next_dfly.sample_from_anchor", true, bad);
    if (bad) return false;

    out.mask_id = static_cast<int>(get_u_opt("tokenizer.ggml.mask_token_id", 120009, bad));
    if (bad) return false;

    // Validate all required canonical v2.1 tensors exist with supported F32 / Q8_0 / BF16 / F16 types
    auto check_t = [&](const std::string& cname, bool is_mat) -> bool {
        const auto* t = find_c(cname.c_str());
        if (!t) { err = "DFly2.1 GGUF missing required tensor " + cname; return false; }
        const int fmt = gguf_type_to_fmt(static_cast<int>(t->type));
        if (!is_mat) {
            if (fmt != FMT_GGUF_F32) {
                err = "DFly2.1 GGUF 1D tensor " + t->name + " must be F32";
                return false;
            }
        } else {
            if (fmt != FMT_GGUF_Q8_0 && fmt != FMT_GGUF_BF16 && fmt != FMT_GGUF_F16 && fmt != FMT_GGUF_F32) {
                err = "DFly2.1 GGUF matrix " + t->name + " has unsupported type " + std::string(t->type_name());
                return false;
            }
        }
        return true;
    };
    static const char* kBlockVecs[] = {
        "attn_norm.weight", "attn_q_a_norm.weight", "attn_kv_a_norm.weight",
        "attn_sinks.weight", "post_attention_norm.weight", "ffn_norm.weight"
    };
    static const char* kBlockMats[] = {
        "attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight",
        "attn_k_b.weight", "attn_v_b.weight", "attn_gate.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    for (int d = 0; d < 5; ++d) {
        const std::string p = "blk." + std::to_string(d) + ".";
        for (const char* v : kBlockVecs) if (!check_t(p + v, false)) return false;
        for (const char* m : kBlockMats) if (!check_t(p + m, true)) return false;
    }
    static const char* kGlobVecs[] = {
        "output_norm.weight", "dfly_fusion_enorm.weight", "dfly_fusion_hnorm.weight",
        "dfly_fusion_gate.weight", "dfly_fusion_gate1.weight", "dfly_fusion_gate2.weight",
        "dfly_logit_correction_hnorm.weight", "dfly_logit_correction_enorm.weight",
        "dfly_logit_correction_slot_scale.weight", "dfly_confidence.weight", "dfly_confidence.bias"
    };
    static const char* kGlobMats[] = {
        "dfly_fusion_eh.weight", "dfly_logit_correction_gate.weight",
        "dfly_logit_correction_up.weight", "dfly_logit_correction_down.weight",
        "dfly_logit_correction_out.weight"
    };
    for (const char* v : kGlobVecs) if (!check_t(v, false)) return false;
    for (const char* m : kGlobMats) if (!check_t(m, true)) return false;
    return true;
}

}  // namespace hy4s
