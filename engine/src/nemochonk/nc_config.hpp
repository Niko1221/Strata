// engine/src/nemochonk/nc_config.hpp - NemoChonk (Mistral Large 5 Nano) configuration and 72-sublayer -> 40-block spec.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nemochonk {

enum class MixerKind : uint8_t {
    GDP = 0,       // Gated Delta Product linear attention (M)
    DSA_MQA = 1,   // Full/Sparse MQA NoPE attention with DSA lightning indexer (*)
};

enum class FfnKind : uint8_t {
    NONE = 0,      // Mixer-only block
    DENSE = 1,     // Clamped squared-ReLU dense FFN (-)
    MOE = 2,       // Shortcut Latent MXFP4 MoE + Shared Expert (E)
};

struct BlockSpec {
    int block_idx = 0;       // 0..39
    int mixer_sublayer = 0;  // sublayer index in consolidated checkpoint: layers.{mixer_sublayer}.*
    int ffn_sublayer = -1;   // for DENSE: layers.{ffn_sublayer}.*; for MOE: stored under layers.{mixer_sublayer}.*
    MixerKind mixer = MixerKind::GDP;
    FfnKind ffn = FfnKind::NONE;
    bool has_dsa_indexer = false;
    int gdp_idx = -1;        // 0..31 index into GDP recurrent/conv state pool
    int dsa_idx = -1;        // 0..7  index into DSA KV & indexer-K cache pool
    int moe_idx = -1;        // 0..27 index into MoE expert table
};

struct NcConfig {
    // Core dimensions
    int dim = 3072;
    int n_sublayers = 72;
    int hidden_dim = 12288;
    int vocab_size = 262144;
    int max_position_embeddings = 1048576;
    float norm_eps = 1e-5f;
    bool tied_embeddings = false;
    bool unemb_logits_in_fp32 = true;

    // Full Attention + DSA
    int n_heads = 16;
    int n_kv_heads = 1;
    int head_dim = 256;
    int dsa_topk = 2048;
    int dsa_n_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    std::string dsa_sharing;

    // GDP linear attention
    int gdp_n_qk_heads = 24;
    int gdp_n_v_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel = 4;
    int gdp_num_householder = 3;
    bool has_gdp_decay_lower_bound = false;
    float gdp_decay_lower_bound = -1e30f;

    // Wide residual
    int num_residuals = 3;
    float wide_max_forget = 0.1f;

    // Latent Shortcut MoE + activation
    int num_experts = 512;
    int num_experts_per_tok = 10;
    float routed_scale = 3.16f;
    int expert_hidden_dim = 4096;
    int expert_latent_dim = 768;
    int num_shared_experts = 1;
    bool shortcut_moe_pos1 = true;
    bool use_load_balancing_bias = true;
    bool router_bias_in_score_space = true; // true: sigmoid(logits)+bias, false: logits+bias
    float clamp_scale = 16.0f;

    // MTP
    bool has_mtp = true;
    int mtp_depth = 3;
    int mtp_n_layers = 1;
    bool mtp_is_moe = true;
    bool mtp_shortcut_moe = false;
    int mtp_dsa_topk = 2048;
    int mtp_dsa_n_heads = 4;
    int mtp_dsa_head_dim = 128;
    float mtp_dsa_norm_eps = 1e-6f;

    // Hybrid pattern & derived 40 blocks
    std::string hybrid_layer_pattern;
    std::vector<BlockSpec> blocks;
    int num_gdp_layers = 0;
    int num_dsa_layers = 0;
    int num_moe_layers = 0;
    int num_dense_layers = 0;

    int gdp_q_dim() const { return gdp_n_qk_heads * gdp_qk_head_dim; }
    int gdp_k_dim() const { return gdp_n_qk_heads * gdp_num_householder * gdp_qk_head_dim; }
    int gdp_v_dim() const { return gdp_n_v_heads * gdp_num_householder * gdp_v_head_dim; }
    int gdp_o_dim() const { return gdp_n_v_heads * gdp_v_head_dim; }
    int gdp_conv_dim() const { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }
    int num_blocks() const { return (int)blocks.size(); }
};

namespace detail {

inline bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

// Tiny scoped JSON extractor for params.json (zero external dependencies)
struct JsonCursor {
    const std::string& s;
    size_t i = 0;
    void ws() { while (i < s.size() && std::isspace((unsigned char)s[i])) ++i; }
    bool match(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    bool parse_string(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                char c = s[++i];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
                ++i;
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size()) return false;
        ++i;
        return true;
    }
    bool parse_number(double& out) {
        ws();
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && (std::isdigit((unsigned char)s[i]) || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
            if ((s[i] == '+' || s[i] == '-') && i > start && s[i - 1] != 'e' && s[i - 1] != 'E') break;
            ++i;
        }
        if (i == start) return false;
        out = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return true;
    }
    bool parse_bool(bool& out) {
        ws();
        if (s.compare(i, 4, "true") == 0) { i += 4; out = true; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; out = false; return true; }
        return false;
    }
    bool skip_value() {
        ws();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '{' || c == '[') {
            char open = c, close = (c == '{') ? '}' : ']';
            int depth = 0;
            bool in_str = false;
            while (i < s.size()) {
                char ch = s[i++];
                if (in_str) {
                    if (ch == '\\' && i < s.size()) { ++i; continue; }
                    if (ch == '"') in_str = false;
                } else {
                    if (ch == '"') in_str = true;
                    else if (ch == open) ++depth;
                    else if (ch == close && --depth == 0) return true;
                }
            }
            return false;
        }
        if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
        double d = 0;
        return parse_number(d);
    }
    bool extract_raw_object(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '{') return false;
        size_t start = i;
        if (!skip_value()) return false;
        out = s.substr(start, i - start);
        return true;
    }
};

template <typename Fn>
inline bool walk_object(const std::string& json_obj, Fn&& fn) {
    JsonCursor cur{json_obj, 0};
    if (!cur.match('{')) return false;
    if (cur.match('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.match(':')) return false;
        size_t before = cur.i;
        if (!fn(key, cur)) {
            cur.i = before;
            if (!cur.skip_value()) return false;
        }
        if (cur.match(',')) continue;
        return cur.match('}');
    }
}

}  // namespace detail

inline bool parse_nc_config(const std::string& params_json_path, NcConfig& cfg, std::string& err) {
    std::string text;
    if (!detail::read_file_text(params_json_path, text)) {
        err = "cannot read params.json at " + params_json_path;
        return false;
    }
    std::string dsa_obj, moe_obj, gdp_obj, resid_obj, mtp_obj;
    bool ok = detail::walk_object(text, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
        double v = 0;
        bool b = false;
        std::string sv;
        if (k == "dim" && cur.parse_number(v)) { cfg.dim = (int)v; return true; }
        if (k == "n_layers" && cur.parse_number(v)) { cfg.n_sublayers = (int)v; return true; }
        if (k == "head_dim" && cur.parse_number(v)) { cfg.head_dim = (int)v; return true; }
        if (k == "hidden_dim" && cur.parse_number(v)) { cfg.hidden_dim = (int)v; return true; }
        if (k == "n_heads" && cur.parse_number(v)) { cfg.n_heads = (int)v; return true; }
        if (k == "n_kv_heads" && cur.parse_number(v)) { cfg.n_kv_heads = (int)v; return true; }
        if (k == "norm_eps" && cur.parse_number(v)) { cfg.norm_eps = (float)v; return true; }
        if (k == "vocab_size" && cur.parse_number(v)) { cfg.vocab_size = (int)v; return true; }
        if (k == "tied_embeddings" && cur.parse_bool(b)) { cfg.tied_embeddings = b; return true; }
        if (k == "max_position_embeddings" && cur.parse_number(v)) { cfg.max_position_embeddings = (int)v; return true; }
        if (k == "hybrid_layer_pattern" && cur.parse_string(sv)) { cfg.hybrid_layer_pattern = sv; return true; }
        if (k == "squared_relu_tanh_clamp_scale" && cur.parse_number(v)) { cfg.clamp_scale = (float)v; return true; }
        if (k == "unemb_logits_in_fp32" && cur.parse_bool(b)) { cfg.unemb_logits_in_fp32 = b; return true; }
        if (k == "dsa" && cur.extract_raw_object(dsa_obj)) return true;
        if (k == "moe" && cur.extract_raw_object(moe_obj)) return true;
        if (k == "gdp" && cur.extract_raw_object(gdp_obj)) return true;
        if (k == "residual" && cur.extract_raw_object(resid_obj)) return true;
        if (k == "mtp" && cur.extract_raw_object(mtp_obj)) return true;
        return false;
    });
    if (!ok) {
        err = "failed to parse params.json";
        return false;
    }

    if (!dsa_obj.empty()) {
        detail::walk_object(dsa_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; std::string sv;
            if (k == "topk" && cur.parse_number(v)) { cfg.dsa_topk = (int)v; return true; }
            if (k == "n_heads" && cur.parse_number(v)) { cfg.dsa_n_heads = (int)v; return true; }
            if (k == "head_dim" && cur.parse_number(v)) { cfg.dsa_head_dim = (int)v; return true; }
            if (k == "norm_eps" && cur.parse_number(v)) { cfg.dsa_norm_eps = (float)v; return true; }
            if (k == "sharing" && cur.parse_string(sv)) { cfg.dsa_sharing = sv; return true; }
            return false;
        });
    }
    if (!moe_obj.empty()) {
        detail::walk_object(moe_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; bool b = false; std::string sv;
            if (k == "num_experts" && cur.parse_number(v)) { cfg.num_experts = (int)v; return true; }
            if (k == "num_experts_per_tok" && cur.parse_number(v)) { cfg.num_experts_per_tok = (int)v; return true; }
            if (k == "routed_scale" && cur.parse_number(v)) { cfg.routed_scale = (float)v; return true; }
            if (k == "expert_hidden_dim" && cur.parse_number(v)) { cfg.expert_hidden_dim = (int)v; return true; }
            if (k == "expert_latent_dim" && cur.parse_number(v)) { cfg.expert_latent_dim = (int)v; return true; }
            if (k == "num_shared_experts" && cur.parse_number(v)) { cfg.num_shared_experts = (int)v; return true; }
            if (k == "shortcut_moe_pos1" && cur.parse_bool(b)) { cfg.shortcut_moe_pos1 = b; return true; }
            if (k == "use_load_balancing_bias" && cur.parse_bool(b)) { cfg.use_load_balancing_bias = b; return true; }
            if (k == "router_bias_space" && cur.parse_string(sv)) { cfg.router_bias_in_score_space = (sv == "score"); return true; }
            return false;
        });
    }
    if (!gdp_obj.empty()) {
        std::string decay_obj;
        detail::walk_object(gdp_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0;
            if (k == "n_qk_heads" && cur.parse_number(v)) { cfg.gdp_n_qk_heads = (int)v; return true; }
            if (k == "n_v_heads" && cur.parse_number(v)) { cfg.gdp_n_v_heads = (int)v; return true; }
            if (k == "qk_head_dim" && cur.parse_number(v)) { cfg.gdp_qk_head_dim = (int)v; return true; }
            if (k == "v_head_dim" && cur.parse_number(v)) { cfg.gdp_v_head_dim = (int)v; return true; }
            if (k == "conv_kernel_size" && cur.parse_number(v)) { cfg.gdp_conv_kernel = (int)v; return true; }
            if (k == "num_householder" && cur.parse_number(v)) { cfg.gdp_num_householder = (int)v; return true; }
            if (k == "decay" && cur.extract_raw_object(decay_obj)) return true;
            return false;
        });
        if (!decay_obj.empty()) {
            detail::walk_object(decay_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "lower_bound" && cur.parse_number(v)) {
                    cfg.has_gdp_decay_lower_bound = true;
                    cfg.gdp_decay_lower_bound = (float)v;
                    return true;
                }
                return false;
            });
        }
    }
    if (!resid_obj.empty()) {
        std::string wr_obj, ret_obj;
        detail::walk_object(resid_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            if (k == "wide_residual" && cur.extract_raw_object(wr_obj)) return true;
            return false;
        });
        if (!wr_obj.empty()) {
            detail::walk_object(wr_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "num_residuals" && cur.parse_number(v)) { cfg.num_residuals = (int)v; return true; }
                if (k == "retention" && cur.extract_raw_object(ret_obj)) return true;
                return false;
            });
        }
        if (!ret_obj.empty()) {
            detail::walk_object(ret_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "max_forget" && cur.parse_number(v)) { cfg.wide_max_forget = (float)v; return true; }
                return false;
            });
        }
    }
    if (!mtp_obj.empty()) {
        cfg.has_mtp = true;
        std::string mtp_dsa;
        detail::walk_object(mtp_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; bool b = false;
            if (k == "n_layers" && cur.parse_number(v)) { cfg.mtp_n_layers = (int)v; return true; }
            if (k == "depth" && cur.parse_number(v)) { cfg.mtp_depth = (int)v; return true; }
            if (k == "is_moe" && cur.parse_bool(b)) { cfg.mtp_is_moe = b; return true; }
            if (k == "shortcut_moe" && cur.parse_bool(b)) { cfg.mtp_shortcut_moe = b; return true; }
            if (k == "dsa" && cur.extract_raw_object(mtp_dsa)) return true;
            return false;
        });
        if (!mtp_dsa.empty()) {
            detail::walk_object(mtp_dsa, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "topk" && cur.parse_number(v)) { cfg.mtp_dsa_topk = (int)v; return true; }
                if (k == "n_heads" && cur.parse_number(v)) { cfg.mtp_dsa_n_heads = (int)v; return true; }
                if (k == "head_dim" && cur.parse_number(v)) { cfg.mtp_dsa_head_dim = (int)v; return true; }
                if (k == "norm_eps" && cur.parse_number(v)) { cfg.mtp_dsa_norm_eps = (float)v; return true; }
                return false;
            });
        }
    }

    std::vector<std::string> share_modes;
    if (!cfg.dsa_sharing.empty()) {
        std::stringstream ss(cfg.dsa_sharing);
        std::string item;
        while (std::getline(ss, item, ',')) share_modes.push_back(item);
    }

    if (cfg.hybrid_layer_pattern.empty()) {
        err = "missing hybrid_layer_pattern in params.json";
        return false;
    }
    cfg.blocks.clear();
    cfg.num_gdp_layers = 0;
    cfg.num_dsa_layers = 0;
    cfg.num_moe_layers = 0;
    cfg.num_dense_layers = 0;

    for (int i = 0; i < (int)cfg.hybrid_layer_pattern.size(); ++i) {
        char ch = cfg.hybrid_layer_pattern[(size_t)i];
        if (ch == 'M' || ch == '*') {
            BlockSpec b;
            b.block_idx = (int)cfg.blocks.size();
            b.mixer_sublayer = i;
            if (ch == 'M') {
                b.mixer = MixerKind::GDP;
                b.gdp_idx = cfg.num_gdp_layers++;
            } else {
                b.mixer = MixerKind::DSA_MQA;
                b.dsa_idx = cfg.num_dsa_layers++;
                b.has_dsa_indexer = (i < (int)share_modes.size()) ? (share_modes[(size_t)i] == "full") : true;
            }
            cfg.blocks.push_back(b);
        } else if (ch == '-' || ch == 'E') {
            if (cfg.blocks.empty() || cfg.blocks.back().ffn != FfnKind::NONE) {
                err = "invalid hybrid_layer_pattern at pos " + std::to_string(i);
                return false;
            }
            auto& b = cfg.blocks.back();
            if (ch == '-') {
                b.ffn = FfnKind::DENSE;
                b.ffn_sublayer = i;
                cfg.num_dense_layers++;
            } else {
                b.ffn = FfnKind::MOE;
                b.ffn_sublayer = b.mixer_sublayer;
                b.moe_idx = cfg.num_moe_layers++;
            }
        } else {
            err = std::string("unknown symbol in hybrid_layer_pattern: ") + ch;
            return false;
        }
    }
    return true;
}

}  // namespace strata::nemochonk
