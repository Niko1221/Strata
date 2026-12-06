// src/mimo2/mimo2_gguf.cpp - the MiMo-V2.6-Flash weights' reader (see mimo2_gguf.hpp).
#include "mimo2_gguf.hpp"

#include "strata/artifact/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace strata::mimo2 {

// ---------------------------------------------------------------- the types
// The low-bit block types ds4_iq.cu instantiates (its Ty<> table and supported()), and their block geometry in
// bytes a 256-value (IQ4_NL: 32-value) block.  Strata's own trellis types (ds4_iq.cuh's TQK*) never appear in a
// llama.cpp-written GGUF, so they are not classified here.
namespace {

struct BlockType { int values; int bytes; };

BlockType block_type(uint32_t t) {
    switch (t) {
        case 0:  return {1, 4};     // F32
        case 1:  return {1, 2};     // F16
        case 30: return {1, 2};     // BF16
        case 8:  return {32, 34};   // Q8_0
        case 39: return {32, 17};   // MXFP4
        case 16: return {256, 66};  // IQ2_XXS
        case 17: return {256, 74};  // IQ2_XS
        case 18: return {256, 98};  // IQ3_XXS
        case 19: return {256, 50};  // IQ1_S
        case 20: return {32, 18};   // IQ4_NL
        case 21: return {256, 110}; // IQ3_S
        case 22: return {256, 82};  // IQ2_S
        case 23: return {256, 136}; // IQ4_XS
        case 29: return {256, 56};  // IQ1_M
        case 10: return {256, 84};  // Q2_K
        case 11: return {256, 110}; // Q3_K
        case 12: return {256, 144}; // Q4_K
        case 13: return {256, 176}; // Q5_K
        case 14: return {256, 210}; // Q6_K
        default: return {0, 0};
    }
}

bool is_low_bit(uint32_t t) {
    return (t >= 10 && t <= 14) || (t >= 16 && t <= 23) || t == 29;
}

}  // namespace

Fmt fmt_of_type(uint32_t t) {
    if (t == 0) return kFmtF32;
    if (t == 30) return kFmtBF16;
    if (t == 39) return kFmtMXFP4;
    if (t == 8) return kFmtQ8_0;
    if (is_low_bit(t)) return kFmtGG;
    return kFmtUnknown;   // (F16 rides no device lane; a CPU-lane type if one ever appears)
}

bool type_on_device(uint32_t t) {
    return t == 39 || t == 8 || t == 30 || is_low_bit(t);
}

int type_block_values(uint32_t t) { return block_type(t).values; }

size_t type_row_bytes(uint32_t t, int64_t k) {
    const BlockType b = block_type(t);
    if (b.values == 0 || k % b.values != 0 || k < 0) return 0;
    return (size_t) (k / b.values) * (size_t) b.bytes;
}

const char* type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 8: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 39: return "MXFP4";
        default: return "?";
    }
}

// ---------------------------------------------------------------- MXFP4 -> BF16
uint16_t bf16_rn(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

void mxfp4_rows_to_bf16(const uint8_t* raw, size_t row_bytes, int rows, int k, uint16_t* dst) {
    for (int r = 0; r < rows; ++r) {
        const uint8_t* p = raw + (size_t) r * row_bytes;
        uint16_t* out = dst + (size_t) r * (size_t) k;
        for (int b = 0; b < k / 32; ++b, p += 17) {
            uint16_t* ob = out + (size_t) b * 32;
            const float d = e8m0_to_fp32_half(p[0]);
            for (int j = 0; j < 16; ++j) {
                ob[j] = bf16_rn((float) kvalues_mxfp4[p[1 + j] & 15] * d);
                ob[j + 16] = bf16_rn((float) kvalues_mxfp4[p[1 + j] >> 4] * d);
            }
        }
    }
}

// ---------------------------------------------------------------- the geometry
namespace {

const MetaValue* num_key(const GgufFile& g, const char* key, std::string& err) {
    const MetaValue* v = g.get(key);
    if (!v) err = std::string("missing ") + key;
    else if (!v->is_num()) err = std::string(key) + " is not a number";
    return err.empty() ? v : nullptr;
}

std::string layer_array(const GgufFile& g, const char* key, int64_t n, std::vector<int32_t>& out) {
    const MetaValue* v = g.get(key);
    if (!v || v->type != MetaType::ARRAY) return std::string("missing or non-array ") + key;
    if (v->items.size() < (size_t) std::max<int64_t>(n, 1))
        return std::string(key) + ": the header read kept " + std::to_string(v->items.size()) + " of " +
               std::to_string(v->count) + " entries";
    out.resize((size_t) n);
    for (int64_t i = 0; i < n; ++i) out[(size_t) i] = (int32_t) (int64_t) v->items[(size_t) i].u;
    return {};
}

}  // namespace

std::string read_geometry(const GgufFile& meta, Geometry& g) {
    g = Geometry{};
    const MetaValue* arch = meta.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "mimo2")
        return "general.architecture is not mimo2";
    std::string err;
    const char* keys[] = {"mimo2.block_count", "mimo2.nextn_predict_layers", "mimo2.embedding_length",
                          "mimo2.attention.key_length", "mimo2.attention.value_length",
                          "mimo2.expert_count", "mimo2.expert_used_count", "mimo2.expert_feed_forward_length",
                          "mimo2.feed_forward_length", "mimo2.attention.sliding_window", "mimo2.rope.dimension_count",
                          "mimo2.attention.layer_norm_rms_epsilon"};
    for (const char* k : keys)
        if (!num_key(meta, k, err)) return err;
    g.n_layer_all = (int64_t) meta.get("mimo2.block_count")->u;
    g.n_nextn = (int64_t) meta.get("mimo2.nextn_predict_layers")->u;
    g.n_layer = g.n_layer_all - g.n_nextn;
    g.n_embd = (int64_t) meta.get("mimo2.embedding_length")->u;
    // head_count: a scalar, or an array with one entry a layer (this file's: 51 x 64) - the graph takes one width,
    // so the entries must agree
    if (const MetaValue* hc = meta.get("mimo2.attention.head_count")) {
        if (hc->type == MetaType::ARRAY) {
            if (hc->items.empty()) return "mimo2.attention.head_count is an empty array";
            for (const MetaValue& x : hc->items)
                if (x.u != hc->items[0].u) return "mimo2.attention.head_count differs across layers";
            g.n_head = (int64_t) hc->items[0].u;
        } else if (hc->is_num()) {
            g.n_head = (int64_t) hc->u;
        } else {
            return "mimo2.attention.head_count is not a number";
        }
    } else {
        return "missing mimo2.attention.head_count";
    }
    g.head_dim_k = (int64_t) meta.get("mimo2.attention.key_length")->u;
    g.head_dim_v = (int64_t) meta.get("mimo2.attention.value_length")->u;
    g.n_expert = (int64_t) meta.get("mimo2.expert_count")->u;
    g.n_expert_used = (int64_t) meta.get("mimo2.expert_used_count")->u;
    g.n_ff_exp = (int64_t) meta.get("mimo2.expert_feed_forward_length")->u;
    g.n_ff = (int64_t) meta.get("mimo2.feed_forward_length")->u;
    g.n_swa = (int64_t) meta.get("mimo2.attention.sliding_window")->u;
    g.rope_dims = (int64_t) meta.get("mimo2.rope.dimension_count")->u;
    g.rms_eps = meta.get("mimo2.attention.layer_norm_rms_epsilon")->num();
    if (const MetaValue* v = meta.get("mimo2.attention.value_scale")) g.value_scale = v->num();
    if (const MetaValue* v = meta.get("mimo2.rope.freq_base")) g.rope_freq_base = v->num();
    if (const MetaValue* v = meta.get("mimo2.rope.freq_base_swa")) g.rope_freq_base_swa = v->num();

    if (const MetaValue* v = meta.get("tokenizer.ggml.tokens")) {
        if (v->type != MetaType::ARRAY || v->count == 0) return "tokenizer.ggml.tokens is not a token list";
        g.n_vocab = (int64_t) v->count;
    } else {
        return "missing tokenizer.ggml.tokens";
    }
    if (err = layer_array(meta, "mimo2.attention.head_count_kv", g.n_layer_all, g.kv_heads); !err.empty()) return err;
    if (const MetaValue* v = meta.get("mimo2.attention.sliding_window_pattern")) {
        if (v->type == MetaType::ARRAY) {
            err = layer_array(meta, "mimo2.attention.sliding_window_pattern", g.n_layer_all, g.swa_pattern);
            if (!err.empty()) return err;
        }
    }
    if (g.n_nextn < 0 || g.n_nextn >= g.n_layer_all) return "mimo2.nextn_predict_layers out of range";
    if ((int64_t) g.kv_heads.size() != g.n_layer_all) return "head_count_kv does not cover every layer";
    return {};
}

// ---------------------------------------------------------------- the roles
Role role_of(const std::string& name) {
    if (name == "token_embd.weight") return Role::Embd;
    if (name == "output.weight") return Role::Output;
    if (name == "output_norm.weight") return Role::OutputNorm;
    if (name.rfind("blk.", 0) != 0) return Role::Other;
    const std::string rest = name.substr(name.find('.', 4) + 1);
    if (rest.rfind("nextn.", 0) == 0 || rest == "layer_output_norm.weight") return Role::Nextn;
    if (rest == "attn_qkv.weight") return Role::AttnQkv;
    if (rest == "attn_output.weight") return Role::AttnOut;
    if (rest == "attn_norm.weight") return Role::AttnNorm;
    if (rest == "attn_sinks.weight") return Role::AttnSinks;
    if (rest == "ffn_norm.weight") return Role::FfnNorm;
    if (rest == "ffn_gate.weight") return Role::FfnGate;
    if (rest == "ffn_up.weight") return Role::FfnUp;
    if (rest == "ffn_down.weight") return Role::FfnDown;
    if (rest == "ffn_gate_inp.weight") return Role::Router;
    if (rest == "exp_probs_b.bias") return Role::ExpProbs;
    if (rest == "ffn_gate_exps.weight") return Role::ExpGate;
    if (rest == "ffn_up_exps.weight") return Role::ExpUp;
    if (rest == "ffn_down_exps.weight") return Role::ExpDown;
    return Role::Other;
}

// ---------------------------------------------------------------- the plan
namespace {

int layer_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::atoi(name.substr(4, dot - 4).c_str());
}

int tier_of(Role r) {
    switch (r) {
        case Role::Embd: case Role::Output: case Role::OutputNorm:
        case Role::AttnQkv: case Role::AttnOut: case Role::AttnNorm: case Role::AttnSinks:
        case Role::FfnNorm: case Role::Router: case Role::ExpProbs: case Role::Nextn:
            return 0;                      // the always-resident side (small: the attention and the meta)
        default:
            return 1;                      // the experts and the dense FFN: the budget's real spend
    }
}

// MIMO-PORT-PLAN W1's -ot order: the experts of blk.0-9 and 30-47 take the cards first, then 10-29, the MTP blocks
// last.  (blk.0's dense FFN rides with rank 0.)
int expert_rank(int layer) {
    if (layer < 0) return 1 << 24;
    if (layer <= 9) return layer;
    if (layer >= 30) return 10 + (layer - 30);
    if (layer <= 47) return 28 + (layer - 10);
    return 66 + (layer - 48);
}

int role_rank(Role r) {
    switch (r) {
        case Role::FfnGate: return 0;
        case Role::FfnUp: return 1;
        case Role::FfnDown: return 2;
        case Role::ExpGate: return 0;
        case Role::ExpUp: return 1;
        case Role::ExpDown: return 2;
        default: return 3;
    }
}

}  // namespace

Plan plan_layout(const GgufModel& model, const Geometry& g, uint64_t vram_budget) {
    (void) g;
    Plan p;
    p.budget = vram_budget;
    struct Item {
        const TensorInfo* t;
        int shard, layer, tier, rank, rrank;
        uint64_t bytes;
        uint32_t type;
        Role role;
    };
    std::vector<Item> items;
    uint64_t total = 0;
    for (size_t s = 0; s < model.size(); ++s) {
        for (const auto& t : model.shard(s).tensors()) {
            Item it;
            it.t = &t;
            it.shard = (int) s;
            it.layer = layer_of(t.name);
            it.tier = tier_of(role_of(t.name));
            it.rank = expert_rank(it.layer);
            it.rrank = role_rank(role_of(t.name));
            it.bytes = tensor_payload_bytes(t);
            it.type = t.type;
            it.role = role_of(t.name);
            if (it.bytes == 0 && p.error.empty())
                p.error = "no block layout for " + t.name + " (type " + type_name(t.type) + ")";
            total += it.bytes;
            items.push_back(it);
        }
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.rrank < b.rrank;
    });
    uint64_t used = 0;
    for (const Item& it : items) {
        PlanEntry e;
        e.name = it.t->name;
        e.type = it.type;
        e.shard = it.shard;
        e.bytes = it.bytes;
        e.fmt = fmt_of_type(it.type);
        e.role = it.role;
        e.layer = it.layer;
        e.device_eligible = type_on_device(it.type) || e.fmt == kFmtF32;
        if (e.device_eligible && used + it.bytes <= vram_budget) {
            e.lane = Lane::Device;
            used += it.bytes;
        } else {
            // The CPU lane.  MXFP4 reaches its consumers through the load-side BF16 conversion (dequant.hpp has no
            // scalar MXFP4 decoder; the device kernels and ds4's CPU expert lane read the blocks as they are).
            e.lane = it.type == 39 ? Lane::Convert : Lane::Cpu;
        }
        p.rows.push_back(std::move(e));
    }
    p.device_bytes = used;
    p.cpu_bytes = total - used;
    return p;
}

}  // namespace strata::mimo2
