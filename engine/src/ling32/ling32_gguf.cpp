// src/ling32/ling32_gguf.cpp - Direct GGUF loader (bailingmoe3 / bailingmoe3_loop) for Ling32File.
#include "ling32_gguf.hpp"

#include "strata/ling32/ling32_file.hpp"
#include "strata/ling32/ling32_sk.hpp"
#include "strata/quant/dequant.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace strata::ling32 {
namespace {

inline float bf16_to_f32_g(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_g(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline size_t gguf_row_bytes(uint32_t ggml_type, int64_t cols) noexcept {
    int be = 0, bb = 0;
    if (!strata::block_geometry(ggml_type, be, bb) || be <= 0 || cols % be != 0) return 0;
    return static_cast<size_t>(cols / be) * static_cast<size_t>(bb);
}

inline bool dequant_gguf_row(uint32_t ggml_type, const uint8_t* src, float* dst, int64_t cols) {
    if (ggml_type == 0) {  // F32
        std::memcpy(dst, src, static_cast<size_t>(cols) * 4);
        return true;
    }
    if (ggml_type == 1) {  // F16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < cols; ++i) dst[i] = f16_bits_to_f32(p[i]);
        return true;
    }
    if (ggml_type == 30) {  // BF16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < cols; ++i) dst[i] = bf16_to_f32_g(p[i]);
        return true;
    }
    const auto qt = static_cast<quant::Type>(ggml_type);
    if (!quant::can_dequant(qt)) return false;
    return quant::dequant_row(qt, src, dst, cols);
}

int choose_expert_sk_code(uint32_t ggml_type) noexcept {
    switch (ggml_type) {
    case 0:   // F32
    case 1:   // F16
    case 8:   // Q8_0
    case 9:   // Q8_1
    case 15:  // Q8_K
    case 30:  // BF16
        return 8;
    case 6:   // Q5_0
    case 7:   // Q5_1
    case 13:  // Q5_K
    case 14:  // Q6_K
        return 6;
    case 2:   // Q4_0
    case 3:   // Q4_1
    case 12:  // Q4_K
    case 20:  // IQ4_NL
    case 23:  // IQ4_XS
    case 39:  // MXFP4
    case 40:  // NVFP4
        return 5;
    default:  // Q2_K, Q3_K, IQ1_*, IQ2_*, IQ3_*
        return 4;
    }
}

int meta_int(const strata::GgufFile& g, const std::string& key, int dflt) {
    const auto* v = g.get(key);
    if (!v) return dflt;
    if (v->is_num()) return static_cast<int>(static_cast<int64_t>(v->u));
    if (v->type == strata::MetaType::ARRAY && !v->items.empty() && v->items[0].is_num())
        return static_cast<int>(static_cast<int64_t>(v->items[0].u));
    return dflt;
}

double meta_double(const strata::GgufFile& g, const std::string& key, double dflt) {
    const auto* v = g.get(key);
    if (!v || !v->is_num()) return dflt;
    return v->num();
}

bool meta_bool(const strata::GgufFile& g, const std::string& key, bool dflt) {
    const auto* v = g.get(key);
    if (!v || !v->is_num()) return dflt;
    return v->u != 0;
}

uint64_t align16k(uint64_t n) noexcept { return (n + kPage16K - 1) / kPage16K * kPage16K; }

unsigned worker_count() noexcept {
    const unsigned hc = std::thread::hardware_concurrency();
    return std::max(1u, std::min(16u, hc ? hc : 4u));
}

}  // namespace

bool GgufSource::open(const std::string& path, Manifest& man, std::string& err, bool keep_text) {
    try {
        model = std::make_unique<strata::GgufModel>(strata::GgufModel::open(path));
    } catch (const std::exception& e) {
        err = std::string("GGUF open failed: ") + e.what();
        return false;
    }
    const strata::GgufFile& g = model->meta();
    const auto* arch_v = g.get("general.architecture");
    if (!arch_v || arch_v->type != strata::MetaType::STRING) {
        err = "GGUF has no general.architecture";
        return false;
    }
    const std::string arch = arch_v->s;
    if (arch != "bailingmoe3_loop" && arch != "bailingmoe3") {
        err = "GGUF architecture '" + arch + "' is not bailingmoe3 or bailingmoe3_loop";
        return false;
    }
    const std::string pfx = arch + ".";
    man = Manifest{};
    man.family = arch;
    man.model_type = arch;
    Cfg& c = man.cfg;
    c.n_layers = meta_int(g, pfx + "block_count", 0);
    c.first_k_dense = meta_int(g, pfx + "leading_dense_block_count", 0);
    c.D = meta_int(g, pfx + "embedding_length", 0);
    c.I_dense = meta_int(g, pfx + "feed_forward_length", 0);
    c.I_moe = meta_int(g, pfx + "expert_feed_forward_length", 0);
    const int n_sh = std::max(1, meta_int(g, pfx + "expert_shared_count", 1));
    c.I_shared = meta_int(g, pfx + "expert_shared_feed_forward_length", c.I_moe * n_sh);
    c.V = meta_int(g, pfx + "vocab_size", 0);
    if (c.V <= 0) {
        if (const auto* tv = g.get("tokenizer.ggml.tokens"); tv && tv->type == strata::MetaType::ARRAY)
            c.V = static_cast<int>(tv->count);
    }
    c.H = meta_int(g, pfx + "attention.head_count", 0);
    c.hd = meta_int(g, pfx + "kda.head_dim", 128);
    c.q_lora = meta_int(g, pfx + "attention.q_lora_rank", 0);
    c.kv_lora = meta_int(g, pfx + "attention.kv_lora_rank", 512);
    c.rope = meta_int(g, pfx + "rope.dimension_count", 64);
    const int qk_mla = meta_int(g, pfx + "attention.key_length_mla", 192);
    c.nope = qk_mla - c.rope;
    c.vhead = meta_int(g, pfx + "attention.value_length_mla", 128);
    c.n_exp = meta_int(g, pfx + "expert_count", 0);
    c.top_k = meta_int(g, pfx + "expert_used_count", 8);
    c.n_group = meta_int(g, pfx + "expert_group_count", 8);
    c.topk_group = meta_int(g, pfx + "expert_group_used_count", 4);
    if (c.n_group <= 0) c.n_group = 1;
    if (c.topk_group <= 0) c.topk_group = c.n_group;
    c.conv_k = meta_int(g, pfx + "ssm.conv_kernel", 4);
    c.routed_scale = static_cast<float>(meta_double(g, pfx + "expert_weights_scale", 2.5));
    c.eps = static_cast<float>(meta_double(g, pfx + "attention.layer_norm_rms_epsilon", 1e-6));
    c.rope_theta = meta_double(g, pfx + "rope.freq_base", 6.0e6);
    c.kda_lower_bound = static_cast<float>(meta_double(g, pfx + "kda.gate_lower_bound", -5.0));
    c.kda_safe_gate = meta_bool(g, pfx + "kda.safe_gate", true);
    c.eos_id = meta_int(g, "tokenizer.ggml.eos_token_id", 156895);
    c.pad_id = meta_int(g, "tokenizer.ggml.padding_token_id", 156892);

    if (c.n_layers <= 0 || c.D <= 0 || c.H <= 0 || c.V <= 0 || c.n_exp <= 0) {
        err = "GGUF is missing required " + arch + " model dimensions";
        return false;
    }
    if (c.D % 256 || c.I_moe % 256 || c.I_shared % 256 || c.kda_channels() % 256 || (c.H * c.vhead) % 256 ||
        (c.first_k_dense > 0 && c.I_dense % 256) || (c.q_lora > 0 && c.q_lora % 256)) {
        err = "GGUF matrix dimensions must be multiples of 256 for strata-ling32 S_K kernels";
        return false;
    }
    if (!c.kda_safe_gate || c.conv_k != 4) {
        err = "GGUF KDA requires kda.safe_gate=true and ssm.conv_kernel=4";
        return false;
    }

    // Per-layer MLA mask from attention.head_count_kv (0 = KDA, >0 = MLA)
    c.mla_layers.assign(static_cast<size_t>(c.n_layers), 0);
    if (const auto* kv_arr = g.get(pfx + "attention.head_count_kv");
        kv_arr && kv_arr->type == strata::MetaType::ARRAY && static_cast<int>(kv_arr->items.size()) >= c.n_layers) {
        int first_mla = -1;
        for (int il = 0; il < c.n_layers; ++il) {
            if (kv_arr->items[static_cast<size_t>(il)].u > 0) {
                c.mla_layers[static_cast<size_t>(il)] = 1;
                if (first_mla < 0) first_mla = il;
            }
        }
        c.layer_group_size = first_mla >= 0 ? (first_mla + 1) : 4;
    } else {
        c.layer_group_size = 4;
        for (int il = 0; il < c.n_layers; ++il) c.mla_layers[static_cast<size_t>(il)] = ((il + 1) % c.layer_group_size == 0) ? 1 : 0;
    }

    // Per-layer SwiGLU clamps (optional)
    c.expert_lim.assign(static_cast<size_t>(c.n_layers), 0.0f);
    c.share_lim.assign(static_cast<size_t>(c.n_layers), 0.0f);
    auto read_clamp = [&](const std::string& key, std::vector<float>& dst) {
        const auto* v = g.get(key);
        if (!v || v->type != strata::MetaType::ARRAY) return;
        for (size_t i = 0; i < v->items.size() && i < dst.size(); ++i) dst[i] = static_cast<float>(v->items[i].num());
    };
    read_clamp(pfx + "swiglu_clamp_exp", c.expert_lim);
    read_clamp(pfx + "swiglu_clamp_shexp", c.share_lim);

    // Loop metadata (bailingmoe3_loop)
    if (arch == "bailingmoe3_loop") {
        c.loop_start = meta_int(g, pfx + "loop.start", 0);
        c.loop_end = meta_int(g, pfx + "loop.end", 0);
        c.loop_passes = meta_int(g, pfx + "loop.count", 1);
        c.loop_gate_rank = meta_int(g, pfx + "loop.gate_rank", 0);
        if (c.loop_passes < 1 || c.loop_gate_rank <= 0 || c.loop_start < 0 || c.loop_start >= c.loop_end || c.loop_end > c.n_layers) {
            err = "GGUF has invalid bailingmoe3_loop parameters";
            return false;
        }
    }

    if (keep_text) {
        if (const auto* tpl = g.get("tokenizer.chat_template"); tpl && tpl->type == strata::MetaType::STRING)
            man.chat_template = tpl->s;
    }

    man.n_moe = c.n_moe();
    man.n_experts_per_layer = c.n_exp;

    // Helper: register a virtual trunk tensor in man.trunk and trunk_map, validating that its GGUF tensor(s) exist and are in-bounds.
    auto check_gguf = [&](const std::string& gname, const strata::TensorInfo*& out_t) -> bool {
        size_t sh = 0;
        const auto* t = model->find(gname, &sh);
        if (!t) { err = "GGUF is missing tensor " + gname; return false; }
        if (!model->in_bounds(*t, sh)) { err = "GGUF tensor " + gname + " is out of bounds"; return false; }
        out_t = t;
        return true;
    };
    auto add_sk = [&](const std::string& hf_name, const std::string& gname, int rows, int cols, int code = 8) -> bool {
        const strata::TensorInfo* gt = nullptr;
        if (!check_gguf(gname, gt)) return false;
        if (gt->shape.size() < 2 || static_cast<int64_t>(gt->shape[0]) != cols || static_cast<int64_t>(gt->shape[1]) != rows) {
            err = "GGUF tensor " + gname + " shape mismatch (expected [" + std::to_string(cols) + ", " + std::to_string(rows) + "])";
            return false;
        }
        TensorInfo ti;
        ti.name = hf_name;
        ti.fmt = code == 8 ? Fmt::S8_K : code == 6 ? Fmt::S6_K : code == 5 ? Fmt::S5_K : Fmt::S4_K;
        ti.shape = {rows, cols};
        ti.off = 0;
        ti.bytes = static_cast<uint64_t>(rows) * (cols / 256) * sk_superblock_bytes(code);
        man.trunk[hf_name] = std::move(ti);
        trunk_map[hf_name] = {GgufTrunkMap::Kind::PlainSk, gname, {}, code};
        return true;
    };
    auto add_f32 = [&](const std::string& hf_name, const std::string& gname, std::vector<int64_t> shape,
                       GgufTrunkMap::Kind kind = GgufTrunkMap::Kind::PlainF32) -> bool {
        const strata::TensorInfo* gt = nullptr;
        if (!check_gguf(gname, gt)) return false;
        int64_t want = 1;
        for (auto d : shape) want *= d;
        int64_t got = 1;
        for (auto d : gt->shape) got *= static_cast<int64_t>(d);
        if (got != want) {
            err = "GGUF tensor " + gname + " element count " + std::to_string(got) + " != expected " + std::to_string(want);
            return false;
        }
        TensorInfo ti;
        ti.name = hf_name;
        ti.fmt = Fmt::F32;
        ti.shape = std::move(shape);
        ti.off = 0;
        ti.bytes = static_cast<uint64_t>(want) * 4;
        man.trunk[hf_name] = std::move(ti);
        trunk_map[hf_name] = {kind, gname, {}, 0};
        return true;
    };

    const int D = c.D, C = c.kda_channels();
    if (!add_sk("model.word_embeddings.weight", "token_embd.weight", c.V, D, 8)) return false;
    const std::string head_name = model->find("output.weight") ? "output.weight" : "token_embd.weight";
    if (!add_sk("lm_head.weight", head_name, c.V, D, 8)) return false;
    if (!add_f32("model.norm.weight", "output_norm.weight", {D})) return false;

    for (int il = 0; il < c.n_layers; ++il) {
        const std::string p = "model.layers." + std::to_string(il), pa = p + ".attention";
        const std::string b = "blk." + std::to_string(il) + ".";
        if (!add_f32(p + ".input_layernorm.weight", b + "attn_norm.weight", {D}) ||
            !add_f32(p + ".post_attention_layernorm.weight", b + "ffn_norm.weight", {D}))
            return false;
        if (c.is_mla(il)) {
            if (c.q_lora > 0) {
                if (!add_sk(pa + ".q_a_proj.weight", b + "attn_q_a.weight", c.q_lora, D, 8) ||
                    !add_f32(pa + ".q_a_layernorm.weight", b + "attn_q_a_norm.weight", {c.q_lora}) ||
                    !add_sk(pa + ".q_b_proj.weight", b + "attn_q_b.weight", c.mla_q_dim(), c.q_lora, 8))
                    return false;
            } else {
                if (!add_sk(pa + ".q_proj.weight", b + "attn_q.weight", c.mla_q_dim(), D, 8)) return false;
            }
            if (!add_sk(pa + ".kv_a_proj_with_mqa.weight", b + "attn_kv_a_mqa.weight", c.mla_latent_vals(), D, 8) ||
                !add_f32(pa + ".kv_a_layernorm.weight", b + "attn_kv_a_norm.weight", {c.kv_lora}) ||
                !add_f32(pa + ".g_proj.weight", b + "attn_gate.weight", {c.H, D}) ||
                !add_sk(pa + ".dense.weight", b + "attn_output.weight", D, c.H * c.vhead, 8))
                return false;
            // kv_b_proj: split attn_k_b + attn_v_b (standard llama.cpp bailingmoe3) or unsplit attn_kv_b
            TensorInfo kvb;
            kvb.name = pa + ".kv_b_proj.weight";
            kvb.fmt = Fmt::BF16;
            kvb.shape = {static_cast<int64_t>(c.H) * (c.nope + c.vhead), c.kv_lora};
            kvb.off = 0;
            kvb.bytes = static_cast<uint64_t>(kvb.numel()) * 2;
            if (model->find(b + "attn_k_b.weight") && model->find(b + "attn_v_b.weight")) {
                const strata::TensorInfo *tk = nullptr, *tv = nullptr;
                if (!check_gguf(b + "attn_k_b.weight", tk) || !check_gguf(b + "attn_v_b.weight", tv)) return false;
                man.trunk[kvb.name] = std::move(kvb);
                trunk_map[pa + ".kv_b_proj.weight"] = {GgufTrunkMap::Kind::KvBCombined, b + "attn_k_b.weight", b + "attn_v_b.weight", 0};
            } else {
                const strata::TensorInfo* tkv = nullptr;
                if (!check_gguf(b + "attn_kv_b.weight", tkv)) return false;
                man.trunk[kvb.name] = std::move(kvb);
                trunk_map[pa + ".kv_b_proj.weight"] = {GgufTrunkMap::Kind::KvBCombined, b + "attn_kv_b.weight", {}, 0};
            }
        } else {
            if (!add_sk(pa + ".q_proj.weight", b + "attn_q.weight", C, D, 8) ||
                !add_sk(pa + ".k_proj.weight", b + "attn_k.weight", C, D, 8) ||
                !add_sk(pa + ".v_proj.weight", b + "attn_v.weight", C, D, 8) ||
                !add_sk(pa + ".f_proj.weight", b + "ssm_f_a.weight", C, D, 8) ||
                !add_sk(pa + ".g_proj.weight", b + "ssm_g_a.weight", C, D, 8) ||
                !add_sk(pa + ".o_proj.weight", b + "attn_output.weight", D, C, 8) ||
                !add_f32(pa + ".q_conv1d.weight", b + "ssm_conv1d_q.weight", {C, 1, c.conv_k}) ||
                !add_f32(pa + ".k_conv1d.weight", b + "ssm_conv1d_k.weight", {C, 1, c.conv_k}) ||
                !add_f32(pa + ".v_conv1d.weight", b + "ssm_conv1d_v.weight", {C, 1, c.conv_k}) ||
                !add_f32(pa + ".b_proj.weight", b + "ssm_beta.weight", {c.H, D}) ||
                !add_f32(pa + ".A_log", b + "ssm_a", {c.H}, GgufTrunkMap::Kind::LogSsmA) ||
                !add_f32(pa + ".dt_bias", b + "ssm_dt.bias", {C}) ||
                !add_f32(pa + ".o_norm.weight", b + "ssm_norm.weight", {c.hd}))
                return false;
        }
        if (!c.is_moe(il)) {
            if (!add_sk(p + ".mlp.gate_proj.weight", b + "ffn_gate.weight", c.I_dense, D, 8) ||
                !add_sk(p + ".mlp.up_proj.weight", b + "ffn_up.weight", c.I_dense, D, 8) ||
                !add_sk(p + ".mlp.down_proj.weight", b + "ffn_down.weight", D, c.I_dense, 8))
                return false;
        } else {
            if (!add_f32(p + ".mlp.gate.weight", b + "ffn_gate_inp.weight", {c.n_exp, D}) ||
                !add_f32(p + ".mlp.gate.expert_bias", b + "exp_probs_b.bias", {c.n_exp}) ||
                !add_sk(p + ".mlp.shared_experts.gate_proj.weight", b + "ffn_gate_shexp.weight", c.I_shared, D, 8) ||
                !add_sk(p + ".mlp.shared_experts.up_proj.weight", b + "ffn_up_shexp.weight", c.I_shared, D, 8) ||
                !add_sk(p + ".mlp.shared_experts.down_proj.weight", b + "ffn_down_shexp.weight", D, c.I_shared, 8))
                return false;
        }
        if (c.is_looped() && il >= c.loop_start && il < c.loop_end) {
            const std::string lp = p + ".loop_adapter.";
            const int r = c.loop_gate_rank;
            if (!add_f32(lp + "msg_query.weight", b + "loop_msg_query.weight", {2, D}) ||
                !add_f32(lp + "attn_ctrl_down.weight", b + "loop_attn_ctrl_down.weight", {r, 2 * D}) ||
                !add_f32(lp + "attn_ctrl_gain.weight", b + "loop_attn_ctrl_gain.weight", {D, r}) ||
                !add_f32(lp + "attn_ctrl_forget.weight", b + "loop_attn_ctrl_forget.weight", {D, r}) ||
                !add_f32(lp + "ffn_ctrl_down.weight", b + "loop_ffn_ctrl_down.weight", {r, 2 * D}) ||
                !add_f32(lp + "ffn_ctrl_gain.weight", b + "loop_ffn_ctrl_gain.weight", {D, r}) ||
                !add_f32(lp + "ffn_ctrl_forget.weight", b + "loop_ffn_ctrl_forget.weight", {D, r}))
                return false;
        }
    }

    // Build virtual Section 3 expert directory in (rank = eid, moe_layer) order.
    expert_dir.assign(static_cast<size_t>(man.n_moe) * c.n_exp, artifact::StrataExpertEntry{});
    std::vector<int> layer_gc(static_cast<size_t>(man.n_moe), 4);
    std::vector<int> layer_dc(static_cast<size_t>(man.n_moe), 4);
    for (int m = 0; m < man.n_moe; ++m) {
        const int il = c.first_k_dense + m;
        const std::string b = "blk." + std::to_string(il) + ".";
        const strata::TensorInfo *tg = nullptr, *tu = nullptr, *td = nullptr;
        if (!check_gguf(b + "ffn_gate_exps.weight", tg) || !check_gguf(b + "ffn_up_exps.weight", tu) ||
            !check_gguf(b + "ffn_down_exps.weight", td))
            return false;
        if (tg->shape.size() != 3 || tu->shape.size() != 3 || td->shape.size() != 3 ||
            static_cast<int>(tg->shape[0]) != D || static_cast<int>(tg->shape[1]) != c.I_moe || static_cast<int>(tg->shape[2]) != c.n_exp ||
            static_cast<int>(tu->shape[0]) != D || static_cast<int>(tu->shape[1]) != c.I_moe || static_cast<int>(tu->shape[2]) != c.n_exp ||
            static_cast<int>(td->shape[0]) != c.I_moe || static_cast<int>(td->shape[1]) != D || static_cast<int>(td->shape[2]) != c.n_exp) {
            err = "GGUF routed expert tensor shape mismatch at layer " + std::to_string(il);
            return false;
        }
        layer_gc[static_cast<size_t>(m)] = std::max(choose_expert_sk_code(tg->type), choose_expert_sk_code(tu->type));
        layer_dc[static_cast<size_t>(m)] = choose_expert_sk_code(td->type);
    }

    const uint64_t sb_gu_n = static_cast<uint64_t>(2 * c.I_moe) * D / 256;
    const uint64_t sb_dn_n = static_cast<uint64_t>(D) * c.I_moe / 256;
    uint64_t off4 = 0;
    for (int eid = 0; eid < c.n_exp; ++eid) {
        for (int m = 0; m < man.n_moe; ++m) {
            const int gc = layer_gc[static_cast<size_t>(m)];
            const int dc = layer_dc[static_cast<size_t>(m)];
            const uint64_t dn_off = static_cast<uint64_t>(2 * c.I_moe) + sb_gu_n * sk_superblock_bytes(gc);
            const uint64_t raw = dn_off + sb_dn_n * sk_superblock_bytes(dc);
            const uint64_t bbytes = align16k(raw);
            auto& e = expert_dir[static_cast<size_t>(m) * c.n_exp + eid];
            e.expert_id = static_cast<uint16_t>(eid);
            e.gu_code_id = static_cast<uint8_t>(gc);
            e.dn_code_id = static_cast<uint8_t>(dc);
            e.flags = 0;
            e.body_offset = off4;
            e.body_bytes = static_cast<uint32_t>(bbytes);
            e.dn_offset = static_cast<uint32_t>(dn_off);
            e.aux_offsets[0] = static_cast<uint32_t>(eid);
            e.aux_offsets[1] = 0;
            off4 += bbytes;
        }
    }
    sec4_bytes = off4;
    return true;
}

bool GgufSource::read_trunk_tensor(const TensorInfo& t, void* dst, std::string& err) const {
    const auto it = trunk_map.find(t.name);
    if (it == trunk_map.end()) {
        err = "GGUF trunk mapping missing for " + t.name;
        return false;
    }
    const GgufTrunkMap& mp = it->second;
    if (mp.kind == GgufTrunkMap::Kind::PlainSk) {
        size_t sh = 0;
        const auto* gt = model->find(mp.src_a, &sh);
        if (!gt) { err = "missing GGUF tensor " + mp.src_a; return false; }
        const int64_t rows = t.rows(), cols = t.cols();
        const size_t src_stride = gguf_row_bytes(gt->type, cols);
        if (src_stride == 0) { err = "unsupported GGUF quant type for " + mp.src_a; return false; }
        const size_t dst_stride = static_cast<size_t>(cols / 256) * sk_superblock_bytes(mp.sk_code);
        const uint8_t* base = model->shard(sh).tensor_data(*gt);
        uint8_t* out = static_cast<uint8_t*>(dst);
        auto worker = [&](int64_t r0, int64_t r1, bool& ok_flag) {
            std::vector<float> tmp(static_cast<size_t>(cols));
            for (int64_t r = r0; r < r1; ++r) {
                if (!dequant_gguf_row(gt->type, base + static_cast<size_t>(r) * src_stride, tmp.data(), cols)) {
                    ok_flag = false;
                    return;
                }
                encode_sk_row(tmp.data(), mp.sk_code, out + static_cast<size_t>(r) * dst_stride, static_cast<size_t>(cols));
            }
        };
        const unsigned nt = rows >= 512 ? worker_count() : 1u;
        if (nt == 1) {
            bool ok = true;
            worker(0, rows, ok);
            if (!ok) { err = "failed to dequantize " + mp.src_a; return false; }
            return true;
        }
        std::vector<std::thread> th;
        std::vector<uint8_t> oks(nt, 1);
        for (unsigned ti = 0; ti < nt; ++ti) {
            const int64_t r0 = rows * ti / nt, r1 = rows * (ti + 1) / nt;
            th.emplace_back([&, r0, r1, ti] {
                bool ok = true;
                worker(r0, r1, ok);
                oks[ti] = ok ? 1 : 0;
            });
        }
        for (auto& x : th) x.join();
        for (uint8_t ok : oks) if (!ok) { err = "failed to dequantize " + mp.src_a; return false; }
        return true;
    }

    if (mp.kind == GgufTrunkMap::Kind::PlainF32 || mp.kind == GgufTrunkMap::Kind::LogSsmA) {
        size_t sh = 0;
        const auto* gt = model->find(mp.src_a, &sh);
        if (!gt) { err = "missing GGUF tensor " + mp.src_a; return false; }
        const int64_t n = t.numel();
        const int64_t cols = static_cast<int64_t>(gt->shape[0]);
        const int64_t rows = n / cols;
        const size_t src_stride = gguf_row_bytes(gt->type, cols);
        if (src_stride == 0) { err = "unsupported GGUF quant type for " + mp.src_a; return false; }
        const uint8_t* base = model->shard(sh).tensor_data(*gt);
        float* out = static_cast<float*>(dst);
        for (int64_t r = 0; r < rows; ++r) {
            if (!dequant_gguf_row(gt->type, base + static_cast<size_t>(r) * src_stride, out + r * cols, cols)) {
                err = "failed to dequantize " + mp.src_a;
                return false;
            }
        }
        if (mp.kind == GgufTrunkMap::Kind::LogSsmA) {
            for (int64_t i = 0; i < n; ++i) {
                if (!(out[i] > 0.0f)) { err = "GGUF " + mp.src_a + " has non-positive entry"; return false; }
                out[i] = std::log(out[i]);
            }
        }
        return true;
    }

    if (mp.kind == GgufTrunkMap::Kind::KvBCombined) {
        const int64_t kv_lora = t.shape[1];
        uint16_t* out = static_cast<uint16_t*>(dst);
        if (mp.src_b.empty()) {
            size_t sh = 0;
            const auto* gt = model->find(mp.src_a, &sh);
            if (!gt) { err = "missing GGUF tensor " + mp.src_a; return false; }
            const int64_t rows = t.shape[0];
            const size_t src_stride = gguf_row_bytes(gt->type, kv_lora);
            if (src_stride == 0) { err = "unsupported GGUF quant type for " + mp.src_a; return false; }
            const uint8_t* base = model->shard(sh).tensor_data(*gt);
            std::vector<float> tmp(static_cast<size_t>(kv_lora));
            for (int64_t r = 0; r < rows; ++r) {
                if (!dequant_gguf_row(gt->type, base + static_cast<size_t>(r) * src_stride, tmp.data(), kv_lora)) {
                    err = "failed to dequantize " + mp.src_a;
                    return false;
                }
                for (int64_t k = 0; k < kv_lora; ++k) out[static_cast<size_t>(r) * kv_lora + k] = f32_to_bf16_g(tmp[static_cast<size_t>(k)]);
            }
            return true;
        }
        size_t shk = 0, shv = 0;
        const auto* tk = model->find(mp.src_a, &shk);
        const auto* tv = model->find(mp.src_b, &shv);
        if (!tk || !tv) { err = "missing GGUF attn_k_b / attn_v_b"; return false; }
        // attn_k_b: GGML [nope, kv_lora, H] -> C [H][kv_lora][nope]; transpose each head to [nope][kv_lora]
        // attn_v_b: GGML [kv_lora, vhead, H] -> C [H][vhead][kv_lora]; keep [vhead][kv_lora]
        const int64_t nope = static_cast<int64_t>(tk->shape[0]);
        const int64_t H = static_cast<int64_t>(tk->shape[2]);
        const int64_t vhead = static_cast<int64_t>(tv->shape[1]);
        const int64_t per_head = nope + vhead;
        const size_t k_stride = gguf_row_bytes(tk->type, nope);
        const size_t v_stride = gguf_row_bytes(tv->type, kv_lora);
        if (k_stride == 0 || v_stride == 0) { err = "unsupported GGUF quant type for attn_k_b / attn_v_b"; return false; }
        const uint8_t* kb_base = model->shard(shk).tensor_data(*tk);
        const uint8_t* vb_base = model->shard(shv).tensor_data(*tv);
        std::vector<float> tmp_k(static_cast<size_t>(nope));
        std::vector<float> tmp_v(static_cast<size_t>(kv_lora));
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t k = 0; k < kv_lora; ++k) {
                const uint8_t* src = kb_base + static_cast<size_t>(h * kv_lora + k) * k_stride;
                if (!dequant_gguf_row(tk->type, src, tmp_k.data(), nope)) { err = "failed to dequantize " + mp.src_a; return false; }
                for (int64_t d = 0; d < nope; ++d)
                    out[static_cast<size_t>((h * per_head + d) * kv_lora + k)] = f32_to_bf16_g(tmp_k[static_cast<size_t>(d)]);
            }
            for (int64_t v = 0; v < vhead; ++v) {
                const uint8_t* src = vb_base + static_cast<size_t>(h * vhead + v) * v_stride;
                if (!dequant_gguf_row(tv->type, src, tmp_v.data(), kv_lora)) { err = "failed to dequantize " + mp.src_b; return false; }
                uint16_t* dst_row = out + static_cast<size_t>((h * per_head + nope + v) * kv_lora);
                for (int64_t k = 0; k < kv_lora; ++k) dst_row[k] = f32_to_bf16_g(tmp_v[static_cast<size_t>(k)]);
            }
        }
        return true;
    }

    err = "unknown GGUF trunk mapping kind";
    return false;
}

bool GgufSource::read_expert_slab(const Cfg& c, int il, int eid, void* dst, std::string& err) const {
    const int m = il - c.first_k_dense;
    if (m < 0 || m >= c.n_moe() || eid < 0 || eid >= c.n_exp) {
        err = "expert index out of range";
        return false;
    }
    const auto& e = expert_dir[static_cast<size_t>(m) * c.n_exp + eid];
    const std::string b = "blk." + std::to_string(il) + ".";
    size_t shg = 0, shu = 0, shd = 0;
    const auto* tg = model->find(b + "ffn_gate_exps.weight", &shg);
    const auto* tu = model->find(b + "ffn_up_exps.weight", &shu);
    const auto* td = model->find(b + "ffn_down_exps.weight", &shd);
    if (!tg || !tu || !td) { err = "missing GGUF expert tensors at layer " + std::to_string(il); return false; }

    const int64_t D = c.D, I = c.I_moe;
    const size_t sg_row = gguf_row_bytes(tg->type, D);
    const size_t su_row = gguf_row_bytes(tu->type, D);
    const size_t sd_row = gguf_row_bytes(td->type, I);
    if (!sg_row || !su_row || !sd_row) { err = "unsupported GGUF expert quant type at layer " + std::to_string(il); return false; }

    const size_t gu_dst_row = static_cast<size_t>(D / 256) * sk_superblock_bytes(e.gu_code_id);
    const size_t dn_dst_row = static_cast<size_t>(I / 256) * sk_superblock_bytes(e.dn_code_id);
    uint8_t* out = static_cast<uint8_t*>(dst);

    // 1. S_xd = 1.0 in FP16 (0x3C00) for all I channels
    uint16_t* sxd = reinterpret_cast<uint16_t*>(out);
    for (int64_t i = 0; i < I; ++i) sxd[i] = 0x3C00u;

    // 2. W_gu [2*I, D]: gate rows [0..I), up rows [I..2*I), each FWHT-128 rotated then S_K encoded
    const uint8_t* g_exp = model->shard(shg).tensor_data(*tg) + static_cast<size_t>(eid) * static_cast<size_t>(I) * sg_row;
    const uint8_t* u_exp = model->shard(shu).tensor_data(*tu) + static_cast<size_t>(eid) * static_cast<size_t>(I) * su_row;
    const uint8_t* d_exp = model->shard(shd).tensor_data(*td) + static_cast<size_t>(eid) * static_cast<size_t>(D) * sd_row;

    std::vector<float> buf(static_cast<size_t>(std::max(D, I)));
    uint8_t* gu_out = out + static_cast<size_t>(2 * I);
    for (int64_t r = 0; r < I; ++r) {
        if (!dequant_gguf_row(tg->type, g_exp + static_cast<size_t>(r) * sg_row, buf.data(), D)) {
            err = "failed to dequantize gate expert";
            return false;
        }
        fwht128_f32(buf.data(), buf.data(), static_cast<size_t>(D));
        encode_sk_row(buf.data(), e.gu_code_id, gu_out + static_cast<size_t>(r) * gu_dst_row, static_cast<size_t>(D));
    }
    for (int64_t r = 0; r < I; ++r) {
        if (!dequant_gguf_row(tu->type, u_exp + static_cast<size_t>(r) * su_row, buf.data(), D)) {
            err = "failed to dequantize up expert";
            return false;
        }
        fwht128_f32(buf.data(), buf.data(), static_cast<size_t>(D));
        encode_sk_row(buf.data(), e.gu_code_id, gu_out + static_cast<size_t>(I + r) * gu_dst_row, static_cast<size_t>(D));
    }

    // 3. W_dn [D, I]: FWHT-128 rotated along I then S_K encoded
    uint8_t* dn_out = out + e.dn_offset;
    for (int64_t r = 0; r < D; ++r) {
        if (!dequant_gguf_row(td->type, d_exp + static_cast<size_t>(r) * sd_row, buf.data(), I)) {
            err = "failed to dequantize down expert";
            return false;
        }
        fwht128_f32(buf.data(), buf.data(), static_cast<size_t>(I));
        encode_sk_row(buf.data(), e.dn_code_id, dn_out + static_cast<size_t>(r) * dn_dst_row, static_cast<size_t>(I));
    }

    // 4. Zero tail padding up to body_bytes
    const size_t raw_end = static_cast<size_t>(e.dn_offset) + static_cast<size_t>(D) * dn_dst_row;
    if (raw_end < e.body_bytes) std::memset(out + raw_end, 0, e.body_bytes - raw_end);
    return true;
}

bool GgufSource::transcode_all_experts(const Cfg& c, void* dst, size_t dst_bytes, std::string& err) const {
    if (dst_bytes < sec4_bytes) {
        err = "Section 4 buffer too small for transcoded GGUF experts";
        return false;
    }
    const int n_moe = c.n_moe();
    const size_t total = static_cast<size_t>(n_moe) * static_cast<size_t>(c.n_exp);
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    uint8_t* base = static_cast<uint8_t*>(dst);
    const unsigned nt = worker_count();
    std::vector<std::thread> th;
    th.reserve(nt);
    for (unsigned ti = 0; ti < nt; ++ti) {
        th.emplace_back([&] {
            std::string lerr;
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) return;
                const int m = static_cast<int>(idx / static_cast<size_t>(c.n_exp));
                const int eid = static_cast<int>(idx % static_cast<size_t>(c.n_exp));
                const auto& e = expert_dir[idx];
                if (!read_expert_slab(c, c.first_k_dense + m, eid, base + e.body_offset, lerr)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!failed.exchange(true)) err = lerr;
                    return;
                }
            }
        });
    }
    for (auto& x : th) x.join();
    return !failed.load();
}

}  // namespace strata::ling32
