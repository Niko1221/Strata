// =============================================================================
// engine/src/nemochonk/nemochonk_engine.cu
//
// Complete `NemoChonkModelWeights`, `NemoChonkBatchEngine` (`C1 .. C8`
// Continuous Batching, Bucketed Zero-Doorbell Graph Capture `{1,2,4,8,16,32,64}`
// + 2 Warm Passes, Short-Prompt Folding, Decode Preemption Over Deep Prefill
// Chunks, C1 vs C8 Bitwise Identity), and `forward_naive_fp32_oracle`.
// =============================================================================

#if __has_include("strata/nemochonk/nemochonk_engine.hpp")
#include "strata/nemochonk/nemochonk_engine.hpp"
#else
#include "../../include/strata/nemochonk/nemochonk_engine.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <vector>

namespace strata::nemochonk {

namespace {

inline QuantizedMatrix encode_matrix_for_test(
    uint32_t rows,
    uint32_t cols,
    const float* src,
    uint8_t target_code
) {
    // Respect exact codec alignment contracts (`MXFP4` cols % 32 == 0, `S8_K` cols % 256 == 0)
    if (target_code == CODEC_F32) {
        return QuantizedMatrix::from_f32(rows, cols, src);
    }
    if (target_code == CODEC_MXFP4 && (cols % 32u) == 0u) {
        QuantizedMatrix m;
        m.rows = rows;
        m.cols = cols;
        m.code_id = CODEC_MXFP4;
        const size_t p0 = static_cast<size_t>(rows) * (cols / 2u);
        const size_t p1 = static_cast<size_t>(rows) * (cols / 32u);
        m.storage.assign(p0 + p1, 0u);
        uint8_t* w_u8 = m.storage.data();
        uint8_t* s_u8 = m.storage.data() + p0;
        constexpr float kThresh[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

        const size_t n_blk = (static_cast<size_t>(rows) * cols) / 32u;
        for (size_t blk = 0u; blk < n_blk; ++blk) {
            const float* x = src + blk * 32u;
            float amax = 1e-30f;
            for (size_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(x[i]));
            int e_base = static_cast<int>(std::ceil(std::log2(amax / 6.0f) + 127.0f));
            e_base = std::clamp(e_base, 1, 254);

            float best_err = 1e38f;
            int best_e = e_base;
            uint8_t best_nib[32]{};
            for (int de = -1; de <= 1; ++de) {
                const int e_cand = std::clamp(e_base + de, 0, 254);
                const float sc = std::ldexp(1.0f, e_cand - 127);
                const float inv_sc = 1.0f / std::max(sc, 1e-38f);
                uint8_t cand_nib[32]{};
                float err = 0.0f;
                for (size_t i = 0u; i < 32u; ++i) {
                    const float xn = std::fabs(x[i]) * inv_sc;
                    uint8_t mag = 0u;
                    while (mag < 7u && xn > kThresh[mag]) ++mag;
                    const uint8_t sgn = (x[i] < 0.0f) ? 0x08u : 0x00u;
                    const uint8_t nib = static_cast<uint8_t>(mag | sgn);
                    cand_nib[i] = nib;
                    const float diff = x[i] - kMxfp4E2m1Lut[nib] * sc;
                    err += diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_e = e_cand;
                    std::memcpy(best_nib, cand_nib, 32u);
                }
            }
            s_u8[blk] = static_cast<uint8_t>(best_e);
            uint8_t* dst = w_u8 + blk * 16u;
            for (size_t j = 0u; j < 16u; ++j) {
                dst[j] = static_cast<uint8_t>(best_nib[2u * j] | (best_nib[2u * j + 1u] << 4));
            }
        }
        return m;
    }
    if (target_code == CODEC_S8_K && (cols % kSuperblockWeights) == 0u) {
        QuantizedMatrix m;
        m.rows = rows;
        m.cols = cols;
        m.code_id = CODEC_S8_K;
        const size_t n_sb_row = cols / kSuperblockWeights;
        const size_t row_bytes = n_sb_row * 262u;
        m.storage.assign(static_cast<size_t>(rows) * row_bytes, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* w_row = src + static_cast<size_t>(r) * cols;
            uint8_t* r_dst = m.storage.data() + static_cast<size_t>(r) * row_bytes;
            for (size_t sb = 0u; sb < n_sb_row; ++sb) {
                const float* wb = w_row + sb * 256u;
                uint8_t* bp = r_dst + sb * 262u;
                float amax_sub[4]{};
                float amax_sb = 0.0f;
                for (size_t g = 0u; g < 4u; ++g) {
                    float mx = 0.0f;
                    for (size_t j = 0u; j < 64u; ++j) mx = std::max(mx, std::fabs(wb[g * 64u + j]));
                    amax_sub[g] = mx;
                    amax_sb = std::max(amax_sb, mx);
                }
                const uint16_t d_f16 = fp32_to_fp16(amax_sb / 127.0f);
                const float d_eff = fp16_to_fp32(d_f16);
                std::memcpy(bp, &d_f16, sizeof(uint16_t));
                const float denom = (amax_sb > 0.0f) ? amax_sb : 1.0f;
                uint8_t u[4]{};
                for (size_t g = 0u; g < 4u; ++g) {
                    int ug = static_cast<int>(std::lround((amax_sub[g] / denom) * 255.0f));
                    ug = std::clamp(ug, 0, 255);
                    if (amax_sub[g] > 0.0f && ug == 0) ug = 1;
                    u[g] = static_cast<uint8_t>(ug);
                    bp[2u + g] = u[g];
                }
                int8_t* qd = reinterpret_cast<int8_t*>(bp + 6u);
                for (size_t g = 0u; g < 4u; ++g) {
                    const float eff = d_eff * (static_cast<float>(u[g]) / 255.0f);
                    const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
                    for (size_t j = 0u; j < 64u; ++j) {
                        const int qi = std::clamp(static_cast<int>(std::lround(wb[g * 64u + j] * inv)), -127, 127);
                        qd[g * 64u + j] = static_cast<int8_t>(qi);
                    }
                }
            }
        }
        return m;
    }
    return QuantizedMatrix::from_f32_as_bf16(rows, cols, src);
}

inline void extract_f32_vector(const uint8_t* data, size_t count, uint8_t code_id, std::vector<float>& dst) {
    dst.resize(count);
    if (data == nullptr) return;
    if (code_id == CODEC_F32) {
        std::memcpy(dst.data(), data, count * sizeof(float));
    } else if (code_id == CODEC_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0u; i < count; ++i) dst[i] = bf16_to_fp32(p[i]);
    }
}

inline bool parse_layer_name(
    const std::string& name,
    uint16_t&          out_lid,
    std::string&       out_suffix
) {
    constexpr const char kPrefix[] = "layers.";
    if (name.rfind(kPrefix, 0) != 0) return false;
    const size_t pos1 = sizeof(kPrefix) - 1u;
    const size_t dot = name.find('.', pos1);
    if (dot == std::string::npos || dot == pos1) return false;
    uint32_t lid = 0u;
    for (size_t i = pos1; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        lid = lid * 10u + static_cast<uint32_t>(name[i] - '0');
    }
    out_lid = static_cast<uint16_t>(lid);
    out_suffix = name.substr(dot + 1u);
    return true;
}

inline uint32_t pick_bucket_width(uint32_t rows) noexcept {
    for (uint32_t w : kGraphBucketWidths) {
        if (rows <= w) return w;
    }
    return kGraphBucketWidths.back();
}

} // namespace

// -----------------------------------------------------------------------------
// 1. `NemoChonkModelWeights` Implementation
// -----------------------------------------------------------------------------
void NemoChonkModelWeights::allocate_topology_containers() {
    if (e8p_tables.size() != 2048u) {
        const auto& def_tbl = builtin_fallback_e8p_table();
        e8p_tables.assign(def_tbl.begin(), def_tbl.end());
    }
    block_conns.resize(config.blocks.size());
    for (auto& bc : block_conns) {
        bc.attn_norm.assign(config.dim, 1.0f);
        bc.ffn_norm.assign(config.dim, 1.0f);
    }
    gdp_layers.resize(config.n_gdp_layers);
    for (auto& g : gdp_layers) {
        g.A_log.assign(config.gdp_heads, 0.0f);
        g.dt_bias.assign(config.gdp_heads, 0.0f);
        g.o_norm.assign(config.gdp_gate_dim(), 1.0f);
    }
    dsa_layers.resize(config.n_dsa_layers);
    dense_layers.resize(config.n_dense_layers);
    moe_layers.resize(config.n_moe_layers);
    for (auto& m : moe_layers) {
        m.sc_pre_norm.assign(config.dim, 1.0f);
        m.router_biases.assign(config.n_experts, 0.0f);
        m.expert_entries.resize(config.n_experts);
        m.expert_w1.resize(config.n_experts);
        m.expert_w2.resize(config.n_experts);
    }
    final_norm.assign(config.dim, 1.0f);
}

bool NemoChonkModelWeights::validate(std::string* err) const {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (config.dim == 0u || config.vocab_size == 0u) return fail("Invalid dim or vocab_size");
    if (tok_embeddings.empty()) return fail("tok_embeddings is empty");
    if (output_weight.empty()) return fail("output_weight is empty");
    if (block_conns.size() != config.blocks.size()) return fail("block_conns size mismatch");
    if (gdp_layers.size() != config.n_gdp_layers) return fail("gdp_layers count mismatch");
    if (dsa_layers.size() != config.n_dsa_layers) return fail("dsa_layers count mismatch");
    if (dense_layers.size() != config.n_dense_layers) return fail("dense_layers count mismatch");
    if (moe_layers.size() != config.n_moe_layers) return fail("moe_layers count mismatch");
    for (const auto& b : config.blocks) {
        if (b.mixer == MixerKind::GdpP3 && (b.mixer_slot < 0 || static_cast<uint32_t>(b.mixer_slot) >= config.n_gdp_layers)) {
            return fail("Invalid GDP mixer_slot in block descriptor");
        }
        if (b.mixer == MixerKind::NopeDsaMqa && (b.mixer_slot < 0 || static_cast<uint32_t>(b.mixer_slot) >= config.n_dsa_layers)) {
            return fail("Invalid DSA mixer_slot in block descriptor");
        }
        if (b.ffn == FfnKind::DenseRelu2 && (b.ffn_slot < 0 || static_cast<uint32_t>(b.ffn_slot) >= config.n_dense_layers)) {
            return fail("Invalid Dense ffn_slot in block descriptor");
        }
        if (b.ffn == FfnKind::ShortcutMoE && (b.ffn_slot < 0 || static_cast<uint32_t>(b.ffn_slot) >= config.n_moe_layers)) {
            return fail("Invalid MoE ffn_slot in block descriptor");
        }
    }
    return true;
}

bool NemoChonkModelWeights::set_trunk_tensor(
    const std::string& name,
    const uint8_t*     data,
    size_t             byte_len,
    uint32_t           rows,
    uint32_t           cols,
    uint8_t            code_id,
    bool               fwht128,
    std::string*       err
) {
    (void)byte_len;
    if (name == "sq.e8p_tables") {
        e8p_tables.assign(data, data + std::min<size_t>(byte_len, 2048u));
        return true;
    }
    if (name == "tok_embeddings.weight") {
        tok_embeddings = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128);
        return true;
    }
    if (name == "norm.weight") {
        extract_f32_vector(data, rows, code_id, final_norm);
        return true;
    }
    if (name == "output.weight") {
        output_weight = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128);
        return true;
    }

    uint16_t lid = 0u;
    std::string suffix;
    if (!parse_layer_name(name, lid, suffix)) {
        if (err) *err = "Unrecognized trunk tensor name: " + name;
        return false;
    }

    int blk_idx = -1;
    for (size_t i = 0u; i < config.blocks.size(); ++i) {
        if (config.blocks[i].lid == lid) {
            blk_idx = static_cast<int>(i);
            break;
        }
    }
    if (blk_idx < 0) {
        if (err) *err = "Layer lid not found in blocks: " + name;
        return false;
    }

    const MegatronBlockDesc& b = config.blocks[static_cast<size_t>(blk_idx)];
    auto& conn = block_conns[static_cast<size_t>(blk_idx)];

    if (suffix == "attn_norm") { extract_f32_vector(data, rows, code_id, conn.attn_norm); return true; }
    if (suffix == "ffn_norm")  { extract_f32_vector(data, rows, code_id, conn.ffn_norm); return true; }

    if (b.mixer == MixerKind::GdpP3 && suffix.rfind("gdp.", 0) == 0) {
        auto& g = gdp_layers[static_cast<size_t>(b.mixer_slot)];
        const std::string sub = suffix.substr(4u);
        if (sub == "w_in")    { g.w_in = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "w_conv")  { g.w_conv = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "A_log")   { extract_f32_vector(data, rows, code_id, g.A_log); return true; }
        if (sub == "dt_bias") { extract_f32_vector(data, rows, code_id, g.dt_bias); return true; }
        if (sub == "o_norm")  { extract_f32_vector(data, rows, code_id, g.o_norm); return true; }
        if (sub == "wo")      { g.wo = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
    }

    if (b.mixer == MixerKind::NopeDsaMqa && suffix.rfind("dsa.", 0) == 0) {
        auto& d = dsa_layers[static_cast<size_t>(b.mixer_slot)];
        const std::string sub = suffix.substr(4u);
        if (sub == "wq")                 { d.wq = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "wk")                 { d.wk = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "wv")                 { d.wv = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "wo")                 { d.wo = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "indexer.wq_b")       { d.idx_wq_b = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "indexer.wk")         { d.idx_wk = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "indexer.w_proj")     { d.idx_w_proj = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "indexer.q_norm_w")   { extract_f32_vector(data, rows, code_id, d.idx_q_norm_w); return true; }
        if (sub == "indexer.q_norm_b")   { extract_f32_vector(data, rows, code_id, d.idx_q_norm_b); return true; }
        if (sub == "indexer.k_norm_w")   { extract_f32_vector(data, rows, code_id, d.idx_k_norm_w); return true; }
        if (sub == "indexer.k_norm_b")   { extract_f32_vector(data, rows, code_id, d.idx_k_norm_b); return true; }
        if (sub == "attn_sinks")         { extract_f32_vector(data, rows, code_id, d.attn_sinks); return true; }
    }

    if (b.ffn == FfnKind::DenseRelu2 && suffix.rfind("dense.", 0) == 0) {
        auto& dn = dense_layers[static_cast<size_t>(b.ffn_slot)];
        const std::string sub = suffix.substr(6u);
        if (sub == "w1") { dn.w1 = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "w2") { dn.w2 = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
    }

    if (b.ffn == FfnKind::ShortcutMoE && suffix.rfind("moe.", 0) == 0) {
        auto& m = moe_layers[static_cast<size_t>(b.ffn_slot)];
        const std::string sub = suffix.substr(4u);
        if (sub == "gate")          { m.gate = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "router_biases") { extract_f32_vector(data, rows, code_id, m.router_biases); return true; }
        if (sub == "down_proj")     { m.down_proj = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "up_proj")       { m.up_proj = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "shared_w1")     { m.shared_w1 = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "shared_w2")     { m.shared_w2 = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "sc_pre_norm")   { extract_f32_vector(data, rows, code_id, m.sc_pre_norm); return true; }
    }

    if (err) *err = "Unsupported trunk tensor field: " + name;
    return false;
}

bool NemoChonkModelWeights::set_expert_slab(
    uint32_t                    moe_slot,
    const StrataExpertEntryV11& entry,
    const uint8_t*              slab_ptr,
    std::string*                err
) {
    if (moe_slot >= moe_layers.size()) {
        if (err) *err = "moe_slot out of range";
        return false;
    }
    auto& m = moe_layers[moe_slot];
    if (entry.expert_id >= m.expert_entries.size()) {
        if (err) *err = "expert_id out of range";
        return false;
    }
    m.expert_entries[entry.expert_id] = entry;
    m.expert_w1[entry.expert_id] = QuantizedMatrix::from_external(
        config.expert_hidden_dim, config.latent_dim, entry.w1_code_id, slab_ptr, entry.w1_fwht128()
    );
    m.expert_w2[entry.expert_id] = QuantizedMatrix::from_external(
        config.latent_dim, config.expert_hidden_dim, entry.w2_code_id, slab_ptr + entry.w2_offset, entry.w2_fwht128()
    );
    return true;
}

NemoChonkModelWeights NemoChonkModelWeights::make_synthetic_for_test(
    const ModelConfig& cfg,
    uint64_t           seed,
    uint8_t            weight_code
) {
    NemoChonkModelWeights w;
    w.config = cfg;
    w.allocate_topology_containers();

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    auto gen_mat = [&](uint32_t r, uint32_t c, float scale, uint8_t code) {
        std::vector<float> buf(static_cast<size_t>(r) * c);
        for (float& x : buf) x = nd(rng) * scale;
        return encode_matrix_for_test(r, c, buf.data(), code);
    };

    const float inv_sq_d = 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.dim)));
    w.tok_embeddings = gen_mat(cfg.vocab_size, cfg.dim, 1.5f, weight_code);
    w.output_weight  = gen_mat(cfg.vocab_size, cfg.dim, inv_sq_d * 2.0f, weight_code);
    for (float& x : w.final_norm) x = 0.9f + 0.2f * std::fabs(nd(rng));

    const float r_fin[3] = {-0.2f, 0.4f, -0.5f};
    const float w_fin[3] = {-1.0f, -0.4f, 0.3f};
    const float ret_fin[3] = {1.5f, 1.0f, 0.5f};
    w.final_readout = WideResidualCoeffs::from_logits(r_fin, w_fin, ret_fin, cfg.wide_max_forget);

    for (size_t i = 0u; i < cfg.blocks.size(); ++i) {
        const float shift = 0.03f * static_cast<float>(i);
        const float rl[3] = {-0.3f + shift, 0.5f - shift, -0.8f + shift};
        const float wl[3] = {-1.2f, -0.5f, 0.2f};
        const float retl[3] = {2.0f, 1.2f, 0.4f};
        w.block_conns[i].attn_conn = WideResidualCoeffs::from_logits(rl, wl, retl, cfg.wide_max_forget);
        w.block_conns[i].ffn_conn  = WideResidualCoeffs::from_logits(wl, rl, retl, cfg.wide_max_forget);
        for (float& x : w.block_conns[i].attn_norm) x = 0.95f + 0.1f * nd(rng);
        for (float& x : w.block_conns[i].ffn_norm)  x = 0.95f + 0.1f * nd(rng);
    }

    for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
        auto& gl = w.gdp_layers[g];
        gl.w_in   = gen_mat(cfg.gdp_fused_in_dim(), cfg.dim, inv_sq_d, weight_code);
        gl.w_conv = gen_mat(cfg.gdp_conv_channels(), cfg.gdp_conv_kernel, 0.6f, CODEC_BF16);
        for (uint32_t h = 0u; h < cfg.gdp_heads; ++h) {
            gl.A_log[h]   = -0.6f + 0.2f * nd(rng);
            gl.dt_bias[h] = 0.15f + 0.1f * nd(rng);
        }
        for (float& x : gl.o_norm) x = 0.95f + 0.1f * nd(rng);
        gl.wo = gen_mat(cfg.dim, cfg.gdp_gate_dim(), 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.gdp_gate_dim()))), weight_code);
    }

    for (uint32_t d = 0u; d < cfg.n_dsa_layers; ++d) {
        auto& dl = w.dsa_layers[d];
        dl.wq = gen_mat(cfg.dsa_q_heads * cfg.dsa_head_dim, cfg.dim, inv_sq_d, weight_code);
        dl.wk = gen_mat(cfg.dsa_head_dim, cfg.dim, inv_sq_d, weight_code);
        dl.wv = gen_mat(cfg.dsa_head_dim, cfg.dim, inv_sq_d, weight_code);
        dl.wo = gen_mat(cfg.dim, cfg.dsa_q_heads * cfg.dsa_head_dim, 1.0f / std::sqrt(static_cast<float>(cfg.dsa_q_heads * cfg.dsa_head_dim)), weight_code);
        dl.idx_wq_b   = gen_mat(cfg.dsa_idx_heads * cfg.dsa_idx_dim, cfg.dim, inv_sq_d, CODEC_BF16);
        dl.idx_wk     = gen_mat(cfg.dsa_idx_dim, cfg.dim, inv_sq_d, CODEC_BF16);
        dl.idx_w_proj = gen_mat(cfg.dsa_idx_heads, cfg.dim, inv_sq_d, CODEC_BF16);
        dl.idx_q_norm_w.assign(cfg.dim, 1.0f);
        dl.idx_q_norm_b.assign(cfg.dim, 0.0f);
        dl.idx_k_norm_w.assign(cfg.dsa_idx_dim, 1.0f);
        dl.idx_k_norm_b.assign(cfg.dsa_idx_dim, 0.0f);
        dl.attn_sinks.assign(cfg.dsa_q_heads, -1.5f);
    }

    for (uint32_t f = 0u; f < cfg.n_dense_layers; ++f) {
        auto& dn = w.dense_layers[f];
        dn.w1 = gen_mat(cfg.dense_hidden_dim, cfg.dim, inv_sq_d, weight_code);
        dn.w2 = gen_mat(cfg.dim, cfg.dense_hidden_dim, 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.dense_hidden_dim))), weight_code);
    }

    for (uint32_t m = 0u; m < cfg.n_moe_layers; ++m) {
        auto& ml = w.moe_layers[m];
        const float sc_r[3] = {0.2f, -0.4f, 0.6f};
        const auto sc_c = WideResidualCoeffs::from_logits(sc_r, sc_r, sc_r);
        ml.sc_alpha = {sc_c.alpha[0], sc_c.alpha[1], sc_c.alpha[2]};
        for (float& x : ml.sc_pre_norm) x = 0.95f + 0.1f * nd(rng);
        ml.gate = gen_mat(cfg.n_experts, cfg.dim, inv_sq_d, CODEC_BF16);
        for (float& b : ml.router_biases) b = 0.05f * nd(rng);
        ml.down_proj = gen_mat(cfg.latent_dim, cfg.dim, inv_sq_d, CODEC_BF16);
        ml.up_proj   = gen_mat(cfg.dim, cfg.latent_dim, 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.latent_dim))), CODEC_BF16);
        ml.shared_w1 = gen_mat(cfg.shared_hidden_dim, cfg.dim, inv_sq_d, weight_code);
        ml.shared_w2 = gen_mat(cfg.dim, cfg.shared_hidden_dim, 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.shared_hidden_dim))), weight_code);
        for (uint32_t e = 0u; e < cfg.n_experts; ++e) {
            StrataExpertEntryV11 ent{};
            ent.expert_id  = static_cast<uint16_t>(e);
            ent.w1_code_id = weight_code;
            ent.w2_code_id = weight_code;
            ent.flags      = ((e % 2u == 0u) && (cfg.expert_hidden_dim >= 128u) && (cfg.expert_hidden_dim % 128u == 0u)) ? 0x02u : 0x00u;
            ml.expert_entries[e] = ent;
            ml.expert_w1[e] = gen_mat(cfg.expert_hidden_dim, cfg.latent_dim, 1.0f / std::sqrt(static_cast<float>(cfg.latent_dim)), weight_code);
            ml.expert_w2[e] = gen_mat(cfg.latent_dim, cfg.expert_hidden_dim, 1.0f / std::sqrt(static_cast<float>(cfg.expert_hidden_dim)), weight_code);
            ml.expert_w2[e].fwht128 = ent.w2_fwht128();
        }
    }

    return w;
}

// -----------------------------------------------------------------------------
// 2. `NemoChonkBatchEngine` Fixed Workspace & Lifecycle
// -----------------------------------------------------------------------------
void NemoChonkBatchEngine::FixedBatchWorkspace::ensure(uint32_t rows, const ModelConfig& cfg) {
    max_rows = rows;
    const size_t mr = rows;
    row_token_ids.assign(mr, 0);
    row_slots.assign(mr, -1);
    active_mask.assign(mr, 0u);
    want_logits_mask.assign(mr, 0u);
    streams_cur.assign(mr * 3u * cfg.dim, 0.0f);
    streams_pre.assign(mr * 3u * cfg.dim, 0.0f);
    streams_mid.assign(mr * 3u * cfg.dim, 0.0f);
    x_mix.assign(mr * cfg.dim, 0.0f);
    u_mix.assign(mr * cfg.dim, 0.0f);
    x_ffn.assign(mr * cfg.dim, 0.0f);
    x_sc.assign(mr * cfg.dim, 0.0f);
    x_shared.assign(mr * cfg.dim, 0.0f);
    u_ffn.assign(mr * cfg.dim, 0.0f);
    h_final.assign(mr * cfg.dim, 0.0f);
    logits_out.assign(mr * cfg.vocab_size, 0.0f);

    slot_stream_ptrs.assign(mr, nullptr);
    gdp_ptrs.assign(cfg.n_gdp_layers, std::vector<GdpLayerState*>(mr, nullptr));
    dsa_ptrs.assign(cfg.n_dsa_layers, std::vector<DsaKvCache*>(mr, nullptr));
    gdp_lazy_tokens.resize(cfg.n_gdp_layers);

    gdp_ws.ensure(rows, cfg);
    dsa_ws.ensure(rows, cfg);
    moe_ws.ensure(rows, cfg);
}

bool NemoChonkBatchEngine::init(
    const NemoChonkModelWeights&  weights,
    const NemoChonkEngineOptions& opts,
    std::string*                  err
) {
    if (!weights.validate(err)) return false;
    if (opts.max_running == 0u || opts.max_running > kMaxRunningSlots) {
        if (err) *err = "max_running must be in [1..8]";
        return false;
    }

    weights_ = &weights;
    opts_    = opts;
    initialized_ = false;
    warmup_passes_ = 0u;
    eager_chunks_  = 0u;
    join_epoch_    = 0u;

    const ModelConfig& cfg = weights_->config;
    const uint64_t slot_vmm_reserve_bytes = std::max<uint64_t>(
        2ull * kVmmGranuleBytes,
        static_cast<uint64_t>(cfg.n_dsa_layers) *
        static_cast<uint64_t>(dsa_layer_bytes_per_token(opts_.kv_format, cfg.dsa_head_dim, cfg.dsa_idx_dim)) *
        std::max<uint64_t>(opts_.max_context, 4096ull)
    );

    slots_.resize(opts_.max_running);
    for (uint32_t s = 0u; s < opts_.max_running; ++s) {
        auto& sl = slots_[s];
        sl.slot_id = s;
        sl.active  = false;
        sl.finished = false;
        sl.ready_for_decode = false;
        sl.seq_pos = 0u;
        sl.streams_cur.assign(static_cast<size_t>(3u) * cfg.dim, 0.0f);
        sl.gdp.init(cfg);
        sl.dsa.init(cfg, opts_.kv_format, opts_.vram_kv_page_budget);
        sl.last_logits.assign(cfg.vocab_size, 0.0f);
        if (opts_.enable_vmm_arena) {
            if (!sl.vmm_arena.reserve(slot_vmm_reserve_bytes, kVmmGranuleBytes)) {
                if (err) *err = "Failed to reserve 2 MiB VMM arena for slot";
                return false;
            }
        }
    }

    warmup_slot_.slot_id = 0u;
    warmup_slot_.streams_cur.assign(static_cast<size_t>(3u) * cfg.dim, 0.0f);
    warmup_slot_.gdp.init(cfg);
    warmup_slot_.dsa.init(cfg, opts_.kv_format, opts_.vram_kv_page_budget);

    batch_ws_.ensure(kMaxBatchVerifyRows, cfg);

    initialized_ = true;
    if (opts_.enable_graphs) {
        if (!capture_and_warmup_graphs(err)) {
            initialized_ = false;
            return false;
        }
    }
    return true;
}

bool NemoChonkBatchEngine::capture_and_warmup_graphs(std::string* err) {
    if (!initialized_ || weights_ == nullptr) {
        if (err) *err = "Engine not initialized";
        return false;
    }

    const ModelConfig& cfg = weights_->config;
    const uint8_t* e8p = weights_->e8p_tables.empty() ? nullptr : weights_->e8p_tables.data();
    const CodecOps* cops = &opts_.codec_ops;
    const TierDispatchHook* thook = &opts_.tier_hook;

    bucket_graphs_.clear();
    bucket_graphs_.resize(kGraphBucketWidths.size());
    warmup_passes_ = 0u;

    for (size_t b_idx = 0u; b_idx < kGraphBucketWidths.size(); ++b_idx) {
        const uint32_t B = kGraphBucketWidths[b_idx];
        auto& entry = bucket_graphs_[b_idx];
        entry.width = B;
        entry.cond_active = std::make_unique<gpu::CondHandle>(1u);

        compute_stream_.begin_capture();
        compute_stream_.begin_conditional_if(entry.cond_active.get());

        // 1. Embedding lookup + zero pad rows `[0 .. B-1]`
        compute_stream_.enqueue([this, B, &cfg, e8p]() {
            const uint32_t dim = cfg.dim;
            std::vector<float> emb_row(dim, 0.0f);
            for (uint32_t r = 0u; r < B; ++r) {
                float* dst = batch_ws_.streams_cur.data() + static_cast<size_t>(r) * 3u * dim;
                if (batch_ws_.active_mask[r] == 0u) {
                    std::fill_n(dst, static_cast<size_t>(3u) * dim, 0.0f);
                    continue;
                }
                const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(
                    batch_ws_.row_token_ids[r], 0, static_cast<int32_t>(cfg.vocab_size - 1u)
                ));
                builtin_dequantize_matrix_row(weights_->tok_embeddings, tid, emb_row.data(), e8p);
                for (uint32_t s = 0u; s < 3u; ++s) {
                    std::copy_n(emb_row.data(), dim, dst + static_cast<size_t>(s) * dim);
                }
            }
        });

        // 2. Exact 44-block (or scaled `cfg.blocks.size()`) Megatron forward graph
        for (size_t blk_i = 0u; blk_i < cfg.blocks.size(); ++blk_i) {
            const MegatronBlockDesc& blk = cfg.blocks[blk_i];
            const NemoChonkBlockConnWeights& conn = weights_->block_conns[blk_i];

            // Snapshot PRE-mixer state for ShortcutMoE invariant
            compute_stream_.enqueue([this, B, &cfg]() {
                const uint32_t s3 = 3u * cfg.dim;
                for (uint32_t r = 0u; r < B; ++r) {
                    float* dst = batch_ws_.streams_pre.data() + static_cast<size_t>(r) * s3;
                    if (batch_ws_.active_mask[r] == 0u) {
                        std::fill_n(dst, s3, 0.0f);
                    } else {
                        std::copy_n(batch_ws_.streams_cur.data() + static_cast<size_t>(r) * s3, s3, dst);
                    }
                }
            });

            // 2a) Optional Mixer Sublayer
            if (blk.mixer != MixerKind::None) {
                wide_read_rmsnorm(
                    compute_stream_,
                    batch_ws_.streams_cur.data(),
                    conn.attn_conn.alpha,
                    conn.attn_norm.data(),
                    batch_ws_.x_mix.data(),
                    B,
                    cfg.dim,
                    cfg.rms_eps,
                    batch_ws_.active_mask.data()
                );

                if (blk.mixer == MixerKind::GdpP3) {
                    const uint32_t g_slot = static_cast<uint32_t>(blk.mixer_slot);
                    gdp_sublayer_forward(
                        compute_stream_,
                        opts_.enable_lazy_gdp_commit ? &aux_stream_ : nullptr,
                        cfg,
                        weights_->gdp_layers[g_slot],
                        batch_ws_.gdp_ptrs[g_slot].data(),
                        batch_ws_.row_slots.data(),
                        g_slot,
                        batch_ws_.x_mix.data(),
                        batch_ws_.u_mix.data(),
                        batch_ws_.gdp_ws,
                        B,
                        /*single_slot_contiguous=*/false,
                        batch_ws_.active_mask.data(),
                        nullptr,
                        opts_.enable_lazy_gdp_commit ? &batch_ws_.gdp_lazy_tokens[g_slot] : nullptr,
                        e8p,
                        cops
                    );
                } else {
                    const uint32_t d_slot = static_cast<uint32_t>(blk.mixer_slot);
                    dsa_sublayer_forward(
                        compute_stream_,
                        cfg,
                        weights_->dsa_layers[d_slot],
                        batch_ws_.dsa_ptrs[d_slot].data(),
                        batch_ws_.row_slots.data(),
                        d_slot,
                        batch_ws_.x_mix.data(),
                        batch_ws_.u_mix.data(),
                        batch_ws_.dsa_ws,
                        B,
                        /*single_slot_contiguous=*/false,
                        batch_ws_.active_mask.data(),
                        nullptr,
                        nullptr,
                        e8p,
                        cops
                    );
                }

                wide_write(
                    compute_stream_,
                    batch_ws_.streams_cur.data(),
                    batch_ws_.u_mix.data(),
                    conn.attn_conn.w,
                    conn.attn_conn.gamma,
                    batch_ws_.streams_mid.data(),
                    B,
                    cfg.dim,
                    batch_ws_.active_mask.data()
                );
            } else {
                compute_stream_.enqueue([this, B, &cfg]() {
                    const uint32_t s3 = 3u * cfg.dim;
                    for (uint32_t r = 0u; r < B; ++r) {
                        float* dst = batch_ws_.streams_mid.data() + static_cast<size_t>(r) * s3;
                        if (batch_ws_.active_mask[r] == 0u) {
                            std::fill_n(dst, s3, 0.0f);
                        } else {
                            std::copy_n(batch_ws_.streams_cur.data() + static_cast<size_t>(r) * s3, s3, dst);
                        }
                    }
                });
            }

            // 2b) Optional FFN Sublayer
            if (blk.ffn == FfnKind::DenseRelu2) {
                const uint32_t f_slot = static_cast<uint32_t>(blk.ffn_slot);
                wide_read_rmsnorm(
                    compute_stream_,
                    batch_ws_.streams_mid.data(),
                    conn.ffn_conn.alpha,
                    conn.ffn_norm.data(),
                    batch_ws_.x_ffn.data(),
                    B,
                    cfg.dim,
                    cfg.rms_eps,
                    batch_ws_.active_mask.data()
                );
                dense_clamped_relu2_ffn(
                    compute_stream_,
                    cfg,
                    weights_->dense_layers[f_slot],
                    batch_ws_.x_ffn.data(),
                    batch_ws_.u_ffn.data(),
                    batch_ws_.moe_ws,
                    B,
                    batch_ws_.active_mask.data(),
                    e8p,
                    cops
                );
                wide_write(
                    compute_stream_,
                    batch_ws_.streams_mid.data(),
                    batch_ws_.u_ffn.data(),
                    conn.ffn_conn.w,
                    conn.ffn_conn.gamma,
                    batch_ws_.streams_cur.data(),
                    B,
                    cfg.dim,
                    batch_ws_.active_mask.data()
                );
            } else if (blk.ffn == FfnKind::ShortcutMoE) {
                const uint32_t m_slot = static_cast<uint32_t>(blk.ffn_slot);
                const MoeLayerParams& moe = weights_->moe_layers[m_slot];
                // Routed MoE reads PRE-mixer `streams_pre`; Shared Expert reads POST-mixer `streams_mid`!
                wide_read_rmsnorm(
                    compute_stream_,
                    batch_ws_.streams_pre.data(),
                    moe.sc_alpha.data(),
                    moe.sc_pre_norm.data(),
                    batch_ws_.x_sc.data(),
                    B,
                    cfg.dim,
                    cfg.rms_eps,
                    batch_ws_.active_mask.data()
                );
                wide_read_rmsnorm(
                    compute_stream_,
                    batch_ws_.streams_mid.data(),
                    conn.ffn_conn.alpha,
                    conn.ffn_norm.data(),
                    batch_ws_.x_shared.data(),
                    B,
                    cfg.dim,
                    cfg.rms_eps,
                    batch_ws_.active_mask.data()
                );
                shortcut_moe_forward(
                    compute_stream_,
                    cfg,
                    moe,
                    m_slot,
                    batch_ws_.x_sc.data(),
                    batch_ws_.x_shared.data(),
                    batch_ws_.u_ffn.data(),
                    batch_ws_.moe_ws,
                    B,
                    &join_word_,
                    &join_epoch_,
                    batch_ws_.active_mask.data(),
                    e8p,
                    cops,
                    thook
                );
                wide_write(
                    compute_stream_,
                    batch_ws_.streams_mid.data(),
                    batch_ws_.u_ffn.data(),
                    conn.ffn_conn.w,
                    conn.ffn_conn.gamma,
                    batch_ws_.streams_cur.data(),
                    B,
                    cfg.dim,
                    batch_ws_.active_mask.data()
                );
            } else {
                compute_stream_.enqueue([this, B, &cfg]() {
                    const uint32_t s3 = 3u * cfg.dim;
                    for (uint32_t r = 0u; r < B; ++r) {
                        float* dst = batch_ws_.streams_cur.data() + static_cast<size_t>(r) * s3;
                        if (batch_ws_.active_mask[r] == 0u) {
                            std::fill_n(dst, s3, 0.0f);
                        } else {
                            std::copy_n(batch_ws_.streams_mid.data() + static_cast<size_t>(r) * s3, s3, dst);
                        }
                    }
                });
            }
        }

        // Join any pending lazy GDP state commits on `aux_stream_` cleanly
        if (opts_.enable_lazy_gdp_commit) {
            for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
                compute_stream_.wait_event(batch_ws_.gdp_lazy_tokens[g].done_event);
            }
        }

        // 3. Final readout + slot stream writeback + FP32 LM Head logits
        wide_read_rmsnorm(
            compute_stream_,
            batch_ws_.streams_cur.data(),
            weights_->final_readout.alpha,
            weights_->final_norm.data(),
            batch_ws_.h_final.data(),
            B,
            cfg.dim,
            cfg.rms_eps,
            batch_ws_.active_mask.data()
        );

        compute_stream_.enqueue([this, B, &cfg, e8p, cops]() {
            const uint32_t dim = cfg.dim;
            const uint32_t V   = cfg.vocab_size;
            for (uint32_t r = 0u; r < B; ++r) {
                float* l_dst = batch_ws_.logits_out.data() + static_cast<size_t>(r) * V;
                if (batch_ws_.active_mask[r] == 0u) {
                    std::fill_n(l_dst, V, 0.0f);
                    continue;
                }
                if (batch_ws_.slot_stream_ptrs[r] != nullptr) {
                    std::copy_n(
                        batch_ws_.streams_cur.data() + static_cast<size_t>(r) * 3u * dim,
                        3u * dim,
                        batch_ws_.slot_stream_ptrs[r]
                    );
                }
                if (batch_ws_.want_logits_mask[r] != 0u) {
                    const float* hr = batch_ws_.h_final.data() + static_cast<size_t>(r) * dim;
                    for (uint32_t v = 0u; v < V; ++v) {
                        l_dst[v] = quantized_dot_row(weights_->output_weight, v, hr, e8p, cops);
                    }
                } else {
                    std::fill_n(l_dst, V, 0.0f);
                }
            }
        });

        compute_stream_.end_conditional_if();
        const gpu::CapturedGraph cg = compute_stream_.end_capture();
        if (!cg.valid()) {
            if (err) *err = "Failed to capture bucket graph";
            return false;
        }
        entry.exec = compute_stream_.instantiate(cg);
        if (!entry.exec.valid()) {
            if (err) *err = "Failed to instantiate bucket graph";
            return false;
        }

        // 4. Execute 2 warm passes on dedicated `warmup_slot_` + zero pad rows + sanitize GDP state
        for (uint32_t wp = 0u; wp < 2u; ++wp) {
            std::vector<WindowTokenTask> warm_tasks = {WindowTokenTask{0u, 0, true}};
            populate_bucket_descriptors(B, warm_tasks, &warmup_slot_);
            entry.cond_active->set(1u);
            compute_stream_.launch(entry.exec);
            compute_stream_.synchronize();

            zero_pad_rows(compute_stream_, batch_ws_.h_final.data(), 1u, B, cfg.dim);
            zero_pad_rows(compute_stream_, batch_ws_.logits_out.data(), 1u, B, cfg.vocab_size);
            (void)sanitize_gdp_warmup_state(
                warmup_slot_.gdp,
                batch_ws_.streams_cur.data(),
                batch_ws_.streams_cur.size(),
                /*zero_state=*/true
            );
            warmup_slot_.dsa.reset();
            std::fill(warmup_slot_.streams_cur.begin(), warmup_slot_.streams_cur.end(), 0.0f);
            ++warmup_passes_;
        }

        // Reset stats after warmup so runtime telemetry counts inference launches cleanly
        entry.exec.reset_stats();
    }

    compute_stream_.reset_stats();
    aux_stream_.reset_stats();
    return true;
}

void NemoChonkBatchEngine::populate_bucket_descriptors(
    uint32_t                            bucket_width,
    const std::vector<WindowTokenTask>& tasks,
    BatchSlotState*                     target_slot_override
) {
    const ModelConfig& cfg = weights_->config;
    const uint32_t M = static_cast<uint32_t>(tasks.size());
    for (uint32_t r = 0u; r < bucket_width; ++r) {
        if (r < M) {
            const WindowTokenTask& t = tasks[r];
            BatchSlotState& sl = target_slot_override ? *target_slot_override : slots_.at(t.slot_id);
            batch_ws_.active_mask[r]      = 1u;
            batch_ws_.want_logits_mask[r] = t.want_logits ? 1u : 0u;
            batch_ws_.row_token_ids[r]    = t.token_id;
            batch_ws_.row_slots[r]        = static_cast<int32_t>(t.slot_id);
            batch_ws_.slot_stream_ptrs[r] = sl.streams_cur.data();
            for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
                batch_ws_.gdp_ptrs[g][r] = &sl.gdp.layers[g];
            }
            for (uint32_t d = 0u; d < cfg.n_dsa_layers; ++d) {
                batch_ws_.dsa_ptrs[d][r] = &sl.dsa.layers[d];
            }
        } else {
            batch_ws_.active_mask[r]      = 0u;
            batch_ws_.want_logits_mask[r] = 0u;
            batch_ws_.row_token_ids[r]    = 0;
            batch_ws_.row_slots[r]        = -1;
            batch_ws_.slot_stream_ptrs[r] = nullptr;
            for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
                batch_ws_.gdp_ptrs[g][r] = nullptr;
            }
            for (uint32_t d = 0u; d < cfg.n_dsa_layers; ++d) {
                batch_ws_.dsa_ptrs[d][r] = nullptr;
            }
        }
    }
}

bool NemoChonkBatchEngine::ensure_slot_vmm_capacity(BatchSlotState& slot, uint32_t target_tokens) {
    if (!opts_.enable_vmm_arena || slot.vmm_arena.reserved_bytes() == 0u) return true;
    const ModelConfig& cfg = weights_->config;
    const uint64_t per_tok = static_cast<uint64_t>(cfg.n_dsa_layers) *
                             dsa_layer_bytes_per_token(opts_.kv_format, cfg.dsa_head_dim, cfg.dsa_idx_dim);
    const uint64_t need_bytes = std::max<uint64_t>(kVmmGranuleBytes, static_cast<uint64_t>(target_tokens) * per_tok);
    const uint64_t capped = std::min(need_bytes, slot.vmm_arena.reserved_bytes());
    return slot.vmm_arena.ensure_mapped_bytes(capped);
}

void NemoChonkBatchEngine::reset_all_slots() noexcept {
    for (uint32_t s = 0u; s < slots_.size(); ++s) {
        reset_slot(s);
    }
}

void NemoChonkBatchEngine::reset_slot(uint32_t slot_id) noexcept {
    if (slot_id >= slots_.size()) return;
    auto& sl = slots_[slot_id];
    sl.active = false;
    sl.finished = false;
    sl.ready_for_decode = false;
    sl.request_id = 0u;
    sl.seq_pos = 0u;
    std::fill(sl.streams_cur.begin(), sl.streams_cur.end(), 0.0f);
    sl.gdp.reset();
    sl.dsa.reset();
    sl.prompt_tokens.clear();
    sl.prompt_cursor = 0u;
    sl.generated_tokens.clear();
    std::fill(sl.last_logits.begin(), sl.last_logits.end(), 0.0f);
    sl.next_decode_token = -1;
    sl.max_new_tokens = 0u;
    sl.prefill_chunks_run = 0u;
    sl.decode_steps_run = 0u;
}

bool NemoChonkBatchEngine::release_slot(uint32_t slot_id) noexcept {
    if (slot_id >= slots_.size()) return false;
    reset_slot(slot_id);
    if (opts_.enable_vmm_arena) {
        return slots_[slot_id].vmm_arena.trim_to_bytes(0u);
    }
    return true;
}

bool NemoChonkBatchEngine::submit_request(
    uint32_t                    slot_id,
    const std::vector<int32_t>& prompt,
    uint32_t                    max_new_tokens,
    int32_t                     eos_token,
    uint64_t                    request_id,
    std::string*                err
) {
    if (!initialized_) {
        if (err) *err = "Engine not initialized";
        return false;
    }
    if (slot_id >= opts_.max_running) {
        if (err) *err = "slot_id exceeds max_running";
        return false;
    }
    if (prompt.empty()) {
        if (err) *err = "Prompt cannot be empty";
        return false;
    }
    reset_slot(slot_id);
    auto& sl = slots_[slot_id];
    sl.active            = true;
    sl.finished          = false;
    sl.ready_for_decode  = false;
    sl.request_id        = request_id;
    sl.prompt_tokens     = prompt;
    sl.prompt_cursor     = 0u;
    sl.eos_token         = eos_token;
    sl.max_new_tokens    = max_new_tokens;
    return ensure_slot_vmm_capacity(sl, static_cast<uint32_t>(prompt.size() + max_new_tokens));
}

bool NemoChonkBatchEngine::has_unfinished_slots() const noexcept {
    for (const auto& sl : slots_) {
        if (sl.active && !sl.finished) return true;
    }
    return false;
}

int32_t NemoChonkBatchEngine::argmax_fp32(const float* logits, uint32_t vocab_size) noexcept {
    if (logits == nullptr || vocab_size == 0u) return 0;
    uint32_t best_idx = 0u;
    float best_val = logits[0];
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    return static_cast<int32_t>(best_idx);
}

bool NemoChonkBatchEngine::execute_window_eager(
    const std::vector<WindowTokenTask>& tasks,
    BatchSlotState*                     target_slot_override
) {
    const uint32_t M = static_cast<uint32_t>(tasks.size());
    if (M == 0u || M > kMaxBatchVerifyRows) return false;
    const ModelConfig& cfg = weights_->config;
    const uint8_t* e8p = weights_->e8p_tables.empty() ? nullptr : weights_->e8p_tables.data();
    const CodecOps* cops = &opts_.codec_ops;
    const TierDispatchHook* thook = &opts_.tier_hook;

    populate_bucket_descriptors(M, tasks, target_slot_override);

    compute_stream_.enqueue([this, M, &cfg, e8p]() {
        const uint32_t dim = cfg.dim;
        std::vector<float> emb_row(dim, 0.0f);
        for (uint32_t r = 0u; r < M; ++r) {
            float* dst = batch_ws_.streams_cur.data() + static_cast<size_t>(r) * 3u * dim;
            const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(
                batch_ws_.row_token_ids[r], 0, static_cast<int32_t>(cfg.vocab_size - 1u)
            ));
            builtin_dequantize_matrix_row(weights_->tok_embeddings, tid, emb_row.data(), e8p);
            for (uint32_t s = 0u; s < 3u; ++s) {
                std::copy_n(emb_row.data(), dim, dst + static_cast<size_t>(s) * dim);
            }
        }
    });

    for (size_t blk_i = 0u; blk_i < cfg.blocks.size(); ++blk_i) {
        const MegatronBlockDesc& blk = cfg.blocks[blk_i];
        const NemoChonkBlockConnWeights& conn = weights_->block_conns[blk_i];

        std::copy_n(batch_ws_.streams_cur.data(), static_cast<size_t>(M) * 3u * cfg.dim, batch_ws_.streams_pre.data());

        if (blk.mixer != MixerKind::None) {
            wide_read_rmsnorm(
                compute_stream_, batch_ws_.streams_cur.data(),
                conn.attn_conn.alpha, conn.attn_norm.data(),
                batch_ws_.x_mix.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
            );
            if (blk.mixer == MixerKind::GdpP3) {
                const uint32_t g_slot = static_cast<uint32_t>(blk.mixer_slot);
                gdp_sublayer_forward(
                    compute_stream_,
                    opts_.enable_lazy_gdp_commit ? &aux_stream_ : nullptr,
                    cfg, weights_->gdp_layers[g_slot],
                    batch_ws_.gdp_ptrs[g_slot].data(), batch_ws_.row_slots.data(), g_slot,
                    batch_ws_.x_mix.data(), batch_ws_.u_mix.data(), batch_ws_.gdp_ws,
                    M, /*single_slot_contiguous=*/false, batch_ws_.active_mask.data(), nullptr,
                    opts_.enable_lazy_gdp_commit ? &batch_ws_.gdp_lazy_tokens[g_slot] : nullptr, e8p, cops
                );
            } else {
                const uint32_t d_slot = static_cast<uint32_t>(blk.mixer_slot);
                dsa_sublayer_forward(
                    compute_stream_, cfg, weights_->dsa_layers[d_slot],
                    batch_ws_.dsa_ptrs[d_slot].data(), batch_ws_.row_slots.data(), d_slot,
                    batch_ws_.x_mix.data(), batch_ws_.u_mix.data(), batch_ws_.dsa_ws,
                    M, /*single_slot_contiguous=*/false, batch_ws_.active_mask.data(),
                    nullptr, nullptr, e8p, cops
                );
            }
            wide_write(
                compute_stream_, batch_ws_.streams_cur.data(), batch_ws_.u_mix.data(),
                conn.attn_conn.w, conn.attn_conn.gamma,
                batch_ws_.streams_mid.data(), M, cfg.dim, batch_ws_.active_mask.data()
            );
        } else {
            std::copy_n(batch_ws_.streams_cur.data(), static_cast<size_t>(M) * 3u * cfg.dim, batch_ws_.streams_mid.data());
        }

        if (blk.ffn == FfnKind::DenseRelu2) {
            const uint32_t f_slot = static_cast<uint32_t>(blk.ffn_slot);
            wide_read_rmsnorm(
                compute_stream_, batch_ws_.streams_mid.data(),
                conn.ffn_conn.alpha, conn.ffn_norm.data(),
                batch_ws_.x_ffn.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
            );
            dense_clamped_relu2_ffn(
                compute_stream_, cfg, weights_->dense_layers[f_slot],
                batch_ws_.x_ffn.data(), batch_ws_.u_ffn.data(), batch_ws_.moe_ws,
                M, batch_ws_.active_mask.data(), e8p, cops
            );
            wide_write(
                compute_stream_, batch_ws_.streams_mid.data(), batch_ws_.u_ffn.data(),
                conn.ffn_conn.w, conn.ffn_conn.gamma,
                batch_ws_.streams_cur.data(), M, cfg.dim, batch_ws_.active_mask.data()
            );
        } else if (blk.ffn == FfnKind::ShortcutMoE) {
            const uint32_t m_slot = static_cast<uint32_t>(blk.ffn_slot);
            const MoeLayerParams& moe = weights_->moe_layers[m_slot];
            wide_read_rmsnorm(
                compute_stream_, batch_ws_.streams_pre.data(),
                moe.sc_alpha.data(), moe.sc_pre_norm.data(),
                batch_ws_.x_sc.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
            );
            wide_read_rmsnorm(
                compute_stream_, batch_ws_.streams_mid.data(),
                conn.ffn_conn.alpha, conn.ffn_norm.data(),
                batch_ws_.x_shared.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
            );
            shortcut_moe_forward(
                compute_stream_, cfg, moe, m_slot,
                batch_ws_.x_sc.data(), batch_ws_.x_shared.data(), batch_ws_.u_ffn.data(),
                batch_ws_.moe_ws, M, &join_word_, &join_epoch_,
                batch_ws_.active_mask.data(), e8p, cops, thook
            );
            wide_write(
                compute_stream_, batch_ws_.streams_mid.data(), batch_ws_.u_ffn.data(),
                conn.ffn_conn.w, conn.ffn_conn.gamma,
                batch_ws_.streams_cur.data(), M, cfg.dim, batch_ws_.active_mask.data()
            );
        } else {
            std::copy_n(batch_ws_.streams_mid.data(), static_cast<size_t>(M) * 3u * cfg.dim, batch_ws_.streams_cur.data());
        }
    }

    if (opts_.enable_lazy_gdp_commit) {
        for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
            compute_stream_.wait_event(batch_ws_.gdp_lazy_tokens[g].done_event);
        }
    }

    wide_read_rmsnorm(
        compute_stream_, batch_ws_.streams_cur.data(),
        weights_->final_readout.alpha, weights_->final_norm.data(),
        batch_ws_.h_final.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
    );

    compute_stream_.enqueue([this, M, &cfg, e8p, cops]() {
        const uint32_t dim = cfg.dim;
        const uint32_t V   = cfg.vocab_size;
        for (uint32_t r = 0u; r < M; ++r) {
            if (batch_ws_.slot_stream_ptrs[r] != nullptr) {
                std::copy_n(
                    batch_ws_.streams_cur.data() + static_cast<size_t>(r) * 3u * dim,
                    3u * dim,
                    batch_ws_.slot_stream_ptrs[r]
                );
            }
            float* l_dst = batch_ws_.logits_out.data() + static_cast<size_t>(r) * V;
            if (batch_ws_.want_logits_mask[r] != 0u) {
                const float* hr = batch_ws_.h_final.data() + static_cast<size_t>(r) * dim;
                for (uint32_t v = 0u; v < V; ++v) {
                    l_dst[v] = quantized_dot_row(weights_->output_weight, v, hr, e8p, cops);
                }
            } else {
                std::fill_n(l_dst, V, 0.0f);
            }
        }
    });
    compute_stream_.synchronize();
    return true;
}

bool NemoChonkBatchEngine::execute_long_prefill_chunk(
    BatchSlotState&     slot,
    const int32_t*      tokens,
    uint32_t            chunk_len,
    bool                compute_last_logits,
    std::vector<float>* out_last_logits,
    std::vector<float>* out_last_hidden
) {
    if (chunk_len == 0u) return true;
    const ModelConfig& cfg = weights_->config;
    const uint8_t* e8p = weights_->e8p_tables.empty() ? nullptr : weights_->e8p_tables.data();
    const CodecOps* cops = &opts_.codec_ops;
    const TierDispatchHook* thook = &opts_.tier_hook;

    ensure_slot_vmm_capacity(slot, slot.seq_pos + chunk_len);

    // Dedicated non-borrowing long-prefill workspace (never borrows from `batch_ws_`!)
    std::vector<float> streams_cur(static_cast<size_t>(chunk_len) * 3u * cfg.dim, 0.0f);
    std::vector<float> streams_pre(static_cast<size_t>(chunk_len) * 3u * cfg.dim, 0.0f);
    std::vector<float> streams_mid(static_cast<size_t>(chunk_len) * 3u * cfg.dim, 0.0f);
    std::vector<float> x_mix(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> u_mix(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> x_ffn(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> x_sc(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> x_shared(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> u_ffn(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> h_final(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);

    GdpWorkspace local_gdp_ws;
    DsaWorkspace local_dsa_ws;
    MoeWorkspace local_moe_ws;
    local_gdp_ws.ensure(chunk_len, cfg);
    local_dsa_ws.ensure(chunk_len, cfg);
    local_moe_ws.ensure(chunk_len, cfg);

    std::vector<float> emb_row(cfg.dim, 0.0f);
    for (uint32_t t = 0u; t < chunk_len; ++t) {
        const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(
            tokens[t], 0, static_cast<int32_t>(cfg.vocab_size - 1u)
        ));
        builtin_dequantize_matrix_row(weights_->tok_embeddings, tid, emb_row.data(), e8p);
        float* dst = streams_cur.data() + static_cast<size_t>(t) * 3u * cfg.dim;
        for (uint32_t s = 0u; s < 3u; ++s) {
            std::copy_n(emb_row.data(), cfg.dim, dst + static_cast<size_t>(s) * cfg.dim);
        }
    }

    for (size_t blk_i = 0u; blk_i < cfg.blocks.size(); ++blk_i) {
        const MegatronBlockDesc& blk = cfg.blocks[blk_i];
        const NemoChonkBlockConnWeights& conn = weights_->block_conns[blk_i];

        std::copy(streams_cur.begin(), streams_cur.end(), streams_pre.begin());

        if (blk.mixer != MixerKind::None) {
            wide_read_rmsnorm(
                compute_stream_, streams_cur.data(),
                conn.attn_conn.alpha, conn.attn_norm.data(),
                x_mix.data(), chunk_len, cfg.dim, cfg.rms_eps
            );
            if (blk.mixer == MixerKind::GdpP3) {
                const uint32_t g_slot = static_cast<uint32_t>(blk.mixer_slot);
                GdpLayerState* st_ptr = &slot.gdp.layers[g_slot];
                GdpLazyCommitToken ltok;
                gdp_sublayer_forward(
                    compute_stream_,
                    opts_.enable_lazy_gdp_commit ? &aux_stream_ : nullptr,
                    cfg, weights_->gdp_layers[g_slot], &st_ptr, nullptr, g_slot,
                    x_mix.data(), u_mix.data(), local_gdp_ws, chunk_len,
                    /*single_slot_contiguous=*/true, nullptr, nullptr,
                    opts_.enable_lazy_gdp_commit ? &ltok : nullptr, e8p, cops
                );
                if (opts_.enable_lazy_gdp_commit && ltok.pending) {
                    compute_stream_.wait_event(ltok.done_event);
                }
            } else {
                const uint32_t d_slot = static_cast<uint32_t>(blk.mixer_slot);
                std::vector<DsaKvCache*> cache_ptrs(chunk_len, &slot.dsa.layers[d_slot]);
                dsa_sublayer_forward(
                    compute_stream_, cfg, weights_->dsa_layers[d_slot],
                    cache_ptrs.data(), nullptr, d_slot,
                    x_mix.data(), u_mix.data(), local_dsa_ws, chunk_len,
                    /*single_slot_contiguous=*/true, nullptr, nullptr, nullptr, e8p, cops
                );
            }
            wide_write(
                compute_stream_, streams_cur.data(), u_mix.data(),
                conn.attn_conn.w, conn.attn_conn.gamma,
                streams_mid.data(), chunk_len, cfg.dim
            );
        } else {
            std::copy(streams_cur.begin(), streams_cur.end(), streams_mid.begin());
        }

        if (blk.ffn == FfnKind::DenseRelu2) {
            const uint32_t f_slot = static_cast<uint32_t>(blk.ffn_slot);
            wide_read_rmsnorm(
                compute_stream_, streams_mid.data(),
                conn.ffn_conn.alpha, conn.ffn_norm.data(),
                x_ffn.data(), chunk_len, cfg.dim, cfg.rms_eps
            );
            dense_clamped_relu2_ffn(
                compute_stream_, cfg, weights_->dense_layers[f_slot],
                x_ffn.data(), u_ffn.data(), local_moe_ws, chunk_len, nullptr, e8p, cops
            );
            wide_write(
                compute_stream_, streams_mid.data(), u_ffn.data(),
                conn.ffn_conn.w, conn.ffn_conn.gamma,
                streams_cur.data(), chunk_len, cfg.dim
            );
        } else if (blk.ffn == FfnKind::ShortcutMoE) {
            const uint32_t m_slot = static_cast<uint32_t>(blk.ffn_slot);
            const MoeLayerParams& moe = weights_->moe_layers[m_slot];
            wide_read_rmsnorm(
                compute_stream_, streams_pre.data(),
                moe.sc_alpha.data(), moe.sc_pre_norm.data(),
                x_sc.data(), chunk_len, cfg.dim, cfg.rms_eps
            );
            wide_read_rmsnorm(
                compute_stream_, streams_mid.data(),
                conn.ffn_conn.alpha, conn.ffn_norm.data(),
                x_shared.data(), chunk_len, cfg.dim, cfg.rms_eps
            );
            shortcut_moe_forward(
                compute_stream_, cfg, moe, m_slot,
                x_sc.data(), x_shared.data(), u_ffn.data(),
                local_moe_ws, chunk_len, &join_word_, &join_epoch_,
                nullptr, e8p, cops, thook
            );
            wide_write(
                compute_stream_, streams_mid.data(), u_ffn.data(),
                conn.ffn_conn.w, conn.ffn_conn.gamma,
                streams_cur.data(), chunk_len, cfg.dim
            );
        } else {
            std::copy(streams_mid.begin(), streams_mid.end(), streams_cur.begin());
        }
    }

    wide_read_rmsnorm(
        compute_stream_, streams_cur.data(),
        weights_->final_readout.alpha, weights_->final_norm.data(),
        h_final.data(), chunk_len, cfg.dim, cfg.rms_eps
    );
    compute_stream_.synchronize();

    std::copy_n(
        streams_cur.data() + static_cast<size_t>(chunk_len - 1u) * 3u * cfg.dim,
        3u * cfg.dim,
        slot.streams_cur.data()
    );

    const float* h_last = h_final.data() + static_cast<size_t>(chunk_len - 1u) * cfg.dim;
    if (out_last_hidden != nullptr) {
        out_last_hidden->assign(h_last, h_last + cfg.dim);
    }

    if (compute_last_logits) {
        slot.last_logits.resize(cfg.vocab_size);
        for (uint32_t v = 0u; v < cfg.vocab_size; ++v) {
            slot.last_logits[v] = quantized_dot_row(weights_->output_weight, v, h_last, e8p, cops);
        }
        if (out_last_logits != nullptr) {
            *out_last_logits = slot.last_logits;
        }
    }

    slot.seq_pos += chunk_len;
    ++eager_chunks_;
    return true;
}

bool NemoChonkBatchEngine::forward_batch_window(
    const std::vector<WindowTokenTask>& tasks,
    std::vector<std::vector<float>>*    out_logits,
    std::vector<std::vector<float>>*    out_hidden,
    bool                                force_eager,
    std::string*                        err
) {
    if (!initialized_) {
        if (err) *err = "Engine not initialized";
        return false;
    }
    const uint32_t M = static_cast<uint32_t>(tasks.size());
    if (M == 0u) return true;
    if (M > kMaxBatchVerifyRows) {
        if (err) *err = "Batch window exceeds 64 rows";
        return false;
    }
    for (const auto& t : tasks) {
        if (t.slot_id >= opts_.max_running) {
            if (err) *err = "Task slot_id out of range";
            return false;
        }
        auto& sl = slots_[t.slot_id];
        ensure_slot_vmm_capacity(sl, sl.seq_pos + M);
    }

    const ModelConfig& cfg = weights_->config;
    if (!force_eager && opts_.enable_graphs && !bucket_graphs_.empty()) {
        const uint32_t bucket_w = pick_bucket_width(M);
        BucketGraphEntry* chosen = nullptr;
        for (auto& bg : bucket_graphs_) {
            if (bg.width == bucket_w) {
                chosen = &bg;
                break;
            }
        }
        if (chosen == nullptr || !chosen->exec.valid()) {
            if (err) *err = "Bucket GraphExec missing for width";
            return false;
        }
        populate_bucket_descriptors(bucket_w, tasks);
        chosen->cond_active->set(1u);
        compute_stream_.launch(chosen->exec);
        compute_stream_.synchronize();
    } else {
        if (!execute_window_eager(tasks)) {
            if (err) *err = "Eager window execution failed";
            return false;
        }
    }

    if (out_logits != nullptr) {
        out_logits->resize(M);
        for (uint32_t r = 0u; r < M; ++r) {
            if (tasks[r].want_logits) {
                const float* lp = batch_ws_.logits_out.data() + static_cast<size_t>(r) * cfg.vocab_size;
                (*out_logits)[r].assign(lp, lp + cfg.vocab_size);
            } else {
                (*out_logits)[r].clear();
            }
        }
    }
    if (out_hidden != nullptr) {
        out_hidden->resize(M);
        for (uint32_t r = 0u; r < M; ++r) {
            const float* hp = batch_ws_.h_final.data() + static_cast<size_t>(r) * cfg.dim;
            (*out_hidden)[r].assign(hp, hp + cfg.dim);
        }
    }
    return true;
}

bool NemoChonkBatchEngine::forward_tokens(
    uint32_t            slot_id,
    const int32_t*      tokens,
    uint32_t            num_tokens,
    std::vector<float>* out_last_logits,
    std::vector<float>* out_last_hidden,
    bool                force_eager,
    std::string*        err
) {
    if (!initialized_ || slot_id >= opts_.max_running) {
        if (err) *err = "Invalid engine state or slot_id";
        return false;
    }
    if (num_tokens == 0u) return true;

    auto& sl = slots_[slot_id];
    if (!force_eager && opts_.enable_graphs && num_tokens <= kMaxBatchVerifyRows) {
        std::vector<WindowTokenTask> tasks;
        tasks.reserve(num_tokens);
        for (uint32_t i = 0u; i < num_tokens; ++i) {
            tasks.push_back(WindowTokenTask{slot_id, tokens[i], (i + 1u == num_tokens)});
        }
        std::vector<std::vector<float>> logits_vec;
        std::vector<std::vector<float>> hidden_vec;
        if (!forward_batch_window(tasks, &logits_vec, &hidden_vec, force_eager, err)) return false;
        sl.seq_pos += num_tokens;
        sl.last_logits = logits_vec.back();
        if (out_last_logits) *out_last_logits = std::move(logits_vec.back());
        if (out_last_hidden) *out_last_hidden = std::move(hidden_vec.back());
        return true;
    }

    if (num_tokens <= kMaxBatchVerifyRows) {
        std::vector<WindowTokenTask> tasks;
        tasks.reserve(num_tokens);
        for (uint32_t i = 0u; i < num_tokens; ++i) {
            tasks.push_back(WindowTokenTask{slot_id, tokens[i], (i + 1u == num_tokens)});
        }
        std::vector<std::vector<float>> logits_vec;
        std::vector<std::vector<float>> hidden_vec;
        if (!forward_batch_window(tasks, &logits_vec, &hidden_vec, /*force_eager=*/true, err)) return false;
        sl.seq_pos += num_tokens;
        sl.last_logits = logits_vec.back();
        if (out_last_logits) *out_last_logits = std::move(logits_vec.back());
        if (out_last_hidden) *out_last_hidden = std::move(hidden_vec.back());
        return true;
    }

    // Long sequences execute in dedicated `chunk_size` chunks (`T >= 128` triggers Chunk-64 WY GDP)
    const uint32_t ch_sz = std::max(1u, opts_.chunk_size);
    for (uint32_t off = 0u; off < num_tokens; off += ch_sz) {
        const uint32_t len = std::min(ch_sz, num_tokens - off);
        const bool is_last = (off + len == num_tokens);
        if (!execute_long_prefill_chunk(sl, tokens + off, len, is_last, is_last ? out_last_logits : nullptr, is_last ? out_last_hidden : nullptr)) {
            if (err) *err = "Long prefill chunk failed";
            return false;
        }
    }
    return true;
}

bool NemoChonkBatchEngine::step_continuous_batch(
    BatchStepReport* out_report,
    std::string*     err
) {
    if (!initialized_) {
        if (err) *err = "Engine not initialized";
        return false;
    }
    BatchStepReport rep{};

    std::vector<uint32_t> decode_slots;
    std::vector<uint32_t> short_prompt_slots;
    std::vector<uint32_t> long_prompt_slots;

    // Canonical ascending `slot_id` scan
    for (uint32_t s = 0u; s < opts_.max_running; ++s) {
        const auto& sl = slots_[s];
        if (!sl.active || sl.finished) continue;
        if (sl.prompt_cursor < sl.prompt_tokens.size()) {
            const uint32_t rem = static_cast<uint32_t>(sl.prompt_tokens.size()) - sl.prompt_cursor;
            if (rem <= opts_.short_read_limit) {
                short_prompt_slots.push_back(s);
            } else {
                long_prompt_slots.push_back(s);
            }
        } else if (sl.ready_for_decode) {
            decode_slots.push_back(s);
        }
    }

    if (decode_slots.empty() && short_prompt_slots.empty() && long_prompt_slots.empty()) {
        if (out_report) *out_report = rep;
        return true;
    }

    // Rule 2 & Rule 3:
    // Decode preemption over deep sibling prefills + Short-prompt folding into batched window!
    if (!decode_slots.empty() || !short_prompt_slots.empty()) {
        rep.ran_batched_decode_window = true;
        rep.preempted_long_prefill = !long_prompt_slots.empty();

        std::vector<WindowTokenTask> tasks;
        struct SlotSpan {
            uint32_t slot_id;
            uint32_t last_task_row;
            uint32_t token_count;
            bool     from_short_prompt;
        };
        std::vector<SlotSpan> spans;

        for (uint32_t s = 0u; s < opts_.max_running; ++s) {
            const auto& sl = slots_[s];
            if (!sl.active || sl.finished) continue;

            if (sl.ready_for_decode && sl.prompt_cursor >= sl.prompt_tokens.size()) {
                if (tasks.size() + 1u <= kMaxBatchVerifyRows) {
                    const uint32_t row = static_cast<uint32_t>(tasks.size());
                    tasks.push_back(WindowTokenTask{s, sl.next_decode_token, true});
                    spans.push_back(SlotSpan{s, row, 1u, false});
                }
            } else if (sl.prompt_cursor < sl.prompt_tokens.size()) {
                const uint32_t rem = static_cast<uint32_t>(sl.prompt_tokens.size()) - sl.prompt_cursor;
                if (rem <= opts_.short_read_limit && (tasks.size() + rem <= kMaxBatchVerifyRows)) {
                    for (uint32_t k = 0u; k < rem; ++k) {
                        const bool is_last = (k + 1u == rem);
                        tasks.push_back(WindowTokenTask{s, sl.prompt_tokens[sl.prompt_cursor + k], is_last});
                    }
                    spans.push_back(SlotSpan{s, static_cast<uint32_t>(tasks.size() - 1u), rem, true});
                    ++rep.folded_short_prompt_slots;
                }
            }
        }

        // If every short prompt was > remaining window space and no decode slot existed, fall through to chunked prefill
        if (!tasks.empty()) {
            std::vector<std::vector<float>> logits_vec;
            if (!forward_batch_window(tasks, &logits_vec, nullptr, /*force_eager=*/false, err)) {
                return false;
            }
            rep.active_rows  = static_cast<uint32_t>(tasks.size());
            rep.bucket_width = opts_.enable_graphs ? pick_bucket_width(rep.active_rows) : rep.active_rows;

            const uint32_t V = weights_->config.vocab_size;
            for (const SlotSpan& sp : spans) {
                auto& sl = slots_[sp.slot_id];
                sl.seq_pos += sp.token_count;
                if (sp.from_short_prompt) {
                    sl.prompt_cursor += sp.token_count;
                    ++sl.prefill_chunks_run;
                } else {
                    ++sl.decode_steps_run;
                }
                sl.last_logits = std::move(logits_vec[sp.last_task_row]);
                const int32_t tok = argmax_fp32(sl.last_logits.data(), V);
                if (sl.max_new_tokens > 0u) {
                    sl.generated_tokens.push_back(tok);
                    rep.emitted_tokens.push_back(tok);
                }
                rep.stepped_slots.push_back(sp.slot_id);

                if (sl.max_new_tokens == 0u ||
                    sl.generated_tokens.size() >= sl.max_new_tokens ||
                    tok == sl.eos_token) {
                    sl.finished = true;
                    sl.ready_for_decode = false;
                } else {
                    sl.next_decode_token = tok;
                    sl.ready_for_decode  = true;
                }
            }

            if (out_report) *out_report = std::move(rep);
            return true;
        }
    }

    // Long-prompt chunked execution (`> short_read_limit`), yielding between chunks
    // so any ready decode slots preempt before the next chunk!
    if (!long_prompt_slots.empty()) {
        const uint32_t s = long_prompt_slots.front();
        auto& sl = slots_[s];
        const uint32_t rem = static_cast<uint32_t>(sl.prompt_tokens.size()) - sl.prompt_cursor;
        const uint32_t len = std::min(rem, std::max(1u, opts_.chunk_size));
        const bool is_last_chunk = (len == rem);

        std::vector<float> last_logits;
        if (!execute_long_prefill_chunk(
                sl, sl.prompt_tokens.data() + sl.prompt_cursor, len, is_last_chunk,
                is_last_chunk ? &last_logits : nullptr, nullptr
            )) {
            if (err) *err = "Long prefill chunk execution failed";
            return false;
        }
        sl.prompt_cursor += len;
        ++sl.prefill_chunks_run;

        rep.ran_long_prefill_chunk = true;
        rep.active_rows = len;
        rep.stepped_slots.push_back(s);

        if (is_last_chunk) {
            const uint32_t V = weights_->config.vocab_size;
            const int32_t tok = argmax_fp32(last_logits.data(), V);
            if (sl.max_new_tokens > 0u) {
                sl.generated_tokens.push_back(tok);
                rep.emitted_tokens.push_back(tok);
            }
            if (sl.max_new_tokens == 0u ||
                sl.generated_tokens.size() >= sl.max_new_tokens ||
                tok == sl.eos_token) {
                sl.finished = true;
                sl.ready_for_decode = false;
            } else {
                sl.next_decode_token = tok;
                sl.ready_for_decode  = true;
            }
        }
    }

    if (out_report) *out_report = std::move(rep);
    return true;
}

bool NemoChonkBatchEngine::run_until_all_finished(uint32_t max_steps, std::string* err) {
    for (uint32_t step = 0u; step < max_steps; ++step) {
        if (!has_unfinished_slots()) return true;
        if (!step_continuous_batch(nullptr, err)) return false;
    }
    if (has_unfinished_slots()) {
        if (err) *err = "Exceeded max_steps before all batch slots finished";
        return false;
    }
    return true;
}

uint64_t NemoChonkBatchEngine::graph_launch_count() const noexcept {
    uint64_t tot = 0u;
    for (const auto& b : bucket_graphs_) tot += b.exec.stats().graph_launches;
    return tot;
}

uint64_t NemoChonkBatchEngine::executed_graph_nodes() const noexcept {
    uint64_t tot = 0u;
    for (const auto& b : bucket_graphs_) tot += b.exec.stats().executed_nodes;
    return tot;
}

uint64_t NemoChonkBatchEngine::skipped_conditional_nodes() const noexcept {
    uint64_t tot = 0u;
    for (const auto& b : bucket_graphs_) tot += b.exec.stats().skipped_conditional_nodes;
    return tot;
}

// -----------------------------------------------------------------------------
// 3. Independent Pure-FP32 Sequential Naive Reference Oracle
// -----------------------------------------------------------------------------
bool NemoChonkBatchEngine::forward_naive_fp32_oracle(
    const int32_t*      tokens,
    uint32_t            num_tokens,
    std::vector<float>* out_last_logits,
    std::vector<float>* out_last_hidden,
    std::string*        err
) const {
    if (weights_ == nullptr || !weights_->validate(err)) return false;
    if (num_tokens == 0u) return true;

    const ModelConfig& cfg = weights_->config;
    const uint8_t* e8p = weights_->e8p_tables.empty() ? builtin_fallback_e8p_table().data() : weights_->e8p_tables.data();
    const uint32_t dim = cfg.dim;

    // Independent sequential state per layer
    std::vector<std::vector<float>> gdp_S(cfg.n_gdp_layers, std::vector<float>(static_cast<size_t>(cfg.gdp_heads) * cfg.gdp_dv * cfg.gdp_dk, 0.0f));
    std::vector<std::vector<float>> gdp_conv(cfg.n_gdp_layers, std::vector<float>(static_cast<size_t>(cfg.gdp_conv_channels()) * 3u, 0.0f));
    DsaSlotState dsa_oracle;
    dsa_oracle.init(cfg, opts_.kv_format, 0u);

    auto matvec_deq = [&](const QuantizedMatrix& W, const float* x) -> std::vector<float> {
        std::vector<float> out(W.rows, 0.0f);
        std::vector<float> row_f32(W.cols, 0.0f);
        for (uint32_t r = 0u; r < W.rows; ++r) {
            builtin_dequantize_matrix_row(W, r, row_f32.data(), e8p);
            float acc = 0.0f;
            for (uint32_t c = 0u; c < W.cols; ++c) acc += row_f32[c] * x[c];
            out[r] = acc;
        }
        return out;
    };

    std::vector<float> h_last(dim, 0.0f);
    std::vector<float> emb_row(dim, 0.0f);

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(
            tokens[t], 0, static_cast<int32_t>(cfg.vocab_size - 1u)
        ));
        builtin_dequantize_matrix_row(weights_->tok_embeddings, tid, emb_row.data(), e8p);

        std::vector<float> streams_cur(3u * dim, 0.0f);
        for (uint32_t s = 0u; s < 3u; ++s) {
            std::copy_n(emb_row.data(), dim, streams_cur.data() + static_cast<size_t>(s) * dim);
        }

        for (size_t blk_i = 0u; blk_i < cfg.blocks.size(); ++blk_i) {
            const MegatronBlockDesc& blk = cfg.blocks[blk_i];
            const auto& conn = weights_->block_conns[blk_i];
            const std::vector<float> streams_pre = streams_cur;
            std::vector<float> streams_mid = streams_cur;

            if (blk.mixer != MixerKind::None) {
                std::vector<float> mixed(dim, 0.0f);
                for (uint32_t i = 0u; i < dim; ++i) {
                    mixed[i] = conn.attn_conn.alpha[0] * streams_cur[i]
                             + conn.attn_conn.alpha[1] * streams_cur[dim + i]
                             + conn.attn_conn.alpha[2] * streams_cur[2u * dim + i];
                }
                std::vector<float> x_mix(dim, 0.0f);
                rmsnorm_row(mixed.data(), conn.attn_norm.data(), x_mix.data(), dim, cfg.rms_eps);
                std::vector<float> u_mix(dim, 0.0f);

                if (blk.mixer == MixerKind::GdpP3) {
                    const uint32_t gs = static_cast<uint32_t>(blk.mixer_slot);
                    const auto& gp = weights_->gdp_layers[gs];
                    std::vector<float> proj = matvec_deq(gp.w_in, x_mix.data());

                    const uint32_t conv_ch = cfg.gdp_conv_channels();
                    const uint32_t q_dim   = cfg.gdp_q_dim();
                    const uint32_t k_dim   = cfg.gdp_k_dim();
                    const uint32_t v_dim   = cfg.gdp_v_dim();
                    const uint32_t H       = cfg.gdp_heads;
                    const uint32_t Dk      = cfg.gdp_dk;
                    const uint32_t Dv      = cfg.gdp_dv;
                    const uint32_t P       = cfg.gdp_householder_p;

                    std::vector<float> q_raw(q_dim, 0.0f), k_raw(k_dim, 0.0f), v_conv(v_dim, 0.0f);
                    std::array<float, 4> w_tap{0.0f, 0.0f, 0.0f, 1.0f};
                    for (uint32_t c = 0u; c < conv_ch; ++c) {
                        if (!gp.w_conv.empty()) builtin_dequantize_matrix_row(gp.w_conv, c, w_tap.data(), e8p);
                        float* hist = gdp_conv[gs].data() + static_cast<size_t>(c) * 3u;
                        const float acc = w_tap[0] * hist[0] + w_tap[1] * hist[1] + w_tap[2] * hist[2] + w_tap[3] * proj[c];
                        hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = proj[c];
                        const float y = silu_f32(acc);
                        if (c < q_dim) q_raw[c] = y;
                        else if (c < q_dim + k_dim) k_raw[c - q_dim] = y;
                        else v_conv[c - q_dim - k_dim] = y;
                    }

                    std::vector<float> o_heads(H * Dv, 0.0f);
                    for (uint32_t h = 0u; h < H; ++h) {
                        std::vector<float> qh(Dk, 0.0f);
                        float qsq = 0.0f;
                        for (uint32_t i = 0u; i < Dk; ++i) qsq += q_raw[h * Dk + i] * q_raw[h * Dk + i];
                        const float qinv = (1.0f / std::sqrt(static_cast<float>(Dk))) / std::sqrt(qsq + 1e-6f);
                        for (uint32_t i = 0u; i < Dk; ++i) qh[i] = q_raw[h * Dk + i] * qinv;

                        const float a_raw = proj[conv_ch + H * Dv + h];
                        const float dec = std::exp(-std::exp(gp.A_log[h]) * softplus_f32(a_raw + gp.dt_bias[h]));
                        float* S = gdp_S[gs].data() + static_cast<size_t>(h) * Dv * Dk;
                        for (uint32_t idx = 0u; idx < Dv * Dk; ++idx) S[idx] *= dec;

                        for (uint32_t p = 0u; p < P; ++p) {
                            std::vector<float> kp(Dk, 0.0f);
                            const float* kr = k_raw.data() + (h * P + p) * Dk;
                            float ksq = 0.0f;
                            for (uint32_t i = 0u; i < Dk; ++i) ksq += kr[i] * kr[i];
                            const float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
                            for (uint32_t i = 0u; i < Dk; ++i) kp[i] = kr[i] * kinv;

                            const float* vp = v_conv.data() + (h * P + p) * Dv;
                            const float bp = sigmoid_f32(proj[conv_ch + H * Dv + H + h * P + p]);
                            for (uint32_t rv = 0u; rv < Dv; ++rv) {
                                float* sr = S + static_cast<size_t>(rv) * Dk;
                                float pred = 0.0f;
                                for (uint32_t c = 0u; c < Dk; ++c) pred += sr[c] * kp[c];
                                const float dlt = (vp[rv] - pred) * bp;
                                for (uint32_t c = 0u; c < Dk; ++c) sr[c] += dlt * kp[c];
                            }
                        }
                        for (uint32_t rv = 0u; rv < Dv; ++rv) {
                            const float* sr = S + static_cast<size_t>(rv) * Dk;
                            float acc = 0.0f;
                            for (uint32_t c = 0u; c < Dk; ++c) acc += sr[c] * qh[c];
                            o_heads[h * Dv + rv] = acc;
                        }
                    }

                    std::vector<float> u_gated(H * Dv, 0.0f);
                    const float* zm = proj.data() + conv_ch;
                    for (uint32_t h = 0u; h < H; ++h) {
                        std::vector<float> tmp(Dv, 0.0f);
                        float msq = 0.0f;
                        for (uint32_t i = 0u; i < Dv; ++i) {
                            tmp[i] = o_heads[h * Dv + i] * silu_f32(zm[h * Dv + i]);
                            msq += tmp[i] * tmp[i];
                        }
                        const float inv_r = 1.0f / std::sqrt(msq / static_cast<float>(Dv) + cfg.rms_eps);
                        for (uint32_t i = 0u; i < Dv; ++i) {
                            u_gated[h * Dv + i] = tmp[i] * inv_r * gp.o_norm[h * Dv + i];
                        }
                    }
                    u_mix = matvec_deq(gp.wo, u_gated.data());
                } else {
                    const uint32_t ds = static_cast<uint32_t>(blk.mixer_slot);
                    const auto& dp = weights_->dsa_layers[ds];
                    std::vector<float> q_v = matvec_deq(dp.wq, x_mix.data());
                    std::vector<float> k_v = matvec_deq(dp.wk, x_mix.data());
                    std::vector<float> v_v = matvec_deq(dp.wv, x_mix.data());
                    std::vector<float> ik_raw = matvec_deq(dp.idx_wk, x_mix.data());
                    std::vector<float> ik_v(cfg.dsa_idx_dim, 0.0f);
                    layernorm_row(
                        ik_raw.data(),
                        dp.idx_k_norm_w.empty() ? nullptr : dp.idx_k_norm_w.data(),
                        dp.idx_k_norm_b.empty() ? nullptr : dp.idx_k_norm_b.data(),
                        ik_v.data(), cfg.dsa_idx_dim, 1e-6f
                    );
                    DsaKvCache& kv = dsa_oracle.layers[ds];
                    dsa_append_kv_token(kv, k_v.data(), v_v.data(), ik_v.data());

                    // Select top-K or all keys if kv.len <= dsa_topk
                    std::vector<int32_t> sel_keys;
                    if (kv.len <= cfg.dsa_topk) {
                        sel_keys.resize(kv.len);
                        for (uint32_t s = 0u; s < kv.len; ++s) sel_keys[s] = static_cast<int32_t>(s);
                    } else {
                        std::vector<float> xn(dim, 0.0f);
                        layernorm_row(
                            x_mix.data(),
                            dp.idx_q_norm_w.empty() ? nullptr : dp.idx_q_norm_w.data(),
                            dp.idx_q_norm_b.empty() ? nullptr : dp.idx_q_norm_b.data(),
                            xn.data(), dim, 1e-6f
                        );
                        std::vector<float> q_idx = matvec_deq(dp.idx_wq_b, xn.data());
                        std::vector<float> w_idx = matvec_deq(dp.idx_w_proj, x_mix.data());
                        const float ws = 1.0f / std::sqrt(static_cast<float>(cfg.dsa_idx_heads * cfg.dsa_idx_dim));
                        for (float& wv : w_idx) wv *= ws;
                        struct Sc { float sc; uint32_t pos; };
                        std::vector<Sc> all_sc(kv.len);
                        for (uint32_t s = 0u; s < kv.len; ++s) {
                            const auto& pg = kv.pages[s / kDsaKvPageTokens];
                            const uint8_t* iks = pg.ik_fp8.data() + (s % kDsaKvPageTokens) * cfg.dsa_idx_dim;
                            float sum = 0.0f;
                            for (uint32_t h = 0u; h < cfg.dsa_idx_heads; ++h) {
                                float dt = 0.0f;
                                for (uint32_t d = 0u; d < cfg.dsa_idx_dim; ++d) {
                                    dt += q_idx[h * cfg.dsa_idx_dim + d] * fp8_e4m3_to_fp32(iks[d]);
                                }
                                sum += w_idx[h] * std::max(0.0f, dt);
                            }
                            all_sc[s] = Sc{sum, s};
                        }
                        std::partial_sort(all_sc.begin(), all_sc.begin() + cfg.dsa_topk, all_sc.end(), [](const Sc& a, const Sc& b) {
                            return (a.sc != b.sc) ? (a.sc > b.sc) : (a.pos < b.pos);
                        });
                        sel_keys.resize(cfg.dsa_topk);
                        for (uint32_t i = 0u; i < cfg.dsa_topk; ++i) sel_keys[i] = static_cast<int32_t>(all_sc[i].pos);
                        std::sort(sel_keys.begin(), sel_keys.end());
                    }

                    // Naive full softmax over selected keys via `mqa_latent512_chunk64_attend` semantics
                    DsaKvCache* c_ptr = &kv;
                    uint32_t kv_l = kv.len;
                    uint32_t tk_c = static_cast<uint32_t>(sel_keys.size());
                    std::vector<float> a_out(cfg.dsa_q_heads * cfg.dsa_head_dim, 0.0f);
                    gpu::Stream tmp_stream;
                    mqa_latent512_chunk64_attend(
                        tmp_stream, cfg, dp, q_v.data(), &c_ptr, &kv_l,
                        sel_keys.data(), &tk_c, a_out.data(), 1u
                    );
                    u_mix = matvec_deq(dp.wo, a_out.data());
                }

                for (uint32_t s = 0u; s < 3u; ++s) {
                    for (uint32_t i = 0u; i < dim; ++i) {
                        streams_mid[s * dim + i] = conn.attn_conn.gamma[s] * streams_cur[s * dim + i]
                                                 + conn.attn_conn.w[s] * u_mix[i];
                    }
                }
            }

            if (blk.ffn == FfnKind::DenseRelu2) {
                const uint32_t fs = static_cast<uint32_t>(blk.ffn_slot);
                const auto& dn = weights_->dense_layers[fs];
                std::vector<float> mixed(dim, 0.0f);
                for (uint32_t i = 0u; i < dim; ++i) {
                    mixed[i] = conn.ffn_conn.alpha[0] * streams_mid[i]
                             + conn.ffn_conn.alpha[1] * streams_mid[dim + i]
                             + conn.ffn_conn.alpha[2] * streams_mid[2u * dim + i];
                }
                std::vector<float> x_ffn(dim, 0.0f);
                rmsnorm_row(mixed.data(), conn.ffn_norm.data(), x_ffn.data(), dim, cfg.rms_eps);
                std::vector<float> h_dn = matvec_deq(dn.w1, x_ffn.data());
                for (float& hv : h_dn) hv = clamped_relu2(hv, cfg.clamp_scale);
                std::vector<float> u_ffn = matvec_deq(dn.w2, h_dn.data());
                for (uint32_t s = 0u; s < 3u; ++s) {
                    for (uint32_t i = 0u; i < dim; ++i) {
                        streams_cur[s * dim + i] = conn.ffn_conn.gamma[s] * streams_mid[s * dim + i]
                                                 + conn.ffn_conn.w[s] * u_ffn[i];
                    }
                }
            } else if (blk.ffn == FfnKind::ShortcutMoE) {
                const uint32_t ms = static_cast<uint32_t>(blk.ffn_slot);
                const auto& moe = weights_->moe_layers[ms];

                std::vector<float> mix_pre(dim, 0.0f), mix_mid(dim, 0.0f);
                for (uint32_t i = 0u; i < dim; ++i) {
                    mix_pre[i] = moe.sc_alpha[0] * streams_pre[i]
                               + moe.sc_alpha[1] * streams_pre[dim + i]
                               + moe.sc_alpha[2] * streams_pre[2u * dim + i];
                    mix_mid[i] = conn.ffn_conn.alpha[0] * streams_mid[i]
                               + conn.ffn_conn.alpha[1] * streams_mid[dim + i]
                               + conn.ffn_conn.alpha[2] * streams_mid[2u * dim + i];
                }
                std::vector<float> x_sc(dim, 0.0f), x_sh(dim, 0.0f);
                rmsnorm_row(mix_pre.data(), moe.sc_pre_norm.data(), x_sc.data(), dim, cfg.rms_eps);
                rmsnorm_row(mix_mid.data(), conn.ffn_norm.data(), x_sh.data(), dim, cfg.rms_eps);

                // Route
                std::vector<float> r_logits = matvec_deq(moe.gate, x_sc.data());
                std::vector<float> r_prob(cfg.n_experts, 0.0f);
                std::vector<uint32_t> order(cfg.n_experts);
                for (uint32_t e = 0u; e < cfg.n_experts; ++e) {
                    r_prob[e] = sigmoid_f32(r_logits[e]);
                    order[e]  = e;
                }
                const uint32_t tk = std::min(cfg.experts_top_k, cfg.n_experts);
                std::partial_sort(order.begin(), order.begin() + tk, order.end(), [&](uint32_t a, uint32_t b) {
                    const float sa = r_prob[a] + moe.router_biases[a];
                    const float sb = r_prob[b] + moe.router_biases[b];
                    return (sa != sb) ? (sa > sb) : (a < b);
                });
                float p_sum = 0.0f;
                for (uint32_t r = 0u; r < tk; ++r) p_sum += r_prob[order[r]];
                const float g_sc = cfg.routed_scale / (p_sum + 1e-20f);

                std::vector<float> z_in = matvec_deq(moe.down_proj, x_sc.data());
                std::vector<float> z_routed(cfg.latent_dim, 0.0f);
                for (uint32_t r = 0u; r < tk; ++r) {
                    const uint32_t e = order[r];
                    const float gw = r_prob[e] * g_sc;
                    std::vector<float> h_e = matvec_deq(moe.expert_w1[e], z_in.data());
                    for (float& hv : h_e) hv = clamped_relu2(hv, cfg.clamp_scale);
                    if (moe.expert_entries[e].w2_fwht128()) fwht128_blocks_inplace(h_e.data(), cfg.expert_hidden_dim);
                    std::vector<float> o_e = matvec_deq(moe.expert_w2[e], h_e.data());
                    for (uint32_t d = 0u; d < cfg.latent_dim; ++d) z_routed[d] += gw * o_e[d];
                }

                std::vector<float> z_norm(cfg.latent_dim, 0.0f);
                rmsnorm_row(z_routed.data(), nullptr, z_norm.data(), cfg.latent_dim, cfg.rms_eps);
                std::vector<float> u_routed = matvec_deq(moe.up_proj, z_norm.data());

                std::vector<float> h_sh = matvec_deq(moe.shared_w1, x_sh.data());
                for (float& hv : h_sh) hv = clamped_relu2(hv, cfg.clamp_scale);
                std::vector<float> u_shared = matvec_deq(moe.shared_w2, h_sh.data());

                for (uint32_t s = 0u; s < 3u; ++s) {
                    for (uint32_t i = 0u; i < dim; ++i) {
                        streams_cur[s * dim + i] = conn.ffn_conn.gamma[s] * streams_mid[s * dim + i]
                                                 + conn.ffn_conn.w[s] * (u_routed[i] + u_shared[i]);
                    }
                }
            } else {
                streams_cur = streams_mid;
            }
        }

        std::vector<float> final_mix(dim, 0.0f);
        for (uint32_t i = 0u; i < dim; ++i) {
            final_mix[i] = weights_->final_readout.alpha[0] * streams_cur[i]
                         + weights_->final_readout.alpha[1] * streams_cur[dim + i]
                         + weights_->final_readout.alpha[2] * streams_cur[2u * dim + i];
        }
        rmsnorm_row(final_mix.data(), weights_->final_norm.data(), h_last.data(), dim, cfg.rms_eps);
    }

    if (out_last_hidden != nullptr) *out_last_hidden = h_last;
    if (out_last_logits != nullptr) *out_last_logits = matvec_deq(weights_->output_weight, h_last.data());
    return true;
}

} // namespace strata::nemochonk
