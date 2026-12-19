// =============================================================================
// engine/tests/nemochonk/test_tier1_accelerators.cpp
//
// Standalone C++20 verification suite for Tier 1 Kernel & Long-Context
// Accelerators:
//   1. `NemoChonkPrefixCache`: 128/192-token prefix hit + suffix continuation vs
//      full 256-token prefill (BF16 < 5e-3f, `store_fp32_exact` == 0.0f),
//      message/tool turn boundary checkpoints, rolling FNV-1a/XXH64 non-collision,
//      CoW isolation across 2 forked slots, and LRU eviction under tight byte cap.
//   2. `BucketedShortcutMoE`: across M=1, 8, 16, 32 rows and all 6 mixed codecs
//      (`MXFP4`, `S2_E8P`, `S3_K`, `S4_K`, `S6_K`, `S8_K`) + `JoinWord` CPU miss
//      split + concurrent `SharedExpert`, matches unbucketed per-row reference
//      `< 1e-5f` while verifying `unique_expert_loads < total_token_expert_hits`
//      for M >= 8.
//   3. `TwoStageDsaIndexer`: 16,384-token structured + random context (256 pages
//      of 64 tokens, `topk = 128` and `topk = 512`), 0 false negatives
//      (`selected_two_stage == selected_bruteforce`) with `>= 65%` pages pruned.
//   4. `BlackwellMxfp4BlockScaleGemm`: M=32, N=64, K=256 planar MXFP4
//      block-scaled prefill GEMM matches FP32 dequantized GEMM with cosine
//      similarity > 0.998 and max relative error < 2.5e-2, plus automatic
//      `2*E2M1` INT8 isomorphism fallback for M < 16 and pre-Blackwell arches.
// =============================================================================

#include "strata/nemochonk/nemochonk_prefix_cache.hpp"
#include "strata/nemochonk/nemochonk_tier1_accel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

// -----------------------------------------------------------------------------
// Helpers for Self-Contained 256-Token Prefix Cache Prefill / Continuation
// -----------------------------------------------------------------------------
struct MiniPrefixModel {
    ModelConfig                         cfg{};
    std::vector<std::vector<float>>     tok_emb;       // [vocab, dim]
    std::vector<WideResidualCoeffs>     gdp_attn_conn; // [n_gdp_layers]
    std::vector<std::vector<float>>     gdp_attn_norm; // [n_gdp_layers][dim]
    std::vector<GdpLayerParams>         gdp_params;
    std::vector<WideResidualCoeffs>     dsa_attn_conn; // [n_dsa_layers]
    std::vector<std::vector<float>>     dsa_attn_norm; // [n_dsa_layers][dim]
    std::vector<DsaLayerParams>         dsa_params;
    WideResidualCoeffs                  final_conn{};
    std::vector<float>                  final_norm;    // [dim]
    std::vector<std::vector<float>>     out_head;      // [out_dim, dim]
};

MiniPrefixModel make_mini_prefix_model(uint64_t seed) {
    MiniPrefixModel m{};
    m.cfg.dim               = 32u;
    m.cfg.vocab_size        = 256u;
    m.cfg.n_gdp_layers      = 2u;
    m.cfg.gdp_heads         = 2u;
    m.cfg.gdp_dk            = 16u;
    m.cfg.gdp_dv            = 8u;
    m.cfg.gdp_householder_p = 3u;
    m.cfg.gdp_conv_kernel   = 4u;
    m.cfg.n_dsa_layers      = 2u;
    m.cfg.dsa_q_heads       = 4u;
    m.cfg.dsa_kv_heads      = 1u;
    m.cfg.dsa_head_dim      = 16u;
    m.cfg.dsa_kv_latent_dim = 32u;
    m.cfg.dsa_idx_heads     = 2u;
    m.cfg.dsa_idx_dim       = 16u;
    m.cfg.dsa_topk          = 64u;
    m.cfg.rms_eps           = 1e-5f;

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.12f);
    auto gen_f32 = [&](uint32_t r, uint32_t c, float sc) {
        std::vector<float> v(static_cast<size_t>(r) * c);
        for (float& x : v) x = nd(rng) * sc;
        return QuantizedMatrix::from_f32(r, c, v.data());
    };

    const float inv_sq = 1.0f / std::sqrt(static_cast<float>(m.cfg.dim));
    m.tok_emb.resize(m.cfg.vocab_size, std::vector<float>(m.cfg.dim, 0.0f));
    for (auto& row : m.tok_emb) {
        for (float& x : row) x = nd(rng) * 1.5f;
    }

    const float rl[3]   = {-0.3f, 0.4f, -0.6f};
    const float wl[3]   = {-1.1f, -0.4f, 0.2f};
    const float retl[3] = {2.0f, 1.3f, 0.7f};

    m.gdp_attn_conn.resize(m.cfg.n_gdp_layers, WideResidualCoeffs::from_logits(rl, wl, retl, 0.1f));
    m.gdp_attn_norm.resize(m.cfg.n_gdp_layers, std::vector<float>(m.cfg.dim, 1.0f));
    m.gdp_params.resize(m.cfg.n_gdp_layers);
    for (uint32_t g = 0u; g < m.cfg.n_gdp_layers; ++g) {
        auto& gp = m.gdp_params[g];
        gp.w_in = gen_f32(m.cfg.gdp_fused_in_dim(), m.cfg.dim, inv_sq);
        gp.w_conv = gen_f32(m.cfg.gdp_conv_channels(), 4u, 0.5f);
        gp.A_log.assign(m.cfg.gdp_heads, -0.8f);
        gp.dt_bias.assign(m.cfg.gdp_heads, 0.1f);
        gp.o_norm.assign(m.cfg.gdp_gate_dim(), 1.0f);
        gp.wo = gen_f32(m.cfg.dim, m.cfg.gdp_gate_dim(), 0.25f);
    }

    m.dsa_attn_conn.resize(m.cfg.n_dsa_layers, WideResidualCoeffs::from_logits(wl, rl, retl, 0.1f));
    m.dsa_attn_norm.resize(m.cfg.n_dsa_layers, std::vector<float>(m.cfg.dim, 1.0f));
    m.dsa_params.resize(m.cfg.n_dsa_layers);
    for (uint32_t d = 0u; d < m.cfg.n_dsa_layers; ++d) {
        auto& dp = m.dsa_params[d];
        dp.wq = gen_f32(m.cfg.dsa_q_heads * m.cfg.dsa_head_dim, m.cfg.dim, inv_sq);
        dp.wk = gen_f32(m.cfg.dsa_head_dim, m.cfg.dim, inv_sq);
        dp.wv = gen_f32(m.cfg.dsa_head_dim, m.cfg.dim, inv_sq);
        dp.wo = gen_f32(m.cfg.dim, m.cfg.dsa_q_heads * m.cfg.dsa_head_dim, 0.2f);
        dp.idx_wk = gen_f32(m.cfg.dsa_idx_dim, m.cfg.dim, inv_sq);
        dp.idx_k_norm_w.assign(m.cfg.dsa_idx_dim, 1.0f);
        dp.idx_k_norm_b.assign(m.cfg.dsa_idx_dim, 0.0f);
        dp.attn_sinks.assign(m.cfg.dsa_q_heads, -1.5f);
    }

    m.final_conn = WideResidualCoeffs::from_logits(rl, wl, retl, 0.1f);
    m.final_norm.assign(m.cfg.dim, 1.0f);
    m.out_head.resize(32u, std::vector<float>(m.cfg.dim, 0.0f));
    for (auto& r : m.out_head) {
        for (float& x : r) x = nd(rng) * inv_sq * 2.0f;
    }
    return m;
}

inline void mini_append_kv(
    DsaKvCache&  cache,
    const float* k_f32,
    const float* v_f32,
    const float* ik_f32
) {
    const uint32_t hd = cache.head_dim;
    const uint32_t id = cache.idx_dim;
    const uint32_t p_idx = cache.len / kDsaKvPageTokens;
    const uint32_t t_idx = cache.len % kDsaKvPageTokens;
    if (p_idx >= cache.pages.size()) {
        cache.pages.emplace_back();
        DsaKvPage& pg = cache.pages.back();
        pg.ik_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * id, 0u);
        pg.ik_env_min.assign(id, 0u);
        pg.ik_env_max.assign(id, 0u);
        if (cache.format == KvCacheFormat::FP8_E4M3) {
            pg.k_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * hd, 0u);
            pg.v_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * hd, 0u);
        } else {
            pg.k_bf16.assign(static_cast<size_t>(kDsaKvPageTokens) * hd, 0u);
            pg.v_bf16.assign(static_cast<size_t>(kDsaKvPageTokens) * hd, 0u);
        }
    }
    DsaKvPage& pg = cache.pages[p_idx];
    pg.used_tokens = std::max(pg.used_tokens, t_idx + 1u);
    uint8_t* ik_dst = pg.ik_fp8.data() + static_cast<size_t>(t_idx) * id;
    for (uint32_t d = 0u; d < id; ++d) {
        const uint8_t qik = fp32_to_fp8_e4m3(ik_f32[d]);
        ik_dst[d] = qik;
        if (t_idx == 0u) {
            pg.ik_env_min[d] = qik;
            pg.ik_env_max[d] = qik;
        } else {
            const float vc = fp8_e4m3_to_fp32(qik);
            if (vc < fp8_e4m3_to_fp32(pg.ik_env_min[d])) pg.ik_env_min[d] = qik;
            if (vc > fp8_e4m3_to_fp32(pg.ik_env_max[d])) pg.ik_env_max[d] = qik;
        }
    }
    if (cache.format == KvCacheFormat::FP8_E4M3) {
        uint8_t* kd = pg.k_fp8.data() + static_cast<size_t>(t_idx) * hd;
        uint8_t* vd = pg.v_fp8.data() + static_cast<size_t>(t_idx) * hd;
        for (uint32_t d = 0u; d < hd; ++d) {
            kd[d] = fp32_to_fp8_e4m3(k_f32[d]);
            vd[d] = fp32_to_fp8_e4m3(v_f32[d]);
        }
    } else {
        uint16_t* kd = pg.k_bf16.data() + static_cast<size_t>(t_idx) * hd;
        uint16_t* vd = pg.v_bf16.data() + static_cast<size_t>(t_idx) * hd;
        for (uint32_t d = 0u; d < hd; ++d) {
            kd[d] = fp32_to_bf16(k_f32[d]);
            vd[d] = fp32_to_bf16(v_f32[d]);
        }
    }
    ++cache.len;
}

std::vector<float> step_mini_token(
    const MiniPrefixModel& m,
    BatchSlotState&        slot,
    int32_t                token_id
) {
    const ModelConfig& cfg = m.cfg;
    const uint32_t dim = cfg.dim;
    const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(token_id, 0, static_cast<int32_t>(cfg.vocab_size - 1u)));

    slot.streams_cur.resize(static_cast<size_t>(3u) * dim);
    for (uint32_t s = 0u; s < 3u; ++s) {
        std::copy_n(m.tok_emb[tid].data(), dim, slot.streams_cur.data() + static_cast<size_t>(s) * dim);
    }

    auto matvec = [](const QuantizedMatrix& W, const float* x) {
        std::vector<float> y(W.rows, 0.0f);
        for (uint32_t r = 0u; r < W.rows; ++r) {
            y[r] = quantized_dot_row(W, r, x);
        }
        return y;
    };

    // GDP layers
    for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
        const auto& conn = m.gdp_attn_conn[g];
        const auto& gp   = m.gdp_params[g];
        auto& st         = slot.gdp.layers[g];

        std::vector<float> mixed(dim, 0.0f);
        for (uint32_t i = 0u; i < dim; ++i) {
            mixed[i] = conn.alpha[0] * slot.streams_cur[i]
                     + conn.alpha[1] * slot.streams_cur[dim + i]
                     + conn.alpha[2] * slot.streams_cur[2u * dim + i];
        }
        std::vector<float> x_mix(dim, 0.0f);
        rmsnorm_row(mixed.data(), m.gdp_attn_norm[g].data(), x_mix.data(), dim, cfg.rms_eps);

        std::vector<float> proj = matvec(gp.w_in, x_mix.data());
        const uint32_t conv_ch = cfg.gdp_conv_channels();
        const uint32_t q_dim   = cfg.gdp_q_dim();
        const uint32_t k_dim   = cfg.gdp_k_dim();
        const uint32_t v_dim   = cfg.gdp_v_dim();
        const uint32_t H       = cfg.gdp_heads;
        const uint32_t Dk      = cfg.gdp_dk;
        const uint32_t Dv      = cfg.gdp_dv;
        const uint32_t P       = cfg.gdp_householder_p;

        std::vector<float> q_raw(q_dim, 0.0f), k_raw(k_dim, 0.0f), v_conv(v_dim, 0.0f);
        std::array<float, 4> w_tap{};
        for (uint32_t c = 0u; c < conv_ch; ++c) {
            builtin_dequantize_matrix_row(gp.w_conv, c, w_tap.data());
            float* hist = st.conv_state.data() + static_cast<size_t>(c) * 3u;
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
            const float dec   = std::exp(-std::exp(gp.A_log[h]) * softplus_f32(a_raw + gp.dt_bias[h]));
            float* S = st.s_state.data() + static_cast<size_t>(h) * Dv * Dk;
            for (uint32_t i = 0u; i < Dv * Dk; ++i) S[i] *= dec;

            for (uint32_t p = 0u; p < P; ++p) {
                std::vector<float> kp(Dk, 0.0f);
                const float* kr = k_raw.data() + (h * P + p) * Dk;
                float ksq = 0.0f;
                for (uint32_t i = 0u; i < Dk; ++i) ksq += kr[i] * kr[i];
                const float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
                for (uint32_t i = 0u; i < Dk; ++i) kp[i] = kr[i] * kinv;

                const float* vp = v_conv.data() + (h * P + p) * Dv;
                const float  bp = sigmoid_f32(proj[conv_ch + H * Dv + H + h * P + p]);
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
        const std::vector<float> u_mix = matvec(gp.wo, u_gated.data());
        for (uint32_t s = 0u; s < 3u; ++s) {
            for (uint32_t i = 0u; i < dim; ++i) {
                slot.streams_cur[s * dim + i] = conn.gamma[s] * slot.streams_cur[s * dim + i] + conn.w[s] * u_mix[i];
            }
        }
    }

    // DSA layers
    for (uint32_t d = 0u; d < cfg.n_dsa_layers; ++d) {
        const auto& conn = m.dsa_attn_conn[d];
        const auto& dp   = m.dsa_params[d];
        DsaKvCache& kv   = slot.dsa.layers[d];

        std::vector<float> mixed(dim, 0.0f);
        for (uint32_t i = 0u; i < dim; ++i) {
            mixed[i] = conn.alpha[0] * slot.streams_cur[i]
                     + conn.alpha[1] * slot.streams_cur[dim + i]
                     + conn.alpha[2] * slot.streams_cur[2u * dim + i];
        }
        std::vector<float> x_mix(dim, 0.0f);
        rmsnorm_row(mixed.data(), m.dsa_attn_norm[d].data(), x_mix.data(), dim, cfg.rms_eps);

        const std::vector<float> q_v    = matvec(dp.wq, x_mix.data());
        const std::vector<float> k_v    = matvec(dp.wk, x_mix.data());
        const std::vector<float> v_v    = matvec(dp.wv, x_mix.data());
        const std::vector<float> ik_raw = matvec(dp.idx_wk, x_mix.data());
        std::vector<float> ik_v(cfg.dsa_idx_dim, 0.0f);
        layernorm_row(ik_raw.data(), dp.idx_k_norm_w.data(), dp.idx_k_norm_b.data(), ik_v.data(), cfg.dsa_idx_dim, 1e-6f);
        mini_append_kv(kv, k_v.data(), v_v.data(), ik_v.data());

        // Sparse-MQA attention over cached KV
        const uint32_t hd    = cfg.dsa_head_dim;
        const float    scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> a_out(cfg.dsa_q_heads * hd, 0.0f);
        std::vector<float> k_pos(hd, 0.0f), v_pos(hd, 0.0f);

        for (uint32_t qh = 0u; qh < cfg.dsa_q_heads; ++qh) {
            const float* qp = q_v.data() + qh * hd;
            std::vector<float> sc(kv.len, 0.0f);
            float mx = dp.attn_sinks[qh];
            for (uint32_t pos = 0u; pos < kv.len; ++pos) {
                const DsaKvPage& pg = kv.pages[pos / kDsaKvPageTokens];
                const uint32_t ti = pos % kDsaKvPageTokens;
                float dot = 0.0f;
                for (uint32_t j = 0u; j < hd; ++j) {
                    const float kj = (kv.format == KvCacheFormat::FP8_E4M3)
                        ? fp8_e4m3_to_fp32(pg.k_fp8[ti * hd + j])
                        : bf16_to_fp32(pg.k_bf16[ti * hd + j]);
                    dot += qp[j] * kj;
                }
                sc[pos] = dot * scale;
                mx = std::max(mx, sc[pos]);
            }
            float denom = std::exp(dp.attn_sinks[qh] - mx);
            std::vector<float> acc(hd, 0.0f);
            for (uint32_t pos = 0u; pos < kv.len; ++pos) {
                const float w = std::exp(sc[pos] - mx);
                denom += w;
                const DsaKvPage& pg = kv.pages[pos / kDsaKvPageTokens];
                const uint32_t ti = pos % kDsaKvPageTokens;
                for (uint32_t j = 0u; j < hd; ++j) {
                    const float vj = (kv.format == KvCacheFormat::FP8_E4M3)
                        ? fp8_e4m3_to_fp32(pg.v_fp8[ti * hd + j])
                        : bf16_to_fp32(pg.v_bf16[ti * hd + j]);
                    acc[j] += w * vj;
                }
            }
            const float inv_d = 1.0f / denom;
            for (uint32_t j = 0u; j < hd; ++j) {
                a_out[qh * hd + j] = acc[j] * inv_d;
            }
        }
        const std::vector<float> u_mix = matvec(dp.wo, a_out.data());
        for (uint32_t s = 0u; s < 3u; ++s) {
            for (uint32_t i = 0u; i < dim; ++i) {
                slot.streams_cur[s * dim + i] = conn.gamma[s] * slot.streams_cur[s * dim + i] + conn.w[s] * u_mix[i];
            }
        }
    }

    ++slot.seq_pos;

    std::vector<float> final_mix(dim, 0.0f), h_last(dim, 0.0f);
    for (uint32_t i = 0u; i < dim; ++i) {
        final_mix[i] = m.final_conn.alpha[0] * slot.streams_cur[i]
                     + m.final_conn.alpha[1] * slot.streams_cur[dim + i]
                     + m.final_conn.alpha[2] * slot.streams_cur[2u * dim + i];
    }
    rmsnorm_row(final_mix.data(), m.final_norm.data(), h_last.data(), dim, cfg.rms_eps);

    std::vector<float> logits(m.out_head.size(), 0.0f);
    for (size_t v = 0u; v < m.out_head.size(); ++v) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) acc += m.out_head[v][i] * h_last[i];
        logits[v] = acc;
    }
    return logits;
}

// -----------------------------------------------------------------------------
// Test 1: `NemoChonkPrefixCache`
// -----------------------------------------------------------------------------
void test_prefix_cache() {
    const MiniPrefixModel model = make_mini_prefix_model(20261218ull);

    std::vector<int32_t> tokens256(256u);
    for (uint32_t i = 0u; i < 256u; ++i) {
        tokens256[i] = static_cast<int32_t>((i * 19u + 7u) % model.cfg.vocab_size);
    }

    PrefixCacheOptions opts_bf16{};
    opts_bf16.max_ram_bytes    = 64ull * 1024ull * 1024ull;
    opts_bf16.page_tokens      = 64u;
    opts_bf16.store_fp32_exact = false;

    PrefixCacheOptions opts_f32 = opts_bf16;
    opts_f32.store_fp32_exact = true;

    NemoChonkPrefixCache cache_bf16(model.cfg, opts_bf16);
    NemoChonkPrefixCache cache_f32(model.cfg, opts_f32);

    // 1) Full 256-token reference prefill, checkpointing at 100 (message turn), 128, and 192
    BatchSlotState ref_slot{};
    ref_slot.slot_id = 0u;
    ref_slot.gdp.init(model.cfg);
    ref_slot.dsa.init(model.cfg, KvCacheFormat::FP8_E4M3);
    ref_slot.streams_cur.assign(static_cast<size_t>(3u) * model.cfg.dim, 0.0f);

    std::vector<float> ref_out_256;
    DsaKvPage ref_page6_at_100;
    for (uint32_t t = 0u; t < 256u; ++t) {
        ref_out_256 = step_mini_token(model, ref_slot, tokens256[t]);
        const uint32_t len_now = t + 1u;
        if (len_now == 100u) {
            ref_page6_at_100 = ref_slot.dsa.layers[0].pages[6];
            CHECK(cache_bf16.insert_from_slot(tokens256.data(), len_now, ref_slot, PrefixBoundaryKind::MessageTurn));
            CHECK(cache_f32.insert_from_slot(tokens256.data(), len_now, ref_slot, PrefixBoundaryKind::MessageTurn));
        } else if (len_now == 128u || len_now == 192u) {
            CHECK(cache_bf16.insert_from_slot(tokens256.data(), len_now, ref_slot, PrefixBoundaryKind::Page64));
            CHECK(cache_f32.insert_from_slot(tokens256.data(), len_now, ref_slot, PrefixBoundaryKind::Page64));
        }
    }
    CHECK(cache_bf16.stats().cow_shared_page_reuse > 0u);

    // 2) Verify 128-token prefix hit + 128-token suffix continuation (BF16 < 5e-3f & FP32 exact 0.0)
    auto verify_prefix_hit_and_continuation = [&](uint32_t target_hit_len) {
        const PrefixLookupResult hit_bf16 = cache_bf16.lookup_longest_prefix(
            tokens256.data(), 256u, /*max_match_tokens=*/target_hit_len
        );
        CHECK(hit_bf16.hit && hit_bf16.matched_tokens == target_hit_len);

        const PrefixLookupResult hit_f32 = cache_f32.lookup_longest_prefix(
            tokens256.data(), 256u, /*max_match_tokens=*/target_hit_len
        );
        CHECK(hit_f32.hit && hit_f32.matched_tokens == target_hit_len);

        BatchSlotState slot_bf16{}, slot_f32{};
        slot_bf16.slot_id = 3u;
        slot_f32.slot_id  = 4u;
        CHECK(cache_bf16.restore_to_slot(hit_bf16, slot_bf16));
        CHECK(cache_f32.restore_to_slot(hit_f32, slot_f32));
        CHECK(slot_bf16.seq_pos == target_hit_len);
        CHECK(slot_f32.seq_pos == target_hit_len);

        std::vector<float> out_bf16, out_f32;
        for (uint32_t t = target_hit_len; t < 256u; ++t) {
            out_bf16 = step_mini_token(model, slot_bf16, tokens256[t]);
            out_f32  = step_mini_token(model, slot_f32, tokens256[t]);
        }

        float max_bf16_err = 0.0f;
        float max_f32_err  = 0.0f;
        for (size_t i = 0u; i < ref_out_256.size(); ++i) {
            max_bf16_err = std::max(max_bf16_err, std::fabs(out_bf16[i] - ref_out_256[i]));
            max_f32_err  = std::max(max_f32_err, std::fabs(out_f32[i] - ref_out_256[i]));
        }
        for (uint32_t g = 0u; g < model.cfg.n_gdp_layers; ++g) {
            for (size_t i = 0u; i < ref_slot.gdp.layers[g].s_state.size(); ++i) {
                max_bf16_err = std::max(max_bf16_err, std::fabs(slot_bf16.gdp.layers[g].s_state[i] - ref_slot.gdp.layers[g].s_state[i]));
                max_f32_err  = std::max(max_f32_err, std::fabs(slot_f32.gdp.layers[g].s_state[i] - ref_slot.gdp.layers[g].s_state[i]));
            }
            for (size_t i = 0u; i < ref_slot.gdp.layers[g].conv_state.size(); ++i) {
                max_bf16_err = std::max(max_bf16_err, std::fabs(slot_bf16.gdp.layers[g].conv_state[i] - ref_slot.gdp.layers[g].conv_state[i]));
                max_f32_err  = std::max(max_f32_err, std::fabs(slot_f32.gdp.layers[g].conv_state[i] - ref_slot.gdp.layers[g].conv_state[i]));
            }
        }
        for (uint32_t d = 0u; d < model.cfg.n_dsa_layers; ++d) {
            CHECK(slot_bf16.dsa.layers[d].len == 256u);
            CHECK(slot_f32.dsa.layers[d].len == 256u);
            for (size_t p = 0u; p < ref_slot.dsa.layers[d].pages.size(); ++p) {
                CHECK(slot_f32.dsa.layers[d].pages[p].k_fp8 == ref_slot.dsa.layers[d].pages[p].k_fp8);
                CHECK(slot_f32.dsa.layers[d].pages[p].v_fp8 == ref_slot.dsa.layers[d].pages[p].v_fp8);
            }
        }
        CHECK(max_bf16_err < 5e-3f);
        CHECK(max_f32_err == 0.0f);
    };

    verify_prefix_hit_and_continuation(128u);
    verify_prefix_hit_and_continuation(192u);

    // 3) Explicit message-turn boundary hit at 100 tokens + divergent suffix non-collision
    std::vector<int32_t> div_tokens = tokens256;
    div_tokens[100] ^= 0x55;
    const PrefixLookupResult turn_hit = cache_bf16.lookup_longest_prefix(div_tokens.data(), 256u);
    CHECK(turn_hit.hit && turn_hit.matched_tokens == 100u);
    CHECK(turn_hit.boundary_kind == PrefixBoundaryKind::MessageTurn);

    std::vector<int32_t> diff_prefix_same_suffix = tokens256;
    diff_prefix_same_suffix[3] ^= 0x33;
    const PrefixLookupResult miss_diff = cache_bf16.lookup_longest_prefix(diff_prefix_same_suffix.data(), 256u);
    CHECK(!miss_diff.hit && miss_diff.matched_tokens == 0u);

    const PrefixChainHash h_a = advance_prefix_chain_hash(init_prefix_chain_hash(), tokens256.data(), 128u);
    const PrefixChainHash h_b = advance_prefix_chain_hash(init_prefix_chain_hash(), diff_prefix_same_suffix.data(), 128u);
    CHECK(h_a != h_b);

    // 4) CoW Isolation across 2 Forked Slots (`slot 0` and `slot 1`) sharing unaligned 100-token prefix
    const PrefixLookupResult cow_hit = cache_f32.lookup_longest_prefix(tokens256.data(), 100u);
    CHECK(cow_hit.hit && cow_hit.matched_tokens == 100u);

    GdpSlotState gdp0, gdp1;
    CowDsaSlotState cow0, cow1;
    std::vector<float> wide0, wide1;
    uint32_t seq0 = 0u, seq1 = 0u;
    CHECK(cache_f32.restore_cow_state(cow_hit, gdp0, cow0, &wide0, &seq0));
    cow1 = cow0.fork();
    gdp1 = gdp0;
    wide1 = wide0;
    seq1 = seq0;
    CHECK(seq0 == 100u && seq1 == 100u);

    // Pages 0..6 are shared zero-copy across cache, cow0, and cow1 (`use_count >= 3`)
    CHECK(cow0.layers[0].page_ptr(0) == cow1.layers[0].page_ptr(0));
    CHECK(cow0.layers[0].page_ptr(6) == cow1.layers[0].page_ptr(6));
    CHECK(cow0.layers[0].page_use_count(0) >= 3L);

    std::vector<float> k0(model.cfg.dsa_head_dim, 1.25f), v0(model.cfg.dsa_head_dim, -0.75f), ik0(model.cfg.dsa_idx_dim, 0.5f);
    std::vector<float> k1(model.cfg.dsa_head_dim, -2.5f), v1(model.cfg.dsa_head_dim, 2.0f), ik1(model.cfg.dsa_idx_dim, -0.5f);
    for (uint32_t step = 0u; step < 24u; ++step) {
        cow0.append_token(0u, k0.data(), v0.data(), ik0.data());
        cow1.append_token(0u, k1.data(), v1.data(), ik1.data());
    }
    CHECK(cow0.layers[0].len == 124u && cow1.layers[0].len == 124u);
    // Full prefix pages 0..5 stay CoW-shared, while mutated partial page 6+ isolated per slot!
    CHECK(cow0.layers[0].page_ptr(0) == cow1.layers[0].page_ptr(0));
    CHECK(cow0.layers[0].page_ptr(5) == cow1.layers[0].page_ptr(5));
    CHECK(cow0.layers[0].page_ptr(6) != cow1.layers[0].page_ptr(6));
    CHECK(cow0.layers[0].page_ptr(6)->k_fp8 != cow1.layers[0].page_ptr(6)->k_fp8);

    // Cached snapshot in `cache_f32` must remain completely uncorrupted!
    DsaSlotState check_cached_dsa;
    GdpSlotState check_cached_gdp;
    CHECK(cache_f32.restore_state(cow_hit, check_cached_gdp, check_cached_dsa));
    CHECK(check_cached_dsa.layers[0].len == 100u);
    CHECK(check_cached_dsa.layers[0].pages[6].k_fp8 == ref_page6_at_100.k_fp8);

    // 5) LRU Eviction under tight RAM byte cap (fits 2 snapshots, evicts LRU on 3rd)
    const uint64_t one_snap_b = NemoChonkPrefixCache::estimate_snapshot_bytes(
        model.cfg, KvCacheFormat::FP8_E4M3, 128u, false, true
    );
    PrefixCacheOptions tight_opts{};
    tight_opts.max_ram_bytes = one_snap_b * 2ull + 1024ull;
    tight_opts.page_tokens   = 64u;
    NemoChonkPrefixCache lru_cache(model.cfg, tight_opts);

    std::vector<int32_t> pA(128u), pB(128u), pC(128u);
    for (uint32_t i = 0u; i < 128u; ++i) {
        pA[i] = static_cast<int32_t>(10 + i);
        pB[i] = static_cast<int32_t>(2000 + i);
        pC[i] = static_cast<int32_t>(4000 + i);
    }
    GdpSlotState g_dummy;
    g_dummy.init(model.cfg);
    DsaSlotState d_dummy;
    d_dummy.init(model.cfg, KvCacheFormat::FP8_E4M3);
    for (uint32_t i = 0u; i < 128u; ++i) {
        for (uint32_t dl = 0u; dl < model.cfg.n_dsa_layers; ++dl) {
            mini_append_kv(d_dummy.layers[dl], k0.data(), v0.data(), ik0.data());
        }
    }
    std::vector<float> wide_dummy(3u * model.cfg.dim, 0.25f);

    CHECK(lru_cache.insert_prefix(pA.data(), 128u, g_dummy, d_dummy, wide_dummy.data()));
    CHECK(lru_cache.insert_prefix(pB.data(), 128u, g_dummy, d_dummy, wide_dummy.data()));
    CHECK(lru_cache.stats().num_snapshots == 2u);
    // Touch pA so pB becomes LRU
    CHECK(lru_cache.lookup_longest_prefix(pA.data(), 128u).hit);
    // Insert pC -> must evict pB, keeping pA and pC
    CHECK(lru_cache.insert_prefix(pC.data(), 128u, g_dummy, d_dummy, wide_dummy.data()));
    CHECK(lru_cache.stats().evictions >= 1u);
    CHECK(lru_cache.stats().current_ram_bytes <= tight_opts.max_ram_bytes);
    CHECK(!lru_cache.lookup_longest_prefix(pB.data(), 128u).hit);
    CHECK(lru_cache.lookup_longest_prefix(pA.data(), 128u).hit);
    CHECK(lru_cache.lookup_longest_prefix(pC.data(), 128u).hit);

    std::printf("  [PASS] NemoChonkPrefixCache (128/192 hit, BF16<5e-3f & FP32==0, CoW fork isolation, LRU eviction)\n");
}

// -----------------------------------------------------------------------------
// Test 2: `BucketedShortcutMoE`
// -----------------------------------------------------------------------------
void test_bucketed_shortcut_moe() {
    uint8_t e8p_tab[256][8]{};
    fill_canonical_e8p_table(e8p_tab);

    ModelConfig cfg{};
    cfg.dim               = 128u;
    cfg.latent_dim        = 128u;
    cfg.n_experts         = 12u; // 6 mixed codecs x 2 (11 GPU-resident + 1 CPU JoinWord miss!)
    cfg.experts_top_k     = 4u;
    cfg.expert_hidden_dim = 256u;
    cfg.shared_hidden_dim = 256u;
    cfg.clamp_scale       = 16.0f;
    cfg.routed_scale      = 3.16f;
    cfg.rms_eps           = 1e-5f;

    std::mt19937 rng(98765u);
    std::normal_distribution<float> nd(0.0f, 0.18f);

    auto make_encoded = [&](uint32_t rows, uint32_t cols, uint8_t code, bool fwht) {
        std::vector<float> buf(static_cast<size_t>(rows) * cols);
        for (float& x : buf) x = nd(rng);
        std::vector<uint8_t> enc(encoded_matrix_bytes(rows, cols, code));
        CHECK(encode_matrix(buf.data(), rows, cols, code, enc.data(), e8p_tab));
        QuantizedMatrix qm;
        qm.rows    = rows;
        qm.cols    = cols;
        qm.code_id = code;
        qm.fwht128 = fwht;
        qm.storage = std::move(enc);
        return qm;
    };

    MoeLayerParams params{};
    params.gate      = make_encoded(cfg.n_experts, cfg.dim, CODEC_BF16, false);
    params.router_biases.assign(cfg.n_experts, 0.0f);
    for (uint32_t e = 0u; e < cfg.n_experts; ++e) {
        params.router_biases[e] = 0.03f * static_cast<float>(cfg.n_experts - e);
    }
    params.down_proj = make_encoded(cfg.latent_dim, cfg.dim, CODEC_MXFP4, false);
    params.up_proj   = make_encoded(cfg.dim, cfg.latent_dim, CODEC_S8_K, false);
    params.shared_w1 = make_encoded(cfg.shared_hidden_dim, cfg.dim, CODEC_S4_K, false);
    params.shared_w2 = make_encoded(cfg.dim, cfg.shared_hidden_dim, CODEC_MXFP4, false);

    // Mixed across all 6 required codecs!
    const uint8_t kCodecs[6] = {
        CODEC_MXFP4, CODEC_S2_E8P, CODEC_S3_K, CODEC_S4_K, CODEC_S6_K, CODEC_S8_K
    };
    params.expert_entries.resize(cfg.n_experts);
    params.expert_w1.resize(cfg.n_experts);
    params.expert_w2.resize(cfg.n_experts);

    // Expert 11 is held back on host to verify CPU JoinWord miss split alongside GPU experts
    constexpr uint32_t kHostMissExpert = 11u;
    std::vector<uint8_t> host_miss_slab;
    StrataExpertEntryV11 host_miss_entry{};

    for (uint32_t e = 0u; e < cfg.n_experts; ++e) {
        const uint8_t c1 = kCodecs[e % 6u];
        const uint8_t c2 = kCodecs[(e + 1u) % 6u];
        const bool w2_fwht = (e % 2u == 0u);
        StrataExpertEntryV11 ent{};
        ent.expert_id  = static_cast<uint16_t>(e);
        ent.w1_code_id = c1;
        ent.w2_code_id = c2;
        ent.flags      = w2_fwht ? 0x02u : 0x00u;
        params.expert_entries[e] = ent;

        if (e == kHostMissExpert) {
            auto w1m = make_encoded(cfg.expert_hidden_dim, cfg.latent_dim, c1, false);
            auto w2m = make_encoded(cfg.latent_dim, cfg.expert_hidden_dim, c2, w2_fwht);
            const uint32_t w2_off = static_cast<uint32_t>(align_up_u64(w1m.storage.size(), kTensorAlignBytes));
            host_miss_slab.assign(w2_off + w2m.storage.size(), 0u);
            std::memcpy(host_miss_slab.data(), w1m.storage.data(), w1m.storage.size());
            std::memcpy(host_miss_slab.data() + w2_off, w2m.storage.data(), w2m.storage.size());
            ent.w2_offset     = w2_off;
            ent.body_bytes    = static_cast<uint32_t>(host_miss_slab.size());
            host_miss_entry   = ent;
        } else {
            params.expert_w1[e] = make_encoded(cfg.expert_hidden_dim, cfg.latent_dim, c1, false);
            params.expert_w2[e] = make_encoded(cfg.latent_dim, cfg.expert_hidden_dim, c2, w2_fwht);
        }
    }

    struct HostMissCtx {
        const uint8_t*       slab;
        StrataExpertEntryV11 entry;
        const uint8_t (*e8p)[8];
        float                clamp_scale;
        uint32_t             calls = 0u;
    };
    HostMissCtx miss_ctx{host_miss_slab.data(), host_miss_entry, e8p_tab, cfg.clamp_scale, 0u};

    TierDispatchHook tier_hook{};
    tier_hook.ctx = &miss_ctx;
    tier_hook.dispatch_host_experts_fn = [](
        void* ctx, uint32_t, uint32_t num_tasks,
        const int32_t* tok_idx, const int32_t*, const float* route_w,
        const float* z_in, float* host_partial_out,
        uint32_t latent_dim, uint32_t exp_hid, JoinWord* jw, uint64_t target_epoch
    ) {
        auto* hc = static_cast<HostMissCtx*>(ctx);
        ++hc->calls;
        QuantizedMatrix w1 = QuantizedMatrix::from_external(exp_hid, latent_dim, hc->entry.w1_code_id, hc->slab, hc->entry.w1_fwht128());
        QuantizedMatrix w2 = QuantizedMatrix::from_external(latent_dim, exp_hid, hc->entry.w2_code_id, hc->slab + hc->entry.w2_offset, hc->entry.w2_fwht128());
        std::vector<float> hid(exp_hid, 0.0f);
        for (uint32_t i = 0u; i < num_tasks; ++i) {
            const uint32_t m = static_cast<uint32_t>(tok_idx[i]);
            const float* zm  = z_in + static_cast<size_t>(m) * latent_dim;
            for (uint32_t h = 0u; h < exp_hid; ++h) {
                hid[h] = clamped_relu2(quantized_dot_row(w1, h, zm, &hc->e8p[0][0]), hc->clamp_scale);
            }
            if (hc->entry.w2_fwht128()) fwht128_blocks_inplace(hid.data(), exp_hid);
            for (uint32_t d = 0u; d < latent_dim; ++d) {
                const float y = quantized_dot_row(w2, d, hid.data(), &hc->e8p[0][0]);
                host_partial_out[static_cast<size_t>(m) * latent_dim + d] += route_w[i] * y;
            }
        }
        jw->complete_one(target_epoch);
    };

    gpu::Stream compute_stream;
    gpu::Stream aux_stream;
    BucketedMoeWorkspace ws;
    JoinWord join_word{};
    uint64_t epoch = 0ull;

    for (uint32_t M : {1u, 8u, 16u, 32u}) {
        std::vector<float> x_sc(static_cast<size_t>(M) * cfg.dim);
        std::vector<float> x_sh(static_cast<size_t>(M) * cfg.dim);
        for (float& v : x_sc) v = nd(rng) * 2.0f;
        for (float& v : x_sh) v = nd(rng) * 2.0f;

        for (bool use_q8 : {true, false}) {
            BucketedMoeOptions opts{};
            opts.tile_m                      = 32u;
            opts.tile_h                      = 256u;
            opts.use_q8_1_bridge             = use_q8;
            opts.use_zero_block_skip         = true;
            opts.compute_shared_concurrently = true;

            std::vector<float> out_bucketed(static_cast<size_t>(M) * cfg.dim, 0.0f);
            std::vector<float> out_ref(static_cast<size_t>(M) * cfg.dim, 0.0f);

            const BucketedMoeTelemetry t_buck = BucketedShortcutMoE::forward(
                compute_stream, &aux_stream, cfg, params, 0u,
                x_sc.data(), x_sh.data(), out_bucketed.data(), ws, M,
                opts, &join_word, &epoch, nullptr, &e8p_tab[0][0], nullptr, &tier_hook
            );
            compute_stream.synchronize();

            const BucketedMoeTelemetry t_ref = BucketedShortcutMoE::forward_unbucketed_reference(
                cfg, params, 0u, x_sc.data(), x_sh.data(),
                ws.topk_ids.data(), ws.topk_weights.data(), out_ref.data(), M,
                opts, nullptr, &e8p_tab[0][0], nullptr, &tier_hook
            );

            float max_diff = 0.0f;
            for (size_t i = 0u; i < out_bucketed.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(out_bucketed[i] - out_ref[i]));
            }
            CHECK(max_diff < 1e-5f);
            CHECK(t_buck.total_token_expert_hits == M * cfg.experts_top_k);
            if (M >= 8u) {
                CHECK(t_buck.unique_expert_loads < t_buck.total_token_expert_hits);
                CHECK(t_ref.unique_expert_loads == t_ref.total_token_expert_hits);
            }
        }
    }
    CHECK(miss_ctx.calls > 0u);

    std::printf("  [PASS] BucketedShortcutMoE (M=1,8,16,32, 6 mixed codecs, Q8_1 bridge < 1e-5f, JoinWord miss, unique_loads < hits)\n");
}

// -----------------------------------------------------------------------------
// Test 3: `TwoStageDsaIndexer`
// -----------------------------------------------------------------------------
void test_two_stage_dsa_indexer() {
    constexpr uint32_t kTotalTokens = 16384u;
    constexpr uint32_t kPageTokens  = 64u;
    constexpr uint32_t kNumPages    = kTotalTokens / kPageTokens; // 256
    constexpr uint32_t kIdxHeads    = 4u;
    constexpr uint32_t kIdxDim      = 128u;

    TwoStageDsaConfig dcfg{};
    dcfg.idx_heads         = kIdxHeads;
    dcfg.idx_dim           = kIdxDim;
    dcfg.page_tokens       = kPageTokens;
    dcfg.seed_margin_pages = 2u;
    dcfg.quantize_ik_fp8   = false;

    TwoStageDsaIndexer indexer(dcfg);
    indexer.reserve_tokens(kTotalTokens);

    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Structured + random query `iq [4, 128]`
    std::vector<float> iq(static_cast<size_t>(kIdxHeads) * kIdxDim, 0.0f);
    for (float& x : iq) x = nd(rng) * 0.25f;

    // Normalize combined query direction across all heads for structured topic alignment
    std::vector<float> topic_dir(kIdxDim, 0.0f);
    for (uint32_t h = 0u; h < kIdxHeads; ++h) {
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            topic_dir[d] += iq[static_cast<size_t>(h) * kIdxDim + d];
        }
    }

    // Build 256 pages of structured + random keys:
    //   - ~24 "signal" pages aligned positively with `topic_dir`
    //   - ~232 background pages with orthogonal / anti-aligned cluster centroids + random noise
    //   - Intentional exact duplicate tokens in page 5 to test deterministic tie-breaking!
    std::vector<float> ik_tok(kIdxDim, 0.0f);
    for (uint32_t p = 0u; p < kNumPages; ++p) {
        std::vector<float> page_centroid(kIdxDim, 0.0f);
        const bool is_signal = (p < 12u) || (p >= 120u && p < 132u);
        if (is_signal) {
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                page_centroid[d] = 0.65f * topic_dir[d] + 0.04f * nd(rng);
            }
        } else {
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                page_centroid[d] = -0.35f * topic_dir[d] + 0.10f * nd(rng);
            }
        }

        for (uint32_t t = 0u; t < kPageTokens; ++t) {
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                ik_tok[d] = page_centroid[d] + 0.08f * nd(rng);
            }
            if (p == 5u && t < 4u) {
                // Force exact tie scores across positions 320..323
                std::fill(ik_tok.begin(), ik_tok.end(), 0.35f);
            }
            indexer.append_token(ik_tok.data());
        }
    }
    CHECK(indexer.len() == kTotalTokens);
    CHECK(indexer.num_pages() == kNumPages);

    gpu::Stream stream;
    for (uint32_t topk : {128u, 512u}) {
        const TwoStageDsaResult two_stage = indexer.select_topk_two_stage(stream, iq.data(), topk);
        stream.synchronize();
        const TwoStageDsaResult brute = indexer.select_topk_bruteforce(iq.data(), topk);

        CHECK(two_stage.indices_by_rank.size() == topk);
        CHECK(two_stage.indices_by_rank == brute.indices_by_rank);
        CHECK(two_stage.indices_sorted_asc == brute.indices_sorted_asc);
        CHECK(two_stage.telemetry.pages_total == kNumPages);
        CHECK(two_stage.telemetry.pruned_pct >= 65.0);

        std::printf(
            "  [INFO] TwoStageDsaIndexer topk=%u: pruned %u/%u pages (%.2f%%), 0 false negatives\n",
            topk, two_stage.telemetry.pages_pruned, two_stage.telemetry.pages_total, two_stage.telemetry.pruned_pct
        );
    }

    // Also test partial tail page + FP8 quantized indexer mode
    dcfg.quantize_ik_fp8 = true;
    TwoStageDsaIndexer fp8_idx(dcfg);
    for (uint32_t pos = 0u; pos < 1050u; ++pos) {
        for (uint32_t d = 0u; d < kIdxDim; ++d) ik_tok[d] = nd(rng) * 0.4f;
        fp8_idx.append_token(ik_tok.data());
    }
    const auto r_ts = fp8_idx.select_topk_two_stage(stream, iq.data(), 128u);
    stream.synchronize();
    const auto r_bf = fp8_idx.select_topk_bruteforce(iq.data(), 128u);
    CHECK(r_ts.indices_by_rank == r_bf.indices_by_rank);
    CHECK(r_ts.indices_sorted_asc == r_bf.indices_sorted_asc);

    std::printf("  [PASS] TwoStageDsaIndexer (16384 tok, topk=128 & 512 exact 100%% parity, >=65%% pruned)\n");
}

// -----------------------------------------------------------------------------
// Test 4: `BlackwellMxfp4BlockScaleGemm`
// -----------------------------------------------------------------------------
void test_blackwell_mxfp4_gemm() {
    constexpr uint32_t M = 32u;
    constexpr uint32_t N = 64u;
    constexpr uint32_t K = 256u;

    std::mt19937 rng(777888u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W_f32(static_cast<size_t>(N) * K);
    std::vector<float> A_f32(static_cast<size_t>(M) * K);
    for (float& x : W_f32) x = nd(rng) * 0.5f;
    for (float& x : A_f32) x = nd(rng) * 0.8f;

    std::vector<uint8_t> W_mxfp4(encoded_matrix_bytes(N, K, CODEC_MXFP4));
    CHECK(encode_matrix(W_f32.data(), N, K, CODEC_MXFP4, W_mxfp4.data(), nullptr));

    std::vector<float> C_bw(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> C_ref(static_cast<size_t>(M) * N, 0.0f);

    BlackwellMxfp4BlockScaleGemm::reference_fp32_dequant_gemm(
        W_mxfp4.data(), A_f32.data(), C_ref.data(), M, N, K
    );

    gpu::Stream stream;
    BlackwellGemmOptions bw_opts{};
    bw_opts.target_arch                = TargetArchFamily::CudaBlackwellSm100_120;
    bw_opts.m_blackwell_threshold      = 16u;
    bw_opts.enable_hopper_tma_pingpong = true;

    const BlackwellGemmTelemetry t_bw = BlackwellMxfp4BlockScaleGemm::gemm(
        stream, W_mxfp4.data(), A_f32.data(), C_bw.data(), M, N, K, bw_opts
    );
    stream.synchronize();
    CHECK(t_bw.path == GemmExecPath::BlackwellMxfp4BlockScale);

    double dot = 0.0, norm_bw = 0.0, norm_ref = 0.0;
    double max_abs_diff = 0.0, max_ref_abs = 0.0, sq_err = 0.0;
    for (size_t i = 0u; i < C_bw.size(); ++i) {
        const double a = C_bw[i];
        const double b = C_ref[i];
        dot      += a * b;
        norm_bw  += a * a;
        norm_ref += b * b;
        const double df = std::fabs(a - b);
        max_abs_diff = std::max(max_abs_diff, df);
        max_ref_abs  = std::max(max_ref_abs, std::fabs(b));
        sq_err      += df * df;
    }
    const double cos_sim     = dot / (std::sqrt(norm_bw) * std::sqrt(norm_ref) + 1e-30);
    const double max_rel_inf = max_abs_diff / (max_ref_abs + 1e-30);
    const double frob_rel    = std::sqrt(sq_err) / (std::sqrt(norm_ref) + 1e-30);

    std::printf(
        "  [INFO] Blackwell MXFP4xMXFP8 GEMM (32x64x256): cos_sim=%.6f, max_rel_inf=%.6f, frob_rel=%.6f\n",
        cos_sim, max_rel_inf, frob_rel
    );
    CHECK(cos_sim > 0.998);
    CHECK(max_rel_inf < 2.5e-2);
    CHECK(frob_rel < 3.0e-2);

    // Check automatic fallback for M < 16 and pre-Blackwell architectures
    std::vector<float> C_m8(8u * N, 0.0f);
    const auto t_m8 = BlackwellMxfp4BlockScaleGemm::gemm(
        stream, W_mxfp4.data(), A_f32.data(), C_m8.data(), 8u, N, K, bw_opts
    );
    stream.synchronize();
    CHECK(t_m8.path == GemmExecPath::Int8Isomorphism2xE2m1);

    BlackwellGemmOptions hopper_opts = bw_opts;
    hopper_opts.target_arch = TargetArchFamily::CudaHopperSm90a;
    std::vector<float> C_hop(static_cast<size_t>(M) * N, 0.0f);
    const auto t_hop = BlackwellMxfp4BlockScaleGemm::gemm(
        stream, W_mxfp4.data(), A_f32.data(), C_hop.data(), M, N, K, hopper_opts
    );
    stream.synchronize();
    CHECK(t_hop.path == GemmExecPath::HopperTmaPingPongInt8);
    CHECK(t_hop.used_tma_pingpong);

    BlackwellGemmOptions ada_opts = bw_opts;
    ada_opts.target_arch = TargetArchFamily::CudaAdaSm89;
    std::vector<float> C_ada(static_cast<size_t>(M) * N, 0.0f);
    const auto t_ada = BlackwellMxfp4BlockScaleGemm::gemm(
        stream, W_mxfp4.data(), A_f32.data(), C_ada.data(), M, N, K, ada_opts
    );
    stream.synchronize();
    CHECK(t_ada.path == GemmExecPath::Int8Isomorphism2xE2m1);

    std::printf("  [PASS] BlackwellMxfp4BlockScaleGemm (Blackwell MXFP4xMXFP8 + Hopper TMA & 2*E2M1 INT8 fallback)\n");
}

} // namespace

int main() {
    std::printf("Running Tier 1 Kernel & Long-Context Accelerator Tests...\n");
    test_prefix_cache();
    test_bucketed_shortcut_moe();
#if defined(NEMOCHONK_CUDA_REAL)
    // Real CUDA build: Stage 1/2 indexer kernels and both MXFP4 GEMM kernels must run on
    // the device with no host fallback
#define NC_EXPECT_GPU(before) do { CHECK(gpu::device_fallbacks() == 0u); CHECK(gpu::device_kernel_launches() > (before)); } while (0)
#else
#define NC_EXPECT_GPU(before) do { (void)(before); } while (0)
#endif
    uint64_t l0 = gpu::device_kernel_launches();
    test_two_stage_dsa_indexer();
    NC_EXPECT_GPU(l0);
    l0 = gpu::device_kernel_launches();
    test_blackwell_mxfp4_gemm();
    NC_EXPECT_GPU(l0);
    std::printf("[gpu] device kernel launches=%llu host fallbacks=%llu\n",
                static_cast<unsigned long long>(gpu::device_kernel_launches()),
                static_cast<unsigned long long>(gpu::device_fallbacks()));
    std::printf("PASS: test_tier1_accelerators (NemoChonkPrefixCache, BucketedShortcutMoE, TwoStageDsaIndexer, BlackwellMxfp4BlockScaleGemm)\n");
    return 0;
}
