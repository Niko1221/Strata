// ncx_sm120_v3.cu - Isolated Blackwell sm_120a Wave-3 Decode Suite for NemoChonk GGUF models:
//   - Routed experts (T=1..8, FULL VRAM): xl_sm120.cuh (direct register loads, ActQ81 / ActQ16, fused weighted sum, IQ1_S..IQ4_XS)
//   - Single-matrix trunk GEMV/GEMM (opt-in NCX_SM120_V3_TRUNK=1): iqd_sm120.cuh (M=1) + iqm_sm120.cuh (M=2,3,4,8)
//   - Fleet tuning tables: chain_settle_sm120.hpp (1,573 measured rows, strictly desktop sm_120a; GB10 & Laptop excluded)
//   - STRICTLY EXCLUDES prompt_nemochonk_sm120.cuh & prompt_router_nemochonk_sm120.cuh (deferred to v0.2.48).
// Compiled strictly for sm_120a in its own TU inside ncx_sm120 static library (isolated namespace strata::cuda::sm120_v3).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "ncx_sm120.hpp"
#include "ncx_pack.hpp"

#include "strata/cuda/sm120_v3/ncx/act_quant_sm120.cuh"
#include "strata/cuda/sm120_v3/ncx/chain_settle_sm120.hpp"
#include "strata/cuda/sm120_v3/ncx/iq1_sm120.cuh"
#include "strata/cuda/sm120_v3/ncx/iqd_sm120.cuh"
#include "strata/cuda/sm120_v3/ncx/iqm_sm120.cuh"
#include "strata/cuda/sm120_v3/ncx/xl_sm120.cuh"

#include <cuda_bf16.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace ncx_sm120_v3_tab {
#include "strata/quant/strata-quant-common.h"
}  // namespace ncx_sm120_v3_tab

namespace ncx::sm120 {
namespace {

namespace v3 = strata::cuda::sm120_v3;

constexpr uint32_t gguf_of_fmt(v3::iqd::Format f) {
    switch (f) {
        case v3::iqd::Format::kIQ1_S:   return 19u;
        case v3::iqd::Format::kIQ1_M:   return 29u;
        case v3::iqd::Format::kIQ2_XXS: return 16u;
        case v3::iqd::Format::kIQ2_XS:  return 17u;
        case v3::iqd::Format::kIQ2_S:   return 22u;
        case v3::iqd::Format::kIQ3_XXS: return 18u;
        case v3::iqd::Format::kIQ3_S:   return 21u;
        case v3::iqd::Format::kIQ4_XS:  return 23u;
    }
    return 0u;
}

bool to_v3_iq_fmt(int code, v3::iqd::Format& out) {
    switch (code) {
        case C_IQ1_S:   out = v3::iqd::Format::kIQ1_S;   return true;
        case C_IQ1_M:   out = v3::iqd::Format::kIQ1_M;   return true;
        case C_IQ2_XXS: out = v3::iqd::Format::kIQ2_XXS; return true;
        case C_IQ2_XS:  out = v3::iqd::Format::kIQ2_XS;  return true;
        case C_IQ2_S:   out = v3::iqd::Format::kIQ2_S;   return true;
        case C_IQ3_XXS: out = v3::iqd::Format::kIQ3_XXS; return true;
        case C_IQ3_S:   out = v3::iqd::Format::kIQ3_S;   return true;
        case C_IQ4_XS:  out = v3::iqd::Format::kIQ4_XS;  return true;
        default: return false;
    }
}

struct V3State {
    bool probed = false;
    bool ready = false;
    bool use_q8 = true;        // NCX_SM120_V3_Q8=1 (ActQ81 dp4a, default ON: +12-19% on RTX 5090) vs 0 (ActQ16 dp2a)
    bool exact_warps = false;  // whole-pass partitioning in xl_sm120.cuh makes ALL fleet configs 0-ULP exact across T=1..8
    v3::Card card{};

    v3::iq::Book b_iq2_xxs{}, b_iq2_xs{}, b_iq2_s{}, b_iq3_xxs{}, b_iq3_s{}, b_iq4_xs{};
    v3::iq1::Book b_iq1{};
    bool ok_iq1 = false, ok_iq4 = false;
    bool ok_iq[6]{};

    // Routed experts workspace (single launch up to T <= 16 / 160 slots; T = 17..32 runs in two <= 16 chunks)
    static constexpr int kMaxRoutedTokens = 16;
    static constexpr int kMaxRoutedSlots = kMaxRoutedTokens * 10;
    int16_t* d_lat_q16 = nullptr;      // [16 * 768] (also aliased as int8_t* when use_q8)
    v3::Q81Meta* d_lat_meta = nullptr; // [16 * 24]
    float* d_up_f32 = nullptr;         // [160 * 4096]
    int16_t* d_act_q16 = nullptr;      // [160 * 4096] (also aliased as int8_t* when use_q8)
    v3::Q81Meta* d_act_meta = nullptr; // [160 * 128]
    float* d_out_f32 = nullptr;        // [16 * 768]
    void* d_xl_work[2] = {nullptr, nullptr};
    size_t xl_work_bytes = 0;
    int work_idx = 0;

    // Single-matrix trunk GEMV/GEMM workspace (M <= 8, max K/N = 12288)
    int16_t* d_sg_q16 = nullptr;       // [8 * 12288]
    v3::Q81Meta* d_sg_meta = nullptr;  // [8 * 384]
    float* d_sg_y_f32 = nullptr;       // [8 * 12288]

    // Zero-env dispatch telemetry counters
    std::atomic<uint64_t> hits_xl_routed{0};
    std::atomic<uint64_t> hits_iqd_single{0};
    std::atomic<uint64_t> hits_iqm_batch{0};
};
static V3State g_v3;

v3::iqd::Book book_for(v3::iqd::Format f) {
    switch (f) {
        case v3::iqd::Format::kIQ1_S:
        case v3::iqd::Format::kIQ1_M:   return v3::iqd::book_of(g_v3.b_iq1);
        case v3::iqd::Format::kIQ2_XXS: return v3::iqd::book_of(g_v3.b_iq2_xxs);
        case v3::iqd::Format::kIQ2_XS:  return v3::iqd::book_of(g_v3.b_iq2_xs);
        case v3::iqd::Format::kIQ2_S:   return v3::iqd::book_of(g_v3.b_iq2_s);
        case v3::iqd::Format::kIQ3_XXS: return v3::iqd::book_of(g_v3.b_iq3_xxs);
        case v3::iqd::Format::kIQ3_S:   return v3::iqd::book_of(g_v3.b_iq3_s);
        case v3::iqd::Format::kIQ4_XS:  return v3::iqd::book_of(g_v3.b_iq4_xs);
    }
    return {};
}

// Fused BF16 (+ optional SoftSquare ReLU^2) -> ActQ16 or ActQ81 quantizer in one PDL kernel (8 lanes per 32-elem block).
template <typename Q, bool DO_ACT>
__global__ void k_bf16_to_q_v3(const __nv_bfloat16* __restrict__ src, Q* __restrict__ q,
                               v3::Q81Meta* __restrict__ meta, int blocks, float cs) {
    v3::pdl_wait_fence_trigger();
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int b = t >> 3;
    const bool live = b < blocks;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        const uint2 raw = reinterpret_cast<const uint2*>(src)[t];
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 c = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 fa = __bfloat1622float2(a);
        const float2 fc = __bfloat1622float2(c);
        v = make_float4(fa.x, fa.y, fc.x, fc.y);
        if constexpr (DO_ACT) {
            auto ss = [cs](float x) -> float {
                if (x <= 0.0f) return 0.0f;
                const float r = (cs > 0.0f) ? (cs * tanhf(x / cs)) : x;
                return r * r;
            };
            v.x = ss(v.x); v.y = ss(v.y); v.z = ss(v.z); v.w = ss(v.w);
        }
    }
    v3::Q81Meta m;
    const typename v3::act::QuantTraits<Q>::Word word = v3::act::quantize_lanes<Q>(v, m);
    if (live) {
        reinterpret_cast<typename v3::act::QuantTraits<Q>::Word*>(q)[t] = word;
        if ((t & 7) == 0) meta[b] = m;
    }
}

// Fused FP32 SoftSquare ReLU^2 -> ActQ16 or ActQ81 quantizer for routed expert W1 -> W2 handoff in one PDL kernel.
template <typename Q>
__global__ void k_softsq_f32_to_q_v3(const float* __restrict__ src, Q* __restrict__ q,
                                     v3::Q81Meta* __restrict__ meta, int blocks, float cs) {
    v3::pdl_wait_fence_trigger();
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int b = t >> 3;
    const bool live = b < blocks;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        v = reinterpret_cast<const float4*>(src)[t];
        auto ss = [cs](float x) -> float {
            if (x <= 0.0f) return 0.0f;
            const float r = (cs > 0.0f) ? (cs * tanhf(x / cs)) : x;
            return r * r;
        };
        v.x = ss(v.x); v.y = ss(v.y); v.z = ss(v.z); v.w = ss(v.w);
    }
    v3::Q81Meta m;
    const typename v3::act::QuantTraits<Q>::Word word = v3::act::quantize_lanes<Q>(v, m);
    if (live) {
        reinterpret_cast<typename v3::act::QuantTraits<Q>::Word*>(q)[t] = word;
        if ((t & 7) == 0) meta[b] = m;
    }
}

__global__ void k_f32_to_bf16_v3(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    v3::pdl_wait();
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

template <v3::iqd::Format F, class Act>
cudaError_t launch_xl_one(const v3::GroupedGemv<Act>& g, int tokens, void* work, size_t work_sz,
                          cudaStream_t st) {
    v3::xl::Config c = v3::xl::default_config<Act>(g_v3.card, F, g.N, g.K, g.experts.count, g.sum, tokens);
    // Keep rows invariant with T=1 so whole-pass xl_rows is 0-ULP bit-identical between T=1 and T=2..8!
    const v3::xl::Config c1 = v3::xl::default_config<Act>(g_v3.card, F, g.N, g.K, g.experts.count, g.sum, 1);
    const int settle_m = tokens <= 4 ? tokens : 4;
    v3::chain::settle(g_v3.card,
                      {v3::chain::Model::kNemoChonk, settle_m, g.sum ? "experts_down/xl" : "experts_up/xl",
                       gguf_of_fmt(F), g.N, g.K},
                      &c);
    c.rows = c1.rows;
    if (c.warps * 32 > v3::xl::max_threads<F>(c.rows)) {
        c.warps = v3::xl::max_threads<F>(c.rows) / 32;
        if (g.sum && (c.warps & 1)) --c.warps;
    }
    if (g_v3.exact_warps) {
        c = c1;
    }
    c.tokens = tokens;
    c.list_ready = true;
    c.work = work;
    c.work_size = work_sz;
    return v3::xl::launch_as<F>(g, book_for(F), c, st, /*pdl=*/true);
}

template <class Act>
cudaError_t dispatch_xl(v3::iqd::Format f, const v3::GroupedGemv<Act>& g, int tokens, void* work, size_t work_sz,
                        cudaStream_t st) {
    switch (f) {
        case v3::iqd::Format::kIQ1_S:   return launch_xl_one<v3::iqd::Format::kIQ1_S>(g, tokens, work, work_sz, st);
        case v3::iqd::Format::kIQ1_M:   return launch_xl_one<v3::iqd::Format::kIQ1_M>(g, tokens, work, work_sz, st);
        case v3::iqd::Format::kIQ2_XXS: return launch_xl_one<v3::iqd::Format::kIQ2_XXS>(g, tokens, work, work_sz, st);
        case v3::iqd::Format::kIQ2_XS:  return launch_xl_one<v3::iqd::Format::kIQ2_XS>(g, tokens, work, work_sz, st);
        case v3::iqd::Format::kIQ2_S:   return launch_xl_one<v3::iqd::Format::kIQ2_S>(g, tokens, work, work_sz, st);
        case v3::iqd::Format::kIQ3_XXS: return launch_xl_one<v3::iqd::Format::kIQ3_XXS>(g, tokens, work, work_sz, st);
        case v3::iqd::Format::kIQ3_S:   return launch_xl_one<v3::iqd::Format::kIQ3_S>(g, tokens, work, work_sz, st);
        case v3::iqd::Format::kIQ4_XS:  return launch_xl_one<v3::iqd::Format::kIQ4_XS>(g, tokens, work, work_sz, st);
    }
    return cudaErrorNotSupported;
}

template <v3::iqd::Format F>
cudaError_t launch_iqd_one(const uint8_t* raw, const int16_t* q16, const v3::Q81Meta* meta, int N, int K, float* y,
                           cudaStream_t st) {
    v3::GroupedGemv<v3::ActQ16> g{};
    g.experts.count = 1;
    g.dense = raw;
    g.x = {q16, meta};
    g.y = y;
    g.M = 1;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    v3::iqd::Config c = v3::iqd::default_config<v3::ActQ16>(g_v3.card, F, N, K);
    v3::chain::settle(g_v3.card, {v3::chain::Model::kNemoChonk, 1, "matrix/iqd", gguf_of_fmt(F), N, K}, &c);
    return v3::iqd::launch_as<F>(g, book_for(F), c, st, /*pdl=*/true);
}

template <v3::iqd::Format F, int M>
cudaError_t launch_iqm_one(const uint8_t* raw, const int16_t* q16, const v3::Q81Meta* meta, int N, int K, float* y,
                           cudaStream_t st) {
    v3::GroupedGemv<v3::ActQ16> g{};
    g.experts.count = 1;
    g.dense = raw;
    g.x = {q16, meta};
    g.y = y;
    g.M = M;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    v3::iqm::Config c = v3::iqm::default_config<v3::ActQ16>(g_v3.card, F, M, N, K);
    if constexpr (M <= 4) {
        v3::chain::settle(g_v3.card, {v3::chain::Model::kNemoChonk, M, "matrix/iqm", gguf_of_fmt(F), N, K}, &c);
    }
    return v3::iqm::launch_as<F, M>(g, book_for(F), c, st, /*pdl=*/true);
}

cudaError_t dispatch_single_rows(v3::iqd::Format f, int M, const uint8_t* raw, const int16_t* q16,
                                 const v3::Q81Meta* meta, int N, int K, float* y, cudaStream_t st) {
    auto run_f = [&](auto tag) -> cudaError_t {
        constexpr v3::iqd::Format F = decltype(tag)::value;
        switch (M) {
            case 1: return launch_iqd_one<F>(raw, q16, meta, N, K, y, st);
            case 2: return launch_iqm_one<F, 2>(raw, q16, meta, N, K, y, st);
            case 3: return launch_iqm_one<F, 3>(raw, q16, meta, N, K, y, st);
            case 4: return launch_iqm_one<F, 4>(raw, q16, meta, N, K, y, st);
            case 8: return launch_iqm_one<F, 8>(raw, q16, meta, N, K, y, st);
            default: return cudaErrorInvalidValue;
        }
    };
    switch (f) {
        case v3::iqd::Format::kIQ1_S:   return run_f(std::integral_constant<v3::iqd::Format, v3::iqd::Format::kIQ1_S>{});
        case v3::iqd::Format::kIQ1_M:   return run_f(std::integral_constant<v3::iqd::Format, v3::iqd::Format::kIQ1_M>{});
        case v3::iqd::Format::kIQ2_XXS: return run_f(std::integral_constant<v3::iqd::Format, v3::iqd::Format::kIQ2_XXS>{});
        case v3::iqd::Format::kIQ2_XS:  return run_f(std::integral_constant<v3::iqd::Format, v3::iqd::Format::kIQ2_XS>{});
        case v3::iqd::Format::kIQ2_S:   return run_f(std::integral_constant<v3::iqd::Format, v3::iqd::Format::kIQ2_S>{});
        case v3::iqd::Format::kIQ3_XXS: return run_f(std::integral_constant<v3::iqd::Format, v3::iqd::Format::kIQ3_XXS>{});
        case v3::iqd::Format::kIQ3_S:   return run_f(std::integral_constant<v3::iqd::Format, v3::iqd::Format::kIQ3_S>{});
        case v3::iqd::Format::kIQ4_XS:  return run_f(std::integral_constant<v3::iqd::Format, v3::iqd::Format::kIQ4_XS>{});
    }
    return cudaErrorNotSupported;
}

template <typename Q, class Act>
bool run_routed_typed(v3::iqd::Format f1, v3::iqd::Format f2,
                      const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w2_ptrs,
                      const int32_t* d_ids, const float* d_wts, const void* d_latent_bf16,
                      int T, float clamp_scale, void* d_zroute_bf16, cudaStream_t st) {
    Q* const d_lat_q = reinterpret_cast<Q*>(g_v3.d_lat_q16);
    Q* const d_act_q = reinterpret_cast<Q*>(g_v3.d_act_q16);

    const int slots = 10 * T;
    const int lat_blocks = T * (768 / 32);
    const int lat_grid = (lat_blocks * 8 + 127) / 128;
    if (v3::launch(k_bf16_to_q_v3<Q, false>, dim3(static_cast<unsigned>(lat_grid)), dim3(128u), 0, st, true,
                   reinterpret_cast<const __nv_bfloat16*>(d_latent_bf16), d_lat_q, g_v3.d_lat_meta,
                   lat_blocks, 0.0f) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    v3::GroupedGemv<Act> g1{};
    g1.experts = {d_w1_ptrs, d_ids, slots};
    g1.x = {d_lat_q, g_v3.d_lat_meta};
    g1.y = g_v3.d_up_f32;
    g1.M = 1;
    g1.N = 4096;
    g1.K = 768;
    g1.shared_x = true;
    g1.sum = false;
    if (dispatch_xl(f1, g1, T, nullptr, 0, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    const int act_blocks = slots * (4096 / 32);
    const int act_grid = (act_blocks * 8 + 255) / 256;
    if (v3::launch(k_softsq_f32_to_q_v3<Q>, dim3(static_cast<unsigned>(act_grid)), dim3(256u), 0, st, true,
                   g_v3.d_up_f32, d_act_q, g_v3.d_act_meta, act_blocks, clamp_scale) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    void* const work = g_v3.d_xl_work[g_v3.work_idx];
    g_v3.work_idx ^= 1;
    v3::GroupedGemv<Act> g2{};
    g2.experts = {d_w2_ptrs, d_ids, slots};
    g2.x = {d_act_q, g_v3.d_act_meta};
    g2.gate = d_wts;
    g2.y = g_v3.d_out_f32;
    g2.M = 1;
    g2.N = 768;
    g2.K = 4096;
    g2.shared_x = false;
    g2.sum = true;
    if (dispatch_xl(f2, g2, T, work, g_v3.xl_work_bytes, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    const int n_out = T * 768;
    if (v3::launch(k_f32_to_bf16_v3, dim3(static_cast<unsigned>((n_out + 255) / 256)), dim3(256u), 0, st, true,
                   g_v3.d_out_f32, reinterpret_cast<__nv_bfloat16*>(d_zroute_bf16), n_out) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    g_v3.hits_xl_routed.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace

bool v3_init(int device) {
    if (g_v3.probed) return g_v3.ready;
    g_v3.probed = true;
    cudaDeviceProp p{};
    // Strict discrete sm_120a guard: never activate on DGX Spark GB10 (sm_121 / integrated) or pre-Blackwell GPUs.
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess || p.major != 12 || p.minor != 0 || p.integrated != 0) {
        return false;
    }
    if (v3::query_card(&g_v3.card, device) != cudaSuccess || g_v3.card.is_gb10) {
        return false;
    }
    if (const char* q8e = std::getenv("NCX_SM120_V3_Q8")) g_v3.use_q8 = (std::atoi(q8e) != 0);
    if (const char* exe = std::getenv("NCX_SM120_V3_EXACT")) g_v3.exact_warps = (std::atoi(exe) != 0);

    std::vector<int8_t> g_iq1(2048 * 8);
    for (int c = 0; c < 2048; ++c) {
        for (int j = 0; j < 8; ++j) {
            g_iq1[c * 8 + j] = static_cast<int8_t>((ncx_sm120_v3_tab::iq1s_grid[c] >> (8 * j)) & 0xFFu);
        }
    }
    std::vector<uint8_t> m_2xxs(256 * 8), m_2xs(512 * 8), m_2s(1024 * 8), m_3xxs(256 * 4), m_3s(512 * 4);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 8; ++j)
            m_2xxs[c * 8 + j] = static_cast<uint8_t>((ncx_sm120_v3_tab::iq2xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 8; ++j)
            m_2xs[c * 8 + j] = static_cast<uint8_t>((ncx_sm120_v3_tab::iq2xs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 1024; ++c)
        for (int j = 0; j < 8; ++j)
            m_2s[c * 8 + j] = static_cast<uint8_t>((ncx_sm120_v3_tab::iq2s_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 4; ++j)
            m_3xxs[c * 4 + j] = static_cast<uint8_t>((ncx_sm120_v3_tab::iq3xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 4; ++j)
            m_3s[c * 4 + j] = static_cast<uint8_t>((ncx_sm120_v3_tab::iq3s_grid[c] >> (8 * j)) & 0xFFu);

    g_v3.ok_iq1   = (v3::iq1::register_book(g_iq1.data(), 0.125f, &g_v3.b_iq1) == cudaSuccess);
    g_v3.ok_iq[0] = (v3::iq::register_book(v3::iq::Format::kIQ2_XXS, m_2xxs.data(), 256, 8, 0.125f, &g_v3.b_iq2_xxs) == cudaSuccess);
    g_v3.ok_iq[1] = (v3::iq::register_book(v3::iq::Format::kIQ2_XS,  m_2xs.data(),  512, 8, 0.125f, &g_v3.b_iq2_xs)  == cudaSuccess);
    g_v3.ok_iq[2] = (v3::iq::register_book(v3::iq::Format::kIQ2_S,   m_2s.data(),  1024, 8, 0.125f, &g_v3.b_iq2_s)   == cudaSuccess);
    g_v3.ok_iq[3] = (v3::iq::register_book(v3::iq::Format::kIQ3_XXS, m_3xxs.data(), 256, 4, 0.25f,  &g_v3.b_iq3_xxs) == cudaSuccess);
    g_v3.ok_iq[4] = (v3::iq::register_book(v3::iq::Format::kIQ3_S,   m_3s.data(),   512, 4, 1.0f,   &g_v3.b_iq3_s)   == cudaSuccess);
    g_v3.ok_iq4   = (v3::iq::register_levels(ncx_sm120_v3_tab::kvalues_iq4nl, &g_v3.b_iq4_xs) == cudaSuccess);
    if (!g_v3.ok_iq1 || !g_v3.ok_iq[0] || !g_v3.ok_iq[1] || !g_v3.ok_iq[2] ||
        !g_v3.ok_iq[3] || !g_v3.ok_iq[4] || !g_v3.ok_iq4) {
        (void)cudaGetLastError();
        return false;
    }

    g_v3.xl_work_bytes = v3::xl::work_bytes(768, V3State::kMaxRoutedSlots, V3State::kMaxRoutedTokens);
    if (cudaMalloc(&g_v3.d_lat_q16,  static_cast<size_t>(V3State::kMaxRoutedTokens) * 768u * sizeof(int16_t)) != cudaSuccess ||
        cudaMalloc(&g_v3.d_lat_meta, static_cast<size_t>(V3State::kMaxRoutedTokens) * (768u / 32u) * sizeof(v3::Q81Meta)) != cudaSuccess ||
        cudaMalloc(&g_v3.d_up_f32,   static_cast<size_t>(V3State::kMaxRoutedSlots) * 4096u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_v3.d_act_q16,  static_cast<size_t>(V3State::kMaxRoutedSlots) * 4096u * sizeof(int16_t)) != cudaSuccess ||
        cudaMalloc(&g_v3.d_act_meta, static_cast<size_t>(V3State::kMaxRoutedSlots) * (4096u / 32u) * sizeof(v3::Q81Meta)) != cudaSuccess ||
        cudaMalloc(&g_v3.d_out_f32,  static_cast<size_t>(V3State::kMaxRoutedTokens) * 768u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_v3.d_xl_work[0], g_v3.xl_work_bytes) != cudaSuccess ||
        cudaMalloc(&g_v3.d_xl_work[1], g_v3.xl_work_bytes) != cudaSuccess ||
        cudaMalloc(&g_v3.d_sg_q16,   8u * 12288u * sizeof(int16_t)) != cudaSuccess ||
        cudaMalloc(&g_v3.d_sg_meta,  8u * (12288u / 32u) * sizeof(v3::Q81Meta)) != cudaSuccess ||
        cudaMalloc(&g_v3.d_sg_y_f32, 8u * 12288u * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        if (g_v3.d_lat_q16) { (void)cudaFree(g_v3.d_lat_q16); g_v3.d_lat_q16 = nullptr; }
        if (g_v3.d_lat_meta) { (void)cudaFree(g_v3.d_lat_meta); g_v3.d_lat_meta = nullptr; }
        if (g_v3.d_up_f32) { (void)cudaFree(g_v3.d_up_f32); g_v3.d_up_f32 = nullptr; }
        if (g_v3.d_act_q16) { (void)cudaFree(g_v3.d_act_q16); g_v3.d_act_q16 = nullptr; }
        if (g_v3.d_act_meta) { (void)cudaFree(g_v3.d_act_meta); g_v3.d_act_meta = nullptr; }
        if (g_v3.d_out_f32) { (void)cudaFree(g_v3.d_out_f32); g_v3.d_out_f32 = nullptr; }
        if (g_v3.d_xl_work[0]) { (void)cudaFree(g_v3.d_xl_work[0]); g_v3.d_xl_work[0] = nullptr; }
        if (g_v3.d_xl_work[1]) { (void)cudaFree(g_v3.d_xl_work[1]); g_v3.d_xl_work[1] = nullptr; }
        if (g_v3.d_sg_q16) { (void)cudaFree(g_v3.d_sg_q16); g_v3.d_sg_q16 = nullptr; }
        if (g_v3.d_sg_meta) { (void)cudaFree(g_v3.d_sg_meta); g_v3.d_sg_meta = nullptr; }
        if (g_v3.d_sg_y_f32) { (void)cudaFree(g_v3.d_sg_y_f32); g_v3.d_sg_y_f32 = nullptr; }
        g_v3.xl_work_bytes = 0;
        return false;
    }
    (void)cudaMemset(g_v3.d_xl_work[0], 0, g_v3.xl_work_bytes);
    (void)cudaMemset(g_v3.d_xl_work[1], 0, g_v3.xl_work_bytes);
    g_v3.ready = true;

    const v3::chain::State cs1 = v3::chain::state(g_v3.card, v3::chain::Model::kNemoChonk, 1);
    std::fprintf(stderr,
                 "[ncx-sm120-v3] Blackwell sm_120a Wave-3 Decode READY (SM=%d, VRAM=%d GB, laptop=%d, act=%s, exact_warps=%d, "
                 "xl IQ1_S..IQ4_XS, fleet_table: %s)\n",
                 g_v3.card.sm_count, g_v3.card.vram_gb, g_v3.card.is_laptop ? 1 : 0,
                 g_v3.use_q8 ? "ActQ81" : "ActQ16", g_v3.exact_warps ? 1 : 0, v3::chain::text(cs1));
    return true;
}

bool v3_supports_iq_code(int code) {
    v3::iqd::Format f{};
    return to_v3_iq_fmt(code, f);
}

bool v3_launch_routed_experts(int c1, int c2,
                              const uint8_t* const* d_w1_ptrs,
                              const uint8_t* const* d_w2_ptrs,
                              const int32_t* d_ids,
                              const float* d_wts,
                              const void* d_latent_bf16,
                              int T,
                              float clamp_scale,
                              void* d_zroute_bf16,
                              cudaStream_t st) {
    if (!g_v3.ready || T < 1 || T > 32 || !d_w1_ptrs || !d_w2_ptrs || !d_ids || !d_wts ||
        !d_latent_bf16 || !d_zroute_bf16) {
        return false;
    }
    v3::iqd::Format f1{}, f2{};
    if (!to_v3_iq_fmt(c1, f1) || !to_v3_iq_fmt(c2, f2)) return false;

    const auto* lat_bf = reinterpret_cast<const __nv_bfloat16*>(d_latent_bf16);
    auto* out_bf = reinterpret_cast<__nv_bfloat16*>(d_zroute_bf16);
    for (int t0 = 0; t0 < T; t0 += V3State::kMaxRoutedTokens) {
        const int tc = (T - t0 < V3State::kMaxRoutedTokens) ? (T - t0) : V3State::kMaxRoutedTokens;
        const bool ok = g_v3.use_q8
            ? run_routed_typed<int8_t, v3::ActQ81>(f1, f2, d_w1_ptrs, d_w2_ptrs,
                                                   d_ids + static_cast<size_t>(t0) * 10u,
                                                   d_wts + static_cast<size_t>(t0) * 10u,
                                                   lat_bf + static_cast<size_t>(t0) * 768u,
                                                   tc, clamp_scale,
                                                   out_bf + static_cast<size_t>(t0) * 768u, st)
            : run_routed_typed<int16_t, v3::ActQ16>(f1, f2, d_w1_ptrs, d_w2_ptrs,
                                                    d_ids + static_cast<size_t>(t0) * 10u,
                                                    d_wts + static_cast<size_t>(t0) * 10u,
                                                    lat_bf + static_cast<size_t>(t0) * 768u,
                                                    tc, clamp_scale,
                                                    out_bf + static_cast<size_t>(t0) * 768u, st);
        if (!ok) return false;
    }
    return true;
}

bool v3_launch_iq_single_bf16(int code, const uint8_t* raw, const void* x_bf16,
                              int M, int N, int K, bool act, float cs,
                              void* y_bf16, cudaStream_t st) {
    if (!g_v3.ready || !raw || !x_bf16 || !y_bf16) return false;
    if (M < 1 || M > 8 || K < 256 || (K & 255) != 0 || K > 12288 || N < 1 || N > 12288) return false;
    if ((reinterpret_cast<uintptr_t>(raw) & 15u) != 0u) return false;

    v3::iqd::Format f{};
    if (!to_v3_iq_fmt(code, f)) return false;

    const int blocks = M * (K / 32);
    const int grid = (blocks * 8 + 127) / 128;
    const cudaError_t eq = act
        ? v3::launch(k_bf16_to_q_v3<int16_t, true>, dim3(static_cast<unsigned>(grid)), dim3(128u), 0, st, true,
                     reinterpret_cast<const __nv_bfloat16*>(x_bf16), g_v3.d_sg_q16, g_v3.d_sg_meta, blocks, cs)
        : v3::launch(k_bf16_to_q_v3<int16_t, false>, dim3(static_cast<unsigned>(grid)), dim3(128u), 0, st, true,
                     reinterpret_cast<const __nv_bfloat16*>(x_bf16), g_v3.d_sg_q16, g_v3.d_sg_meta, blocks, 0.0f);
    if (eq != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    if (M == 1 || M == 2 || M == 3 || M == 4 || M == 8) {
        if (dispatch_single_rows(f, M, raw, g_v3.d_sg_q16, g_v3.d_sg_meta, N, K, g_v3.d_sg_y_f32, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        const int r1 = 4, r2 = M - 4;
        if (dispatch_single_rows(f, r1, raw, g_v3.d_sg_q16, g_v3.d_sg_meta, N, K, g_v3.d_sg_y_f32, st) != cudaSuccess ||
            dispatch_single_rows(f, r2, raw,
                                 g_v3.d_sg_q16 + static_cast<size_t>(r1) * K,
                                 g_v3.d_sg_meta + static_cast<size_t>(r1) * (K / 32),
                                 N, K, g_v3.d_sg_y_f32 + static_cast<size_t>(r1) * N, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }

    const int n_out = M * N;
    if (v3::launch(k_f32_to_bf16_v3, dim3(static_cast<unsigned>((n_out + 255) / 256)), dim3(256u), 0, st, true,
                   g_v3.d_sg_y_f32, reinterpret_cast<__nv_bfloat16*>(y_bf16), n_out) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    if (M == 1) g_v3.hits_iqd_single.fetch_add(1, std::memory_order_relaxed);
    else g_v3.hits_iqm_batch.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool v3_launch_iq_single_f32(int code, const uint8_t* raw, const void* x_bf16,
                             int M, int N, int K, float* y_f32, cudaStream_t st) {
    if (!g_v3.ready || !raw || !x_bf16 || !y_f32) return false;
    if (M < 1 || M > 8 || K < 256 || (K & 255) != 0 || K > 12288 || N < 1) return false;
    if ((reinterpret_cast<uintptr_t>(raw) & 15u) != 0u) return false;

    v3::iqd::Format f{};
    if (!to_v3_iq_fmt(code, f)) return false;

    const int blocks = M * (K / 32);
    const int grid = (blocks * 8 + 127) / 128;
    if (v3::launch(k_bf16_to_q_v3<int16_t, false>, dim3(static_cast<unsigned>(grid)), dim3(128u), 0, st, true,
                   reinterpret_cast<const __nv_bfloat16*>(x_bf16), g_v3.d_sg_q16, g_v3.d_sg_meta, blocks, 0.0f) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    if (M == 1 || M == 2 || M == 3 || M == 4 || M == 8) {
        if (dispatch_single_rows(f, M, raw, g_v3.d_sg_q16, g_v3.d_sg_meta, N, K, y_f32, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        const int r1 = 4, r2 = M - 4;
        if (dispatch_single_rows(f, r1, raw, g_v3.d_sg_q16, g_v3.d_sg_meta, N, K, y_f32, st) != cudaSuccess ||
            dispatch_single_rows(f, r2, raw,
                                 g_v3.d_sg_q16 + static_cast<size_t>(r1) * K,
                                 g_v3.d_sg_meta + static_cast<size_t>(r1) * (K / 32),
                                 N, K, y_f32 + static_cast<size_t>(r1) * N, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }

    if (M == 1) g_v3.hits_iqd_single.fetch_add(1, std::memory_order_relaxed);
    else g_v3.hits_iqm_batch.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void v3_print_dispatch_summary() {
    if (!g_v3.ready) return;
    const uint64_t xl = g_v3.hits_xl_routed.load(std::memory_order_relaxed);
    const uint64_t iqd = g_v3.hits_iqd_single.load(std::memory_order_relaxed);
    const uint64_t iqm = g_v3.hits_iqm_batch.load(std::memory_order_relaxed);
    std::fprintf(stderr, "[ncx-sm120-v3] DISPATCH_SUMMARY xl_routed=%llu iqd_single=%llu iqm_batch=%llu\n",
                 static_cast<unsigned long long>(xl),
                 static_cast<unsigned long long>(iqd),
                 static_cast<unsigned long long>(iqm));
}

}  // namespace ncx::sm120
