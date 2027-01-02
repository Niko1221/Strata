// ncx_sm120.cu - Blackwell sm_120a Wave-2 kernel suite for NemoChonk:
//   Task 22: table_adapters_v2.hpp tier v2 tuning tables (BW_BIG / BW_MID / BW_SMALL)
//   Task 13 + Task 19: Wave-2 IQ routed experts + lossless column-ordered W2 zero-skip
//   Task 13e: iq_single_sm120.cuh single-matrix IQ trunk GEMV/GEMM
//   Task 14b: prefill_sm120.cuh INT8 tensor-core quantized prefill GEMM
//   Task 15 (P16): expert_overlap_sm120.cuh OverlappedMoe async PCIe H2D overlap
//   Task 18 / 18c: kv_fp16_q8_sm120.cuh (planar Q8_0) + kv_fp8_sm120.cuh (opt-in FP8) + indexer_sm120.cuh (exact FP16 top-k)
//   Task 20: allreduce_sm120.cuh fused Dual-Blackwell AllReduce for ncx_peer.cu
// Compiled strictly for sm_120a by engine/src/nemochonk/CMakeLists.txt (never leaks sm_120a PTX into sm_75..sm_90).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "ncx_sm120.hpp"
#include "ncx_pack.hpp"

#include "strata/cuda/sm120/allreduce_sm120.cuh"
#include "strata/cuda/sm120/expert_overlap_sm120.cuh"
#include "strata/cuda/sm120/iq_single_sm120.cuh"
#include "strata/cuda/sm120/nemochonk_sm120.cuh"
#include "strata/cuda/sm120/prefill_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"
#include "strata/cuda/sm120/zeroskip_sm120.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace ncx_sm120_tab {
#include "strata/quant/strata-quant-common.h"
}  // namespace ncx_sm120_tab

namespace ncx::sm120 {
namespace {

namespace sm = strata::cuda::sm120;

// ---- Task 22: Tier v2 tuning table lookup ----
bool v2_tables_enabled() {
    static const bool on = !std::getenv("NCX_SM120_V2_TABLES") || std::atoi(std::getenv("NCX_SM120_V2_TABLES")) != 0;
    return on;
}

inline sm::TuningResultV2 find_tier_tuning(const sm::Card& card, const sm::TuningQueryV2& q) {
    if (!v2_tables_enabled()) return {};
    if (card.tier == sm::Tier::BW_BIG) return sm::find_bw_big_tuning_v2(q);
    if (card.tier == sm::Tier::BW_MID) return sm::find_bw_mid_tuning_v2(q);
    return sm::find_bw_small_tuning_v2(q);
}

inline const char* tier_name(sm::Tier t) {
    switch (t) {
        case sm::Tier::BW_BIG: return "BW_BIG";
        case sm::Tier::BW_MID: return "BW_MID";
        default: return "BW_SMALL";
    }
}

bool to_weight_fmt(int code, sm::WeightFormat& out) {
    switch (code) {
        case C_IQ2_XXS: out = sm::WeightFormat::IQ2_XXS; return true;
        case C_IQ2_XS:  out = sm::WeightFormat::IQ2_XS;  return true;
        case C_IQ2_S:   out = sm::WeightFormat::IQ2_S;   return true;
        case C_IQ3_XXS: out = sm::WeightFormat::IQ3_XXS; return true;
        case C_IQ3_S:   out = sm::WeightFormat::IQ3_S;   return true;
        case C_Q4_K:    out = sm::WeightFormat::Q4_K;    return true;
        default: return false;
    }
}

bool to_iq_weight_fmt(int code, sm::WeightFormat& out) {
    switch (code) {
        case C_IQ2_XXS: out = sm::WeightFormat::IQ2_XXS; return true;
        case C_IQ2_XS:  out = sm::WeightFormat::IQ2_XS;  return true;
        case C_IQ2_S:   out = sm::WeightFormat::IQ2_S;   return true;
        case C_IQ3_XXS: out = sm::WeightFormat::IQ3_XXS; return true;
        case C_IQ3_S:   out = sm::WeightFormat::IQ3_S;   return true;
        default: return false;
    }
}

bool to_quant_v2(sm::WeightFormat wf, sm::QuantV2& out) {
    switch (wf) {
        case sm::WeightFormat::IQ2_XXS: out = sm::QuantV2::IQ2_XXS; return true;
        case sm::WeightFormat::IQ2_XS:  out = sm::QuantV2::IQ2_XS;  return true;
        case sm::WeightFormat::IQ2_S:   out = sm::QuantV2::IQ2_S;   return true;
        case sm::WeightFormat::IQ3_XXS: out = sm::QuantV2::IQ3_XXS; return true;
        case sm::WeightFormat::IQ3_S:   out = sm::QuantV2::IQ3_S;   return true;
        case sm::WeightFormat::Q4_K:    out = sm::QuantV2::Q4_K;    return true;
        case sm::WeightFormat::Q8_0:    out = sm::QuantV2::Q8_0;    return true;
        default: return false;
    }
}

bool to_quant_v2_zs(sm::zeroskip::Format zf, sm::QuantV2& out) {
    switch (zf) {
        case sm::zeroskip::Format::IQ2_XXS: out = sm::QuantV2::IQ2_XXS; return true;
        case sm::zeroskip::Format::IQ2_S:   out = sm::QuantV2::IQ2_S;   return true;
        case sm::zeroskip::Format::IQ3_XXS: out = sm::QuantV2::IQ3_XXS; return true;
        case sm::zeroskip::Format::IQ3_S:   out = sm::QuantV2::IQ3_S;   return true;
        case sm::zeroskip::Format::Q4_K:    out = sm::QuantV2::Q4_K;    return true;
        case sm::zeroskip::Format::Q8_0:    out = sm::QuantV2::Q8_0;    return true;
        default: return false;
    }
}

struct State {
    bool probed = false;
    bool ready = false;
    sm::models::Device dev{};
    std::vector<uint8_t> mag_iq2xxs, mag_iq2xs, mag_iq2s, mag_iq3xxs, mag_iq3s;

    // Task 19 zeroskip
    sm::zeroskip::Levels lv_iq2xxs{}, lv_iq2s{}, lv_iq3xxs{}, lv_iq3s{};
    bool lv_ok_iq2xxs = false, lv_ok_iq2s = false, lv_ok_iq3xxs = false, lv_ok_iq3s = false;
    void* d_zs_scratch = nullptr;
    size_t zs_scratch_bytes = 0;

    // Task 13 routed workspace
    void* d_work = nullptr;         // sm::nemochonk::expert_work_bytes(8)
    float* d_lat_f32 = nullptr;     // [8, 768]
    float* d_out_f32 = nullptr;     // [8, 768]

    // Task 13e iq_single_sm120
    sm::single::Book single_books[5]{};  // indexed by WeightFormat 0..4
    bool single_book_ok[5]{};
    float* d_sg_x_f32 = nullptr;    // [8, 12288]
    int8_t* d_sg_q8 = nullptr;      // [8, 12288]
    sm::Q81Meta* d_sg_meta = nullptr; // [8, 384]
    float* d_sg_y_f32 = nullptr;    // [8, 12288]

    // Task 14b prefill_sm120
    sm::prefill::Books pf_books{};
    uint32_t* d_pf_progress = nullptr;
    size_t pf_progress_words = 0;
    float* d_pf_x_f32 = nullptr;
    int8_t* d_pf_q8 = nullptr;
    sm::Q81Meta* d_pf_meta = nullptr;
    float* d_pf_y_f32 = nullptr;
    size_t pf_x_cap = 0, pf_y_cap = 0;

    // Task 18 / 18c KV attention & indexer workspace
    float* d_kv_f32_a = nullptr;    // reusable [max(T*256, T*16*256)] for K / Q
    float* d_kv_f32_b = nullptr;    // reusable [max(T*256, T*16*256)] for V / Out
    size_t kv_f32_cap = 0;
    float* d_kv_ws_o = nullptr;
    float2* d_kv_ws_ml = nullptr;
    size_t kv_ws_o_floats = 0, kv_ws_ml_n = 0;
    uint32_t* d_fp8_nonfinite = nullptr;

    void* d_idx_state_mem = nullptr;
    size_t idx_state_bytes = 0;
    int idx_state_max_entries = 0;
    sm::indexer::State idx_state{};
    __half* d_idx_q_f16 = nullptr;  // [4 * 128]
    float* d_idx_w_f32 = nullptr;   // [4]
    uint32_t* d_idx_cnt = nullptr;  // [1]
};
static State g_st;

// ---- Device conversion & helper kernels ----
__global__ void k_bf16_to_f32_sm120(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __bfloat162float(src[i]);
    if (threadIdx.x == 0) {
        __threadfence();
        sm::pdl_trigger();
    }
}

__global__ void k_bf16_relu2_to_f32_sm120(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n, float cs) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float x = __bfloat162float(src[i]);
        if (x > 0.0f) {
            if (cs > 0.0f) x = cs * tanhf(x / cs);
            x = x * x;
        } else {
            x = 0.0f;
        }
        dst[i] = x;
    }
    if (threadIdx.x == 0) {
        __threadfence();
        sm::pdl_trigger();
    }
}

__global__ void k_f32_to_bf16_sm120(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    sm::pdl_wait();
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_bf16_to_f16_sm120(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}

__global__ void k_bf16_scale_to_f32_sm120(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n, float scale) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __bfloat162float(src[i]) * scale;
}

__device__ __forceinline__ float sm_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float sm_e4m3_to_f32(uint8_t code) {
    uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(static_cast<unsigned short>(code)));
    return __half2float(__ushort_as_half(static_cast<unsigned short>(pair & 0xFFFFu)));
}

// Fast cleanroom planar Q8_0 / FP8 MQA attention for sparse prefill (T > 8) reading the exact same planar buffers
// that kv_fp16_q8_sm120.cuh / kv_fp8_sm120.cuh use for decode/verify!
template <bool IS_FP8>
__global__ void __launch_bounds__(512, 2)
k_mqa_planar_prefill(const __nv_bfloat16* __restrict__ q,
                     const uint8_t* __restrict__ k_codes,
                     const uint8_t* __restrict__ v_codes,
                     const void* __restrict__ k_scales,
                     const void* __restrict__ v_scales,
                     const int32_t* __restrict__ sparse_idx,
                     int topk,
                     __nv_bfloat16* __restrict__ out,
                     int pos_start) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;  // 0..511 = 16 warps (16 Q heads) x 32 lanes (8 dims/lane = 256)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int th   = t * 16 + wid;
    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;

    __shared__ uint4 s_k[8][16];  // 8 tokens x 256 bytes = 2048 B
    __shared__ uint4 s_v[8][16];  // 8 tokens x 256 bytes = 2048 B
    __shared__ float s_ks[8][8];  // Q8: 8 block scales; FP8: [tk][0] = row scale
    __shared__ float s_vs[8][8];

    const float scale = 1.0f / 16.0f;  // 1 / sqrt(256)
    const uint4 qb = reinterpret_cast<const uint4*>(q + (int64_t)th * 256)[lane];
    const auto u2f = [](uint32_t u) -> float2 {
        return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
    };
    const float2 q01 = u2f(qb.x), q23 = u2f(qb.y), q45 = u2f(qb.z), q67 = u2f(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale, q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale, q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX, l_sum = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    const int is_v = tid >> 8;        // 0=K, 1=V
    const int ld_t = (tid >> 4) & 7;  // 0..7
    const int ld_c = tid & 15;        // 0..15 (16 uint4 = 256 bytes)
    const bool active_ld = (tid & 255) < 128;

    for (int base = 0; base < kv_len; base += 8) {
        const int cnt = min(8, kv_len - base);
        if (active_ld && ld_t < cnt) {
            const int kv_pos = sp_row ? sp_row[base + ld_t] : (base + ld_t);
            if (kv_pos >= 0) {
                const uint8_t* src = (is_v ? v_codes : k_codes) + (int64_t)kv_pos * 256;
                (is_v ? s_v : s_k)[ld_t][ld_c] = reinterpret_cast<const uint4*>(src)[ld_c];
                if constexpr (IS_FP8) {
                    if (ld_c == 0) {
                        const float sc = static_cast<const float*>(is_v ? v_scales : k_scales)[kv_pos];
                        (is_v ? s_vs : s_ks)[ld_t][0] = sc;
                    }
                } else {
                    if (ld_c < 8) {
                        const __half sc = static_cast<const __half*>(is_v ? v_scales : k_scales)[(int64_t)kv_pos * 8 + ld_c];
                        (is_v ? s_vs : s_ks)[ld_t][ld_c] = __half2float(sc);
                    }
                }
            }
        }
        __syncthreads();

        for (int tk = 0; tk < cnt; ++tk) {
            const int kv_pos = sp_row ? sp_row[base + tk] : (base + tk);
            if (kv_pos < 0) continue;
            const int blk = lane >> 2;
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(s_k[tk]) + lane * 8;
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(s_v[tk]) + lane * 8;
            float kv[8], vv[8];
            if constexpr (IS_FP8) {
                const float ksc = s_ks[tk][0];
                const float vsc = s_vs[tk][0];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kv[i] = sm_e4m3_to_f32(kb[i]) * ksc;
                    vv[i] = sm_e4m3_to_f32(vb[i]) * vsc;
                }
            } else {
                const float ksc = s_ks[tk][blk];
                const float vsc = s_vs[tk][blk];
                const int8_t* ks8 = reinterpret_cast<const int8_t*>(kb);
                const int8_t* vs8 = reinterpret_cast<const int8_t*>(vb);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kv[i] = static_cast<float>(ks8[i]) * ksc;
                    vv[i] = static_cast<float>(vs8[i]) * vsc;
                }
            }
            const float dot = q0 * kv[0] + q1 * kv[1] + q2 * kv[2] + q3 * kv[3] +
                              q4 * kv[4] + q5 * kv[5] + q6 * kv[6] + q7 * kv[7];
            const float qk = sm_warp_sum(dot);
            const float nm = fmaxf(m_max, qk);
            const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - nm);
            const float p = __expf(qk - nm);
            a0 = fmaf(a0, alpha, p * vv[0]); a1 = fmaf(a1, alpha, p * vv[1]);
            a2 = fmaf(a2, alpha, p * vv[2]); a3 = fmaf(a3, alpha, p * vv[3]);
            a4 = fmaf(a4, alpha, p * vv[4]); a5 = fmaf(a5, alpha, p * vv[5]);
            a6 = fmaf(a6, alpha, p * vv[6]); a7 = fmaf(a7, alpha, p * vv[7]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = nm;
        }
        __syncthreads();
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const auto pack2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat16 ba = __float2bfloat16_rn(a), bb = __float2bfloat16_rn(b);
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&ba)) |
               (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&bb)) << 16);
    };
    uint4 ob;
    ob.x = pack2(a0 * inv_l, a1 * inv_l);
    ob.y = pack2(a2 * inv_l, a3 * inv_l);
    ob.z = pack2(a4 * inv_l, a5 * inv_l);
    ob.w = pack2(a6 * inv_l, a7 * inv_l);
    reinterpret_cast<uint4*>(out + (int64_t)th * 256)[lane] = ob;
}

bool to_zs_fmt(int code, sm::zeroskip::Format& out, const uint8_t*& mag, const sm::zeroskip::Levels*& lv) {
    mag = nullptr;
    lv = nullptr;
    switch (code) {
        case C_IQ2_XXS:
            if (!g_st.lv_ok_iq2xxs) return false;
            out = sm::zeroskip::Format::IQ2_XXS;
            mag = g_st.mag_iq2xxs.data();
            lv = &g_st.lv_iq2xxs;
            return true;
        case C_IQ2_S:
            if (!g_st.lv_ok_iq2s) return false;
            out = sm::zeroskip::Format::IQ2_S;
            mag = g_st.mag_iq2s.data();
            lv = &g_st.lv_iq2s;
            return true;
        case C_IQ3_XXS:
            if (!g_st.lv_ok_iq3xxs) return false;
            out = sm::zeroskip::Format::IQ3_XXS;
            mag = g_st.mag_iq3xxs.data();
            lv = &g_st.lv_iq3xxs;
            return true;
        case C_IQ3_S:
            if (!g_st.lv_ok_iq3s) return false;
            out = sm::zeroskip::Format::IQ3_S;
            mag = g_st.mag_iq3s.data();
            lv = &g_st.lv_iq3s;
            return true;
        case C_Q4_K:
            out = sm::zeroskip::Format::Q4_K;
            return true;
        case C_Q8_0:
            out = sm::zeroskip::Format::Q8_0;
            return true;
        default:
            return false;
    }
}

constexpr uint32_t kNcxIqFormats =
    sm::models::formats(sm::WeightFormat::IQ2_XXS, sm::WeightFormat::IQ2_XS, sm::WeightFormat::IQ2_S,
                        sm::WeightFormat::IQ3_XXS, sm::WeightFormat::IQ3_S);

// ---- Task 22 v2-tuned plan builders for routed experts ----
sm::models::Plan make_v2_routed_w1_plan(sm::WeightFormat f1, int slots) {
    sm::models::Plan p = sm::nemochonk::moe_routed_w1.plan<sm::ActQ81>(g_st.dev, f1, 1, slots, /*sum=*/false, /*pdl=*/true);
    if (p.status != cudaSuccess) return p;
    sm::QuantV2 qv{};
    if (slots == 10 && to_quant_v2(f1, qv)) {
        const sm::TuningResultV2 hit = find_tier_tuning(
            g_st.dev.card, {"iq_sm120", qv, 1, 4096, 768, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                            /*allow_pdl=*/true, 10, "act=q81,sum=0,shared_x=1"});
        p.iq_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_iq_v2(r, p.iq_config); }, p.iq_config);
    }
    return p;
}

sm::models::Plan make_v2_routed_w2_plan(sm::WeightFormat f2, int slots, bool sum) {
    sm::models::Plan p = sm::nemochonk::moe_routed_w2.plan<sm::ActQ81>(g_st.dev, f2, 1, slots, sum, /*pdl=*/true);
    if (p.status != cudaSuccess) return p;
    sm::QuantV2 qv{};
    if (slots == 10 && to_quant_v2(f2, qv)) {
        const std::string_view var = sum ? std::string_view("act=q81,sum=1,shared_x=0")
                                         : std::string_view("act=q81,sum=0,shared_x=0");
        const sm::TuningResultV2 hit = find_tier_tuning(
            g_st.dev.card, {"iq_sm120", qv, 1, 768, 4096, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                            /*allow_pdl=*/true, 10, var});
        p.iq_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_iq_v2(r, p.iq_config); }, p.iq_config);
    }
    return p;
}

sm::zeroskip::Config make_v2_zeroskip_cfg(sm::zeroskip::Format zf, const sm::zeroskip::Levels* lv) {
    sm::zeroskip::Config zc = sm::zeroskip::default_config(g_st.dev.card, zf, 1, 768, 4096, 10, /*fp32=*/false);
    sm::QuantV2 qv{};
    if (to_quant_v2_zs(zf, qv)) {
        sm::TuningResultV2 hit = find_tier_tuning(
            g_st.dev.card, {"zeroskip_gemv_q81", qv, 1, 768, 4096, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                            /*allow_pdl=*/true, 10, "act=q81,zero_frac=0.88,sum=0"});
        if (!hit.found()) {
            hit = find_tier_tuning(
                g_st.dev.card, {"zeroskip_gemv_q81", qv, 1, 768, 4096, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                                /*allow_pdl=*/true, 10, "act=q81,zero_frac=0.85,sum=0"});
        }
        zc = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_zeroskip_v2<sm::zeroskip::Config>(r); }, zc);
    }
    if (lv) zc.levels = *lv;
    if (zc.part_log2 > 2) zc.part_log2 = 2;
    zc.scratch = g_st.d_zs_scratch;
    return zc;
}

// ---- Task 15 (P16): OverlappedMoe multi-format group manager ----
struct OverlapGroup {
    int c1 = 0, c2 = 0;
    uint32_t w2off = 0;
    sm::WeightFormat f1{}, f2{};
    std::vector<int> global_slots;  // global moe_slot -> local layer index in this group
    std::unique_ptr<sm::moe::OverlappedMoe> step;
    std::unique_ptr<sm::models::ExpertProduct<sm::nemochonk::ops::moe_routed_w1, kNcxIqFormats>> w1_prod;
    std::unique_ptr<sm::models::ExpertProduct<sm::nemochonk::ops::moe_routed_w2, kNcxIqFormats>> w2_prod;
    float* d_bias = nullptr;
};

struct OverlapLayerExec {
    int group_idx = -1;
    int local_l = -1;
    cudaGraphExec_t exec = nullptr;
    const float* cap_router = nullptr;
    const void* cap_lat = nullptr;
    void* cap_out = nullptr;
};

struct OverlapState {
    bool ready = false;
    int n_moe_layers = 0;
    std::vector<OverlapGroup> groups;
    std::vector<OverlapLayerExec> layers;
    int8_t* d_q8 = nullptr;        // [768]
    sm::Q81Meta* d_meta = nullptr; // [24]
    sm::moe::Link link{};
};
static OverlapState g_ov;

// ---- Task 20: Dual-Blackwell fused AllReduce state ----
struct PeerArState {
    bool ready = false;
    bool ch_created = false;
    sm::tp::Channel ch{};
    sm::tp::SyncConfig cfg{};
    int8_t* d_q[2] = {nullptr, nullptr};
    sm::Q81Meta* d_meta[2] = {nullptr, nullptr};
    int max_rows = 0;
};
static PeerArState g_ar;

bool ensure_kv_buffers(size_t f32_elems, size_t ws_o_floats, size_t ws_ml_n) {
    if (f32_elems > g_st.kv_f32_cap) {
        if (g_st.d_kv_f32_a) cudaFree(g_st.d_kv_f32_a);
        if (g_st.d_kv_f32_b) cudaFree(g_st.d_kv_f32_b);
        g_st.d_kv_f32_a = g_st.d_kv_f32_b = nullptr;
        g_st.kv_f32_cap = 0;
        const size_t n = std::max<size_t>(f32_elems, 8u * 16u * 256u);
        if (cudaMalloc(&g_st.d_kv_f32_a, n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&g_st.d_kv_f32_b, n * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (g_st.d_kv_f32_a) { (void)cudaFree(g_st.d_kv_f32_a); g_st.d_kv_f32_a = nullptr; }
            if (g_st.d_kv_f32_b) { (void)cudaFree(g_st.d_kv_f32_b); g_st.d_kv_f32_b = nullptr; }
            return false;
        }
        g_st.kv_f32_cap = n;
    }
    if (ws_o_floats > g_st.kv_ws_o_floats) {
        if (g_st.d_kv_ws_o) cudaFree(g_st.d_kv_ws_o);
        g_st.d_kv_ws_o = nullptr;
        g_st.kv_ws_o_floats = 0;
        if (cudaMalloc(&g_st.d_kv_ws_o, ws_o_floats * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_st.kv_ws_o_floats = ws_o_floats;
    }
    if (ws_ml_n > g_st.kv_ws_ml_n) {
        if (g_st.d_kv_ws_ml) cudaFree(g_st.d_kv_ws_ml);
        g_st.d_kv_ws_ml = nullptr;
        g_st.kv_ws_ml_n = 0;
        if (cudaMalloc(&g_st.d_kv_ws_ml, ws_ml_n * sizeof(float2)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_st.kv_ws_ml_n = ws_ml_n;
    }
    return true;
}

bool ensure_pf_buffers(size_t x_elems, size_t y_elems, size_t prog_words, cudaStream_t st) {
    if (x_elems > g_st.pf_x_cap) {
        if (g_st.d_pf_x_f32) cudaFree(g_st.d_pf_x_f32);
        if (g_st.d_pf_q8) cudaFree(g_st.d_pf_q8);
        if (g_st.d_pf_meta) cudaFree(g_st.d_pf_meta);
        g_st.d_pf_x_f32 = nullptr; g_st.d_pf_q8 = nullptr; g_st.d_pf_meta = nullptr;
        g_st.pf_x_cap = 0;
        if (cudaMalloc(&g_st.d_pf_x_f32, x_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&g_st.d_pf_q8, x_elems) != cudaSuccess ||
            cudaMalloc(&g_st.d_pf_meta, (x_elems / 32u + 16u) * sizeof(sm::Q81Meta)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (g_st.d_pf_x_f32) { (void)cudaFree(g_st.d_pf_x_f32); g_st.d_pf_x_f32 = nullptr; }
            if (g_st.d_pf_q8) { (void)cudaFree(g_st.d_pf_q8); g_st.d_pf_q8 = nullptr; }
            if (g_st.d_pf_meta) { (void)cudaFree(g_st.d_pf_meta); g_st.d_pf_meta = nullptr; }
            return false;
        }
        g_st.pf_x_cap = x_elems;
    }
    if (y_elems > g_st.pf_y_cap) {
        if (g_st.d_pf_y_f32) cudaFree(g_st.d_pf_y_f32);
        g_st.d_pf_y_f32 = nullptr;
        g_st.pf_y_cap = 0;
        if (cudaMalloc(&g_st.d_pf_y_f32, y_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_st.pf_y_cap = y_elems;
    }
    if (prog_words > g_st.pf_progress_words) {
        if (g_st.d_pf_progress) cudaFree(g_st.d_pf_progress);
        g_st.d_pf_progress = nullptr;
        g_st.pf_progress_words = 0;
        const size_t w = std::max<size_t>(prog_words, 65536u);
        if (cudaMalloc(&g_st.d_pf_progress, w * sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaMemsetAsync(g_st.d_pf_progress, 0, w * sizeof(uint32_t), st);
        g_st.pf_progress_words = w;
    }
    return true;
}

}  // namespace

bool init(int device) {
    if (g_st.probed) return g_st.ready;
    g_st.probed = true;
    cudaDeviceProp p{};
    // Strict sm_120a-only guard: ncx_sm120 is compiled strictly for 120a (no 121a/PTX), so DGX Spark GB10 (sm_121) must fall back cleanly.
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess || p.major != 12 || p.minor != 0) return false;
    if (sm::models::init_device(&g_st.dev, device) != cudaSuccess || !sm::models::has_card(g_st.dev)) return false;

    g_st.mag_iq2xxs.resize(256 * 8);
    g_st.mag_iq2xs.resize(512 * 8);
    g_st.mag_iq2s.resize(1024 * 8);
    g_st.mag_iq3xxs.resize(256 * 4);
    g_st.mag_iq3s.resize(512 * 4);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 8; ++j)
            g_st.mag_iq2xxs[c * 8 + j] = static_cast<uint8_t>((ncx_sm120_tab::iq2xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 8; ++j)
            g_st.mag_iq2xs[c * 8 + j] = static_cast<uint8_t>((ncx_sm120_tab::iq2xs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 1024; ++c)
        for (int j = 0; j < 8; ++j)
            g_st.mag_iq2s[c * 8 + j] = static_cast<uint8_t>((ncx_sm120_tab::iq2s_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 4; ++j)
            g_st.mag_iq3xxs[c * 4 + j] = static_cast<uint8_t>((ncx_sm120_tab::iq3xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 4; ++j)
            g_st.mag_iq3s[c * 4 + j] = static_cast<uint8_t>((ncx_sm120_tab::iq3s_grid[c] >> (8 * j)) & 0xFFu);

    if (sm::models::register_codebook(&g_st.dev, sm::WeightFormat::IQ2_XXS, g_st.mag_iq2xxs.data(), 256, 8, 0.125f) != cudaSuccess ||
        sm::models::register_codebook(&g_st.dev, sm::WeightFormat::IQ2_XS,  g_st.mag_iq2xs.data(),  512, 8, 0.125f) != cudaSuccess ||
        sm::models::register_codebook(&g_st.dev, sm::WeightFormat::IQ2_S,   g_st.mag_iq2s.data(),  1024, 8, 0.125f) != cudaSuccess ||
        sm::models::register_codebook(&g_st.dev, sm::WeightFormat::IQ3_XXS, g_st.mag_iq3xxs.data(), 256, 4, 0.25f)  != cudaSuccess ||
        sm::models::register_codebook(&g_st.dev, sm::WeightFormat::IQ3_S,   g_st.mag_iq3s.data(),   512, 4, 1.0f)   != cudaSuccess ||
        sm::models::register_levels(&g_st.dev, ncx_sm120_tab::kvalues_iq4nl) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    // Task 13e: register single::Book codebooks (IQ2_XXS .. IQ3_S)
    g_st.single_book_ok[0] = (sm::single::register_book(sm::iq::Format::kIQ2_XXS, g_st.mag_iq2xxs.data(), 256, 8, 0.125f, &g_st.single_books[0]) == cudaSuccess);
    g_st.single_book_ok[1] = (sm::single::register_book(sm::iq::Format::kIQ2_XS,  g_st.mag_iq2xs.data(),  512, 8, 0.125f, &g_st.single_books[1]) == cudaSuccess);
    g_st.single_book_ok[2] = (sm::single::register_book(sm::iq::Format::kIQ2_S,   g_st.mag_iq2s.data(),  1024, 8, 0.125f, &g_st.single_books[2]) == cudaSuccess);
    g_st.single_book_ok[3] = (sm::single::register_book(sm::iq::Format::kIQ3_XXS, g_st.mag_iq3xxs.data(), 256, 4, 0.25f,  &g_st.single_books[3]) == cudaSuccess);
    g_st.single_book_ok[4] = (sm::single::register_book(sm::iq::Format::kIQ3_S,   g_st.mag_iq3s.data(),   512, 4, 1.0f,   &g_st.single_books[4]) == cudaSuccess);
    (void)cudaGetLastError();

    // Task 14b: register prefill::Books codebooks (IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S)
    (void)sm::prefill::register_codebook(&g_st.pf_books, sm::WeightFormat::IQ2_XXS, g_st.mag_iq2xxs.data(), 256, 8, 0.125f);
    (void)sm::prefill::register_codebook(&g_st.pf_books, sm::WeightFormat::IQ2_S,   g_st.mag_iq2s.data(),  1024, 8, 0.125f);
    (void)sm::prefill::register_codebook(&g_st.pf_books, sm::WeightFormat::IQ3_XXS, g_st.mag_iq3xxs.data(), 256, 4, 0.25f);
    (void)sm::prefill::register_codebook(&g_st.pf_books, sm::WeightFormat::IQ3_S,   g_st.mag_iq3s.data(),   512, 4, 1.0f);
    (void)cudaGetLastError();

    // Task 19 zeroskip levels
    g_st.lv_ok_iq2xxs = sm::zeroskip::make_levels(sm::zeroskip::Format::IQ2_XXS, g_st.mag_iq2xxs.data(), g_st.mag_iq2xxs.size(), 0.125f, &g_st.lv_iq2xxs);
    g_st.lv_ok_iq2s   = sm::zeroskip::make_levels(sm::zeroskip::Format::IQ2_S,   g_st.mag_iq2s.data(),   g_st.mag_iq2s.size(),   0.125f, &g_st.lv_iq2s);
    g_st.lv_ok_iq3xxs = sm::zeroskip::make_levels(sm::zeroskip::Format::IQ3_XXS, g_st.mag_iq3xxs.data(), g_st.mag_iq3xxs.size(), 0.25f,  &g_st.lv_iq3xxs);
    g_st.lv_ok_iq3s   = sm::zeroskip::make_levels(sm::zeroskip::Format::IQ3_S,   g_st.mag_iq3s.data(),   g_st.mag_iq3s.size(),   1.0f,   &g_st.lv_iq3s);

    const size_t wb = sm::nemochonk::expert_work_bytes(8);
    sm::zeroskip::Config ztmp{};
    ztmp.part_log2 = 2;
    const size_t zsb = sm::zeroskip::scratch_bytes(ztmp, 1, 768, 80);
    if (cudaMalloc(&g_st.d_work, wb) != cudaSuccess ||
        cudaMalloc(&g_st.d_lat_f32, 8 * 768 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_st.d_out_f32, 8 * 768 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_st.d_zs_scratch, zsb) != cudaSuccess ||
        cudaMalloc(&g_st.d_sg_x_f32, 8 * 12288 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_st.d_sg_q8, 8 * 12288) != cudaSuccess ||
        cudaMalloc(&g_st.d_sg_meta, 8 * (12288 / 32) * sizeof(sm::Q81Meta)) != cudaSuccess ||
        cudaMalloc(&g_st.d_sg_y_f32, 8 * 12288 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_st.d_fp8_nonfinite, sizeof(uint32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        if (g_st.d_work) { (void)cudaFree(g_st.d_work); g_st.d_work = nullptr; }
        if (g_st.d_lat_f32) { (void)cudaFree(g_st.d_lat_f32); g_st.d_lat_f32 = nullptr; }
        if (g_st.d_out_f32) { (void)cudaFree(g_st.d_out_f32); g_st.d_out_f32 = nullptr; }
        if (g_st.d_zs_scratch) { (void)cudaFree(g_st.d_zs_scratch); g_st.d_zs_scratch = nullptr; }
        if (g_st.d_sg_x_f32) { (void)cudaFree(g_st.d_sg_x_f32); g_st.d_sg_x_f32 = nullptr; }
        if (g_st.d_sg_q8) { (void)cudaFree(g_st.d_sg_q8); g_st.d_sg_q8 = nullptr; }
        if (g_st.d_sg_meta) { (void)cudaFree(g_st.d_sg_meta); g_st.d_sg_meta = nullptr; }
        if (g_st.d_sg_y_f32) { (void)cudaFree(g_st.d_sg_y_f32); g_st.d_sg_y_f32 = nullptr; }
        if (g_st.d_fp8_nonfinite) { (void)cudaFree(g_st.d_fp8_nonfinite); g_st.d_fp8_nonfinite = nullptr; }
        return false;
    }
    (void)cudaMemset(g_st.d_zs_scratch, 0, zsb);
    (void)cudaMemset(g_st.d_fp8_nonfinite, 0, sizeof(uint32_t));
    g_st.zs_scratch_bytes = zsb;
    g_st.ready = true;

    // Probe v2 table hit count for diagnostics (Task 22 receipt)
    const sm::TuningResultV2 probe_w1 = find_tier_tuning(
        g_st.dev.card, {"iq_sm120", sm::QuantV2::IQ2_XXS, 1, 4096, 768, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                        true, 10, "act=q81,sum=0,shared_x=1"});
    const sm::TuningResultV2 probe_zs = find_tier_tuning(
        g_st.dev.card, {"zeroskip_gemv_q81", sm::QuantV2::IQ2_XXS, 1, 768, 4096, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                        true, 10, "act=q81,zero_frac=0.88,sum=0"});
    std::fprintf(stderr,
                 "[ncx-sm120] Blackwell sm_120a Wave-2 ready (tier=%s, SM=%d, VRAM=%d GB, v2_tables=%s w1_hit=%d zs_hit=%d, "
                 "zeroskip=%d/%d/%d/%d, single=%d, prefill_mask=0x%x)\n",
                 tier_name(g_st.dev.card.tier), g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                 v2_tables_enabled() ? "ON" : "off", (int)probe_w1.found(), (int)probe_zs.found(),
                 (int)g_st.lv_ok_iq2xxs, (int)g_st.lv_ok_iq2s, (int)g_st.lv_ok_iq3xxs, (int)g_st.lv_ok_iq3s,
                 (int)g_st.single_book_ok[0], (unsigned)g_st.pf_books.registered);
    return true;
}

bool supports_iq_code(int code) {
    sm::WeightFormat f{};
    return to_iq_weight_fmt(code, f);
}

size_t zeroskip_w2_bytes(int code) {
    if (!g_st.ready) return 0;
    sm::zeroskip::Format zf{};
    const uint8_t* mag = nullptr;
    const sm::zeroskip::Levels* lv = nullptr;
    if (!to_zs_fmt(code, zf, mag, lv)) return 0;
    return (sm::zeroskip::packed_bytes(zf, 768, 4096) + 15u) & ~size_t{15};
}

bool zeroskip_repack_w2(int code, const uint8_t* raw_w2, uint8_t* dst_col_w2) {
    if (!g_st.ready || !raw_w2 || !dst_col_w2) return false;
    sm::zeroskip::Format zf{};
    const uint8_t* mag = nullptr;
    const sm::zeroskip::Levels* lv = nullptr;
    if (!to_zs_fmt(code, zf, mag, lv)) return false;
    const size_t nbytes = zeroskip_w2_bytes(code);
    std::memset(dst_col_w2, 0, nbytes);
    const sm::zeroskip::Levels empty_lv{};
    return sm::zeroskip::repack(zf, raw_w2, 768, 4096, mag, lv ? *lv : empty_lv, dst_col_w2);
}

bool launch_routed_experts(int c1, int c2,
                           const uint8_t* const* d_w1_ptrs,
                           const uint8_t* const* d_w2_ptrs,
                           bool w2_is_zeroskip,
                           const int32_t* d_ids,
                           const float* d_wts,
                           const void* d_latent_bf16,
                           int T,
                           void* d_zroute_bf16,
                           cudaStream_t st) {
    if (!g_st.ready || T < 1 || T > 8 || !d_w1_ptrs || !d_w2_ptrs) return false;
    sm::WeightFormat f1{}, f2{};
    if (!to_iq_weight_fmt(c1, f1)) return false;
    if (!w2_is_zeroskip && !to_iq_weight_fmt(c2, f2)) return false;

    const int n_lat = T * 768;
    const int slots = 10 * T;
    k_bf16_to_f32_sm120<<<(n_lat + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_latent_bf16), g_st.d_lat_f32, n_lat);

    const sm::models::Plan up_plan = make_v2_routed_w1_plan(f1, slots);
    if (up_plan.status != cudaSuccess) return false;

    if (!w2_is_zeroskip) {
        const sm::models::Plan down_plan = make_v2_routed_w2_plan(f2, slots, /*sum=*/(T == 1));
        if (down_plan.status != cudaSuccess) return false;
        sm::models::RoutedExperts re{};
        re.up = d_w1_ptrs;
        re.down = d_w2_ptrs;
        re.ids = d_ids;
        re.gate = d_wts;
        re.x = g_st.d_lat_f32;
        re.out = {g_st.d_out_f32, nullptr, nullptr};
        re.work = g_st.d_work;
        if (sm::nemochonk::routed_experts<kNcxIqFormats, kNcxIqFormats>(
                g_st.dev, f1, f2, re, T, st, /*pdl=*/true, &up_plan, &down_plan) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        sm::zeroskip::Format zf{};
        const uint8_t* mag = nullptr;
        const sm::zeroskip::Levels* lv = nullptr;
        if (!to_zs_fmt(c2, zf, mag, lv)) return false;

        const auto at = sm::models::expert_work<sm::nemochonk::ops::moe_routed_w1, sm::nemochonk::ops::moe_routed_w2>(T);
        char* const work = static_cast<char*>(g_st.d_work);
        float* const rows = reinterpret_cast<float*>(work + at.rows);
        float* const up_y = reinterpret_cast<float*>(work + at.up);
        float* const down_y = reinterpret_cast<float*>(work + at.down);
        const sm::glue::Out<int8_t> xq{nullptr, reinterpret_cast<int8_t*>(work + at.q), reinterpret_cast<sm::Q81Meta*>(work + at.meta)};
        const sm::glue::Out<int8_t> aq{nullptr, reinterpret_cast<int8_t*>(work + at.act_q), reinterpret_cast<sm::Q81Meta*>(work + at.act_meta)};

        if (T > 1) {
            if (sm::glue::launch_repeat_rows(g_st.d_lat_f32, rows, T, 10, 768, st, true) != cudaSuccess) return false;
        }
        if (sm::act::launch_quantize(T > 1 ? rows : g_st.d_lat_f32, xq.q, xq.meta, T > 1 ? slots : 1, 768, st, true) != cudaSuccess) return false;

        sm::GroupedGemv<sm::ActQ81> g1{};
        g1.experts = {d_w1_ptrs, d_ids, slots};
        g1.x = {xq.q, xq.meta};
        g1.y = up_y;
        g1.M = 1;
        g1.shared_x = (T == 1);
        if (sm::nemochonk::moe_routed_w1.only<kNcxIqFormats>(g_st.dev, f1, g1, st, true, &up_plan) != cudaSuccess) return false;
        if (sm::nemochonk::expert_activation(up_y, aq, d_ids, slots, 1, st, true) != cudaSuccess) return false;

        // Task 19 column-ordered W2 zero-skip with Task 22 v2 tuning table lookup (0-ULP bit-exact T=1 vs T=2..8).
        sm::zeroskip::Config zc = make_v2_zeroskip_cfg(zf, lv);
        sm::GroupedGemv<sm::ActQ81> g2{};
        g2.experts = {d_w2_ptrs, d_ids, slots};
        g2.x = {aq.q, aq.meta};
        g2.y = down_y;
        g2.M = 1;
        g2.N = 768;
        g2.K = 4096;
        g2.shared_x = false;
        g2.sum = false;
        if (sm::zeroskip::launch(g2, zc, st, true) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        sm::glue::Router r{};
        r.ids = const_cast<int32_t*>(d_ids);
        r.gate = const_cast<float*>(d_wts);
        r.M = T;
        r.k = 10;
        r.slots = slots;
        const sm::glue::Out<int8_t> rout{g_st.d_out_f32, nullptr, nullptr};
        if (sm::glue::launch_expert_sum(down_y, r, sm::glue::SlotForm::kPairs, 768, rout, st, true) != cudaSuccess) return false;
    }

    sm::launch(k_f32_to_bf16_sm120, dim3((n_lat + 255) / 256), dim3(256), 0, st, true,
               g_st.d_out_f32, reinterpret_cast<__nv_bfloat16*>(d_zroute_bf16), n_lat);
    return true;
}

// ============================================================================
// Task 13e: Single-matrix IQ trunk GEMV/GEMM (`iq_single_sm120.cuh`)
// ============================================================================
bool launch_iq_single_bf16(int code, const uint8_t* raw, const void* x_bf16,
                           int M, int N, int K, bool act, float cs,
                           void* y_bf16, cudaStream_t st) {
    if (!g_st.ready || !raw || !x_bf16 || !y_bf16) return false;
    if (M != 1 && M != 4 && M != 8) return false;
    if (K < 256 || (K & 255) != 0 || K > 12288 || N < 1 || N > 12288) return false;
    if ((reinterpret_cast<uintptr_t>(raw) & 1u) != 0u) return false;

    sm::WeightFormat wf{};
    if (!to_iq_weight_fmt(code, wf)) return false;
    const int bi = static_cast<int>(wf);
    if (bi < 0 || bi >= 5 || !g_st.single_book_ok[bi]) return false;

    sm::single::Config cfg = sm::single::default_config(g_st.dev.card, g_st.single_books[bi], M, N, K);
    sm::QuantV2 qv{};
    if (to_quant_v2(wf, qv)) {
        const sm::TuningResultV2 hit = find_tier_tuning(
            g_st.dev.card, {"iq_single_sm120", qv, M, N, K, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                            /*allow_pdl=*/true, 1, "act=q81,sum=0,shared_x=1"});
        cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_iq_single_v2(r, cfg); }, cfg);
    }

    const int n_in = M * K;
    if (act) {
        k_bf16_relu2_to_f32_sm120<<<(n_in + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), g_st.d_sg_x_f32, n_in, cs);
    } else {
        k_bf16_to_f32_sm120<<<(n_in + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), g_st.d_sg_x_f32, n_in);
    }
    if (sm::act::launch_quantize(g_st.d_sg_x_f32, g_st.d_sg_q8, g_st.d_sg_meta, M, K, st, true) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    sm::GroupedGemv<sm::ActQ81> g{};
    g.dense = raw;
    g.x = {g_st.d_sg_q8, g_st.d_sg_meta};
    g.y = g_st.d_sg_y_f32;
    g.M = M;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    g.sum = false;
    if (sm::single::launch(g, cfg, st, true) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    const int n_out = M * N;
    sm::launch(k_f32_to_bf16_sm120, dim3((n_out + 255) / 256), dim3(256), 0, st, true,
               g_st.d_sg_y_f32, reinterpret_cast<__nv_bfloat16*>(y_bf16), n_out);
    return true;
}

// ============================================================================
// Task 14b: INT8 tensor-core quantized prefill GEMM (`prefill_sm120.cuh`)
// ============================================================================
bool supports_prefill_code(int code) {
    if (!g_st.ready) return false;
    sm::WeightFormat wf{};
    if (!to_weight_fmt(code, wf)) return false;
    if ((sm::prefill::kFormats & sm::models::formats(wf)) == 0) return false;
    if ((sm::models::formats(wf) & sm::models::kCodebookFormats & ~g_st.pf_books.registered) != 0) return false;
    return true;
}

bool launch_prefill_dense_bf16(int code, const uint8_t* raw, const void* x_bf16,
                               int M, int N, int K, bool act, float cs,
                               void* y_bf16, cudaStream_t st) {
    if (!g_st.ready || !raw || !x_bf16 || !y_bf16) return false;
    if (M < 16 || N < 16 || K < 256 || (K & 255) != 0 || (reinterpret_cast<uintptr_t>(raw) & 15u) != 0u) return false;
    if (!supports_prefill_code(code)) return false;

    sm::WeightFormat wf{};
    if (!to_weight_fmt(code, wf)) return false;
    const sm::qgemm::Format qf = sm::prefill::format_of(wf);
    const size_t pw = sm::qgemm::progress_words(M, N, 1);
    if (!ensure_pf_buffers((size_t)M * (size_t)K, (size_t)M * (size_t)N, pw, st)) return false;

    // Look up Task 22 v2 table (snap query M to nearest measured M in {16, 128, 512, 2048, 4096} if exact M missing).
    auto snap_m = [](int m) -> int {
        constexpr int ms[] = {16, 128, 512, 2048, 4096};
        int best = ms[0], bd = std::abs(m - ms[0]);
        for (int v : ms) {
            const int d = std::abs(m - v);
            if (d < bd) { bd = d; best = v; }
        }
        return best;
    };
    auto apply_v2 = [&](sm::qgemm::Config& cfg) {
        sm::QuantV2 qv{};
        if (!to_quant_v2(wf, qv)) return;
        sm::TuningResultV2 hit = find_tier_tuning(
            g_st.dev.card, {"tma_quant_gemm", qv, M, N, K, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                            /*allow_pdl=*/true, 1, "act=q81"});
        if (!hit.found()) {
            hit = find_tier_tuning(
                g_st.dev.card, {"tma_quant_gemm", qv, snap_m(M), N, K, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                                /*allow_pdl=*/true, 1, "act=q81"});
        }
        cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_quant_gemm_v2(r, cfg); }, cfg);
    };

    const int n_in = M * K;
    if (act) {
        k_bf16_relu2_to_f32_sm120<<<(n_in + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), g_st.d_pf_x_f32, n_in, cs);
    } else {
        k_bf16_to_f32_sm120<<<(n_in + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), g_st.d_pf_x_f32, n_in);
    }
    if (sm::act::launch_quantize(g_st.d_pf_x_f32, g_st.d_pf_q8, g_st.d_pf_meta, M, K, st, true) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    sm::GroupedGemv<sm::ActQ81> g{};
    g.dense = raw;
    g.x = {g_st.d_pf_q8, g_st.d_pf_meta};
    g.y = g_st.d_pf_y_f32;
    g.M = M;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    g.sum = false;

    cudaError_t err = cudaErrorNotSupported;
    // Dispatch through prefill::nemochonk typed products for exact Q4_K FFN shapes, or qgemm::launch for IQ/general shapes.
    if (wf == sm::WeightFormat::Q4_K && N == 4096 && K == 3072) {
        sm::prefill::Plan pl = sm::prefill::nemochonk::moe_shared_w1.plan(g_st.dev, g_st.pf_books, wf, M, 1);
        if (pl.status == cudaSuccess) { apply_v2(pl.config); err = sm::prefill::nemochonk::moe_shared_w1(g, pl, g_st.d_pf_progress, st, true); }
    } else if (wf == sm::WeightFormat::Q4_K && N == 3072 && K == 4096) {
        sm::prefill::Plan pl = sm::prefill::nemochonk::moe_shared_w2.plan(g_st.dev, g_st.pf_books, wf, M, 1);
        if (pl.status == cudaSuccess) { apply_v2(pl.config); err = sm::prefill::nemochonk::moe_shared_w2(g, pl, g_st.d_pf_progress, st, true); }
    } else if (wf == sm::WeightFormat::Q4_K && N == 12288 && K == 3072) {
        sm::prefill::Plan pl = sm::prefill::nemochonk::dense_ffn_w1.plan(g_st.dev, g_st.pf_books, wf, M, 1);
        if (pl.status == cudaSuccess) { apply_v2(pl.config); err = sm::prefill::nemochonk::dense_ffn_w1(g, pl, g_st.d_pf_progress, st, true); }
    } else if (wf == sm::WeightFormat::Q4_K && N == 3072 && K == 12288) {
        sm::prefill::Plan pl = sm::prefill::nemochonk::dense_ffn_w2.plan(g_st.dev, g_st.pf_books, wf, M, 1);
        if (pl.status == cudaSuccess) { apply_v2(pl.config); err = sm::prefill::nemochonk::dense_ffn_w2(g, pl, g_st.d_pf_progress, st, true); }
    } else {
        sm::qgemm::Config cfg = sm::qgemm::default_config(g_st.dev.card, qf, M, N, K, 1);
        cfg.book = g_st.pf_books.book[static_cast<int>(qf)];
        apply_v2(cfg);
        cfg.progress = g_st.d_pf_progress;
        switch (wf) {
            case sm::WeightFormat::IQ2_XXS: err = sm::qgemm::launch<sm::qgemm::IQ2_XXS>(g, cfg, st, true); break;
            case sm::WeightFormat::IQ2_S:   err = sm::qgemm::launch<sm::qgemm::IQ2_S>(g, cfg, st, true);   break;
            case sm::WeightFormat::IQ3_XXS: err = sm::qgemm::launch<sm::qgemm::IQ3_XXS>(g, cfg, st, true); break;
            case sm::WeightFormat::IQ3_S:   err = sm::qgemm::launch<sm::qgemm::IQ3_S>(g, cfg, st, true);   break;
            case sm::WeightFormat::Q4_K:    err = sm::qgemm::launch<sm::qgemm::Q4_K>(g, cfg, st, true);    break;
            default: break;
        }
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const int n_out = M * N;
    sm::launch(k_f32_to_bf16_sm120, dim3((n_out + 255) / 256), dim3(256), 0, st, true,
               g_st.d_pf_y_f32, reinterpret_cast<__nv_bfloat16*>(y_bf16), n_out);
    return true;
}

// ============================================================================
// Task 15 (P16): OverlappedMoe async PCIe H2D overlap (`expert_overlap_sm120.cuh`)
// ============================================================================
void overlap_destroy() {
    for (auto& le : g_ov.layers) {
        if (le.exec) { (void)cudaGraphExecDestroy(le.exec); le.exec = nullptr; }
    }
    g_ov.layers.clear();
    for (auto& grp : g_ov.groups) {
        if (grp.d_bias) { (void)cudaFree(grp.d_bias); grp.d_bias = nullptr; }
    }
    g_ov.groups.clear();
    if (g_ov.d_q8) { (void)cudaFree(g_ov.d_q8); g_ov.d_q8 = nullptr; }
    if (g_ov.d_meta) { (void)cudaFree(g_ov.d_meta); g_ov.d_meta = nullptr; }
    g_ov.ready = false;
    g_ov.n_moe_layers = 0;
}

bool overlap_init(int n_moe_layers,
                  const int* layer_c1, const int* layer_c2, const uint32_t* layer_w2off,
                  const uint8_t* const* resident_ptrs, const uint8_t* const* host_ptrs,
                  const float* const* layer_bias_ptrs,
                  const uint8_t* sample_pinned, size_t sample_bytes,
                  double expected_misses, cudaStream_t st) {
    overlap_destroy();
    if (!g_st.ready || n_moe_layers <= 0 || !layer_c1 || !layer_c2 || !layer_w2off ||
        !resident_ptrs || !host_ptrs || !sample_pinned || sample_bytes < 4096) {
        return false;
    }

    // Group supported MoE layers by exact (c1, c2, w2off) signature so mixed-quant GGUFs (e.g. IQ2_XXS + IQ1_M)
    // run Task 15 OverlappedMoe on all supported IQ2/IQ3 layers and fall back cleanly on unsupported layers.
    g_ov.n_moe_layers = n_moe_layers;
    g_ov.layers.assign((size_t)n_moe_layers, OverlapLayerExec{});
    int n_supported = 0;
    for (int ms = 0; ms < n_moe_layers; ++ms) {
        sm::WeightFormat f1{}, f2{};
        if (layer_c1[ms] < 0 || layer_c2[ms] < 0 || !to_iq_weight_fmt(layer_c1[ms], f1) || !to_iq_weight_fmt(layer_c2[ms], f2)) {
            continue;
        }
        int gidx = -1;
        for (int gi = 0; gi < (int)g_ov.groups.size(); ++gi) {
            if (g_ov.groups[gi].c1 == layer_c1[ms] && g_ov.groups[gi].c2 == layer_c2[ms] &&
                g_ov.groups[gi].w2off == layer_w2off[ms]) {
                gidx = gi;
                break;
            }
        }
        if (gidx < 0) {
            gidx = (int)g_ov.groups.size();
            OverlapGroup grp;
            grp.c1 = layer_c1[ms];
            grp.c2 = layer_c2[ms];
            grp.w2off = layer_w2off[ms];
            grp.f1 = f1;
            grp.f2 = f2;
            g_ov.groups.push_back(std::move(grp));
        }
        g_ov.layers[ms].group_idx = gidx;
        g_ov.layers[ms].local_l = (int)g_ov.groups[gidx].global_slots.size();
        g_ov.groups[gidx].global_slots.push_back(ms);
        ++n_supported;
    }
    if (g_ov.groups.empty()) {
        overlap_destroy();
        return false;
    }

    if (cudaMalloc(&g_ov.d_q8, 768) != cudaSuccess ||
        cudaMalloc(&g_ov.d_meta, (768 / 32) * sizeof(sm::Q81Meta)) != cudaSuccess) {
        (void)cudaGetLastError();
        overlap_destroy();
        return false;
    }

    const size_t probe_bytes = std::min<size_t>(sample_bytes, 8ull << 20);
    if (sm::moe::measure_link(sample_pinned, probe_bytes, st, &g_ov.link) != cudaSuccess) {
        (void)cudaGetLastError();
        overlap_destroy();
        return false;
    }

    const char* path_env = std::getenv("NCX_SM120_OVERLAP_PATH");
    size_t total_slot_bytes = 0;
    for (auto& grp : g_ov.groups) {
        sm::moe::ExpertShape shape = sm::nemochonk::expert_shape(grp.f1, grp.f2, sm::nemochonk::kRoutedScale, /*bias_in_score_space=*/true);
        if (grp.w2off < shape.bytes1 || (grp.w2off & 15u) != 0u) {
            overlap_destroy();
            return false;
        }
        shape.offset2 = grp.w2off;
        sm::moe::StepConfig cfg = sm::moe::default_step_config(g_ov.link, shape, expected_misses);
        if (path_env) {
            if (std::strcmp(path_env, "selfskip") == 0) cfg.path = sm::moe::Path::kSelfSkip;
            else if (std::strcmp(path_env, "doorbell") == 0) cfg.path = sm::moe::Path::kDoorbell;
            else if (std::strcmp(path_env, "cond") == 0) cfg.path = sm::moe::Path::kConditional;
            else if (std::strcmp(path_env, "condboth") == 0) cfg.path = sm::moe::Path::kCondBoth;
        }
        if (const char* ord_env = std::getenv("NCX_SM120_OVERLAP_ORDER")) {
            if (std::strcmp(ord_env, "copyfirst") == 0) cfg.order = sm::moe::Order::kCopyFirst;
            else if (std::strcmp(ord_env, "overlap") == 0) cfg.order = sm::moe::Order::kOverlap;
        }

        grp.step = std::make_unique<sm::moe::OverlappedMoe>();
        const int gl = (int)grp.global_slots.size();
        if (grp.step->init(shape, gl, cfg) != cudaSuccess) {
            (void)cudaGetLastError();
            overlap_destroy();
            return false;
        }
        total_slot_bytes += grp.step->slot_bytes();

        // Copy router biases [gl][512] into contiguous device array
        if (layer_bias_ptrs) {
            if (cudaMalloc(&grp.d_bias, (size_t)gl * 512u * sizeof(float)) != cudaSuccess) {
                (void)cudaGetLastError();
                overlap_destroy();
                return false;
            }
            for (int ll = 0; ll < gl; ++ll) {
                const int ms = grp.global_slots[ll];
                if (layer_bias_ptrs[ms]) {
                    (void)cudaMemcpyAsync(grp.d_bias + (size_t)ll * 512u, layer_bias_ptrs[ms], 512u * sizeof(float),
                                          cudaMemcpyDeviceToDevice, st);
                } else {
                    (void)cudaMemsetAsync(grp.d_bias + (size_t)ll * 512u, 0, 512u * sizeof(float), st);
                }
            }
            grp.step->set_bias(grp.d_bias);
        }

        // Build Task 22 v2-tuned expert products for this group!
        grp.w1_prod = std::make_unique<sm::models::ExpertProduct<sm::nemochonk::ops::moe_routed_w1, kNcxIqFormats>>(g_st.dev, grp.f1);
        grp.w2_prod = std::make_unique<sm::models::ExpertProduct<sm::nemochonk::ops::moe_routed_w2, kNcxIqFormats>>(g_st.dev, grp.f2);
        if (grp.w1_prod->status() != cudaSuccess || grp.w2_prod->status() != cudaSuccess) {
            overlap_destroy();
            return false;
        }
        const sm::models::Plan p1 = make_v2_routed_w1_plan(grp.f1, 10);
        const sm::models::Plan p2 = make_v2_routed_w2_plan(grp.f2, 10, /*sum=*/false);
        if (p1.status == cudaSuccess) grp.w1_prod->plan().iq_config = p1.iq_config;
        if (p2.status == cudaSuccess) grp.w2_prod->plan().iq_config = p2.iq_config;
    }

    if (!overlap_update_tables(resident_ptrs, host_ptrs, st)) {
        overlap_destroy();
        return false;
    }
    (void)cudaStreamSynchronize(st);
    g_ov.ready = true;
    std::fprintf(stderr,
                 "[ncx-sm120] Task 15 OverlappedMoe READY (%zu format groups, %d/%d MoE layers, pull=%.1f GB/s dma=%.1f GB/s, staging=%.1f MiB)\n",
                 g_ov.groups.size(), n_supported, n_moe_layers, g_ov.link.pull_gbs, g_ov.link.dma_gbs, total_slot_bytes / 1048576.0);
    return true;
}

bool overlap_supports_layer(int moe_slot) {
    return g_ov.ready && moe_slot >= 0 && moe_slot < g_ov.n_moe_layers && g_ov.layers[moe_slot].group_idx >= 0;
}

bool overlap_update_tables(const uint8_t* const* resident_ptrs,
                           const uint8_t* const* host_ptrs,
                           cudaStream_t st) {
    if (!resident_ptrs || !host_ptrs || g_ov.groups.empty()) return false;
    for (auto& grp : g_ov.groups) {
        const int gl = (int)grp.global_slots.size();
        std::vector<const uint8_t*> res_g((size_t)gl * 512u, nullptr);
        std::vector<const uint8_t*> hst_g((size_t)gl * 512u, nullptr);
        for (int ll = 0; ll < gl; ++ll) {
            const int ms = grp.global_slots[ll];
            std::memcpy(res_g.data() + (size_t)ll * 512u, resident_ptrs + (size_t)ms * 512u, 512u * sizeof(const uint8_t*));
            std::memcpy(hst_g.data() + (size_t)ll * 512u, host_ptrs + (size_t)ms * 512u, 512u * sizeof(const uint8_t*));
        }
        if (grp.step->set_tables(st, res_g.data(), hst_g.data()) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    return true;
}

bool overlap_launch_layer(int moe_slot,
                          const float* d_router_f32,
                          const void* d_latent_bf16,
                          void* d_zroute_bf16,
                          cudaStream_t st) {
    if (!g_ov.ready || moe_slot < 0 || moe_slot >= g_ov.n_moe_layers || !d_router_f32 || !d_latent_bf16 || !d_zroute_bf16) {
        return false;
    }
    auto& le = g_ov.layers[moe_slot];
    if (le.group_idx < 0) return false;
    auto& grp = g_ov.groups[le.group_idx];

    auto emit_body = [&](cudaStream_t s) -> cudaError_t {
        cudaError_t e = grp.step->begin(s);
        if (e != cudaSuccess) return e;
        k_bf16_to_f32_sm120<<<3, 256, 0, s>>>(reinterpret_cast<const __nv_bfloat16*>(d_latent_bf16), g_st.d_lat_f32, 768);
        e = sm::act::launch_quantize(g_st.d_lat_f32, g_ov.d_q8, g_ov.d_meta, 1, 768, s, true);
        if (e != cudaSuccess) return e;
        e = grp.step->layer(s, le.local_l, d_router_f32, sm::ActQ81{g_ov.d_q8, g_ov.d_meta}, g_st.d_out_f32,
                            *grp.w1_prod, *grp.w2_prod);
        if (e != cudaSuccess) return e;
        return sm::launch(k_f32_to_bf16_sm120, dim3(3), dim3(256), 0, s, true,
                          g_st.d_out_f32, reinterpret_cast<__nv_bfloat16*>(d_zroute_bf16), 768);
    };

    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusActive) {
        return emit_body(st) == cudaSuccess;
    }

    if (!le.exec || le.cap_router != d_router_f32 || le.cap_lat != d_latent_bf16 || le.cap_out != d_zroute_bf16) {
        if (le.exec) { (void)cudaGraphExecDestroy(le.exec); le.exec = nullptr; }
        cudaStream_t cap_s = nullptr;
        if (cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking) != cudaSuccess) return false;
        cudaGraph_t gr = nullptr;
        cudaError_t e = cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal);
        if (e == cudaSuccess) e = emit_body(cap_s);
        const cudaError_t end_e = cudaStreamEndCapture(cap_s, &gr);
        (void)cudaStreamDestroy(cap_s);
        if (e != cudaSuccess || end_e != cudaSuccess || !gr) {
            if (gr) (void)cudaGraphDestroy(gr);
            (void)cudaGetLastError();
            return false;
        }
        e = cudaGraphInstantiate(&le.exec, gr, 0);
        (void)cudaGraphDestroy(gr);
        if (e != cudaSuccess) {
            le.exec = nullptr;
            (void)cudaGetLastError();
            return false;
        }
        le.cap_router = d_router_f32;
        le.cap_lat = d_latent_bf16;
        le.cap_out = d_zroute_bf16;
    }
    return grp.step->launch_step(le.exec, st) == cudaSuccess;
}

void overlap_wake_all() {
    for (auto& grp : g_ov.groups) {
        if (grp.step) grp.step->server().wake();
    }
}

bool overlap_healthy() {
    for (const auto& grp : g_ov.groups) {
        if (grp.step && grp.step->health() != cudaSuccess) return false;
    }
    return true;
}

// ============================================================================
// Task 18 / 18c: Planar Q8_0 + Opt-In FP8 sparse-idx DSA attention & exact FP16 indexer
// ============================================================================
bool kv_store_q8_planar(const void* d_k_bf16, const void* d_v_bf16,
                        int8_t* d_k_q8, void* d_ks_f16,
                        int8_t* d_v_q8, void* d_vs_f16,
                        int pos_start, int T, cudaStream_t st) {
    if (!g_st.ready || T <= 0 || !d_k_bf16 || !d_v_bf16 || !d_k_q8 || !d_ks_f16 || !d_v_q8 || !d_vs_f16) return false;
    const size_t n = (size_t)T * 256u;
    if (!ensure_kv_buffers(n, 0, 0)) return false;
    k_bf16_to_f32_sm120<<<(int)((n + 255) / 256), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_k_bf16), g_st.d_kv_f32_a, (int)n);
    k_bf16_to_f32_sm120<<<(int)((n + 255) / 256), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_v_bf16), g_st.d_kv_f32_b, (int)n);
    const cudaError_t e1 = sm::kv::store_q8(g_st.d_kv_f32_a, T, 256,
                                            d_k_q8 + (size_t)pos_start * 256u,
                                            static_cast<__half*>(d_ks_f16) + (size_t)pos_start * 8u, st, true);
    const cudaError_t e2 = sm::kv::store_q8(g_st.d_kv_f32_b, T, 256,
                                            d_v_q8 + (size_t)pos_start * 256u,
                                            static_cast<__half*>(d_vs_f16) + (size_t)pos_start * 8u, st, true);
    return e1 == cudaSuccess && e2 == cudaSuccess;
}

bool kv_attention_q8_planar(const void* d_q_bf16,
                            const int8_t* d_k_q8, const int8_t* d_v_q8,
                            const void* d_ks_f16, const void* d_vs_f16,
                            int cap, const int32_t* sparse_idx, int topk,
                            int pos_start, int T, void* d_out_bf16, cudaStream_t st) {
    if (!g_st.ready || T <= 0 || !d_q_bf16 || !d_k_q8 || !d_v_q8 || !d_ks_f16 || !d_vs_f16 || !d_out_bf16) return false;
    // For multi-token dense causal prefill (T > 1, sparse_idx == nullptr) or sparse prefill (T > 8),
    // run our causally exact shared-KV planar Q8_0 prefill kernel directly on the same planar buffers.
    if (T > 8 || (T > 1 && sparse_idx == nullptr)) {
        k_mqa_planar_prefill<false><<<T, 512, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_q_bf16),
            reinterpret_cast<const uint8_t*>(d_k_q8), reinterpret_cast<const uint8_t*>(d_v_q8),
            d_ks_f16, d_vs_f16, sparse_idx, topk,
            reinterpret_cast<__nv_bfloat16*>(d_out_bf16), pos_start);
        return true;
    }

    const float scale = 1.0f / 16.0f;
    const int chunk_max = (sparse_idx != nullptr) ? 1 : std::min(T, 64);
    const size_t q_chunk = (size_t)chunk_max * 16u * 256u;

    for (int t0 = 0; t0 < T; t0 += chunk_max) {
        const int tc = std::min(chunk_max, T - t0);
        const int len = sparse_idx ? topk : (pos_start + t0 + tc);
        sm::kv::GqaCacheQ8 cache{};
        cache.k = d_k_q8;
        cache.v = d_v_q8;
        cache.ks = static_cast<const __half*>(d_ks_f16);
        cache.vs = static_cast<const __half*>(d_vs_f16);
        cache.cap = cap;
        cache.len = len;
        cache.sparse_idx = sparse_idx ? (sparse_idx + (size_t)t0 * (size_t)topk) : nullptr;

        const sm::kv::GqaShape sh{tc, 16, 1, /*token_major=*/true};
        sm::kv::HalfConfig cfg = sm::kv::default_gqa_config(g_st.dev.card, cache, sh);
        if (tc == 1 || tc == 4 || tc == 8) {
            const sm::TuningResultV2 hit = find_tier_tuning(
                g_st.dev.card, {"gqa_q8kv", sm::QuantV2::Q8_0, tc, 16, len, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                                /*allow_pdl=*/true, 1, "kv_heads=1"});
            cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_half_kv_v2<sm::kv::HalfConfig>(r); }, cfg);
        }
        cfg.pdl = 1;
        const size_t rows = (size_t)tc * 16u;
        const size_t ws_o = sm::kv::workspace_floats((int)rows, 256, cfg.splits);
        const size_t ws_ml = rows * (size_t)cfg.splits;
        if (!ensure_kv_buffers(q_chunk, ws_o, ws_ml)) return false;

        const int nq = tc * 16 * 256;
        k_bf16_to_f32_sm120<<<(nq + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_q_bf16) + (size_t)t0 * 16u * 256u, g_st.d_kv_f32_a, nq);
        const sm::kv::Workspace ws{g_st.d_kv_ws_o, g_st.d_kv_ws_ml};
        if (sm::kv::launch_gqa(cache, sh, g_st.d_kv_f32_a, scale, cfg, ws, g_st.d_kv_f32_b, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        sm::launch(k_f32_to_bf16_sm120, dim3((nq + 255) / 256), dim3(256), 0, st, true,
                   g_st.d_kv_f32_b, reinterpret_cast<__nv_bfloat16*>(d_out_bf16) + (size_t)t0 * 16u * 256u, nq);
    }
    return true;
}

bool kv_store_fp8_planar(const void* d_k_bf16, const void* d_v_bf16,
                         uint8_t* d_k_fp8, float* d_ks_f32,
                         uint8_t* d_v_fp8, float* d_vs_f32,
                         int pos_start, int T, cudaStream_t st) {
    if (!g_st.ready || T <= 0 || !d_k_bf16 || !d_v_bf16 || !d_k_fp8 || !d_ks_f32 || !d_v_fp8 || !d_vs_f32) return false;
    const size_t n = (size_t)T * 256u;
    if (!ensure_kv_buffers(n, 0, 0)) return false;
    k_bf16_to_f32_sm120<<<(int)((n + 255) / 256), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_k_bf16), g_st.d_kv_f32_a, (int)n);
    k_bf16_to_f32_sm120<<<(int)((n + 255) / 256), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_v_bf16), g_st.d_kv_f32_b, (int)n);
    // Wave 0 Patch 4: integer bit-max NaN guard + V-scale floor (2^-18) preventing tiny attention-sink values from underflowing.
    const cudaError_t e1 = sm::kv::store_fp8(g_st.d_kv_f32_a, T, 256,
                                             d_k_fp8 + (size_t)pos_start * 256u, d_ks_f32 + pos_start,
                                             st, true, /*min_scale=*/0.0f, g_st.d_fp8_nonfinite);
    const cudaError_t e2 = sm::kv::store_fp8(g_st.d_kv_f32_b, T, 256,
                                             d_v_fp8 + (size_t)pos_start * 256u, d_vs_f32 + pos_start,
                                             st, true, /*min_scale=*/3.814697265625e-6f, g_st.d_fp8_nonfinite);
    return e1 == cudaSuccess && e2 == cudaSuccess;
}

bool kv_attention_fp8_planar(const void* d_q_bf16,
                             const uint8_t* d_k_fp8, const uint8_t* d_v_fp8,
                             const float* d_ks_f32, const float* d_vs_f32,
                             int cap, const int32_t* sparse_idx, int topk,
                             int pos_start, int T, void* d_out_bf16, cudaStream_t st) {
    if (!g_st.ready || T <= 0 || !d_q_bf16 || !d_k_fp8 || !d_v_fp8 || !d_ks_f32 || !d_vs_f32 || !d_out_bf16) return false;
    if (T > 8 || (T > 1 && sparse_idx == nullptr)) {
        k_mqa_planar_prefill<true><<<T, 512, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_q_bf16),
            d_k_fp8, d_v_fp8, d_ks_f32, d_vs_f32, sparse_idx, topk,
            reinterpret_cast<__nv_bfloat16*>(d_out_bf16), pos_start);
        return true;
    }

    const float scale = 1.0f / 16.0f;
    const int chunk_max = (sparse_idx != nullptr) ? 1 : std::min(T, 64);
    const size_t q_chunk = (size_t)chunk_max * 16u * 256u;

    for (int t0 = 0; t0 < T; t0 += chunk_max) {
        const int tc = std::min(chunk_max, T - t0);
        const int len = sparse_idx ? topk : (pos_start + t0 + tc);
        sm::kv::GqaCache cache{};
        cache.k = d_k_fp8;
        cache.v = d_v_fp8;
        cache.ks = d_ks_f32;
        cache.vs = d_vs_f32;
        cache.cap = cap;
        cache.len = len;
        cache.stride = 256;
        cache.sparse_idx = sparse_idx ? (sparse_idx + (size_t)t0 * (size_t)topk) : nullptr;

        const sm::kv::GqaShape sh{tc, 16, 1, /*token_major=*/true};
        sm::kv::Config cfg = sm::kv::default_gqa_config(g_st.dev.card, sh, len);
        bool capped = false;
        if (tc == 1 || tc == 4 || tc == 8) {
            const sm::TuningResultV2 hit = find_tier_tuning(
                g_st.dev.card, {"gqa_fp8kv_sm120", sm::QuantV2::FP8, tc, 16, len, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                                /*allow_pdl=*/true, 1, "kv_heads=1"});
            if (hit.found()) {
                cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_kv_v2<sm::kv::Config>(r); }, cfg);
                capped = (sm::option_v2(*hit.row, "capped") == "1");
            }
        }
        cfg.pdl = 1;
        const size_t rows = (size_t)tc * 16u;
        const size_t ws_o = sm::kv::workspace_floats((int)rows, 256, cfg.splits);
        const size_t ws_ml = rows * (size_t)cfg.splits;
        if (!ensure_kv_buffers(q_chunk, ws_o, ws_ml)) return false;

        const int nq = tc * 16 * 256;
        k_bf16_to_f32_sm120<<<(nq + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_q_bf16) + (size_t)t0 * 16u * 256u, g_st.d_kv_f32_a, nq);
        const sm::kv::Workspace ws{g_st.d_kv_ws_o, g_st.d_kv_ws_ml};
        const cudaError_t e = capped
            ? sm::kv::launch_gqa<3, true>(cache, sh, g_st.d_kv_f32_a, scale, cfg, ws, g_st.d_kv_f32_b, st)
            : sm::kv::launch_gqa<3, false>(cache, sh, g_st.d_kv_f32_a, scale, cfg, ws, g_st.d_kv_f32_b, st);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        sm::launch(k_f32_to_bf16_sm120, dim3((nq + 255) / 256), dim3(256), 0, st, true,
                   g_st.d_kv_f32_b, reinterpret_cast<__nv_bfloat16*>(d_out_bf16) + (size_t)t0 * 16u * 256u, nq);
    }
    return true;
}

bool idx_append_fp16(const void* d_k_idx_bf16, void* d_ikc_f16, int pos_start, int T, cudaStream_t st) {
    if (!g_st.ready || T <= 0 || !d_k_idx_bf16 || !d_ikc_f16) return false;
    const int n = T * 128;
    k_bf16_to_f16_sm120<<<(n + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_k_idx_bf16),
        static_cast<__half*>(d_ikc_f16) + (size_t)pos_start * 128u, n);
    return true;
}

bool index_topk_fp16(const void* d_q_idx_bf16, const void* d_w_idx_bf16,
                     const void* d_ikc_f16, int pos_start, int T, int topk, int max_ctx,
                     int32_t* d_topk_out, cudaStream_t st) {
    if (!g_st.ready || T < 1 || T > 8 || topk != 2048 || !d_q_idx_bf16 || !d_w_idx_bf16 || !d_ikc_f16 || !d_topk_out) {
        return false;
    }
    if (max_ctx > g_st.idx_state_max_entries) {
        if (g_st.d_idx_state_mem) { cudaFree(g_st.d_idx_state_mem); g_st.d_idx_state_mem = nullptr; }
        g_st.idx_state_max_entries = 0;
        const size_t sb = sm::indexer::state_bytes(1, max_ctx);
        if (cudaMalloc(&g_st.d_idx_state_mem, sb) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if ((!g_st.d_idx_q_f16 && cudaMalloc(&g_st.d_idx_q_f16, 4u * 128u * sizeof(__half)) != cudaSuccess) ||
            (!g_st.d_idx_w_f32 && cudaMalloc(&g_st.d_idx_w_f32, 4u * sizeof(float)) != cudaSuccess) ||
            (!g_st.d_idx_cnt && cudaMalloc(&g_st.d_idx_cnt, sizeof(uint32_t)) != cudaSuccess)) {
            (void)cudaGetLastError();
            if (g_st.d_idx_state_mem) { (void)cudaFree(g_st.d_idx_state_mem); g_st.d_idx_state_mem = nullptr; }
            if (g_st.d_idx_q_f16) { (void)cudaFree(g_st.d_idx_q_f16); g_st.d_idx_q_f16 = nullptr; }
            if (g_st.d_idx_w_f32) { (void)cudaFree(g_st.d_idx_w_f32); g_st.d_idx_w_f32 = nullptr; }
            if (g_st.d_idx_cnt) { (void)cudaFree(g_st.d_idx_cnt); g_st.d_idx_cnt = nullptr; }
            return false;
        }
        g_st.idx_state = sm::indexer::make_state(g_st.d_idx_state_mem, 1, max_ctx);
        if (sm::indexer::reset_state(g_st.idx_state, st) != cudaSuccess) {
            (void)cudaGetLastError();
            if (g_st.d_idx_state_mem) { (void)cudaFree(g_st.d_idx_state_mem); g_st.d_idx_state_mem = nullptr; }
            if (g_st.d_idx_q_f16) { (void)cudaFree(g_st.d_idx_q_f16); g_st.d_idx_q_f16 = nullptr; }
            if (g_st.d_idx_w_f32) { (void)cudaFree(g_st.d_idx_w_f32); g_st.d_idx_w_f32 = nullptr; }
            if (g_st.d_idx_cnt) { (void)cudaFree(g_st.d_idx_cnt); g_st.d_idx_cnt = nullptr; }
            return false;
        }
        g_st.idx_state_bytes = sb;
        g_st.idx_state_max_entries = max_ctx;
    }

    const float w_scale = 1.0f / std::sqrt(4.0f * 128.0f);
    for (int t = 0; t < T; ++t) {
        const int entries = pos_start + t + 1;
        k_bf16_to_f16_sm120<<<2, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_q_idx_bf16) + (size_t)t * 4u * 128u, g_st.d_idx_q_f16, 512);
        k_bf16_scale_to_f32_sm120<<<1, 32, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_w_idx_bf16) + (size_t)t * 4u, g_st.d_idx_w_f32, 4, w_scale);

        sm::indexer::Problem prob{};
        prob.keys = d_ikc_f16;
        prob.key_scale = nullptr;
        prob.entries = entries;
        prob.q = g_st.d_idx_q_f16;
        prob.w = g_st.d_idx_w_f32;
        prob.relu = true;
        prob.k = topk;

        sm::indexer::Config cfg = sm::indexer::default_config(g_st.dev.card, sm::indexer::KeyFormat::FP16, 4, 1, entries);
        const sm::TuningResultV2 hit = find_tier_tuning(
            g_st.dev.card, {"indexer_topk_fp16", sm::QuantV2::FP16, 1, topk, entries, g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                            /*allow_pdl=*/true, 1, "heads=4,key_dim=128"});
        cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_indexer_v2<sm::indexer::Config>(r); }, cfg);
        cfg.pdl = false;  // preceding conversion kernels do not trigger PDL

        sm::indexer::Output out{reinterpret_cast<uint32_t*>(d_topk_out + (size_t)t * (size_t)topk), g_st.d_idx_cnt};
        if (sm::nemochonk::index_topk<sm::indexer::KeyFormat::FP16, 1>(g_st.dev, prob, g_st.idx_state, out, st, &cfg) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    return true;
}

// ============================================================================
// Task 20: Dual-Blackwell fused AllReduce (`allreduce_sm120.cuh`) for `ncx_peer.cu`
// ============================================================================
void peer_ar_destroy() {
    if (!g_ar.ready && !g_ar.ch_created &&
        !g_ar.d_q[0] && !g_ar.d_q[1] && !g_ar.d_meta[0] && !g_ar.d_meta[1]) {
        return;
    }
    for (int r = 0; r < 2; ++r) {
        const sm::tp::DeviceScope on(g_ar.ch.device[r]);
        if (g_ar.d_q[r]) { (void)cudaFree(g_ar.d_q[r]); g_ar.d_q[r] = nullptr; }
        if (g_ar.d_meta[r]) { (void)cudaFree(g_ar.d_meta[r]); g_ar.d_meta[r] = nullptr; }
    }
    if (g_ar.ch_created) {
        (void)sm::tp::destroy_channel(&g_ar.ch);
        g_ar.ch_created = false;
    }
    g_ar.ready = false;
    g_ar.max_rows = 0;
}

bool peer_ar_init(int dev0, int dev1, int max_rows, bool p2p) {
    peer_ar_destroy();
    if (max_rows < 1 || max_rows > 8) return false;
    cudaDeviceProp p0{}, p1{};
    if (cudaGetDeviceProperties(&p0, dev0) != cudaSuccess || cudaGetDeviceProperties(&p1, dev1) != cudaSuccess ||
        p0.major != 12 || p0.minor != 0 || p1.major != 12 || p1.minor != 0) {
        (void)cudaGetLastError();
        return false;
    }

    sm::tp::Transport tr = p2p ? sm::tp::Transport::kPeer : sm::tp::Transport::kPinned;
    if (const char* env = std::getenv("NCX_PEER_AR_TRANSPORT")) {
        if (std::strcmp(env, "pinned") == 0) tr = sm::tp::Transport::kPinned;
        else if (std::strcmp(env, "pinned_wc") == 0) tr = sm::tp::Transport::kPinnedWC;
        else if (std::strcmp(env, "peer") == 0) tr = sm::tp::Transport::kPeer;
    }
    cudaError_t e = sm::tp::create_channel(&g_ar.ch, dev0, dev1, tr, max_rows);
    if (e != cudaSuccess && tr == sm::tp::Transport::kPeer) {
        (void)cudaGetLastError();
        tr = sm::tp::Transport::kPinned;
        e = sm::tp::create_channel(&g_ar.ch, dev0, dev1, tr, max_rows);
    }
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    g_ar.ch_created = true;
    g_ar.cfg = sm::tp::default_config(g_ar.ch);
    g_ar.cfg.late_trigger = true;  // safe for multi-rank captured graphs
    g_ar.max_rows = max_rows;
    for (int r = 0; r < 2; ++r) {
        const sm::tp::DeviceScope on(g_ar.ch.device[r]);
        if (cudaMalloc(&g_ar.d_q[r], (size_t)max_rows * 768u) != cudaSuccess ||
            cudaMalloc(&g_ar.d_meta[r], (size_t)max_rows * (768u / 32u) * sizeof(sm::Q81Meta)) != cudaSuccess) {
            (void)cudaGetLastError();
            peer_ar_destroy();
            return false;
        }
    }
    g_ar.ready = true;
    std::fprintf(stderr, "[ncx-sm120] Task 20 Dual-Blackwell fused AllReduce READY (dev0=%d dev1=%d, transport=%s, proto=%s, max_rows=%d)\n",
                 dev0, dev1,
                 tr == sm::tp::Transport::kPeer ? "peer" : (tr == sm::tp::Transport::kPinnedWC ? "pinned-wc" : "pinned"),
                 g_ar.cfg.proto == sm::tp::Proto::kFlag ? "flag" : "packet", max_rows);
    return true;
}

bool peer_ar_launch(int rank, const float* d_part_f32, float* d_sum_f32, int M, int D, cudaStream_t st, bool pdl) {
    if (!g_ar.ready || rank < 0 || rank > 1 || !d_part_f32 || M < 1 || M > g_ar.max_rows || D != 768) return false;
    sm::tp::SyncJob job{};
    job.part = d_part_f32;
    job.elem = sm::tp::Elem::kF32;
    job.residual = nullptr;
    job.gamma = nullptr;
    job.hidden = d_sum_f32;
    job.q = g_ar.d_q[rank];
    job.meta = g_ar.d_meta[rank];
    job.eps = 1e-5f;
    job.M = M;
    job.D = D;
    return sm::tp::launch_allreduce(g_ar.ch, rank, job, g_ar.cfg, st, pdl) == cudaSuccess;
}

bool peer_ar_ok() {
    if (!g_ar.ready) return true;
    return sm::tp::read_status(g_ar.ch) == sm::tp::kOk;
}

}  // namespace ncx::sm120
