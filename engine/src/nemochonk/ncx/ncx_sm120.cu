// ncx_sm120.cu - Blackwell sm_120a Wave-2 routed expert + Task 19 zero-skip kernels for NemoChonk.
// Compiled strictly for sm_120a by engine/src/nemochonk/CMakeLists.txt (never leaks sm_120a PTX into sm_75..sm_90).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "ncx_sm120.hpp"
#include "ncx_pack.hpp"

#include "strata/cuda/sm120/allreduce_sm120.cuh"
#include "strata/cuda/sm120/expert_overlap_sm120.cuh"
#include "strata/cuda/sm120/nemochonk_sm120.cuh"
#include "strata/cuda/sm120/zeroskip_sm120.cuh"

#include <cuda_bf16.h>

#include <cstdio>
#include <cstring>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace ncx_sm120_tab {
#include "strata/quant/strata-quant-common.h"
}  // namespace ncx_sm120_tab

namespace ncx::sm120 {
namespace {

namespace sm = strata::cuda::sm120;

struct State {
    bool probed = false;
    bool ready = false;
    sm::models::Device dev{};
    std::vector<uint8_t> mag_iq2xxs, mag_iq2xs, mag_iq2s, mag_iq3xxs, mag_iq3s;
    sm::zeroskip::Levels lv_iq2xxs{}, lv_iq2s{}, lv_iq3xxs{}, lv_iq3s{};
    bool lv_ok_iq2xxs = false, lv_ok_iq2s = false, lv_ok_iq3xxs = false, lv_ok_iq3s = false;
    void* d_work = nullptr;         // sm::nemochonk::expert_work_bytes(8)
    float* d_lat_f32 = nullptr;     // [8, 768]
    float* d_out_f32 = nullptr;     // [8, 768]
    void* d_zs_scratch = nullptr;   // zeroskip scratch (zeroed once)
    size_t zs_scratch_bytes = 0;
};
static State g_st;

__global__ void k_bf16_to_f32_sm120(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __bfloat162float(src[i]);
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

bool to_weight_fmt(int code, sm::WeightFormat& out) {
    switch (code) {
        case C_IQ2_XXS: out = sm::WeightFormat::IQ2_XXS; return true;
        case C_IQ2_XS:  out = sm::WeightFormat::IQ2_XS;  return true;
        case C_IQ2_S:   out = sm::WeightFormat::IQ2_S;   return true;
        case C_IQ3_XXS: out = sm::WeightFormat::IQ3_XXS; return true;
        case C_IQ3_S:   out = sm::WeightFormat::IQ3_S;   return true;
        default: return false;
    }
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

}  // namespace

bool init(int device) {
    if (g_st.probed) return g_st.ready;
    g_st.probed = true;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess || p.major != 12) return false;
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
        cudaMalloc(&g_st.d_zs_scratch, zsb) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    (void)cudaMemset(g_st.d_zs_scratch, 0, zsb);
    g_st.zs_scratch_bytes = zsb;
    g_st.ready = true;
    std::fprintf(stderr, "[ncx-sm120] Blackwell sm_120a Wave-2 ready (SM=%d, VRAM=%d GB, zeroskip=%d/%d/%d/%d)\n",
                 g_st.dev.card.sm_count, g_st.dev.card.vram_gb,
                 (int)g_st.lv_ok_iq2xxs, (int)g_st.lv_ok_iq2s, (int)g_st.lv_ok_iq3xxs, (int)g_st.lv_ok_iq3s);
    return true;
}

bool supports_iq_code(int code) {
    sm::WeightFormat f{};
    return to_weight_fmt(code, f);
}

bool supports_zeroskip_code(int code) {
    if (!g_st.ready) return false;
    sm::zeroskip::Format zf{};
    const uint8_t* mag = nullptr;
    const sm::zeroskip::Levels* lv = nullptr;
    return to_zs_fmt(code, zf, mag, lv);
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
    if (!to_weight_fmt(c1, f1)) return false;
    if (!w2_is_zeroskip && !to_weight_fmt(c2, f2)) return false;

    const int n_lat = T * 768;
    k_bf16_to_f32_sm120<<<(n_lat + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_latent_bf16), g_st.d_lat_f32, n_lat);

    if (!w2_is_zeroskip) {
        sm::models::RoutedExperts re{};
        re.up = d_w1_ptrs;
        re.down = d_w2_ptrs;
        re.ids = d_ids;
        re.gate = d_wts;
        re.x = g_st.d_lat_f32;
        re.out = {g_st.d_out_f32, nullptr, nullptr};
        re.work = g_st.d_work;
        if (sm::nemochonk::routed_experts<kNcxIqFormats, kNcxIqFormats>(
                g_st.dev, f1, f2, re, T, st, /*pdl=*/true) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        sm::zeroskip::Format zf{};
        const uint8_t* mag = nullptr;
        const sm::zeroskip::Levels* lv = nullptr;
        if (!to_zs_fmt(c2, zf, mag, lv)) return false;

        const int slots = 10 * T;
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
        if (sm::nemochonk::moe_routed_w1.only<kNcxIqFormats>(g_st.dev, f1, g1, st, true) != cudaSuccess) return false;
        if (sm::nemochonk::expert_activation(up_y, aq, d_ids, slots, 1, st, true) != cudaSuccess) return false;

        // Task 19 column-ordered W2 zero-skip: run with sum=false + launch_expert_sum for BOTH T=1 and T=2..8
        // so single-token decode and multi-token DMTP-5 verify execute identical arithmetic (0-ULP bit-exact!).
        sm::zeroskip::Config zc = sm::zeroskip::default_config(g_st.dev.card, zf, 1, 768, 4096, 10, /*fp32=*/false);
        if (lv) zc.levels = *lv;
        if (zc.part_log2 > 2) zc.part_log2 = 2;
        zc.scratch = g_st.d_zs_scratch;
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

}  // namespace ncx::sm120
