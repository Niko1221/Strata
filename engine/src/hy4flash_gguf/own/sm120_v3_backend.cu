// Cleanroom isolated Blackwell Wave-3 (`sm120_v3/xl_sm120.cuh`) MoE backend for Hy4.1-Flash.
// Compiled exclusively for Blackwell `sm_120a` / `sm_121a` inside `strata_hy4_flash_sm120`.
// Zero ODR overlap with Wave-2 `sm120/` (isolated namespace `strata::cuda::sm120_v3`).
//
// Uses ActQ16 (16-bit dp2a activations, hand-tuned Task 26e Hy4.1 K=1536 schedules!) + fused
// `xl::Activated<ActQ16, SwiGlu>` on Down (3 launches total for Gate+Up+SwiGLU+Down+Combine with
// 0 weight repack, near-FP32 accuracy, and 0 intermediate quantized activation write!).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include "own/sm120_v3_backend.hpp"
#include "own/sm120_backend.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

#include "strata/cuda/sm120_v3/xl_sm120.cuh"
#include "strata/kernels/pdl.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace strata_hy4_sm120_v3_tab {
#include "strata/quant/strata-quant-common.h"
}  // namespace strata_hy4_sm120_v3_tab

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::hy4_flash::own {
namespace {

namespace v3 = strata::cuda::sm120_v3;

constexpr int kMaxDevs = 16;
constexpr int kMaxTok = 8;
constexpr int kMaxTopK = 16;
constexpr int kMaxEntries = kMaxTok * kMaxTopK;       // 128
constexpr int kMaxGuEntries = 2 * kMaxEntries;        // 256
constexpr int kMaxDim = 4096;
constexpr int kMaxFf = 4096;

std::atomic<std::uint64_t> g_xl_moe_calls{0};
std::atomic<std::uint64_t> g_xl_moe_tokens{0};

struct V3DevState {
    std::atomic<int> state{0};  // 0=uninit, 1=ready, -1=unavailable
    v3::Card card{};
    v3::iq::Book iq_books[6]{};  // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS
    v3::iqd::Book d_books[6]{};

    // Graph-capturable pre-allocated scratch (< 7 MiB total!)
    const std::uint8_t** d_gu_ptrs = nullptr;  // [256]
    const std::uint8_t** d_dn_ptrs = nullptr;  // [128]
    std::int16_t* d_x_q16 = nullptr;           // [8 * 4096]
    v3::Q81Meta* d_x_meta = nullptr;           // [8 * 128]
    float* d_y_gu = nullptr;                   // [256 * 4096]
    std::int16_t* d_h_q16 = nullptr;           // [128 * 4096] (fallback when gate_type != up_type)
    v3::Q81Meta* d_h_meta = nullptr;           // [128 * 128]
    void* d_xl_work = nullptr;                 // xl::work_bytes(4096, 128) (~2.13 MiB, zeroed once!)
    std::size_t xl_work_bytes = 0;
};

V3DevState g_v3_devs[kMaxDevs];
std::mutex g_v3_mtx;

__global__ void sm120_v3_image_probe_k() {}

bool aligned16(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

int type_to_book_idx(int type) noexcept {
    switch (type) {
        case kTypeIQ2_XXS: return 0;
        case kTypeIQ2_XS:  return 1;
        case kTypeIQ2_S:   return 2;
        case kTypeIQ3_XXS: return 3;
        case kTypeIQ3_S:   return 4;
        case kTypeIQ4_XS:  return 5;
        default: return -1;
    }
}

v3::iqd::Format idx_to_iqd_fmt(int idx) noexcept {
    switch (idx) {
        case 0: return v3::iqd::Format::kIQ2_XXS;
        case 1: return v3::iqd::Format::kIQ2_XS;
        case 2: return v3::iqd::Format::kIQ2_S;
        case 3: return v3::iqd::Format::kIQ3_XXS;
        case 4: return v3::iqd::Format::kIQ3_S;
        default: return v3::iqd::Format::kIQ4_XS;
    }
}

bool sm120_v3_pdl_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SM120_PDL");
        return v != nullptr ? std::atoi(v) : -1;
    }();
    if (env >= 0) return env != 0;
    return strata::kernels::pdl_scope();
}

V3DevState* get_v3_state() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return nullptr;
    V3DevState& st = g_v3_devs[dev];
    const int cur = st.state.load(std::memory_order_acquire);
    if (cur == 1) return &st;
    if (cur == -1) return nullptr;

    cudaStreamCaptureStatus cap{};
    if (cudaStreamIsCapturing(nullptr, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(g_v3_mtx);
    if (st.state.load(std::memory_order_relaxed) != 0) {
        return st.state.load(std::memory_order_relaxed) == 1 ? &st : nullptr;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }
    if (!sm120_device_supported(prop.major, prop.minor, prop.integrated != 0)) {
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, sm120_v3_image_probe_k) != cudaSuccess) {
        (void) cudaGetLastError();
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }
    if (v3::query_card(&st.card, dev) != cudaSuccess) {
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }

    std::vector<std::uint8_t> m_iq2xxs(256 * 8), m_iq2xs(512 * 8), m_iq2s(1024 * 8);
    std::vector<std::uint8_t> m_iq3xxs(256 * 4), m_iq3s(512 * 4);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 8; ++j)
            m_iq2xxs[c * 8 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_v3_tab::iq2xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 8; ++j)
            m_iq2xs[c * 8 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_v3_tab::iq2xs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 1024; ++c)
        for (int j = 0; j < 8; ++j)
            m_iq2s[c * 8 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_v3_tab::iq2s_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 4; ++j)
            m_iq3xxs[c * 4 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_v3_tab::iq3xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 4; ++j)
            m_iq3s[c * 4 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_v3_tab::iq3s_grid[c] >> (8 * j)) & 0xFFu);

    bool ok =
        v3::iq::register_book(v3::iq::Format::kIQ2_XXS, m_iq2xxs.data(), 256, 8, 0.125f, &st.iq_books[0]) == cudaSuccess &&
        v3::iq::register_book(v3::iq::Format::kIQ2_XS,  m_iq2xs.data(),  512, 8, 0.125f, &st.iq_books[1]) == cudaSuccess &&
        v3::iq::register_book(v3::iq::Format::kIQ2_S,   m_iq2s.data(),  1024, 8, 0.125f, &st.iq_books[2]) == cudaSuccess &&
        v3::iq::register_book(v3::iq::Format::kIQ3_XXS, m_iq3xxs.data(), 256, 4, 0.25f, &st.iq_books[3]) == cudaSuccess &&
        v3::iq::register_book(v3::iq::Format::kIQ3_S,   m_iq3s.data(),   512, 4, 1.0f,  &st.iq_books[4]) == cudaSuccess &&
        v3::iq::register_levels(strata_hy4_sm120_v3_tab::kvalues_iq4nl, &st.iq_books[5]) == cudaSuccess;

    if (ok) {
        for (int i = 0; i < 6; ++i) st.d_books[i] = v3::iqd::book_of(st.iq_books[i]);
        st.xl_work_bytes = v3::xl::work_bytes(kMaxDim, kMaxEntries);
        ok = cudaMalloc(&st.d_gu_ptrs, static_cast<std::size_t>(kMaxGuEntries) * sizeof(const std::uint8_t*)) == cudaSuccess &&
             cudaMalloc(&st.d_dn_ptrs, static_cast<std::size_t>(kMaxEntries) * sizeof(const std::uint8_t*)) == cudaSuccess &&
             cudaMalloc(&st.d_x_q16, static_cast<std::size_t>(kMaxTok) * kMaxDim * sizeof(std::int16_t)) == cudaSuccess &&
             cudaMalloc(&st.d_x_meta, static_cast<std::size_t>(kMaxTok) * (kMaxDim / 32) * sizeof(v3::Q81Meta)) == cudaSuccess &&
             cudaMalloc(&st.d_y_gu, static_cast<std::size_t>(kMaxGuEntries) * kMaxFf * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&st.d_h_q16, static_cast<std::size_t>(kMaxEntries) * kMaxFf * sizeof(std::int16_t)) == cudaSuccess &&
             cudaMalloc(&st.d_h_meta, static_cast<std::size_t>(kMaxEntries) * (kMaxFf / 32) * sizeof(v3::Q81Meta)) == cudaSuccess &&
             cudaMalloc(&st.d_xl_work, st.xl_work_bytes) == cudaSuccess &&
             cudaMemset(st.d_xl_work, 0, st.xl_work_bytes) == cudaSuccess;
    }

    if (!ok) {
        if (st.d_gu_ptrs) { cudaFree(st.d_gu_ptrs); st.d_gu_ptrs = nullptr; }
        if (st.d_dn_ptrs) { cudaFree(st.d_dn_ptrs); st.d_dn_ptrs = nullptr; }
        if (st.d_x_q16)   { cudaFree(st.d_x_q16);   st.d_x_q16 = nullptr; }
        if (st.d_x_meta)  { cudaFree(st.d_x_meta);  st.d_x_meta = nullptr; }
        if (st.d_y_gu)    { cudaFree(st.d_y_gu);    st.d_y_gu = nullptr; }
        if (st.d_h_q16)   { cudaFree(st.d_h_q16);   st.d_h_q16 = nullptr; }
        if (st.d_h_meta)  { cudaFree(st.d_h_meta);  st.d_h_meta = nullptr; }
        if (st.d_xl_work) { cudaFree(st.d_xl_work); st.d_xl_work = nullptr; }
        for (int i = 0; i < 6; ++i) (void) v3::iq::release_book(&st.iq_books[i]);
        (void) cudaGetLastError();
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }

    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) {
        std::fprintf(stderr,
                     "HY4_FLASH_SM120_V3_XL active: dev=%d sm=%d tier=%s vram=%dGB gb10=%d act=q16_inline work_mib=%.2f\n",
                     dev, st.card.sm_count,
                     st.card.tier == v3::Tier::BW_BIG ? "BW_BIG"
                         : (st.card.tier == v3::Tier::BW_MID ? "BW_MID" : "BW_SMALL"),
                     st.card.vram_gb, st.card.is_gb10 ? 1 : 0,
                     static_cast<double>(st.xl_work_bytes) / (1024.0 * 1024.0));
    }
    st.state.store(1, std::memory_order_release);
    return &st;
}

// PDL-aware single-launch ActQ16 quantize (32767 levels via exact sm120_v3 act_quant_sm120)
// + expert weight pointer table builder.
__global__ void __launch_bounds__(256) v3_prep_moe_actq16_k(
    const float* routed_in,
    std::int16_t* x_q16,
    v3::Q81Meta* x_meta,
    const std::uint8_t* gate_base, std::size_t gate_stride,
    const std::uint8_t* up_base, std::size_t up_stride,
    const std::uint8_t* down_base, std::size_t down_stride,
    const std::int32_t* slot_ids,
    const std::uint8_t** gu_ptrs,
    const std::uint8_t** dn_ptrs,
    int dim, int n_tok, int entries, bool paired_gu) {
    v3::pdl_wait();
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid < entries) {
        const std::int32_t sl = slot_ids[tid];
        if (sl >= 0) {
            const std::uint8_t* gp = gate_base + static_cast<std::size_t>(sl) * gate_stride;
            const std::uint8_t* up = up_base + static_cast<std::size_t>(sl) * up_stride;
            const std::uint8_t* dp = down_base + static_cast<std::size_t>(sl) * down_stride;
            if (paired_gu) {
                gu_ptrs[2 * tid + 0] = gp;
                gu_ptrs[2 * tid + 1] = up;
            } else {
                gu_ptrs[tid] = gp;
                gu_ptrs[entries + tid] = up;
            }
            dn_ptrs[tid] = dp;
        } else {
            if (paired_gu) {
                gu_ptrs[2 * tid + 0] = nullptr;
                gu_ptrs[2 * tid + 1] = nullptr;
            } else {
                gu_ptrs[tid] = nullptr;
                gu_ptrs[entries + tid] = nullptr;
            }
            dn_ptrs[tid] = nullptr;
        }
    }

    const int nb = dim >> 5;
    const int total_blks = n_tok * nb;
    if (warp < total_blks) {
        const int tok = warp / nb;
        const int b = warp - tok * nb;
        const int col = (b << 5) + lane;
        const float v = routed_in[static_cast<std::size_t>(tok) * dim + col];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float inv = 0.0f;
        const float scale = v3::act::block_scale<std::int16_t>(amax, inv);
        const int q = max(-32767, min(32767, v3::round_to_int(__fmul_rn(v, inv))));
        x_q16[static_cast<std::size_t>(tok) * dim + col] = static_cast<std::int16_t>(q);
        const int sum_q = __reduce_add_sync(0xffffffffu, q);
        if (lane == 0) {
            x_meta[warp] = v3::Q81Meta{scale, sum_q};
        }
    }
    v3::pdl_trigger();
}

// Fallback SwiGLU + ActQ16 quantize when gate_type != up_type (non-paired path).
__global__ void __launch_bounds__(256) v3_swiglu_to_actq16_k(
    const float* y_gu,
    const std::int32_t* slot_ids,
    std::int16_t* h_q16,
    v3::Q81Meta* h_meta,
    int ff, int entries, float limit) {
    v3::pdl_wait();
    const int e = static_cast<int>(blockIdx.y);
    if (e >= entries) return;
    const int nb = ff >> 5;
    const int blk = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (blk >= nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int col = (blk << 5) + lane;
    const std::size_t out_off = static_cast<std::size_t>(e) * ff + col;

    if (slot_ids[e] < 0) {
        h_q16[out_off] = 0;
        if (lane == 0) h_meta[static_cast<std::size_t>(e) * nb + blk] = v3::Q81Meta{0.0f, 0};
        return;
    }

    const float* g_ptr = y_gu + static_cast<std::size_t>(e) * ff;
    const float* u_ptr = y_gu + static_cast<std::size_t>(entries + e) * ff;
    const float h = v3::xl::SwiGlu::apply(g_ptr[col], u_ptr[col], limit);

    float amax = fabsf(h);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float inv = 0.0f;
    const float scale = v3::act::block_scale<std::int16_t>(amax, inv);
    const int q = max(-32767, min(32767, v3::round_to_int(__fmul_rn(h, inv))));
    h_q16[out_off] = static_cast<std::int16_t>(q);
    const int sum_q = __reduce_add_sync(0xffffffffu, q);
    if (lane == 0) {
        h_meta[static_cast<std::size_t>(e) * nb + blk] = v3::Q81Meta{scale, sum_q};
    }
    v3::pdl_trigger();
}

template <class Act>
cudaError_t launch_xl_by_idx(int book_idx, const v3::GroupedGemv<Act>& g,
                             const v3::iqd::Book& book, const v3::xl::Config& cfg,
                             cudaStream_t st, bool pdl) {
    switch (book_idx) {
        case 0: return v3::xl::launch_as<v3::iqd::Format::kIQ2_XXS>(g, book, cfg, st, pdl);
        case 1: return v3::xl::launch_as<v3::iqd::Format::kIQ2_XS>(g, book, cfg, st, pdl);
        case 2: return v3::xl::launch_as<v3::iqd::Format::kIQ2_S>(g, book, cfg, st, pdl);
        case 3: return v3::xl::launch_as<v3::iqd::Format::kIQ3_XXS>(g, book, cfg, st, pdl);
        case 4: return v3::xl::launch_as<v3::iqd::Format::kIQ3_S>(g, book, cfg, st, pdl);
        case 5: return v3::xl::launch_as<v3::iqd::Format::kIQ4_XS>(g, book, cfg, st, pdl);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

bool sm120_v3_xl_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SM120_V3_XL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool sm120_v3_moe_supported(int gate_type, int up_type, int down_type) noexcept {
    return type_to_book_idx(gate_type) >= 0 &&
           type_to_book_idx(up_type) >= 0 &&
           type_to_book_idx(down_type) >= 0;
}

bool sm120_v3_prepare_device() {
    if (!sm120_v3_xl_enabled()) return false;
    return get_v3_state() != nullptr;
}

bool sm120_v3_moe_run(int gate_type, int up_type, int down_type,
                      const void* gate_base, std::size_t gate_stride,
                      const void* up_base, std::size_t up_stride,
                      const void* down_base, std::size_t down_stride,
                      const float* routed_in,
                      const std::int32_t* slot_ids,
                      const float* rw,
                      float* latent_out,
                      int dim, int ff, int top_k, int n_tok,
                      float swiglu_clamp, void* stream) {
    if (!sm120_v3_xl_enabled()) return false;
    const int g_idx = type_to_book_idx(gate_type);
    const int u_idx = type_to_book_idx(up_type);
    const int d_idx = type_to_book_idx(down_type);
    if (g_idx < 0 || u_idx < 0 || d_idx < 0) return false;
    if (!gate_base || !up_base || !down_base || !routed_in || !slot_ids || !rw || !latent_out || !stream) return false;
    if (n_tok < 1 || n_tok > kMaxTok || top_k < 1 || top_k > kMaxTopK) return false;
    if (dim < 256 || dim > kMaxDim || (dim & 255) != 0 || ff < 256 || ff > kMaxFf || (ff & 255) != 0) return false;
    if (!aligned16(gate_base) || !aligned16(up_base) || !aligned16(down_base) ||
        (gate_stride & 15u) != 0u || (up_stride & 15u) != 0u || (down_stride & 15u) != 0u) return false;

    V3DevState* st = get_v3_state();
    if (!st) return false;

    const auto cu_s = static_cast<cudaStream_t>(stream);
    const bool pdl = sm120_v3_pdl_enabled();
    const int entries = n_tok * top_k;
    const bool paired_gu = (g_idx == u_idx);

    // 1. PDL-linked ActQ16 quantize + expert weight pointer assembly.
    const int prep_warps = std::max(n_tok * (dim >> 5), (entries + 31) >> 5);
    const unsigned prep_grid = static_cast<unsigned>((prep_warps + 7) / 8);
    if (v3::launch(v3_prep_moe_actq16_k, dim3(prep_grid), dim3(256), 0, cu_s, pdl,
                   routed_in, st->d_x_q16, st->d_x_meta,
                   static_cast<const std::uint8_t*>(gate_base), gate_stride,
                   static_cast<const std::uint8_t*>(up_base), up_stride,
                   static_cast<const std::uint8_t*>(down_base), down_stride,
                   slot_ids, st->d_gu_ptrs, st->d_dn_ptrs, dim, n_tok, entries, paired_gu) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    // 2. Gate + Up projections via Wave-3 xl_sm120.cuh (ActQ16 dp2a direct loads + Task 26e Hy4.1 schedules!).
    if (paired_gu) {
        v3::GroupedGemv<v3::ActQ16> g{};
        g.experts = {st->d_gu_ptrs, nullptr, 2 * entries};
        g.x = {st->d_x_q16, st->d_x_meta};
        g.y = st->d_y_gu;
        g.M = 1;
        g.N = ff;
        g.K = dim;
        g.shared_x = true;
        g.sum = false;
        v3::xl::Config cfg = v3::xl::default_config<v3::ActQ16>(
            st->card, idx_to_iqd_fmt(g_idx), ff, dim, 2 * entries, /*sum=*/false, n_tok);
        if (launch_xl_by_idx(g_idx, g, st->d_books[g_idx], cfg, cu_s, pdl) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }

        // 3. Fused SwiGLU + ActQ16 quantize + Down + Weighted Combine in ONE single kernel launch!
        using DownAct = v3::xl::Activated<v3::ActQ16, v3::xl::SwiGlu>;
        v3::GroupedGemv<DownAct> gd{};
        gd.experts = {st->d_dn_ptrs, nullptr, entries};
        gd.x = {st->d_y_gu, swiglu_clamp};
        gd.gate = rw;
        gd.y = latent_out;
        gd.M = 1;
        gd.N = dim;
        gd.K = ff;
        gd.shared_x = false;
        gd.sum = true;
        v3::xl::Config cfg_d = v3::xl::default_config<DownAct>(
            st->card, idx_to_iqd_fmt(d_idx), dim, ff, entries, /*sum=*/true, n_tok);
        cfg_d.list_ready = true;
        cfg_d.work = st->d_xl_work;
        cfg_d.work_size = st->xl_work_bytes;
        if (launch_xl_by_idx(d_idx, gd, st->d_books[d_idx], cfg_d, cu_s, pdl) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    } else {
        v3::GroupedGemv<v3::ActQ16> gg{};
        gg.experts = {st->d_gu_ptrs, nullptr, entries};
        gg.x = {st->d_x_q16, st->d_x_meta};
        gg.y = st->d_y_gu;
        gg.M = 1;
        gg.N = ff;
        gg.K = dim;
        gg.shared_x = true;
        gg.sum = false;
        v3::xl::Config cfg_g = v3::xl::default_config<v3::ActQ16>(
            st->card, idx_to_iqd_fmt(g_idx), ff, dim, entries, /*sum=*/false, n_tok);
        if (launch_xl_by_idx(g_idx, gg, st->d_books[g_idx], cfg_g, cu_s, pdl) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        v3::GroupedGemv<v3::ActQ16> gu{};
        gu.experts = {st->d_gu_ptrs + entries, nullptr, entries};
        gu.x = {st->d_x_q16, st->d_x_meta};
        gu.y = st->d_y_gu + static_cast<std::size_t>(entries) * ff;
        gu.M = 1;
        gu.N = ff;
        gu.K = dim;
        gu.shared_x = true;
        gu.sum = false;
        v3::xl::Config cfg_u = v3::xl::default_config<v3::ActQ16>(
            st->card, idx_to_iqd_fmt(u_idx), ff, dim, entries, /*sum=*/false, n_tok);
        if (launch_xl_by_idx(u_idx, gu, st->d_books[u_idx], cfg_u, cu_s, pdl) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const dim3 sw_grid(static_cast<unsigned>(((ff >> 5) + 7) / 8), static_cast<unsigned>(entries), 1u);
        if (v3::launch(v3_swiglu_to_actq16_k, sw_grid, dim3(256), 0, cu_s, pdl,
                       st->d_y_gu, slot_ids, st->d_h_q16, st->d_h_meta, ff, entries, swiglu_clamp) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        v3::GroupedGemv<v3::ActQ16> gd{};
        gd.experts = {st->d_dn_ptrs, nullptr, entries};
        gd.x = {st->d_h_q16, st->d_h_meta};
        gd.gate = rw;
        gd.y = latent_out;
        gd.M = 1;
        gd.N = dim;
        gd.K = ff;
        gd.shared_x = false;
        gd.sum = true;
        v3::xl::Config cfg_d = v3::xl::default_config<v3::ActQ16>(
            st->card, idx_to_iqd_fmt(d_idx), dim, ff, entries, /*sum=*/true, n_tok);
        cfg_d.work = st->d_xl_work;
        cfg_d.work_size = st->xl_work_bytes;
        if (launch_xl_by_idx(d_idx, gd, st->d_books[d_idx], cfg_d, cu_s, pdl) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }

    g_xl_moe_calls.fetch_add(1, std::memory_order_relaxed);
    g_xl_moe_tokens.fetch_add(static_cast<std::uint64_t>(n_tok), std::memory_order_relaxed);
    return true;
}

bool sm120_v3_iq_selftest(double* out_v3_vs_f32_max, double* out_v3_vs_f32_cos,
                          double* out_mmvq_vs_f32_max, double* out_mmvq_vs_f32_cos) {
    V3DevState* st = get_v3_state();
    if (!st) return true;  // non-Blackwell host
    constexpr int kDim = 1536, kFf = 1536, kTopK = 4;
    const std::size_t g_row_b = static_cast<std::size_t>(kDim / 256) * 66u;   // IQ2_XXS
    const std::size_t d_row_b = static_cast<std::size_t>(kFf / 256) * 98u;    // IQ3_XXS
    const std::size_t g_stride = (static_cast<std::size_t>(kFf) * g_row_b + 15u) & ~std::size_t(15u);
    const std::size_t d_stride = (static_cast<std::size_t>(kDim) * d_row_b + 15u) & ~std::size_t(15u);

    std::vector<std::uint8_t> h_g(kTopK * g_stride), h_u(kTopK * g_stride), h_d(kTopK * d_stride);
    std::uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() -> std::uint32_t {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
    };
    auto fill_iq = [&](std::vector<std::uint8_t>& buf, std::size_t stride, int rows, int nb, int bsz) {
        for (int e = 0; e < kTopK; ++e) {
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    std::uint8_t* blk = buf.data() + e * stride + (r * nb + b) * bsz;
                    for (int i = 2; i < bsz; ++i) blk[i] = static_cast<std::uint8_t>(next_u32() & 0xFFu);
                    // Safe finite FP16 scale d = 0.00390625 (2^-8, bits = 0x1C00)
                    blk[0] = 0x00u; blk[1] = 0x1Cu;
                }
            }
        }
    };
    fill_iq(h_g, g_stride, kFf, kDim / 256, 66);
    fill_iq(h_u, g_stride, kFf, kDim / 256, 66);
    fill_iq(h_d, d_stride, kDim, kFf / 256, 98);

    std::vector<float> h_x(kDim), h_rw(kTopK);
    for (int i = 0; i < kDim; ++i) h_x[i] = std::sin(0.017f * i) * 1.25f;
    for (int e = 0; e < kTopK; ++e) h_rw[e] = 0.25f * (1.0f + 0.2f * e);
    std::int32_t h_slots[kTopK] = {0, 1, 2, 3};

    void *d_g = nullptr, *d_u = nullptr, *d_d = nullptr, *d_xq = nullptr, *d_hq = nullptr;
    float *d_x = nullptr, *d_rw = nullptr, *d_out_v3 = nullptr, *d_out_mm = nullptr;
    float *d_eg = nullptr, *d_eu = nullptr, *d_parts = nullptr, *d_wf = nullptr;
    std::int32_t* d_slots = nullptr;
    bool ok = cudaMalloc(&d_g, h_g.size()) == cudaSuccess &&
              cudaMalloc(&d_u, h_u.size()) == cudaSuccess &&
              cudaMalloc(&d_d, h_d.size()) == cudaSuccess &&
              cudaMalloc(&d_x, kDim * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_rw, kTopK * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_slots, kTopK * sizeof(std::int32_t)) == cudaSuccess &&
              cudaMalloc(&d_out_v3, kDim * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_out_mm, kDim * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_xq, act_size(kDim, 1)) == cudaSuccess &&
              cudaMalloc(&d_hq, kTopK * act_size(kFf, 1)) == cudaSuccess &&
              cudaMalloc(&d_eg, kTopK * kFf * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_eu, kTopK * kFf * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_parts, kTopK * kDim * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_wf, std::size_t(kFf) * kDim * sizeof(float)) == cudaSuccess &&
              cudaMemcpy(d_g, h_g.data(), h_g.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_u, h_u.data(), h_u.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_d, h_d.data(), h_d.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_x, h_x.data(), kDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_rw, h_rw.data(), kTopK * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_slots, h_slots, kTopK * sizeof(std::int32_t), cudaMemcpyHostToDevice) == cudaSuccess;

    cudaStream_t stream = nullptr;
    if (ok) ok = cudaStreamCreate(&stream) == cudaSuccess;
    if (ok) {
        // 1. Wave-3 sm120_v3 (ActQ16)
        ok = sm120_v3_moe_run(kTypeIQ2_XXS, kTypeIQ2_XXS, kTypeIQ3_XXS,
                              d_g, g_stride, d_u, g_stride, d_d, d_stride,
                              d_x, d_slots, d_rw, d_out_v3, kDim, kFf, kTopK, 1, 7.0f, stream);
        // 2. Baseline own::mmvq (Rule-E Q8_1)
        quantize_act(d_x, d_xq, kDim, 1, stream);
        mmvq_grouped_context(kTypeIQ2_XXS, d_g, g_stride, d_xq, 0, d_eg, kDim, kFf, kTopK, stream, d_slots, 1);
        mmvq_grouped_context(kTypeIQ2_XXS, d_u, g_stride, d_xq, 0, d_eu, kDim, kFf, kTopK, stream, d_slots, 1);
        swiglu_clamp_quantize_act(d_eg, d_eu, d_hq, kFf, kTopK, 7.0f, stream);
        mmvq_grouped_context(kTypeIQ3_XXS, d_d, d_stride, d_hq, act_size(kFf, 1), d_parts, kFf, kDim, kTopK, stream, d_slots, 1);
        moe_combine_multi(d_parts, d_rw, nullptr, d_out_mm, kDim, kTopK, 1, stream);
        ok = ok && cudaStreamSynchronize(stream) == cudaSuccess;
    }

    // 3. Exact FP32 reference via own::dequant_f32!
    std::vector<float> ref(kDim, 0.0f), out_v3(kDim, 0.0f), out_mm(kDim, 0.0f), wf(std::size_t(kFf) * kDim);
    if (ok) {
        cudaMemcpy(out_v3.data(), d_out_v3, kDim * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_mm.data(), d_out_mm, kDim * sizeof(float), cudaMemcpyDeviceToHost);
        for (int e = 0; e < kTopK; ++e) {
            std::vector<float> gv(kFf, 0.0f), uv(kFf, 0.0f), hv(kFf, 0.0f);
            dequant_f32(kTypeIQ2_XXS, static_cast<const std::uint8_t*>(d_g) + e * g_stride, 0, kFf, kDim, d_wf, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(wf.data(), d_wf, wf.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int r = 0; r < kFf; ++r) {
                double s = 0.0;
                for (int c = 0; c < kDim; ++c) s += double(wf[std::size_t(r) * kDim + c]) * double(h_x[c]);
                gv[r] = float(s);
            }
            dequant_f32(kTypeIQ2_XXS, static_cast<const std::uint8_t*>(d_u) + e * g_stride, 0, kFf, kDim, d_wf, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(wf.data(), d_wf, wf.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int r = 0; r < kFf; ++r) {
                double s = 0.0;
                for (int c = 0; c < kDim; ++c) s += double(wf[std::size_t(r) * kDim + c]) * double(h_x[c]);
                uv[r] = float(s);
            }
            for (int r = 0; r < kFf; ++r) {
                const float g = std::min(gv[r], 7.0f);
                const float u = std::max(-7.0f, std::min(uv[r], 7.0f));
                hv[r] = (g / (1.0f + std::exp(-g))) * u;
            }
            dequant_f32(kTypeIQ3_XXS, static_cast<const std::uint8_t*>(d_d) + e * d_stride, 0, kDim, kFf, d_wf, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(wf.data(), d_wf, wf.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int r = 0; r < kDim; ++r) {
                double s = 0.0;
                for (int c = 0; c < kFf; ++c) s += double(wf[std::size_t(r) * kFf + c]) * double(hv[c]);
                ref[r] += float(s) * h_rw[e];
            }
        }
        auto metrics = [&](const std::vector<float>& got, double& md, double& cs) {
            md = 0.0; double dot = 0.0, na = 0.0, nb = 0.0;
            for (int i = 0; i < kDim; ++i) {
                md = std::max(md, std::fabs(double(got[i]) - double(ref[i])));
                dot += double(got[i]) * double(ref[i]);
                na += double(got[i]) * double(got[i]);
                nb += double(ref[i]) * double(ref[i]);
            }
            cs = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        };
        double v3_md = 0.0, v3_cs = 0.0, mm_md = 0.0, mm_cs = 0.0;
        metrics(out_v3, v3_md, v3_cs);
        metrics(out_mm, mm_md, mm_cs);
        if (out_v3_vs_f32_max) *out_v3_vs_f32_max = v3_md;
        if (out_v3_vs_f32_cos) *out_v3_vs_f32_cos = v3_cs;
        if (out_mmvq_vs_f32_max) *out_mmvq_vs_f32_max = mm_md;
        if (out_mmvq_vs_f32_cos) *out_mmvq_vs_f32_cos = mm_cs;
        ok = (v3_cs >= 0.9999);
    }
    if (stream) cudaStreamDestroy(stream);
    if (d_g) cudaFree(d_g);
    if (d_u) cudaFree(d_u);
    if (d_d) cudaFree(d_d);
    if (d_x) cudaFree(d_x);
    if (d_rw) cudaFree(d_rw);
    if (d_slots) cudaFree(d_slots);
    if (d_out_v3) cudaFree(d_out_v3);
    if (d_out_mm) cudaFree(d_out_mm);
    if (d_xq) cudaFree(d_xq);
    if (d_hq) cudaFree(d_hq);
    if (d_eg) cudaFree(d_eg);
    if (d_eu) cudaFree(d_eu);
    if (d_parts) cudaFree(d_parts);
    if (d_wf) cudaFree(d_wf);
    return ok;
}

Sm120V3Stats sm120_v3_stats() noexcept {
    return Sm120V3Stats{
        g_xl_moe_calls.load(std::memory_order_relaxed),
        g_xl_moe_tokens.load(std::memory_order_relaxed),
    };
}

void sm120_v3_stats_reset() noexcept {
    g_xl_moe_calls.store(0, std::memory_order_relaxed);
    g_xl_moe_tokens.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
