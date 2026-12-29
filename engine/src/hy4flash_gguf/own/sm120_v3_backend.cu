// Cleanroom isolated Blackwell Wave-3 (`sm120_v3/xl_sm120.cuh`) MoE backend for Hy4.1-Flash.
// Compiled exclusively for Blackwell `sm_120a` / `sm_121a` inside `strata_hy4_flash_sm120`.
// Zero ODR overlap with Wave-2 `sm120/` (isolated namespace `strata::cuda::sm120_v3`).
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
#include <cstdio>
#include <cstdlib>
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

    // Graph-capturable pre-allocated scratch (< 10 MiB total!)
    const std::uint8_t** d_gu_ptrs = nullptr;  // [256] interleaved [g0, u0, g1, u1, ...] OR split [g0..gN | u0..uN]
    const std::uint8_t** d_dn_ptrs = nullptr;  // [128]
    std::int16_t* d_x_q16 = nullptr;           // [8 * 4096]
    v3::Q81Meta* d_x_meta = nullptr;           // [8 * 128]
    float* d_y_gu = nullptr;                   // [256 * 4096]
    std::int16_t* d_h_q16 = nullptr;           // [128 * 4096]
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

    // Never allocate during stream capture!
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

    // Register all 6 IQ codebooks directly from Strata's verified cleanroom quant tables.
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
                     "HY4_FLASH_SM120_V3_XL active: dev=%d sm=%d tier=%s vram=%dGB gb10=%d work_mib=%.2f\n",
                     dev, st.card.sm_count,
                     st.card.tier == v3::Tier::BW_BIG ? "BW_BIG"
                         : (st.card.tier == v3::Tier::BW_MID ? "BW_MID" : "BW_SMALL"),
                     st.card.vram_gb, st.card.is_gb10 ? 1 : 0,
                     static_cast<double>(st.xl_work_bytes) / (1024.0 * 1024.0));
    }
    st.state.store(1, std::memory_order_release);
    return &st;
}

// Quantize FP32 `routed_in[n_tok, dim]` -> ActQ16 AND build expert weight pointer tables in 1 launch.
__global__ void __launch_bounds__(256) v3_prep_moe_actq16_k(
    const float* __restrict__ routed_in,
    std::int16_t* __restrict__ x_q16,
    v3::Q81Meta* __restrict__ x_meta,
    const std::uint8_t* __restrict__ gate_base, std::size_t gate_stride,
    const std::uint8_t* __restrict__ up_base, std::size_t up_stride,
    const std::uint8_t* __restrict__ down_base, std::size_t down_stride,
    const std::int32_t* __restrict__ slot_ids,
    const std::uint8_t** __restrict__ gu_ptrs,
    const std::uint8_t** __restrict__ dn_ptrs,
    int dim, int n_tok, int entries, bool paired_gu) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // 1. Build pointer tables for Gate, Up, and Down (entries <= 128).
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

    // 2. Quantize each 32-element block of routed_in[0..n_tok-1, 0..dim-1] to ActQ16 (1e-5 rounding error!).
    const int nb = dim >> 5;
    const int total_blks = n_tok * nb;
    if (warp < total_blks) {
        const int tok = warp / nb;
        const int b = warp - tok * nb;
        const int col = (b << 5) + lane;
        const float v = __ldg(routed_in + static_cast<std::size_t>(tok) * dim + col);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float inv = amax > 0.0f ? (32767.0f / amax) : 0.0f;
        const int q = max(-32767, min(32767, v3::round_to_int(v * inv)));
        x_q16[static_cast<std::size_t>(tok) * dim + col] = static_cast<std::int16_t>(q);
        int sum_q = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
        if (lane == 0) {
            x_meta[warp] = v3::Q81Meta{amax > 0.0f ? (amax * (1.0f / 32767.0f)) : 0.0f, sum_q};
        }
    }
}

// Clamped SwiGLU + ActQ16 quantize from either interleaved [entry][2*ff] (paired_gu) or split [entries, ff] + [entries, ff].
__global__ void __launch_bounds__(256) v3_swiglu_to_actq16_k(
    const float* __restrict__ y_gu,
    const std::int32_t* __restrict__ slot_ids,
    std::int16_t* __restrict__ h_q16,
    v3::Q81Meta* __restrict__ h_meta,
    int ff, int entries, float limit, bool paired_gu) {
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

    const float* g_ptr = paired_gu ? (y_gu + static_cast<std::size_t>(2 * e) * ff)
                                   : (y_gu + static_cast<std::size_t>(e) * ff);
    const float* u_ptr = paired_gu ? (y_gu + static_cast<std::size_t>(2 * e + 1) * ff)
                                   : (y_gu + static_cast<std::size_t>(entries + e) * ff);
    float gv = __ldg(g_ptr + col);
    float uv = __ldg(u_ptr + col);
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fmaxf(fminf(uv, limit), -limit);
    }
    const float h = __fmul_rn(__fdividef(gv, 1.0f + __expf(-gv)), uv);

    float amax = fabsf(h);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float inv = amax > 0.0f ? (32767.0f / amax) : 0.0f;
    const int q = max(-32767, min(32767, v3::round_to_int(h * inv)));
    h_q16[out_off] = static_cast<std::int16_t>(q);
    int sum_q = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
    if (lane == 0) {
        h_meta[static_cast<std::size_t>(e) * nb + blk] =
            v3::Q81Meta{amax > 0.0f ? (amax * (1.0f / 32767.0f)) : 0.0f, sum_q};
    }
}

cudaError_t launch_xl_by_idx(int book_idx, const v3::GroupedGemv<v3::ActQ16>& g,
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
        return v == nullptr || std::atoi(v) != 0;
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

    // 1. Quantize routed_in[n_tok, dim] -> ActQ16 and assemble expert pointer arrays.
    const int prep_warps = std::max(n_tok * (dim >> 5), (entries + 31) >> 5);
    const unsigned prep_grid = static_cast<unsigned>((prep_warps + 7) / 8);
    v3_prep_moe_actq16_k<<<prep_grid, 256, 0, cu_s>>>(
        routed_in, st->d_x_q16, st->d_x_meta,
        static_cast<const std::uint8_t*>(gate_base), gate_stride,
        static_cast<const std::uint8_t*>(up_base), up_stride,
        static_cast<const std::uint8_t*>(down_base), down_stride,
        slot_ids, st->d_gu_ptrs, st->d_dn_ptrs, dim, n_tok, entries, paired_gu);
    if (cudaGetLastError() != cudaSuccess) return false;

    // 2. Gate + Up projections via Wave-3 xl_sm120.cuh (ActQ16, direct loads!).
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
    }

    // 3. Clamped SwiGLU + ActQ16 quantize.
    const dim3 sw_grid(static_cast<unsigned>(((ff >> 5) + 7) / 8), static_cast<unsigned>(entries), 1u);
    v3_swiglu_to_actq16_k<<<sw_grid, 256, 0, cu_s>>>(
        st->d_y_gu, slot_ids, st->d_h_q16, st->d_h_meta, ff, entries, swiglu_clamp, paired_gu);
    if (cudaGetLastError() != cudaSuccess) return false;

    // 4. Down + fused weighted routing combine (`sum = true`) directly into `latent_out[n_tok, dim]`!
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

    g_xl_moe_calls.fetch_add(1, std::memory_order_relaxed);
    g_xl_moe_tokens.fetch_add(static_cast<std::uint64_t>(n_tok), std::memory_order_relaxed);
    return true;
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
