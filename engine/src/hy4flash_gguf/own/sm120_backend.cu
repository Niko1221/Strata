// Cleanroom Blackwell (sm_120a) Wave-2 backend for hy4flash_gguf.
// Wires strata/cuda/sm120/hy41_sm120.cuh (dense_sm120, iq_sm120, q4_sm120) with:
//   - Verified Strata GGUF codebooks & Wave-0 even-level IQ guardrails
//   - Zero-host-sync, CUDA-graph-capturable planar own::act_format -> sm120::ActQ81 + ExpertList adapter
//   - Strict M=1 vs M=4 bit-exactness preservation for lossless DFly2.1 speculative decoding

#include "own/sm120_backend.hpp"
#include "own/act_quant.cuh"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

#include "strata/cuda/sm120/hy41_sm120.cuh"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace strata_hy4_sm120_tab {
#include "strata/quant/strata-quant-common.h"
}  // namespace strata_hy4_sm120_tab

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace strata::hy4_flash::own {
namespace {

namespace sm = strata::cuda::sm120;

// Compile-time Wave 0 safety guardrail check: verify even-level IQ classification
static_assert(sm::models::is_even_level_iq(sm::WeightFormat::IQ2_XXS), "IQ2_XXS must be flagged even-level");
static_assert(sm::models::is_even_level_iq(sm::WeightFormat::IQ2_XS),  "IQ2_XS must be flagged even-level");
static_assert(sm::models::is_even_level_iq(sm::WeightFormat::IQ2_S),   "IQ2_S must be flagged even-level");
static_assert(sm::models::is_even_level_iq(sm::WeightFormat::IQ3_XXS), "IQ3_XXS must be flagged even-level");

constexpr int kMaxDevs = 16;
constexpr int kMaxGroups = 128;
constexpr int kMaxK = 16384;
constexpr int kMaxColsScratch = 8;

struct DevState {
    std::atomic<int> state{0};  // 0=uninit, 1=ready, -1=unavailable
    sm::models::Device dev{};
    // Pre-allocated, graph-capturable adapter buffers
    const std::uint8_t** d_ptrs = nullptr;  // [kMaxGroups]
    std::int32_t* d_ids = nullptr;          // [kMaxGroups]
    std::int8_t* d_q8 = nullptr;            // [kMaxGroups * 4096] (repacked int8 for non-shared x_stride)
    sm::Q81Meta* d_meta = nullptr;          // [kMaxGroups * (4096 / 32)] or [kMaxColsScratch * (kMaxK / 32)]
    std::size_t q8_cap = 0;
    std::size_t meta_cap = 0;
};

DevState g_devs[kMaxDevs];
std::mutex g_init_mtx;

bool aligned16(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}

bool env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
}

bool env_flag_default_off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}

bool sm120_pdl_enabled() {
    static const bool on = env_flag_default_on("STRATA_HY4_FLASH_SM120_PDL");
    return on;
}

bool sm120_q8_f32_enabled() {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_Q8_F32");
    return on && sm120_dense_enabled();
}

bool sm120_bf16_only_enabled() {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_BF16_ONLY");
    return on;
}

bool is_device_blackwell(int dev) {
    if (dev < 0 || dev >= kMaxDevs) return false;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    return p.major >= 12;
}

DevState* get_dev_state() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return nullptr;
    DevState& st = g_devs[dev];
    const int cur = st.state.load(std::memory_order_acquire);
    if (cur == 1) return &st;
    if (cur == -1) return nullptr;

    // Never allocate during stream capture! Callers invoke sm120_prepare_device() beforehand.
    cudaStreamCaptureStatus cap{};
    if (cudaStreamIsCapturing(nullptr, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(g_init_mtx);
    if (st.state.load(std::memory_order_relaxed) != 0) {
        return st.state.load(std::memory_order_relaxed) == 1 ? &st : nullptr;
    }
    if (!is_device_blackwell(dev)) {
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }
    if (sm::models::init_device(&st.dev, dev) != cudaSuccess) {
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }

    // Unpack Strata's real GGUF codebooks into flat magnitude arrays & register with verified Wave 0 units.
    std::vector<std::uint8_t> m_iq2xxs(256 * 8), m_iq2xs(512 * 8), m_iq2s(1024 * 8);
    std::vector<std::uint8_t> m_iq3xxs(256 * 4), m_iq3s(512 * 4);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 8; ++j)
            m_iq2xxs[c * 8 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_tab::iq2xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 8; ++j)
            m_iq2xs[c * 8 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_tab::iq2xs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 1024; ++c)
        for (int j = 0; j < 8; ++j)
            m_iq2s[c * 8 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_tab::iq2s_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 4; ++j)
            m_iq3xxs[c * 4 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_tab::iq3xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 4; ++j)
            m_iq3s[c * 4 + j] = static_cast<std::uint8_t>((strata_hy4_sm120_tab::iq3s_grid[c] >> (8 * j)) & 0xFFu);

    bool ok =
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_XXS, m_iq2xxs.data(), 256, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_XS,  m_iq2xs.data(),  512, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_S,   m_iq2s.data(),  1024, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ3_XXS, m_iq3xxs.data(), 256, 4, 0.25f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ3_S,   m_iq3s.data(),   512, 4, 1.0f) == cudaSuccess &&
        sm::models::register_levels(&st.dev, strata_hy4_sm120_tab::kvalues_iq4nl) == cudaSuccess;

    // Runtime Wave 0 guardrail assertion: even-level formats never allowed on Wave 1
    if (ok) {
        ok = !sm::models::wave1_can_decode(st.dev, sm::WeightFormat::IQ2_XXS) &&
             !sm::models::wave1_can_decode(st.dev, sm::WeightFormat::IQ2_XS) &&
             !sm::models::wave1_can_decode(st.dev, sm::WeightFormat::IQ2_S) &&
             !sm::models::wave1_can_decode(st.dev, sm::WeightFormat::IQ3_XXS);
    }

    const std::size_t q8_bytes = std::max<std::size_t>(
        static_cast<std::size_t>(kMaxGroups) * 4096u,
        static_cast<std::size_t>(kMaxColsScratch) * static_cast<std::size_t>(kMaxK));
    const std::size_t meta_elems = std::max<std::size_t>(
        static_cast<std::size_t>(kMaxGroups) * (4096u / 32u),
        static_cast<std::size_t>(kMaxColsScratch) * (static_cast<std::size_t>(kMaxK) / 32u));

    if (ok) {
        ok = cudaMalloc(&st.d_ptrs, static_cast<std::size_t>(kMaxGroups) * sizeof(const std::uint8_t*)) == cudaSuccess &&
             cudaMalloc(&st.d_ids, static_cast<std::size_t>(kMaxGroups) * sizeof(std::int32_t)) == cudaSuccess &&
             cudaMalloc(&st.d_q8, q8_bytes) == cudaSuccess &&
             cudaMalloc(&st.d_meta, meta_elems * sizeof(sm::Q81Meta)) == cudaSuccess;
        if (ok) {
            st.q8_cap = q8_bytes;
            st.meta_cap = meta_elems;
        }
    }

    if (!ok) {
        if (st.d_ptrs) { cudaFree(st.d_ptrs); st.d_ptrs = nullptr; }
        if (st.d_ids)  { cudaFree(st.d_ids);  st.d_ids = nullptr; }
        if (st.d_q8)   { cudaFree(st.d_q8);   st.d_q8 = nullptr; }
        if (st.d_meta) { cudaFree(st.d_meta); st.d_meta = nullptr; }
        sm::models::release_device(&st.dev);
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }

    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) {
        std::fprintf(stderr,
                     "HY4_FLASH_SM120 active: dev=%d sm=%d tier=%s vram=%dGB (dense=%d moe=%d pdl=%d)\n",
                     dev, st.dev.card.sm_count,
                     st.dev.card.tier == sm::Tier::BW_BIG ? "BW_BIG"
                         : (st.dev.card.tier == sm::Tier::BW_MID ? "BW_MID" : "BW_SMALL"),
                     st.dev.card.vram_gb,
                     sm120_dense_enabled() ? 1 : 0,
                     sm120_moe_enabled() ? 1 : 0,
                     sm120_pdl_enabled() ? 1 : 0);
    }
    st.state.store(1, std::memory_order_release);
    return &st;
}

// ============================================================================
// Planar own::act_format -> sm120::ActQ81 + ExpertList adapter kernels
// ============================================================================

/// Convert `ncols` columns of own::act_format (stride `act_row_size(K)`) into contiguous sm120::ActQ81.
/// When ncols == 1, `dst_q` may be nullptr (caller reads `src` directly as int8_t[K], zero copy!).
__global__ void __launch_bounds__(256) own_to_sm120_act_k(
    const char* __restrict__ src, std::size_t src_stride,
    std::int8_t* __restrict__ dst_q, sm::Q81Meta* __restrict__ dst_meta,
    int K, std::size_t dsz, int ncols, bool copy_q, bool need_sum) {
    const int nb = K >> 5;
    const int total_m = ncols * nb;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total_m;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        const int c = i / nb;
        const int b = i - c * nb;
        const char* col = src + static_cast<std::size_t>(c) * src_stride;
        const float d = reinterpret_cast<const float*>(col + K)[b];
        std::int32_t sum_q = 0;
        if (need_sum && d != 0.0f) {
            const float s = reinterpret_cast<const float*>(col + K + dsz)[b];
            sum_q = static_cast<std::int32_t>(__float2int_rn(__fdiv_rn(s, d)));
        }
        dst_meta[i] = sm::Q81Meta{d, sum_q};
    }
    if (copy_q && dst_q != nullptr) {
        const int k16 = K >> 4;
        const int total_q = ncols * k16;
        for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total_q;
             i += static_cast<int>(gridDim.x * blockDim.x)) {
            const int c = i / k16;
            const int q16 = i - c * k16;
            const char* col = src + static_cast<std::size_t>(c) * src_stride;
            reinterpret_cast<int4*>(dst_q)[i] = reinterpret_cast<const int4*>(col)[q16];
        }
    }
}

/// Fused ExpertList builder + planar own::act_format -> sm120::ActQ81 adapter for routed MoE.
/// Handles shared_x (x_stride == 0 -> meta only, zero copy of q!) and per-expert x (x_stride > 0).
__global__ void __launch_bounds__(256) own_prep_moe_k(
    const std::uint8_t* __restrict__ base, std::size_t w_stride,
    const std::int32_t* __restrict__ w_index,
    const std::uint8_t** __restrict__ out_ptrs, std::int32_t* __restrict__ out_ids,
    int n_group,
    const char* __restrict__ x_src, std::size_t x_stride,
    std::int8_t* __restrict__ dst_q, sm::Q81Meta* __restrict__ dst_meta,
    int K, std::size_t dsz, bool shared_x, bool need_sum) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride_t = static_cast<int>(gridDim.x * blockDim.x);

    for (int g = tid; g < n_group; g += stride_t) {
        const std::int32_t slot = w_index ? w_index[g] : g;
        if (slot >= 0) {
            out_ptrs[g] = base + static_cast<std::size_t>(slot) * w_stride;
            out_ids[g] = g;
        } else {
            out_ptrs[g] = base;
            out_ids[g] = -1;
        }
    }

    const int nb = K >> 5;
    const int n_act = shared_x ? 1 : n_group;
    const int total_m = n_act * nb;
    for (int i = tid; i < total_m; i += stride_t) {
        const int c = i / nb;
        const int b = i - c * nb;
        const char* col = x_src + static_cast<std::size_t>(c) * x_stride;
        const float d = reinterpret_cast<const float*>(col + K)[b];
        std::int32_t sum_q = 0;
        if (need_sum && d != 0.0f) {
            const float s = reinterpret_cast<const float*>(col + K + dsz)[b];
            sum_q = static_cast<std::int32_t>(__float2int_rn(__fdiv_rn(s, d)));
        }
        dst_meta[i] = sm::Q81Meta{d, sum_q};
    }

    if (!shared_x && dst_q != nullptr) {
        const int k16 = K >> 4;
        const int total_q = n_group * k16;
        for (int i = tid; i < total_q; i += stride_t) {
            const int c = i / k16;
            const int q16 = i - c * k16;
            const char* col = x_src + static_cast<std::size_t>(c) * x_stride;
            reinterpret_cast<int4*>(dst_q)[i] = reinterpret_cast<const int4*>(col)[q16];
        }
    }
}

/// Launch a dense_sm120 matrix product with M=1 bit-exactness across arbitrary ncols (1..8).
/// For ncols == 1: single M=1 launch.
/// For ncols == 4 or 8: uses single M=4/8 launch ONLY if default_config matches M=1's (split, lane_rows, plain),
/// otherwise loops M=1 per column so DFly2.1 verify windows remain 100% 0-ULP bit-exact with plain decode!
template <sm::dense::Fmt F, class Act>
bool run_dense_exact(const DevState& st, const std::uint8_t* w, Act x_base, std::size_t x_col_elem_stride,
                     const sm::Q81Meta* meta_base, std::size_t meta_col_stride,
                     float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const bool pdl = sm120_pdl_enabled();
    const sm::dense::Config cfg1 = sm::dense::default_config<Act>(st.dev.card, F, 1, n_out, n_in, 1, false);
    if (ncols == 1) {
        sm::GroupedGemv<Act> g{};
        g.experts.count = 1;
        g.dense = w;
        g.x = x_base;
        g.y = y;
        g.M = 1;
        g.N = n_out;
        g.K = n_in;
        g.shared_x = true;
        g.sum = false;
        return sm::dense::launch_as<F, Act>(g, cfg1, s, pdl) == cudaSuccess;
    }
    if (ncols == 4) {
        const sm::dense::Config cfgm = sm::dense::default_config<Act>(st.dev.card, F, ncols, n_out, n_in, 1, false);
        // Plain mode always uses split=1, lane_rows=1 (identical 32-lane K-reduction when ahead matches).
        // Non-plain mode is 0-ULP identical across M when split, lane_rows, and ahead match.
        const bool same_order = (cfgm.ahead == cfg1.ahead) &&
                                ((cfgm.plain && cfg1.plain) ||
                                 (!cfgm.plain && !cfg1.plain && cfgm.split == cfg1.split && cfgm.lane_rows == cfg1.lane_rows));
        if (same_order) {
            sm::GroupedGemv<Act> g{};
            g.experts.count = 1;
            g.dense = w;
            g.x = x_base;
            g.y = y;
            g.M = ncols;
            g.N = n_out;
            g.K = n_in;
            g.shared_x = true;
            g.sum = false;
            if (sm::dense::launch_as<F, Act>(g, cfgm, s, pdl) == cudaSuccess) return true;
        }
        // Fallback: try M=4 with cfg1's exact config.
        sm::GroupedGemv<Act> g{};
        g.experts.count = 1;
        g.dense = w;
        g.x = x_base;
        g.y = y;
        g.M = ncols;
        g.N = n_out;
        g.K = n_in;
        g.shared_x = true;
        g.sum = false;
        if (sm::dense::launch_as<F, Act>(g, cfg1, s, pdl) == cudaSuccess) return true;
        (void) cudaGetLastError();
    }
    for (int c = 0; c < ncols; ++c) {
        sm::GroupedGemv<Act> g{};
        g.experts.count = 1;
        g.dense = w;
        if constexpr (std::is_same<Act, sm::ActF32>::value) {
            g.x = sm::ActF32{x_base.x + static_cast<std::size_t>(c) * x_col_elem_stride};
        } else {
            g.x = sm::ActQ81{x_base.q + static_cast<std::size_t>(c) * x_col_elem_stride,
                             meta_base + static_cast<std::size_t>(c) * meta_col_stride};
        }
        g.y = y + static_cast<std::size_t>(c) * static_cast<std::size_t>(n_out);
        g.M = 1;
        g.N = n_out;
        g.K = n_in;
        g.shared_x = true;
        g.sum = false;
        if (sm::dense::launch_as<F, Act>(g, cfg1, s, pdl) != cudaSuccess) return false;
    }
    return true;
}

}  // namespace

bool sm120_enabled() noexcept {
    static const bool env_on = env_flag_default_on("STRATA_HY4_FLASH_SM120");
    if (!env_on) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return false;
    const int s = g_devs[dev].state.load(std::memory_order_acquire);
    if (s == 1) return true;
    if (s == -1) return false;
    return is_device_blackwell(dev);
}

bool sm120_dense_enabled() noexcept {
    static const bool on = env_flag_default_on("STRATA_HY4_FLASH_SM120_DENSE");
    return on && sm120_enabled();
}

bool sm120_moe_enabled() noexcept {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_MOE");
    return on && sm120_enabled();
}

bool sm120_moe_gu_enabled() noexcept {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_MOE_GU");
    return on && sm120_moe_enabled();
}

void sm120_prepare_device() {
    if (!sm120_enabled()) return;
    (void) get_dev_state();
}

bool sm120_bf16_gemv(const float* x, const std::uint16_t* w, float* y,
                     int n_in, int n_out, int ncols, void* stream) {
    if (!sm120_dense_enabled() || !x || !w || !y || !stream) return false;
    if (ncols < 1 || n_in < 256 || (n_in & 255) != 0 || n_out < 1) return false;
    if (!aligned16(w) || !aligned16(x)) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int take = std::min(4, ncols - c0);
        if (!run_dense_exact<sm::dense::Fmt::BF16, sm::ActF32>(
                *st, reinterpret_cast<const std::uint8_t*>(w),
                sm::ActF32{x + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_in)},
                static_cast<std::size_t>(n_in), nullptr, 0,
                y + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_out),
                n_in, n_out, take, s))
            return false;
    }
    return true;
}

bool sm120_dense_q8_f32(const void* w, const float* x, float* y,
                        int n_in, int n_out, int ncols, void* stream) {
    if (!sm120_q8_f32_enabled() || sm120_bf16_only_enabled() || !x || !w || !y || !stream) return false;
    if (ncols < 1 || n_in < 256 || (n_in & 255) != 0 || n_out < 1) return false;
    if (!aligned16(w) || !aligned16(x)) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int take = std::min(4, ncols - c0);
        if (!run_dense_exact<sm::dense::Fmt::Q8_0, sm::ActF32>(
                *st, static_cast<const std::uint8_t*>(w),
                sm::ActF32{x + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_in)},
                static_cast<std::size_t>(n_in), nullptr, 0,
                y + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_out),
                n_in, n_out, take, s))
            return false;
    }
    return true;
}

bool sm120_dense_f32(const float* w, const float* x, float* y,
                     int n_in, int n_out, int ncols, void* stream) {
    static const bool router_on = env_flag_default_off("STRATA_HY4_FLASH_SM120_ROUTER");
    if (!sm120_dense_enabled() || !router_on || sm120_bf16_only_enabled() || !x || !w || !y || !stream) return false;
    if (ncols < 1 || ncols > kMaxColsScratch || n_in < 256 || (n_in & 255) != 0 || n_out < 1) return false;
    if (!aligned16(w) || !aligned16(x)) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    return run_dense_exact<sm::dense::Fmt::F32, sm::ActF32>(
        *st, reinterpret_cast<const std::uint8_t*>(w), sm::ActF32{x}, static_cast<std::size_t>(n_in),
        nullptr, 0, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream));
}

bool sm120_dense_q8_act(int type, const void* w, const void* x_own_q8, float* y,
                        int n_in, int n_out, int ncols, void* stream) {
    if (!sm120_dense_enabled() || sm120_bf16_only_enabled() || !w || !x_own_q8 || !y || !stream) return false;
    if (type != kTypeQ8_0 && type != kTypeQ6_K && type != kTypeIQ4_XS) return false;
    if (ncols < 1 || n_in < 256 || (n_in & 255) != 0 || n_in > kMaxK || n_out < 1) return false;
    // Route only large DRAM-bound dense matrices (>= 16M elements, e.g. attn_gate/attn_o/q_b_swa/dense_ffn/engram_kv/dfly_mlp)
    // through dense_sm120 so small matrices (q_a/kv_a_mqa/latent_down/up) avoid the own_to_sm120_act_k launch overhead
    // and preserve mmvq_dual_q8 0-ULP parity between M=1 and M=4!
    static const std::int64_t min_elems = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SM120_MIN_ELEMS");
        return v != nullptr ? std::atoll(v) : (16LL << 20);
    }();
    if (static_cast<std::int64_t>(n_in) * static_cast<std::int64_t>(n_out) < min_elems) return false;
    if (!aligned16(w) || !aligned16(x_own_q8)) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    const std::size_t nb = static_cast<std::size_t>(n_in >> 5);
    const std::size_t row_b = act_row_size(n_in);
    const auto s = static_cast<cudaStream_t>(stream);

    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int take = std::min(4, ncols - c0);
        if (static_cast<std::size_t>(take) * nb > st->meta_cap) return false;
        if (take > 1 && static_cast<std::size_t>(take) * static_cast<std::size_t>(n_in) > st->q8_cap) return false;
        const char* x_slice = static_cast<const char*>(x_own_q8) + static_cast<std::size_t>(c0) * row_b;
        float* y_slice = y + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_out);
        const bool copy_q = (take > 1);
        const int work = copy_q ? std::max(take * (n_in >> 4), static_cast<int>(take * nb)) : static_cast<int>(take * nb);
        const unsigned grid = static_cast<unsigned>(std::max(1, (work + 255) / 256));
        own_to_sm120_act_k<<<grid, 256, 0, s>>>(
            x_slice, row_b, copy_q ? st->d_q8 : nullptr, st->d_meta,
            n_in, row_dsz(n_in), take, copy_q, /*need_sum=*/false);

        const std::int8_t* q_ptr = copy_q ? st->d_q8 : reinterpret_cast<const std::int8_t*>(x_slice);
        const sm::ActQ81 act{q_ptr, st->d_meta};
        if (type == kTypeQ8_0) {
            if (!run_dense_exact<sm::dense::Fmt::Q8_0, sm::ActQ81>(
                    *st, static_cast<const std::uint8_t*>(w), act, static_cast<std::size_t>(n_in),
                    st->d_meta, nb, y_slice, n_in, n_out, take, s))
                return false;
        } else if (type == kTypeQ6_K) {
            if (!run_dense_exact<sm::dense::Fmt::Q6_K, sm::ActQ81>(
                    *st, static_cast<const std::uint8_t*>(w), act, static_cast<std::size_t>(n_in),
                    st->d_meta, nb, y_slice, n_in, n_out, take, s))
                return false;
        } else {
            const bool pdl = sm120_pdl_enabled();
            sm::dense::Config cfg1 = sm::dense::default_config<sm::ActQ81>(
                st->dev.card, sm::dense::Fmt::IQ4_XS, 1, n_out, n_in, 1, false);
            sm::dense::set_levels(cfg1, st->dev.levels);
            for (int c = 0; c < take; ++c) {
                sm::GroupedGemv<sm::ActQ81> g{};
                g.experts.count = 1;
                g.dense = static_cast<const std::uint8_t*>(w);
                g.x = sm::ActQ81{q_ptr + static_cast<std::size_t>(c) * static_cast<std::size_t>(n_in),
                                 st->d_meta + static_cast<std::size_t>(c) * nb};
                g.y = y_slice + static_cast<std::size_t>(c) * static_cast<std::size_t>(n_out);
                g.M = 1; g.N = n_out; g.K = n_in; g.shared_x = true; g.sum = false;
                if (sm::dense::launch_as<sm::dense::Fmt::IQ4_XS, sm::ActQ81>(g, cfg1, s, pdl) != cudaSuccess)
                    return false;
            }
        }
    }
    return true;
}

bool sm120_moe_grouped(int type, const void* weights, std::size_t w_stride,
                       const void* x_own_q8, std::size_t x_stride, float* y,
                       int n_in, int n_out, int n_group, const std::int32_t* w_index,
                       void* stream) {
    if (!sm120_moe_enabled() || !weights || !x_own_q8 || !y || !stream) return false;
    if (n_group < 1 || n_group > kMaxGroups || n_in < 256 || (n_in & 255) != 0 || n_out < 1) return false;
    if (!aligned16(weights) || (w_stride & 15u) != 0 || !aligned16(x_own_q8)) return false;

    const bool is_iq = (type == kTypeIQ2_XXS || type == kTypeIQ2_XS || type == kTypeIQ2_S ||
                        type == kTypeIQ3_XXS || type == kTypeIQ3_S || type == kTypeIQ4_XS);
    const bool is_q4 = (type == kTypeQ4_K);
    const bool is_dense = (type == kTypeQ6_K || type == kTypeQ8_0);
    if (!is_iq && !is_q4 && !is_dense) return false;

    DevState* st = get_dev_state();
    if (!st) return false;

    const bool shared_x = (x_stride == 0);
    const std::size_t nb = static_cast<std::size_t>(n_in >> 5);
    const std::size_t n_act = shared_x ? 1u : static_cast<std::size_t>(n_group);
    if (n_act * nb > st->meta_cap) return false;
    if (!shared_x && n_act * static_cast<std::size_t>(n_in) > st->q8_cap) return false;

    const auto s = static_cast<cudaStream_t>(stream);
    const int work = std::max(n_group, shared_x ? static_cast<int>(nb) : (n_group * (n_in >> 4)));
    const unsigned grid = static_cast<unsigned>(std::max(1, (work + 255) / 256));
    own_prep_moe_k<<<grid, 256, 0, s>>>(
        static_cast<const std::uint8_t*>(weights), w_stride, w_index,
        st->d_ptrs, st->d_ids, n_group,
        static_cast<const char*>(x_own_q8), x_stride,
        shared_x ? nullptr : st->d_q8, st->d_meta,
        n_in, row_dsz(n_in), shared_x, /*need_sum=*/is_q4);

    sm::GroupedGemv<sm::ActQ81> g{};
    g.experts = sm::ExpertList{st->d_ptrs, st->d_ids, n_group};
    g.dense = nullptr;
    g.x = sm::ActQ81{shared_x ? static_cast<const std::int8_t*>(x_own_q8) : st->d_q8, st->d_meta};
    g.gate = nullptr;
    g.y = y;
    g.M = 1;
    g.N = n_out;
    g.K = n_in;
    g.shared_x = shared_x;
    g.sum = false;
    const bool pdl = sm120_pdl_enabled();

    if (is_iq) {
        auto launch_iq = [&](sm::WeightFormat wf, sm::iq::Format iqf) -> bool {
            const sm::iq::Book& book = st->dev.book[static_cast<int>(wf)];
            const sm::iq::Config cfg = sm::iq::default_config(st->dev.card, book, 1, n_out, n_in, n_group, false, false);
            if (iqf == sm::iq::Format::kIQ2_XXS) return sm::iq::launch_as<sm::iq::Format::kIQ2_XXS>(g, cfg, s, pdl) == cudaSuccess;
            if (iqf == sm::iq::Format::kIQ2_XS)  return sm::iq::launch_as<sm::iq::Format::kIQ2_XS>(g, cfg, s, pdl) == cudaSuccess;
            if (iqf == sm::iq::Format::kIQ2_S)   return sm::iq::launch_as<sm::iq::Format::kIQ2_S>(g, cfg, s, pdl) == cudaSuccess;
            if (iqf == sm::iq::Format::kIQ3_XXS) return sm::iq::launch_as<sm::iq::Format::kIQ3_XXS>(g, cfg, s, pdl) == cudaSuccess;
            if (iqf == sm::iq::Format::kIQ3_S)   return sm::iq::launch_as<sm::iq::Format::kIQ3_S>(g, cfg, s, pdl) == cudaSuccess;
            return sm::iq::launch_as<sm::iq::Format::kIQ4_XS>(g, cfg, s, pdl) == cudaSuccess;
        };
        switch (type) {
            case kTypeIQ2_XXS: return launch_iq(sm::WeightFormat::IQ2_XXS, sm::iq::Format::kIQ2_XXS);
            case kTypeIQ2_XS:  return launch_iq(sm::WeightFormat::IQ2_XS,  sm::iq::Format::kIQ2_XS);
            case kTypeIQ2_S:   return launch_iq(sm::WeightFormat::IQ2_S,   sm::iq::Format::kIQ2_S);
            case kTypeIQ3_XXS: return launch_iq(sm::WeightFormat::IQ3_XXS, sm::iq::Format::kIQ3_XXS);
            case kTypeIQ3_S:   return launch_iq(sm::WeightFormat::IQ3_S,   sm::iq::Format::kIQ3_S);
            case kTypeIQ4_XS:  return launch_iq(sm::WeightFormat::IQ4_XS,  sm::iq::Format::kIQ4_XS);
            default: return false;
        }
    }
    if (is_q4) {
        const sm::q4::Config cfg = sm::q4::default_config<sm::ActQ81>(
            st->dev.card, sm::q4::Format::Q4_K, 1, n_out, n_in, n_group, pdl, false, false, true);
        return sm::q4::launch_as<sm::q4::Format::Q4_K>(g, cfg, s, pdl) == cudaSuccess;
    }
    if (type == kTypeQ6_K) {
        const sm::dense::Config cfg = sm::dense::default_config<sm::ActQ81>(
            st->dev.card, sm::dense::Fmt::Q6_K, 1, n_out, n_in, n_group, false);
        return sm::dense::launch_as<sm::dense::Fmt::Q6_K, sm::ActQ81>(g, cfg, s, pdl) == cudaSuccess;
    }
    if (type == kTypeQ8_0) {
        const sm::dense::Config cfg = sm::dense::default_config<sm::ActQ81>(
            st->dev.card, sm::dense::Fmt::Q8_0, 1, n_out, n_in, n_group, false);
        return sm::dense::launch_as<sm::dense::Fmt::Q8_0, sm::ActQ81>(g, cfg, s, pdl) == cudaSuccess;
    }
    return false;
}

}  // namespace strata::hy4_flash::own
