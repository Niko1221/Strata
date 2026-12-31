// Cleanroom Blackwell (sm_120a) Wave-2 backend for hy4flash_gguf.
// Wires ALL Blackwell Wave-2 headers cleanly into this dedicated 120a TU:
//   - Task 22: table_adapters_v2.hpp (find_bw_{big,mid,small}_tuning_v2 + to_*_v2 adapters)
//   - Tasks 13/16/21b: dense_sm120, iq_sm120, q4_sm120 + contiguous [gate; up] sm120_moe_gu
//   - Tasks 18/18c: kv_fp8_sm120.cuh & kv_fp16_q8_sm120.cuh (MLA + sparse_idx + exact Hy4.1 sinks)
//   - Task 14b: prefill_sm120.cuh (TMA INT8 Tensor Core prefill GEMM)
//   - Task 15: expert_overlap_sm120.cuh (OverlappedMoe partial residency)
//   - Task 20: allreduce_sm120.cuh (Dual-Blackwell fused AllReduce + RMSNorm + Q8_1)
// Preserves Wave-0 even-level IQ guardrails & strict M=1 vs M=4 bit-exactness for lossless DFly2.1.

#include "own/sm120_backend.hpp"
#include "own/act_quant.cuh"
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

#include "strata/cuda/sm120/allreduce_sm120.cuh"
#include "strata/cuda/sm120/expert_overlap_sm120.cuh"
#include "strata/cuda/sm120/hy41_sm120.cuh"
#include "strata/cuda/sm120/kv_fp16_q8_sm120.cuh"
#include "strata/cuda/sm120/kv_fp8_sm120.cuh"
#include "strata/cuda/sm120/prefill_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace strata_hy4_sm120_tab {
#include "strata/quant/strata-quant-common.h"
}  // namespace strata_hy4_sm120_tab

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "strata/kernels/pdl.hpp"

namespace strata::hy4_flash::own {
namespace {

namespace sm = strata::cuda::sm120;

// Compile-time Wave 0 Patch 5 safety guardrail checks
static_assert(sm::models::is_even_level_iq(sm::WeightFormat::IQ2_XXS), "IQ2_XXS must be flagged even-level");
static_assert(sm::models::is_even_level_iq(sm::WeightFormat::IQ2_XS),  "IQ2_XS must be flagged even-level");
static_assert(sm::models::is_even_level_iq(sm::WeightFormat::IQ2_S),   "IQ2_S must be flagged even-level");
static_assert(sm::models::is_even_level_iq(sm::WeightFormat::IQ3_XXS), "IQ3_XXS must be flagged even-level");
static_assert(sm::is_even_level_iq_v2(sm::QuantV2::IQ2_XXS), "v2 IQ2_XXS must be flagged even-level");
static_assert(sm::is_even_level_iq_v2(sm::QuantV2::IQ2_XS),  "v2 IQ2_XS must be flagged even-level");
static_assert(sm::is_even_level_iq_v2(sm::QuantV2::IQ2_S),   "v2 IQ2_S must be flagged even-level");
static_assert(sm::is_even_level_iq_v2(sm::QuantV2::IQ3_XXS), "v2 IQ3_XXS must be flagged even-level");

constexpr int kMaxDevs = 16;
constexpr int kMaxGroups = 128;
constexpr int kMaxK = 16384;
constexpr int kMaxColsScratch = 8;
constexpr int kMaxKvRows = 64 * 16;          // up to 64 heads * 16 tokens
constexpr std::size_t kKvWsFloats = 4194304; // 16 MiB partial workspace (64 heads * 512 * 128 splits)
constexpr int kKvWsMlPairs = kMaxKvRows * 128;
constexpr std::size_t kPrefillProgWords = 262144; // 1 MiB zeroed progress buffer for Task 14b
constexpr int kPrefillMaxM = 2048;

struct DevState {
    std::atomic<int> state{0};  // 0=uninit, 1=ready, -1=unavailable
    sm::models::Device dev{};
    ArchTuning arch_tuning{};
    sm::prefill::Books pf_books{};
    // Pre-allocated, graph-capturable adapter buffers
    const std::uint8_t** d_ptrs = nullptr;  // [kMaxGroups]
    std::int32_t* d_ids = nullptr;          // [kMaxGroups]
    std::int8_t* d_q8 = nullptr;            // [max(kMaxGroups*4096, kMaxColsScratch*kMaxK)]
    sm::Q81Meta* d_meta = nullptr;          // [max(kMaxGroups*128, kMaxColsScratch*(kMaxK/32))]
    std::size_t q8_cap = 0;
    std::size_t meta_cap = 0;
    // Task 18 / 18c MLA KV scratch (graph-capturable)
    float* d_kv_q = nullptr;                // [kMaxKvRows * 576]
    float* d_kv_ws_o = nullptr;             // [kKvWsFloats]
    float2* d_kv_ws_ml = nullptr;           // [kKvWsMlPairs]
    int* d_kv_slot = nullptr;               // [1] device-computed *d_n_kv - n_tok
    // Task 14b prefill scratch
    std::uint32_t* d_pf_progress = nullptr; // [kPrefillProgWords]
    std::int8_t* d_pf_q8 = nullptr;         // [kPrefillMaxM * 1536]
    sm::Q81Meta* d_pf_meta = nullptr;       // [kPrefillMaxM * 48]
    const std::uint8_t** d_pf_ptr = nullptr;// [1]
    std::int32_t* d_pf_id = nullptr;        // [1]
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
    static const int env = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SM120_PDL");
        return v != nullptr ? std::atoi(v) : -1;
    }();
    if (env >= 0) return env != 0;
    // C5: Resident PDL auto-activates inside pdl_scope() when slices.complete on sm_90+!
    return strata::kernels::pdl_scope();
}

bool sm120_q8_act_enabled() {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_Q8");
    return on && sm120_dense_enabled();
}

bool sm120_q8_f32_enabled() {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_Q8_F32");
    return on && sm120_dense_enabled();
}

bool sm120_tables_v2_enabled() {
    static const bool on = env_flag_default_on("STRATA_HY4_FLASH_SM120_TABLES_V2");
    return on;
}

__global__ void sm120_image_probe_k() {}

bool is_device_blackwell(int dev) {
    if (dev < 0 || dev >= kMaxDevs) return false;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    if (!sm120_device_supported(p.major, p.minor, p.integrated != 0)) return false;
    // Also verify this binary actually contains an executable cubin/PTX image for sm120_backend.cu.
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev == dev) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, sm120_image_probe_k) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

// ============================================================================
// Task 22: Tier-dispatched v2 table lookup helper
// ============================================================================
sm::TuningResultV2 lookup_v2(const sm::Card& card, const sm::TuningQueryV2& q_in) {
    if (!sm120_tables_v2_enabled()) return {};
    sm::TuningQueryV2 q = q_in;
    q.sm_count = card.sm_count;
    q.vram_gb = card.vram_gb;
    q.wave1_layout = false;  // Wave-0 Patch 5: never request Wave-1 layout / odd-only IQ codebooks
    q.allow_early_trigger = false;
    switch (card.tier) {
        case sm::Tier::BW_BIG:   return sm::find_bw_big_tuning_v2(q);
        case sm::Tier::BW_MID:   return sm::find_bw_mid_tuning_v2(q);
        case sm::Tier::BW_SMALL: return sm::find_bw_small_tuning_v2(q);
    }
    return sm::find_bw_big_tuning_v2(q);
}

sm::QuantV2 dense_fmt_to_quant_v2(sm::dense::Fmt f) {
    switch (f) {
        case sm::dense::Fmt::BF16:   return sm::QuantV2::BF16;
        case sm::dense::Fmt::F32:    return sm::QuantV2::F32;
        case sm::dense::Fmt::Q8_0:   return sm::QuantV2::Q8_0;
        case sm::dense::Fmt::Q6_K:   return sm::QuantV2::Q6_K;
        case sm::dense::Fmt::IQ4_XS: return sm::QuantV2::IQ4_XS;
    }
    return sm::QuantV2::F32;
}

bool type_to_weight_format(int type, sm::WeightFormat& out) {
    switch (type) {
        case kTypeIQ2_XXS: out = sm::WeightFormat::IQ2_XXS; return true;
        case kTypeIQ2_XS:  out = sm::WeightFormat::IQ2_XS;  return true;
        case kTypeIQ2_S:   out = sm::WeightFormat::IQ2_S;   return true;
        case kTypeIQ3_XXS: out = sm::WeightFormat::IQ3_XXS; return true;
        case kTypeIQ3_S:   out = sm::WeightFormat::IQ3_S;   return true;
        case kTypeIQ4_XS:  out = sm::WeightFormat::IQ4_XS;  return true;
        case kTypeQ4_K:    out = sm::WeightFormat::Q4_K;    return true;
        case kTypeQ6_K:    out = sm::WeightFormat::Q6_K;    return true;
        case kTypeQ8_0:    out = sm::WeightFormat::Q8_0;    return true;
        default: return false;
    }
}

bool type_to_quant_v2(int type, sm::QuantV2& out) {
    switch (type) {
        case kTypeIQ2_XXS: out = sm::QuantV2::IQ2_XXS; return true;
        case kTypeIQ2_XS:  out = sm::QuantV2::IQ2_XS;  return true;
        case kTypeIQ2_S:   out = sm::QuantV2::IQ2_S;   return true;
        case kTypeQ2_K:    out = sm::QuantV2::IQ2_S;   return true;  // C3: close bpw proxy for v2 tuning table lookup
        case kTypeIQ3_XXS: out = sm::QuantV2::IQ3_XXS; return true;
        case kTypeIQ3_S:   out = sm::QuantV2::IQ3_S;   return true;
        case kTypeQ3_K:    out = sm::QuantV2::IQ3_S;   return true;  // C3: close bpw proxy for v2 tuning table lookup
        case kTypeIQ4_XS:  out = sm::QuantV2::IQ4_XS;  return true;
        case kTypeQ4_K:    out = sm::QuantV2::Q4_K;    return true;
        case kTypeQ6_K:    out = sm::QuantV2::Q6_K;    return true;
        case kTypeQ8_0:    out = sm::QuantV2::Q8_0;    return true;
        default: return false;
    }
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
    st.arch_tuning = detect_arch_tuning(dev);
    if (st.arch_tuning.arch != GpuArch::BlackwellBig &&
        st.arch_tuning.arch != GpuArch::BlackwellMid &&
        st.arch_tuning.arch != GpuArch::BlackwellSmall) {
        sm::models::release_device(&st.dev);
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

    // Task 14b: register prefill_sm120.cuh codebooks (IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S).
    if (ok) {
        (void) sm::prefill::register_codebook(&st.pf_books, sm::WeightFormat::IQ2_XXS, m_iq2xxs.data(), 256, 8, 0.125f);
        (void) sm::prefill::register_codebook(&st.pf_books, sm::WeightFormat::IQ2_S,   m_iq2s.data(),  1024, 8, 0.125f);
        (void) sm::prefill::register_codebook(&st.pf_books, sm::WeightFormat::IQ3_XXS, m_iq3xxs.data(), 256, 4, 0.25f);
        (void) sm::prefill::register_codebook(&st.pf_books, sm::WeightFormat::IQ3_S,   m_iq3s.data(),   512, 4, 1.0f);
    }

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
             cudaMalloc(&st.d_meta, meta_elems * sizeof(sm::Q81Meta)) == cudaSuccess &&
             cudaMalloc(&st.d_kv_q, static_cast<std::size_t>(kMaxKvRows) * sm::kv::kMlaDim * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&st.d_kv_ws_o, kKvWsFloats * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&st.d_kv_ws_ml, static_cast<std::size_t>(kKvWsMlPairs) * sizeof(float2)) == cudaSuccess &&
             cudaMalloc(&st.d_kv_slot, sizeof(int)) == cudaSuccess &&
             cudaMalloc(&st.d_pf_progress, kPrefillProgWords * sizeof(std::uint32_t)) == cudaSuccess &&
             cudaMemset(st.d_pf_progress, 0, kPrefillProgWords * sizeof(std::uint32_t)) == cudaSuccess &&
             cudaMalloc(&st.d_pf_q8, static_cast<std::size_t>(kPrefillMaxM) * 1536u) == cudaSuccess &&
             cudaMalloc(&st.d_pf_meta, static_cast<std::size_t>(kPrefillMaxM) * 48u * sizeof(sm::Q81Meta)) == cudaSuccess &&
             cudaMalloc(&st.d_pf_ptr, sizeof(const std::uint8_t*)) == cudaSuccess &&
             cudaMalloc(&st.d_pf_id, sizeof(std::int32_t)) == cudaSuccess;
        if (ok) {
            const std::int32_t zero_id = 0;
            (void) cudaMemcpy(st.d_pf_id, &zero_id, sizeof(zero_id), cudaMemcpyHostToDevice);
            st.q8_cap = q8_bytes;
            st.meta_cap = meta_elems;
        }
    }

    if (!ok) {
        if (st.d_ptrs)        { cudaFree(st.d_ptrs); st.d_ptrs = nullptr; }
        if (st.d_ids)         { cudaFree(st.d_ids);  st.d_ids = nullptr; }
        if (st.d_q8)          { cudaFree(st.d_q8);   st.d_q8 = nullptr; }
        if (st.d_meta)        { cudaFree(st.d_meta); st.d_meta = nullptr; }
        if (st.d_kv_q)        { cudaFree(st.d_kv_q); st.d_kv_q = nullptr; }
        if (st.d_kv_ws_o)     { cudaFree(st.d_kv_ws_o); st.d_kv_ws_o = nullptr; }
        if (st.d_kv_ws_ml)    { cudaFree(st.d_kv_ws_ml); st.d_kv_ws_ml = nullptr; }
        if (st.d_kv_slot)     { cudaFree(st.d_kv_slot); st.d_kv_slot = nullptr; }
        if (st.d_pf_progress) { cudaFree(st.d_pf_progress); st.d_pf_progress = nullptr; }
        if (st.d_pf_q8)       { cudaFree(st.d_pf_q8); st.d_pf_q8 = nullptr; }
        if (st.d_pf_meta)     { cudaFree(st.d_pf_meta); st.d_pf_meta = nullptr; }
        if (st.d_pf_ptr)      { cudaFree(st.d_pf_ptr); st.d_pf_ptr = nullptr; }
        if (st.d_pf_id)       { cudaFree(st.d_pf_id); st.d_pf_id = nullptr; }
        (void) sm::prefill::release_books(&st.pf_books);
        sm::models::release_device(&st.dev);
        st.state.store(-1, std::memory_order_release);
        return nullptr;
    }

    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) {
        std::fprintf(stderr,
                     "HY4_FLASH_SM120 active: dev=%d sm=%d tier=%s vram=%dGB "
                     "(v2=%d dense=%d moe=%d moe_gu=%d kv_fp8=%d kv_q8=%d prefill=%d overlap=%d allreduce=%d pdl=%d)\n",
                     dev, st.dev.card.sm_count,
                     st.dev.card.tier == sm::Tier::BW_BIG ? "BW_BIG"
                         : (st.dev.card.tier == sm::Tier::BW_MID ? "BW_MID" : "BW_SMALL"),
                     st.dev.card.vram_gb,
                     sm120_tables_v2_enabled() ? 1 : 0,
                     sm120_dense_enabled() ? 1 : 0,
                     sm120_moe_enabled() ? 1 : 0,
                     sm120_moe_gu_enabled() ? 1 : 0,
                     sm120_kv_fp8_enabled() ? 1 : 0,
                     sm120_kv_q8_enabled() ? 1 : 0,
                     sm120_prefill_enabled() ? 1 : 0,
                     sm120_overlap_enabled() ? 1 : 0,
                     sm120_allreduce_enabled() ? 1 : 0,
                     sm120_pdl_enabled() ? 1 : 0);
    }
    st.state.store(1, std::memory_order_release);
    return &st;
}

// ============================================================================
// Adapter Kernels (Planar own::act_format <-> sm120::ActQ81, SwiGLU, MLA Q/Sinks)
// ============================================================================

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

__global__ void __launch_bounds__(256) sm120_to_own_act_k(
    const std::int8_t* __restrict__ src_q, const sm::Q81Meta* __restrict__ src_meta,
    char* __restrict__ dst_own, std::size_t dst_stride, int K, std::size_t dsz, int ncols) {
    const int nb = K >> 5;
    const int total_m = ncols * nb;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total_m;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        const int c = i / nb;
        const int b = i - c * nb;
        char* col = dst_own + static_cast<std::size_t>(c) * dst_stride;
        const sm::Q81Meta m = src_meta[i];
        reinterpret_cast<float*>(col + K)[b] = m.scale;
        reinterpret_cast<float*>(col + K + dsz)[b] = __fmul_rn(m.scale, static_cast<float>(m.sum));
    }
    const int k16 = K >> 4;
    const int total_q = ncols * k16;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total_q;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        const int c = i / k16;
        const int q16 = i - c * k16;
        char* col = dst_own + static_cast<std::size_t>(c) * dst_stride;
        reinterpret_cast<int4*>(col)[q16] = reinterpret_cast<const int4*>(src_q)[i];
    }
}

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

/// Fused clamped SwiGLU + own::act_format quantize from interleaved [n_group][2 * ff] ([gate; up]) buffer.
/// Matches own::swiglu_clamp_quantize_act(_masked) arithmetic bit-for-bit!
__global__ void __launch_bounds__(256) swiglu_interleaved_gu_to_own_q8_k(
    const float* __restrict__ gu, char* __restrict__ dst_q8, std::size_t q8_stride,
    int ff, std::size_t dsz, int n_group, float limit, const std::int32_t* __restrict__ w_index, bool masked) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= n_group) return;
    if (masked && w_index != nullptr && w_index[g] < 0) return;
    const int nb = ff >> 5;
    const int blk = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (blk >= nb) return;
    const int lane = threadIdx.x & 31;
    const int col = (blk << 5) + lane;
    const float* base = gu + static_cast<std::size_t>(g) * static_cast<std::size_t>(2 * ff);
    float gv = base[col];
    float uv = base[ff + col];
    gv = gv < limit ? gv : limit;
    uv = uv < -limit ? -limit : (uv > limit ? limit : uv);
    const float h = __fdividef(gv, 1.0f + __expf(-gv)) * uv;

    float amax = fabsf(h);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const bool live = amax >= own::kActFlush;
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    float rf = own::round_half_away_dev(__fmul_rn(h, id));
    rf = fminf(127.0f, fmaxf(-127.0f, rf));
    const int qi = static_cast<int>(rf);
    int sum_q = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
    char* out_col = dst_q8 + static_cast<std::size_t>(g) * q8_stride;
    out_col[col] = static_cast<char>(qi);
    if (lane == 0) {
        const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
        reinterpret_cast<float*>(out_col + ff)[blk] = d;
        reinterpret_cast<float*>(out_col + ff + dsz)[blk] = __fmul_rn(d, static_cast<float>(sum_q));
    }
}

/// Pack Hy4.1 q_absorbed [n_head, n_tok, 512] + q_pe [n_tok, n_head, 64] -> sm120 q [n_head * n_tok, 576].
/// Also writes *d_slot = *d_n_kv - n_tok when d_n_kv != nullptr (graph-safe!).
__global__ void __launch_bounds__(256) pack_mla_q_k(
    const float* __restrict__ q_absorbed, const float* __restrict__ q_pe,
    float* __restrict__ q_out, int n_head, int n_tok,
    const std::int32_t* __restrict__ d_n_kv, int* __restrict__ d_slot) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_n_kv != nullptr && d_slot != nullptr) {
        const int s = d_n_kv[0] - n_tok;
        *d_slot = s >= 0 ? s : 0;
    }
    const int row = static_cast<int>(blockIdx.x);
    const int total_rows = n_head * n_tok;
    if (row >= total_rows) return;
    const int h = row / n_tok;
    const int t = row - h * n_tok;
    float* dst = q_out + static_cast<std::size_t>(row) * sm::kv::kMlaDim;
    const float* src_lat = q_absorbed + (static_cast<std::size_t>(h) * n_tok + t) * sm::kv::kLatent;
    const float* src_pe  = q_pe + (static_cast<std::size_t>(t) * n_head + h) * sm::kv::kRope;
    for (int i = static_cast<int>(threadIdx.x); i < (sm::kv::kLatent >> 2); i += blockDim.x) {
        reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src_lat)[i];
    }
    for (int i = static_cast<int>(threadIdx.x); i < (sm::kv::kRope >> 2); i += blockDim.x) {
        reinterpret_cast<float4*>(dst + sm::kv::kLatent)[i] = reinterpret_cast<const float4*>(src_pe)[i];
    }
}

/// Exact post-merge Hy4.1 attention sink adjustment for kv_fp8_sm120.cuh (log2_bias=0)
/// and kv_fp16_q8_sm120.cuh G::WIDE (log2_bias=4.0f).
/// One block per row (n_head * n_tok), 256 threads scale all 512 latent dims in float2!
__global__ void __launch_bounds__(256) apply_mla_sinks_k(
    const float2* __restrict__ ml, const float* __restrict__ sinks,
    float* __restrict__ out, int n_tok, int splits, float log2_bias) {
    const int row = static_cast<int>(blockIdx.x);
    const int h = row / n_tok;
    __shared__ float s_factor;
    if (threadIdx.x == 0) {
        const float2* row_ml = ml + static_cast<std::size_t>(row) * splits;
        float mx = -1e30f;
        for (int s = 0; s < splits; ++s) {
            if (row_ml[s].y > 0.0f && row_ml[s].x > mx) mx = row_ml[s].x;
        }
        float den = 0.0f;
        for (int s = 0; s < splits; ++s) {
            if (row_ml[s].y > 0.0f) den += row_ml[s].y * exp2f(row_ml[s].x - mx);
        }
        const float sink_log2 = sinks[h] * 1.4426950408889634f - log2_bias;
        const float m_all = fmaxf(mx, sink_log2);
        const float d0 = den > 0.0f ? den * exp2f(mx - m_all) : 0.0f;
        const float d1 = exp2f(sink_log2 - m_all);
        s_factor = (d0 + d1 > 0.0f) ? (d0 / (d0 + d1)) : 0.0f;
    }
    __syncthreads();
    const float fac = s_factor;
    float2* dst = reinterpret_cast<float2*>(out + static_cast<std::size_t>(row) * sm::kv::kLatent);
    const float2 v = dst[threadIdx.x];
    dst[threadIdx.x] = make_float2(v.x * fac, v.y * fac);
}

/// Quantize FP32 [M, K] -> sm120::ActQ81 (int8_t[M*K] + Q81Meta[M*(K/32)]) for Task 14b prefill GEMM.
__global__ void __launch_bounds__(256) f32_to_sm120_q81_k(
    const float* __restrict__ x, std::int8_t* __restrict__ q, sm::Q81Meta* __restrict__ meta, int M, int K) {
    const int nb = K >> 5;
    const int total_b = M * nb;
    const int wid = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= total_b) return;
    const int m = wid / nb;
    const int b = wid - m * nb;
    const int idx = (m * K) + (b << 5) + lane;
    const float v = x[idx];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = d > 0.0f ? (1.0f / d) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * id)));
    int sum_q = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
    q[idx] = static_cast<std::int8_t>(qi);
    if (lane == 0) meta[wid] = sm::Q81Meta{d, sum_q};
}

/// Resolve dense_sm120 config using Task 22 v2 tuning table adapter (with default_config fallback).
template <sm::dense::Fmt F, class Act>
sm::dense::Config resolve_dense_cfg(const DevState& st, int M, int N, int K, int experts, bool shared_x, bool pdl) {
    sm::dense::Config fallback = sm::dense::default_config<Act>(st.dev.card, F, M, N, K, experts, false);
    const std::string_view variant =
        std::is_same<Act, sm::ActF32>::value
            ? (shared_x ? std::string_view("act=f32,sum=0,shared_x=1") : std::string_view("act=f32,sum=0,shared_x=0"))
            : (shared_x ? std::string_view("act=q81,sum=0,shared_x=1") : std::string_view("act=q81,sum=0,shared_x=0"));
    sm::TuningQueryV2 q{};
    q.kernel = "dense_gemv";
    q.quant = dense_fmt_to_quant_v2(F);
    q.m = M; q.n = N; q.k = K;
    q.allow_pdl = pdl;
    q.experts = experts;
    q.variant = variant;
    const sm::TuningResultV2 hit = lookup_v2(st.dev.card, q);
    sm::dense::Config cfg = fallback;
    if (hit.found() && hit.usable()) {
        cfg = sm::config_or_default(hit, sm::to_dense_v2<sm::dense::Config>, fallback);
    }
    if constexpr (F == sm::dense::Fmt::IQ4_XS) {
        sm::dense::set_levels(cfg, st.dev.levels);
    }
    return cfg;
}

/// Launch a dense_sm120 matrix product with M=1 bit-exactness across arbitrary ncols (1..8).
template <sm::dense::Fmt F, class Act>
bool run_dense_exact(const DevState& st, const std::uint8_t* w, Act x_base, std::size_t x_col_elem_stride,
                     const sm::Q81Meta* meta_base, std::size_t meta_col_stride,
                     float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const bool pdl = sm120_pdl_enabled();
    const sm::dense::Config cfg1 = resolve_dense_cfg<F, Act>(st, 1, n_out, n_in, 1, true, pdl);
    if (ncols == 1) {
        sm::GroupedGemv<Act> g{};
        g.experts.count = 1;
        g.dense = w;
        g.x = x_base;
        g.y = y;
        g.M = 1; g.N = n_out; g.K = n_in;
        g.shared_x = true; g.sum = false;
        return sm::dense::launch_as<F, Act>(g, cfg1, s, pdl) == cudaSuccess;
    }
    if (ncols == 4) {
        const sm::dense::Config cfgm = resolve_dense_cfg<F, Act>(st, ncols, n_out, n_in, 1, true, pdl);
        const bool same_order = (cfgm.ahead == cfg1.ahead) && (cfgm.plain == cfg1.plain) &&
                                (cfgm.split == cfg1.split) &&
                                (cfg1.plain || cfgm.lane_rows == cfg1.lane_rows);
        if (same_order) {
            sm::GroupedGemv<Act> g{};
            g.experts.count = 1; g.dense = w; g.x = x_base; g.y = y;
            g.M = ncols; g.N = n_out; g.K = n_in; g.shared_x = true; g.sum = false;
            if (sm::dense::launch_as<F, Act>(g, cfgm, s, pdl) == cudaSuccess) return true;
        }
        sm::GroupedGemv<Act> g{};
        g.experts.count = 1; g.dense = w; g.x = x_base; g.y = y;
        g.M = ncols; g.N = n_out; g.K = n_in; g.shared_x = true; g.sum = false;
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
        g.M = 1; g.N = n_out; g.K = n_in; g.shared_x = true; g.sum = false;
        if (sm::dense::launch_as<F, Act>(g, cfg1, s, pdl) != cudaSuccess) return false;
    }
    return true;
}

}  // namespace

// ============================================================================
// Public feature gates & Task 22 self-test
// ============================================================================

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

bool sm120_q1_0_enabled() noexcept {
    static const bool on = env_flag_default_on("STRATA_HY4_FLASH_SM120_Q1_0");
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

bool sm120_kv_fp8_enabled() noexcept {
    static const bool on = env_flag_default_on("STRATA_HY4_FLASH_SM120_KV_FP8");
    return on && sm120_enabled();
}

bool sm120_kv_q8_enabled() noexcept {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_KV_Q8");
    return on && sm120_enabled();
}

bool sm120_prefill_enabled() noexcept {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_PREFILL");
    return on && sm120_enabled();
}

bool sm120_overlap_enabled() noexcept {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_OVERLAP");
    return on && sm120_enabled();
}

bool sm120_allreduce_enabled() noexcept {
    static const bool on = env_flag_default_off("STRATA_HY4_FLASH_SM120_ALLREDUCE");
    return on && sm120_enabled();
}

void sm120_prepare_device() {
    if (!sm120_enabled()) return;
    (void) get_dev_state();
}

int sm120_v2_table_self_test() {
    DevState* st = get_dev_state();
    if (!st) return 0;
    int hits = 0;
    const sm::TuningQueryV2 probes[] = {
        {"iq_sm120",        sm::QuantV2::IQ2_XXS, 1, 3072, 1536, 0, 0, false, 16, "act=q81,sum=0,shared_x=1"},
        {"iq_sm120",        sm::QuantV2::IQ3_XXS, 1, 3072, 1536, 0, 0, false, 16, "act=q81,sum=0,shared_x=1"},
        {"q4_gemv_sm120",   sm::QuantV2::Q4_K,    1, 3072, 1536, 0, 0, false, 16, "act=q81,sum=0,shared_x=1"},
        {"dense_gemv",      sm::QuantV2::BF16,    1, 120832, 3072, 0, 0, false, 1, "act=f32,sum=0,shared_x=1"},
        {"mla_fp8kv_sm120", sm::QuantV2::FP8,     1, 64,    512,  0, 0, false, 1, "kv_heads=1"},
        {"mla_q8kv",        sm::QuantV2::Q8_0,    1, 64,  32768,  0, 0, false, 1, "kv_heads=1"},
        {"tma_quant_gemm",  sm::QuantV2::IQ2_XXS, 512, 3072, 1536, 0, 0, false, 1, "act=q81"},
    };
    for (const auto& p : probes) {
        const auto r = lookup_v2(st->dev.card, p);
        if (r.found()) ++hits;
    }
    return hits;
}

// ============================================================================
// Dense GEMV entry points (Task 21b + Task 22 v2 tables)
// ============================================================================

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
    if (!sm120_q8_f32_enabled() || !x || !w || !y || !stream) return false;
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
    if (!sm120_dense_enabled() || !router_on || !x || !w || !y || !stream) return false;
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
    if (!sm120_q8_act_enabled() || !w || !x_own_q8 || !y || !stream) return false;
    if (type != kTypeQ8_0 && type != kTypeQ6_K && type != kTypeIQ4_XS) return false;
    if (ncols < 1 || n_in < 256 || (n_in & 255) != 0 || n_in > kMaxK || n_out < 1) return false;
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
            const sm::dense::Config cfg1 = resolve_dense_cfg<sm::dense::Fmt::IQ4_XS, sm::ActQ81>(
                *st, 1, n_out, n_in, 1, true, pdl);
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

// ============================================================================
// Dedicated Blackwell sm_120a / sm_121a Software-Pipelined Q1_0 Decode GEMV
// Separate BW_BIG / BW_SMALL / GB10 UMA tuning configs; 0-ULP bit-exact with
// decode_mv.cu and CPU own_rows (lane = 4*(b&7)+g, xor butterfly 16,8,4,2,1).
// ============================================================================
namespace {

struct Sm120Q1Args {
    const char* w0;
    std::size_t ws0;
    const char* w1;
    std::size_t ws1;
    const std::int32_t* idx;
    const char* x;
    std::size_t xs;
    std::size_t rowb;
    float* y0;
    float* y1;
    int n_in, n_out, ncols, items, n_group;
};

__device__ __forceinline__ unsigned sm120_ld_u16(const char* p) {
    return __ldg(reinterpret_cast<const unsigned short*>(p));
}
__device__ __forceinline__ unsigned sm120_ld_u32_h(const char* p) {
    return sm120_ld_u16(p) | (sm120_ld_u16(p + 2) << 16);
}
__device__ __forceinline__ int sm120_q1_nibble_pm1(unsigned nib) {
    const unsigned z = (~nib) & 0x0Fu;
    const unsigned z01 = (z * 0x00204081u) & 0x01010101u;
    return static_cast<int>((z01 * 0xFEu) | 0x01010101u);
}
__device__ __forceinline__ int sm120_q1_dot32(unsigned m32, const int4& xa0, const int4& xa1) {
    int isum = __dp4a(sm120_q1_nibble_pm1(m32), xa0.x, 0);
    isum = __dp4a(sm120_q1_nibble_pm1(m32 >> 4), xa0.y, isum);
    isum = __dp4a(sm120_q1_nibble_pm1(m32 >> 8), xa0.z, isum);
    isum = __dp4a(sm120_q1_nibble_pm1(m32 >> 12), xa0.w, isum);
    isum = __dp4a(sm120_q1_nibble_pm1(m32 >> 16), xa1.x, isum);
    isum = __dp4a(sm120_q1_nibble_pm1(m32 >> 20), xa1.y, isum);
    isum = __dp4a(sm120_q1_nibble_pm1(m32 >> 24), xa1.z, isum);
    isum = __dp4a(sm120_q1_nibble_pm1(m32 >> 28), xa1.w, isum);
    return isum;
}
__device__ __forceinline__ float sm120_q1_butterfly(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

template <int S>
__device__ __forceinline__ void sm120_q1_load_stage(
    const char* const (&wr)[S], int b, bool valid, int lane, int g,
    float (&dw)[S], unsigned (&m32)[S]) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const char* blk = wr[s] + static_cast<std::size_t>(b) * 18u;
        const float ds = (valid && g == 0)
            ? __half2float(__ushort_as_half(static_cast<unsigned short>(sm120_ld_u16(blk))))
            : 0.0f;
        dw[s] = __shfl_sync(0xffffffffu, ds, lane & ~3);
        m32[s] = valid ? sm120_ld_u32_h(blk + 2 + 4 * g) : 0u;
    }
}

template <int NC, bool PAIR, int MODE, int R>
__global__ void __launch_bounds__(128, (PAIR && NC >= 4) ? 5 : 2) sm120_q1_0_mv_k(const Sm120Q1Args a) {
    own_pdl_trigger();
    constexpr int S = PAIR ? 2 * R : R;
    const int lane = threadIdx.x & 31;
    const int g = lane & 3;
    const int b_off = lane >> 2;
    const int nchunk = (a.ncols + NC - 1) / NC;
    const int chunk = MODE == 0 ? static_cast<int>(blockIdx.x % nchunk) : 0;
    const int rblk = MODE == 0 ? static_cast<int>(blockIdx.x / nchunk) : static_cast<int>(blockIdx.x);
    const int row0 = (rblk * 4 + (threadIdx.x >> 5)) * R;
    if (row0 >= a.n_out) return;
    const int nb = a.n_in / 128;
    const std::size_t wrow_bytes = static_cast<std::size_t>(nb) * 18u;
    own_pdl_wait();

    for (int item = static_cast<int>(blockIdx.y); item < a.items; item += static_cast<int>(gridDim.y)) {
        int grp, nc;
        const char* xb;
        std::size_t cs, yoff;
        if (MODE == 0) {
            grp = item;
            const int c0 = chunk * NC;
            nc = min(NC, a.ncols - c0);
            xb = a.x + static_cast<std::size_t>(grp) * a.xs + static_cast<std::size_t>(c0) * a.rowb;
            cs = a.rowb;
            yoff = (static_cast<std::size_t>(grp) * static_cast<std::size_t>(a.ncols) + static_cast<std::size_t>(c0)) *
                   static_cast<std::size_t>(a.n_out);
        } else {
            grp = item;
            const int id = a.idx[grp];
            if (id < 0) continue;
            int pos = 0;
            while (grp - 1 - pos >= 0 && a.idx[grp - 1 - pos] == id) ++pos;
            if (pos % NC != 0) continue;
            nc = 1;
            while (nc < NC && grp + nc < a.n_group && a.idx[grp + nc] == id) ++nc;
            xb = a.x + static_cast<std::size_t>(grp) * a.xs;
            cs = a.xs;
            yoff = static_cast<std::size_t>(grp) * static_cast<std::size_t>(a.n_out);
        }
        const int mi = a.idx != nullptr ? a.idx[grp] : grp;
        if (mi < 0) continue;

        const char* wr[S];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const std::size_t rr = static_cast<std::size_t>(min(row0 + r, a.n_out - 1)) * wrow_bytes;
            wr[r] = a.w0 + static_cast<std::size_t>(mi) * a.ws0 + rr;
            if constexpr (PAIR) wr[R + r] = a.w1 + static_cast<std::size_t>(mi) * a.ws1 + rr;
        }
        float acc[S][NC];
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = 0.0f;

        // 2-stage software-pipelined Q1_0 loop: prefetches next 8-block stage while executing dp4a + FMA.
        float d_cur[S], d_nxt[S];
        unsigned m_cur[S], m_nxt[S];
        sm120_q1_load_stage<S>(wr, b_off, b_off < nb, lane, g, d_cur, m_cur);
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 8) {
            const int b = b0 + b_off;
            const int b_next = b0 + 8 + b_off;
            if (b0 + 8 < nb) sm120_q1_load_stage<S>(wr, b_next, b_next < nb, lane, g, d_nxt, m_nxt);
            if (b < nb) {
                const std::size_t blk_i = static_cast<std::size_t>(4 * b + g);
                const char* x_blk = xb + blk_i * 32u;
                const std::size_t d_off = static_cast<std::size_t>(a.n_in) + blk_i * 4u;
                if constexpr (NC == 1) {
                    const int4 xa0 = __ldg(reinterpret_cast<const int4*>(x_blk));
                    const int4 xa1 = __ldg(reinterpret_cast<const int4*>(x_blk + 16));
                    const float da = __ldg(reinterpret_cast<const float*>(xb + d_off));
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        const int isum = sm120_q1_dot32(m_cur[s], xa0, xa1);
                        acc[s][0] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d_cur[s], da), acc[s][0]);
                    }
                } else {
                    int wp[S][8];
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        const unsigned mv = m_cur[s];
                        wp[s][0] = sm120_q1_nibble_pm1(mv);
                        wp[s][1] = sm120_q1_nibble_pm1(mv >> 4);
                        wp[s][2] = sm120_q1_nibble_pm1(mv >> 8);
                        wp[s][3] = sm120_q1_nibble_pm1(mv >> 12);
                        wp[s][4] = sm120_q1_nibble_pm1(mv >> 16);
                        wp[s][5] = sm120_q1_nibble_pm1(mv >> 20);
                        wp[s][6] = sm120_q1_nibble_pm1(mv >> 24);
                        wp[s][7] = sm120_q1_nibble_pm1(mv >> 28);
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < nc) {
                            const int4 xa0 = __ldg(reinterpret_cast<const int4*>(x_blk + static_cast<std::size_t>(c) * cs));
                            const int4 xa1 = __ldg(reinterpret_cast<const int4*>(x_blk + static_cast<std::size_t>(c) * cs + 16));
                            const float da = __ldg(reinterpret_cast<const float*>(xb + static_cast<std::size_t>(c) * cs + d_off));
#pragma unroll
                            for (int s = 0; s < S; ++s) {
                                int isum = __dp4a(wp[s][0], xa0.x, 0);
                                isum = __dp4a(wp[s][1], xa0.y, isum);
                                isum = __dp4a(wp[s][2], xa0.z, isum);
                                isum = __dp4a(wp[s][3], xa0.w, isum);
                                isum = __dp4a(wp[s][4], xa1.x, isum);
                                isum = __dp4a(wp[s][5], xa1.y, isum);
                                isum = __dp4a(wp[s][6], xa1.z, isum);
                                isum = __dp4a(wp[s][7], xa1.w, isum);
                                acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d_cur[s], da), acc[s][c]);
                            }
                        }
                    }
                }
            }
            if (b0 + 8 < nb) {
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    d_cur[s] = d_nxt[s];
                    m_cur[s] = m_nxt[s];
                }
            }
        }
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = sm120_q1_butterfly(acc[s][j]);
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const int row = row0 + (s % R);
                float* y = (PAIR && s >= R) ? a.y1 : a.y0;
                if (row < a.n_out) {
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        if (j < nc) y[yoff + static_cast<std::size_t>(j) * static_cast<std::size_t>(a.n_out) + row] = acc[s][j];
                }
            }
        }
    }
}

template <int NC, bool PAIR, int MODE, int R>
void sm120_q1_launch(const Sm120Q1Args& a, int grid_cap, cudaStream_t s) {
    const int cap = std::min(grid_cap, 65535);
    const int rows_per_block = 4 * R;
    const int nchunk = MODE == 0 ? (a.ncols + NC - 1) / NC : 1;
    const dim3 grid(static_cast<unsigned>(((a.n_out + rows_per_block - 1) / rows_per_block) * nchunk),
                    static_cast<unsigned>(std::max(1, std::min(a.items, cap))), 1);
    own_launch_pdl(sm120_q1_0_mv_k<NC, PAIR, MODE, R>, grid, dim3(128), 0, s, a);
}

template <int NC, bool PAIR, int MODE, int RMAX>
void sm120_q1_launch_r(const ArchTuning& at, const Sm120Q1Args& a, int grid_cap, int rows_override, cudaStream_t s) {
    int r = RMAX;
    if (rows_override > 0) {
        r = rows_override < RMAX ? rows_override : RMAX;
    } else {
        // Strict per-tier Blackwell separation: BW_BIG (R=4, min_warps=1536) != BW_SMALL (R=4, min_warps=768) != GB10 (R=2, min_warps=768).
        const int tier_cap = at.sm120_q1_0_rows > 0 ? at.sm120_q1_0_rows : at.mmvq_rows_q1_0;
        const int eff_cap = PAIR ? std::max(1, tier_cap >> 1) : tier_cap;
        if (eff_cap < r) r = eff_cap;
        const int min_warps = at.mmvq_q1_0_min_warps > 0 ? at.mmvq_q1_0_min_warps : 768;
        while (r > 1 && static_cast<long long>((a.n_out + r - 1) / r) * a.items * ((a.ncols + NC - 1) / NC) < min_warps)
            r >>= 1;
    }
    if constexpr (RMAX >= 4) {
        if (r >= 4) return sm120_q1_launch<NC, PAIR, MODE, 4>(a, grid_cap, s);
    }
    if constexpr (RMAX >= 2) {
        if (r >= 2) return sm120_q1_launch<NC, PAIR, MODE, 2>(a, grid_cap, s);
    }
    sm120_q1_launch<NC, PAIR, MODE, 1>(a, grid_cap, s);
}

template <bool PAIR, int MODE>
void sm120_q1_launch_nc(const ArchTuning& at, int nc_max, const Sm120Q1Args& a, int grid_cap, int rows_override, cudaStream_t s) {
    if (nc_max <= 1) sm120_q1_launch_r<1, PAIR, MODE, PAIR ? 2 : 4>(at, a, grid_cap, rows_override, s);
    else if (nc_max <= 2) sm120_q1_launch_r<2, PAIR, MODE, PAIR ? 2 : 4>(at, a, grid_cap, rows_override, s);
    else if (nc_max <= 4) sm120_q1_launch_r<4, PAIR, MODE, PAIR ? 1 : 4>(at, a, grid_cap, rows_override, s);
    else sm120_q1_launch_r<8, PAIR, MODE, PAIR ? 1 : 2>(at, a, grid_cap, rows_override, s);
}

}  // namespace

bool sm120_q1_0_mv(const void* w0, std::size_t ws0, const void* w1, std::size_t ws1,
                   const std::int32_t* idx, const void* x_own_q8, std::size_t xs,
                   float* y0, float* y1, int n_in, int n_out, int ncols, int n_group,
                   int mode, int nc_max, int grid_cap, int rows_override, void* stream) {
    if (!sm120_q1_0_enabled() || !w0 || !x_own_q8 || !y0 || !stream) return false;
    if (n_in <= 0 || (n_in % 128) != 0 || n_out <= 0 || ncols < 1 || n_group < 1) return false;
    DevState* st = get_dev_state();
    if (!st || !st->arch_tuning.sm120_q1_0_specialized) return false;
    Sm120Q1Args a{};
    a.w0 = static_cast<const char*>(w0);
    a.ws0 = ws0;
    a.w1 = static_cast<const char*>(w1);
    a.ws1 = ws1;
    a.idx = idx;
    a.x = static_cast<const char*>(x_own_q8);
    a.xs = xs;
    a.rowb = act_row_size(n_in);
    a.y0 = y0;
    a.y1 = y1;
    a.n_in = n_in;
    a.n_out = n_out;
    a.ncols = ncols;
    a.n_group = n_group;
    a.items = n_group;
    const auto s = static_cast<cudaStream_t>(stream);
    if (mode == 0) {
        if (w1 != nullptr) sm120_q1_launch_nc<true, 0>(st->arch_tuning, nc_max, a, grid_cap, rows_override, s);
        else sm120_q1_launch_nc<false, 0>(st->arch_tuning, nc_max, a, grid_cap, rows_override, s);
    } else {
        if (w1 != nullptr) sm120_q1_launch_nc<true, 1>(st->arch_tuning, nc_max, a, grid_cap, rows_override, s);
        else sm120_q1_launch_nc<false, 1>(st->arch_tuning, nc_max, a, grid_cap, rows_override, s);
    }
    return true;
}

// ============================================================================
// Routed MoE Grouped GEMV & Contiguous [gate; up] Adapter (Tasks 13/16/22)
// ============================================================================

static bool sm120_moe_grouped_impl(DevState* st, int type, const void* weights, std::size_t w_stride,
                                   const void* x_own_q8, std::size_t x_stride, float* y,
                                   int n_in, int n_out, int n_group, const std::int32_t* w_index,
                                   cudaStream_t s) {
    const bool is_iq = (type == kTypeIQ2_XXS || type == kTypeIQ2_XS || type == kTypeIQ2_S ||
                        type == kTypeIQ3_XXS || type == kTypeIQ3_S || type == kTypeIQ4_XS);
    const bool is_q4 = (type == kTypeQ4_K);
    const bool is_dense = (type == kTypeQ6_K || type == kTypeQ8_0);
    if (!is_iq && !is_q4 && !is_dense) return false;

    const bool shared_x = (x_stride == 0);
    const std::size_t nb = static_cast<std::size_t>(n_in >> 5);
    const std::size_t n_act = shared_x ? 1u : static_cast<std::size_t>(n_group);
    if (n_act * nb > st->meta_cap) return false;
    if (!shared_x && n_act * static_cast<std::size_t>(n_in) > st->q8_cap) return false;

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
    g.M = 1; g.N = n_out; g.K = n_in;
    g.shared_x = shared_x; g.sum = false;
    const bool pdl = sm120_pdl_enabled();
    const std::string_view variant = shared_x ? std::string_view("act=q81,sum=0,shared_x=1")
                                              : std::string_view("act=q81,sum=0,shared_x=0");

    if (is_iq) {
        sm::QuantV2 qv2{};
        type_to_quant_v2(type, qv2);
        auto launch_iq = [&](sm::WeightFormat wf, sm::iq::Format iqf) -> bool {
            const sm::iq::Book& book = st->dev.book[static_cast<int>(wf)];
            const sm::iq::Config fallback = sm::iq::default_config(st->dev.card, book, 1, n_out, n_in, n_group, false, false);
            sm::TuningQueryV2 q{};
            q.kernel = "iq_sm120"; q.quant = qv2; q.m = 1; q.n = n_out; q.k = n_in;
            q.allow_pdl = pdl; q.experts = n_group; q.variant = variant;
            const sm::TuningResultV2 hit = lookup_v2(st->dev.card, q);
            const sm::iq::Config cfg = (hit.found() && hit.usable())
                ? sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_iq_v2(r, fallback); }, fallback)
                : fallback;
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
        const sm::q4::Config fallback = sm::q4::default_config<sm::ActQ81>(
            st->dev.card, sm::q4::Format::Q4_K, 1, n_out, n_in, n_group, pdl, false, false, true);
        sm::TuningQueryV2 q{};
        q.kernel = "q4_gemv_sm120"; q.quant = sm::QuantV2::Q4_K; q.m = 1; q.n = n_out; q.k = n_in;
        q.allow_pdl = pdl; q.experts = n_group; q.variant = variant;
        const sm::TuningResultV2 hit = lookup_v2(st->dev.card, q);
        const sm::q4::Config cfg = (hit.found() && hit.usable())
            ? sm::config_or_default(hit, sm::to_q4_v2<sm::q4::Config>, fallback)
            : fallback;
        return sm::q4::launch_as<sm::q4::Format::Q4_K>(g, cfg, s, pdl) == cudaSuccess;
    }
    if (type == kTypeQ6_K) {
        const sm::dense::Config cfg = resolve_dense_cfg<sm::dense::Fmt::Q6_K, sm::ActQ81>(
            *st, 1, n_out, n_in, n_group, shared_x, pdl);
        return sm::dense::launch_as<sm::dense::Fmt::Q6_K, sm::ActQ81>(g, cfg, s, pdl) == cudaSuccess;
    }
    if (type == kTypeQ8_0) {
        const sm::dense::Config cfg = resolve_dense_cfg<sm::dense::Fmt::Q8_0, sm::ActQ81>(
            *st, 1, n_out, n_in, n_group, shared_x, pdl);
        return sm::dense::launch_as<sm::dense::Fmt::Q8_0, sm::ActQ81>(g, cfg, s, pdl) == cudaSuccess;
    }
    return false;
}

bool sm120_moe_grouped(int type, const void* weights, std::size_t w_stride,
                       const void* x_own_q8, std::size_t x_stride, float* y,
                       int n_in, int n_out, int n_group, const std::int32_t* w_index,
                       void* stream) {
    if (!sm120_moe_enabled() || !weights || !x_own_q8 || !y || !stream) return false;
    if (n_group < 1 || n_group > kMaxGroups || n_in < 256 || (n_in & 255) != 0 || n_out < 1) return false;
    if (!aligned16(weights) || (w_stride & 15u) != 0 || !aligned16(x_own_q8)) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    return sm120_moe_grouped_impl(st, type, weights, w_stride, x_own_q8, x_stride, y,
                                  n_in, n_out, n_group, w_index, static_cast<cudaStream_t>(stream));
}

bool sm120_moe_gate_up_swiglu(int type, const void* weights_gu, std::size_t gu_stride,
                              const void* x_own_q8, std::size_t x_stride,
                              float* y_gu_scratch, void* y_q8_ff,
                              int n_in, int expert_ff, int n_group, float clamp,
                              const std::int32_t* w_index, bool masked, void* stream) {
    if (!sm120_moe_gu_enabled() || !weights_gu || !x_own_q8 || !y_gu_scratch || !y_q8_ff || !stream) return false;
    if (n_group < 1 || n_group > kMaxGroups || n_in < 256 || (n_in & 255) != 0 || expert_ff < 32 || (expert_ff & 31) != 0)
        return false;
    if (!aligned16(weights_gu) || (gu_stride & 15u) != 0 || !aligned16(x_own_q8)) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    if (!sm120_moe_grouped_impl(st, type, weights_gu, gu_stride, x_own_q8, x_stride,
                                y_gu_scratch, n_in, 2 * expert_ff, n_group, w_index, s))
        return false;
    const int nb = expert_ff >> 5;
    const dim3 grid(static_cast<unsigned>((nb + 7) / 8), static_cast<unsigned>(n_group));
    swiglu_interleaved_gu_to_own_q8_k<<<grid, 256, 0, s>>>(
        y_gu_scratch, static_cast<char*>(y_q8_ff), act_row_size(expert_ff),
        expert_ff, row_dsz(expert_ff), n_group, clamp, w_index, masked);
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// Tasks 18 & 18c: Blackwell FP8 & Planar Q8_0 MLA Attention + Exact Hy4.1 Sinks
// ============================================================================

bool sm120_mla_attention_fp8(const float* q_absorbed, const float* q_pe,
                             const std::uint8_t* kv_codes, const float* kv_scales,
                             const float* sinks, int n_head, int n_tok, int n_kv,
                             int causal_window, float kq_scale,
                             const std::int32_t* d_n_kv, const std::int32_t* sel_list, int n_sel,
                             float* latent_out, void* stream) {
    if (!sm120_kv_fp8_enabled() || !q_absorbed || !q_pe || !kv_codes || !kv_scales || !latent_out || !stream)
        return false;
    const int rows = n_head * n_tok;
    if (n_head < 1 || n_tok < 1 || rows > kMaxKvRows || n_kv < 1) return false;
    // Multi-token sparse selections have per-token index rows; handle n_tok == 1 sparse directly, or dense for any n_tok.
    if (sel_list != nullptr && n_sel > 0 && n_tok > 1) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const int eff_len = (sel_list != nullptr && n_sel > 0) ? n_sel : n_kv;
    const int max_splits = static_cast<int>(std::min<std::size_t>(
        static_cast<std::size_t>(sm::kv::kMaxSplits),
        std::min<std::size_t>(kKvWsFloats / (static_cast<std::size_t>(rows) * sm::kv::kLatent),
                              static_cast<std::size_t>(kKvWsMlPairs / rows))));
    if (max_splits < 1) return false;

    pack_mla_q_k<<<static_cast<unsigned>(rows), 256, 0, s>>>(
        q_absorbed, q_pe, st->d_kv_q, n_head, n_tok, d_n_kv, st->d_kv_slot);

    const sm::kv::MlaShape sh{n_tok, n_head};
    sm::kv::MlaCache kv{kv_codes, kv_scales, eff_len, causal_window,
                        d_n_kv != nullptr ? st->d_kv_slot : nullptr,
                        (sel_list != nullptr && n_sel > 0) ? sel_list : nullptr};
    sm::kv::Config fallback = sm::kv::default_mla_config(st->dev.card, sh, eff_len);
    sm::TuningQueryV2 q{};
    q.kernel = "mla_fp8kv_sm120"; q.quant = sm::QuantV2::FP8;
    q.m = n_tok; q.n = n_head; q.k = eff_len;
    q.allow_pdl = sm120_pdl_enabled(); q.experts = 1; q.variant = "kv_heads=1";
    const sm::TuningResultV2 hit = lookup_v2(st->dev.card, q);
    sm::kv::Config cfg = (hit.found() && hit.usable())
        ? sm::config_or_default(hit, sm::to_kv_v2<sm::kv::Config>, fallback)
        : fallback;
    cfg.splits = std::max(1, std::min(cfg.splits, max_splits));
    if (!sm120_pdl_enabled()) cfg.pdl = std::min(cfg.pdl, 1);

    const sm::kv::Workspace ws{st->d_kv_ws_o, st->d_kv_ws_ml};
    if (sm::kv::launch_mla<3, false>(kv, sh, st->d_kv_q, kq_scale, cfg, ws, latent_out, s) != cudaSuccess)
        return false;
    if (sinks != nullptr) {
        apply_mla_sinks_k<<<static_cast<unsigned>(rows), 256, 0, s>>>(
            ws.ml, sinks, latent_out, n_tok, cfg.splits, /*log2_bias=*/0.0f);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool sm120_mla_attention_q8_planar(const float* q_absorbed, const float* q_pe,
                                   const std::int8_t* q8_codes, const void* q8_scales_f16,
                                   const float* sinks, int n_head, int n_tok, int n_kv,
                                   int causal_window, float kq_scale,
                                   const std::int32_t* d_n_kv, const std::int32_t* sel_list, int n_sel,
                                   float* latent_out, void* stream) {
    if (!sm120_kv_q8_enabled() || !q_absorbed || !q_pe || !q8_codes || !q8_scales_f16 || !latent_out || !stream)
        return false;
    const int rows = n_head * n_tok;
    if (n_head < 1 || n_tok < 1 || rows > kMaxKvRows || n_kv < 1) return false;
    if (sel_list != nullptr && n_sel > 0 && n_tok > 1) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const int eff_len = (sel_list != nullptr && n_sel > 0) ? n_sel : n_kv;
    const int max_splits = static_cast<int>(std::min<std::size_t>(
        static_cast<std::size_t>(sm::kv::kMaxSplits),
        std::min<std::size_t>(kKvWsFloats / (static_cast<std::size_t>(rows) * sm::kv::kLatent),
                              static_cast<std::size_t>(kKvWsMlPairs / rows))));
    if (max_splits < 1) return false;

    pack_mla_q_k<<<static_cast<unsigned>(rows), 256, 0, s>>>(
        q_absorbed, q_pe, st->d_kv_q, n_head, n_tok, d_n_kv, st->d_kv_slot);

    const sm::kv::MlaShape sh{n_tok, n_head};
    sm::kv::MlaCacheQ8 kv{q8_codes, static_cast<const __half*>(q8_scales_f16), eff_len, causal_window,
                          d_n_kv != nullptr ? st->d_kv_slot : nullptr,
                          (sel_list != nullptr && n_sel > 0) ? sel_list : nullptr};
    sm::kv::HalfConfig fallback = sm::kv::default_mla_config(st->dev.card, kv, sh);
    sm::TuningQueryV2 q{};
    q.kernel = "mla_q8kv"; q.quant = sm::QuantV2::Q8_0;
    q.m = n_tok; q.n = n_head; q.k = eff_len;
    q.allow_pdl = sm120_pdl_enabled(); q.experts = 1; q.variant = "kv_heads=1";
    const sm::TuningResultV2 hit = lookup_v2(st->dev.card, q);
    sm::kv::HalfConfig cfg = (hit.found() && hit.usable())
        ? sm::config_or_default(hit, sm::to_half_kv_v2<sm::kv::HalfConfig>, fallback)
        : fallback;
    cfg.splits = std::max(1, std::min(cfg.splits, max_splits));
    cfg.sums = sm::kv::Sums::kF32;  // Q8_0 requires G::WIDE=true
    if (!sm120_pdl_enabled()) cfg.pdl = std::min(cfg.pdl, 1);

    const sm::kv::Workspace ws{st->d_kv_ws_o, st->d_kv_ws_ml};
    if (sm::kv::launch_mla(kv, sh, st->d_kv_q, kq_scale, cfg, ws, latent_out, s) != cudaSuccess)
        return false;
    if (sinks != nullptr) {
        // In kv_fp16_q8_sm120.cuh G::WIDE, w_k = exp2(y[k] - top - 4.0f), so l_s * 2^eref_s = 2^-4 * sum exp(score).
        apply_mla_sinks_k<<<static_cast<unsigned>(rows), 256, 0, s>>>(
            ws.ml, sinks, latent_out, n_tok, cfg.splits, /*log2_bias=*/4.0f);
    }
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// Task 14b: Blackwell TMA INT8 Prefill GEMM (prefill_sm120.cuh + v2 tables)
// ============================================================================

bool sm120_prefill_single_expert(int type, bool is_gate_up, const void* w_ptr,
                                 const float* x_f32, float* y_f32, int M, void* stream) {
    if (!sm120_prefill_enabled() || !w_ptr || !x_f32 || !y_f32 || !stream) return false;
    if (M < 32 || M > kPrefillMaxM || !aligned16(w_ptr)) return false;
    sm::WeightFormat wf{};
    sm::QuantV2 qv2{};
    if (!type_to_weight_format(type, wf) || !type_to_quant_v2(type, qv2)) return false;
    if ((sm::prefill::kFormats & sm::models::formats(wf)) == 0) return false;

    DevState* st = get_dev_state();
    if (!st) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const int K = 1536;
    const int N = is_gate_up ? 3072 : 1536;

    sm::prefill::Plan plan = is_gate_up
        ? sm::prefill::hy41::moe_routed_gate_up.plan(st->dev, st->pf_books, wf, M, /*experts=*/1)
        : sm::prefill::hy41::moe_routed_down.plan(st->dev, st->pf_books, wf, M, /*experts=*/1);
    if (plan.status != cudaSuccess || plan.progress_words > kPrefillProgWords) return false;

    sm::TuningQueryV2 q{};
    q.kernel = "tma_quant_gemm"; q.quant = qv2; q.m = M; q.n = N; q.k = K;
    q.allow_pdl = sm120_pdl_enabled(); q.experts = 1; q.variant = "act=q81";
    const sm::TuningResultV2 hit = lookup_v2(st->dev.card, q);
    if (hit.found() && hit.usable()) {
        plan.config = sm::config_or_default(
            hit, [&](const sm::KernelTuningV2& r) { return sm::to_quant_gemm_v2(r, plan.config); }, plan.config);
    }

    const int nb = K >> 5;
    const unsigned q_grid = static_cast<unsigned>(((M * nb) + 7) / 8);
    f32_to_sm120_q81_k<<<q_grid, 256, 0, s>>>(x_f32, st->d_pf_q8, st->d_pf_meta, M, K);
    const auto* w_u8 = static_cast<const std::uint8_t*>(w_ptr);
    if (cudaMemcpyAsync(st->d_pf_ptr, &w_u8, sizeof(w_u8), cudaMemcpyHostToDevice, s) != cudaSuccess)
        return false;

    sm::GroupedGemv<sm::ActQ81> g{};
    g.experts = sm::ExpertList{st->d_pf_ptr, st->d_pf_id, 1};
    g.x = sm::ActQ81{st->d_pf_q8, st->d_pf_meta};
    g.y = y_f32;
    g.M = M; g.N = N; g.K = K;
    g.shared_x = true; g.sum = false;
    const bool pdl = sm120_pdl_enabled();
    const cudaError_t rc = is_gate_up
        ? sm::prefill::hy41::moe_routed_gate_up(g, plan, st->d_pf_progress, s, pdl)
        : sm::prefill::hy41::moe_routed_down(g, plan, st->d_pf_progress, s, pdl);
    return rc == cudaSuccess;
}

// ============================================================================
// Task 15: Blackwell OverlappedMoe Partial-Residency Wrapper
// ============================================================================

struct Sm120OverlapMoe::Impl {
    DevState* dev_st = nullptr;
    sm::moe::OverlappedMoe step;
    sm::WeightFormat up_wf = sm::WeightFormat::IQ2_XXS;
    sm::WeightFormat dn_wf = sm::WeightFormat::IQ3_XXS;
    std::unique_ptr<sm::models::ExpertProduct<sm::hy41::ops::moe_routed_gate_up>> up_prod;
    std::unique_ptr<sm::models::ExpertProduct<sm::hy41::ops::moe_routed_down>> dn_prod;
    bool ready = false;
};

Sm120OverlapMoe::~Sm120OverlapMoe() { destroy(); }

void Sm120OverlapMoe::destroy() {
    if (impl) {
        delete impl;
        impl = nullptr;
    }
}

bool Sm120OverlapMoe::init(int n_layers, int up_type, int down_type, float routed_scale,
                           const void* pinned_probe, std::size_t probe_bytes, void* stream) {
    destroy();
    if (!sm120_enabled() || !stream || n_layers < 1) return false;
    sm::WeightFormat up_wf{}, dn_wf{};
    if (!type_to_weight_format(up_type, up_wf) || !type_to_weight_format(down_type, dn_wf)) return false;
    DevState* st = get_dev_state();
    if (!st) return false;

    auto p = std::make_unique<Impl>();
    p->dev_st = st;
    p->up_wf = up_wf;
    p->dn_wf = dn_wf;

    const sm::moe::ExpertShape shape = sm::hy41::expert_shape(up_wf, dn_wf, routed_scale);
    sm::moe::Link link{};
    if (pinned_probe != nullptr && probe_bytes >= (4u << 20)) {
        (void) sm::moe::measure_link(static_cast<const std::uint8_t*>(pinned_probe), probe_bytes,
                                     static_cast<cudaStream_t>(stream), &link);
    }
    const sm::moe::StepConfig cfg = sm::moe::default_step_config(link, shape);
    if (p->step.init(shape, n_layers, cfg) != cudaSuccess) return false;
    p->up_prod = std::make_unique<sm::models::ExpertProduct<sm::hy41::ops::moe_routed_gate_up>>(st->dev, up_wf);
    p->dn_prod = std::make_unique<sm::models::ExpertProduct<sm::hy41::ops::moe_routed_down>>(st->dev, dn_wf);
    if (p->up_prod->status() != cudaSuccess || p->dn_prod->status() != cudaSuccess) return false;
    p->ready = true;
    impl = p.release();
    return true;
}

bool Sm120OverlapMoe::set_tables(void* stream, const std::uint8_t* const* resident,
                                 const std::uint8_t* const* host) {
    if (!impl || !impl->ready || !stream) return false;
    return impl->step.set_tables(static_cast<cudaStream_t>(stream), resident, host) == cudaSuccess;
}

void Sm120OverlapMoe::set_bias(const float* bias_all_layers) {
    if (impl && impl->ready) impl->step.set_bias(bias_all_layers);
}

bool Sm120OverlapMoe::begin(void* stream) {
    if (!impl || !impl->ready || !stream) return false;
    return impl->step.begin(static_cast<cudaStream_t>(stream)) == cudaSuccess;
}

bool Sm120OverlapMoe::layer(void* stream, int layer_idx, const float* logits, const void* x_own_q8, float* out) {
    if (!impl || !impl->ready || !stream || !logits || !x_own_q8 || !out) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const int K = 1536;
    const int nb = K >> 5;
    own_to_sm120_act_k<<<1, 256, 0, s>>>(
        static_cast<const char*>(x_own_q8), act_row_size(K),
        nullptr, impl->dev_st->d_meta, K, row_dsz(K), 1, /*copy_q=*/false, /*need_sum=*/true);
    const sm::ActQ81 act{static_cast<const std::int8_t*>(x_own_q8), impl->dev_st->d_meta};
    return impl->step.layer(s, layer_idx, logits, act, out, *impl->up_prod, *impl->dn_prod) == cudaSuccess;
}

bool Sm120OverlapMoe::launch_step(void* graph_exec, void* stream) {
    if (!impl || !impl->ready || !graph_exec || !stream) return false;
    return impl->step.launch_step(static_cast<cudaGraphExec_t>(graph_exec), static_cast<cudaStream_t>(stream)) == cudaSuccess;
}

bool Sm120OverlapMoe::healthy() const {
    return impl != nullptr && impl->ready && impl->step.health() == cudaSuccess;
}

// ============================================================================
// Task 20: Blackwell Dual-GPU Fused AllReduce + RMSNorm + Q8_1 Wrapper
// ============================================================================

namespace {
struct LocalDevScope {
    int prev = -1;
    cudaError_t err = cudaSuccess;
    explicit LocalDevScope(int d) {
        err = cudaGetDevice(&prev);
        if (err == cudaSuccess && prev != d) err = cudaSetDevice(d);
    }
    ~LocalDevScope() {
        if (prev >= 0) (void) cudaSetDevice(prev);
    }
    cudaError_t error() const noexcept { return err; }
};
}  // namespace

struct Sm120AllReduce::Impl {
    sm::tp::Channel ch{};
    sm::tp::SyncConfig cfg{};
    int max_rows = 0;
    std::int8_t* d_q[2] = {nullptr, nullptr};
    sm::Q81Meta* d_meta[2] = {nullptr, nullptr};
    bool ready = false;
};

Sm120AllReduce::~Sm120AllReduce() { destroy(); }

void Sm120AllReduce::destroy() {
    if (!impl) return;
    for (int r = 0; r < 2; ++r) {
        if (impl->d_q[r] || impl->d_meta[r]) {
            const LocalDevScope on(impl->ch.device[r]);
            if (impl->d_q[r])    { cudaFree(impl->d_q[r]);    impl->d_q[r] = nullptr; }
            if (impl->d_meta[r]) { cudaFree(impl->d_meta[r]); impl->d_meta[r] = nullptr; }
        }
    }
    if (impl->ready) (void) sm::tp::destroy_channel(&impl->ch);
    delete impl;
    impl = nullptr;
}

bool Sm120AllReduce::init(int dev0, int dev1, int max_rows, bool try_peer) {
    destroy();
    if (!is_device_blackwell(dev0) || !is_device_blackwell(dev1) || max_rows < 1) return false;
    auto p = std::make_unique<Impl>();
    p->max_rows = max_rows;
    cudaError_t rc = cudaErrorPeerAccessUnsupported;
    if (try_peer && dev0 != dev1) {
        rc = sm::tp::create_channel(&p->ch, dev0, dev1, sm::tp::Transport::kPeer, max_rows);
    }
    if (rc != cudaSuccess) {
        rc = sm::tp::create_channel(&p->ch, dev0, dev1, sm::tp::Transport::kPinned, max_rows);
    }
    if (rc != cudaSuccess) return false;
    p->cfg = sm::tp::default_config(p->ch);

    for (int r = 0; r < 2; ++r) {
        const LocalDevScope on(p->ch.device[r]);
        if (on.error() != cudaSuccess ||
            cudaMalloc(&p->d_q[r], static_cast<std::size_t>(max_rows) * sm::tp::kMaxD) != cudaSuccess ||
            cudaMalloc(&p->d_meta[r], static_cast<std::size_t>(max_rows) * (sm::tp::kMaxD / 32) * sizeof(sm::Q81Meta)) != cudaSuccess) {
            for (int k = 0; k <= r; ++k) {
                const LocalDevScope off(p->ch.device[k]);
                if (p->d_q[k])    cudaFree(p->d_q[k]);
                if (p->d_meta[k]) cudaFree(p->d_meta[k]);
            }
            (void) sm::tp::destroy_channel(&p->ch);
            return false;
        }
    }
    p->ready = true;
    impl = p.release();
    return true;
}

bool Sm120AllReduce::reset() {
    if (!impl || !impl->ready) return false;
    return sm::tp::reset_channel(impl->ch) == cudaSuccess;
}

bool Sm120AllReduce::launch(int rank, const float* part, const float* residual, const float* gamma,
                            float* hidden, void* out_own_q8, int M, int D, float eps, void* stream, bool pdl) {
    if (!impl || !impl->ready || rank < 0 || rank > 1 || !part || !stream) return false;
    if (M < 1 || M > impl->max_rows || D < 32 || D > sm::tp::kMaxD || (D & 31) != 0) return false;
    sm::tp::SyncJob job{};
    job.part = part;
    job.elem = sm::tp::Elem::kF32;
    job.residual = residual;
    job.gamma = gamma;
    job.hidden = hidden;
    job.q = impl->d_q[rank];
    job.meta = impl->d_meta[rank];
    job.eps = eps;
    job.M = M;
    job.D = D;
    const auto s = static_cast<cudaStream_t>(stream);
    if (sm::tp::launch_allreduce(impl->ch, rank, job, impl->cfg, s, pdl) != cudaSuccess) return false;
    if (out_own_q8 != nullptr) {
        const LocalDevScope on(impl->ch.device[rank]);
        const int work = std::max(M * (D >> 4), M * (D >> 5));
        const unsigned grid = static_cast<unsigned>(std::max(1, (work + 255) / 256));
        sm120_to_own_act_k<<<grid, 256, 0, s>>>(
            impl->d_q[rank], impl->d_meta[rank],
            static_cast<char*>(out_own_q8), act_row_size(D), D, row_dsz(D), M);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool Sm120AllReduce::launch_local(const float* part0, const float* part1, const float* residual, const float* gamma,
                                  float* hidden, void* out_own_q8, int M, int D, float eps, void* stream, bool pdl) {
    if (!part0 || !part1 || !stream || M < 1 || D < 32 || D > sm::tp::kMaxD || (D & 31) != 0) return false;
    DevState* st = get_dev_state();
    if (!st) return false;
    if (static_cast<std::size_t>(M) * static_cast<std::size_t>(D) > st->q8_cap ||
        static_cast<std::size_t>(M) * static_cast<std::size_t>(D >> 5) > st->meta_cap)
        return false;
    sm::tp::SyncJob job{};
    job.part = part0;
    job.elem = sm::tp::Elem::kF32;
    job.residual = residual;
    job.gamma = gamma;
    job.hidden = hidden;
    job.q = st->d_q8;
    job.meta = st->d_meta;
    job.eps = eps;
    job.M = M;
    job.D = D;
    const auto s = static_cast<cudaStream_t>(stream);
    if (sm::tp::launch_local(job, part1, /*late_trigger=*/true, s, pdl) != cudaSuccess) return false;
    if (out_own_q8 != nullptr) {
        const int work = std::max(M * (D >> 4), M * (D >> 5));
        const unsigned grid = static_cast<unsigned>(std::max(1, (work + 255) / 256));
        sm120_to_own_act_k<<<grid, 256, 0, s>>>(
            st->d_q8, st->d_meta, static_cast<char*>(out_own_q8), act_row_size(D), D, row_dsz(D), M);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool Sm120AllReduce::status_ok() const {
    return impl != nullptr && impl->ready && sm::tp::read_status(impl->ch) == sm::tp::kOk;
}

bool Sm120AllReduce::using_peer() const {
    return impl != nullptr && impl->ready && sm::tp::uses_peer(impl->ch.transport);
}

}  // namespace strata::hy4_flash::own
