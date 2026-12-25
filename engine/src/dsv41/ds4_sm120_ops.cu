// engine/src/dsv41/ds4_sm120_ops.cu
// Cleanroom Selective Blackwell Wave 2 (sm_120a) Dispatch for DeepSeek-V4.1-Flash (`strata-dsv41`).
//
// Wires ONLY verified compatible high-ROI kernels from `strata/cuda/sm120/dsv41_sm120.cuh`:
//   1. `dsv41::attn_wo_a_grouped` (8 x [1024 x 4096], Q8_0 / Q6_K / BF16) + dense GEMVs (`wq_a`, `wq_b`, `wkv`, `wo_b`, `lm_head`).
//   2. Routed MoE `gate_up` (contiguous N=4608 or kSlack-gapped split N=2304) & `down` (5120 x 2304) for
//      IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / Q4_K with v2 tuning tables (`table_adapters_v2.hpp`).
//   3. Strictly NEVER calls `dsv41::attention*` or `dsv41::index_topk` (deleted at compile time in Wave 0 Patch 6).
//
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include "ds4_sm120_bridge.cuh"
#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"

#if DS4_HAS_SM120_WAVE2

#include "strata/cuda/sm120/dsv41_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace ds4_sm120_cb {
#include "strata/quant/strata-quant-common.h"
}

namespace strata::ds4::sm120 {

namespace {

namespace sm = strata::cuda::sm120;
namespace gg = strata::ds4::gguf;
namespace iq_ds4 = strata::ds4::gguf::iq;

constexpr int kMaxDevs = 16;
constexpr int kMaxKAct = 32768;
constexpr int kMaxM = 8;
constexpr int kMaxExperts = 8;

struct Ptr8 {
    const std::uint8_t* p[8];
};

__global__ void store_ptr8_kernel(const std::uint8_t** dst, std::int32_t* ids, Ptr8 src) {
    const int i = threadIdx.x;
    if (i < 8) {
        dst[i] = src.p[i];
        ids[i] = i;
    }
}

__global__ void prep_moe_ptrs_kernel(const unsigned long long* __restrict__ plan_ptr, int k,
                                     size_t tr0, size_t tr1, size_t tr2,
                                     const std::uint8_t** w1_out, const std::uint8_t** w3_out,
                                     const std::uint8_t** w2_out, std::int32_t* ids_out) {
    const int i = threadIdx.x;
    if (i < k) {
        const unsigned long long base = plan_ptr[i];
        if (base != 0ull) {
            const auto* b = reinterpret_cast<const std::uint8_t*>(base);
            w1_out[i] = b + tr0;
            w3_out[i] = b + tr1;
            w2_out[i] = b + tr2;
            ids_out[i] = i;
        } else {
            w1_out[i] = nullptr;
            w3_out[i] = nullptr;
            w2_out[i] = nullptr;
            ids_out[i] = -1;
        }
    }
}

__device__ __forceinline__ float ds4_swiglu_exact(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv);
}

// Clamped SwiGLU from contiguous [gate | up] layout ([k][2 * n_ff]) into h ([k][n_ff]), skipping empty ids[e] < 0.
__global__ void swiglu_fused_t1_kernel(const float* __restrict__ gu, const std::int32_t* __restrict__ ids,
                                       int k, int n_ff, float limit, float* __restrict__ h) {
    const int e = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= k || c >= n_ff || ids[e] < 0) return;
    const float* row = gu + (size_t) e * (size_t) (2 * n_ff);
    h[(size_t) e * (size_t) n_ff + c] = ds4_swiglu_exact(row[c], row[n_ff + c], limit);
}

// Clamped SwiGLU from separate gate ([k][n_ff]) and up ([k][n_ff]) buffers (kSlack-gapped blobs), skipping ids[e] < 0.
__global__ void swiglu_split_t1_kernel(const float* __restrict__ gbuf, const float* __restrict__ ubuf,
                                       const std::int32_t* __restrict__ ids,
                                       int k, int n_ff, float limit, float* __restrict__ h) {
    const int e = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= k || c >= n_ff || ids[e] < 0) return;
    const size_t idx = (size_t) e * (size_t) n_ff + c;
    h[idx] = ds4_swiglu_exact(gbuf[idx], ubuf[idx], limit);
}

struct DevState {
    std::atomic<int> init_state{0};   // 0=uninit, 1=ready, -1=disabled/unsupported
    bool is_sm120 = false;
    sm::models::Device dev{};
    std::int8_t* q8 = nullptr;
    sm::Q81Meta* meta = nullptr;
    const std::uint8_t** wo_ptrs = nullptr;
    std::int32_t* wo_ids = nullptr;
    const std::uint8_t** w1_ptrs = nullptr;
    const std::uint8_t** w3_ptrs = nullptr;
    const std::uint8_t** w2_ptrs = nullptr;
    std::int32_t* moe_ids = nullptr;
    float* gu_tmp = nullptr;   // kMaxExperts * 4608 floats (also serves g_tmp + u_tmp)
    std::mutex mu;
};

DevState g_devs[kMaxDevs];

bool env_flag_on(const char* name, bool def_on) {
    const char* v = std::getenv(name);
    if (v == nullptr) return def_on;
    return std::atoi(v) != 0;
}

bool env_sm120_enabled() {
    static const bool on = env_flag_on("DS4_SM120_WAVE2", true);
    return on;
}

bool env_woa_enabled() {
    static const bool on = env_flag_on("DS4_SM120_WOA", true);
    return on;
}

bool env_dense_enabled() {
    static const bool on = env_flag_on("DS4_SM120_DENSE", true);
    return on;
}

bool env_moe_enabled() {
    static const bool on = env_flag_on("DS4_SM120_MOE", true);
    return on;
}

bool env_moe_iq_enabled() {
    // Zero-spill ds4_iq fused gate+up+SwiGLU beats sm120::iq by 7-17% at T=1 on PRO 6000;
    // keep Q4_K enabled by default (+7-14%) and IQ2/IQ3 opt-in via DS4_SM120_MOE_IQ=1.
    static const bool on = env_flag_on("DS4_SM120_MOE_IQ", false);
    return on;
}

bool ensure_device(int dev_id, DevState*& out) {
    if (!env_sm120_enabled() || dev_id < 0 || dev_id >= kMaxDevs) return false;
    DevState& st = g_devs[dev_id];
    const int s = st.init_state.load(std::memory_order_acquire);
    if (s == 1) {
        out = &st;
        return st.is_sm120;
    }
    if (s < 0) return false;

    std::lock_guard<std::mutex> lk(st.mu);
    if (st.init_state.load(std::memory_order_relaxed) != 0) {
        out = &st;
        return st.is_sm120;
    }

    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev_id) != cudaSuccess) {
        (void) cudaGetLastError();
        st.init_state.store(-1, std::memory_order_release);
        return false;
    }
    if (maj != 12 || min != 0) {
        st.is_sm120 = false;
        st.init_state.store(-1, std::memory_order_release);
        return false;
    }

    if (sm::models::init_device(&st.dev, dev_id) != cudaSuccess) {
        (void) cudaGetLastError();
        st.init_state.store(-1, std::memory_order_release);
        return false;
    }

    // Register all Strata public GGUF codebooks with verified units (Wave 0 Patch 5 compliant).
    std::vector<std::uint8_t> mag_iq2xxs(256 * 8), mag_iq2xs(512 * 8), mag_iq2s(1024 * 8);
    std::vector<std::uint8_t> mag_iq3xxs(256 * 4), mag_iq3s(512 * 4);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2xxs[c * 8 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq2xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2xs[c * 8 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq2xs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 1024; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2s[c * 8 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq2s_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 4; ++j)
            mag_iq3xxs[c * 4 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq3xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 4; ++j)
            mag_iq3s[c * 4 + j] = static_cast<std::uint8_t>((ds4_sm120_cb::iq3s_grid[c] >> (8 * j)) & 0xFFu);

    const bool cb_ok =
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_XXS, mag_iq2xxs.data(), 256, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_XS,  mag_iq2xs.data(),  512, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ2_S,   mag_iq2s.data(),  1024, 8, 0.125f) == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ3_XXS, mag_iq3xxs.data(), 256, 4, 0.25f)  == cudaSuccess &&
        sm::models::register_codebook(&st.dev, sm::WeightFormat::IQ3_S,   mag_iq3s.data(),   512, 4, 1.0f)   == cudaSuccess &&
        sm::models::register_levels(&st.dev, ds4_sm120_cb::kvalues_iq4nl) == cudaSuccess;

    const size_t q8_bytes = (size_t) kMaxM * kMaxKAct;
    const size_t meta_bytes = (size_t) kMaxM * (kMaxKAct / 32) * sizeof(sm::Q81Meta);
    const bool mem_ok =
        cb_ok &&
        cudaMalloc(&st.q8, q8_bytes) == cudaSuccess &&
        cudaMalloc(&st.meta, meta_bytes) == cudaSuccess &&
        cudaMalloc(&st.wo_ptrs, 8 * sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.wo_ids, 8 * sizeof(std::int32_t)) == cudaSuccess &&
        cudaMalloc(&st.w1_ptrs, kMaxExperts * sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.w3_ptrs, kMaxExperts * sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.w2_ptrs, kMaxExperts * sizeof(const std::uint8_t*)) == cudaSuccess &&
        cudaMalloc(&st.moe_ids, kMaxExperts * sizeof(std::int32_t)) == cudaSuccess &&
        cudaMalloc(&st.gu_tmp, (size_t) kMaxExperts * 4608u * sizeof(float)) == cudaSuccess;

    if (!mem_ok) {
        (void) cudaGetLastError();
        if (st.q8) cudaFree(st.q8);
        if (st.meta) cudaFree(st.meta);
        if (st.wo_ptrs) cudaFree(st.wo_ptrs);
        if (st.wo_ids) cudaFree(st.wo_ids);
        if (st.w1_ptrs) cudaFree(st.w1_ptrs);
        if (st.w3_ptrs) cudaFree(st.w3_ptrs);
        if (st.w2_ptrs) cudaFree(st.w2_ptrs);
        if (st.moe_ids) cudaFree(st.moe_ids);
        if (st.gu_tmp) cudaFree(st.gu_tmp);
        st.q8 = nullptr; st.meta = nullptr;
        sm::models::release_device(&st.dev);
        st.init_state.store(-1, std::memory_order_release);
        return false;
    }

    st.is_sm120 = true;
    st.init_state.store(1, std::memory_order_release);
    out = &st;
    return true;
}

inline sm::TuningResultV2 find_tier_tuning(const sm::Card& card, const sm::TuningQueryV2& q) {
    if (card.tier == sm::Tier::BW_BIG) return sm::find_bw_big_tuning_v2(q);
    if (card.tier == sm::Tier::BW_MID) return sm::find_bw_mid_tuning_v2(q);
    return sm::find_bw_small_tuning_v2(q);
}

inline bool map_dense_fmt(int gg_fmt, int gg_ktype, sm::WeightFormat& wf, sm::QuantV2& qv) {
    if (gg_fmt == gg::kFmtQ8_0) {
        wf = sm::WeightFormat::Q8_0;
        qv = sm::QuantV2::Q8_0;
        return true;
    }
    if (gg_fmt == gg::kFmtBF16) {
        wf = sm::WeightFormat::BF16;
        qv = sm::QuantV2::BF16;
        return true;
    }
    if (gg_fmt == gg::kFmtGG && gg_ktype == iq_ds4::kQ6_K) {
        wf = sm::WeightFormat::Q6_K;
        qv = sm::QuantV2::Q6_K;
        return true;
    }
    return false;
}

inline bool map_moe_fmt(int t, sm::WeightFormat& wf, sm::QuantV2& qv, sm::iq::Format& iqf, bool& is_q4) {
    is_q4 = false;
    switch (t) {
        case iq_ds4::kIQ2_XXS: wf = sm::WeightFormat::IQ2_XXS; qv = sm::QuantV2::IQ2_XXS; iqf = sm::iq::Format::kIQ2_XXS; return true;
        case iq_ds4::kIQ2_XS:  wf = sm::WeightFormat::IQ2_XS;  qv = sm::QuantV2::IQ2_XS;  iqf = sm::iq::Format::kIQ2_XS;  return true;
        case iq_ds4::kIQ2_S:   wf = sm::WeightFormat::IQ2_S;   qv = sm::QuantV2::IQ2_S;   iqf = sm::iq::Format::kIQ2_S;   return true;
        case iq_ds4::kIQ3_XXS: wf = sm::WeightFormat::IQ3_XXS; qv = sm::QuantV2::IQ3_XXS; iqf = sm::iq::Format::kIQ3_XXS; return true;
        case iq_ds4::kIQ3_S:   wf = sm::WeightFormat::IQ3_S;   qv = sm::QuantV2::IQ3_S;   iqf = sm::iq::Format::kIQ3_S;   return true;
        case iq_ds4::kQ4_K:    wf = sm::WeightFormat::Q4_K;    qv = sm::QuantV2::Q4_K;    is_q4 = true; return true;
        default: return false;
    }
}

template <const sm::models::Op& kOp>
bool run_dense_op(DevState& st, sm::WeightFormat wf, sm::QuantV2 qv, const std::uint8_t* raw,
                  const float* x, float* y, int T, cudaStream_t s) {
    if (wf == sm::WeightFormat::BF16) {
        sm::GroupedGemv<sm::ActF32> g{};
        g.dense = raw;
        g.x = {x};
        g.y = y;
        g.M = T;
        g.shared_x = true;
        sm::models::Plan p = sm::models::make_plan<kOp, sm::ActF32>(st.dev, wf, T, 1, false, /*pdl=*/false);
        if (p.status != cudaSuccess) return false;
        const sm::TuningResultV2 hit = find_tier_tuning(
            st.dev.card, {"dense_gemv", qv, T, kOp.N, kOp.K, st.dev.card.sm_count, st.dev.card.vram_gb, false, 1, "act=f32,sum=0,shared_x=1"});
        p.dense_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_dense_v2<sm::dense::Config>(r); }, p.dense_config);
        return sm::models::run<kOp, sm::ActF32, sm::models::kAnyFormat>(st.dev, wf, g, s, false, &p) == cudaSuccess;
    }
    if (sm::act::launch_quantize<std::int8_t>(x, st.q8, st.meta, T, kOp.K, s, false) != cudaSuccess) return false;
    sm::GroupedGemv<sm::ActQ81> g{};
    g.dense = raw;
    g.x = {st.q8, st.meta};
    g.y = y;
    g.M = T;
    g.shared_x = true;
    sm::models::Plan p = sm::models::make_plan<kOp, sm::ActQ81>(st.dev, wf, T, 1, false, /*pdl=*/true);
    if (p.status != cudaSuccess) return false;
    const sm::TuningResultV2 hit = find_tier_tuning(
        st.dev.card, {"dense_gemv", qv, T, kOp.N, kOp.K, st.dev.card.sm_count, st.dev.card.vram_gb, true, 1, "act=q81,sum=0,shared_x=1"});
    p.dense_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_dense_v2<sm::dense::Config>(r); }, p.dense_config);
    return sm::models::run<kOp, sm::ActQ81, sm::models::kAnyFormat>(st.dev, wf, g, s, true, &p) == cudaSuccess;
}

bool launch_moe_gemv_q81(DevState& st, int t, sm::WeightFormat wf, sm::QuantV2 qv, sm::iq::Format iqf, bool is_q4,
                         const std::uint8_t* const* ptrs, const std::int32_t* ids, int k, int N, int K,
                         bool shared_x, float* y, cudaStream_t s) {
    (void) t;
    sm::GroupedGemv<sm::ActQ81> g{};
    g.experts = {ptrs, ids, k};
    g.x = {st.q8, st.meta};
    g.y = y;
    g.M = 1;
    g.N = N;
    g.K = K;
    g.shared_x = shared_x;
    g.sum = false;
    const std::string_view var = shared_x ? std::string_view("act=q81,sum=0,shared_x=1")
                                          : std::string_view("act=q81,sum=0,shared_x=0");
    if (is_q4) {
        sm::q4::Config cfg = sm::q4::default_config<sm::ActQ81>(
            st.dev.card, sm::q4::Format::Q4_K, 1, N, K, k, /*pdl=*/true, /*early=*/false, false, /*list=*/true);
        const sm::TuningResultV2 hit = find_tier_tuning(
            st.dev.card, {"q4_gemv_sm120", qv, 1, N, K, st.dev.card.sm_count, st.dev.card.vram_gb, true, k, var});
        cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_q4_v2<sm::q4::Config>(r); }, cfg);
        return sm::q4::launch_as<sm::q4::Format::Q4_K>(g, cfg, s, true) == cudaSuccess;
    }
    const sm::iq::Book& bk = st.dev.book[static_cast<int>(wf)];
    sm::iq::Config cfg = sm::iq::default_config(st.dev.card, bk, 1, N, K, k, false, false);
    const sm::TuningResultV2 hit = find_tier_tuning(
        st.dev.card, {"iq_sm120", qv, 1, N, K, st.dev.card.sm_count, st.dev.card.vram_gb, true, k, var});
    cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_iq_v2(r, cfg); }, cfg);
    switch (iqf) {
        case sm::iq::Format::kIQ2_XXS: return sm::iq::launch_as<sm::iq::Format::kIQ2_XXS>(g, cfg, s, true) == cudaSuccess;
        case sm::iq::Format::kIQ2_XS:  return sm::iq::launch_as<sm::iq::Format::kIQ2_XS>(g, cfg, s, true) == cudaSuccess;
        case sm::iq::Format::kIQ2_S:   return sm::iq::launch_as<sm::iq::Format::kIQ2_S>(g, cfg, s, true) == cudaSuccess;
        case sm::iq::Format::kIQ3_XXS: return sm::iq::launch_as<sm::iq::Format::kIQ3_XXS>(g, cfg, s, true) == cudaSuccess;
        case sm::iq::Format::kIQ3_S:   return sm::iq::launch_as<sm::iq::Format::kIQ3_S>(g, cfg, s, true) == cudaSuccess;
        default: return false;
    }
}

}  // namespace

bool enabled_on_device() {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    DevState* st = nullptr;
    return ensure_device(dev_id, st);
}

bool wo_a_grouped(const void* const* raw_ptrs, int gg_fmt, int gg_ktype, int n_groups, int n_out, int k_in,
                  const float* x, float* y, int T, cudaStream_t s) {
    if (!env_woa_enabled()) return false;
    if (T != 1 || n_groups != 8 || n_out != 1024 || k_in != 4096 || raw_ptrs == nullptr || x == nullptr || y == nullptr)
        return false;
    if (((uintptr_t) x & 15u) != 0u || ((uintptr_t) y & 15u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    if (!map_dense_fmt(gg_fmt, gg_ktype, wf, qv)) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    Ptr8 p8{};
    for (int i = 0; i < 8; ++i) {
        if (raw_ptrs[i] == nullptr || ((uintptr_t) raw_ptrs[i] & 15u) != 0u) return false;
        p8.p[i] = static_cast<const std::uint8_t*>(raw_ptrs[i]);
    }
    store_ptr8_kernel<<<1, 32, 0, s>>>(st->wo_ptrs, st->wo_ids, p8);

    if (wf == sm::WeightFormat::BF16) {
        sm::GroupedGemv<sm::ActF32> g{};
        g.experts = {st->wo_ptrs, st->wo_ids, 8};
        g.x = {x};
        g.y = y;
        g.M = 1;
        g.shared_x = false;
        sm::models::Plan p = sm::dsv41::attn_wo_a_grouped.plan<sm::ActF32>(st->dev, wf, 1, 8, false, false);
        if (p.status != cudaSuccess) return false;
        const sm::TuningResultV2 hit = find_tier_tuning(
            st->dev.card, {"dense_gemv", qv, 1, 1024, 4096, st->dev.card.sm_count, st->dev.card.vram_gb, false, 8, "act=f32,sum=0,shared_x=0"});
        p.dense_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_dense_v2<sm::dense::Config>(r); }, p.dense_config);
        return sm::dsv41::attn_wo_a_grouped(st->dev, wf, g, s, false, &p) == cudaSuccess;
    }

    // Quantize all 8 x 4096 rows in a single launch, then dispatch 1 grouped 8x(1024x4096) Wave 2 kernel.
    if (sm::act::launch_quantize<std::int8_t>(x, st->q8, st->meta, 8, 4096, s, false) != cudaSuccess) return false;
    sm::GroupedGemv<sm::ActQ81> g{};
    g.experts = {st->wo_ptrs, st->wo_ids, 8};
    g.x = {st->q8, st->meta};
    g.y = y;
    g.M = 1;
    g.shared_x = false;
    sm::models::Plan p = sm::dsv41::attn_wo_a_grouped.plan<sm::ActQ81>(st->dev, wf, 1, 8, false, true);
    if (p.status != cudaSuccess) return false;
    const sm::TuningResultV2 hit = find_tier_tuning(
        st->dev.card, {"dense_gemv", qv, 1, 1024, 4096, st->dev.card.sm_count, st->dev.card.vram_gb, true, 8, "act=q81,sum=0,shared_x=0"});
    p.dense_config = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_dense_v2<sm::dense::Config>(r); }, p.dense_config);
    return sm::dsv41::attn_wo_a_grouped(st->dev, wf, g, s, true, &p) == cudaSuccess;
}

bool dense_mv(const void* raw, int gg_fmt, int gg_ktype, int n_out, int k_in, const float* x, float* y, int T,
              cudaStream_t s) {
    if (!env_dense_enabled()) return false;
    if (raw == nullptr || x == nullptr || y == nullptr) return false;
    if (T != 1 && T != 4 && T != 8) return false;
    if (((uintptr_t) raw & 15u) != 0u || ((uintptr_t) x & 15u) != 0u || ((uintptr_t) y & 15u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    if (!map_dense_fmt(gg_fmt, gg_ktype, wf, qv)) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    const auto* w = static_cast<const std::uint8_t*>(raw);
    if (n_out == 1280 && k_in == 5120) return run_dense_op<sm::dsv41::ops::attn_wq_a>(*st, wf, qv, w, x, y, T, s);
    // Legacy q8_mv_kernel is ~2% faster on wq_b Q8_0 (32768x1280); sm120 wins +4% BF16 / +21% Q6_K.
    if (n_out == 32768 && k_in == 1280 && wf != sm::WeightFormat::Q8_0)
        return run_dense_op<sm::dsv41::ops::attn_wq_b>(*st, wf, qv, w, x, y, T, s);
    if (n_out == 512 && k_in == 5120 && wf != sm::WeightFormat::Q6_K)
        return run_dense_op<sm::dsv41::ops::attn_wkv>(*st, wf, qv, w, x, y, T, s);
    if (n_out == 5120 && k_in == 8192) return run_dense_op<sm::dsv41::ops::attn_wo_b>(*st, wf, qv, w, x, y, T, s);
    if (n_out == 129280 && k_in == 5120) return run_dense_op<sm::dsv41::ops::lm_head>(*st, wf, qv, w, x, y, T, s);
    return false;
}

bool moe_gate_up_t1(const unsigned long long* plan_ptr, const size_t tr[3], int tg, int k, int n_embd, int n_ff,
                    float limit, const float* x, float* h, cudaStream_t s, bool force_iq) {
    if (!env_moe_enabled()) return false;
    if (plan_ptr == nullptr || x == nullptr || h == nullptr) return false;
    if (k < 1 || k > kMaxExperts || n_embd != 5120 || n_ff != 2304) return false;
    if (((uintptr_t) x & 15u) != 0u || (tr[0] & 15u) != 0u || (tr[1] & 15u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    sm::iq::Format iqf{};
    bool is_q4 = false;
    if (!map_moe_fmt(tg, wf, qv, iqf, is_q4)) return false;
    if (!is_q4 && !force_iq && !env_moe_iq_enabled()) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    prep_moe_ptrs_kernel<<<1, 32, 0, s>>>(plan_ptr, k, tr[0], tr[1], tr[2], st->w1_ptrs, st->w3_ptrs, st->w2_ptrs,
                                          st->moe_ids);
    if (sm::act::launch_quantize<std::int8_t>(x, st->q8, st->meta, 1, n_embd, s, false) != cudaSuccess) return false;

    const size_t rb = sm::models::row_bytes(wf, n_embd);
    const dim3 sw_grid((unsigned) ((n_ff + 255) / 256), (unsigned) k);
    if (w1_w3_contiguous(tr[0], tr[1], (size_t) n_ff, rb)) {
        // Contiguous [w1; w3]: single fused N = 4608 Wave 2 grouped GEMV.
        if (!launch_moe_gemv_q81(*st, tg, wf, qv, iqf, is_q4, st->w1_ptrs, st->moe_ids, k, 2 * n_ff, n_embd,
                                 /*shared_x=*/true, st->gu_tmp, s))
            return false;
        swiglu_fused_t1_kernel<<<sw_grid, 256, 0, s>>>(st->gu_tmp, st->moe_ids, k, n_ff, limit, h);
    } else {
        // kSlack gap between w1 (tr[0]) and w3 (tr[1]): split N = 2304 dispatch without moving weight blobs.
        float* g_tmp = st->gu_tmp;
        float* u_tmp = st->gu_tmp + (size_t) k * (size_t) n_ff;
        if (!launch_moe_gemv_q81(*st, tg, wf, qv, iqf, is_q4, st->w1_ptrs, st->moe_ids, k, n_ff, n_embd,
                                 /*shared_x=*/true, g_tmp, s))
            return false;
        if (!launch_moe_gemv_q81(*st, tg, wf, qv, iqf, is_q4, st->w3_ptrs, st->moe_ids, k, n_ff, n_embd,
                                 /*shared_x=*/true, u_tmp, s))
            return false;
        swiglu_split_t1_kernel<<<sw_grid, 256, 0, s>>>(g_tmp, u_tmp, st->moe_ids, k, n_ff, limit, h);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_down_t1(const unsigned long long* plan_ptr, const size_t tr[3], int td, int k, int n_embd, int n_ff,
                 const float* h, float* part, cudaStream_t s, bool force_iq) {
    if (!env_moe_enabled()) return false;
    if (plan_ptr == nullptr || h == nullptr || part == nullptr) return false;
    if (k < 1 || k > kMaxExperts || n_embd != 5120 || n_ff != 2304) return false;
    if (((uintptr_t) h & 15u) != 0u || ((uintptr_t) part & 15u) != 0u || (tr[2] & 15u) != 0u) return false;
    sm::WeightFormat wf;
    sm::QuantV2 qv;
    sm::iq::Format iqf{};
    bool is_q4 = false;
    if (!map_moe_fmt(td, wf, qv, iqf, is_q4)) return false;
    if (!is_q4 && !force_iq && !env_moe_iq_enabled()) return false;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    DevState* st = nullptr;
    if (!ensure_device(dev_id, st)) return false;

    prep_moe_ptrs_kernel<<<1, 32, 0, s>>>(plan_ptr, k, tr[0], tr[1], tr[2], st->w1_ptrs, st->w3_ptrs, st->w2_ptrs,
                                          st->moe_ids);
    if (sm::act::launch_quantize<std::int8_t>(h, st->q8, st->meta, k, n_ff, s, false) != cudaSuccess) return false;
    if (!launch_moe_gemv_q81(*st, td, wf, qv, iqf, is_q4, st->w2_ptrs, st->moe_ids, k, n_embd, n_ff,
                             /*shared_x=*/false, part, s))
        return false;
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::ds4::sm120

#endif  // DS4_HAS_SM120_WAVE2
