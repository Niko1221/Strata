#pragma once
// =============================================================================
// ncsy_xe2.hpp - Cleanroom Wave-3 Intel Arc Pro B70 / B580 (Xe2 bmg-g31/g21)
// adapter layer for NemoChonk-Nano-95B-A7B SYCL (ncsy).
//
// Strictly A/B-gated opt-in modules (GRF128, 0 B spills, 100% bit-exact DMTP-5):
//   - NCSY_XE2_IQX        : xe2_iq_fast_unpack_dpas (iqa for IQ3_S_A/IQ3_XXS_A, iqx/gemm2 for IQ2_*)
//   - NCSY_XE2_GEMM2_JOBS : xe2_splitk_narrow_gemv fused multi-matrix narrow projection lists (GDP & DSA Q/K/V/idx)
//   - NCSY_XE2_ROUTER     : xe2_fused_router_topk_permute (1-launch F32 gate GEMV + sigmoid+bias + top-10 * 3.16f)
//   - NCSY_XE2_NORM3      : xe2_fused_residual_rmsnorm_q8_1 (1-launch RMSNorm + Q8_K batch quantize)
// =============================================================================
#include "ncsy_iq.hpp"

#include <sycl/sycl.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ncsy {

// Wave-3 compact Xe2 tile codec IDs (extending ncsy_iq.hpp 31..56)
enum : int {
    C_XE2_IQ2_XXS   = 57,
    C_XE2_IQ2_XS    = 58,
    C_XE2_IQ2_S     = 59,
    C_XE2_IQ3_XXS_A = 60,
    C_XE2_IQ3_S_A   = 61,
    C_XE2_IQ3_XXS   = 62,  // compact Iq3Compact (supports gemm2 & fused gemm2_jobs)
    C_XE2_IQ3_S     = 63,  // compact Iq3Compact (supports gemm2 & fused gemm2_jobs)
    C_XE2_IQ4_XS    = 64,  // compact IQ4_XS (supports gemm2 & fused gemm2_jobs)
    C_XE2_Q4_K      = 65,  // compact Q4_K (supports gemm2 & fused gemm2_jobs)
    C_XE2_Q8_0      = 66,  // compact Q8_0 (supports gemm2 & fused gemm2_jobs, Act::Q8_0)
};

inline constexpr bool is_xe2_iq(int code) {
    return code >= C_XE2_IQ2_XXS && code <= C_XE2_Q8_0;
}

inline constexpr bool is_xe2_jobs_code(int code) {
    return (code >= C_XE2_IQ2_XXS && code <= C_XE2_IQ2_S) ||
           (code >= C_XE2_IQ3_XXS && code <= C_XE2_Q8_0);
}

inline constexpr bool xe2_uses_q8_0(int xe2_code) {
    return xe2_code == C_XE2_Q8_0;
}

inline constexpr int xe2_iq_code_for(int wire_code) {
    switch (wire_code) {
        case C_IQ2_XXS: return C_XE2_IQ2_XXS;
        case C_IQ2_XS:  return C_XE2_IQ2_XS;
        case C_IQ2_S:   return C_XE2_IQ2_S;
        case C_IQ3_XXS: return C_XE2_IQ3_XXS_A;
        case C_IQ3_S:   return C_XE2_IQ3_S_A;
        default:        return -1;
    }
}

inline constexpr int xe2_jobs_code_for(int wire_code) {
    switch (wire_code) {
        case C_IQ2_XXS: return C_XE2_IQ2_XXS;
        case C_IQ2_XS:  return C_XE2_IQ2_XS;
        case C_IQ2_S:   return C_XE2_IQ2_S;
        case C_IQ3_XXS: return C_XE2_IQ3_XXS;
        case C_IQ3_S:   return C_XE2_IQ3_S;
        case C_IQ4_XS:  return C_XE2_IQ4_XS;
        case C_Q4_K:    return C_XE2_Q4_K;
        case C_Q8_0:    return C_XE2_Q8_0;
        default:        return -1;
    }
}

struct Xe2State {
    static constexpr int kMaxFusedJobs = 8;

    bool initialized = false;
    bool iqx_on = false;         // NCSY_XE2_IQX=1 (opt-in; default OFF on B70 where R4_SOA16 decode wins +13.2%)
    bool gemm2_jobs_on = false;  // NCSY_XE2_GEMM2_JOBS=1 (opt-in for A/B on narrow GDP/DSA shared-input groups)
    bool router_on = false;      // NCSY_XE2_ROUTER=1 (default-ON on B70; +3.0% dec, 64/64 DMTP-5 exact)
    bool norm3_on = false;       // NCSY_XE2_NORM3=1 (opt-in with NCSY_XE2_IQX=1)
    int xe_cores = 20;

    // 6 Wave-3 codebooks (0..4 = IQ2/IQ3 grids, 5 = IQ4_XS lookup table)
    std::vector<uint8_t> h_tbl[6];
    uint8_t* d_tbl[6] = {};

    // Shared 64B-aligned batch activation scratch for xe2_iqx / xe2_gemm2_jobs / xe2_norm3
    uint8_t* d_act_q8k = nullptr;
    size_t act_q8k_bytes = 0;
    uint8_t* d_act_q80 = nullptr;
    size_t act_q80_bytes = 0;

    // Cached IqPlan/Plan2 table keyed by (xe2_code, M, N, K, lock_bits)
    struct PlanEntry {
        int kernel = 0;
        int tokens = 8;
        int share = 1;
        int rows = 1;
        int split = 1;
    };
    std::unordered_map<uint64_t, PlanEntry> plan_cache;

    // Persistent device-side Gemm2Job + Gemm2Place cache (uploaded via copy queue qc -> 100% SYCL command_graph safe!)
    struct JobSpec {
        const uint8_t* w = nullptr;
        float* y = nullptr;
        int N = 0;
    };
    struct JobKey {
        int xe2_code = 0, M = 0, K = 0, n = 0;
        uintptr_t act = 0;
        uintptr_t w[kMaxFusedJobs]{};
        uintptr_t y[kMaxFusedJobs]{};
        int N[kMaxFusedJobs]{};
        bool operator==(const JobKey& o) const noexcept {
            if (xe2_code != o.xe2_code || M != o.M || K != o.K || n != o.n || act != o.act) return false;
            for (int i = 0; i < n; ++i) {
                if (w[i] != o.w[i] || y[i] != o.y[i] || N[i] != o.N[i]) return false;
            }
            return true;
        }
    };
    struct JobKeyHash {
        size_t operator()(const JobKey& k) const noexcept {
            uint64_t h = 14695981039346656037ull;
            auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
            mix(static_cast<uint64_t>(k.xe2_code));
            mix(static_cast<uint64_t>(k.M));
            mix(static_cast<uint64_t>(k.K));
            mix(static_cast<uint64_t>(k.n));
            mix(static_cast<uint64_t>(k.act));
            for (int i = 0; i < k.n; ++i) {
                mix(static_cast<uint64_t>(k.w[i]));
                mix(static_cast<uint64_t>(k.y[i]));
                mix(static_cast<uint64_t>(k.N[i]));
            }
            return static_cast<size_t>(h);
        }
    };
    struct CachedJobList {
        int tokens = 8;
        int width = 16;
        int groups = 0;
        void* d_jobs = nullptr;
        void* d_place = nullptr;
    };
    std::unordered_map<JobKey, CachedJobList, JobKeyHash> job_cache;

    // 1-launch fused F32 router counter (64 B, zeroed once; every launch leaves it zero)
    uint32_t* d_router_state = nullptr;

    // Runtime dispatch telemetry counters
    uint64_t hits_iqx = 0;
    uint64_t hits_gemm2_jobs = 0;
    uint64_t hits_router = 0;
    uint64_t hits_norm3 = 0;

    void init(sycl::queue& q, int max_chunk, bool is_gguf, bool force_jobs = false);
    void free_all(sycl::queue& q);
    void print_dispatch_stats() const;

    // Tile packing & activation quantization helpers (ncsy_xe2_iqx.cpp)
    static size_t iq_packed_bytes(int xe2_code, int N, int K);
    void iq_pack_weights(int xe2_code, const uint8_t* gguf_src, uint8_t* dst, int N, int K, int nthreads) const;
    void ensure_act_q8k(sycl::queue& q, int M, int K);
    void ensure_act_q80(sycl::queue& q, int M, int K);
    void quantize_q8k(sycl::queue& q, const float* X, int M, int K);
    void quantize_q80(sycl::queue& q, const float* X, int M, int K);
    void norm3_rms_q8k(sycl::queue& q, float* x, const float* weight, float* v_out, int M, int K, float eps);
    bool iq_gemm_prequant(sycl::queue& q, int xe2_code, const uint8_t* w_tiles, float* y, int M, int N, int K);
    bool iq_gemm(sycl::queue& q, int xe2_code, const uint8_t* w_tiles, const float* X, float* y, int M, int N, int K);

    // 1-launch fused narrow GEMV job lists (xe2_splitk_narrow_gemv / gemm2_jobs)
    bool gemm2_jobs_prequant(sycl::queue& q, sycl::queue& qc, int xe2_code,
                             const JobSpec* specs, int n_jobs, int M, int K);
    bool gemm2_jobs_run(sycl::queue& q, sycl::queue& qc, int xe2_code,
                        const JobSpec* specs, int n_jobs, const float* X, int M, int K);

    // 1-launch fused F32 router (ncsy_xe2_router.cpp)
    bool fused_router_f32(sycl::queue& q, const float* gate_w, const float* x, const float* bias,
                          float* logits_buf, int32_t* idx_out, float* wts_out,
                          int M, int E, int D, int top, float scale);
};

}  // namespace ncsy
