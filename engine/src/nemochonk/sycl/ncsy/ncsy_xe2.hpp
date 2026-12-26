#pragma once
// =============================================================================
// ncsy_xe2.hpp - Cleanroom Wave-3 Intel Arc Pro B70 / B580 (Xe2 bmg-g31/g21)
// adapter layer for NemoChonk-Nano-95B-A7B SYCL (ncsy).
//
// Strictly A/B-gated modules (GRF128, 0 B spills, 100% exact NemoChonk math):
//   - NCSY_XE2_IQX    : xe2_iq_fast_unpack_dpas (iqa for IQ3_S_A/IQ3_XXS_A, iqx/gemm2 for IQ2_*)
//   - NCSY_XE2_GDN    : xe2_gated_deltanet (1-launch gdn_step + compact-WY gdn_prefill + zero-copy gdn_rewind)
//   - NCSY_XE2_ROUTER : xe2_fused_router_topk_permute (1-launch F32 gate GEMV + sigmoid+bias + top-10 * 3.16f)
//   - NCSY_XE2_NORM3  : xe2_fused_residual_rmsnorm_q8_1 (1-launch RMSNorm + Q8_K batch quantize)
//   - NCSY_XE2_PROBE  : xe2_l0_graph_replay Level-Zero mutable command-list readiness probe
// =============================================================================
#include "ncsy_iq.hpp"

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ncsy {

// Wave-3 compact Xe2 IQ tile codec IDs (extending ncsy_iq.hpp 31..56)
enum : int {
    C_XE2_IQ2_XXS   = 57,
    C_XE2_IQ2_XS    = 58,
    C_XE2_IQ2_S     = 59,
    C_XE2_IQ3_XXS_A = 60,
    C_XE2_IQ3_S_A   = 61,
};

inline constexpr bool is_xe2_iq(int code) {
    return code >= C_XE2_IQ2_XXS && code <= C_XE2_IQ3_S_A;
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

struct Xe2GdnCursor {
    int pos = 0;
    int base = 0;
};

struct Xe2State {
    bool initialized = false;
    bool iqx_on = false;      // NCSY_XE2_IQX=1
    bool gdn_on = false;      // NCSY_XE2_GDN=1
    bool router_on = false;   // NCSY_XE2_ROUTER=1
    bool norm3_on = false;    // NCSY_XE2_NORM3=1
    int xe_cores = 20;

    // 5 Wave-3 IQ codebooks (host copies for pack_weights + device copies for GPU kernels)
    std::vector<uint8_t> h_tbl[5];
    uint8_t* d_tbl[5] = {};

    // Shared 64B-aligned Q8_K batch activation scratch for xe2_iqx + xe2_norm3
    uint8_t* d_act_q8k = nullptr;
    size_t act_q8k_bytes = 0;

    // Cached IqPlan table keyed by (xe2_code, M, N, K, force_split1)
    struct PlanEntry {
        int kernel = 0;
        int tokens = 8;
        int share = 1;
        int rows = 1;
        int split = 1;
    };
    std::unordered_map<uint64_t, PlanEntry> plan_cache;

    // 1-launch fused F32 router counter (64 B, zeroed once; every launch leaves it zero)
    uint32_t* d_router_state = nullptr;

    // Wave-3 xe2_gated_deltanet state for all 32 NemoChonk GDP layers: gdn_fused(24, 24, 64, 3)
    size_t gdn_state_nbytes = 0;
    size_t gdn_work_nbytes = 0;
    uint8_t* d_gdn_work = nullptr;              // shared prefill workspace across all 32 GDP layers
    std::vector<uint8_t*> d_gdn_state;          // [n_gdp], 64B-aligned
    std::vector<float*> d_gdn_taps;             // [n_gdp], [4][16896] F32 transposed conv taps, 64B-aligned
    std::vector<float*> d_gdn_gain;             // [n_gdp], [24] F32 = exp(A_log), 64B-aligned
    std::vector<Xe2GdnCursor> gdn_cur;          // [n_gdp]

    void init(sycl::queue& q, int max_chunk, bool is_gguf);
    void free_all(sycl::queue& q);

    // IQ fast-unpack DPAS helpers (ncsy_xe2_iqx.cpp)
    static size_t iq_packed_bytes(int xe2_code, int N, int K);
    void iq_pack_weights(int xe2_code, const uint8_t* gguf_src, uint8_t* dst, int N, int K, int nthreads) const;
    static size_t q8k_act_bytes(int M, int K);
    void ensure_act_q8k(sycl::queue& q, int M, int K);
    void quantize_q8k(sycl::queue& q, const float* X, int M, int K);
    void norm3_rms_q8k(sycl::queue& q, float* x, const float* weight, float* v_out, int M, int K, float eps);
    bool iq_gemm_prequant(sycl::queue& q, int xe2_code, const uint8_t* w_tiles, float* y, int M, int N, int K);
    bool iq_gemm(sycl::queue& q, int xe2_code, const uint8_t* w_tiles, const float* X, float* y, int M, int N, int K);

    // Gated DeltaProduct (32 GDP layers, gdn_fused(24, 24, 64, 3)) helpers (ncsy_xe2_iqx.cpp)
    void init_gdn(sycl::queue& q, int n_gdp, int max_chunk);
    void upload_gdn_layer(sycl::queue& q, int gi, const uint8_t* w_conv_host, bool conv_is_f32, const float* a_log_host);
    void gdn_reset_all(sycl::queue& q);
    void gdn_run(sycl::queue& q, int gi, const float* proj, const float* dt_bias_dev, float* gout, int Tn);
    void gdn_rewind_all(int drop_n);

    // 1-launch fused F32 router (ncsy_xe2_router.cpp)
    bool fused_router_f32(sycl::queue& q, const float* gate_w, const float* x, const float* bias,
                          float* logits_buf, int32_t* idx_out, float* wts_out,
                          int M, int E, int D, int top, float scale);

    // Level-Zero recorded command-list probe
    static bool probe_l0_replay(sycl::queue& q, std::string* why_out = nullptr);
};

}  // namespace ncsy
