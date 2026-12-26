// Cleanroom Selective Blackwell Wave 2 (sm_120a) Integration Bridge for DeepSeek-V4.1-Flash (`strata-dsv41`).
//
// ============================================================================================================
// CRITICAL ARCHITECTURAL SAFETY CONTRACT (Wave 0 Codebase Audit — DO NOT VIOLATE):
// ============================================================================================================
//   BLOCKED AT COMPILE TIME (Wave 0 Patch 6 Guardrail):
//     - `strata::cuda::sm120::dsv41::attention*` — INCOMPATIBLE (576-dim dense MLA vs live 512-dim MQA + sink + BF16_win/kKvFp4).
//     - `strata::cuda::sm120::dsv41::index_topk` — INCOMPATIBLE (FP8 1-key/tok vs live kKvFp4p 2-stage blk=8 -> top-512).
//   APPROVED HIGH-ROI SELECTIVE KERNELS WIRED IN `ds4_sm120_ops.cu`:
//     1. `dsv41::attn_wo_a_grouped` (1024 x 4096 x 8 groups, Q8_0 / Q6_K / BF16) + dense GEMVs (`wq_a`, `wq_b`, `wkv`, `wo_b`, `lm_head`).
//     2. `dsv41::moe_routed_{gate_up,gate,up,down}` for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / Q4_K,
//        handling the `ExpertStore::kSlack` (8192 B) gap between `w1` (`tr[0]`) and `w3` (`tr[1]`) via `w1_w3_contiguous()`.
//     3. Task 20 `allreduce_sm120.cuh` (dual-Blackwell fused AllReduce + RMSNorm + Q8_1 quant).
//     4. Task 17 `glue_sm120.cuh` (PDL RMSNorm + ResidualNorm + SwiGLU fused Q8_1 quant).
//     5. Task 15 `expert_overlap_sm120.cuh` (`OverlappedMoe` PCIe-overlapped expert streaming, kSlack-aware + >= 8 GB/s guard).
//     6. Task 14b `prefill_sm120.cuh` (`tma_quant_gemm` Q4_K/IQ*) & `mxfp4_sm120.cuh` (opt-in MXFP4 prefill).
// ============================================================================================================
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(STRATA_ENABLE_CUDA) || defined(STRATA_USE_HIP) || defined(STRATA_METAL)
#include "strata/dsv41/hip_or_cuda.h"
#endif

namespace strata::ds4::sm120 {

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && !defined(STRATA_DS4_SYCL) && !defined(STRATA_USE_SYCL) && defined(DS4_ENABLE_SM120_OPS)
#define DS4_HAS_SM120_WAVE2 1
#else
#define DS4_HAS_SM120_WAVE2 0
#endif

// Hard compile-time fence: never allow attention or indexer Wave 2 wiring in dsv41.
inline constexpr bool kAllowWave2Attention = false;
inline constexpr bool kAllowWave2Indexer = false;
inline constexpr bool kAllowWave2WoAGrouped = (DS4_HAS_SM120_WAVE2 != 0);
inline constexpr bool kAllowWave2Experts = (DS4_HAS_SM120_WAVE2 != 0);
inline constexpr bool kAllowWave2AllReduce = (DS4_HAS_SM120_WAVE2 != 0);
inline constexpr bool kAllowWave2Glue = (DS4_HAS_SM120_WAVE2 != 0);
inline constexpr bool kAllowWave2Overlap = (DS4_HAS_SM120_WAVE2 != 0);
inline constexpr bool kAllowWave2Prefill = (DS4_HAS_SM120_WAVE2 != 0);

// Exact layout check for the `ExpertStore::kSlack` (8192 B) gap between `w1` (`tr0`) and `w3` (`tr1`)
// in `ds4_model.cu:2677`. Returns true iff `[w1; w3]` forms a contiguous `2 * n_ff` matrix with zero gap.
inline constexpr bool w1_w3_contiguous(size_t tr0, size_t tr1, size_t n_ff, size_t row_bytes) noexcept {
    return tr1 == tr0 + n_ff * row_bytes;
}

// Runtime dispatch selector for Blackwell Wave 2 kernels (sm_120 only, >= 128 SMs = BW_BIG vs < 128 = BW_SMALL).
struct DispatchCaps {
    bool is_sm120 = false;
    bool is_bw_big = false;
    bool wo_a_grouped = false;
    bool experts_iq_q4_mxfp4 = false;
    bool dual_allreduce = false;

    static constexpr DispatchCaps detect(int sm_major, int sm_minor, int sm_count, int tp_members) noexcept {
        DispatchCaps c;
        c.is_sm120 = (sm_major == 12 && sm_minor == 0);
        c.is_bw_big = c.is_sm120 && (sm_count >= 128);
        c.wo_a_grouped = c.is_sm120 && kAllowWave2WoAGrouped;
        c.experts_iq_q4_mxfp4 = c.is_sm120 && kAllowWave2Experts;
        c.dual_allreduce = c.is_sm120 && (tp_members == 2) && kAllowWave2AllReduce;
        return c;
    }
};

// Opaque handles implemented inside `ds4_sm120_ops.cu` (compiled strictly for sm_120a).
struct TpChannel;
struct OverlapRunner;

#if defined(__CUDACC__) || defined(STRATA_ENABLE_CUDA) || defined(STRATA_USE_HIP) || defined(STRATA_METAL) || defined(STRATA_DS4_SYCL) || defined(STRATA_USE_SYCL)

#if DS4_HAS_SM120_WAVE2
// True iff current CUDA device is sm_120 (Blackwell) and DS4_SM120_WAVE2 != "0".
bool enabled_on_device();

// Grouped wo_a (8 x [1024 x 4096], Q8_0 / Q6_K / BF16) at T = 1. Returns true if dispatched.
bool wo_a_grouped(const void* const* raw_ptrs, int gg_fmt, int gg_ktype, int n_groups, int n_out, int k_in,
                  const float* x, float* y, int T, cudaStream_t s);

// Single dense GEMV matching DSV41 shapes (wq_a, wq_b, wkv, wo_b, lm_head) for T in {1, 4, 8}.
bool dense_mv(const void* raw, int gg_fmt, int gg_ktype, int n_out, int k_in, const float* x, float* y, int T,
              cudaStream_t s);

// Single-token routed MoE gate+up+SwiGLU for Q4_K (default) and IQ2/IQ3 (opt-in via DS4_SM120_MOE_IQ=1 or force_iq).
// Handles both contiguous [w1; w3] (N=4608) and kSlack-gapped blobs (N=2304 split) plus partial-VRAM plan_ptr==0.
bool moe_gate_up_t1(const unsigned long long* plan_ptr, const size_t tr[3], int tg, int k, int n_embd, int n_ff,
                    float limit, const float* x, float* h, cudaStream_t s, bool force_iq = false);

// Single-token routed MoE down projection (5120 x 2304) writing per-expert part[e][5120] for mx_combine_kernel.
bool moe_down_t1(const unsigned long long* plan_ptr, const size_t tr[3], int td, int k, int n_embd, int n_ff,
                 const float* h, float* part, cudaStream_t s, bool force_iq = false);

// ---- Task 17: PDL Glue (`glue_sm120.cuh`) ----
// Fused RMSNorm + planar Q8_1 quantization (cached for immediate consumption by next sm120::dense_mv with PDL).
bool rmsnorm_q8(const float* x, const float* gamma, float* out_f, int M, int K, float eps, cudaStream_t s,
                bool pdl = true);

// Fused Residual-Add (+ optional post-norm) + Pre-RMSNorm + planar Q8_1 quantization with PDL.
bool residual_norm_q8(float* res, const float* a, const float* b, const float* post_gamma, const float* pre_gamma,
                      float* out_f, int M, int K, float eps, cudaStream_t s, bool pdl = true);

// Invalidate cached planar Q8_1 activation buffer (call whenever legacy kernels overwrite an activation tensor).
void invalidate_q8();

// ---- Task 20: Dual-Blackwell Fused AllReduce (`allreduce_sm120.cuh`) ----
TpChannel* tp_create(int dev0, int dev1, int max_rows = 64);
void tp_destroy(TpChannel* ch);
const char* tp_transport_name(const TpChannel* ch);
bool tp_allreduce_f32(TpChannel* ch, int rank, float* x, int M, int D, cudaStream_t s, bool pdl = false);
bool tp_check_ok(const TpChannel* ch, int* bad_rank = nullptr, uint32_t* bad_code = nullptr);
bool tp_reset(TpChannel* ch);

// ---- Task 15: Overlapped PCIe Expert Streaming (`expert_overlap_sm120.cuh`) ----
// Measures PCIe bandwidth (rejects < 8 GB/s unless DS4_SM120_OVERLAP=2) and adapts cleanly to kSlack gaps.
OverlapRunner* overlap_create(int n_layers, int n_experts, int top_k, int tg, int td, const size_t tr[3],
                              float route_scale, float act_limit, cudaStream_t s, bool force = false);
void overlap_destroy(OverlapRunner* r);
bool overlap_set_tables(OverlapRunner* r, cudaStream_t s, const uint8_t* const* resident, const uint8_t* const* host,
                        const float* bias, const float* bias_vl = nullptr);
bool overlap_run_layer_t1(OverlapRunner* r, int layer, const float* logits, const float* x, const float* sh_out,
                          float* out, bool use_bias_vl, cudaStream_t s);
double overlap_link_gbps(const OverlapRunner* r);

// ---- Task 14b: INT8-TC (`prefill_sm120.cuh`) & MXFP4-TC (`mxfp4_sm120.cuh`) Expert Prefill ----
// Handles both contiguous [w1; w3] (N=4608) and kSlack-gapped blobs (N=2304 split).
bool prefill_active(int tg, int td, bool is_mxfp4, int* min_rows_out = nullptr);
bool prefill_expert_gate_up(const uint8_t* wblob, const size_t tr[3], int tg, const float* x, int ldx,
                            const int* row_idx, int nrows, int n_embd, int n_ff, float limit, uint16_t* h16, int ldh,
                            cudaStream_t s, bool force = false);
bool prefill_expert_down(const uint8_t* wblob, const size_t tr[3], int td, const uint16_t* h16, int ldh, int nrows,
                         int n_embd, int n_ff, float* y, int ldy, cudaStream_t s, bool force = false);

// Opt-in MXFP4 FP4-TC prefill (`DS4_SM120_PREFILL_MXFP4=1` or force=true; lossy FP4 activation quant!).
bool prefill_mxfp4_gate_up(const uint8_t* wblob, const size_t tr[3], const float* x, int ldx, const int* row_idx,
                           int nrows, int n_embd, int n_ff, float limit, uint16_t* h16, int ldh, cudaStream_t s,
                           bool force = false);
bool prefill_mxfp4_down(const uint8_t* wblob, const size_t tr[3], const uint16_t* h16, int ldh, int nrows, int n_embd,
                        int n_ff, float* y, int ldy, cudaStream_t s, bool force = false);

// Diagnostics: count of O(1) v2 tuning table hits across sm120 kernels on current device.
uint64_t v2_table_hits();
#else
inline bool enabled_on_device() { return false; }
inline bool wo_a_grouped(const void* const*, int, int, int, int, int, const float*, float*, int, cudaStream_t) {
    return false;
}
inline bool dense_mv(const void*, int, int, int, int, const float*, float*, int, cudaStream_t) { return false; }
inline bool moe_gate_up_t1(const unsigned long long*, const size_t[3], int, int, int, int, float, const float*, float*,
                           cudaStream_t, bool = false) {
    return false;
}
inline bool moe_down_t1(const unsigned long long*, const size_t[3], int, int, int, int, const float*, float*,
                        cudaStream_t, bool = false) {
    return false;
}
inline bool rmsnorm_q8(const float*, const float*, float*, int, int, float, cudaStream_t, bool = true) { return false; }
inline bool residual_norm_q8(float*, const float*, const float*, const float*, const float*, float*, int, int, float,
                             cudaStream_t, bool = true) {
    return false;
}
inline void invalidate_q8() {}
inline TpChannel* tp_create(int, int, int = 64) { return nullptr; }
inline void tp_destroy(TpChannel*) {}
inline const char* tp_transport_name(const TpChannel*) { return "none"; }
inline bool tp_allreduce_f32(TpChannel*, int, float*, int, int, cudaStream_t, bool = false) { return false; }
inline bool tp_check_ok(const TpChannel*, int* = nullptr, uint32_t* = nullptr) { return true; }
inline bool tp_reset(TpChannel*) { return false; }
inline OverlapRunner* overlap_create(int, int, int, int, int, const size_t[3], float, float, cudaStream_t,
                                     bool = false) {
    return nullptr;
}
inline void overlap_destroy(OverlapRunner*) {}
inline bool overlap_set_tables(OverlapRunner*, cudaStream_t, const uint8_t* const*, const uint8_t* const*, const float*,
                               const float* = nullptr) {
    return false;
}
inline bool overlap_run_layer_t1(OverlapRunner*, int, const float*, const float*, const float*, float*, bool,
                                 cudaStream_t) {
    return false;
}
inline double overlap_link_gbps(const OverlapRunner*) { return 0.0; }
inline bool prefill_active(int, int, bool, int* = nullptr) { return false; }
inline bool prefill_expert_gate_up(const uint8_t*, const size_t[3], int, const float*, int, const int*, int, int, int,
                                   float, uint16_t*, int, cudaStream_t, bool = false) {
    return false;
}
inline bool prefill_expert_down(const uint8_t*, const size_t[3], int, const uint16_t*, int, int, int, int, float*, int,
                                cudaStream_t, bool = false) {
    return false;
}
inline bool prefill_mxfp4_gate_up(const uint8_t*, const size_t[3], const float*, int, const int*, int, int, int, float,
                                  uint16_t*, int, cudaStream_t, bool = false) {
    return false;
}
inline bool prefill_mxfp4_down(const uint8_t*, const size_t[3], const uint16_t*, int, int, int, int, float*, int,
                               cudaStream_t, bool = false) {
    return false;
}
inline uint64_t v2_table_hits() { return 0; }
#endif

#endif  // GPU runtime available

}  // namespace strata::ds4::sm120
