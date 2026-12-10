// include/strata/kernels/q4s_expert_sycl.hpp - SYCL Q4S (.strata Section 4) routed-expert kernels for Intel Arc (Alchemist / Battlemage).
//
// Reads strata::core::Q4sBlobHeader at grp_ptr[g] + 0 and the raw .strata Section 4 body at grp_ptr[g] + 256 (kQ4sHeaderBytes).
// Supports all 8 S_K superblock codes (1..8: S1.5, S2_K..S6_K, S2_E8P, S8_K) mixed within a single grouped launch,
// and both sxd_off >= 0 (flags & kQ4sFlagHasSxd) and sxd_off < 0 (MTP.strata, no S_xd divide).
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Initializes the device-side 256x8 E8P codebook table on `q`'s device/context.
/// Idempotent and thread-safe; call before SYCL command-graph capture so capture performs zero allocation or memcpy.
bool q4s_init(sycl::queue& q);
bool q4s_init(void* stream = nullptr);

/// Float32 FWHT-128 per 128-element block across `M` rows of `K` floats (`K % 128 == 0`).
/// Bit-identical to strata::q4lite::cpu::fwht128. `x` and `y` may alias.
void q4s_fwht128(const float* x, float* y, int M, int K, void* stream);

/// Scratch bytes required by `q4s_expert_grouped` / `q4s_prefill_grouped` for up to `max_entries` routed pairs:
///   gu_scratch:  max_entries * 2 * n_ff floats (256-B aligned)
///   act_scratch: max_entries * n_ff floats     (256-B aligned)
inline size_t q4s_gu_scratch_floats(int64_t max_entries, int64_t n_ff) {
    return (size_t) max_entries * (size_t) (2 * n_ff);
}
inline size_t q4s_act_scratch_floats(int64_t max_entries, int64_t n_ff) {
    return (size_t) max_entries * (size_t) n_ff;
}

/// Grouped decode/verify kernel for Q4S (.strata Section 4) experts.
///   grp_ptr[g]:   device address of group g's [Q4sBlobHeader (256 B) | Section 4 body] (0 = skip)
///   grp_start[g]: first entry index of group g; entries are [grp_start[g], grp_start[g + 1])
///   grp_count[0]: active number of groups (read on device; <= max_groups)
///   ent_dst[e]:   output row index in `out_f32` ([*, n_embd])
///   ent_tok[e]:   input token index in `xr_f32` ([*, n_embd], already FWHT-128 rotated)
/// 0-ULP bit-identical to strata::q4lite::cpu::expert_forward (with -cl-fp32-correctly-rounded-divide-sqrt).
/// 100% SYCL command-graph capturable (zero host sync, zero allocation).
void q4s_expert_grouped(const unsigned long long* grp_ptr,
                        const int32_t* grp_start,
                        const int32_t* grp_count,
                        const int32_t* ent_dst,
                        const int32_t* ent_tok,
                        int64_t max_groups,
                        int64_t max_entries,
                        const float* xr_f32,
                        float* gu_scratch,
                        float* act_scratch,
                        float* out_f32,
                        int64_t n_embd,
                        int64_t n_ff,
                        void* stream);

/// Grouped prompt/prefill kernel for Q4S (.strata Section 4) experts.
///   grp_ptr_dev[n_groups]:     device array of pointers to each expert's [Q4sBlobHeader | body]
///   grp_start_dev[n_groups+1]: device prefix sum of entries per expert (0 .. n_entries)
///   ent_tok_dev[n_entries]:    input token index in `xr_f32` ([T, n_embd], already FWHT-128 rotated)
///   ent_dst_dev[n_entries]:    output row index in `out_f32` ([*, n_embd])
///   max_group_rows:            maximum (grp_start[g+1] - grp_start[g]) across the `n_groups` experts
/// Uses Xe2 XMX joint_matrix (8x16x16, 256-GRF, 22-bit hi+lo exact integer weights) on Battlemage/Xe2/Xe3
/// when enabled, falling back seamlessly to the 0-ULP tile-grouped SG32 float kernel (weights read once per
/// 16-entry tile) on Alchemist, small batches, or when `force_exact` / STRATA_Q4S_EXACT=1 / STRATA_Q4_ARCH_EXACT=1.
void q4s_prefill_grouped(const uint8_t* const* grp_ptr_dev,
                         const int32_t* grp_start_dev,
                         const int32_t* ent_tok_dev,
                         const int32_t* ent_dst_dev,
                         int n_groups,
                         int n_entries,
                         int max_group_rows,
                         const float* xr_f32,
                         float* gu_scratch,
                         float* act_scratch,
                         float* out_f32,
                         int64_t n_embd,
                         int64_t n_ff,
                         void* stream,
                         bool force_exact = false);

}  // namespace strata::kernels
