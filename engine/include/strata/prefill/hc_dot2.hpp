// include/strata/prefill/hc_dot2.hpp - the hyper-connection read of a prompt chunk on gfx103x (RDNA2) without rocBLAS: three opt-in
// replacements for the FP16 prompt path's (STRATA_HIP_PROMPT_F16) BF16 GEMMs of the read, on v_dot2_f32_f16 tiles laid out as hix2's
// dense GEMM (kernels/hip/hix2_dense_gemm.h: 16-byte K chunks in LDS with an XOR swizzle, double-buffered, FP32 accumulators).
//
//   STRATA_HC_DOWN_DOT2=1|2|3   the down projection lo = xn16 . W_down^T with gr_silu as the epilogue (lo16 written, lo and its FP16
//                               round trip never stored): 1 = 64x64 tiles (BK 64; 32x64 on a chunk under 256 tokens), 2 = 32x64,
//                               3 = 64x128
//   STRATA_HC_UPMIX_DOT2=1|2|3  the up projection gated = lo16 . W_up^T with gr_mix_r as the epilogue (gated never stored): the four
//                               streams' columns of one output tile in one block (hix2's hc_up_gate_mix_tiled_run), 1 = 64x64 tiles
//                               (BK 64), 2 = 32x64 (BK 32, hix2's HcUp32x64), 3 = 64x64 (BK 32, hix2's HcUp64x64)
//   STRATA_HC_INJ_DOT2=1        the inject projection inj = xn16 . W_inj^T (4 rows) as a bandwidth kernel, 4 tokens a block
//
// Numerics: each output is the FP32 sum of the same FP16 products in another order than rocBLAS's, then rounded to FP16 as the
// rocBLAS FP16 output is (and widened), then the default epilogue's own arithmetic (gr_silu, gr_mix_r) in its order.  So a value
// differs from the default only where the reordered FP32 sum rounds to another FP16 value (one FP16 ulp, a near-tie); not bitwise.
// The weights are the resident BF16 rows converted to FP16 per call exactly as Gemm::bf16 converts them (saturated, NaN kept), into
// the caller's scratch.  STRATA_F16_RANGE does not count the values these kernels convert.
//
// gfx103x only: every entry point returns false (nothing launched) on another card, a shape it does not take (K not a multiple of
// the tile's BK, four streams, 16-byte aligned rows), or a build without HIP; the caller then runs the default path.
#pragma once

#include <cstdint>

namespace strata::prefill {

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
/// 0 off, else the tile design (see above); read once
int hc_down_dot2_mode();
int hc_upmix_dot2_mode();
bool hc_inj_dot2_on();
/// the current device is a gfx103x (cached per device)
bool hc_dot2_device_ok();
/// dst[i] = FP16(BF16 w[i]), saturated to +-65504, NaN kept (Gemm::bf16's bf16_to_f16_rows)
bool hc_dot2_w16(const uint16_t* w_bf16, uint16_t* dst, int64_t n, void* stream);
/// lo16[t, r] = hf_sat(silu(f16(sum_k x16[t, k] w16[r, k]) / 4)), t < T, r < lr; x16 row stride ldx (>= K)
bool hc_dot2_down_silu(const uint16_t* x16, int64_t ldx, const uint16_t* w16, uint16_t* lo16, int64_t T, int64_t lr, int64_t K,
                       int design, void* stream);
/// inj[t, c] = f16(sum_k x16[t, k] w16[c, k]), c < 4 (FP32 values of FP16 numbers)
bool hc_dot2_inject(const uint16_t* x16, int64_t ldx, const uint16_t* w16, float* inj, int64_t T, int64_t K, void* stream);
/// gr_mix_r over g[t, c*n + d] = f16(sum_k lo16[t, k] w16[c*n + d, k]): mixed[t, d] = (sum_c R*rs*w_norm * sigmoid(g)) / 4 in
/// gr_mix_r's order; mixed16 = hf_sat (null: not written), mixed_h = hf (null: not written)
bool hc_dot2_upmix(const uint16_t* lo16, const uint16_t* w16, const float* R, const float* rs, const float* w_norm, float* mixed,
                   uint16_t* mixed16, uint16_t* mixed_h, int64_t T, int64_t n, int64_t lr, int design, void* stream);
#else   // a CUDA build: off, nothing to launch
inline int hc_down_dot2_mode() { return 0; }
inline int hc_upmix_dot2_mode() { return 0; }
inline bool hc_inj_dot2_on() { return false; }
inline bool hc_dot2_device_ok() { return false; }
inline bool hc_dot2_w16(const uint16_t*, uint16_t*, int64_t, void*) { return false; }
inline bool hc_dot2_down_silu(const uint16_t*, int64_t, const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int, void*) { return false; }
inline bool hc_dot2_inject(const uint16_t*, int64_t, const uint16_t*, float*, int64_t, int64_t, void*) { return false; }
inline bool hc_dot2_upmix(const uint16_t*, const uint16_t*, const float*, const float*, const float*, float*, uint16_t*, uint16_t*,
                          int64_t, int64_t, int64_t, int, void*) { return false; }
#endif

}  // namespace strata::prefill
