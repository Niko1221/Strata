// src/prefill/gemm_dense_i8.cu - STRATA_DENSE_I8: Gemm::native's dense projections as an int8 dot-product GEMM on gfx1030 (the kernels:
// src/kernels/cuda/i8_dense.cuh, include/strata/kernels/dense_i8.hpp).  Called first in Gemm::native on a HIP build (gemm.cu); false = the FP16
// path runs exactly as before (off, a chunk under STRATA_DENSE_I8_MIN_T tokens, or a product the kernel does not take, which is said once).
//
// No state between calls: the int8 image of X is written into this Gemm's dequant scratch (which the FP16 path would have filled with the weight) right
// before the product reads it, on the same stream, every call.  Two projections that read the same X quantize it twice (T x K x 3.1 bytes of traffic each);
// nothing is keyed on the X pointer, so a buffer the prompt path rewrites between layers can never be read stale.
#include "strata/prefill/gemm.hpp"
#include "strata/kernels/dense_i8.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::prefill {

bool Gemm::native_i8(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                     float beta, int64_t ldx) {
    namespace sk = strata::kernels;
    if (T <= 0 || N <= 0 || !sk::native_dense_i8_on()) return false;
    if (T < sk::native_dense_i8_min_t()) return false;   // short chunks: the FP16 path (the start-up line says from where)
    if (ldy <= 0) ldy = N;
    // STRATA_DENSE_I8=2: the second kernel where it takes the matrix (its own image layout), the first kernel otherwise
    const bool gen2 = sk::native_dense_i8_mode() == 2 && sk::native_dense_i8_gen2_takes(ggml_type, N, K, W_blocks);
    const size_t row_bytes = gen2 ? sk::native_dense_i8_x2_row_bytes(K) : sk::native_dense_i8_x_row_bytes(K);
    const int64_t rows = row_bytes == 0 ? 0 : std::min<int64_t>(T, (int64_t) ((size_t) scratch_elems_ * sizeof(uint16_t) / row_bytes));
    const char* why = nullptr;
    if (beta != 0.0f) why = "beta != 0";
    else if (ldx != 0 && ldx != K) why = "padded X";
    else if (ldy < N) why = "ldy < N";
    else if ((why = sk::native_dense_i8_refusal(ggml_type, N, K)) != nullptr) {}
    else if (((uintptr_t) X & 15) != 0 || ((uintptr_t) Y & 3) != 0) why = "unaligned X or Y";
    else if (scratch_ == nullptr || rows < 1) why = "scratch too small for one row";
    if (why != nullptr) {
        sk::native_dense_i8_note_fallback(ggml_type, N, K, why);
        return false;
    }
    for (int64_t r0 = 0; r0 < T; r0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - r0);
        if (gen2) {
            sk::native_dense_i8_quantize2_f16(X + r0 * K, K, n, K, scratch_, stream_);
            sk::native_dense_i8_gen2(ggml_type, W_blocks, scratch_, Y + r0 * ldy, n, N, K, ldy, stream_);
        } else {
            sk::native_dense_i8_quantize_f16(X + r0 * K, K, n, K, scratch_, stream_);
            sk::native_dense_i8(ggml_type, W_blocks, scratch_, Y + r0 * ldy, n, N, K, ldy, stream_);
        }
    }
    return true;
}

}  // namespace strata::prefill
