// include/strata/kernels/dense_i8.hpp - STRATA_DENSE_I8: the prompt path's dense projections as an int8 dot-product GEMM on gfx1030
// (src/kernels/cuda/i8_dense.cuh; the Gemm hook is src/prefill/gemm_dense_i8.cu).  HIP builds; every query answers "no" elsewhere.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// The current device is a gfx1030 (the only card the route is built and checked for).
bool native_dense_i8_device_ok() noexcept;
/// The route's mode on the current device (read once per device; 0 on anything but a gfx1030): STRATA_DENSE_I8=0 off, =1 the first kernel (i8d_kernel) for every
/// covered format, =2 the second kernel (i8e_kernel: activations-only shared memory, weights global -> registers) for Q8_0 / IQ4_XS / IQ4_NL / Q5_K with K a
/// multiple of 128, the first kernel for the others.  Not set: the build's default (off).
int native_dense_i8_mode() noexcept;
/// native_dense_i8_mode() > 0.
bool native_dense_i8_on() noexcept;
/// Tests: -1 = the environment / default, 0 = off, 1 or 2 = that mode (still gfx1030 only).  Clears the per-device answers.
void native_dense_i8_set_mode(int mode) noexcept;
/// Chunks of fewer tokens stay on the FP16 path (STRATA_DENSE_I8_MIN_T, default 64).
int64_t native_dense_i8_min_t() noexcept;
/// Why this GGUF type / shape cannot take the route (a short reason), or nullptr when it can.  Covered: Q8_0, IQ4_XS, IQ4_NL, Q5_K, Q5_1, Q6_K; K a multiple
/// of 64 and of the block; any N; a matrix under 4 GiB.
const char* native_dense_i8_refusal(int type, int64_t N, int64_t K) noexcept;
/// Bytes of the int8 activation image per token row: K / 32 blocks of {float d; int8 q[32]}.
size_t native_dense_i8_x_row_bytes(int64_t K) noexcept;
/// X (T rows of K FP16 values, row stride ldx, 16-byte aligned rows) -> the int8 image at xq (T * x_row_bytes(K) bytes), on `stream`.
void native_dense_i8_quantize_f16(const uint16_t* X, int64_t ldx, int64_t T, int64_t K, void* xq, void* stream);
/// Y[t, n] (FP32, row stride ldy >= N) = sum_k x[t, k] W[n, k]: W the GGUF blocks of `type` (N rows of K), xq the image above.  Exits on a refused shape.
void native_dense_i8(int type, const void* W, const void* xq, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream);

/// STRATA_DENSE_I8=2: this matrix runs on the second kernel (Q8_0, IQ4_XS, IQ4_NL, Q5_K; not refused above; K % 128 == 0; W 4-byte aligned - W nullptr: not
/// checked).  Otherwise the =2 route runs the first kernel.
bool native_dense_i8_gen2_takes(int type, int64_t N, int64_t K, const void* W) noexcept;
/// Bytes of the second kernel's activation image per token row: K int8 codes + K / 32 float2 {d, d sum(q)} (two planes: all codes, then all scales).
size_t native_dense_i8_x2_row_bytes(int64_t K) noexcept;
/// X (as native_dense_i8_quantize_f16) -> the second kernel's image at xq (T * x2_row_bytes(K) bytes: codes [T][K], then scales [T][K / 32]), on `stream`.
void native_dense_i8_quantize2_f16(const uint16_t* X, int64_t ldx, int64_t T, int64_t K, void* xq, void* stream);
/// The second kernel: Y[t, n] = sum_k x[t, k] W[n, k] from the image above (T rows).  Exits on a matrix gen2_takes() refuses.
void native_dense_i8_gen2(int type, const void* W, const void* xq, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream);

/// One dense matrix for the start-up line: its GGUF type, N (rows, ne1) and K (ne0).
struct NativeDenseI8Item {
    int type;
    int64_t n, k;
};
/// The start-up line (stderr, only when the route is on for the current device): which dense formats take the int8 route and which keep the FP16 path, and why.
void native_dense_i8_plan(const NativeDenseI8Item* items, size_t n);
/// Once per (type, N, K, reason): a projection the route is on for that keeps the FP16 path at run time.
void native_dense_i8_note_fallback(int type, int64_t N, int64_t K, const char* why);

}  // namespace strata::kernels
