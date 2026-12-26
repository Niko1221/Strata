// gfx906 prompt GEMMs: the operands' preparation around gfx906_gemm.hip.h's W8A8 product (Gemm::gfx906_prep, gemm.cu).
// quant_row: a row of BF16 or FP16 -> int8 with one scale, the row read once and held in registers; the values and the
// scale are those of bf16_to_f16_rows + quant_i8<0>, bit for bit.  i8_gemv4: T x K int8 rows by a 4 x K int8 weight.
// bf16_dot1: T x K BF16 rows by one BF16 row, FP32 sums.
#pragma once
#include "gfx906_gemm.hip.h"
#include <cstdio>
#include <cstdlib>

namespace gfx906_gemm {

inline void check(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "prefill gemm: %s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}

// V: what a thread loads at once (uint2: 4 values, uint4: 8), BS threads a row, C loads a thread: K = BS * C * values
template <class V, int BS, int C, bool BF>
__global__ void __launch_bounds__(BS) quant_row(const uint16_t* __restrict__ X, int K, int8_t* __restrict__ Q,
                                                float* __restrict__ S, int ldq) {
    constexpr int H = sizeof(V) / 4, R = BS / 16;
    __shared__ float red[BS];
    const int r = blockIdx.x, tid = threadIdx.x;
    const V* src = (const V*) (X + (int64_t) r * K);
    V u[C];
#pragma unroll
    for (int c = 0; c < C; ++c) u[c] = src[c * BS + tid];
    float v[C * H * 2];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const uint32_t* w = (const uint32_t*) &u[c];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float a, b;
            if constexpr (BF) {   // bf16_to_f16_rows' conversion: clamped to FP16's range, a NaN stays one
                a = __uint_as_float(w[h] << 16);
                b = __uint_as_float(w[h] & 0xffff0000u);
                a = __half2float(__float2half(isnan(a) ? a : fminf(fmaxf(a, -65504.0f), 65504.0f)));
                b = __half2float(__float2half(isnan(b) ? b : fminf(fmaxf(b, -65504.0f), 65504.0f)));
            } else {
                const h2_t p = __builtin_bit_cast(h2_t, w[h]);
                a = (float) p[0];
                b = (float) p[1];
            }
            v[(c * H + h) * 2] = a;
            v[(c * H + h) * 2 + 1] = b;
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
    }
    red[tid] = amax;
    __syncthreads();
    if (tid < R) {
        for (int i = 1; i < 16; ++i) amax = fmaxf(amax, red[tid + i * R]);
        red[tid] = amax;
    }
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < R; ++i) amax = fmaxf(amax, red[i]);
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t* dst = (uint32_t*) (Q + (int64_t) r * ldq);
#pragma unroll
    for (int c = 0; c < C; ++c) {
        uint32_t o[H / 2];
#pragma unroll
        for (int h = 0; h < H / 2; ++h) {
            uint32_t p = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                p |= ((uint32_t) (uint8_t) __float2int_rn(v[(c * H + h * 2) * 2 + q] * id)) << (8 * q);
            o[h] = p;
        }
        if constexpr (H == 4) *(uint2*) (dst + (c * BS + tid) * 2) = make_uint2(o[0], o[1]);
        else dst[c * BS + tid] = o[0];
    }
    if (tid == 0) S[r] = amax / 127.0f;
}

// Bytes from one int8 row to the next: an odd number of 256-byte units, the interleaving of the memory channels.  Rows of a power of
// two put the 128 rows that a tile reads at a time on a few of the channels.  STRATA_GFX906_ROW_PAD=1 turns it on (default 0 here).
inline int row_stride(int64_t K) {
    static const bool pad = [] { const char* v = std::getenv("STRATA_GFX906_ROW_PAD"); return v != nullptr && std::atoi(v) != 0; }();
    return (int) (pad && (K & 511) == 0 ? K + 256 : K);
}

inline bool quant_row_covers(int64_t K) {
    return K == 256 || K == 512 || K == 2048 || K == 4096 || K == 6144 || K == 8192 || K == 10240;
}
template <bool BF>
inline hipError_t quantize_rows(const uint16_t* X, int rows, int K, int8_t* Q, float* S, hipStream_t st, int ldq) {
    const dim3 g((unsigned) rows);
    switch (K) {
        case 256: hipLaunchKernelGGL((quant_row<uint2, 64, 1, BF>), g, dim3(64), 0, st, X, K, Q, S, ldq); break;
        case 512: hipLaunchKernelGGL((quant_row<uint2, 64, 2, BF>), g, dim3(64), 0, st, X, K, Q, S, ldq); break;
        case 2048: hipLaunchKernelGGL((quant_row<uint4, 256, 1, BF>), g, dim3(256), 0, st, X, K, Q, S, ldq); break;
        case 4096: hipLaunchKernelGGL((quant_row<uint4, 256, 2, BF>), g, dim3(256), 0, st, X, K, Q, S, ldq); break;
        case 6144: hipLaunchKernelGGL((quant_row<uint4, 256, 3, BF>), g, dim3(256), 0, st, X, K, Q, S, ldq); break;
        case 8192: hipLaunchKernelGGL((quant_row<uint4, 256, 4, BF>), g, dim3(256), 0, st, X, K, Q, S, ldq); break;
        case 10240: hipLaunchKernelGGL((quant_row<uint4, 256, 5, BF>), g, dim3(256), 0, st, X, K, Q, S, ldq); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

// 4 output columns (the hyper-connection's inject product): one wave takes 4 rows, int32 sums over K, the scaling of
// gemm_i8_dot4's epilogue: the same bits.  K a multiple of 1024.
__global__ void __launch_bounds__(64) i8_gemv4(const int8_t* __restrict__ Xq, const float* __restrict__ sx,
                                               const int8_t* __restrict__ Wq, const float* __restrict__ sw,
                                               float* __restrict__ Y, int T, int K, int ldy, int ldq) {
    __shared__ int red[16][65];
    const int tid = threadIdx.x, t0 = blockIdx.x * 4;
    int s[4][4] = {};
    for (int k = tid * 16; k < K; k += 1024) {
        uint4 w[4], x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = *(const uint4*) (Wq + (int64_t) j * ldq + k);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = *(const uint4*) (Xq + (int64_t) (t0 + i < T ? t0 + i : T - 1) * ldq + k);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                s[i][j] = dot4(x[i].w, w[j].w, dot4(x[i].z, w[j].z, dot4(x[i].y, w[j].y, dot4(x[i].x, w[j].x, s[i][j]))));
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) red[i][tid] = s[i >> 2][i & 3];
    __syncthreads();
    const int o = tid & 15, part = tid >> 4;
    int a = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) a += red[o][part * 16 + i];
    __syncthreads();
    red[o][part] = a;
    __syncthreads();
    if (tid < 16) {
        const int t = t0 + (o >> 2), j = o & 3;
        const int sum = red[o][0] + red[o][1] + red[o][2] + red[o][3];
        if (t < T) Y[(int64_t) t * ldy + j] = (float) sum * sx[t] * sw[j];
    }
}
inline hipError_t launch_gemv4(const int8_t* Xq, const float* sx, const int8_t* Wq, const float* sw, float* Y, int T, int K,
                               int ldy, hipStream_t st, int ldq) {
    hipLaunchKernelGGL(i8_gemv4, dim3((unsigned) ((T + 3) / 4)), dim3(64), 0, st, Xq, sx, Wq, sw, Y, T, K, ldy, ldq);
    return hipGetLastError();
}
// one output column (the shared expert's gate): a wave takes 8 rows, FP32 FMA chains, one a lane, then a tree over the
// lanes.  Not the bits of rocBLAS's BF16 GEMM (another summation order).  K a multiple of 512.
// XF: X holds FP16 (the prompt's FP16 activation image) instead of BF16; W is BF16 in both.
template <bool XF>
__global__ void __launch_bounds__(64) bf16_dot1(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                float* __restrict__ Y, int T, int K, int ldy) {
    __shared__ float red[8][65];
    const int tid = threadIdx.x, t0 = blockIdx.x * 8;
    float s[8] = {};
    for (int k = tid * 8; k < K; k += 512) {
        const uint4 w = *(const uint4*) (W + k);
        uint4 x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = *(const uint4*) (X + (int64_t) (t0 + i < T ? t0 + i : T - 1) * K + k);
        const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t xd[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float x0, x1;
                if constexpr (XF) {
                    const h2_t p = __builtin_bit_cast(h2_t, xd[q]);
                    x0 = (float) p[0];
                    x1 = (float) p[1];
                } else {
                    x0 = __uint_as_float(xd[q] << 16);
                    x1 = __uint_as_float(xd[q] & 0xffff0000u);
                }
                s[i] = __builtin_fmaf(x0, __uint_as_float(wd[q] << 16), s[i]);
                s[i] = __builtin_fmaf(x1, __uint_as_float(wd[q] & 0xffff0000u), s[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) red[i][tid] = s[i];
    __syncthreads();
    const int o = tid & 7, part = tid >> 3;
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a += red[o][part * 8 + i];
    __syncthreads();
    red[o][part] = a;
    __syncthreads();
    if (tid < 8 && t0 + o < T) {
        a = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += red[o][i];
        Y[(int64_t) (t0 + o) * ldy] = a;
    }
}
inline hipError_t launch_dot1(const uint16_t* X, const uint16_t* W, float* Y, int T, int K, int ldy, hipStream_t st, bool x_f16) {
    if (x_f16) hipLaunchKernelGGL((bf16_dot1<true>), dim3((unsigned) ((T + 7) / 8)), dim3(64), 0, st, X, W, Y, T, K, ldy);
    else hipLaunchKernelGGL((bf16_dot1<false>), dim3((unsigned) ((T + 7) / 8)), dim3(64), 0, st, X, W, Y, T, K, ldy);
    return hipGetLastError();
}

}  // namespace gfx906_gemm
