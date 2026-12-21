#pragma once

#include <cuda_runtime.h>
#include <cmath>

namespace strata::muse_glimmer {
namespace {

/// The sum over a block, in shared memory `sh` (blockDim a power of two).
__device__ float block_sum(float v, float* sh) {
    const int t = (int) threadIdx.x;
    sh[t] = v;
    __syncthreads();
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (blockDim.x == 256) {
        // Exact same binary reduction tree as the 8-step loop (s = 128..1),
        // cutting block-wide barriers from 9 to 2.
        if (t < 32) {
            const float a0 = sh[t] + sh[t + 128];
            const float a1 = sh[t + 64] + sh[t + 192];
            const float a2 = sh[t + 32] + sh[t + 160];
            const float a3 = sh[t + 96] + sh[t + 224];
            float w = (a0 + a1) + (a2 + a3);
            w += __shfl_down_sync(0xffffffffu, w, 16);
            w += __shfl_down_sync(0xffffffffu, w, 8);
            w += __shfl_down_sync(0xffffffffu, w, 4);
            w += __shfl_down_sync(0xffffffffu, w, 2);
            w += __shfl_down_sync(0xffffffffu, w, 1);
            if (t == 0) sh[0] = w;
        }
        __syncthreads();
        return sh[0];
    }
#endif
    for (int s = (int) blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    return sh[0];
}

/// out[row] = rms_norm(x[row]) * w over n, one block a row (in place allowed).
__global__ void k_rms_norm(const float* x, const float* w, float* out, int n, float eps, bool residual = false) {
    extern __shared__ float sh[];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* orow = out + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // Preserve the separate FP32 rounding before adding the residual.
        const float v = __fmul_rn(xr[i] * r, w ? w[i] : 1.0f);
        orow[i] = residual ? orow[i] + v : v;
    }
}

/// y[r] = dot(W row r, x), one block a row.
__global__ void k_gemv(const float* W, const float* x, float* y, int cols) {
    extern __shared__ float sh[];
    x += (size_t) blockIdx.y * cols;
    y += (size_t) blockIdx.y * gridDim.x;
    const float* row = W + (size_t) blockIdx.x * cols;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += row[i] * x[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) y[blockIdx.x] = s;
}

// Without explicit rounding, contraction can pick a different product
// on SM86 and SM120. A tiny RoPE discrepancy can change Q8 activation
// quantization and propagate into a different final distribution.
__device__ __forceinline__ float2 rotate_pair(float2 x, float2 phase) {
    const float re = __fsub_rn(__fmul_rn(x.x, phase.x), __fmul_rn(x.y, phase.y));
    const float im = __fadd_rn(__fmul_rn(x.x, phase.y), __fmul_rn(x.y, phase.x));
    return make_float2(re, im);
}

__device__ __forceinline__ float2 rope_phase(int i, int D, int pos, float base) {
    const double theta = double(pos) * pow(double(base), -2.0 * double(i) / double(D));
    return make_float2(float(cos(theta)), float(sin(theta)));
}

__global__ void k_rope(float* x, int D, int pos, float base, const int* cursor) {
    if (cursor) pos = *cursor;
    pos += int(blockIdx.y);
    float* v = x + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * D;
    for (int i = threadIdx.x; i < D/2; i += blockDim.x) {
        const auto y = rotate_pair(make_float2(v[2*i], v[2*i+1]), rope_phase(i, D, pos, base));
        v[2*i] = y.x;
        v[2*i+1] = y.y;
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// One phase table per batch. All sliding layers share the model's base
// and position. The table is independent of the head and projection.
__global__ void k_rope_table(float2* phase, int D, int pos, float base, const int* cursor) {
    if (cursor) pos = *cursor;
    const int i = threadIdx.x;
    if (i < D/2)
        phase[blockIdx.x*(D/2)+i] = rope_phase(i, D, pos + int(blockIdx.x), base);
}

// One warp normalizes a query or key head, then rotates adjacent pairs.
// Reduce even and odd entries separately until the very last add, exactly
// matching the power-of-two tree in the scalar 256-thread reference.
template<int D>
__global__ void k_norm_qk(float* q, float* k, const float* qn, const float* kn,
                          int heads, int kv_heads, float eps, const float2* phase) {
    static_assert(D >= 2 && D <= 256 && (D & (D-1)) == 0);
    constexpr int pairs = D/2, groups = (pairs+31)/32;
    const int h = blockIdx.x, lane = threadIdx.x;
    const int row = blockIdx.y;
    const bool query = h < heads;
    auto* x = reinterpret_cast<float2*>(query ? q : k) +
              (query ? row*heads+h : row*kv_heads+h-heads) * pairs;
    const auto* w = reinterpret_cast<const float2*>(query ? qn : kn);
    float2 v[groups], s[groups];
#pragma unroll
    for (int i=0; i<groups; ++i) {
        const int j=lane+32*i;
        v[i] = j < pairs ? x[j] : make_float2(0.f,0.f);
        s[i] = make_float2(__fmul_rn(v[i].x,v[i].x), __fmul_rn(v[i].y,v[i].y));
    }
#pragma unroll
    for (int step=groups/2; step; step/=2) {
#pragma unroll
        for (int i=0; i<step; ++i) {
            s[i].x += s[i+step].x;
            s[i].y += s[i+step].y;
        }
    }
    float a=s[0].x, b=s[0].y;
#pragma unroll
    for (int offset=(pairs<32 ? pairs : 32)/2; offset; offset/=2) {
        a += __shfl_xor_sync(0xffffffffu,a,offset);
        b += __shfl_xor_sync(0xffffffffu,b,offset);
    }
    const float r = rsqrtf(__fadd_rn((a+b)/float(D),eps));
#pragma unroll
    for (int i=0; i<groups; ++i) {
        const int j=lane+32*i;
        if (j < pairs) {
            const float2 weight = w[j];
            const float2 value = make_float2(__fmul_rn(v[i].x*r,weight.x), __fmul_rn(v[i].y*r,weight.y));
            x[j] = phase ? rotate_pair(value,phase[row*pairs+j]) : value;
        }
    }
}

inline bool fused_qk_width(int d) {
    return d == 4 || d == 32 || d == 64 || d == 128 || d == 256;
}
inline void norm_qk(float* q, float* k, const float* qn, const float* kn, int heads, int kv_heads,
                    int d, int rows, float eps, const float2* phase, cudaStream_t stream) {
    const dim3 grid(heads + kv_heads, rows);
    switch (d) {
#define STRATA_MUSE_QK_CASE(D) \
    case D: k_norm_qk<D><<<grid,32,0,stream>>>(q,k,qn,kn,heads,kv_heads,eps,phase); break
        STRATA_MUSE_QK_CASE(4);
        STRATA_MUSE_QK_CASE(32);
        STRATA_MUSE_QK_CASE(64);
        STRATA_MUSE_QK_CASE(128);
        STRATA_MUSE_QK_CASE(256);
#undef STRATA_MUSE_QK_CASE
    }
}
#endif

}  // namespace
}  // namespace strata::muse_glimmer
