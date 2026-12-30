// ncx_hip_vision.cuh - the Pixtral vision encoder's attention on RDNA3 (included by ncx_vision.cu, HIP builds): softmax(q k^T) v in one kernel
// with the FP16 matrix instruction (16 x 16 x 16, FP32 accumulation), without the [n, n] scores in VRAM.
//
// v_wmma_f32_16x16x16_f16 on a wave of 32: C[2 k + hi][l16] += sum over x of A[2 k + hi][x] B[l16][x], where a lane has l16 = lane & 15,
// hi = lane >> 4 and holds row l16 of A and of B (both halves of the wave the same).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define NCXV_WMMA 1
#else
#define NCXV_WMMA 0
#endif

typedef __fp16 h16 __attribute__((__vector_size__(32)));
typedef float f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ _Float16 to_f16(float v) { return (_Float16)fminf(fmaxf(v, -65504.0f), 65504.0f); }

// rows [r0, r0 + grid) of q, k or v [n, 16 * 128] -> FP16 tiles [16 heads][np / 16][8][2][16][8]: 16 rows by 16 values, the first 8 values of
// every row and then the others, so that a wave's 16-byte reads of a tile fall on different banks of the shared memory.  q, k (fr: the 2D
// RoPE's frequencies, as in k_rope): rows are tokens, values the channels of tile [8].  v (fr null): rows are the channels, values the 16
// tokens in the order the weights leave the first product in (the even ones, then the odd).  np: n rounded up to 128, the rest zeros.
// grid (rows, 16), block 128
__global__ void k_attn_pack(const float* __restrict__ x, int r0, int n, int np, int wp, const float* __restrict__ fr, _Float16* __restrict__ out) {
    const int p = r0 + blockIdx.x, h = blockIdx.y, d = threadIdx.x, t = p & 15, c = d & 15, i = d >> 1;
    float y = 0.0f;
    if (p < n) {
        const float* e = x + (size_t)blockIdx.x * 2048 + h * 128;
        y = e[d];
        if (fr) {
            float s, co;
            sincosf(i < 32 ? (float)(p / wp) * fr[2 * i] : (float)(p % wp) * fr[2 * (i - 32) + 1], &s, &co);
            y = d & 1 ? e[d - 1] * s + y * co : y * co - e[d + 1] * s;
        }
    }
    const size_t o = ((size_t)h * np + (p & ~15)) * 128 + (d >> 4) * 256;
    out[o + (fr ? (c >> 3) * 128 + t * 8 + (c & 7) : (t & 1) * 128 + c * 8 + (t >> 1))] = to_f16(y);
}
__device__ __forceinline__ h16 tile_row(const uint4* t, int l16) {   // t: a tile of 32 uint4
    union {
        uint4 u[2];
        h16 v;
    } r;
    r.u[0] = t[l16];
    r.u[1] = t[16 + l16];
    return r.v;
}

__global__ void __launch_bounds__(256) k_attn_wmma(const _Float16* __restrict__ qh, const _Float16* __restrict__ kh, const _Float16* __restrict__ vh, int n,
                                                   int np, float scale, float* __restrict__ ao) {
#if NCXV_WMMA
    __shared__ __align__(16) uint4 sk[1024], sv[1024];
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, hi = lane >> 4, h = blockIdx.y, r = blockIdx.x * 128 + (tid >> 5) * 16 + l16;
    const size_t o = (size_t)h * np * 128;
    h16 Q[8];
    f8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        Q[t] = tile_row((const uint4*)(qh + o + (size_t)(r & ~15) * 128) + t * 32, l16);
        acc[t] = (f8)0.0f;
    }
    float m = -__int_as_float(0x7f800000), sum = 0.0f;
    const uint4 *K4 = (const uint4*)(kh + o), *V4 = (const uint4*)(vh + o);
    uint4 nk[4], nv[4];   // the next block, read while this one is worked on
    auto fetch = [&](int j0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            nk[i] = K4[(size_t)j0 * 16 + i * 256 + tid];
            nv[i] = V4[(size_t)j0 * 16 + i * 256 + tid];
        }
    };
    fetch(0);
    for (int j0 = 0; j0 < n; j0 += 64) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sk[i * 256 + tid] = nk[i];
            sv[i * 256 + tid] = nv[i];
        }
        __syncthreads();
        if (j0 + 64 < n) fetch(j0 + 64);
        f8 s[4];
        float mx = -__int_as_float(0x7f800000);
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            f8 c = (f8)0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tile_row(sk + (a * 8 + t) * 32, l16), Q[t], c);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                c[k] = j0 + a * 16 + 2 * k + hi < n ? c[k] * scale : -__int_as_float(0x7f800000);
                mx = fmaxf(mx, c[k]);
            }
            s[a] = c;
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        if (mx > m) {
            const float f = expf(m - mx);
            m = mx;
            sum *= f;
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[t] *= f;
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            union {
                _Float16 h[16];
                unsigned u[8];
                h16 v;
            } P, O;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                O.h[k] = (_Float16)expf(s[a][k] - m);
                sum += (float)O.h[k];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {   // the other half's keys
                const unsigned x = __builtin_amdgcn_permlanex16(O.u[k], O.u[k], 0x76543210u, 0xfedcba98u, false, false);
                P.u[k] = hi ? x : O.u[k];
                P.u[4 + k] = hi ? O.u[k] : x;
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tile_row(sv + (a * 8 + t) * 32, l16), P.v, acc[t]);
        }
        __syncthreads();
    }
    if (r >= n) return;
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int k = 0; k < 8; ++k) ao[(size_t)r * 2048 + h * 128 + t * 16 + 2 * k + hi] = acc[t][k] * inv;
#endif
}

// the kernels above are for RDNA3; the others keep the BLAS path
inline bool attn_wmma_device(int dev) {
    cudaDeviceProp p;
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
}
constexpr size_t attn_rows(int n) { return ((size_t)n + 127) / 128 * 128; }
constexpr size_t attn_pack_bytes(int n) { return attn_rows(n) * 2048 * 2; }   // of q, k or v
