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

// q, k, v [n, 16 * 128] -> FP16 tiles [16 heads][np / 16][8][2][16][8]: 16 rows by 16 values, the first 8 values of every row and then the
// others, so that a wave's 16-byte reads of a tile fall on different banks of the shared memory.  q, k: rows are tokens, values the channels
// of tile [8].  v: rows are the channels, values the 16 tokens in the order the weights leave the first product in (the even ones, then the
// odd).  np: n rounded up to 128, the rest zeros.  grid (np, 16), block 128
template <typename T>
__global__ void k_attn_pack(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v, int n, int np, _Float16* __restrict__ qh,
                            _Float16* __restrict__ kh, _Float16* __restrict__ vh) {
    const int j = blockIdx.x, h = blockIdx.y, d = threadIdx.x, t = j & 15, c = d & 15;
    const size_t s = (size_t)j * 2048 + h * 128 + d, o = ((size_t)h * np + (j & ~15)) * 128 + (d >> 4) * 256;
    const bool in = j < n;
    const int at = (c >> 3) * 128 + t * 8 + (c & 7);
    qh[o + at] = in ? to_f16(ld<T>(q + s)) : (_Float16)0;
    kh[o + at] = in ? to_f16(ld<T>(k + s)) : (_Float16)0;
    vh[o + (t & 1) * 128 + c * 8 + (t >> 1)] = in ? to_f16(ld<T>(v + s)) : (_Float16)0;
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

template <typename T>
__global__ void __launch_bounds__(256) k_attn_wmma(const _Float16* __restrict__ qh, const _Float16* __restrict__ kh, const _Float16* __restrict__ vh, int n,
                                                   int np, float scale, T* __restrict__ ao) {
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
        for (int k = 0; k < 8; ++k) ao[(size_t)r * 2048 + h * 128 + t * 16 + 2 * k + hi] = cv<T>(acc[t][k] * inv);
#endif
}

// the kernels above are for RDNA3; the others keep the BLAS path
inline bool attn_wmma_device(int dev) {
    cudaDeviceProp p;
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
}
constexpr size_t attn_rows(int n) { return ((size_t)n + 127) / 128 * 128; }
constexpr size_t attn_pack_bytes(int n) { return attn_rows(n) * 2048 * 2 * 3; }   // q, k and v
// ao = softmax(scale q k^T) v for the 16 heads, all [n, 16 * 128]; pack: attn_pack_bytes(n)
template <typename T>
void launch_attn_wmma(const T* q, const T* k, const T* v, int n, float scale, T* ao, void* pack, cudaStream_t st) {
    const int np = (int)attn_rows(n);
    _Float16 *qh = (_Float16*)pack, *kh = qh + (size_t)np * 2048, *vh = kh + (size_t)np * 2048;
    k_attn_pack<T><<<dim3(np, 16), 128, 0, st>>>(q, k, v, n, np, qh, kh, vh);
    k_attn_wmma<T><<<dim3(np / 128, 16), 256, 0, st>>>(qh, kh, vh, n, np, scale, ao);
}
