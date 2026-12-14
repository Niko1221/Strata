// Native FITQ Dense Engine: cuBLAS INT8 (191 TOPS) prefill + Morrowmake FITQ t6/plain8 decode.
#include "strata/kernels/fitq_dense.hpp"

#include "fitq_rot.cuh"
#include "fitq_gemv.cuh"
#include "fitq_dec64.cuh"
#include "fitq_t8_pipe.cuh"
#include "fitq_load.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace {

using namespace tf_fitq;

// GDN head permutation (matches fitq_engine.cu) and its exact inverse.
__device__ __forceinline__ int gdn_perm(int j) { return (j < 16) ? (2 * j) : (2 * (j - 16) + 1); }
__device__ __forceinline__ int gdn_perm_inv(int p) { return (p & 1) ? (16 + (p >> 1)) : (p >> 1); }

// ------------------------------------------------------------------
// 1. Load-time 128-row block permutation for QkvVRows (mode=1) & GateRows (mode=2)
// ------------------------------------------------------------------
__global__ void k_perm_128_tiles(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                 int nblk, size_t u4_per_blk, int mode) {
    const size_t total = static_cast<size_t>(nblk) * u4_per_blk;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int bi = static_cast<int>(idx / u4_per_blk);
        const size_t rem = idx - static_cast<size_t>(bi) * u4_per_blk;
        int src_bi = bi;
        if (mode == 1) {
            if (bi >= 32) src_bi = 32 + gdn_perm(bi - 32);
        } else if (mode == 2) {
            src_bi = gdn_perm(bi);
        }
        dst[idx] = src[static_cast<size_t>(src_bi) * u4_per_blk + rem];
    }
}

__global__ void k_perm_128_srow(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                int N, int mode) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    const int bi = r >> 7;
    const int rem = r & 127;
    int src_bi = bi;
    if (mode == 1) {
        if (bi >= 32) src_bi = 32 + gdn_perm(bi - 32);
    } else if (mode == 2) {
        src_bi = gdn_perm(bi);
    }
    dst[r] = src[(src_bi << 7) + rem];
}

__global__ void k_perm_128_osign(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                 int nwords, int mode) {
    const int wi = blockIdx.x * blockDim.x + threadIdx.x;
    if (wi >= nwords) return;
    const int bi = wi >> 2;   // 4 uint32 words = 128 bits = 128 rows
    const int rem = wi & 3;
    int src_bi = bi;
    if (mode == 1) {
        if (bi >= 32) src_bi = 32 + gdn_perm(bi - 32);
    } else if (mode == 2) {
        src_bi = gdn_perm(bi);
    }
    dst[wi] = src[(src_bi << 2) + rem];
}

// ------------------------------------------------------------------
// 2. Coalesced tile -> signed int8_t[N, K] unpack (q ^ 0x80) for cuBLAS INT8
// ------------------------------------------------------------------
template <class Dec>
__global__ void __launch_bounds__(256) k_qplane_s8(const uint4* __restrict__ w4, int N, int K, int8_t* __restrict__ out) {
    constexpr int W = Dec::WORDS, WCH = W / 4;
    const int kt = (K + 63) / 64;
    const int nwt = ((N + 127) / 128) * kt;
    const int lane = threadIdx.x & 31;
    for (int wt = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
         wt < nwt;
         wt += (gridDim.x * blockDim.x) >> 5) {
        uint32_t wd[W];
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = ldg_stream16(w4 + (size_t(wt) * WCH + c) * 32 + lane);
            wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
        }
        const int i = 8 * (wt / kt) + (lane >> 2);
        const int j = 4 * (wt % kt) + (lane & 3);
        if (i >= N / 16 || j >= K / 16) continue;
#pragma unroll
        for (int f = 0; f < 16; ++f) {
            uint32_t a[4];
            Dec::regs(wd, f, a);
            *reinterpret_cast<uint4*>(out + size_t(16 * i + f) * K + 16 * j) =
                make_uint4(a[0] ^ 0x80808080u, a[1] ^ 0x80808080u,
                           a[2] ^ 0x80808080u, a[3] ^ 0x80808080u);
        }
    }
}

// ------------------------------------------------------------------
// 3. Fast FWHT-2048 (128t, 16 elem/t) & FWHT-4096 (256t, 16 elem/t) activation rotators
//    Supports both FP16 (prefill) and FP32 (decode) input + optional OutCols perm_in!
// ------------------------------------------------------------------
template <bool FROM_F32>
__global__ void __launch_bounds__(128) k_rot_2048(
    const void* __restrict__ in_ptr, int ldi, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum) {
    __shared__ float4 rot_sm4[512];  // 2048 floats = 8 KiB
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    const size_t row = blockIdx.x;
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int base = tid * 16;
    float x[16];
    if constexpr (FROM_F32) {
        const float4* src = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(in_ptr) + row * ldi + base);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v = __ldg(src + k);
            x[4 * k + 0] = v.x; x[4 * k + 1] = v.y; x[4 * k + 2] = v.z; x[4 * k + 3] = v.w;
        }
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(in_ptr) + row * ldi + base);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 u = __ldg(src + k);
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 h2 = *reinterpret_cast<const __half2*>(&ww[i]);
                const float2 f2 = __half22float2(h2);
                x[8 * k + 2 * i] = f2.x;
                x[8 * k + 2 * i + 1] = f2.y;
            }
        }
    }
    if (isign) {
        const uint32_t sw = __ldg(isign + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
    // 512-point warp FWHT (4 intra-thread + 5 intra-warp)
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fadd(__shfl_xor_sync(0xffffffffu, x[j], dl), fneg_if(x[j], up));
    }
    // Cross-warp 4-point FWHT via 8 KiB SMEM (exact same layout as tf_fitq_rot_2048_16!)
#pragma unroll
    for (int c = 0; c < 4; ++c)
        rot_sm4[(w * 4 + c) * 32 + lane] = make_float4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
    __syncthreads();
    const float4 v0 = rot_sm4[(0 * 4 + w) * 32 + lane];
    const float4 v1 = rot_sm4[(1 * 4 + w) * 32 + lane];
    const float4 v2 = rot_sm4[(2 * 4 + w) * 32 + lane];
    const float4 v3 = rot_sm4[(3 * 4 + w) * 32 + lane];
    const float a0[4] = {v0.x, v0.y, v0.z, v0.w}, a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const float a2[4] = {v2.x, v2.y, v2.z, v2.w}, a3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float t0 = fadd(a0[i], a1[i]), t1 = fsub(a0[i], a1[i]);
        const float t2 = fadd(a2[i], a3[i]), t3 = fsub(a2[i], a3[i]);
        x[0 + i] = fadd(t0, t2); x[4 + i] = fadd(t1, t3);
        x[8 + i] = fsub(t0, t2); x[12 + i] = fsub(t1, t3);
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = (amax > 0.f && !bad) ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + lane * 16 + w * 4);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[i] = f2u(fadd(fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(r[i] & 255u));
        }
        dst[k * 128] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[row] = r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3];
    }
}

// Fast 256-thread (8-warp) exact FWHT-4096 rotator (supports FP16/FP32 + optional OutCols perm_in!)
template <bool FROM_F32, bool PERM_OUTCOLS, bool HILO = false>
__global__ void __launch_bounds__(256) k_rot_4096(
    const void* __restrict__ in_ptr, int ldi, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum,
    int hi_lo_stride = 0) {
    // 8 warps * 520 floats = 16,640 B (bank-conflict-free stride 520 = 512 + 8)
    __shared__ float sm[8 * 520];
    __shared__ int8_t sm_q[4096];
    __shared__ float r_mx[8];
    __shared__ int r_sum[8];
    const size_t row = blockIdx.x;
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int base = tid * 16;  // 0..4080 in steps of 16
    const int src_base = PERM_OUTCOLS ? ((gdn_perm_inv(base >> 7) << 7) + (base & 127)) : base;
    float x[16];
    if constexpr (FROM_F32) {
        const float4* src = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(in_ptr) + row * ldi + src_base);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v = __ldg(src + k);
            x[4 * k + 0] = v.x; x[4 * k + 1] = v.y; x[4 * k + 2] = v.z; x[4 * k + 3] = v.w;
        }
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(in_ptr) + row * ldi + src_base);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 u = __ldg(src + k);
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 h2 = *reinterpret_cast<const __half2*>(&ww[i]);
                const float2 f2 = __half22float2(h2);
                x[8 * k + 2 * i] = f2.x;
                x[8 * k + 2 * i + 1] = f2.y;
            }
        }
    }
    if (isign) {
        const uint32_t sw = __ldg(isign + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
    // Stage 1 + 2: 512-point FWHT within each warp
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fadd(__shfl_xor_sync(0xffffffffu, x[j], dl), fneg_if(x[j], up));
    }
    // Store each warp's 512 results into sm[w * 520 + lane * 16 + j]
    float* sw_dst = sm + w * 520 + lane * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) sw_dst[j] = x[j];
    __syncthreads();

    // Stage 3: 8-point FWHT across the 8 warps for p = tid and p = tid + 256
    float v0[8], v1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v0[k] = sm[k * 520 + tid];
        v1[k] = sm[k * 520 + tid + 256];
    }
    auto fwht8 = [](float (&v)[8]) {
#pragma unroll
        for (int h = 1; h < 8; h <<= 1)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (!(j & h)) {
                    const float a = v[j], b = v[j + h];
                    v[j] = fadd(a, b);
                    v[j + h] = fsub(a, b);
                }
    };
    fwht8(v0);
    fwht8(v1);

    float m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float a0 = fabsf(v0[k]), a1 = fabsf(v1[k]);
        m = fmaxf(m, a0 == a0 ? a0 : __int_as_float(0x7F800000));
        m = fmaxf(m, a1 == a1 ? a1 : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    float amax = r_mx[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) amax = fmaxf(amax, r_mx[k]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = (amax > 0.f && !bad) ? fdiv(127.f, amax) : 0.f;

    int sum = 0, sum_lo = 0;
    int8_t qlo0[8], qlo1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float sc0 = bad ? 0.f : fmul(v0[k], s);
        const float sc1 = bad ? 0.f : fmul(v1[k], s);
        const int8_t q0 = int8_t(f2u(fadd(sc0, 12582912.f)) & 255u);
        const int8_t q1 = int8_t(f2u(fadd(sc1, 12582912.f)) & 255u);
        sm_q[k * 512 + tid] = q0;
        sm_q[k * 512 + tid + 256] = q1;
        sum += int(q0) + int(q1);
        if constexpr (HILO) {
            const float r0 = fmul(fsub(sc0, float(int(q0))), 128.f);
            const float r1 = fmul(fsub(sc1, float(int(q1))), 128.f);
            const int8_t l0 = int8_t(f2u(fadd(r0, 12582912.f)) & 255u);
            const int8_t l1 = int8_t(f2u(fadd(r1, 12582912.f)) & 255u);
            qlo0[k] = l0; qlo1[k] = l1;
            sum_lo += int(l0) + int(l1);
        }
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();

    // Coalesced 16-byte global store (hi)
    *reinterpret_cast<uint4*>(xq + row * ldq + tid * 16) =
        *reinterpret_cast<const uint4*>(sm_q + tid * 16);

    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) tot += r_sum[k];
        xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[row] = tot;
    }

    if constexpr (HILO) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sm_q[k * 512 + tid] = qlo0[k];
            sm_q[k * 512 + tid + 256] = qlo1[k];
        }
        sum_lo = warp_isum(sum_lo);
        if (lane == 0) r_sum[w] = sum_lo;
        __syncthreads();
        const size_t row_lo = row + static_cast<size_t>(hi_lo_stride);
        *reinterpret_cast<uint4*>(xq + row_lo * ldq + tid * 16) =
            *reinterpret_cast<const uint4*>(sm_q + tid * 16);
        if (tid == 0) {
            int tot_lo = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) tot_lo += r_sum[k];
            xamax[row_lo] = bad ? __int_as_float(0x7FFFFFFF) : fmul(amax, 1.0f / 128.0f);
            xsum[row_lo] = tot_lo;
        }
    }
}

// ------------------------------------------------------------------
// 4. In-place warp-only FWHT-128 + scale epilogue: int32_t Y -> float Y
//    1 warp per (tok, 128-row block), 4 elements/lane, ZERO SMEM!
// ------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_fitq_i32_fwht128_f32(
    void* __restrict__ Y_inout, int64_t ldy, int N, int T,
    const uint16_t* __restrict__ srow, const uint32_t* __restrict__ osign,
    const float* __restrict__ xamax, const int* __restrict__ xsum,
    float g, float c_bias) {
    // c_bias = 128.0f - c (0.5f for t6, 0.0f for plain8)
    const int nblk = N >> 7;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_w = T * nblk;
    const int stride_w = (gridDim.x * blockDim.x) >> 5;

    for (int widx = wid; widx < total_w; widx += stride_w) {
        const int tok = widx / nblk;
        const int blk = widx - tok * nblk;
        const int r0 = (blk << 7) + (lane << 2);

        int4* p_i4 = reinterpret_cast<int4*>(reinterpret_cast<int32_t*>(Y_inout) + size_t(tok) * ldy + r0);
        const int4 acc = *p_i4;
        const uint2 sv = *reinterpret_cast<const uint2*>(srow + r0);
        const float mg = fmul(xamax[tok], g);
        const float cx = fmul(c_bias, i2f(xsum[tok]));

        float z[4] = {
            fmul(fadd(i2f(acc.x), cx), fmul(mg, h2f_bits(uint16_t(sv.x)))),
            fmul(fadd(i2f(acc.y), cx), fmul(mg, h2f_bits(uint16_t(sv.x >> 16)))),
            fmul(fadd(i2f(acc.z), cx), fmul(mg, h2f_bits(uint16_t(sv.y)))),
            fmul(fadd(i2f(acc.w), cx), fmul(mg, h2f_bits(uint16_t(sv.y >> 16))))
        };
        // Exact 128-point warp FWHT (2 intra-thread + 5 shuffle stages)
        {
            const float a0 = fadd(z[0], z[1]), b0 = fsub(z[0], z[1]);
            const float a1 = fadd(z[2], z[3]), b1 = fsub(z[2], z[3]);
            z[0] = fadd(a0, a1); z[1] = fadd(b0, b1);
            z[2] = fsub(a0, a1); z[3] = fsub(b0, b1);
        }
#pragma unroll
        for (int dl = 1; dl < 32; dl <<= 1) {
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                z[i] = fadd(__shfl_xor_sync(0xffffffffu, z[i], dl), fneg_if(z[i], up));
        }
        if (osign != nullptr) {
            const uint32_t sb = (__ldg(osign + (r0 >> 5)) >> (r0 & 31)) & 15u;
            z[0] = fneg_if(z[0], sb & 1u);
            z[1] = fneg_if(z[1], (sb >> 1) & 1u);
            z[2] = fneg_if(z[2], (sb >> 2) & 1u);
            z[3] = fneg_if(z[3], (sb >> 3) & 1u);
        }
        *reinterpret_cast<float4*>(p_i4) = make_float4(z[0], z[1], z[2], z[3]);
    }
}

__global__ void __launch_bounds__(256) k_fitq_i32_fwht128_f32_hilo(
    const int32_t* __restrict__ Y_hi_i32, int64_t ldy_hi,
    const int32_t* __restrict__ Y_lo_i32, int64_t ldy_lo,
    float* __restrict__ Y_out_f32, int64_t ldy_out,
    int N, int T,
    const uint16_t* __restrict__ srow, const uint32_t* __restrict__ osign,
    const float* __restrict__ xamax_hi, const int* __restrict__ xsum_hi,
    const float* __restrict__ xamax_lo, const int* __restrict__ xsum_lo,
    float g, float c_bias) {
    const int nblk = N >> 7;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_w = T * nblk;
    const int stride_w = (gridDim.x * blockDim.x) >> 5;

    for (int widx = wid; widx < total_w; widx += stride_w) {
        const int tok = widx / nblk;
        const int blk = widx - tok * nblk;
        const int r0 = (blk << 7) + (lane << 2);

        const int4 ahi = *reinterpret_cast<const int4*>(Y_hi_i32 + size_t(tok) * ldy_hi + r0);
        const int4 alo = *reinterpret_cast<const int4*>(Y_lo_i32 + size_t(tok) * ldy_lo + r0);
        const uint2 sv = *reinterpret_cast<const uint2*>(srow + r0);
        const float mg_hi = fmul(xamax_hi[tok], g);
        const float mg_lo = fmul(xamax_lo[tok], g);
        const float cx_hi = fmul(c_bias, i2f(xsum_hi[tok]));
        const float cx_lo = fmul(c_bias, i2f(xsum_lo[tok]));

        const float v0 = fadd(fmul(fadd(i2f(ahi.x), cx_hi), mg_hi), fmul(fadd(i2f(alo.x), cx_lo), mg_lo));
        const float v1 = fadd(fmul(fadd(i2f(ahi.y), cx_hi), mg_hi), fmul(fadd(i2f(alo.y), cx_lo), mg_lo));
        const float v2 = fadd(fmul(fadd(i2f(ahi.z), cx_hi), mg_hi), fmul(fadd(i2f(alo.z), cx_lo), mg_lo));
        const float v3 = fadd(fmul(fadd(i2f(ahi.w), cx_hi), mg_hi), fmul(fadd(i2f(alo.w), cx_lo), mg_lo));

        float z[4] = {
            fmul(v0, h2f_bits(uint16_t(sv.x))),
            fmul(v1, h2f_bits(uint16_t(sv.x >> 16))),
            fmul(v2, h2f_bits(uint16_t(sv.y))),
            fmul(v3, h2f_bits(uint16_t(sv.y >> 16)))
        };
        {
            const float a0 = fadd(z[0], z[1]), b0 = fsub(z[0], z[1]);
            const float a1 = fadd(z[2], z[3]), b1 = fsub(z[2], z[3]);
            z[0] = fadd(a0, a1); z[1] = fadd(b0, b1);
            z[2] = fsub(a0, a1); z[3] = fsub(b0, b1);
        }
#pragma unroll
        for (int dl = 1; dl < 32; dl <<= 1) {
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                z[i] = fadd(__shfl_xor_sync(0xffffffffu, z[i], dl), fneg_if(z[i], up));
        }
        if (osign != nullptr) {
            const uint32_t sb = (__ldg(osign + (r0 >> 5)) >> (r0 & 31)) & 15u;
            z[0] = fneg_if(z[0], sb & 1u);
            z[1] = fneg_if(z[1], (sb >> 1) & 1u);
            z[2] = fneg_if(z[2], (sb >> 2) & 1u);
            z[3] = fneg_if(z[3], (sb >> 3) & 1u);
        }
        *reinterpret_cast<float4*>(Y_out_f32 + size_t(tok) * ldy_out + r0) = make_float4(z[0], z[1], z[2], z[3]);
    }
}

// ------------------------------------------------------------------
// 5. Native FITQ Decode kernels (t6 & plain8, T = 1..64) + fast BF16->F32
// ------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 2) k_fqd_t4_1(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T4P, V_FULL, 1, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 2) k_fqd_t4_2(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T4P, V_FULL, 2, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 1) k_fqd_t4_4(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T4, V_FULL, 4, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 3) k_fqd_t4_8p(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec64_body<Fq10T4, V_FULL>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 2) k_fqd_t5_1(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T5P, V_FULL, 1, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 2) k_fqd_t5_2(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T5P, V_FULL, 2, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 1) k_fqd_t5_4(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T5, V_FULL, 4, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 3) k_fqd_t5_8p(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec64_body<Fq10T5, V_FULL>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 2) k_fqd_t6_1(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T6P, V_FULL, 1, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 2) k_fqd_t6_2(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T6P, V_FULL, 2, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 1) k_fqd_t6_4(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<Fq10T6, V_FULL, 4, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 3) k_fqd_t6_8p(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec64_body<Fq10T6, V_FULL>(segs, nseg, rows);
}

extern "C" __global__ void __launch_bounds__(128, 3) k_fqd_p8_1(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<T8Pipe, V_FULL, 1, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 3) k_fqd_p8_2(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<T8, V_FULL, 2, 4, 1, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 2) k_fqd_p8_4c(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec_body<T8, V_FULL, 2, 4, 2, false>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 3) k_fqd_p8_8p(const __grid_constant__ SegTab segs, int nseg, int rows) {
    gdec64_body<T8, V_FULL>(segs, nseg, rows);
}

__global__ void __launch_bounds__(256) k_bf16_to_f32_strided(
    const uint16_t* __restrict__ src, float* __restrict__ dst, int T, int N, int64_t ldy) {
    const int n4 = N >> 2;
    const size_t tot = static_cast<size_t>(T) * static_cast<size_t>(n4);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < tot;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / static_cast<size_t>(n4));
        const int c4 = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(n4));
        const uint2 v = reinterpret_cast<const uint2*>(src + static_cast<size_t>(r) * N)[c4];
        reinterpret_cast<float4*>(dst + static_cast<size_t>(r) * ldy)[c4] =
            make_float4(bf2f_bits(uint16_t(v.x)), bf2f_bits(uint16_t(v.x >> 16)),
                        bf2f_bits(uint16_t(v.y)), bf2f_bits(uint16_t(v.y >> 16)));
    }
}

__global__ void __launch_bounds__(256) k_bf16_to_f32_vec4(const uint2* __restrict__ src, float4* __restrict__ dst, size_t n4) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint2 v = src[i];
        dst[i] = make_float4(bf2f_bits(uint16_t(v.x)), bf2f_bits(uint16_t(v.x >> 16)),
                             bf2f_bits(uint16_t(v.y)), bf2f_bits(uint16_t(v.y >> 16)));
    }
}

__global__ void __launch_bounds__(256) k_bf16_add_hilo_to_f32_vec4(
    const uint2* __restrict__ src_hi, const uint2* __restrict__ src_lo, float4* __restrict__ dst, size_t n4) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint2 vh = src_hi[i], vl = src_lo[i];
        dst[i] = make_float4(
            fadd(bf2f_bits(uint16_t(vh.x)), bf2f_bits(uint16_t(vl.x))),
            fadd(bf2f_bits(uint16_t(vh.x >> 16)), bf2f_bits(uint16_t(vl.x >> 16))),
            fadd(bf2f_bits(uint16_t(vh.y)), bf2f_bits(uint16_t(vl.y))),
            fadd(bf2f_bits(uint16_t(vh.y >> 16)), bf2f_bits(uint16_t(vl.y >> 16))));
    }
}

__global__ void __launch_bounds__(256) k_bf16_add_hilo_to_f32_strided(
    const uint16_t* __restrict__ src_hi, const uint16_t* __restrict__ src_lo,
    float* __restrict__ dst, int T, int N, int64_t ldy) {
    const int n4 = N >> 2;
    const size_t tot = static_cast<size_t>(T) * static_cast<size_t>(n4);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < tot;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / static_cast<size_t>(n4));
        const int c4 = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(n4));
        const uint2 vh = reinterpret_cast<const uint2*>(src_hi + static_cast<size_t>(r) * N)[c4];
        const uint2 vl = reinterpret_cast<const uint2*>(src_lo + static_cast<size_t>(r) * N)[c4];
        reinterpret_cast<float4*>(dst + static_cast<size_t>(r) * ldy)[c4] = make_float4(
            fadd(bf2f_bits(uint16_t(vh.x)), bf2f_bits(uint16_t(vl.x))),
            fadd(bf2f_bits(uint16_t(vh.x >> 16)), bf2f_bits(uint16_t(vl.x >> 16))),
            fadd(bf2f_bits(uint16_t(vh.y)), bf2f_bits(uint16_t(vl.y))),
            fadd(bf2f_bits(uint16_t(vh.y >> 16)), bf2f_bits(uint16_t(vl.y >> 16))));
    }
}

// Persistent small per-device scratch for prefill metadata (32 KiB) & decode workspace (~2.5 MiB)
struct DenseScratch {
    bool init = false;
    // Prefill metadata (max T = 8192)
    float* pf_amax = nullptr;
    int* pf_sum = nullptr;
    int8_t* pf_x_fallback = nullptr;  // only allocated if Gemm scratch < W_s8 + X_s8
    size_t pf_x_fallback_bytes = 0;

    // Prefill rotation cache (avoids double rot_2048 for attn_qkv + attn_gate!)
    const void* last_x = nullptr;
    int64_t last_t = 0;
    int last_k = 0;
    const uint32_t* last_isign = nullptr;
    int last_perm = -1;
    const void* last_stream = nullptr;
    int8_t* last_x_s8 = nullptr;

    // Decode workspace (max T = 64, max K = 4096, max N = 8192)
    int8_t* dec_x = nullptr;          // 64 * 4096 = 256 KiB
    float* dec_amax = nullptr;        // 64 * 4 B
    int* dec_sum = nullptr;           // 64 * 4 B
    int* dec_acc[2] = {nullptr, nullptr};       // 2 slots x 32 * 8192 * 4 = 2 MiB (concurrent cs + side2_)
    unsigned* dec_cnt[2] = {nullptr, nullptr};  // 2 slots x 1024 * 4 B
    uint16_t* dec_bf16[2] = {nullptr, nullptr}; // 2 slots x 64 * 8192 * 2 = 2 MiB

    bool ensure() {
        if (init) return true;
        if (cudaMalloc(&pf_amax, 16384 * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&pf_sum,  16384 * sizeof(int)) != cudaSuccess) return false;
        if (cudaMalloc(&dec_x, 128 * 4096) != cudaSuccess) return false;
        if (cudaMalloc(&dec_amax, 128 * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&dec_sum,  128 * sizeof(int)) != cudaSuccess) return false;
        for (int sl = 0; sl < 2; ++sl) {
            if (cudaMalloc(&dec_acc[sl], 32 * 8192 * sizeof(int)) != cudaSuccess) return false;
            if (cudaMalloc(&dec_cnt[sl], 1024 * sizeof(unsigned)) != cudaSuccess) return false;
            if (cudaMalloc(&dec_bf16[sl], 64 * 8192 * sizeof(uint16_t)) != cudaSuccess) return false;
            cudaMemset(dec_acc[sl], 0, 32 * 8192 * sizeof(int));
            cudaMemset(dec_cnt[sl], 0, 1024 * sizeof(unsigned));
        }
        cudaFuncSetAttribute(k_fqd_t4_4,  cudaFuncAttributeMaxDynamicSharedMemorySize, dec_smem(4, 4));
        cudaFuncSetAttribute(k_fqd_t4_8p, cudaFuncAttributeMaxDynamicSharedMemorySize, d64_smem<Fq10T4>());
        cudaFuncSetAttribute(k_fqd_t5_4,  cudaFuncAttributeMaxDynamicSharedMemorySize, dec_smem(4, 4));
        cudaFuncSetAttribute(k_fqd_t5_8p, cudaFuncAttributeMaxDynamicSharedMemorySize, d64_smem<Fq10T5>());
        cudaFuncSetAttribute(k_fqd_t6_4,  cudaFuncAttributeMaxDynamicSharedMemorySize, dec_smem(4, 4));
        cudaFuncSetAttribute(k_fqd_t6_8p, cudaFuncAttributeMaxDynamicSharedMemorySize, d64_smem<Fq10T6>());
        cudaFuncSetAttribute(k_fqd_p8_8p, cudaFuncAttributeMaxDynamicSharedMemorySize, d64_smem<T8>());
        init = true;
        return true;
    }
};

DenseScratch& scratch_for_cur_dev() {
    static DenseScratch devs[16];
    int d = 0;
    cudaGetDevice(&d);
    return devs[d & 15];
}

}  // namespace

namespace strata::kernels {

static inline size_t dense_wch(int code) {
    if (code == 4) return 8u;   // t4: 32 words
    if (code == 5) return 10u;  // t5: 40 words
    if (code == 6) return 12u;  // t6: 48 words
    return 16u;                 // plain8: 64 words
}

size_t fitq_dense_tile_bytes(int N, int K, int code) {
    const size_t nb = static_cast<size_t>((N + 127) / 128);
    const size_t kt = static_cast<size_t>((K + 63) / 64);
    return nb * kt * dense_wch(code) * 32u * 16u;
}

void fitq_dense_permute_128_blocks(const void* w_src, void* w_dst,
                                   const uint16_t* srow_src, uint16_t* srow_dst,
                                   int N, int K, int code, int mode, void* stream) {
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int nblk = (N + 127) / 128;
    const size_t kt = static_cast<size_t>((K + 63) / 64);
    const size_t wch = dense_wch(code);
    const size_t u4_per_blk = kt * wch * 32u;
    const size_t total = static_cast<size_t>(nblk) * u4_per_blk;
    const int blocks = static_cast<int>(std::min<size_t>((total + 255u) / 256u, 65535u));
    k_perm_128_tiles<<<blocks, 256, 0, cs>>>(
        static_cast<const uint4*>(w_src), static_cast<uint4*>(w_dst), nblk, u4_per_blk, mode);
    k_perm_128_srow<<<(N + 255) / 256, 256, 0, cs>>>(srow_src, srow_dst, N, mode);
}


__global__ void __launch_bounds__(256) k_repack_words_local(const uint32_t* __restrict__ src, int N, int K, int words, uint4* __restrict__ dst) {
    tf_fitq::repack_body(src, N, K, words, dst);
}
__global__ void __launch_bounds__(256) k_repack_u8_local(const uint8_t* __restrict__ src, int N, int K, uint4* __restrict__ dst) {
    tf_fitq::repack_u8_body(src, N, K, dst);
}

bool fitq_dense_upload_and_pack(const uint8_t* h_raw, size_t raw_bytes, const uint8_t* h_srow,
                                const uint8_t* h_osign, int N, int K, int code, int out_perm,
                                void* d_tiles_out, uint16_t* d_srow_out, uint32_t* d_osign_out,
                                void* d_stage, size_t stage_bytes, void* stream, std::string& err) {
    if (!scratch_for_cur_dev().ensure()) { err = "fitq_dense_upload_and_pack: workspace alloc failed"; return false; }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t tile_bytes = fitq_dense_tile_bytes(N, K, code);
    const size_t sr_bytes = static_cast<size_t>(N) * 2u;
    const size_t os_bytes = h_osign ? static_cast<size_t>(N / 8) : 0u;
    const size_t raw_aligned = (raw_bytes + 255u) & ~size_t(255u);
    const size_t tile_aligned = (tile_bytes + 255u) & ~size_t(255u);
    const size_t sr_aligned = (sr_bytes + 255u) & ~size_t(255u);
    const size_t need = raw_aligned + (out_perm ? (tile_aligned + sr_aligned + os_bytes) : 0u);
    if (need > stage_bytes) {
        err = "fitq_dense_upload_and_pack: staging buffer too small";
        return false;
    }
    uint8_t* stg_raw = static_cast<uint8_t*>(d_stage);
    if (cudaMemcpyAsync(stg_raw, h_raw, raw_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        err = "fitq_dense_upload_and_pack: raw memcpy failed";
        return false;
    }
    void* pack_dst = out_perm ? static_cast<void*>(stg_raw + raw_aligned) : d_tiles_out;
    const size_t nb = static_cast<size_t>((N + 127) / 128);
    const size_t kt = static_cast<size_t>((K + 63) / 64);
    if (code == 7) {
        const size_t tot = nb * kt * 16u * 32u;
        const int blocks = static_cast<int>(std::min<size_t>((tot + 255u) / 256u, 65535u));
        k_repack_u8_local<<<blocks, 256, 0, cs>>>(stg_raw, N, K, static_cast<uint4*>(pack_dst));
    } else {
        const size_t wch = dense_wch(code);
        const int words = static_cast<int>(wch * 4u);
        const size_t tot = nb * kt * wch * 32u;
        const int blocks = static_cast<int>(std::min<size_t>((tot + 255u) / 256u, 65535u));
        k_repack_words_local<<<blocks, 256, 0, cs>>>(reinterpret_cast<const uint32_t*>(stg_raw), N, K, words, static_cast<uint4*>(pack_dst));
    }
    if (out_perm) {
        uint16_t* stg_sr = reinterpret_cast<uint16_t*>(stg_raw + raw_aligned + tile_aligned);
        if (cudaMemcpyAsync(stg_sr, h_srow, sr_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "fitq_dense_upload_and_pack: srow memcpy failed";
            return false;
        }
        fitq_dense_permute_128_blocks(pack_dst, d_tiles_out, stg_sr, d_srow_out, N, K, code, out_perm, cs);
        if (h_osign && d_osign_out) {
            uint32_t* stg_os = reinterpret_cast<uint32_t*>(stg_raw + raw_aligned + tile_aligned + sr_aligned);
            if (cudaMemcpyAsync(stg_os, h_osign, os_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = "fitq_dense_upload_and_pack: osign memcpy failed";
                return false;
            }
            const int nwords = N / 32;
            k_perm_128_osign<<<(nwords + 255) / 256, 256, 0, cs>>>(stg_os, d_osign_out, nwords, out_perm);
        }
    } else {
        if (cudaMemcpyAsync(d_srow_out, h_srow, sr_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "fitq_dense_upload_and_pack: srow memcpy failed";
            return false;
        }
        if (h_osign && d_osign_out) {
            if (cudaMemcpyAsync(d_osign_out, h_osign, os_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = "fitq_dense_upload_and_pack: osign memcpy failed";
                return false;
            }
        }
    }
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "fitq_dense_upload_and_pack: sync failed";
        return false;
    }
    return true;
}

void fitq_dense_invalidate_cache() {
    auto& sc = scratch_for_cur_dev();
    sc.last_x = nullptr;
}

static inline bool fitq_dense_hilo_4096() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_FITQ_DENSE_HILO");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return on;
}

bool fitq_dense_prefill(const FitqDenseTensor& t,
                        const uint16_t* X_f16, int64_t ldx,
                        float* Y_f32, int64_t ldy, int64_t T,
                        void* gemm_scratch, size_t scratch_bytes,
                        void* cublas_handle, void* stream,
                        std::string& err) {
    if (T <= 0) return true;
    auto& sc = scratch_for_cur_dev();
    if (!sc.ensure()) { err = "fitq_dense_prefill: workspace alloc failed"; return false; }

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const cublasHandle_t cb = static_cast<cublasHandle_t>(cublas_handle);
    const int64_t eff_ldx = (ldx > 0) ? ldx : t.K;
    const int64_t eff_ldy = (ldy > 0) ? ldy : t.N;
    const bool use_hilo = (t.rot_in == 4096 && t.K == 4096 && fitq_dense_hilo_4096());
    const size_t w_s8_bytes = (static_cast<size_t>(t.N) * static_cast<size_t>(t.K) + 255u) & ~size_t(255u);

    auto unpack_w = [&](int8_t* dst) -> bool {
        const int nwt = ((t.N + 127) / 128) * ((t.K + 63) / 64);
        const int unpack_blocks = std::min((nwt + 7) / 8, 65535);
        if (t.code == 4)      k_qplane_s8<Fq10T4><<<unpack_blocks, 256, 0, cs>>>(static_cast<const uint4*>(t.w), t.N, t.K, dst);
        else if (t.code == 5) k_qplane_s8<Fq10T5><<<unpack_blocks, 256, 0, cs>>>(static_cast<const uint4*>(t.w), t.N, t.K, dst);
        else if (t.code == 6) k_qplane_s8<Fq10T6><<<unpack_blocks, 256, 0, cs>>>(static_cast<const uint4*>(t.w), t.N, t.K, dst);
        else if (t.code == 7) k_qplane_s8<T8><<<unpack_blocks, 256, 0, cs>>>(static_cast<const uint4*>(t.w), t.N, t.K, dst);
        else { err = "fitq_dense_prefill: unsupported code"; return false; }
        return true;
    };

    auto run_tail_row = [&](int8_t* d_x_s8, int64_t src_row, uint16_t* dst_bf) {
        const int nunits = t.N / 128;
        const size_t sm1 = size_t(dec_smem(1, 4));
        SegTab tab{};
        Seg& sg = tab.s[0];
        sg.w = t.w; sg.kt = t.K / 64; sg.kts = sg.kt; sg.nks = 1;
        sg.N = t.N; sg.n128 = t.N; sg.ntok = 1; sg.tok_in = nullptr;
        sg.xq = d_x_s8 + static_cast<size_t>(src_row) * t.K; sg.ldx = t.K;
        sg.xamax = sc.pf_amax + src_row; sg.xsum = sc.pf_sum + src_row;
        sg.acc = sc.dec_acc[0]; sg.cnt = sc.dec_cnt[0];
        sg.out = dst_bf; sg.ldo = t.N;
        sg.srow = t.srow; sg.osign = t.osign; sg.bo = t.rot_out;
        sg.g = t.g; sg.c = t.c;
        sg.unit0 = 0; sg.units = nunits; sg.b0 = 0;
        if (t.code == 4)      k_fqd_t4_1<<<nunits, 128, sm1, cs>>>(tab, 1, 1);
        else if (t.code == 5) k_fqd_t5_1<<<nunits, 128, sm1, cs>>>(tab, 1, 1);
        else if (t.code == 6) k_fqd_t6_1<<<nunits, 128, sm1, cs>>>(tab, 1, 1);
        else                  k_fqd_p8_1<<<nunits, 128, sm1, cs>>>(tab, 1, 1);
    };

    // Fast 15-bit HILO path for K=4096: unpack W_s8 ONCE, then ONE batched cublasGemmEx(N, 2*tc, K) per <=2048 slice!
    if (use_hilo) {
        if (gemm_scratch == nullptr || w_s8_bytes + 65536u > scratch_bytes) {
            err = "fitq_dense_prefill(hilo): gemm_scratch too small";
            return false;
        }
        int8_t* d_w_s8 = static_cast<int8_t*>(gemm_scratch);
        bool w_unpacked = false;
        const size_t rem_bytes = scratch_bytes - w_s8_bytes;
        const size_t bytes_per_tok = static_cast<size_t>(2 * t.K) + static_cast<size_t>(2 * t.N * 4);
        int64_t max_tc = std::min<int64_t>(2048, static_cast<int64_t>((rem_bytes - 1024u) / bytes_per_tok));
        max_tc = (max_tc & ~int64_t(3));
        if (max_tc < 4) { err = "fitq_dense_prefill(hilo): scratch too small for slice"; return false; }

        sc.last_x = nullptr;
        for (int64_t t0 = 0; t0 < T; t0 += max_tc) {
            const int64_t tc = std::min<int64_t>(max_tc, T - t0);
            const uint16_t* Xp = X_f16 + static_cast<size_t>(t0) * eff_ldx;
            float* Yp = Y_f32 + static_cast<size_t>(t0) * eff_ldy;

            const size_t x_bytes = (static_cast<size_t>(2 * tc) * static_cast<size_t>(t.K) + 255u) & ~size_t(255u);
            int8_t* d_x_s8 = d_w_s8 + w_s8_bytes;
            int32_t* d_y_all = reinterpret_cast<int32_t*>(d_x_s8 + x_bytes);

            if (t.perm_in == 3) {
                k_rot_4096<false, true, true><<<static_cast<unsigned>(tc), 256, 0, cs>>>(
                    Xp, static_cast<int>(eff_ldx), t.isign, d_x_s8, t.K, sc.pf_amax, sc.pf_sum, static_cast<int>(tc));
            } else {
                k_rot_4096<false, false, true><<<static_cast<unsigned>(tc), 256, 0, cs>>>(
                    Xp, static_cast<int>(eff_ldx), t.isign, d_x_s8, t.K, sc.pf_amax, sc.pf_sum, static_cast<int>(tc));
            }

            const int64_t tc_main = tc & ~int64_t(3);
            const int64_t tc_rem  = tc - tc_main;

            if (tc_main > 0) {
                if (!w_unpacked) {
                    if (!unpack_w(d_w_s8)) return false;
                    w_unpacked = true;
                }
                const int32_t ialpha = 1, ibeta = 0;
                const int total_w = static_cast<int>(tc_main) * (t.N >> 7);
                const int epi_blocks = std::min((total_w + 7) / 8, 65535);
                if (tc_rem == 0) {
                    // Contiguous [X_hi(tc); X_lo(tc)] -> ONE single batched INT8 GEMM!
                    cublasStatus_t st = cublasGemmEx(
                        cb, CUBLAS_OP_T, CUBLAS_OP_N,
                        t.N, static_cast<int>(2 * tc), t.K,
                        &ialpha,
                        d_w_s8, CUDA_R_8I, t.K,
                        d_x_s8, CUDA_R_8I, t.K,
                        &ibeta,
                        d_y_all, CUDA_R_32I, t.N,
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        err = "fitq_dense_prefill(hilo): cublasGemmEx failed (" + std::to_string(static_cast<int>(st)) + ")";
                        return false;
                    }
                    k_fitq_i32_fwht128_f32_hilo<<<epi_blocks, 256, 0, cs>>>(
                        d_y_all, t.N, d_y_all + static_cast<size_t>(tc) * t.N, t.N,
                        Yp, eff_ldy, t.N, static_cast<int>(tc),
                        t.srow, t.osign, sc.pf_amax, sc.pf_sum, sc.pf_amax + tc, sc.pf_sum + tc, t.g, 128.0f - t.c);
                } else {
                    cublasStatus_t st1 = cublasGemmEx(
                        cb, CUBLAS_OP_T, CUBLAS_OP_N,
                        t.N, static_cast<int>(tc_main), t.K,
                        &ialpha, d_w_s8, CUDA_R_8I, t.K, d_x_s8, CUDA_R_8I, t.K,
                        &ibeta, d_y_all, CUDA_R_32I, t.N,
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    cublasStatus_t st2 = cublasGemmEx(
                        cb, CUBLAS_OP_T, CUBLAS_OP_N,
                        t.N, static_cast<int>(tc_main), t.K,
                        &ialpha, d_w_s8, CUDA_R_8I, t.K, d_x_s8 + static_cast<size_t>(tc) * t.K, CUDA_R_8I, t.K,
                        &ibeta, d_y_all + static_cast<size_t>(tc_main) * t.N, CUDA_R_32I, t.N,
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st1 != CUBLAS_STATUS_SUCCESS || st2 != CUBLAS_STATUS_SUCCESS) {
                        err = "fitq_dense_prefill(hilo tail): cublasGemmEx failed";
                        return false;
                    }
                    k_fitq_i32_fwht128_f32_hilo<<<epi_blocks, 256, 0, cs>>>(
                        d_y_all, t.N, d_y_all + static_cast<size_t>(tc_main) * t.N, t.N,
                        Yp, eff_ldy, t.N, static_cast<int>(tc_main),
                        t.srow, t.osign, sc.pf_amax, sc.pf_sum, sc.pf_amax + tc, sc.pf_sum + tc, t.g, 128.0f - t.c);
                }
            }
            if (tc_rem > 0) {
                for (int64_t r = 0; r < tc_rem; ++r) {
                    run_tail_row(d_x_s8, tc_main + r, sc.dec_bf16[0] + static_cast<size_t>(r) * t.N);
                    run_tail_row(d_x_s8, tc + tc_main + r, sc.dec_bf16[1] + static_cast<size_t>(r) * t.N);
                }
                const size_t tot4 = static_cast<size_t>(tc_rem) * static_cast<size_t>(t.N >> 2);
                const int blocks = static_cast<int>(std::min<size_t>((tot4 + 255u) / 256u, 65535u));
                k_bf16_add_hilo_to_f32_strided<<<blocks, 256, 0, cs>>>(
                    sc.dec_bf16[0], sc.dec_bf16[1], Yp + static_cast<size_t>(tc_main) * eff_ldy,
                    static_cast<int>(tc_rem), t.N, eff_ldy);
            }
        }
        return true;
    }

    // Standard single-slice path (K=2048 RMSNormed inputs, or K=4096 when STRATA_FITQ_DENSE_HILO=0)
    const size_t x_s8_bytes = (static_cast<size_t>(T) * static_cast<size_t>(t.K) + 255u) & ~size_t(255u);
    int8_t* d_x_s8 = nullptr;
    int8_t* d_w_s8 = nullptr;
    if (gemm_scratch != nullptr && x_s8_bytes + w_s8_bytes <= scratch_bytes) {
        d_x_s8 = static_cast<int8_t*>(gemm_scratch);
        d_w_s8 = d_x_s8 + x_s8_bytes;
    } else if (gemm_scratch != nullptr && w_s8_bytes <= scratch_bytes) {
        d_w_s8 = static_cast<int8_t*>(gemm_scratch);
        if (sc.pf_x_fallback_bytes < x_s8_bytes) {
            if (sc.pf_x_fallback) cudaFree(sc.pf_x_fallback);
            if (cudaMalloc(&sc.pf_x_fallback, x_s8_bytes) != cudaSuccess) {
                sc.pf_x_fallback = nullptr; sc.pf_x_fallback_bytes = 0;
                err = "fitq_dense_prefill: d_x_s8 fallback alloc failed";
                return false;
            }
            sc.pf_x_fallback_bytes = x_s8_bytes;
        }
        d_x_s8 = sc.pf_x_fallback;
    } else {
        err = "fitq_dense_prefill: gemm_scratch too small";
        return false;
    }

    const bool hit = (sc.last_x == X_f16 && sc.last_t == T && sc.last_k == t.K &&
                      sc.last_isign == t.isign && sc.last_perm == t.perm_in &&
                      sc.last_stream == stream && sc.last_x_s8 == d_x_s8);
    if (!hit) {
        if (t.rot_in == 2048 && t.K == 2048) {
            k_rot_2048<false><<<static_cast<unsigned>(T), 128, 0, cs>>>(
                X_f16, static_cast<int>(eff_ldx), t.isign, d_x_s8, t.K, sc.pf_amax, sc.pf_sum);
        } else if (t.rot_in == 4096 && t.K == 4096) {
            if (t.perm_in == 3) {
                k_rot_4096<false, true, false><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                    X_f16, static_cast<int>(eff_ldx), t.isign, d_x_s8, t.K, sc.pf_amax, sc.pf_sum, 0);
            } else {
                k_rot_4096<false, false, false><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                    X_f16, static_cast<int>(eff_ldx), t.isign, d_x_s8, t.K, sc.pf_amax, sc.pf_sum, 0);
            }
        } else {
            err = "fitq_dense_prefill: unsupported rot_in/K";
            return false;
        }
        sc.last_x = X_f16; sc.last_t = T; sc.last_k = t.K;
        sc.last_isign = t.isign; sc.last_perm = t.perm_in;
        sc.last_stream = stream; sc.last_x_s8 = d_x_s8;
    }

    const int64_t T_main = T & ~int64_t(3);
    const int64_t T_rem  = T - T_main;

    if (T_main > 0) {
        if (!unpack_w(d_w_s8)) return false;
        const int32_t ialpha = 1, ibeta = 0;
        cublasStatus_t st = cublasGemmEx(
            cb, CUBLAS_OP_T, CUBLAS_OP_N,
            t.N, static_cast<int>(T_main), t.K,
            &ialpha, d_w_s8, CUDA_R_8I, t.K, d_x_s8, CUDA_R_8I, t.K,
            &ibeta, reinterpret_cast<int32_t*>(Y_f32), CUDA_R_32I, static_cast<int>(eff_ldy),
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = "fitq_dense_prefill: cublasGemmEx(INT8) failed (" + std::to_string(static_cast<int>(st)) + ")";
            return false;
        }
        const int total_w = static_cast<int>(T_main) * (t.N >> 7);
        const int epi_blocks = std::min((total_w + 7) / 8, 65535);
        k_fitq_i32_fwht128_f32<<<epi_blocks, 256, 0, cs>>>(
            Y_f32, eff_ldy, t.N, static_cast<int>(T_main), t.srow, t.osign, sc.pf_amax, sc.pf_sum, t.g, 128.0f - t.c);
    }

    if (T_rem > 0) {
        for (int64_t r = 0; r < T_rem; ++r) {
            run_tail_row(d_x_s8, T_main + r, sc.dec_bf16[0] + static_cast<size_t>(r) * t.N);
        }
        const size_t tot4 = static_cast<size_t>(T_rem) * static_cast<size_t>(t.N >> 2);
        const int blocks = static_cast<int>(std::min<size_t>((tot4 + 255u) / 256u, 65535u));
        k_bf16_to_f32_strided<<<blocks, 256, 0, cs>>>(
            sc.dec_bf16[0], Y_f32 + static_cast<size_t>(T_main) * eff_ldy,
            static_cast<int>(T_rem), t.N, eff_ldy);
    }
    return true;
}

void fitq_rot_2048_f32(int T, const float* X_f32, const uint32_t* isign,
                       int8_t* xq, int ldq, float* xamax, int* xsum, void* stream) {
    if (T <= 0) return;
    k_rot_2048<true><<<static_cast<unsigned>(T), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        X_f32, 2048, isign, xq, ldq, xamax, xsum);
}

void fitq_dense_rot_f32(const FitqDenseTensor& t, const float* X_f32, int T, void* stream) {
    if (T <= 0) return;
    auto& sc = scratch_for_cur_dev();
    if (!sc.ensure()) return;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (t.rot_in == 2048 && t.K == 2048) {
        k_rot_2048<true><<<static_cast<unsigned>(T), 128, 0, cs>>>(
            X_f32, t.K, t.isign, sc.dec_x, t.K, sc.dec_amax, sc.dec_sum);
    } else if (t.rot_in == 4096 && t.K == 4096) {
        const bool use_hilo = fitq_dense_hilo_4096();
        if (use_hilo) {
            if (t.perm_in == 3) {
                k_rot_4096<true, true, true><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                    X_f32, t.K, t.isign, sc.dec_x, t.K, sc.dec_amax, sc.dec_sum, T);
            } else {
                k_rot_4096<true, false, true><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                    X_f32, t.K, t.isign, sc.dec_x, t.K, sc.dec_amax, sc.dec_sum, T);
            }
        } else {
            if (t.perm_in == 3) {
                k_rot_4096<true, true, false><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                    X_f32, t.K, t.isign, sc.dec_x, t.K, sc.dec_amax, sc.dec_sum, 0);
            } else {
                k_rot_4096<true, false, false><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                    X_f32, t.K, t.isign, sc.dec_x, t.K, sc.dec_amax, sc.dec_sum, 0);
            }
        }
    }
}

void fitq_dense_decode(const FitqDenseTensor& t, const float* X_f32, float* Y_f32,
                       int T, bool reuse_rot, int slot, void* stream) {
    if (T <= 0) return;
    auto& sc = scratch_for_cur_dev();
    if (!sc.ensure()) return;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (!reuse_rot) {
        fitq_dense_rot_f32(t, X_f32, T, stream);
    }

    const bool use_hilo = (t.rot_in == 4096 && t.K == 4096 && fitq_dense_hilo_4096());
    uint16_t* bf_out = sc.dec_bf16[slot & 1];
    const int nunits = t.N / 128;

    static const int dense_sk_env = []() -> int {
        const char* e = std::getenv("STRATA_FITQ_DENSE_SK");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 1;
    }();
    auto dispatch_rows = [&](int row_off, int rows, uint16_t* out_ptr, int b0_flag) {
        const int kt = t.K / 64;
        int nks = 1;
        if (dense_sk_env > 0 && rows <= 32 && !(t.code == 7 && rows > 16)) {
            if (dense_sk_env > 1) {
                nks = dense_sk_env;
            } else {
                // Saturate 82-SM sm_86 GPUs: N=2048 (16 units) -> 64..80 CTAs; N=4096 (32) -> 64; N=6144 (48) -> 96
                if (nunits <= 16)      nks = (kt >= 40) ? 5 : ((kt >= 16) ? 4 : 1);
                else if (nunits <= 32) nks = (kt >= 16) ? 2 : 1;
                else if (nunits <= 48) nks = (kt >= 16) ? 2 : 1;
            }
            while (nks > 1) {
                const int kts = (kt + nks - 1) / nks;
                if (kts >= 4 && (nks - 1) * kts < kt) break;
                --nks;
            }
        }
        const int kts = (nks > 1) ? ((kt + nks - 1) / nks) : kt;
        const int grid_u = nunits * nks;

        SegTab tab{};
        Seg& sg = tab.s[0];
        sg.w = t.w;
        sg.kt = kt;
        sg.kts = kts;
        sg.nks = nks;
        sg.N = t.N;
        sg.n128 = t.N;
        sg.ntok = rows;
        sg.tok_in = nullptr;
        sg.xq = sc.dec_x + static_cast<size_t>(row_off) * t.K;
        sg.ldx = t.K;
        sg.xamax = sc.dec_amax + row_off;
        sg.xsum = sc.dec_sum + row_off;
        sg.acc = sc.dec_acc[slot & 1];
        sg.cnt = sc.dec_cnt[slot & 1];
        sg.out = out_ptr;
        sg.ldo = t.N;
        sg.srow = t.srow;
        sg.osign = t.osign;
        sg.bo = t.rot_out;
        sg.g = t.g;
        sg.c = t.c;
        sg.unit0 = 0;
        sg.units = grid_u;
        sg.b0 = b0_flag;

        if (t.code == 4) {
            if (rows <= 8)       k_fqd_t4_1<<<grid_u, 128, size_t(dec_smem(1, 4)), cs>>>(tab, 1, rows);
            else if (rows <= 16) k_fqd_t4_2<<<grid_u, 128, size_t(dec_smem(2, 4)), cs>>>(tab, 1, rows);
            else if (rows <= 32) k_fqd_t4_4<<<grid_u, 128, size_t(dec_smem(4, 4)), cs>>>(tab, 1, rows);
            else                 k_fqd_t4_8p<<<nunits, 128, size_t(d64_smem<Fq10T4>()), cs>>>(tab, 1, rows);
        } else if (t.code == 5) {
            if (rows <= 8)       k_fqd_t5_1<<<grid_u, 128, size_t(dec_smem(1, 4)), cs>>>(tab, 1, rows);
            else if (rows <= 16) k_fqd_t5_2<<<grid_u, 128, size_t(dec_smem(2, 4)), cs>>>(tab, 1, rows);
            else if (rows <= 32) k_fqd_t5_4<<<grid_u, 128, size_t(dec_smem(4, 4)), cs>>>(tab, 1, rows);
            else                 k_fqd_t5_8p<<<nunits, 128, size_t(d64_smem<Fq10T5>()), cs>>>(tab, 1, rows);
        } else if (t.code == 6) {
            if (rows <= 8)       k_fqd_t6_1<<<grid_u, 128, size_t(dec_smem(1, 4)), cs>>>(tab, 1, rows);
            else if (rows <= 16) k_fqd_t6_2<<<grid_u, 128, size_t(dec_smem(2, 4)), cs>>>(tab, 1, rows);
            else if (rows <= 32) k_fqd_t6_4<<<grid_u, 128, size_t(dec_smem(4, 4)), cs>>>(tab, 1, rows);
            else                 k_fqd_t6_8p<<<nunits, 128, size_t(d64_smem<Fq10T6>()), cs>>>(tab, 1, rows);
        } else {
            if (rows <= 8)       k_fqd_p8_1<<<grid_u, 128, size_t(dec_smem(1, 4)), cs>>>(tab, 1, rows);
            else if (rows <= 16) k_fqd_p8_2<<<grid_u, 128, size_t(dec_smem(2, 4)), cs>>>(tab, 1, rows);
            else if (rows <= 32) k_fqd_p8_4c<<<nunits * 2, 128, size_t(dec_smem(2, 4)), cs>>>(tab, 1, rows);
            else                 k_fqd_p8_8p<<<nunits, 128, size_t(d64_smem<T8>()), cs>>>(tab, 1, rows);
        }
    };

    const size_t n4 = (static_cast<size_t>(T) * static_cast<size_t>(t.N)) >> 2;
    const int blocks = static_cast<int>(std::min<size_t>((n4 + 255u) / 256u, 65535u));
    if (use_hilo) {
        if (2 * T <= 64) {
            // Single weight read for BOTH hi (rows 0..T-1) and lo (rows T..2T-1)!
            dispatch_rows(0, 2 * T, bf_out, 0);
        } else {
            dispatch_rows(0, T, bf_out, 0);
            dispatch_rows(T, T, bf_out + static_cast<size_t>(T) * t.N, 0);
        }
        k_bf16_add_hilo_to_f32_vec4<<<blocks, 256, 0, cs>>>(
            reinterpret_cast<const uint2*>(bf_out),
            reinterpret_cast<const uint2*>(bf_out + static_cast<size_t>(T) * t.N),
            reinterpret_cast<float4*>(Y_f32), n4);
    } else if (T <= 32) {
        // Direct FP32 store inside epi_store_sb (eliminates 70+ k_bf16_to_f32_vec4 launches/window + preserves FP32!)
        dispatch_rows(0, T, reinterpret_cast<uint16_t*>(Y_f32), -1);
    } else {
        dispatch_rows(0, T, bf_out, 0);
        k_bf16_to_f32_vec4<<<blocks, 256, 0, cs>>>(
            reinterpret_cast<const uint2*>(bf_out), reinterpret_cast<float4*>(Y_f32), n4);
    }
}


double fitq_probe_sm86_bf16_tflops() {
    constexpr int M = 2048, N = 2048, K = 2048;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    cublasHandle_t cb = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    double tflops = 0.0;
    if (cudaMalloc(&dA, size_t(M) * K * 2) == cudaSuccess &&
        cudaMalloc(&dB, size_t(K) * N * 2) == cudaSuccess &&
        cudaMalloc(&dC, size_t(M) * N * 4) == cudaSuccess &&
        cublasCreate(&cb) == CUBLAS_STATUS_SUCCESS &&
        cudaEventCreate(&e0) == cudaSuccess &&
        cudaEventCreate(&e1) == cudaSuccess) {
        cudaMemset(dA, 0, size_t(M) * K * 2);
        cudaMemset(dB, 0, size_t(K) * N * 2);
        const float alpha = 1.0f, beta = 0.0f;
        // 8 warmup iters to boost out of P8 idle clocks (~1.2 ms) + 4 timed iterations
        for (int w = 0; w < 8; ++w) {
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                         dA, CUDA_R_16BF, K, dB, CUDA_R_16BF, K, &beta,
                         dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        cudaEventRecord(e0);
        constexpr int kIters = 4;
        for (int i = 0; i < kIters; ++i) {
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                         dA, CUDA_R_16BF, K, dB, CUDA_R_16BF, K, &beta,
                         dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        cudaEventRecord(e1);
        if (cudaEventSynchronize(e1) == cudaSuccess) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms > 0.01f) {
                const double flops = 2.0 * double(M) * double(N) * double(K) * double(kIters);
                tflops = flops / (double(ms) * 1e9);
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (cb) cublasDestroy(cb);
    if (dA) cudaFree(dA);
    if (dB) cudaFree(dB);
    if (dC) cudaFree(dC);
    (void) cudaGetLastError();
    return tflops;
}

}  // namespace strata::kernels
