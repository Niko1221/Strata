// ncx_oldtc.cuh - prefill on tensor cores for Volta (sm_70) and Turing (sm_75), where TF32 and BF16 tensor cores do not exist (sp-pp-old lane).
// Included by ncx_kernels.cu (NVIDIA only).
//
// Trunk (M > 8 rows): the S8_K weights used to be dequantised to BF16 and handed to nc_bf16_linear, which on sm_70/75 without a scratch pointer fell back
// to a loop of 4-row GEMVs (one pass over the whole weight matrix per 4 tokens). Here the weights are dequantised to FP16 (the inverse FWHT128 is applied
// to the weights exactly as before), the activation is converted bf16 -> fp16, and cuBLAS runs an FP16 tensor-core GEMM with FP32 accumulation
// (ncx_main.cu qlin / qlin_f32). Weights keep 11 significant bits (q * scale rounded once), activations 11 bits (bf16 values are exact in FP16 unless
// their magnitude leaves [6e-5, 65504]; values above the range saturate).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <cuda_fp16.h>

// q8 -> FP16 [N,K] (with the inverse FWHT128 over the columns), block per row (same arithmetic as k_dequant_q8, rounded to FP16 instead of BF16)
__device__ __forceinline__ __half dequant_q8_clamp_h(float v) {
    return __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}

// Warp-per-row q8 -> FP16 with packed 4-byte loads and register FWHT128 (no shared-memory barriers).
__global__ void __launch_bounds__(256) k_dequant_q8_h(const int8_t* __restrict__ q, const float* __restrict__ sc, int N, int K, int fwht, __half* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const int8_t* qr = q + (size_t)row * K;
    __half* orow = out + (size_t)row * K;
    #pragma unroll 2
    for (int cb = 0; cb < K; cb += 128) {
        const int packed = *reinterpret_cast<const int*>(qr + cb + lane * 4);
        const float s = sc[((size_t)row * K + cb) >> 6] * 1.0f;
        const float s2 = sc[(((size_t)row * K + cb) >> 6) + 1];
        const float sx = (lane < 16) ? s : s2;
        float v0 = (float)(int8_t)(packed & 0xff) * sx;
        float v1 = (float)(int8_t)((packed >> 8) & 0xff) * sx;
        float v2 = (float)(int8_t)((packed >> 16) & 0xff) * sx;
        float v3 = (float)(int8_t)((packed >> 24) & 0xff) * sx;
        if (fwht) {
            float v[4] = {v0, v1, v2, v3};
            warp_fwht128(v, lane);
            v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
        }
        __half2 h01 = __floats2half2_rn(fminf(fmaxf(v0, -65504.f), 65504.f), fminf(fmaxf(v1, -65504.f), 65504.f));
        __half2 h23 = __floats2half2_rn(fminf(fmaxf(v2, -65504.f), 65504.f), fminf(fmaxf(v3, -65504.f), 65504.f));
        uint2 packed_out;
        packed_out.x = *reinterpret_cast<unsigned*>(&h01);
        packed_out.y = *reinterpret_cast<unsigned*>(&h23);
        *reinterpret_cast<uint2*>(orow + cb + lane * 4) = packed_out;
    }
}
void launch_dequant_q8_h(const int8_t* q, const float* sc, int N, int K, bool fwht, __half* out, cudaStream_t st) {
    if ((K & 127) || (N <= 0)) return;
    k_dequant_q8_h<<<(N + 7) / 8, 256, 0, st>>>(q, sc, N, K, fwht ? 1 : 0, out);
}

__global__ void k_bf16_to_h(const __nv_bfloat16* __restrict__ x, __half* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(fminf(fmaxf(__bfloat162float(x[i]), -65504.f), 65504.f));
}
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st) {
    if (n) k_bf16_to_h<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, out, n);
}

// c[M][nn] (float, the GEMM tile of the output columns n0 .. n0+nn) -> y[M][N]
__device__ __forceinline__ uint32_t oldtc_bf16x2_bits(float a, float b) {
    __nv_bfloat162 v;
    v.x = __float2bfloat16_rn(a);
    v.y = __float2bfloat16_rn(b);
    return *reinterpret_cast<uint32_t*>(&v);
}
template <typename OutT>
__global__ void k_slice_out(const float* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * nn) return;
    const int m = (int)(i / nn), j = (int)(i % nn);
    y[(size_t)m * N + n0 + j] = cvt_out<OutT>(c[i]);
}
__global__ void k_slice_out_bf16_contig_v8(const float* __restrict__ c, int nn,
                                           __nv_bfloat16* __restrict__ y, int N, int col_base) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= nn) return;
    const float* src = c + (size_t)row * nn + col;
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    uint4 o;
    o.x = oldtc_bf16x2_bits(a.x, a.y);
    o.y = oldtc_bf16x2_bits(a.z, a.w);
    o.z = oldtc_bf16x2_bits(b.x, b.y);
    o.w = oldtc_bf16x2_bits(b.z, b.w);
    *reinterpret_cast<uint4*>(y + (size_t)row * N + col_base + col) = o;
}
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st) {
    if (M > 0 && M <= 65535 && (nn & 7) == 0 && (N & 7) == 0 && (n0 & 7) == 0 &&
        (((uintptr_t)c | (uintptr_t)y) & 15u) == 0u) {
        const dim3 grid((unsigned)(((nn >> 3) + 255) / 256), (unsigned)M);
        k_slice_out_bf16_contig_v8<<<grid, 256, 0, st>>>(c, nn, y, N, n0);
        return;
    }
    const size_t n = (size_t)M * nn;
    k_slice_out<__nv_bfloat16><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st) {
    const size_t n = (size_t)M * nn;
    k_slice_out<float><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
// Vectorized 8-element rows: 2D grid removes the per-element 64-bit div/mod that dominated slices.
__global__ void k_slice_out_bf16_strided_v8(const float* __restrict__ c, int nn,
                                            __nv_bfloat16* __restrict__ y, int dst_stride, int col_base) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= nn) return;
    const float* src = c + (size_t)row * nn + col;
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    uint4 o;
    o.x = oldtc_bf16x2_bits(a.x, a.y);
    o.y = oldtc_bf16x2_bits(a.z, a.w);
    o.z = oldtc_bf16x2_bits(b.x, b.y);
    o.w = oldtc_bf16x2_bits(b.z, b.w);
    *reinterpret_cast<uint4*>(y + (size_t)row * dst_stride + col_base + col) = o;
}
// c[M][nn] (float tile for columns n0..n0+nn-1) -> y[M][dst_stride] at column col_off
__global__ void k_slice_out_bf16_strided(const float* __restrict__ c, int M, int nn, int N, int n0,
                                         __nv_bfloat16* __restrict__ y, int dst_stride, int col_off) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * nn) return;
    const int m = (int)(i / nn), j = (int)(i % nn);
    y[(size_t)m * dst_stride + col_off + n0 + j] = __float2bfloat16_rn(c[i]);
}
void launch_slice_out_bf16_strided(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y,
                                   int dst_stride, int col_off, cudaStream_t st) {
    const int col_base = col_off + n0;
    if (M > 0 && M <= 65535 && (nn & 7) == 0 && (dst_stride & 7) == 0 && (col_base & 7) == 0 &&
        (((uintptr_t)c | (uintptr_t)y) & 15u) == 0u) {
        const dim3 grid((unsigned)(((nn >> 3) + 255) / 256), (unsigned)M);
        k_slice_out_bf16_strided_v8<<<grid, 256, 0, st>>>(c, nn, y, dst_stride, col_base);
        return;
    }
    const size_t n = (size_t)M * nn;
    k_slice_out_bf16_strided<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y, dst_stride, col_off);
}
__global__ void k_copy_bf16_strided_v8(const __nv_bfloat16* __restrict__ src, int nn,
                                       __nv_bfloat16* __restrict__ dst, int dst_stride, int col_base) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= nn) return;
    const uint4 v = *reinterpret_cast<const uint4*>(src + (size_t)row * nn + col);
    *reinterpret_cast<uint4*>(dst + (size_t)row * dst_stride + col_base + col) = v;
}
__global__ void k_copy_bf16_strided(const __nv_bfloat16* __restrict__ src, int M, int nn,
                                    __nv_bfloat16* __restrict__ dst, int dst_stride, int col_off) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * nn) return;
    const int m = (int)(i / nn), j = (int)(i % nn);
    dst[(size_t)m * dst_stride + col_off + j] = src[i];
}
void launch_copy_bf16_strided(const __nv_bfloat16* src, int M, int nn, __nv_bfloat16* dst,
                              int dst_stride, int col_off, cudaStream_t st) {
    if (M > 0 && M <= 65535 && (nn & 7) == 0 && (dst_stride & 7) == 0 && (col_off & 7) == 0 &&
        (((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u) {
        const dim3 grid((unsigned)(((nn >> 3) + 255) / 256), (unsigned)M);
        k_copy_bf16_strided_v8<<<grid, 256, 0, st>>>(src, nn, dst, dst_stride, col_off);
        return;
    }
    const size_t n = (size_t)M * nn;
    k_copy_bf16_strided<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, M, nn, dst, dst_stride, col_off);
}
