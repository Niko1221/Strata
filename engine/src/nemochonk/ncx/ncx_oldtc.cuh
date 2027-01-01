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
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

// q8 -> FP16 [N,K] (with the inverse FWHT128 over the columns), block per row (same arithmetic as k_dequant_q8, rounded to FP16 instead of BF16)
__global__ void k_dequant_q8_h(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, __half* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < K; cb += 128) {
        const size_t idx = (size_t)row * K + cb + tid;
        float v = (float)q[idx] * sc[idx >> 6];
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[idx] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
        __syncthreads();
    }
}
template <int CPW>
__global__ void __launch_bounds__(256) k_dequant_q8_hv(const int8_t* __restrict__ q, const float* __restrict__ sc, size_t nch, int fwht, __half* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const size_t c0 = (((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5) * CPW;
    char4 qv[CPW];
    float s[CPW];
    #pragma unroll
    for (int c = 0; c < CPW; ++c) {
        if (c0 + c < nch) {
            const size_t base = (c0 + c) * 128 + lane * 4;
            qv[c] = __ldg(reinterpret_cast<const char4*>(q + base));
            s[c] = __ldg(sc + (base >> 6));
        }
    }
    #pragma unroll
    for (int c = 0; c < CPW; ++c) {
        if (c0 + c >= nch) break;
        float v[4] = {__fmul_rn((float)qv[c].x, s[c]), __fmul_rn((float)qv[c].y, s[c]), __fmul_rn((float)qv[c].z, s[c]), __fmul_rn((float)qv[c].w, s[c])};
        if (fwht) warp_fwht128(v, lane);
        __half h[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __float2half_rn(fminf(fmaxf(v[i], -65504.f), 65504.f));
        *reinterpret_cast<uint2*>(out + (c0 + c) * 128 + lane * 4) = *reinterpret_cast<const uint2*>(h);
    }
}
void launch_dequant_q8_h(const int8_t* q, const float* sc, int N, int K, bool fwht, __half* out, cudaStream_t st) {
    if ((K & 127) || (reinterpret_cast<uintptr_t>(q) & 3) || (reinterpret_cast<uintptr_t>(out) & 7)) {
        k_dequant_q8_h<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, out);
        return;
    }
    const size_t nch = (size_t)N * K / 128, warps = (nch + 3) / 4;
    k_dequant_q8_hv<4><<<(unsigned)((warps + 7) / 8), 256, 0, st>>>(q, sc, nch, fwht ? 1 : 0, out);
}

// scalar fallback (any alignment / tail)
__global__ void k_bf16_to_h(const __nv_bfloat16* __restrict__ x, __half* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(fminf(fmaxf(__bfloat162float(x[i]), -65504.f), 65504.f));
}

// sp-oldtc-glue: 8 elements per thread (16-byte loads/stores); identical arithmetic to k_bf16_to_h
__global__ void k_bf16_to_h_vec(const __nv_bfloat16* __restrict__ x, __half* __restrict__ out, size_t n) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i + 8u <= n) {
        const uint4 xb = *reinterpret_cast<const uint4*>(x + i);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xb);
        __half2 h[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xp[k]);
            f.x = fminf(fmaxf(f.x, -65504.f), 65504.f);
            f.y = fminf(fmaxf(f.y, -65504.f), 65504.f);
            h[k] = __float22half2_rn(f);
        }
        *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<const uint4*>(h);
    } else {
        for (size_t j = i; j < n; ++j) out[j] = __float2half_rn(fminf(fmaxf(__bfloat162float(x[j]), -65504.f), 65504.f));
    }
}
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st) {
    if (!n) return;
    if ((((uintptr_t)x | (uintptr_t)out) & 15u) == 0u && n >= 8u) {
        const size_t per = (size_t)256 * 8u;
        k_bf16_to_h_vec<<<(unsigned)((n + per - 1) / per), 256, 0, st>>>(x, out, n);
        return;
    }
    k_bf16_to_h<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, out, n);
}

// c[M][nn] (float, the GEMM tile of the output columns n0 .. n0+nn) -> y[M][N]
// scalar fallback
template <typename OutT>
__global__ void k_slice_out(const float* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * nn) return;
    const int m = (int)(i / nn), j = (int)(i % nn);
    y[(size_t)m * N + n0 + j] = cvt_out<OutT>(c[i]);
}

// sp-oldtc-glue: 8 columns per thread, no per-element div/mod, 16-byte stores when aligned
template <typename OutT>
__global__ void k_slice_out_vec(const float* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const int m = blockIdx.y;
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (j >= nn) return;
    const float* src = c + (size_t)m * nn + j;
    OutT* dst = y + (size_t)m * N + n0 + j;
    if (j + 8 <= nn) {
        const float4 a = *reinterpret_cast<const float4*>(src);
        const float4 b = *reinterpret_cast<const float4*>(src + 4);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        alignas(16) OutT o[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = cvt_out<OutT>(v[k]);
        if constexpr (sizeof(OutT) == 4) {
            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&o[0]);
            *reinterpret_cast<float4*>(dst + 4) = *reinterpret_cast<const float4*>(&o[4]);
        } else {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&o[0]);
        }
    } else {
        for (int k = 0; k < nn - j; ++k) dst[k] = cvt_out<OutT>(src[k]);
    }
}
template <typename OutT>
static void launch_slice_out_impl(const float* c, int M, int nn, int N, int n0, OutT* y, cudaStream_t st) {
    const bool vec = (((uintptr_t)c | (uintptr_t)y) & 15u) == 0u && (nn & 7) == 0 && (N & 7) == 0 && (n0 & 7) == 0 && nn >= 8;
    if (vec) {
        const int bx = ((nn >> 3) + 127) / 128;
        dim3 grid((unsigned)bx, (unsigned)M);
        k_slice_out_vec<OutT><<<grid, 128, 0, st>>>(c, M, nn, N, n0, y);
        return;
    }
    const size_t n = (size_t)M * nn;
    k_slice_out<OutT><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st) {
    launch_slice_out_impl<__nv_bfloat16>(c, M, nn, N, n0, y, st);
}
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st) {
    launch_slice_out_impl<float>(c, M, nn, N, n0, y, st);
}
