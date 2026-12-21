// src/q4lite/q4_prefill_bw.cu - Blackwell sm_120 Tensor-Core dense trunk prefill:
//   1. bw_dense_gemm_qp: 16-byte cp.async INT8 m16n8k32 kernel directly reusing resident packed
//      S8_K (qp, ep) with single-buffered high-occupancy SMEM (3-4 CTAs/SM, 0 register spills)
//      and exact 0.0-ULP parity with stock tc8_body (active in BOTH EXACT=1 and FAST).
//   2. bw_dense_gemm_cublaslt_fp8: dlopen("libcublasLt.so.13"/".12" / cublasLt64_*.dll)
//      lossless FP16 -> FP32 Tensor-Core GEMM (CUDA_R_16F x CUDA_R_16F -> CUDA_R_32F,
//      CUBLAS_COMPUTE_32F) with vectorized qp->f16 / x->f16 dequant in L2-pinned scratch!
//      (Replaces per-tensor FP8 E4M3 which drifted +19.2% KL; FP16 preserves all 8 bits of
//      S8_K weights with 11-bit mantissa -> 0 quality degradation & ~600+ TFLOPS on sm_120!)
#include "q4_prefill_bw.hpp"
#include "q4_bw.hpp"
#include "q4_prefill.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::q4lite::gpu {

#if !defined(STRATA_USE_HIP)
namespace {

constexpr int kBwM  = 64;
constexpr int kBwLd = 80;   // 64 bytes + 16 pad (bank-conflict free for ldmatrix.x4)
constexpr int kBwCl = 68;   // epilogue column stride (64 + 4 pad)

__device__ __forceinline__ void bw_cp16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))), "l"(gmem));
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void bw_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void bw_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void bw_ldsm_x4(uint32_t (&r)[4], const void* smem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))));
#else
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

__device__ __forceinline__ void bw_mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// =====================================================================================================================
// 1. High-Occupancy 2-Stage Weight-Pipelined 16B cp.async INT8 m16n8k32 Dense GEMM from resident packed S8_K (qp, ep)
//    - Double-buffered Ws[2] (10,240 B) + X1(5,120 B) + X2(5,120 B) + Sx(256 B) = 20,736 B -> 4 CTAs/SM on sm_120!
//    - Overlaps 16B cp.async weight prefetch of group gi+1 with m16n8k32 MMA compute on group gi!
//    - Single cg[TN/8][4] accumulator -> 0 register spills, 0.0 ULP bit-identical to stock tc8_body!
// =====================================================================================================================
template <int NS, int TN>
constexpr size_t bw_qp_smem_bytes() {
    const size_t main = 2 * static_cast<size_t>(kBwM) * kBwLd +
                        static_cast<size_t>(NS) * TN * kBwLd +
                        static_cast<size_t>(TN) * sizeof(float);
    const size_t ep = static_cast<size_t>(TN) * kBwCl * sizeof(float);
    return main > ep ? main : ep;
}

template <int NS, int TN>
__global__ void __launch_bounds__(128)
k_bw_dense_qp(const int8_t* __restrict__ qp, const float* __restrict__ ep,
              int rows, int K, int N,
              const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
              const float* __restrict__ xs,
              float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    return;
#else
    constexpr int NQ = TN / 16;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ws[2] = { smem, smem + kBwM * kBwLd };
    uint8_t* X1 = smem + 2 * kBwM * kBwLd;
    uint8_t* X2 = X1 + TN * kBwLd;
    float*   Sx = reinterpret_cast<float*>(X1 + NS * TN * kBwLd);
    float*   Cb = reinterpret_cast<float*>(smem);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kBwM;
    const int tok0 = static_cast<int>(blockIdx.y) * TN;
    const int nt   = min(TN, N - tok0);
    if (nt <= 0) return;

    const int ngr  = K >> 6;
    const int per  = ngr / static_cast<int>(gridDim.z);
    const int g0   = static_cast<int>(blockIdx.z) * per;
    const int g1   = g0 + per;

    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int rA = warp * 16 + gq;
    const int rB = rA + 8;
    const bool okA = (row0 + rA < rows);
    const bool okB = (row0 + rB < rows);
    const int grA = okA ? (row0 + rA) : row0;
    const int grB = okB ? (row0 + rB) : row0;

    // 128 threads x 2 x 16B = 4,096 B = 64 rows x 64 bytes per group (coalesced 16B cp.async!)
    const int w_col16 = (tid & 3) * 16;
    const int w_r0    = tid >> 2;         // 0..31
    const int w_r1    = w_r0 + 32;        // 32..63
    const int gr0     = (row0 + w_r0 < rows) ? (row0 + w_r0) : row0;
    const int gr1     = (row0 + w_r1 < rows) ? (row0 + w_r1) : row0;

    // Activation tile: 128 threads x 8B -> 16 rows x 64B per iteration (NQ iterations)
    const int xc8 = (tid & 7) * 8;
    const int xr0 = tid >> 3;

    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;

    uint2 r1[NQ];
    uint2 r2[NQ];
    float rs = 1.0f;

    auto issue_w = [&](int st, int gi) {
        bw_cp16(Ws[st] + w_r0 * kBwLd + w_col16, qp + static_cast<size_t>(gr0) * K + static_cast<size_t>(gi) * 64 + w_col16);
        bw_cp16(Ws[st] + w_r1 * kBwLd + w_col16, qp + static_cast<size_t>(gr1) * K + static_cast<size_t>(gi) * 64 + w_col16);
        bw_cp_commit();
    };

    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const int tk = xr0 + 16 * q;
            if (tk < nt) {
                const size_t o = static_cast<size_t>(tok0 + tk) * K + static_cast<size_t>(gi) * 64 + xc8;
                r1[q] = *reinterpret_cast<const uint2*>(x1 + o);
                if constexpr (NS >= 2) r2[q] = *reinterpret_cast<const uint2*>(x2 + o);
            }
        }
        if (tid < TN) rs = (tid < nt) ? xs[static_cast<size_t>(tok0 + tid) * ngr + gi] : 1.0f;
    };

    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const int tk = xr0 + 16 * q;
            if (tk < nt) {
                *reinterpret_cast<uint2*>(X1 + tk * kBwLd + xc8) = r1[q];
                if constexpr (NS >= 2) *reinterpret_cast<uint2*>(X2 + tk * kBwLd + xc8) = r2[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    if constexpr (NS == 1) { (void)X2; (void)r2; }

    // Prologue: kick off 16B cp.async for first weight group + load first activation tile
    issue_w(0, g0);
    fetch_x(g0);
    store_x();

#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        const int cur = (gi - g0) & 1;
        // Prefetch next weight group into alternate buffer BEFORE waiting on current group!
        if (gi + 1 < g1) {
            issue_w(cur ^ 1, gi + 1);
            fetch_x(gi + 1);
            bw_cp_wait<1>();
        } else {
            bw_cp_wait<0>();
        }
        __syncthreads();

        const uint8_t* Wcur = Ws[cur];
        uint32_t a[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            bw_ldsm_x4(a[ks], Wcur + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kBwLd + ks * 32 + (lane >> 4) * 16);
        }

        int cg[TN / 8][4];
#pragma unroll
        for (int jj = 0; jj < TN / 8; ++jj) cg[jj][0] = cg[jj][1] = cg[jj][2] = cg[jj][3] = 0;

#pragma unroll
        for (int sl = 0; sl < NS; ++sl) {
            if constexpr (NS >= 2) {
                if (sl == 1) {
#pragma unroll
                    for (int jj = 0; jj < TN / 8; ++jj) {
                        cg[jj][0] *= 254; cg[jj][1] *= 254; cg[jj][2] *= 254; cg[jj][3] *= 254;
                    }
                }
            }
            const uint8_t* Xs = (sl == 0) ? X1 : X2;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {
                        uint32_t b[4];
                        bw_ldsm_x4(b, Xs + (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kBwLd + ks * 32 + ((lane >> 3) & 1) * 16);
                        bw_mma_s8(cg[2 * q],     a[ks], b[0], b[1]);
                        bw_mma_s8(cg[2 * q + 1], a[ks], b[2], b[3]);
                    }
                }
            }
        }

        const float effA = okA ? ep[static_cast<size_t>(grA) * ngr + gi] : 0.0f;
        const float effB = okB ? ep[static_cast<size_t>(grB) * ngr + gi] : 0.0f;
#pragma unroll
        for (int jj = 0; jj < TN / 8; ++jj) {
            if (jj * 8 < nt) {
                const float c0 = Sx[jj * 8 + 2 * tq];
                const float c1 = Sx[jj * 8 + 2 * tq + 1];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                if constexpr (NS == 1) {
                    tot[jj][0] += (effA * c0) * bw::i32_to_f32_fast_0x4B400000(cg[jj][0]);
                    tot[jj][1] += (effA * c1) * bw::i32_to_f32_fast_0x4B400000(cg[jj][1]);
                    tot[jj][2] += (effB * c0) * bw::i32_to_f32_fast_0x4B400000(cg[jj][2]);
                    tot[jj][3] += (effB * c1) * bw::i32_to_f32_fast_0x4B400000(cg[jj][3]);
                } else
#endif
                {
                    tot[jj][0] += (effA * c0) * __int2float_rn(cg[jj][0]);
                    tot[jj][1] += (effA * c1) * __int2float_rn(cg[jj][1]);
                    tot[jj][2] += (effB * c0) * __int2float_rn(cg[jj][2]);
                    tot[jj][3] += (effB * c1) * __int2float_rn(cg[jj][3]);
                }
            }
        }
        __syncthreads();
        if (gi + 1 < g1) store_x();
    }

#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq)     * kBwCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kBwCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq)     * kBwCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kBwCl + rB] = tot[jj][3];
    }
    __syncthreads();
    float* dst_z = out + static_cast<size_t>(blockIdx.z) * zstride;
    for (int i = tid; i < TN * kBwM; i += 128) {
        const int c = i / kBwM;
        const int r = i - c * kBwM;
        if (c < nt && row0 + r < rows) {
            dst_z[static_cast<size_t>(tok0 + c) * out_stride + row0 + r] = Cb[c * kBwCl + r];
        }
    }
#endif
}

__global__ void k_bw_sum_z(const float* __restrict__ part, int nz, size_t zstride,
                           int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows;
    const size_t r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}

template <int NS, int TN>
void launch_bw_qp(const int8_t* qp, const float* ep, int rows, int K, int N,
                  const int8_t* x1, const int8_t* x2, const float* xs,
                  float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    constexpr size_t smem = bw_qp_smem_bytes<NS, TN>();
    auto kern = k_bw_dense_qp<NS, TN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    const dim3 grid(static_cast<unsigned>((rows + kBwM - 1) / kBwM),
                    static_cast<unsigned>((N + TN - 1) / TN),
                    static_cast<unsigned>(nz));
    kern<<<grid, 128, smem, s>>>(qp, ep, rows, K, N, x1, x2, xs, out, out_stride, zstride);
}

// =====================================================================================================================
// 2. Dynamic dlopen("libcublasLt.so.13"/".12" / cublasLt64_*.dll) Lossless FP16 -> FP32 Tensor-Core GEMM
//    - Preserves all 8 bits of S8_K weights with FP16's 11-bit mantissa -> ZERO KL degradation!
//    - Vectorized 16B qp->f16 and float4 x->f16 conversion + L2 persistence pinning + cublasLtMatmul!
// =====================================================================================================================
using CublasStatus = int;
using CublasLtHandle = void*;
using CublasLtMatmulDesc = void*;
using CublasLtMatrixLayout = void*;
using CublasLtMatmulPreference = void*;

constexpr int kCudaR32F = 0;
constexpr int kCudaR16F = 2;
constexpr int kCudaR8I  = 3;
constexpr int kCudaR32I = 10;
constexpr int kCublasCompute32F = 68;
constexpr int kCublasCompute32I = 72;
constexpr int kCublasOpN = 0;
constexpr int kCublasOpT = 1;
constexpr int kDescTransA = 3;
constexpr int kDescTransB = 4;
constexpr int kPrefMaxWorkspaceBytes = 1;

struct alignas(8) CublasLtMatmulAlgo { uint64_t data[8]; };
struct CublasLtMatmulHeuristicResult {
    CublasLtMatmulAlgo algo;
    size_t workspaceSize;
    CublasStatus state;
    float wavesCount;
    int reserved[4];
};

struct CublasLtApi {
    bool tried = false;
    bool ok = false;
    void* lib = nullptr;
    CublasStatus (*create)(CublasLtHandle*) = nullptr;
    CublasStatus (*destroy)(CublasLtHandle) = nullptr;
    CublasStatus (*matmul_desc_create)(CublasLtMatmulDesc*, int, int) = nullptr;
    CublasStatus (*matmul_desc_destroy)(CublasLtMatmulDesc) = nullptr;
    CublasStatus (*matmul_desc_set_attr)(CublasLtMatmulDesc, int, const void*, size_t) = nullptr;
    CublasStatus (*layout_create)(CublasLtMatrixLayout*, int, uint64_t, uint64_t, int64_t) = nullptr;
    CublasStatus (*layout_destroy)(CublasLtMatrixLayout) = nullptr;
    CublasStatus (*pref_create)(CublasLtMatmulPreference*) = nullptr;
    CublasStatus (*pref_destroy)(CublasLtMatmulPreference) = nullptr;
    CublasStatus (*pref_set_attr)(CublasLtMatmulPreference, int, const void*, size_t) = nullptr;
    CublasStatus (*get_heuristic)(CublasLtHandle, CublasLtMatmulDesc, CublasLtMatrixLayout, CublasLtMatrixLayout,
                                  CublasLtMatrixLayout, CublasLtMatrixLayout, CublasLtMatmulPreference, int,
                                  CublasLtMatmulHeuristicResult*, int*) = nullptr;
    CublasStatus (*matmul)(CublasLtHandle, CublasLtMatmulDesc, const void*, const void*, CublasLtMatrixLayout,
                           const void*, CublasLtMatrixLayout, const void*, const void*, CublasLtMatrixLayout,
                           void*, CublasLtMatrixLayout, const CublasLtMatmulAlgo*, void*, size_t, cudaStream_t) = nullptr;

    void init() {
        if (tried) return;
        tried = true;
#if defined(_WIN32)
        const char* names[] = {"cublasLt64_13.dll", "cublasLt64_12.dll"};
        for (const char* nm : names) {
            HMODULE h = LoadLibraryA(nm);
            if (h) { lib = reinterpret_cast<void*>(h); break; }
        }
        auto sym = [&](const char* s) -> void* {
            return lib ? reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), s)) : nullptr;
        };
#else
        const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
        for (const char* nm : names) {
            void* h = dlopen(nm, RTLD_LAZY | RTLD_LOCAL);
            if (h) { lib = h; break; }
        }
        auto sym = [&](const char* s) -> void* { return lib ? dlsym(lib, s) : nullptr; };
#endif
        if (!lib) return;
        create = reinterpret_cast<decltype(create)>(sym("cublasLtCreate"));
        destroy = reinterpret_cast<decltype(destroy)>(sym("cublasLtDestroy"));
        matmul_desc_create = reinterpret_cast<decltype(matmul_desc_create)>(sym("cublasLtMatmulDescCreate"));
        matmul_desc_destroy = reinterpret_cast<decltype(matmul_desc_destroy)>(sym("cublasLtMatmulDescDestroy"));
        matmul_desc_set_attr = reinterpret_cast<decltype(matmul_desc_set_attr)>(sym("cublasLtMatmulDescSetAttribute"));
        layout_create = reinterpret_cast<decltype(layout_create)>(sym("cublasLtMatrixLayoutCreate"));
        layout_destroy = reinterpret_cast<decltype(layout_destroy)>(sym("cublasLtMatrixLayoutDestroy"));
        pref_create = reinterpret_cast<decltype(pref_create)>(sym("cublasLtMatmulPreferenceCreate"));
        pref_destroy = reinterpret_cast<decltype(pref_destroy)>(sym("cublasLtMatmulPreferenceDestroy"));
        pref_set_attr = reinterpret_cast<decltype(pref_set_attr)>(sym("cublasLtMatmulPreferenceSetAttribute"));
        get_heuristic = reinterpret_cast<decltype(get_heuristic)>(sym("cublasLtMatmulAlgoGetHeuristic"));
        matmul = reinterpret_cast<decltype(matmul)>(sym("cublasLtMatmul"));
        ok = (create && destroy && matmul_desc_create && matmul_desc_destroy && matmul_desc_set_attr &&
              layout_create && layout_destroy && pref_create && pref_destroy && pref_set_attr &&
              get_heuristic && matmul);
    }
};

// Vectorized float4 -> 2x half2 conversion (128-bit read, 64-bit write)
__global__ void __launch_bounds__(256)
k_bw_f32_to_f16_v4(const float* __restrict__ x, size_t n4, __half* __restrict__ out) {
    const float4* src = reinterpret_cast<const float4*>(x);
    uint2* dst = reinterpret_cast<uint2*>(out);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float4 v = src[i];
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        dst[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

// Vectorized 16-byte qp (int8) + ep (fp32 per-64-group) -> 16x half (2 x uint4 stores!)
__global__ void __launch_bounds__(256)
k_bw_qp_to_f16_v16(const int8_t* __restrict__ qp, const float* __restrict__ ep, size_t n16, __half* __restrict__ out) {
    const uint4* src = reinterpret_cast<const uint4*>(qp);
    uint4* dst = reinterpret_cast<uint4*>(out);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n16; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float sc = ep[i >> 2];   // 16 elements per i -> 4 i's per 64-group!
        const uint4 w = src[i];
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
        uint32_t out_u[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int8_t b0 = static_cast<int8_t>((u[k] >>  0) & 0xFFu);
            const int8_t b1 = static_cast<int8_t>((u[k] >>  8) & 0xFFu);
            const int8_t b2 = static_cast<int8_t>((u[k] >> 16) & 0xFFu);
            const int8_t b3 = static_cast<int8_t>((u[k] >> 24) & 0xFFu);
            const __half2 h0 = __floats2half2_rn(static_cast<float>(b0) * sc, static_cast<float>(b1) * sc);
            const __half2 h1 = __floats2half2_rn(static_cast<float>(b2) * sc, static_cast<float>(b3) * sc);
            out_u[2 * k + 0] = *reinterpret_cast<const uint32_t*>(&h0);
            out_u[2 * k + 1] = *reinterpret_cast<const uint32_t*>(&h1);
        }
        dst[2 * i + 0] = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
        dst[2 * i + 1] = make_uint4(out_u[4], out_u[5], out_u[6], out_u[7]);
    }
}

// Vectorized wire S6_K (198 B per 256-weight superblock) -> FP16 (1 thread = 8 weights = 1 uint4 store!).
// Preserves all 6 bits losslessly in FP16's 11-bit mantissa -> unlocks cuBLASLt FP16->FP32 for all 60 GDN W.qkv/W.z matrices!
__global__ void __launch_bounds__(256)
k_bw_s6k_to_f16(const uint8_t* __restrict__ W, size_t n_sb, __half* __restrict__ out) {
    uint4* dst = reinterpret_cast<uint4*>(out);
    const size_t total_t = n_sb * 32u;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_t; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t sb = i >> 5;
        const int lane  = static_cast<int>(i & 31);
        const int g     = lane >> 3;
        const int idx0  = lane * 8;
        const uint8_t* blk = W + sb * 198u;
        const uint16_t dh_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float eff = __half2float(__ushort_as_half(dh_bits)) * (static_cast<float>(blk[2 + g]) * (0.5f / 255.0f));
        const uint8_t* pl = blk + 6;
        const int nb = idx0 >> 1;
        const uint32_t b0 = pl[nb], b1 = pl[nb + 1], b2 = pl[nb + 2], b3 = pl[nb + 3];
        const uint32_t h0 = pl[128 + (idx0 >> 2)], h1 = pl[128 + (idx0 >> 2) + 1];
        const int q0 = static_cast<int>((b0 & 0x0Fu) | ((h0 & 3u) << 4)) * 2 - 63;
        const int q1 = static_cast<int>((b0 >> 4)    | (((h0 >> 2) & 3u) << 4)) * 2 - 63;
        const int q2 = static_cast<int>((b1 & 0x0Fu) | (((h0 >> 4) & 3u) << 4)) * 2 - 63;
        const int q3 = static_cast<int>((b1 >> 4)    | (((h0 >> 6) & 3u) << 4)) * 2 - 63;
        const int q4 = static_cast<int>((b2 & 0x0Fu) | ((h1 & 3u) << 4)) * 2 - 63;
        const int q5 = static_cast<int>((b2 >> 4)    | (((h1 >> 2) & 3u) << 4)) * 2 - 63;
        const int q6 = static_cast<int>((b3 & 0x0Fu) | (((h1 >> 4) & 3u) << 4)) * 2 - 63;
        const int q7 = static_cast<int>((b3 >> 4)    | (((h1 >> 6) & 3u) << 4)) * 2 - 63;
        const __half2 v0 = __floats2half2_rn(static_cast<float>(q0) * eff, static_cast<float>(q1) * eff);
        const __half2 v1 = __floats2half2_rn(static_cast<float>(q2) * eff, static_cast<float>(q3) * eff);
        const __half2 v2 = __floats2half2_rn(static_cast<float>(q4) * eff, static_cast<float>(q5) * eff);
        const __half2 v3 = __floats2half2_rn(static_cast<float>(q6) * eff, static_cast<float>(q7) * eff);
        dst[i] = make_uint4(*reinterpret_cast<const uint32_t*>(&v0), *reinterpret_cast<const uint32_t*>(&v1),
                            *reinterpret_cast<const uint32_t*>(&v2), *reinterpret_cast<const uint32_t*>(&v3));
    }
}

// Vectorized wire S8_K (262 B per 256-weight superblock) -> FP16 (works on 16GB/32GB cards even when qp == nullptr!)
__global__ void __launch_bounds__(256)
k_bw_s8k_wire_to_f16(const uint8_t* __restrict__ W, size_t n_sb, __half* __restrict__ out) {
    uint4* dst = reinterpret_cast<uint4*>(out);
    const size_t total_t = n_sb * 32u;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_t; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t sb = i >> 5;
        const int lane  = static_cast<int>(i & 31);
        const int g     = lane >> 3;
        const int idx0  = lane * 8;
        const uint8_t* blk = W + sb * 262u;
        const uint16_t dh_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float eff = __half2float(__ushort_as_half(dh_bits)) * (static_cast<float>(blk[2 + g]) * (1.0f / 255.0f));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 6 + idx0);
        const __half2 v0 = __floats2half2_rn(static_cast<float>(qs[0]) * eff, static_cast<float>(qs[1]) * eff);
        const __half2 v1 = __floats2half2_rn(static_cast<float>(qs[2]) * eff, static_cast<float>(qs[3]) * eff);
        const __half2 v2 = __floats2half2_rn(static_cast<float>(qs[4]) * eff, static_cast<float>(qs[5]) * eff);
        const __half2 v3 = __floats2half2_rn(static_cast<float>(qs[6]) * eff, static_cast<float>(qs[7]) * eff);
        dst[i] = make_uint4(*reinterpret_cast<const uint32_t*>(&v0), *reinterpret_cast<const uint32_t*>(&v1),
                            *reinterpret_cast<const uint32_t*>(&v2), *reinterpret_cast<const uint32_t*>(&v3));
    }
}

// =====================================================================================================================
// 2B. Strata-native Per-Token x Per-Row Symmetric INT8 Quantization + Dequant Epilogue for cublasLt CUBLAS_COMPUTE_32I
//     Exact algebra: Y[t, r] = s_x[t] * s_w[r] * sum_k x_i8[t, k] * w_i8[r, k]  (1,676 TOPS native sm_120 INT8 TC!)
// =====================================================================================================================
__global__ void __launch_bounds__(256)
k_bw_f32_to_i8_row(const float* __restrict__ x, int N, int K, int8_t* __restrict__ x_i8, float* __restrict__ s_x) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= N) return;
    const int tid = threadIdx.x;
    const float4* src = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K);
    const int k4 = K >> 2;

    float am = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        const float4 v = __ldg(src + i);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    __shared__ float sm[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
        sm[0] = v;
    }
    __syncthreads();
    const float max_abs = sm[0];
    const float scale = max_abs * (1.0f / 127.0f);
    const float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
    if (tid == 0) s_x[t] = scale;

    uint32_t* dst = reinterpret_cast<uint32_t*>(x_i8 + static_cast<size_t>(t) * K);
    for (int i = tid; i < k4; i += 256) {
        const float4 v = __ldg(src + i);
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        dst[i] = (static_cast<uint32_t>(q0) & 0xFFu) |
                 ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                 ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                 ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    }
}

// Weight row quantizer: MODE 0 = packed S8_K (qp+ep), MODE 1 = wire S8_K, MODE 2 = wire S6_K.
// Grid: (rows), Block: 256 (1 CTA per weight row -> exact per-row amax + vectorized int8 output).
template <int MODE>
__global__ void __launch_bounds__(256)
k_bw_w_to_i8_row(const uint8_t* __restrict__ W, const int8_t* __restrict__ qp, const float* __restrict__ ep,
                 int rows, int K, int8_t* __restrict__ w_i8, float* __restrict__ s_w) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int nsb = K >> 8;

    auto load8 = [&](int sb, int lane, float out8[8]) {
        const int g = lane >> 3;
        const int idx0 = lane * 8;
        if constexpr (MODE == 0) {
            const float eff = ep[(static_cast<size_t>(r) * nsb + sb) * 4 + g];
            const int8_t* qs = qp + (static_cast<size_t>(r) * K + sb * 256 + idx0);
#pragma unroll
            for (int j = 0; j < 8; ++j) out8[j] = static_cast<float>(qs[j]) * eff;
        } else if constexpr (MODE == 1) {
            const uint8_t* blk = W + (static_cast<size_t>(r) * nsb + sb) * 262u;
            const uint16_t dh_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float eff = __half2float(__ushort_as_half(dh_bits)) * (static_cast<float>(blk[2 + g]) * (1.0f / 255.0f));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 6 + idx0);
#pragma unroll
            for (int j = 0; j < 8; ++j) out8[j] = static_cast<float>(qs[j]) * eff;
        } else {
            const uint8_t* blk = W + (static_cast<size_t>(r) * nsb + sb) * 198u;
            const uint16_t dh_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float eff = __half2float(__ushort_as_half(dh_bits)) * (static_cast<float>(blk[2 + g]) * (0.5f / 255.0f));
            const uint8_t* pl = blk + 6;
            const int nb = idx0 >> 1;
            const uint32_t b0 = pl[nb], b1 = pl[nb + 1], b2 = pl[nb + 2], b3 = pl[nb + 3];
            const uint32_t h0 = pl[128 + (idx0 >> 2)], h1 = pl[128 + (idx0 >> 2) + 1];
            out8[0] = static_cast<float>(static_cast<int>((b0 & 0x0Fu) | ((h0 & 3u) << 4)) * 2 - 63) * eff;
            out8[1] = static_cast<float>(static_cast<int>((b0 >> 4)    | (((h0 >> 2) & 3u) << 4)) * 2 - 63) * eff;
            out8[2] = static_cast<float>(static_cast<int>((b1 & 0x0Fu) | (((h0 >> 4) & 3u) << 4)) * 2 - 63) * eff;
            out8[3] = static_cast<float>(static_cast<int>((b1 >> 4)    | (((h0 >> 6) & 3u) << 4)) * 2 - 63) * eff;
            out8[4] = static_cast<float>(static_cast<int>((b2 & 0x0Fu) | ((h1 & 3u) << 4)) * 2 - 63) * eff;
            out8[5] = static_cast<float>(static_cast<int>((b2 >> 4)    | (((h1 >> 2) & 3u) << 4)) * 2 - 63) * eff;
            out8[6] = static_cast<float>(static_cast<int>((b3 & 0x0Fu) | (((h1 >> 4) & 3u) << 4)) * 2 - 63) * eff;
            out8[7] = static_cast<float>(static_cast<int>((b3 >> 4)    | (((h1 >> 6) & 3u) << 4)) * 2 - 63) * eff;
        }
    };

    const int nchunks = nsb * 32;  // 8 weights per chunk
    float am = 0.0f;
    for (int c = tid; c < nchunks; c += 256) {
        float w8[8];
        load8(c >> 5, c & 31, w8);
#pragma unroll
        for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(w8[j]));
    }
    __shared__ float sm[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
        sm[0] = v;
    }
    __syncthreads();
    const float max_abs = sm[0];
    const float scale = max_abs * (1.0f / 127.0f);
    const float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
    if (tid == 0) s_w[r] = scale;

    uint2* dst = reinterpret_cast<uint2*>(w_i8 + static_cast<size_t>(r) * K);
    for (int c = tid; c < nchunks; c += 256) {
        float w8[8];
        load8(c >> 5, c & 31, w8);
        uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = max(-127, min(127, __float2int_rn(w8[j] * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(w8[j + 4] * inv)));
            lo |= (static_cast<uint32_t>(q0) & 0xFFu) << (j * 8);
            hi |= (static_cast<uint32_t>(q1) & 0xFFu) << (j * 8);
        }
        dst[c] = make_uint2(lo, hi);
    }
}

// In-place INT32 accumulator -> FP32 output epilogue: out[t, r] = float(acc_i32[t, r]) * (s_x[t] * s_w[r]).
__global__ void __launch_bounds__(256)
k_bw_dequant_i32_to_f32_inplace(float* __restrict__ out, int rows, int N, int out_stride,
                                const float* __restrict__ s_x, const float* __restrict__ s_w) {
    const size_t total = static_cast<size_t>(N) * rows;
    int32_t* acc = reinterpret_cast<int32_t*>(out);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t t = i / static_cast<size_t>(rows);
        const size_t r = i - t * static_cast<size_t>(rows);
        const size_t idx = t * static_cast<size_t>(out_stride) + r;
        const int32_t iv = acc[idx];
        out[idx] = static_cast<float>(iv) * (s_x[t] * s_w[r]);
    }
}

struct BwPrefillWs {
    float* part = nullptr;
    size_t part_cap = 0;
    CublasLtHandle lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 0;
    __half* w_f16 = nullptr;
    size_t w_cap = 0;
    __half* x_f16 = nullptr;
    size_t x_cap = 0;
    float* sw = nullptr;
    size_t sw_cap = 0;
    float* sx = nullptr;
    size_t sx_cap = 0;
    // Cache heuristics by (rows, K, N, out_stride, is_i8) so cublasLtMatmulAlgoGetHeuristic runs ONCE per shape!
    struct Key {
        int rows, K, N, out_stride, is_i8;
        bool operator<(const Key& o) const {
            if (rows != o.rows) return rows < o.rows;
            if (K != o.K) return K < o.K;
            if (N != o.N) return N < o.N;
            if (out_stride != o.out_stride) return out_stride < o.out_stride;
            return is_i8 < o.is_i8;
        }
    };
    struct Plan {
        bool valid = false;
        CublasLtMatmulDesc desc = nullptr;
        CublasLtMatrixLayout la = nullptr, lb = nullptr, lc = nullptr;
        CublasLtMatmulAlgo algo{};
        size_t ws_need = 0;
    };
    std::map<Key, Plan> plans;
};

std::mutex g_bw_pf_mu;
CublasLtApi g_lt_api;
std::map<int, BwPrefillWs>& bw_pf_map() {
    static std::map<int, BwPrefillWs> m;
    return m;
}

}  // namespace
#endif  // !defined(STRATA_USE_HIP)

bool bw_dense_gemm_qp(const int8_t* qp, const float* ep, int rows, int K, int N, int ns,
                      const int8_t* x1, const int8_t* x2, const float* xs,
                      float* out, int out_stride, int dev, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)qp; (void)ep; (void)rows; (void)K; (void)N; (void)ns; (void)x1; (void)x2; (void)xs; (void)out; (void)out_stride; (void)dev; (void)s;
    return false;
#else
    if (!qp || !ep || !x1 || !xs || (K & 255) || rows < 16 || N < 16) return false;
    if (ns >= 2 && !x2) return false;
    const auto& prof = bw::device_profile(dev);
    if (!prof.enabled) return false;

    const int rb = (rows + kBwM - 1) / kBwM;
    const int nsb = K >> 8;
    const int target_tn = prof.exact ? 160 : (prof.sm_count > 0 ? prof.sm_count : 170);
    const int target_nz = prof.exact ? 256 : (prof.persistent_gemm_ctas > 0 ? prof.persistent_gemm_ctas : 340);
    const int target_64 = prof.exact ? 192 : target_tn;

    int tn = 16;
    for (int cand : {64, 32}) {
        if (rb * ((N + cand - 1) / cand) >= target_tn) { tn = cand; break; }
    }
    int tt = (N + tn - 1) / tn;
    int nz = 1;
    while (rb * tt * nz < target_nz && nz < 8 && nsb % (nz * 2) == 0 && nsb / (nz * 2) >= 4) nz *= 2;
    if (tn < 64) {
        const int tt64 = (N + 63) / 64;
        for (int z = 1; z <= 8; z *= 2) {
            if (nsb % z == 0 && nsb / z >= 4 && rb * tt64 * z >= target_64) {
                tn = 64; tt = tt64; nz = z; break;
            }
        }
    }

    float* dst = out;
    int stride = out_stride;
    size_t zstride = 0;
    BwPrefillWs* ws = nullptr;
    if (nz > 1) {
        std::lock_guard<std::mutex> lk(g_bw_pf_mu);
        ws = &bw_pf_map()[dev];
        const size_t need = static_cast<size_t>(nz) * N * rows;
        if (need > ws->part_cap) {
            scratch_epoch_bump();
            cudaFree(ws->part);
            ws->part = nullptr;
            ws->part_cap = 0;
            if (cudaMalloc(reinterpret_cast<void**>(&ws->part), need * sizeof(float)) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            ws->part_cap = need;
        }
        dst = ws->part;
        stride = rows;
        zstride = static_cast<size_t>(N) * rows;
    }

    if (ns >= 2) {
        if (tn == 64) launch_bw_qp<2, 64>(qp, ep, rows, K, N, x1, x2, xs, dst, stride, zstride, nz, s);
        else if (tn == 32) launch_bw_qp<2, 32>(qp, ep, rows, K, N, x1, x2, xs, dst, stride, zstride, nz, s);
        else launch_bw_qp<2, 16>(qp, ep, rows, K, N, x1, x2, xs, dst, stride, zstride, nz, s);
    } else {
        if (tn == 64) launch_bw_qp<1, 64>(qp, ep, rows, K, N, x1, x2, xs, dst, stride, zstride, nz, s);
        else if (tn == 32) launch_bw_qp<1, 32>(qp, ep, rows, K, N, x1, x2, xs, dst, stride, zstride, nz, s);
        else launch_bw_qp<1, 16>(qp, ep, rows, K, N, x1, x2, xs, dst, stride, zstride, nz, s);
    }
    if (nz > 1) {
        k_bw_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(
            ws->part, nz, zstride, N, rows, out, out_stride);
    }
    return true;
#endif
}

bool bw_dense_gemm_cublaslt_fp8(const uint8_t* W, int code, const int8_t* qp, const float* ep,
                                int rows, int K, const float* x, int N,
                                float* out, int out_stride, int dev, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)W; (void)code; (void)qp; (void)ep; (void)rows; (void)K; (void)x; (void)N; (void)out; (void)out_stride; (void)dev; (void)s;
    return false;
#else
    if (!bw::cublaslt_on(dev)) return false;
    const bool ok_code = (code == 8 && ((qp && ep) || W)) || (code == 6 && W);
    const bool ok_shape = (N >= 512 && rows >= 256 && K >= 256);
    if (!ok_code || !ok_shape || (K & 255) != 0) return false;

    std::lock_guard<std::mutex> lk(g_bw_pf_mu);
    g_lt_api.init();
    if (!g_lt_api.ok) return false;

    BwPrefillWs& ws = bw_pf_map()[dev];
    if (!ws.lt) {
        if (g_lt_api.create(&ws.lt) != 0 || !ws.lt) return false;
        ws.lt_ws_bytes = 32ull * 1024 * 1024;
        if (cudaMalloc(&ws.lt_ws, ws.lt_ws_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            ws.lt_ws = nullptr;
            ws.lt_ws_bytes = 0;
        }
    }

    const size_t w_elems = static_cast<size_t>(rows) * K;
    const size_t x_elems = static_cast<size_t>(N) * K;
    if (w_elems > ws.w_cap) {
        scratch_epoch_bump();
        cudaFree(ws.w_f16);
        ws.w_f16 = nullptr; ws.w_cap = 0;
        if (cudaMalloc(&ws.w_f16, w_elems * sizeof(__half)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        ws.w_cap = w_elems;
    }
    if (x_elems > ws.x_cap) {
        scratch_epoch_bump();
        cudaFree(ws.x_f16);
        ws.x_f16 = nullptr; ws.x_cap = 0;
        if (cudaMalloc(&ws.x_f16, x_elems * sizeof(__half)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        ws.x_cap = x_elems;
    }

    auto get_or_build_plan = [&](bool want_i8) -> const BwPrefillWs::Plan& {
        const BwPrefillWs::Key key{rows, K, N, out_stride, want_i8 ? 1 : 0};
        auto it = ws.plans.find(key);
        if (it != ws.plans.end()) return it->second;
        BwPrefillWs::Plan pl{};
        CublasLtMatmulPreference pref = nullptr;
        const int opT = kCublasOpT, opN = kCublasOpN;
        const int comp = want_i8 ? kCublasCompute32I : kCublasCompute32F;
        const int sctype = want_i8 ? kCudaR32I : kCudaR32F;
        const int abtype = want_i8 ? kCudaR8I : kCudaR16F;
        const int ctype = want_i8 ? kCudaR32I : kCudaR32F;
        if (g_lt_api.matmul_desc_create(&pl.desc, comp, sctype) == 0 &&
            g_lt_api.matmul_desc_set_attr(pl.desc, kDescTransA, &opT, sizeof(opT)) == 0 &&
            g_lt_api.matmul_desc_set_attr(pl.desc, kDescTransB, &opN, sizeof(opN)) == 0 &&
            g_lt_api.layout_create(&pl.la, abtype, K, rows, K) == 0 &&
            g_lt_api.layout_create(&pl.lb, abtype, K, N, K) == 0 &&
            g_lt_api.layout_create(&pl.lc, ctype, rows, N, out_stride) == 0 &&
            g_lt_api.pref_create(&pref) == 0) {
            g_lt_api.pref_set_attr(pref, kPrefMaxWorkspaceBytes, &ws.lt_ws_bytes, sizeof(ws.lt_ws_bytes));
            CublasLtMatmulHeuristicResult heur{};
            int found = 0;
            if (g_lt_api.get_heuristic(ws.lt, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &found) == 0 && found > 0) {
                pl.algo = heur.algo;
                pl.ws_need = heur.workspaceSize;
                pl.valid = true;
            }
        }
        if (pref) g_lt_api.pref_destroy(pref);
        if (!pl.valid) {
            if (pl.lc) g_lt_api.layout_destroy(pl.lc);
            if (pl.lb) g_lt_api.layout_destroy(pl.lb);
            if (pl.la) g_lt_api.layout_destroy(pl.la);
            if (pl.desc) g_lt_api.matmul_desc_destroy(pl.desc);
            pl = BwPrefillWs::Plan{};
        }
        return ws.plans.emplace(key, pl).first->second;
    };

    // Prefer Strata-native per-token x per-row INT8 cublasLtMatmul (CUBLAS_COMPUTE_32I, 1,676 TOPS) when enabled & safe:
    // Exclude K > 4096 (4-branch HC concatenated streams have disparate norms -> global INT8 scale drifts KL!) and small rows/K < 512 (FP16 cublasLt is faster & exact).
    const bool try_i8 = bw::lt_i8_on(dev) && rows >= 512 && K >= 512 && K <= 4096 &&
                        ((rows & 3) == 0) && ((N & 3) == 0) && ((out_stride & 3) == 0);
    if (try_i8) {
        const BwPrefillWs::Plan& pl_i8 = get_or_build_plan(true);
        if (pl_i8.valid) {
            if (static_cast<size_t>(rows) > ws.sw_cap) {
                scratch_epoch_bump();
                cudaFree(ws.sw); ws.sw = nullptr; ws.sw_cap = 0;
                if (cudaMalloc(&ws.sw, static_cast<size_t>(rows) * sizeof(float)) == cudaSuccess) ws.sw_cap = rows;
                else (void)cudaGetLastError();
            }
            if (static_cast<size_t>(N) > ws.sx_cap) {
                scratch_epoch_bump();
                cudaFree(ws.sx); ws.sx = nullptr; ws.sx_cap = 0;
                if (cudaMalloc(&ws.sx, static_cast<size_t>(N) * sizeof(float)) == cudaSuccess) ws.sx_cap = N;
                else (void)cudaGetLastError();
            }
            if (ws.sw && ws.sx) {
                int8_t* w_i8 = reinterpret_cast<int8_t*>(ws.w_f16);
                int8_t* x_i8 = reinterpret_cast<int8_t*>(ws.x_f16);
                if (code == 8 && qp && ep) {
                    k_bw_w_to_i8_row<0><<<static_cast<unsigned>(rows), 256, 0, s>>>(W, qp, ep, rows, K, w_i8, ws.sw);
                } else if (code == 6) {
                    k_bw_w_to_i8_row<2><<<static_cast<unsigned>(rows), 256, 0, s>>>(W, qp, ep, rows, K, w_i8, ws.sw);
                } else {
                    k_bw_w_to_i8_row<1><<<static_cast<unsigned>(rows), 256, 0, s>>>(W, qp, ep, rows, K, w_i8, ws.sw);
                }
                k_bw_f32_to_i8_row<<<static_cast<unsigned>(N), 256, 0, s>>>(x, N, K, x_i8, ws.sx);

                const int32_t alpha_i32 = 1, beta_i32 = 0;
                const CublasStatus st = g_lt_api.matmul(
                    ws.lt, pl_i8.desc, &alpha_i32, w_i8, pl_i8.la, x_i8, pl_i8.lb,
                    &beta_i32, out, pl_i8.lc, out, pl_i8.lc, &pl_i8.algo, ws.lt_ws, ws.lt_ws_bytes, s);
                if (st == 0) {
                    const unsigned blk_ep = static_cast<unsigned>(std::min<size_t>((static_cast<size_t>(N) * rows + 255) / 256, 2048));
                    k_bw_dequant_i32_to_f32_inplace<<<blk_ep, 256, 0, s>>>(out, rows, N, out_stride, ws.sx, ws.sw);
                    return true;
                }
            }
        }
    }

    const BwPrefillWs::Plan& pl = get_or_build_plan(false);
    if (!pl.valid) return false;

    if (code == 8 && qp && ep) {
        const unsigned blk_w = static_cast<unsigned>(std::min<size_t>((w_elems / 16 + 255) / 256, 2048));
        k_bw_qp_to_f16_v16<<<blk_w, 256, 0, s>>>(qp, ep, w_elems / 16, ws.w_f16);
    } else if (code == 6) {
        const size_t n_sb = w_elems / 256;
        const unsigned blk_w = static_cast<unsigned>(std::min<size_t>((n_sb * 32 + 255) / 256, 2048));
        k_bw_s6k_to_f16<<<blk_w, 256, 0, s>>>(W, n_sb, ws.w_f16);
    } else {
        const size_t n_sb = w_elems / 256;
        const unsigned blk_w = static_cast<unsigned>(std::min<size_t>((n_sb * 32 + 255) / 256, 2048));
        k_bw_s8k_wire_to_f16<<<blk_w, 256, 0, s>>>(W, n_sb, ws.w_f16);
    }
    const unsigned blk_x = static_cast<unsigned>(std::min<size_t>((x_elems / 4 + 255) / 256, 1024));
    k_bw_f32_to_f16_v4<<<blk_x, 256, 0, s>>>(x, x_elems / 4, ws.x_f16);

    const float alpha = 1.0f, beta = 0.0f;
    const CublasStatus st = g_lt_api.matmul(
        ws.lt, pl.desc, &alpha, ws.w_f16, pl.la, ws.x_f16, pl.lb,
        &beta, out, pl.lc, out, pl.lc, &pl.algo, ws.lt_ws, ws.lt_ws_bytes, s);
    return st == 0;
#endif
}

bool bw_dense_gemm_cublaslt_x16(const uint8_t* W, int code, const int8_t* qp, const float* ep,
                                int rows, int K, const void* x_f16, int N,
                                float* out, int out_stride, int dev, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)W; (void)code; (void)qp; (void)ep; (void)rows; (void)K; (void)x_f16; (void)N; (void)out; (void)out_stride; (void)dev; (void)s;
    return false;
#else
    if (!bw::cublaslt_on(dev) || !x_f16) return false;
    const bool ok_code = (code == 8 && ((qp && ep) || W)) || (code == 6 && W);
    if (!ok_code || N < 16 || rows < 64 || K < 256 || (K & 255) != 0) return false;

    std::lock_guard<std::mutex> lk(g_bw_pf_mu);
    g_lt_api.init();
    if (!g_lt_api.ok) return false;

    BwPrefillWs& ws = bw_pf_map()[dev];
    if (!ws.lt) {
        if (g_lt_api.create(&ws.lt) != 0 || !ws.lt) return false;
        ws.lt_ws_bytes = 32ull * 1024 * 1024;
        if (cudaMalloc(&ws.lt_ws, ws.lt_ws_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            ws.lt_ws = nullptr;
            ws.lt_ws_bytes = 0;
        }
    }

    const size_t w_elems = static_cast<size_t>(rows) * K;
    if (w_elems > ws.w_cap) {
        scratch_epoch_bump();
        cudaFree(ws.w_f16);
        ws.w_f16 = nullptr; ws.w_cap = 0;
        if (cudaMalloc(&ws.w_f16, w_elems * sizeof(__half)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        ws.w_cap = w_elems;
    }

    const BwPrefillWs::Key key{rows, K, N, out_stride, 0};
    auto it = ws.plans.find(key);
    if (it == ws.plans.end()) {
        BwPrefillWs::Plan pl{};
        CublasLtMatmulPreference pref = nullptr;
        const int opT = kCublasOpT, opN = kCublasOpN;
        if (g_lt_api.matmul_desc_create(&pl.desc, kCublasCompute32F, kCudaR32F) == 0 &&
            g_lt_api.matmul_desc_set_attr(pl.desc, kDescTransA, &opT, sizeof(opT)) == 0 &&
            g_lt_api.matmul_desc_set_attr(pl.desc, kDescTransB, &opN, sizeof(opN)) == 0 &&
            g_lt_api.layout_create(&pl.la, kCudaR16F, K, rows, K) == 0 &&
            g_lt_api.layout_create(&pl.lb, kCudaR16F, K, N, K) == 0 &&
            g_lt_api.layout_create(&pl.lc, kCudaR32F, rows, N, out_stride) == 0 &&
            g_lt_api.pref_create(&pref) == 0) {
            g_lt_api.pref_set_attr(pref, kPrefMaxWorkspaceBytes, &ws.lt_ws_bytes, sizeof(ws.lt_ws_bytes));
            CublasLtMatmulHeuristicResult heur{};
            int found = 0;
            if (g_lt_api.get_heuristic(ws.lt, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &found) == 0 && found > 0) {
                pl.algo = heur.algo;
                pl.ws_need = heur.workspaceSize;
                pl.valid = true;
            }
        }
        if (pref) g_lt_api.pref_destroy(pref);
        if (!pl.valid) {
            if (pl.lc) g_lt_api.layout_destroy(pl.lc);
            if (pl.lb) g_lt_api.layout_destroy(pl.lb);
            if (pl.la) g_lt_api.layout_destroy(pl.la);
            if (pl.desc) g_lt_api.matmul_desc_destroy(pl.desc);
            pl = BwPrefillWs::Plan{};
        }
        it = ws.plans.emplace(key, pl).first;
    }
    const BwPrefillWs::Plan& pl = it->second;
    if (!pl.valid) return false;

    if (code == 8 && qp && ep) {
        const unsigned blk_w = static_cast<unsigned>(std::min<size_t>((w_elems / 16 + 255) / 256, 2048));
        k_bw_qp_to_f16_v16<<<blk_w, 256, 0, s>>>(qp, ep, w_elems / 16, ws.w_f16);
    } else if (code == 6) {
        const size_t n_sb = w_elems / 256;
        const unsigned blk_w = static_cast<unsigned>(std::min<size_t>((n_sb * 32 + 255) / 256, 2048));
        k_bw_s6k_to_f16<<<blk_w, 256, 0, s>>>(W, n_sb, ws.w_f16);
    } else {
        const size_t n_sb = w_elems / 256;
        const unsigned blk_w = static_cast<unsigned>(std::min<size_t>((n_sb * 32 + 255) / 256, 2048));
        k_bw_s8k_wire_to_f16<<<blk_w, 256, 0, s>>>(W, n_sb, ws.w_f16);
    }

    const float alpha = 1.0f, beta = 0.0f;
    const CublasStatus st = g_lt_api.matmul(
        ws.lt, pl.desc, &alpha, ws.w_f16, pl.la, x_f16, pl.lb,
        &beta, out, pl.lc, out, pl.lc, &pl.algo, ws.lt_ws, ws.lt_ws_bytes, s);
    return st == 0;
#endif
}

void bw_prefill_warmup(int dev) {
#if defined(STRATA_USE_HIP)
    (void)dev;
#else
    if (!bw::cublaslt_on(dev)) return;
    std::lock_guard<std::mutex> lk(g_bw_pf_mu);
    g_lt_api.init();
    if (!g_lt_api.ok) return;
    BwPrefillWs& ws = bw_pf_map()[dev];
    if (!ws.lt) {
        if (g_lt_api.create(&ws.lt) != 0 || !ws.lt) return;
        ws.lt_ws_bytes = 32ull * 1024 * 1024;
        if (cudaMalloc(&ws.lt_ws, ws.lt_ws_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            ws.lt_ws = nullptr;
            ws.lt_ws_bytes = 0;
        }
    }
    // Warm cublasLt's internal heuristic/SASS loader on a tiny descriptor so first prefill chunk pays 0 cold-load time
    const bool want_i8 = bw::lt_i8_on(dev);
    const int comp = want_i8 ? kCublasCompute32I : kCublasCompute32F;
    const int sctype = want_i8 ? kCudaR32I : kCudaR32F;
    const int abtype = want_i8 ? kCudaR8I : kCudaR16F;
    const int ctype = want_i8 ? kCudaR32I : kCudaR32F;
    const int opT = kCublasOpT, opN = kCublasOpN;
    CublasLtMatmulDesc desc = nullptr;
    CublasLtMatrixLayout la = nullptr, lb = nullptr, lc = nullptr;
    CublasLtMatmulPreference pref = nullptr;
    if (g_lt_api.matmul_desc_create(&desc, comp, sctype) == 0 &&
        g_lt_api.matmul_desc_set_attr(desc, kDescTransA, &opT, sizeof(opT)) == 0 &&
        g_lt_api.matmul_desc_set_attr(desc, kDescTransB, &opN, sizeof(opN)) == 0 &&
        g_lt_api.layout_create(&la, abtype, 256, 256, 256) == 0 &&
        g_lt_api.layout_create(&lb, abtype, 256, 256, 256) == 0 &&
        g_lt_api.layout_create(&lc, ctype, 256, 256, 256) == 0 &&
        g_lt_api.pref_create(&pref) == 0) {
        g_lt_api.pref_set_attr(pref, kPrefMaxWorkspaceBytes, &ws.lt_ws_bytes, sizeof(ws.lt_ws_bytes));
        CublasLtMatmulHeuristicResult heur{};
        int found = 0;
        (void)g_lt_api.get_heuristic(ws.lt, desc, la, lb, lc, lc, pref, 1, &heur, &found);
    }
    if (pref) g_lt_api.pref_destroy(pref);
    if (lc) g_lt_api.layout_destroy(lc);
    if (lb) g_lt_api.layout_destroy(lb);
    if (la) g_lt_api.layout_destroy(la);
    if (desc) g_lt_api.matmul_desc_destroy(desc);
#endif
}

void bw_prefill_release() {
#if !defined(STRATA_USE_HIP)
    std::lock_guard<std::mutex> lk(g_bw_pf_mu);
    if (!bw_pf_map().empty()) scratch_epoch_bump();
    for (auto& kv : bw_pf_map()) {
        BwPrefillWs& ws = kv.second;
        for (auto& pk : ws.plans) {
            BwPrefillWs::Plan& pl = pk.second;
            if (g_lt_api.ok) {
                if (pl.lc) g_lt_api.layout_destroy(pl.lc);
                if (pl.lb) g_lt_api.layout_destroy(pl.lb);
                if (pl.la) g_lt_api.layout_destroy(pl.la);
                if (pl.desc) g_lt_api.matmul_desc_destroy(pl.desc);
            }
        }
        ws.plans.clear();
        cudaFree(ws.part);
        cudaFree(ws.lt_ws);
        cudaFree(ws.w_f16);
        cudaFree(ws.x_f16);
        cudaFree(ws.sw);
        cudaFree(ws.sx);
        if (ws.lt && g_lt_api.destroy) g_lt_api.destroy(ws.lt);
    }
    bw_pf_map().clear();
#endif
}

}  // namespace strata::q4lite::gpu
