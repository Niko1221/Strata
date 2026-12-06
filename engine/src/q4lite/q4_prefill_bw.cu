// src/q4lite/q4_prefill_bw.cu - Blackwell sm_120 Tensor-Core dense trunk prefill:
//   1. 2-stage 16-byte cp.async INT8 m16n8k32 kernel reusing packed S8_K (qp, ep)
//   2. Dynamic dlopen("libcublasLt.so.13") FP8 E4M3 Tensor-Core GEMM for large dense trunk GEMMs
#include "q4_prefill_bw.hpp"
#include "q4_bw.hpp"
#include "ling32_dev.cuh"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP)
#include <cuda_fp8.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::q4lite::gpu {

#if !defined(STRATA_USE_HIP)
namespace {

namespace dk = strata::ling32::gpu::dev;

constexpr int kBwM = 64;
constexpr int kBwLd = 80;     // 64 bytes + 16 pad (bank-conflict free for ldmatrix)
constexpr int kBwCl = 68;     // epilogue float stride (64 + 4 pad)

__device__ __forceinline__ void bw_cp16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))), "l"(gmem));
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void bw_mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

// ------------------------------------------------------------------------------------------------
// 1. 2-stage 16-byte cp.async INT8 m16n8k32 dense GEMM directly over packed S8_K (qp, ep)
//    - Zero wire decoding! Direct 16B cp.async from qp into double-buffered Ws[2][64][80]
//    - 2-stage overlap: cp.async of group gi+1 overlaps mma of group gi
//    - Exact 0x4B400000 fast I2F on BOTH NS=1 and NS=2 (each slice |cg| <= 1,040,384 < 2^22!)
// ------------------------------------------------------------------------------------------------
template <int NS, int TN>
constexpr size_t bw_qp_smem_bytes() {
    // 2 weight stages [64][80] + NS activation stages [TN][80] + Sx[TN]
    const size_t main_b = 2 * kBwM * kBwLd + static_cast<size_t>(NS) * TN * kBwLd + TN * sizeof(float);
    const size_t ep_b = static_cast<size_t>(TN) * kBwCl * sizeof(float);
    return main_b > ep_b ? main_b : ep_b;
}

template <int NS, int TN>
__global__ void __launch_bounds__(128) k_bw_dense_qp(
    const int8_t* __restrict__ qp,
    const float* __restrict__ ep,
    int rows, int K, int N,
    const int8_t* __restrict__ x1,
    const int8_t* __restrict__ x2,
    const float* __restrict__ xs,
    float* __restrict__ out,
    int out_stride,
    size_t zstride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    (void)qp; (void)ep; (void)rows; (void)K; (void)N; (void)x1; (void)x2; (void)xs; (void)out; (void)out_stride; (void)zstride;
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ws0 = smem;
    uint8_t* Ws1 = Ws0 + kBwM * kBwLd;
    uint8_t* X1 = Ws1 + kBwM * kBwLd;
    uint8_t* X2 = X1 + TN * kBwLd;
    float* Sx = reinterpret_cast<float*>(X1 + NS * TN * kBwLd);
    float* Cb = reinterpret_cast<float*>(smem);

    const int ngr = K >> 6;
    const int gr_per_z = ngr / gridDim.z;
    const int g0 = blockIdx.z * gr_per_z;
    const int g1 = g0 + gr_per_z;
    const int tok0 = blockIdx.y * TN;
    const int nt = min(TN, N - tok0);
    const int row0 = blockIdx.x * kBwM;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int rA = warp * 16 + gq;
    const int rB = rA + 8;
    const bool okA = (row0 + rA) < rows;
    const bool okB = (row0 + rB) < rows;
    const int grA = okA ? (row0 + rA) : row0;
    const int grB = okB ? (row0 + rB) : row0;

    constexpr int NQ = TN / 16;
    const int xc8 = (tid & 7) * 8;
    const int xr0 = tid >> 3;

    // 128 threads copy 64 rows x 64 bytes = 4096 bytes = 256 x 16B vectors (2 vectors/thread)
    auto issue_w = [&](uint8_t* dst_ws, int gi) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int v = tid + 128 * m;           // 0..255
            const int r = v >> 2;                  // 0..63
            const int c16 = (v & 3) * 16;          // 0, 16, 32, 48
            const int gr = (row0 + r < rows) ? (row0 + r) : row0;
            bw_cp16(dst_ws + r * kBwLd + c16, qp + static_cast<size_t>(gr) * K + static_cast<size_t>(gi) * 64 + c16);
        }
    };

    uint2 r1[NQ], r2[NQ];
    float rs = 1.0f;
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

    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;

    // Prologue: issue group g0 weights + fetch/store g0 activations
    issue_w(Ws0, g0);
    dk::cp_async_commit();
    fetch_x(g0);
    store_x();

    for (int gi = g0; gi < g1; ++gi) {
        const int cur_s = (gi - g0) & 1;
        uint8_t* cur_ws = cur_s ? Ws1 : Ws0;
        uint8_t* nxt_ws = cur_s ? Ws0 : Ws1;

        if (gi + 1 < g1) {
            issue_w(nxt_ws, gi + 1);
            dk::cp_async_commit();
            dk::cp_async_wait<1>();
            fetch_x(gi + 1);
        } else {
            dk::cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t a[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            dk::ldsm_x4(a[ks], cur_ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kBwLd + ks * 32 + (lane >> 4) * 16);
        }

        const float effA = okA ? ep[static_cast<size_t>(grA) * ngr + gi] : 0.0f;
        const float effB = okB ? ep[static_cast<size_t>(grB) * ngr + gi] : 0.0f;

        // Slice 0 (high int8 slice)
        int cg0[TN / 8][4];
#pragma unroll
        for (int jj = 0; jj < TN / 8; ++jj) cg0[jj][0] = cg0[jj][1] = cg0[jj][2] = cg0[jj][3] = 0;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q * 16 < nt) {
                    uint32_t b[4];
                    dk::ldsm_x4(b, X1 + (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kBwLd + ks * 32 + ((lane >> 3) & 1) * 16);
                    bw_mma_s8(cg0[2 * q], a[ks], b[0], b[1]);
                    bw_mma_s8(cg0[2 * q + 1], a[ks], b[2], b[3]);
                }
            }
        }

        if constexpr (NS >= 2) {
            // Slice 1 (low int8 residual slice) kept separate so BOTH cg0 and cg1 stay <= 1,040,384 < 2^22
            // -> exact 0x4B400000 fast I2F with 0.0 ULP error on GeForce sm_120!
            int cg1[TN / 8][4];
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) cg1[jj][0] = cg1[jj][1] = cg1[jj][2] = cg1[jj][3] = 0;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {
                        uint32_t b[4];
                        dk::ldsm_x4(b, X2 + (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kBwLd + ks * 32 + ((lane >> 3) & 1) * 16);
                        bw_mma_s8(cg1[2 * q], a[ks], b[0], b[1]);
                        bw_mma_s8(cg1[2 * q + 1], a[ks], b[2], b[3]);
                    }
                }
            }
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                if (jj * 8 < nt) {
                    const float c0 = Sx[jj * 8 + 2 * tq];
                    const float c1 = Sx[jj * 8 + 2 * tq + 1];
                    const float f0 = fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(cg0[jj][0]), bw::i32_to_f32_fast_0x4B400000(cg1[jj][0]));
                    const float f1 = fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(cg0[jj][1]), bw::i32_to_f32_fast_0x4B400000(cg1[jj][1]));
                    const float f2 = fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(cg0[jj][2]), bw::i32_to_f32_fast_0x4B400000(cg1[jj][2]));
                    const float f3 = fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(cg0[jj][3]), bw::i32_to_f32_fast_0x4B400000(cg1[jj][3]));
                    tot[jj][0] = fmaf(effA * c0, f0, tot[jj][0]);
                    tot[jj][1] = fmaf(effA * c1, f1, tot[jj][1]);
                    tot[jj][2] = fmaf(effB * c0, f2, tot[jj][2]);
                    tot[jj][3] = fmaf(effB * c1, f3, tot[jj][3]);
                }
            }
        } else {
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                if (jj * 8 < nt) {
                    const float c0 = Sx[jj * 8 + 2 * tq];
                    const float c1 = Sx[jj * 8 + 2 * tq + 1];
                    tot[jj][0] = fmaf(effA * c0, bw::i32_to_f32_fast_0x4B400000(cg0[jj][0]), tot[jj][0]);
                    tot[jj][1] = fmaf(effA * c1, bw::i32_to_f32_fast_0x4B400000(cg0[jj][1]), tot[jj][1]);
                    tot[jj][2] = fmaf(effB * c0, bw::i32_to_f32_fast_0x4B400000(cg0[jj][2]), tot[jj][2]);
                    tot[jj][3] = fmaf(effB * c1, bw::i32_to_f32_fast_0x4B400000(cg0[jj][3]), tot[jj][3]);
                }
            }
        }

        __syncthreads();
        if (gi + 1 < g1) store_x();
    }

#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kBwCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kBwCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kBwCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kBwCl + rB] = tot[jj][3];
    }
    __syncthreads();
    float* dst_z = out + blockIdx.z * zstride;
    for (int i = tid; i < TN * kBwM; i += 128) {
        const int c = i / kBwM;
        const int r = i % kBwM;
        if (c < nt && row0 + r < rows) dst_z[static_cast<size_t>(tok0 + c) * out_stride + row0 + r] = Cb[c * kBwCl + r];
    }
#endif
}

__global__ void k_bw_sum_z(const float* __restrict__ part, int nz, size_t zstride, int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows, r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}

template <int NS, int TN>
void launch_bw_qp(const int8_t* qp, const float* ep, int rows, int K, int N,
                  const int8_t* x1, const int8_t* x2, const float* xs,
                  float* dst, int stride, size_t zstride, int nz, cudaStream_t s) {
    const size_t smem = bw_qp_smem_bytes<NS, TN>();
    auto kern = k_bw_dense_qp<NS, TN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    const dim3 grid((rows + kBwM - 1) / kBwM, (N + TN - 1) / TN, nz);
    kern<<<grid, 128, smem, s>>>(qp, ep, rows, K, N, x1, x2, xs, dst, stride, zstride);
}

// ------------------------------------------------------------------------------------------------
// 2. Dynamic dlopen("libcublasLt.so.13") FP8 E4M3 Tensor-Core Dense Trunk GEMM
//    Computes out[N][rows] = X[N][K] @ W[rows][K]^T in column-major layout as:
//    out_col[rows x N] = W_row_as_col^T (CUBLAS_OP_T, rows x K) * X_row_as_col (CUBLAS_OP_N, K x N)
// ------------------------------------------------------------------------------------------------
using CublasStatus = int;
using CublasLtHandle = void*;
using CublasLtMatmulDesc = void*;
using CublasLtMatrixLayout = void*;
using CublasLtMatmulPref = void*;

constexpr int kCublasOpN = 0;
constexpr int kCublasOpT = 1;
constexpr int kCublasCompute32F = 68;
constexpr int kCudaR32F = 0;
constexpr int kCudaR8FE4M3 = 28;
constexpr int kMatmulDescTransA = 3;
constexpr int kMatmulDescTransB = 4;
constexpr int kMatmulDescAScalePtr = 17;
constexpr int kMatmulDescBScalePtr = 18;
constexpr int kMatmulPrefMaxWorkspace = 1;

struct CublasLtMatmulHeuristicResult {
    uint64_t algo_data[8];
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
    CublasStatus (*desc_create)(CublasLtMatmulDesc*, int, int) = nullptr;
    CublasStatus (*desc_destroy)(CublasLtMatmulDesc) = nullptr;
    CublasStatus (*desc_set)(CublasLtMatmulDesc, int, const void*, size_t) = nullptr;
    CublasStatus (*layout_create)(CublasLtMatrixLayout*, int, uint64_t, uint64_t, int64_t) = nullptr;
    CublasStatus (*layout_destroy)(CublasLtMatrixLayout) = nullptr;
    CublasStatus (*pref_create)(CublasLtMatmulPref*) = nullptr;
    CublasStatus (*pref_destroy)(CublasLtMatmulPref) = nullptr;
    CublasStatus (*pref_set)(CublasLtMatmulPref, int, const void*, size_t) = nullptr;
    CublasStatus (*get_heuristic)(CublasLtHandle, CublasLtMatmulDesc, CublasLtMatrixLayout, CublasLtMatrixLayout,
                                  CublasLtMatrixLayout, CublasLtMatrixLayout, CublasLtMatmulPref, int,
                                  CublasLtMatmulHeuristicResult*, int*) = nullptr;
    CublasStatus (*matmul)(CublasLtHandle, CublasLtMatmulDesc, const void*, const void*, CublasLtMatrixLayout,
                           const void*, CublasLtMatrixLayout, const void*, const void*, CublasLtMatrixLayout,
                           void*, CublasLtMatrixLayout, const void*, void*, size_t, cudaStream_t) = nullptr;

    void init_once() {
        if (tried) return;
        tried = true;
#if defined(_WIN32)
        const char* names[] = {"cublasLt64_13.dll", "cublasLt64_12.dll"};
        for (const char* n : names) {
            lib = reinterpret_cast<void*>(LoadLibraryA(n));
            if (lib) break;
        }
        auto sym = [&](const char* s) -> void* {
            return lib ? reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), s)) : nullptr;
        };
#else
        const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
        for (const char* n : names) {
            lib = dlopen(n, RTLD_LAZY | RTLD_LOCAL);
            if (lib) break;
        }
        auto sym = [&](const char* s) -> void* { return lib ? dlsym(lib, s) : nullptr; };
#endif
        if (!lib) return;
        create        = reinterpret_cast<decltype(create)>(sym("cublasLtCreate"));
        destroy       = reinterpret_cast<decltype(destroy)>(sym("cublasLtDestroy"));
        desc_create   = reinterpret_cast<decltype(desc_create)>(sym("cublasLtMatmulDescCreate"));
        desc_destroy  = reinterpret_cast<decltype(desc_destroy)>(sym("cublasLtMatmulDescDestroy"));
        desc_set      = reinterpret_cast<decltype(desc_set)>(sym("cublasLtMatmulDescSetAttribute"));
        layout_create = reinterpret_cast<decltype(layout_create)>(sym("cublasLtMatrixLayoutCreate"));
        layout_destroy= reinterpret_cast<decltype(layout_destroy)>(sym("cublasLtMatrixLayoutDestroy"));
        pref_create   = reinterpret_cast<decltype(pref_create)>(sym("cublasLtMatmulPreferenceCreate"));
        pref_destroy  = reinterpret_cast<decltype(pref_destroy)>(sym("cublasLtMatmulPreferenceDestroy"));
        pref_set      = reinterpret_cast<decltype(pref_set)>(sym("cublasLtMatmulPreferenceSetAttribute"));
        get_heuristic = reinterpret_cast<decltype(get_heuristic)>(sym("cublasLtMatmulAlgoGetHeuristic"));
        matmul        = reinterpret_cast<decltype(matmul)>(sym("cublasLtMatmul"));
        ok = create && destroy && desc_create && desc_destroy && desc_set &&
             layout_create && layout_destroy && pref_create && pref_destroy && pref_set &&
             get_heuristic && matmul;
    }
};

// Device FP32 -> FP8 E4M3 quantization kernels (per-tensor amax -> scale)
__device__ __forceinline__ uint32_t float_abs_to_u32(float f) {
    return __float_as_uint(fabsf(f));
}

__global__ void k_bw_amax_f32(const float* __restrict__ x, size_t n, unsigned int* __restrict__ d_amax_u) {
    float mx = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        mx = fmaxf(mx, fabsf(x[i]));
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if ((threadIdx.x & 31) == 0 && mx > 0.0f) atomicMax(d_amax_u, __float_as_uint(mx));
}

__global__ void k_bw_amax_qp(const float* __restrict__ ep, size_t n_groups, unsigned int* __restrict__ d_amax_u) {
    float mx = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_groups; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        mx = fmaxf(mx, fabsf(ep[i]) * 127.0f);
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if ((threadIdx.x & 31) == 0 && mx > 0.0f) atomicMax(d_amax_u, __float_as_uint(mx));
}

__global__ void k_bw_scale_from_amax(const unsigned int* __restrict__ d_amax_u, float* __restrict__ d_scale, float* __restrict__ d_inv_scale) {
    if (threadIdx.x == 0) {
        const float am = __uint_as_float(*d_amax_u);
        const float sc = (am > 1e-12f) ? (am / 448.0f) : 1.0f;
        *d_scale = sc;
        *d_inv_scale = (am > 1e-12f) ? (448.0f / am) : 0.0f;
    }
}

__global__ void k_bw_f32_to_fp8(const float* __restrict__ x, const float* __restrict__ d_inv_scale, size_t n, __nv_fp8_e4m3* __restrict__ out) {
    const float inv = *d_inv_scale;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        out[i] = __nv_fp8_e4m3(x[i] * inv);
    }
}

__global__ void k_bw_qp_to_fp8(const int8_t* __restrict__ qp, const float* __restrict__ ep, int rows, int K,
                               const float* __restrict__ d_inv_scale, __nv_fp8_e4m3* __restrict__ out) {
    const float inv = *d_inv_scale;
    const size_t total = static_cast<size_t>(rows) * K;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float sc = ep[i >> 6] * inv;
        out[i] = __nv_fp8_e4m3(static_cast<float>(qp[i]) * sc);
    }
}

struct BwPrefillWs {
    float* part = nullptr;
    size_t part_cap = 0;
    // cublasLt state & scratch
    CublasLtHandle lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 0;
    __nv_fp8_e4m3* w_fp8 = nullptr;
    size_t w_cap = 0;
    __nv_fp8_e4m3* x_fp8 = nullptr;
    size_t x_cap = 0;
    unsigned int* d_amax = nullptr;  // [2]
    float* d_scales = nullptr;       // [4]: sW, invW, sX, invX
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
    const int ngr = K >> 6;
    const int nsb = K >> 8;
    // In EXACT mode, match stock dense_gemm's exact nz split-K partition so float reduction order is 0.0 ULP identical!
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
    (void)ngr;

    float* dst = out;
    int stride = out_stride;
    size_t zstride = 0;
    BwPrefillWs* ws = nullptr;
    if (nz > 1) {
        std::lock_guard<std::mutex> lk(g_bw_pf_mu);
        ws = &bw_pf_map()[dev];
        const size_t need = static_cast<size_t>(nz) * N * rows;
        if (need > ws->part_cap) {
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
        const size_t tot = static_cast<size_t>(N) * rows;
        k_bw_sum_z<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, s>>>(ws->part, nz, zstride, N, rows, out, out_stride);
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
    (void)W;
    if (!bw::cublaslt_on(dev) || code != 8 || !qp || !ep) return false;
    if (rows < 512 || N < 128 || K < 512 || (rows & 15) || (K & 15) || (N & 15)) return false;

    std::lock_guard<std::mutex> lk(g_bw_pf_mu);
    g_lt_api.init_once();
    if (!g_lt_api.ok) return false;

    BwPrefillWs& ws = bw_pf_map()[dev];
    if (!ws.lt) {
        if (g_lt_api.create(&ws.lt) != 0) { ws.lt = nullptr; return false; }
    }
    if (!ws.lt_ws) {
        ws.lt_ws_bytes = 32ULL << 20;
        if (cudaMalloc(&ws.lt_ws, ws.lt_ws_bytes) != cudaSuccess) { (void)cudaGetLastError(); ws.lt_ws = nullptr; ws.lt_ws_bytes = 0; return false; }
    }
    if (!ws.d_amax) {
        if (cudaMalloc(&ws.d_amax, 2 * sizeof(unsigned int)) != cudaSuccess || cudaMalloc(&ws.d_scales, 4 * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    const size_t wn = static_cast<size_t>(rows) * K;
    const size_t xn = static_cast<size_t>(N) * K;
    if (wn > ws.w_cap) {
        cudaFree(ws.w_fp8); ws.w_fp8 = nullptr; ws.w_cap = 0;
        if (cudaMalloc(&ws.w_fp8, wn) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        ws.w_cap = wn;
    }
    if (xn > ws.x_cap) {
        cudaFree(ws.x_fp8); ws.x_fp8 = nullptr; ws.x_cap = 0;
        if (cudaMalloc(&ws.x_fp8, xn) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        ws.x_cap = xn;
    }

    // Quantize W (qp, ep) and X (fp32) to FP8 E4M3 with device-side per-tensor scales
    cudaMemsetAsync(ws.d_amax, 0, 2 * sizeof(unsigned int), s);
    const unsigned b_w = static_cast<unsigned>(std::min<size_t>(512, (wn / 64 + 255) / 256));
    const unsigned b_x = static_cast<unsigned>(std::min<size_t>(512, (xn + 255) / 256));
    k_bw_amax_qp<<<b_w, 256, 0, s>>>(ep, wn >> 6, ws.d_amax);
    k_bw_amax_f32<<<b_x, 256, 0, s>>>(x, xn, ws.d_amax + 1);
    k_bw_scale_from_amax<<<1, 32, 0, s>>>(ws.d_amax, ws.d_scales + 0, ws.d_scales + 1);
    k_bw_scale_from_amax<<<1, 32, 0, s>>>(ws.d_amax + 1, ws.d_scales + 2, ws.d_scales + 3);
    k_bw_qp_to_fp8<<<static_cast<unsigned>(std::min<size_t>(1024, (wn + 255) / 256)), 256, 0, s>>>(qp, ep, rows, K, ws.d_scales + 1, ws.w_fp8);
    k_bw_f32_to_fp8<<<static_cast<unsigned>(std::min<size_t>(1024, (xn + 255) / 256)), 256, 0, s>>>(x, ws.d_scales + 3, xn, ws.x_fp8);

    CublasLtMatmulDesc desc = nullptr;
    CublasLtMatrixLayout la = nullptr, lb = nullptr, lc = nullptr;
    CublasLtMatmulPref pref = nullptr;
    bool ok = false;
    if (g_lt_api.desc_create(&desc, kCublasCompute32F, kCudaR32F) == 0 &&
        g_lt_api.layout_create(&la, kCudaR8FE4M3, static_cast<uint64_t>(K), static_cast<uint64_t>(rows), K) == 0 &&
        g_lt_api.layout_create(&lb, kCudaR8FE4M3, static_cast<uint64_t>(K), static_cast<uint64_t>(N), K) == 0 &&
        g_lt_api.layout_create(&lc, kCudaR32F, static_cast<uint64_t>(rows), static_cast<uint64_t>(N), out_stride) == 0 &&
        g_lt_api.pref_create(&pref) == 0) {
        const int opT = kCublasOpT, opN = kCublasOpN;
        const float* pA = ws.d_scales + 0;
        const float* pB = ws.d_scales + 2;
        g_lt_api.desc_set(desc, kMatmulDescTransA, &opT, sizeof(opT));
        g_lt_api.desc_set(desc, kMatmulDescTransB, &opN, sizeof(opN));
        g_lt_api.desc_set(desc, kMatmulDescAScalePtr, &pA, sizeof(pA));
        g_lt_api.desc_set(desc, kMatmulDescBScalePtr, &pB, sizeof(pB));
        g_lt_api.pref_set(pref, kMatmulPrefMaxWorkspace, &ws.lt_ws_bytes, sizeof(ws.lt_ws_bytes));
        CublasLtMatmulHeuristicResult hr{};
        int n_ret = 0;
        if (g_lt_api.get_heuristic(ws.lt, desc, la, lb, lc, lc, pref, 1, &hr, &n_ret) == 0 && n_ret > 0) {
            const float alpha = 1.0f, beta = 0.0f;
            ok = (g_lt_api.matmul(ws.lt, desc, &alpha, ws.w_fp8, la, ws.x_fp8, lb, &beta, out, lc, out, lc,
                                  hr.algo_data, ws.lt_ws, ws.lt_ws_bytes, s) == 0);
        }
    }
    if (pref) g_lt_api.pref_destroy(pref);
    if (la) g_lt_api.layout_destroy(la);
    if (lb) g_lt_api.layout_destroy(lb);
    if (lc) g_lt_api.layout_destroy(lc);
    if (desc) g_lt_api.desc_destroy(desc);
    return ok;
#endif
}

void bw_prefill_release() {
#if !defined(STRATA_USE_HIP)
    std::lock_guard<std::mutex> lk(g_bw_pf_mu);
    for (auto& kv : bw_pf_map()) {
        auto& ws = kv.second;
        if (ws.part) cudaFree(ws.part);
        if (ws.lt_ws) cudaFree(ws.lt_ws);
        if (ws.w_fp8) cudaFree(ws.w_fp8);
        if (ws.x_fp8) cudaFree(ws.x_fp8);
        if (ws.d_amax) cudaFree(ws.d_amax);
        if (ws.d_scales) cudaFree(ws.d_scales);
        if (ws.lt && g_lt_api.destroy) g_lt_api.destroy(ws.lt);
    }
    bw_pf_map().clear();
#endif
}

}  // namespace strata::q4lite::gpu
