// src/prefill/dense_q8_tc.cu - Clean-room MIT exact per-32 Q8_0 planar INT8 Tensor Core dense prefill (sm_80+).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 and cp.async.cg.shared.global
// (sm_80+) and GGUF block_q8_0 (34 bytes per 32 values: 2-byte FP16 scale d + 32 int8 quants).
//
// Zero weight re-quantization error (reads native block_q8_0 directly via 4-lane coalesced 32-bit loads + warp
// shuffle/PRMT), exact per-32 symmetric INT8 planar activation quantization (16-byte aligned X_q + block-major
// X_d), 2-stage cp.async.cg double-buffered SMEM (18,432 B <= 32 KiB -> 3 CTAs/SM on sm_120), 0-bank-conflict
// XOR-swizzled LDS, and SMEM-aliased coalesced float4 FP32 epilogue.
#include "strata/prefill/dense_q8_tc.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/core/emulate.hpp"

namespace strata::prefill::dense_q8_tc {
namespace {

constexpr int kBM = 64;
constexpr int kBN = 128;
constexpr int kThreads = 256;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
constexpr int kNTiles = 8;  // 64 tokens per warp (2 warps along N = 128 tokens)
constexpr int kGroupM = 8;
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_cg_16_pred(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWait>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kWait) : "memory");
}
#endif

// ---- Planar FP16 -> symmetric per-32 INT8 + FP32 scale quantizer ----
// 8 threads (quarter-warp) per 32-element block -> 32 blocks per 256-thread CTA.
// Writes x_q[T, K] (16-B aligned int8) and x_d[K / 32, T_pad] (block-major float, tail zeroed).
__global__ void __launch_bounds__(kThreads) quantize_f16_to_planar_q8_kernel(
    const uint16_t* __restrict__ x_f16, int8_t* __restrict__ x_q, float* __restrict__ x_d,
    int64_t T, int64_t T_pad, int nb32) {
    const int tid = (int) threadIdx.x;
    const int sub = tid & 7;
    const int blk_in_cta = tid >> 3;        // 0..31 -> 2 tokens x 16 K-blocks
    const int t_sub = blk_in_cta >> 4;      // 0..1
    const int kb = (int) blockIdx.x * 16 + (blk_in_cta & 15);
    const bool valid_kb = (kb < nb32);
    const int64_t t_stride = (int64_t) gridDim.y * 2;

    for (int64_t t = (int64_t) blockIdx.y * 2 + t_sub; t < T_pad; t += t_stride) {
        const bool in_t = valid_kb && (t < T);
        const int64_t blk = t * (int64_t) nb32 + kb;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (in_t) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x_f16 + (size_t) blk * 32u + (size_t) sub * 4u);
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            v0 = isfinite(f01.x) ? f01.x : 0.0f;
            v1 = isfinite(f01.y) ? f01.y : 0.0f;
            v2 = isfinite(f23.x) ? f23.x : 0.0f;
            v3 = isfinite(f23.y) ? f23.y : 0.0f;
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        if (in_t) {
            const float d = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(v0 * id)));
            const int q1 = max(-127, min(127, __float2int_rn(v1 * id)));
            const int q2 = max(-127, min(127, __float2int_rn(v2 * id)));
            const int q3 = max(-127, min(127, __float2int_rn(v3 * id)));
            const uint32_t packed =
                ((uint32_t) (uint8_t) (int8_t) q0) |
                ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
                ((uint32_t) (uint8_t) (int8_t) q2 << 16) |
                ((uint32_t) (uint8_t) (int8_t) q3 << 24);
            reinterpret_cast<uint32_t*>(x_q + (size_t) blk * 32u)[sub] = packed;
            if (sub == 0) {
                x_d[(size_t) kb * (size_t) T_pad + (size_t) t] = d;
            }
        } else if (valid_kb && sub == 0) {
            x_d[(size_t) kb * (size_t) T_pad + (size_t) t] = 0.0f;
        }
    }
}

// ---- Main 64x128x64 Double-Buffered Planar Q8_0 x Q8_0 INT8 Tensor Core Prefill GEMM ----
// 8 warps = 4x2 (16 rows x 64 tokens per warp), 18,432 B SMEM (<= 32 KiB -> 3 CTAs/SM on sm_120).
__global__ void __launch_bounds__(kThreads, 2) dense_q8_tc_prefill_kernel(
    const uint32_t* __restrict__ weights_u32, const int8_t* __restrict__ x_q, const float* __restrict__ x_d,
    float* __restrict__ Y, int N, int T, int T_pad, int K, int ldy, float beta, int grid_m, int grid_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union SharedBuf {
        struct {
            alignas(16) uint32_t xq[2][2][kBN][8];  // 16,384 B
            alignas(16) float    xd[2][2][kBN];     //  2,048 B
        } k;
        alignas(16) float out[64][68];              // 17,408 B
    };
    static_assert(sizeof(SharedBuf) == 18432);
    __shared__ SharedBuf smem;

    // L2-friendly GROUP_M=8 swizzled 1D grid mapping
    const int cta = (int) blockIdx.x;
    const int group_m = min(kGroupM, grid_m);
    const int ctas_per_group = group_m * grid_n;
    const int group_id = cta / ctas_per_group;
    const int first_m = group_id * group_m;
    const int in_group = cta - group_id * ctas_per_group;
    const int cur_gm = min(group_m, grid_m - first_m);
    const int m_tile = first_m + (in_group % cur_gm);
    const int n_tile = in_group / cur_gm;

    const int m0 = m_tile * kBM;
    const int n0 = n_tile * kBN;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..3
    const int wn = warp & 1;    // 0..1
    const int g = lane >> 2;    // 0..7
    const int tig = lane & 3;   // 0..3
    const int g4 = g << 2;

    // Loop-invariant XOR-swizzled SMEM column indices for b0 (h=0) and b1 (h=1)
    const int h0 = (g >> 2) & 1;
    const int c0 = (h0 << 2) + tig;
    const int c1 = ((h0 ^ 1) << 2) + tig;
    const int tok_off = wn * 64;

    // Precompute SMEM/GMEM base addresses for X_q (s_xq1 == s_xq0 + 2048 B since t_loc1 = t_loc0 + 64 preserves swizzle)
    const int t_loc0 = tid >> 2;
    const int c16_0 = tid & 3;
    const int b0_ld = c16_0 >> 1;
    const int hs0 = (c16_0 & 1) ^ ((t_loc0 >> 2) & 1);
    const int t_glob0 = n0 + t_loc0;
    const int t_glob1 = t_glob0 + 64;
    const int src_b0 = (t_glob0 < T) ? 16 : 0;
    const int src_b1 = (t_glob1 < T) ? 16 : 0;
    const int8_t* g_xq0 = x_q + (size_t) (t_glob0 < T ? t_glob0 : 0) * (size_t) K + (size_t) (c16_0 * 16);
    const int8_t* g_xq1 = x_q + (size_t) (t_glob1 < T ? t_glob1 : 0) * (size_t) K + (size_t) (c16_0 * 16);
    const uint32_t s_xq0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.xq[0][b0_ld][t_loc0][hs0 << 2]));

    // Precompute SMEM/GMEM base addresses for X_d (threads 0..63)
    const float* g_xd = x_d + (size_t) (tid >> 5) * (size_t) T_pad + (size_t) n0 + (size_t) ((tid & 31) * 4);
    const uint32_t s_xd = (tid < 64)
        ? static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.xd[0][tid >> 5][(tid & 31) * 4]))
        : 0u;
    const size_t xd_step = (size_t) T_pad * 2u;

    auto load_stage_advance = [&](int stage) {
        const uint32_t s_base = s_xq0 + (uint32_t) stage * 8192u;
        cp_async_cg_16_pred(s_base, g_xq0, src_b0);
        cp_async_cg_16_pred(s_base + 2048u, g_xq1, src_b1);
        g_xq0 += 64;
        g_xq1 += 64;
        if (tid < 64) {
            cp_async_cg_16(s_xd + (uint32_t) stage * 1024u, g_xd);
            g_xd += xd_step;
        }
        cp_async_commit();
    };

    // Weight row pointers (each K=64 step is 2 x 34 = 68 bytes = 17 uint32_t words)
    const int r0 = m0 + wm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < N);
    const bool v1 = (r1 < N);
    const int n_ksteps = K >> 6;
    const size_t row_u32 = (size_t) n_ksteps * 17u;
    const uint32_t* p0 = weights_u32 + (size_t) (v0 ? r0 : 0) * row_u32;
    const uint32_t* p1 = weights_u32 + (size_t) (v1 ? r1 : 0) * row_u32;

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    auto run_b = [&](int stage, int b, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, float dw0, float dw1) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int tg = tok_off + nt * 8 + g;
            const uint32_t b0 = smem.k.xq[stage][b][tg][c0];
            const uint32_t b1 = smem.k.xq[stage][b][tg][c1];
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

            const float2 dx = *reinterpret_cast<const float2*>(&smem.k.xd[stage][b][tok_off + nt * 8 + 2 * tig]);
            acc[nt][0] = fmaf(dw0 * dx.x, (float) d[0], acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx.y, (float) d[1], acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx.x, (float) d[2], acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx.y, (float) d[3], acc[nt][3]);
        }
    };

    // Prologue: stage 0 async load
    load_stage_advance(0);

    for (int k_step = 0; k_step < n_ksteps; ++k_step) {
        const int cur = k_step & 1;
        const int nxt = cur ^ 1;
        if (k_step + 1 < n_ksteps) {
            load_stage_advance(nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        // Load 68-byte Q8_0 pair (17 uint32_t) via 4-lane coalesced LDG.32 (overlaps with barrier & b=0 MMAs)
        const uint32_t u0_0 = v0 ? __ldg(p0 + tig) : 0u;
        const uint32_t u1_0 = v0 ? __ldg(p0 + 4 + tig) : 0u;
        const uint32_t u2_0 = v0 ? __ldg(p0 + 8) : 0u;
        const uint32_t u0_1 = v1 ? __ldg(p1 + tig) : 0u;
        const uint32_t u1_1 = v1 ? __ldg(p1 + 4 + tig) : 0u;
        const uint32_t u2_1 = v1 ? __ldg(p1 + 8) : 0u;

        const uint32_t q1_lo_0 = v0 ? __ldg(p0 + 9 + tig) : 0u;
        const uint32_t q1_hi_0 = v0 ? __ldg(p0 + 13 + tig) : 0u;
        const uint32_t q1_lo_1 = v1 ? __ldg(p1 + 9 + tig) : 0u;
        const uint32_t q1_hi_1 = v1 ? __ldg(p1 + 13 + tig) : 0u;
        p0 += 17;
        p1 += 17;

        __syncthreads();

        // Unpack b=0 scales & quants via warp shuffle + PRMT
        const float dw0_0 = __half2float(__ushort_as_half((uint16_t) (__shfl_sync(0xffffffffu, u0_0, g4) & 0xFFFFu)));
        const float dw1_0 = __half2float(__ushort_as_half((uint16_t) (__shfl_sync(0xffffffffu, u0_1, g4) & 0xFFFFu)));
        const float dw0_1 = __half2float(__ushort_as_half((uint16_t) (u2_0 >> 16)));
        const float dw1_1 = __half2float(__ushort_as_half((uint16_t) (u2_1 >> 16)));

        const uint32_t u0_0_sh = __shfl_down_sync(0xffffffffu, u0_0, 1);
        const uint32_t u1_0_g4 = __shfl_sync(0xffffffffu, u1_0, g4);
        const uint32_t u1_0_sh = __shfl_down_sync(0xffffffffu, u1_0, 1);
        const uint32_t a0_0 = __byte_perm(u0_0, (tig < 3) ? u0_0_sh : u1_0_g4, 0x5432);
        const uint32_t a2_0 = __byte_perm(u1_0, (tig < 3) ? u1_0_sh : u2_0, 0x5432);

        const uint32_t u0_1_sh = __shfl_down_sync(0xffffffffu, u0_1, 1);
        const uint32_t u1_1_g4 = __shfl_sync(0xffffffffu, u1_1, g4);
        const uint32_t u1_1_sh = __shfl_down_sync(0xffffffffu, u1_1, 1);
        const uint32_t a1_0 = __byte_perm(u0_1, (tig < 3) ? u0_1_sh : u1_1_g4, 0x5432);
        const uint32_t a3_0 = __byte_perm(u1_1, (tig < 3) ? u1_1_sh : u2_1, 0x5432);

        // Compute b=0 and b=1 (16 m16n8k32 MMAs per warp)
        run_b(cur, 0, a0_0, a1_0, a2_0, a3_0, dw0_0, dw1_0);
        run_b(cur, 1, q1_lo_0, q1_lo_1, q1_hi_0, q1_hi_1, dw0_1, dw1_1);

        __syncthreads();
    }

    // Coalesced float4 FP32 epilogue aliasing SMEM in 2 halves (64 tokens each -> 0 extra SMEM)
    const int row0_loc = wm * 16 + g;
    const int row1_loc = row0_loc + 8;
    const int r4 = tid & 15;     // 0..15 -> 4 contiguous output columns (float4)
    const int t_base = tid >> 4; // 0..15
    const int row_glob = m0 + r4 * 4;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int half_n0 = n0 + half * 64;
        if (half_n0 >= T) break;
        if (half == 1) __syncthreads();

        if (wn == half) {
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                smem.out[t0][row0_loc]     = acc[nt][0];
                smem.out[t0 + 1][row0_loc] = acc[nt][1];
                smem.out[t0][row1_loc]     = acc[nt][2];
                smem.out[t0 + 1][row1_loc] = acc[nt][3];
            }
        }
        __syncthreads();

        if (row_glob < N) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t_loc = t_base + it * 16;
                const int t_glob = half_n0 + t_loc;
                if (t_glob < T) {
                    const float4 val = *reinterpret_cast<const float4*>(&smem.out[t_loc][r4 * 4]);
                    float4* dst = reinterpret_cast<float4*>(Y + (size_t) t_glob * (size_t) ldy + (size_t) row_glob);
                    if (beta == 0.0f) {
                        *dst = val;
                    } else {
                        const float4 prev = *dst;
                        *dst = make_float4(fmaf(beta, prev.x, val.x), fmaf(beta, prev.y, val.y),
                                           fmaf(beta, prev.z, val.z), fmaf(beta, prev.w, val.w));
                    }
                }
            }
        }
    }
#else
    (void) weights_u32; (void) x_q; (void) x_d; (void) Y;
    (void) N; (void) T; (void) T_pad; (void) K; (void) ldy; (void) beta; (void) grid_m; (void) grid_n;
#endif
}

// Per-device lock-free availability + default-policy cache (0 = unknown, 1 = no, 2 = yes)
constexpr int kMaxDevs = 64;
std::atomic<int> g_avail[kMaxDevs];
std::atomic<int> g_default_on[kMaxDevs];
std::atomic<bool> g_logged{false};

int query_avail(int dev) {
    int v = g_avail[dev].load(std::memory_order_relaxed);
    if (v != 0) return v;
    int ok = 1;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        const int cc = strata::cc_major_of(major) * 10 + strata::cc_minor_of(minor);
        if (cc >= 80) {
            cudaFuncAttributes attr{};
            if (cudaFuncGetAttributes(&attr, dense_q8_tc_prefill_kernel) == cudaSuccess && attr.binaryVersion >= 80) {
                ok = 2;
            } else {
                (void) cudaGetLastError();
            }
        }
    } else {
        (void) cudaGetLastError();
    }
    g_avail[dev].store(ok, std::memory_order_relaxed);
    return ok;
}

int query_default_on(int dev) {
    int v = g_default_on[dev].load(std::memory_order_relaxed);
    if (v != 0) return v;
    int ok = 1;
    if (query_avail(dev) == 2) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            // Default ON for desktop Blackwell sm_120 only (explicitly exclude sm_121 Spark).
            if (strata::cc_major_of(major) == 12 && strata::cc_minor_of(minor) == 0) {
                ok = 2;
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    g_default_on[dev].store(ok, std::memory_order_relaxed);
    return ok;
}

bool launch_impl(State& st, const uint16_t* X_f16, const void* W_q8_0, float* Y, int64_t T, int64_t N, int64_t K,
                 int64_t ldy, float beta, void* stream) {
    if (T < 256 || N < 256 || K < 512) return false;
    if ((K & 63) != 0 || (N & 3) != 0) return false;
    if (ldy <= 0) ldy = N;
    if ((ldy & 3) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(X_f16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_q8_0) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(Y) & 15u) != 0u)) {
        return false;
    }
    if (T > 0x7fffffffLL - 128 || N > 0x7fffffffLL || K > 0x7fffffffLL || ldy > 0x7fffffffLL) return false;

    const int64_t T_pad = (T + 127ll) & ~127ll;
    const int nb32 = (int) (K >> 5);
    const size_t xq_bytes = (size_t) T * (size_t) K;
    const size_t xd_off = (xq_bytes + 255u) & ~(size_t) 255u;
    const size_t xd_bytes = (size_t) nb32 * (size_t) T_pad * sizeof(float);
    const size_t need = xd_off + xd_bytes;

    if (need > st.cap || st.buf == nullptr) {
        if (st.buf != nullptr) {
            (void) cudaFree(st.buf);
            st.buf = nullptr;
            st.cap = 0;
            st.cached_x = nullptr;
        }
        const size_t alloc = (need + 65535u) & ~(size_t) 65535u;
        if (cudaMalloc((void**) &st.buf, alloc) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        st.cap = alloc;
    }

    int8_t* x_q = reinterpret_cast<int8_t*>(st.buf);
    float* x_d = reinterpret_cast<float*>(st.buf + xd_off);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    const bool hit = st.reuse_enabled && st.cached_x == X_f16 && st.cached_T == T && st.cached_K == K;
    if (!hit) {
        const dim3 qgrid((unsigned) ((nb32 + 15) / 16), (unsigned) std::min<int64_t>(T_pad / 2, 65535ll));
        quantize_f16_to_planar_q8_kernel<<<qgrid, kThreads, 0, cs>>>(X_f16, x_q, x_d, T, T_pad, nb32);
        if (st.reuse_enabled) {
            st.cached_x = X_f16;
            st.cached_T = T;
            st.cached_K = K;
        } else {
            st.cached_x = nullptr;
        }
    }

    const int grid_m = (int) ((N + kBM - 1) / kBM);
    const int grid_n = (int) ((T + kBN - 1) / kBN);
    const int64_t total_ctas = (int64_t) grid_m * (int64_t) grid_n;
    if (total_ctas <= 0 || total_ctas > 0x7fffffffLL) return false;

    dense_q8_tc_prefill_kernel<<<(unsigned) total_ctas, kThreads, 0, cs>>>(
        reinterpret_cast<const uint32_t*>(W_q8_0), x_q, x_d, Y,
        (int) N, (int) T, (int) T_pad, (int) K, (int) ldy, beta, grid_m, grid_n);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

}  // namespace

State::~State() {
    if (buf != nullptr) {
        (void) cudaFree(buf);
        buf = nullptr;
    }
    cap = 0;
    cached_x = nullptr;
}

bool available() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    return query_avail(dev) == 2;
}

bool enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_Q8_TC");
        if (v == nullptr || v[0] == 0) return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    if (env == 1) return query_avail(dev) == 2;
    return query_default_on(dev) == 2;
}

bool gemm_f16_q8_0(State& st, const uint16_t* X_f16, const void* W_q8_0, float* Y, int64_t T, int64_t N, int64_t K,
                   int64_t ldy, float beta, void* stream) {
    if (!enabled()) return false;
    if (!launch_impl(st, X_f16, W_q8_0, Y, T, N, K, ldy, beta, stream)) return false;
    if (!g_logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "strata prefill: planar Q8_0 INT8 Tensor Core dense GEMM active "
                             "(STRATA_PF_Q8_TC=0 disables)\n");
    }
    return true;
}

bool gemm_f16_q8_0_direct(State& st, const uint16_t* X_f16, const void* W_q8_0, float* Y, int64_t T, int64_t N,
                          int64_t K, int64_t ldy, float beta, void* stream) {
    if (!available()) return false;
    return launch_impl(st, X_f16, W_q8_0, Y, T, N, K, ldy, beta, stream);
}

}  // namespace strata::prefill::dense_q8_tc
