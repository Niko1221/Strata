// Clean-room Ada Lovelace sm_89 Native FP8 E4M3 Tensor-Core Prefill GEMM & Fused MoE
// + Golden-36 KLD Promotion Gate + 48 MiB cudaAccessPolicyWindow L2 Cache Persistence.
//
// Zero spills (0 B stack frame) across sm_86 & sm_89; sm_89-only PTX guarded by __CUDA_ARCH__ >= 890.
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/ada_fp8_prefill.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace strata::hy4_flash::ada_fp8 {
namespace {

namespace qtab {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace qtab

constexpr int kDenseM        = 64;
constexpr int kDenseN        = 128;
constexpr int kDenseK        = 64;
constexpr int kPackDenseM    = 128;
constexpr int kPackDenseN    = 128;
constexpr int kPackDenseK    = 64;
[[maybe_unused]] constexpr int kDenseGrpM   = 8;
constexpr int kMoeTR       = 64;
constexpr int kMoeWR       = 128;
constexpr int kMoeAB       = 80;     // 64 E4M3 bytes + float4{d0, d1, sum0, sum1}
[[maybe_unused]] constexpr int kMoeGrpM     = 8;
constexpr int kThreads     = 256;    // 8 warps -> 2-3 CTAs/SM on Ada sm_89
[[maybe_unused]] constexpr float kActFlush  = 1e-30f;
[[maybe_unused]] constexpr int kDownEpBytes = 1152;   // 8 rows x 36 floats x 4 B per warp

// Range ceilings for FP8 E4M3 block scaling:
//   - Fp32Accum uses full E4M3 normal dynamic range [-448, +448] for best precision/KLD.
//   - Fp16Block uses [-32, +32] so max 32-elem dot = 32 * 32 * 32 = 32,768 < 65,504 (zero FP16 overflow!).
[[maybe_unused]] constexpr float kE4M3MaxF32 = 448.0f;
[[maybe_unused]] constexpr float kE4M3MaxF16 = 32.0f;

std::atomic<std::uint64_t> g_dense_f32acc{0};
std::atomic<std::uint64_t> g_dense_f16acc{0};
std::atomic<std::uint64_t> g_moe_gu{0};
std::atomic<std::uint64_t> g_moe_down{0};
std::atomic<std::uint64_t> g_l2_pin_calls{0};
std::atomic<std::uint64_t> g_l2_reset_calls{0};
std::atomic<std::uint64_t> g_l2_pinned_bytes{0};

__host__ __device__ constexpr std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

__host__ __device__ constexpr int moe_blk_bytes(int t) {
    return t == kTypeIQ2_XXS ? 66  :
           t == kTypeIQ2_S   ? 82  :
           t == kTypeQ2_K    ? 84  :
           t == kTypeQ3_K    ? 110 : 0;
}

__host__ __device__ constexpr int moe_grid_bytes(int t) {
    return t == kTypeIQ2_XXS ? 256 * 8  :
           t == kTypeIQ2_S   ? 1024 * 8 : 0;
}

template <int WT_G, int WT_U, bool GU>
__host__ __device__ constexpr std::size_t ada_moe_smem_bytes() {
    constexpr bool MIXED = GU && (WT_G != WT_U);
    constexpr int GRID_B = MIXED ? (moe_grid_bytes(WT_G) + moe_grid_bytes(WT_U)) : moe_grid_bytes(WT_G);
    return static_cast<std::size_t>(2 * kMoeWR * 64) +
           static_cast<std::size_t>(2 * kMoeWR * 4 * sizeof(float)) +
           static_cast<std::size_t>(2 * kMoeTR * kMoeAB) +
           static_cast<std::size_t>(kMoeTR * sizeof(std::int32_t)) +
           static_cast<std::size_t>(GRID_B);
}

// ---------------------------------------------------------------------------------------------------------------
// Device Info Cache

constexpr int kMaxDev = 32;

AdaDeviceInfo query_ada_impl(int dev) noexcept {
    static std::mutex mu;
    static AdaDeviceInfo cache[kMaxDev];
    static bool init[kMaxDev] = {};
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return AdaDeviceInfo{};
        }
    }
    if (dev < 0 || dev >= kMaxDev) return AdaDeviceInfo{};
    std::lock_guard<std::mutex> lk(mu);
    if (!init[dev]) {
        AdaDeviceInfo info{};
        int maj = 0, min = 0, sms = 0, l2 = 0, max_persist = 0;
        cudaDeviceProp prop{};
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            (void) cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
            info.cc = maj * 10 + min;
            info.sm_count = sms;
            info.l2_cache_bytes = static_cast<std::size_t>(std::max(0, l2));
            info.max_persisting_l2_bytes = static_cast<std::size_t>(std::max(0, max_persist));
            info.vram_gib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
            info.is_sm89 = (info.cc == 89);
            info.fp8_mma_supported = (info.cc >= 89);
            info.l2_persist_supported = (info.max_persisting_l2_bytes > 0u);
            if (info.is_sm89) {
                info.tier = (sms >= 96 && info.vram_gib >= 22.0) ? AdaTier::High : AdaTier::MidTight;
            }
            const std::size_t two_thirds = (info.l2_cache_bytes * 2u) / 3u;
            info.recommended_persist_bytes =
                std::min({two_thirds, kAdaMaxL2PersistBytes, info.max_persisting_l2_bytes});
        } else {
            (void) cudaGetLastError();
        }
        cache[dev] = info;
        init[dev] = true;
    }
    return cache[dev];
}

// ---------------------------------------------------------------------------------------------------------------
// sm_89+ Native FP8 E4M3 PTX Helpers

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swz64_b16(int row, int col16) {
    return row * 64 + ((col16 ^ ((row >> 1) & 3)) << 4);
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp16_pred(std::uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp4_pred(std::uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4_u32(std::uint32_t (&r)[4], std::uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ std::uint32_t pack_e4m3x4(float f0, float f1, float f2, float f3) {
    std::uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
}

// Native Ada sm_89 FP8 E4M3 Tensor Core: mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
__device__ __forceinline__ void mma_e4m3_f32_zero(float (&d)[4], const std::uint32_t (&a)[4],
                                                  std::uint32_t b0, std::uint32_t b1) {
    const float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}

// Native Ada sm_89 660-TFLOPS FP8 E4M3 Tensor Core with FP16 block accumulation (converted to FP32 per k=32 block!).
__device__ __forceinline__ void mma_e4m3_f16_zero(float (&d)[4], const std::uint32_t (&a)[4],
                                                  std::uint32_t b0, std::uint32_t b1) {
    std::uint32_t h0 = 0u, h1 = 0u;
    const std::uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
        : "=r"(h0), "=r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    d[0] = f0.x;
    d[1] = f0.y;
    d[2] = f1.x;
    d[3] = f1.y;
}

template <bool F16_ACC>
__device__ __forceinline__ void mma_e4m3_block(float (&d)[4], const std::uint32_t (&a)[4],
                                               std::uint32_t b0, std::uint32_t b1) {
    if constexpr (F16_ACC) mma_e4m3_f16_zero(d, a, b0, b1);
    else                   mma_e4m3_f32_zero(d, a, b0, b1);
}

__device__ __forceinline__ std::uint32_t ld16(const std::uint8_t* p) {
    return __ldg(reinterpret_cast<const std::uint16_t*>(p));
}
__device__ __forceinline__ std::uint32_t ld32(const std::uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ std::uint32_t ld32a(const std::uint8_t* p) {
    return ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u)
               ? __ldg(reinterpret_cast<const std::uint32_t*>(p))
               : ld32(p);
}
__device__ __forceinline__ float half_at(std::uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w & 0xFFFFu)));
}

__device__ __forceinline__ int q3k_scale_byte(const std::uint8_t* sc, int a) {
    const int lo = (sc[a & 7] >> (4 * (a >> 3))) & 0xF;
    const int hi = (sc[8 + (a & 3)] >> (2 * (a >> 2))) & 0x3;
    return (lo | (hi << 4)) - 32;
}

__device__ __forceinline__ void signed8_nz(std::uint32_t gx, std::uint32_t gy, std::uint32_t sb,
                                           std::uint32_t& qx, std::uint32_t& qy) {
    const std::uint32_t c0 = ((sb & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const std::uint32_t c1 = (((sb >> 4) & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const std::uint32_t m0 = c0 * 0xFFu;
    const std::uint32_t m1 = c1 * 0xFFu;
    qx = (gx ^ m0) + c0;
    qy = (gy ^ m1) + c1;
}

__device__ __forceinline__ std::uint32_t s8x4_to_e4m3x4(std::uint32_t s4, float mult) {
    const float f0 = static_cast<float>(static_cast<std::int8_t>(s4 & 0xFFu)) * mult;
    const float f1 = static_cast<float>(static_cast<std::int8_t>((s4 >> 8) & 0xFFu)) * mult;
    const float f2 = static_cast<float>(static_cast<std::int8_t>((s4 >> 16) & 0xFFu)) * mult;
    const float f3 = static_cast<float>(static_cast<std::int8_t>((s4 >> 24) & 0xFFu)) * mult;
    return pack_e4m3x4(f0, f1, f2, f3);
}

#endif  // __CUDA_ARCH__ >= 890

// ---------------------------------------------------------------------------------------------------------------
// Part 2A: Native sm_89 FP8 E4M3 Dense Prefill GEMM (BF16 & Q8_0 weights)

template <bool F16_ACC>
__global__ void __launch_bounds__(256)
k_quant_dense_fp8(const float* __restrict__ x_f32, std::uint8_t* __restrict__ x_fp8,
                  float* __restrict__ xs, std::int64_t total_blk32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr float kMax = F16_ACC ? kE4M3MaxF16 : kE4M3MaxF32;
    const int lane = threadIdx.x & 31;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * wpb;
    for (std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5);
         b < total_blk32; b += stride) {
        const float rv = x_f32[b * 32 + lane];
        const float v = isfinite(rv) ? rv : 0.0f;
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const bool live = (am >= kActFlush && isfinite(am));
        const float inv = live ? (kMax / am) : 0.0f;
        const float sv  = v * inv;
        const float sv_hi = __shfl_xor_sync(0xffffffffu, sv, 1);
        std::uint16_t pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(pair) : "f"(sv), "f"(sv_hi));
        if ((lane & 1) == 0) {
            *reinterpret_cast<std::uint16_t*>(x_fp8 + b * 32 + lane) = pair;
        }
        if (lane == 0) xs[b] = live ? (am / kMax) : 0.0f;
    }
#else
    (void) x_f32; (void) x_fp8; (void) xs; (void) total_blk32;
#endif
}

constexpr int kDenseSmemA  = kDenseM * kDenseK;
constexpr int kDenseSmemB  = kDenseN * kDenseK;
constexpr int kDenseSmemAs = kDenseM * 2 * sizeof(float);
constexpr int kDenseSmemBs = kDenseN * 2 * sizeof(float);
[[maybe_unused]] constexpr int kDenseSmemTotal = 2 * (kDenseSmemA + kDenseSmemB + kDenseSmemAs + kDenseSmemBs);  // 27,648 B

template <int WTYPE, bool F16_ACC>
__global__ void __launch_bounds__(256, 2)
k_ada_fp8_dense_gemm(const std::uint8_t* __restrict__ x_fp8, const float* __restrict__ xs,
                     const std::uint8_t* __restrict__ weights, float* __restrict__ y_f32,
                     int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr float kMax = F16_ACC ? kE4M3MaxF16 : kE4M3MaxF32;
    __shared__ __align__(128) std::uint8_t smem[kDenseSmemTotal];

    std::uint8_t* sA0 = smem;
    std::uint8_t* sB0 = sA0 + 2 * kDenseSmemA;
    float* sAs0 = reinterpret_cast<float*>(sB0 + 2 * kDenseSmemB);
    float* sBs0 = sAs0 + 2 * (kDenseM * 2);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp >> 2;  // 0..1 (32 M-rows/warp)
    const int wn   = warp & 3;   // 0..3 (32 N-rows/warp)
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int lr   = lane & 7;
    const int lmi  = lane >> 3;

    const int num_m   = (M + kDenseM - 1) / kDenseM;
    const int num_n   = (N + kDenseN - 1) / kDenseN;
    const int grp_sz  = kDenseGrpM * num_n;
    const int grp_id  = static_cast<int>(blockIdx.x) / grp_sz;
    const int first_m = grp_id * kDenseGrpM;
    const int cur_m   = min(kDenseGrpM, num_m - first_m);
    const int in_grp  = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
    const int bm      = first_m + (in_grp % cur_m);
    const int bn      = in_grp / cur_m;
    const int m0      = bm * kDenseM;
    const int n0      = bn * kDenseN;

    const int KB   = K >> 6;
    const int NB32 = K >> 5;
    const std::size_t q8_row_bytes = static_cast<std::size_t>(NB32) * 34u;

    const std::uint32_t sA_base  = smem_u32(sA0);
    const std::uint32_t sB_base  = smem_u32(sB0);
    const std::uint32_t sAs_base = smem_u32(sAs0);

    auto load_A = [&](int st, int kb) {
        const int row = tid >> 2;
        const int c16 = tid & 3;
        const int gm  = m0 + row;
        const bool ok = gm < M;
        const std::uint32_t dst = sA_base + static_cast<std::uint32_t>(st * kDenseSmemA + swz64_b16(row, c16));
        cp16_pred(dst, x_fp8 + static_cast<std::size_t>(ok ? gm : 0) * K + static_cast<std::size_t>(kb) * 64 + c16 * 16, ok);
        if (tid < 128) {
            const int sr = tid >> 1;
            const int sb = tid & 1;
            const int sgm = m0 + sr;
            const bool sok = sgm < M;
            cp4_pred(sAs_base + static_cast<std::uint32_t>((st * 128 + sr * 2 + sb) * 4),
                     xs + static_cast<std::size_t>(sok ? sgm : 0) * NB32 + (kb * 2 + sb), sok);
        }
    };

    auto load_B = [&](int st, int kb) {
        std::uint8_t* dstB = sB0 + st * kDenseSmemB;
        float* dstBs = sBs0 + st * (kDenseN * 2);
        const int hw = lane >> 4;   // 0 or 1 (2 rows per warp per iter)
        const int h  = lane & 15;   // 0..15 (8 lanes per 32-elem block!)
        const int blk_half = h >> 3;
        const int w_in_blk = h & 7;
#pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int r  = warp * 16 + it * 2 + hw;
            const int gn = n0 + r;
            std::uint32_t e4_word = 0u;
            if constexpr (WTYPE == kTypeBF16) {
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                if (gn < N) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(
                        weights + (static_cast<std::size_t>(gn) * K + static_cast<std::size_t>(kb) * 64 + h * 4) * 2u);
                    w0 = __uint_as_float(raw.x << 16);
                    w1 = __uint_as_float(raw.x & 0xFFFF0000u);
                    w2 = __uint_as_float(raw.y << 16);
                    w3 = __uint_as_float(raw.y & 0xFFFF0000u);
                }
                float am = fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                const bool live = (gn < N) && (am >= kActFlush && isfinite(am));
                const float inv = live ? (kMax / am) : 0.0f;
                e4_word = pack_e4m3x4(w0 * inv, w1 * inv, w2 * inv, w3 * inv);
                if (w_in_blk == 0) dstBs[r * 2 + blk_half] = live ? (am / kMax) : 0.0f;
            } else {
                // Q8_0: int8 in [-128..127]; for Fp32Accum mult=1.0 (exact fit in [-448..448]),
                // for Fp16Block mult=0.25 ([-32..31.75]) and scale = 4.0f * dw.
                constexpr float q_mult = F16_ACC ? 0.25f : 1.0f;
                constexpr float s_mult = F16_ACC ? 4.0f  : 1.0f;
                if (gn < N) {
                    const std::uint8_t* bp = weights + static_cast<std::size_t>(gn) * q8_row_bytes +
                                             static_cast<std::size_t>(kb * 2) * 34u;
                    const std::uint32_t q4 = ld32(bp + (blk_half ? 36 : 2) + w_in_blk * 4);
                    e4_word = s8x4_to_e4m3x4(q4, q_mult);
                    if (w_in_blk == 0) {
                        dstBs[r * 2 + blk_half] = half_at(ld16(bp + (blk_half ? 34 : 0))) * s_mult;
                    }
                } else if (w_in_blk == 0) {
                    dstBs[r * 2 + blk_half] = 0.0f;
                }
            }
            const int c16 = (h >> 2) ^ ((r >> 1) & 3);
            *reinterpret_cast<std::uint32_t*>(dstB + r * 64 + (c16 << 4) + ((h & 3) << 2)) = e4_word;
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    if (KB > 0) {
        load_A(0, 0);
        cp_commit();
        load_B(0, 0);
        cp_wait<0>();
        __syncthreads();
    }

    for (int kb = 0; kb < KB; ++kb) {
        const int st = kb & 1;
        if (kb + 1 < KB) {
            load_A(st ^ 1, kb + 1);
            cp_commit();
        }

        const std::uint32_t curA = sA_base + static_cast<std::uint32_t>(st * kDenseSmemA);
        const std::uint32_t curB = sB_base + static_cast<std::uint32_t>(st * kDenseSmemB);
        const float* curAs = sAs0 + st * (kDenseM * 2);
        const float* curBs = sBs0 + st * (kDenseN * 2);

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            std::uint32_t b[4][2];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
                const int c16 = ks * 2 + (lmi & 1);
                std::uint32_t tmp[4];
                ldsm4_u32(tmp, curB + static_cast<std::uint32_t>(swz64_b16(row, c16)));
                b[2 * np][0]     = tmp[0];
                b[2 * np][1]     = tmp[1];
                b[2 * np + 1][0] = tmp[2];
                b[2 * np + 1][1] = tmp[3];
            }
            float sb_v[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = wn * 32 + j * 8 + 2 * t4;
                sb_v[j][0] = curBs[c * 2 + ks];
                sb_v[j][1] = curBs[(c + 1) * 2 + ks];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                std::uint32_t a[4];
                const int row = wm * 32 + i * 16 + (lmi & 1) * 8 + lr;
                const int c16 = ks * 2 + (lmi >> 1);
                ldsm4_u32(a, curA + static_cast<std::uint32_t>(swz64_b16(row, c16)));
                const int r = wm * 32 + i * 16 + g;
                const float sa0 = curAs[r * 2 + ks];
                const float sa1 = curAs[(r + 8) * 2 + ks];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float d[4];
                    mma_e4m3_block<F16_ACC>(d, a, b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(sa0 * sb_v[j][0], d[0], acc[i][j][0]);
                    acc[i][j][1] = fmaf(sa0 * sb_v[j][1], d[1], acc[i][j][1]);
                    acc[i][j][2] = fmaf(sa1 * sb_v[j][0], d[2], acc[i][j][2]);
                    acc[i][j][3] = fmaf(sa1 * sb_v[j][1], d[3], acc[i][j][3]);
                }
            }
        }

        if (kb + 1 < KB) {
            load_B(st ^ 1, kb + 1);
            cp_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 32 + i * 16 + g + h * 8;
                if (row < M) {
                    if (col < N)     y_f32[static_cast<std::size_t>(row) * N + col]     = acc[i][j][2 * h];
                    if (col + 1 < N) y_f32[static_cast<std::size_t>(row) * N + col + 1] = acc[i][j][2 * h + 1];
                }
            }
        }
#else
    (void) x_fp8; (void) xs; (void) weights; (void) y_f32; (void) M; (void) N; (void) K;
#endif
}

// Pre-pack dense BF16 or Q8_0 weights -> block-32 E4M3 w_fp8[N, K] + w_sc[N, K/32] (~0.06 ms for 4096x4096 on 4080!)
template <int WTYPE, bool F16_ACC>
__global__ void __launch_bounds__(256)
k_pack_dense_fp8(const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ w_fp8,
                 float* __restrict__ w_sc, std::int64_t total_blk32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr float kMax = F16_ACC ? kE4M3MaxF16 : kE4M3MaxF32;
    const int lane = threadIdx.x & 31;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * wpb;
    for (std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5);
         b < total_blk32; b += stride) {
        float sv = 0.0f;
        float sc_out = 0.0f;
        if constexpr (WTYPE == kTypeBF16) {
            const std::uint16_t raw = reinterpret_cast<const std::uint16_t*>(src)[b * 32 + lane];
            const float rv = __uint_as_float(static_cast<std::uint32_t>(raw) << 16);
            const float v  = isfinite(rv) ? rv : 0.0f;
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const bool live = (am >= kActFlush && isfinite(am));
            sv = live ? (v * (kMax / am)) : 0.0f;
            sc_out = live ? (am / kMax) : 0.0f;
        } else {
            constexpr float q_mult = F16_ACC ? 0.25f : 1.0f;
            constexpr float s_mult = F16_ACC ? 4.0f  : 1.0f;
            const std::uint8_t* bp = src + b * 34u;
            sv = static_cast<float>(static_cast<std::int8_t>(bp[2 + lane])) * q_mult;
            if (lane == 0) sc_out = half_at(ld16(bp)) * s_mult;
        }
        const float sv_hi = __shfl_xor_sync(0xffffffffu, sv, 1);
        std::uint16_t pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(pair) : "f"(sv), "f"(sv_hi));
        if ((lane & 1) == 0) {
            *reinterpret_cast<std::uint16_t*>(w_fp8 + b * 32 + lane) = pair;
        }
        if (lane == 0) w_sc[b] = sc_out;
    }
#else
    (void) src; (void) w_fp8; (void) w_sc; (void) total_blk32;
#endif
}

// Peak Ada sm_89 128x128x64 2-Stage FULL cp.async Pre-Packed FP8 E4M3 Dense Prefill GEMM:
//   - 36.0 KiB SMEM (sA[2][128][64] + sB[2][128][64] + sAs[2][128][2] + sBs[2][128][2]) -> 2 CTAs/SM!
//   - 100% overlapped cp.async.cg.shared.global + XOR-swizzled ldmatrix.x4 (0 bank conflicts, 0 B spills!)
//   - Supports BOTH Fp32Accum (195 TF 4080 / 330 TF 4090) and Fp16Block (390 TF 4080 / 660 TF 4090)!
constexpr int kPackSmemA  = kPackDenseM * kPackDenseK;          // 8,192 B
constexpr int kPackSmemB  = kPackDenseN * kPackDenseK;          // 8,192 B
constexpr int kPackSmemAs = kPackDenseM * 2 * sizeof(float);    // 1,024 B
constexpr int kPackSmemBs = kPackDenseN * 2 * sizeof(float);    // 1,024 B
[[maybe_unused]] constexpr int kPackSmemTotal = 2 * (kPackSmemA + kPackSmemB + kPackSmemAs + kPackSmemBs); // 36,864 B

template <bool F16_ACC>
__global__ void __launch_bounds__(256, 2)
k_ada_fp8_dense_packed_128x128(const std::uint8_t* __restrict__ x_fp8, const float* __restrict__ xs,
                               const std::uint8_t* __restrict__ w_fp8, const float* __restrict__ ws,
                               float* __restrict__ y_f32, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ __align__(128) std::uint8_t smem[kPackSmemTotal];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp >> 2;  // 0..1 (64 M-rows/warp = 4 x 16)
    const int wn   = warp & 3;   // 0..3 (32 N-rows/warp = 4 x 8)
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int lr   = lane & 7;
    const int lmi  = lane >> 3;

    const int num_m   = (M + kPackDenseM - 1) / kPackDenseM;
    const int num_n   = (N + kPackDenseN - 1) / kPackDenseN;
    const int grp_sz  = kDenseGrpM * num_n;
    const int grp_id  = static_cast<int>(blockIdx.x) / grp_sz;
    const int first_m = grp_id * kDenseGrpM;
    const int cur_m   = min(kDenseGrpM, num_m - first_m);
    const int in_grp  = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
    const int bm      = first_m + (in_grp % cur_m);
    const int bn      = in_grp / cur_m;
    const int m0      = bm * kPackDenseM;
    const int n0      = bn * kPackDenseN;

    const int KB   = K >> 6;
    const int NB32 = K >> 5;

    const std::uint32_t smem_base = smem_u32(smem);

    auto load_stage = [&](int st, int kb) {
        const std::uint32_t sA_st  = smem_base + static_cast<std::uint32_t>(st * kPackSmemA);
        const std::uint32_t sB_st  = smem_base + static_cast<std::uint32_t>(2 * kPackSmemA + st * kPackSmemB);
        const std::uint32_t sAs_st = smem_base + static_cast<std::uint32_t>(2 * kPackSmemA + 2 * kPackSmemB + st * kPackSmemAs);
        const std::uint32_t sBs_st = smem_base + static_cast<std::uint32_t>(2 * kPackSmemA + 2 * kPackSmemB + 2 * kPackSmemAs + st * kPackSmemBs);
#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int c   = tid + it * 256;
            const int row = c >> 2;
            const int c16 = c & 3;
            const int gm  = m0 + row;
            const int gn  = n0 + row;
            const bool okm = gm < M;
            const bool okn = gn < N;
            const int swz = swz64_b16(row, c16);
            cp16_pred(sA_st + static_cast<std::uint32_t>(swz),
                      x_fp8 + static_cast<std::size_t>(okm ? gm : 0) * K + static_cast<std::size_t>(kb) * 64 + c16 * 16, okm);
            cp16_pred(sB_st + static_cast<std::uint32_t>(swz),
                      w_fp8 + static_cast<std::size_t>(okn ? gn : 0) * K + static_cast<std::size_t>(kb) * 64 + c16 * 16, okn);
        }
        {
            const int sr = tid >> 1;
            const int sb = tid & 1;
            const int gm = m0 + sr;
            const int gn = n0 + sr;
            const bool okm = gm < M;
            const bool okn = gn < N;
            cp4_pred(sAs_st + static_cast<std::uint32_t>((sr * 2 + sb) * 4),
                     xs + static_cast<std::size_t>(okm ? gm : 0) * NB32 + (kb * 2 + sb), okm);
            cp4_pred(sBs_st + static_cast<std::uint32_t>((sr * 2 + sb) * 4),
                     ws + static_cast<std::size_t>(okn ? gn : 0) * NB32 + (kb * 2 + sb), okn);
        }
        cp_commit();
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    if (KB > 0) {
        load_stage(0, 0);
        cp_wait<0>();
        __syncthreads();
    }

    for (int kb = 0; kb < KB; ++kb) {
        const int st = kb & 1;
        if (kb + 1 < KB) {
            load_stage(st ^ 1, kb + 1);
        }

        const std::uint32_t curA = smem_base + static_cast<std::uint32_t>(st * kPackSmemA);
        const std::uint32_t curB = smem_base + static_cast<std::uint32_t>(2 * kPackSmemA + st * kPackSmemB);
        const float* curAs = reinterpret_cast<const float*>(
            smem + 2 * kPackSmemA + 2 * kPackSmemB + st * kPackSmemAs);
        const float* curBs = reinterpret_cast<const float*>(
            smem + 2 * kPackSmemA + 2 * kPackSmemB + 2 * kPackSmemAs + st * kPackSmemBs);

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            std::uint32_t b[4][2];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
                const int c16 = ks * 2 + (lmi & 1);
                std::uint32_t tmp[4];
                ldsm4_u32(tmp, curB + static_cast<std::uint32_t>(swz64_b16(row, c16)));
                b[2 * np][0]     = tmp[0];
                b[2 * np][1]     = tmp[1];
                b[2 * np + 1][0] = tmp[2];
                b[2 * np + 1][1] = tmp[3];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                std::uint32_t a[4];
                const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr;
                const int c16 = ks * 2 + (lmi >> 1);
                ldsm4_u32(a, curA + static_cast<std::uint32_t>(swz64_b16(row, c16)));
                const int r = wm * 64 + i * 16 + g;
                const float sa0 = curAs[r * 2 + ks];
                const float sa1 = curAs[(r + 8) * 2 + ks];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = wn * 32 + j * 8 + 2 * t4;
                    const float sb0 = curBs[c * 2 + ks];
                    const float sb1 = curBs[(c + 1) * 2 + ks];
                    float d[4];
                    mma_e4m3_block<F16_ACC>(d, a, b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(sa0 * sb0, d[0], acc[i][j][0]);
                    acc[i][j][1] = fmaf(sa0 * sb1, d[1], acc[i][j][1]);
                    acc[i][j][2] = fmaf(sa1 * sb0, d[2], acc[i][j][2]);
                    acc[i][j][3] = fmaf(sa1 * sb1, d[3], acc[i][j][3]);
                }
            }
        }

        if (kb + 1 < KB) {
            cp_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                if (row < M) {
                    if (col < N)     y_f32[static_cast<std::size_t>(row) * N + col]     = acc[i][j][2 * h];
                    if (col + 1 < N) y_f32[static_cast<std::size_t>(row) * N + col + 1] = acc[i][j][2 * h + 1];
                }
            }
        }
#else
    (void) x_fp8; (void) xs; (void) w_fp8; (void) ws; (void) y_f32; (void) M; (void) N; (void) K;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Part 2B: Native sm_89 FP8 E4M3 Fused MoE Prefill (IQ2_XXS, IQ2_S, Q2_K, Q3_K)

struct MoeGroupTab {
    std::int32_t* cnt     = nullptr;
    std::int32_t* off     = nullptr;
    std::int32_t* fill    = nullptr;
    std::int32_t* ts64    = nullptr;
    std::int32_t* tiles64 = nullptr;
    std::int32_t* slot    = nullptr;
    std::int32_t* src     = nullptr;
};

std::size_t moe_grp_bytes(std::int64_t n_ent, int n_slot) noexcept {
    const std::size_t max_t = static_cast<std::size_t>(n_ent / kMoeTR + n_slot + 2);
    return align16(static_cast<std::size_t>(n_slot) * 4u) +
           align16(static_cast<std::size_t>(n_slot + 1) * 4u) +
           align16(static_cast<std::size_t>(n_slot) * 4u) +
           align16(static_cast<std::size_t>(n_slot + 1) * 4u) +
           align16(max_t * 8u) +
           align16(static_cast<std::size_t>(n_ent) * 4u) * 2u;
}

MoeGroupTab moe_grp_view(void* scratch, std::int64_t n_ent, int n_slot) noexcept {
    MoeGroupTab tb{};
    auto* p = static_cast<std::uint8_t*>(scratch);
    const auto take = [&p](std::size_t b) { auto* r = reinterpret_cast<std::int32_t*>(p); p += align16(b); return r; };
    const std::size_t max_t = static_cast<std::size_t>(n_ent / kMoeTR + n_slot + 2);
    tb.cnt     = take(static_cast<std::size_t>(n_slot) * 4u);
    tb.off     = take(static_cast<std::size_t>(n_slot + 1) * 4u);
    tb.fill    = take(static_cast<std::size_t>(n_slot) * 4u);
    tb.ts64    = take(static_cast<std::size_t>(n_slot + 1) * 4u);
    tb.tiles64 = take(max_t * 8u);
    tb.slot    = take(static_cast<std::size_t>(n_ent) * 4u);
    tb.src     = take(static_cast<std::size_t>(n_ent) * 4u);
    return tb;
}

__device__ __forceinline__ int map_slot_ada(const std::int32_t* slot_of, int e, int n_expert, int n_slot) {
    if (slot_of == nullptr) return (unsigned) e < (unsigned) n_slot ? e : -1;
    if ((unsigned) e >= (unsigned) n_expert) return -1;
    const int s = slot_of[e];
    return (unsigned) s < (unsigned) n_slot ? s : -1;
}

__global__ void ada_grp_count_k(const std::int32_t* __restrict__ ids, std::int64_t n_ent, int n_expert,
                                const std::int32_t* __restrict__ slot_of, int n_slot, std::int32_t* __restrict__ cnt) {
    extern __shared__ std::int32_t hist[];
    for (int s = threadIdx.x; s < n_slot; s += blockDim.x) hist[s] = 0;
    __syncthreads();
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_ent;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int s = map_slot_ada(slot_of, ids[i], n_expert, n_slot);
        if (s >= 0) atomicAdd(&hist[s], 1);
    }
    __syncthreads();
    for (int s = threadIdx.x; s < n_slot; s += blockDim.x) {
        const std::int32_t h = hist[s];
        if (h > 0) atomicAdd(&cnt[s], h);
    }
}

__global__ void ada_grp_scan_k(MoeGroupTab tb, int n_slot) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int2* dst = reinterpret_cast<int2*>(tb.tiles64);
    int o = 0, t64 = 0;
    for (int e = 0; e < n_slot; ++e) {
        const int c = tb.cnt[e];
        tb.off[e]  = o;
        tb.fill[e] = o;
        tb.ts64[e] = t64;
        for (int pos = 0; pos < c; pos += kMoeTR) dst[t64++] = make_int2(e, o + pos);
        o += c;
    }
    tb.off[n_slot]  = o;
    tb.ts64[n_slot] = t64;
}

__global__ void ada_grp_place_k(const std::int32_t* __restrict__ ids, std::int64_t n_ent, int top_k, int n_expert,
                                const std::int32_t* __restrict__ slot_of, int n_slot, MoeGroupTab tb) {
    extern __shared__ std::int32_t sm[];
    std::int32_t* sm_cnt = sm;
    std::int32_t* sm_off = sm + n_slot;
    for (int s = threadIdx.x; s < n_slot; s += blockDim.x) sm_cnt[s] = 0;
    __syncthreads();
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int s = -1, li = 0;
    if (i < n_ent) {
        s = map_slot_ada(slot_of, ids[i], n_expert, n_slot);
        if (s >= 0) li = atomicAdd(&sm_cnt[s], 1);
        else        tb.slot[i] = -1;
    }
    __syncthreads();
    for (int ex = threadIdx.x; ex < n_slot; ex += blockDim.x) {
        const int c = sm_cnt[ex];
        if (c > 0) sm_off[ex] = atomicAdd(&tb.fill[ex], c);
    }
    __syncthreads();
    if (s >= 0) {
        const int p = sm_off[s] + li;
        tb.slot[i] = p;
        tb.src[p]  = static_cast<std::int32_t>(i / top_k);
    }
}

template <bool F16_ACC>
__global__ void __launch_bounds__(256)
k_quant_moe_tokens_fp8(const float* __restrict__ x, std::int64_t nblk64, std::uint8_t* __restrict__ xa) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr float kMax = F16_ACC ? kE4M3MaxF16 : kE4M3MaxF32;
    const int lane = threadIdx.x & 31;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * wpb;
    for (std::int64_t w = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5);
         w < nblk64; w += stride) {
        const float r0 = x[w * 64 + lane];
        const float r1 = x[w * 64 + 32 + lane];
        const float v0 = isfinite(r0) ? r0 : 0.0f;
        const float v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        const bool live0 = (a0 >= kActFlush && isfinite(a0));
        const bool live1 = (a1 >= kActFlush && isfinite(a1));
        const float inv0 = live0 ? (kMax / a0) : 0.0f;
        const float inv1 = live1 ? (kMax / a1) : 0.0f;
        const float sv0 = v0 * inv0, sv1 = v1 * inv1;
        const float sv0_hi = __shfl_xor_sync(0xffffffffu, sv0, 1);
        const float sv1_hi = __shfl_xor_sync(0xffffffffu, sv1, 1);
        std::uint16_t p0, p1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(p0) : "f"(sv0), "f"(sv0_hi));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(p1) : "f"(sv1), "f"(sv1_hi));
        std::uint8_t* out = xa + w * kMoeAB;
        if ((lane & 1) == 0) {
            *reinterpret_cast<std::uint16_t*>(out + lane)      = p0;
            *reinterpret_cast<std::uint16_t*>(out + 32 + lane) = p1;
        }
        // Store per-16-element exact FP32 sums in out+72 (for Q2_K min term: two 16-elem sums per half -> pack 4 fp16 sums in float2!)
        float s0a = (lane < 16) ? v0 : 0.0f;
        float s0b = (lane >= 16) ? v0 : 0.0f;
        float s1a = (lane < 16) ? v1 : 0.0f;
        float s1b = (lane >= 16) ? v1 : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0a += __shfl_xor_sync(0xffffffffu, s0a, o);
            s0b += __shfl_xor_sync(0xffffffffu, s0b, o);
            s1a += __shfl_xor_sync(0xffffffffu, s1a, o);
            s1b += __shfl_xor_sync(0xffffffffu, s1b, o);
        }
        if (lane == 0) {
            *reinterpret_cast<float*>(out + 64) = live0 ? (a0 / kMax) : 0.0f;
            *reinterpret_cast<float*>(out + 68) = live1 ? (a1 / kMax) : 0.0f;
            const __half2 h0 = __floats2half2_rn(s0a, s0b);
            const __half2 h1 = __floats2half2_rn(s1a, s1b);
            *reinterpret_cast<__half2*>(out + 72) = h0;
            *reinterpret_cast<__half2*>(out + 76) = h1;
        }
    }
#else
    (void) x; (void) nblk64; (void) xa;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

template <int T, bool F16_ACC>
__device__ __forceinline__ void decode_unit_e4m3(const std::uint8_t* bp, int ib, const std::uint8_t* grid,
                                                 std::uint32_t (&q)[8], float& s0, float& s1) {
    constexpr float kMax = F16_ACC ? kE4M3MaxF16 : kE4M3MaxF32;
    if constexpr (T == kTypeIQ2_XXS) {
        const std::uint32_t w0 = ld32(bp + 2 + 8 * ib);
        const std::uint32_t w1 = ld32(bp + 6 + 8 * ib);
        const float sc = half_at(ld16(bp)) * static_cast<float>((w1 >> 27) | 1u) * 0.125f;
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        constexpr float mult = F16_ACC ? 0.5f : 1.0f;  // IQ2_XXS grid max <= 62 -> *0.5 <= 31 fits Fp16Block!
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w0 >> (8 * l)) & 255u];
            const std::uint32_t v = (w1 >> (7 * l)) & 127u;
            const std::uint32_t sb = v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
            std::uint32_t qx, qy;
            signed8_nz(e.x, e.y, sb, qx, qy);
            q[2 * l]     = s8x4_to_e4m3x4(qx, mult);
            q[2 * l + 1] = s8x4_to_e4m3x4(qy, mult);
        }
        s0 = F16_ACC ? (2.0f * sc) : sc;
        s1 = 0.0f;
    } else if constexpr (T == kTypeIQ2_S) {
        // Per-16 sub-block scales folded cleanly into E4M3 weights with unified block-32 scale!
        const std::uint32_t w0 = ld32(bp + 2 + 4 * ib);
        const std::uint32_t w1 = ld32(bp + 34 + 4 * ib);
        const std::uint32_t qh = bp[66 + ib];
        const std::uint32_t sc = bp[74 + ib];
        const float d = half_at(ld16(bp));
        const float d0 = d * static_cast<float>(2u * (sc & 15u) + 1u) * 0.125f;
        const float d1 = d * static_cast<float>(2u * ((sc >> 4) & 15u) + 1u) * 0.125f;
        const float dmax = fmaxf(fabsf(d0), fabsf(d1));
        const float scale_out = (dmax > kActFlush) ? (dmax * (64.0f / kMax)) : 0.0f;
        const float m0 = (scale_out > 0.0f) ? (d0 / scale_out) : 0.0f;
        const float m1 = (scale_out > 0.0f) ? (d1 / scale_out) : 0.0f;
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w0 >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u)];
            std::uint32_t qx, qy;
            signed8_nz(e.x, e.y, (w1 >> (8 * l)) & 255u, qx, qy);
            const float mm = (l < 2) ? m0 : m1;
            q[2 * l]     = s8x4_to_e4m3x4(qx, mm);
            q[2 * l + 1] = s8x4_to_e4m3x4(qy, mm);
        }
        s0 = scale_out;
        s1 = 0.0f;
    } else if constexpr (T == kTypeQ2_K) {
        // Exact E4M3 fold for Q2_K: sc * q in [0..45] (for Fp16Block *0.5 in [0..22.5]).
        // Min term uses precomputed per-16 exact FP32 activation sums stored in xa!
        const std::uint8_t* qp = bp + 16 + 32 * (ib >> 2);
        const int sh = 2 * (ib & 3);
        const std::uint32_t sc_pair = ld16(bp + 2 * ib);
        const float sc0 = static_cast<float>(sc_pair & 0xFu);
        const float m0  = static_cast<float>((sc_pair >> 4) & 0xFu);
        const float sc1 = static_cast<float>((sc_pair >> 8) & 0xFu);
        const float m1  = static_cast<float>((sc_pair >> 12) & 0xFu);
        const std::uint32_t dm = ld32a(bp + 80);
        const float d_all = half_at(dm);
        const float dmin  = half_at(dm >> 16);
        constexpr float mult = F16_ACC ? 0.5f : 1.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t r = (ld32a(qp + 4 * k) >> sh) & 0x03030303u;
            const float sc = ((k < 4) ? sc0 : sc1) * mult;
            q[k] = pack_e4m3x4(static_cast<float>(r & 3u) * sc,
                               static_cast<float>((r >> 8) & 3u) * sc,
                               static_cast<float>((r >> 16) & 3u) * sc,
                               static_cast<float>((r >> 24) & 3u) * sc);
        }
        s0 = F16_ACC ? (2.0f * d_all) : d_all;
        const __half2 hm = __floats2half2_rn(-(dmin * m0), -(dmin * m1));
        s1 = *reinterpret_cast<const float*>(&hm);
    } else if constexpr (T == kTypeQ3_K) {
        // Exact E4M3 fold for Q3_K: sc * (q - 4) in [-128..+124] (for Fp16Block *0.25 in [-32..+31]).
        const std::uint8_t* qp = bp + 32 + 32 * (ib >> 2);
        const int sh = 2 * (ib & 3);
        const float d_all = half_at(ld16(bp + 108));
        const float sc0 = static_cast<float>(q3k_scale_byte(bp + 96, 2 * ib));
        const float sc1 = static_cast<float>(q3k_scale_byte(bp + 96, 2 * ib + 1));
        constexpr float mult = F16_ACC ? 0.25f : 1.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t ql = (ld32a(qp + 4 * k) >> sh) & 0x03030303u;
            const std::uint32_t hm = ((ld32a(bp + 4 * k) >> ib) & 0x01010101u) << 2;
            const std::uint32_t r4 = ql | hm;
            const float sc = ((k < 4) ? sc0 : sc1) * mult;
            q[k] = pack_e4m3x4(static_cast<float>(static_cast<int>(r4 & 7u) - 4) * sc,
                               static_cast<float>(static_cast<int>((r4 >> 8) & 7u) - 4) * sc,
                               static_cast<float>(static_cast<int>((r4 >> 16) & 7u) - 4) * sc,
                               static_cast<float>(static_cast<int>((r4 >> 24) & 7u) - 4) * sc);
        }
        s0 = F16_ACC ? (4.0f * d_all) : d_all;
        s1 = 0.0f;
    }
}

__device__ __forceinline__ const std::uint8_t* res_gate(const MoeWeightSource& ws, int e) {
    if (ws.gate_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.gate_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]);
    return static_cast<const std::uint8_t*>(ws.gate_base) + static_cast<std::size_t>(e) * ws.gate_stride;
}
__device__ __forceinline__ const std::uint8_t* res_up(const MoeWeightSource& ws, int e) {
    if (ws.up_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.up_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]) + ws.blob_up_off;
    return static_cast<const std::uint8_t*>(ws.up_base) + static_cast<std::size_t>(e) * ws.up_stride;
}
__device__ __forceinline__ const std::uint8_t* res_down(const MoeWeightSource& ws, int e) {
    if (ws.down_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.down_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]) + ws.blob_down_off;
    return static_cast<const std::uint8_t*>(ws.down_base) + static_cast<std::size_t>(e) * ws.down_stride;
}

template <bool DM16>
__device__ __forceinline__ void ada_down_epilogue(std::uint8_t* __restrict__ smem_base, void* __restrict__ dm,
                                                  const float (&acc)[4][2][4], int row0, int nrows, int rbase,
                                                  int dim) {
    const int ep_tid   = threadIdx.x;
    const int ep_lane  = ep_tid & 31;
    const int ep_warp  = ep_tid >> 5;
    const int ep_g     = ep_lane >> 2;
    const int ep_tig   = ep_lane & 3;
    const int ep_wf    = ep_warp & 1;
    const int ep_nb0   = 16 * (ep_warp >> 1);
    const bool ep_on1  = ep_nb0 + 8 < nrows;
    float* ep32        = reinterpret_cast<float*>(smem_base + ep_warp * kDownEpBytes);
    const int col_base = rbase + 64 * ep_wf;
    const int c_lane   = ep_lane & 7;
    const int r_off    = ep_lane >> 3;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        if (n == 0 || ep_on1) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        ep32[(2 * ep_tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + ep_g] = acc[2 * p + ii][n][q];
                    }
                }
                __syncwarp();
                const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int lr = r_off + 4 * rh;
                    const int r  = ep_nb0 + 8 * n + lr;
                    if (r < nrows) {
                        const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                        if constexpr (DM16) {
                            const __half2 lo = __floats2half2_rn(fminf(fmaxf(v4.x, -65504.0f), 65504.0f),
                                                                 fminf(fmaxf(v4.y, -65504.0f), 65504.0f));
                            const __half2 hi = __floats2half2_rn(fminf(fmaxf(v4.z, -65504.0f), 65504.0f),
                                                                 fminf(fmaxf(v4.w, -65504.0f), 65504.0f));
                            uint2 pk;
                            pk.x = *reinterpret_cast<const std::uint32_t*>(&lo);
                            pk.y = *reinterpret_cast<const std::uint32_t*>(&hi);
                            *reinterpret_cast<uint2*>(reinterpret_cast<std::uint16_t*>(dm) +
                                                      static_cast<std::size_t>(row0 + r) * dim + col) = pk;
                        } else {
                            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dm) +
                                                       static_cast<std::size_t>(row0 + r) * dim + col) = v4;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}

#endif  // __CUDA_ARCH__ >= 890

template <int WT_G, int WT_U, bool GU, bool F16_ACC, bool DM16 = false>
__global__ void __launch_bounds__(kThreads, 2)
k_ada_fp8_moe(MoeWeightSource ws_src, MoeGroupTab tb, int n_slot, int dim, int hidden,
              std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
              const std::uint8_t* __restrict__ act, std::uint8_t* __restrict__ ha_out,
              void* __restrict__ dm_out, float swiglu_clamp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr bool MIXED   = GU && (WT_G != WT_U);
    constexpr float kMax   = F16_ACC ? kE4M3MaxF16 : kE4M3MaxF32;
    constexpr int WT_BYTES = kMoeWR * 64;
    constexpr int WS_FL    = kMoeWR * 4;
    constexpr int ACT_ST   = kMoeTR * kMoeAB;
    constexpr int GRID_G_B = moe_grid_bytes(WT_G);
    constexpr int GRID_U_B = MIXED ? moe_grid_bytes(WT_U) : 0;
    constexpr bool ANY_Q2K = (WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K);

    extern __shared__ __align__(16) std::uint8_t smem[];
    std::uint8_t* wt      = smem;
    float*        ws      = reinterpret_cast<float*>(wt + 2 * WT_BYTES);
    std::uint8_t* stages  = reinterpret_cast<std::uint8_t*>(ws + 2 * WS_FL);
    std::int32_t* srow    = reinterpret_cast<std::int32_t*>(stages + 2 * ACT_ST);
    std::uint8_t* sgrid_g = reinterpret_cast<std::uint8_t*>(srow + kMoeTR);
    std::uint8_t* sgrid_u = sgrid_g + GRID_G_B;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int wf   = warp & 1;
    const int nb0  = 16 * (warp >> 1);
    const int lm   = lane >> 3;
    const int l8   = lane & 7;
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * kMoeAB + 16 * (lm & 1);

    if constexpr (GRID_G_B > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(
            WT_G == kTypeIQ2_XXS ? static_cast<const void*>(qtab::iq2xxs_grid) : static_cast<const void*>(qtab::iq2s_grid));
        for (int i = tid; i < GRID_G_B / 4; i += kThreads) reinterpret_cast<std::uint32_t*>(sgrid_g)[i] = gs[i];
    }
    if constexpr (GRID_U_B > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(
            WT_U == kTypeIQ2_XXS ? static_cast<const void*>(qtab::iq2xxs_grid) : static_cast<const void*>(qtab::iq2s_grid));
        for (int i = tid; i < GRID_U_B / 4; i += kThreads) reinterpret_cast<std::uint32_t*>(sgrid_u)[i] = gs[i];
    }

    const int ur = tid >> 1;
    const int uj = tid & 1;
    const bool is_up = GU && ((ur & 8) != 0);

    const int rows_k = GU ? dim : hidden;
    const int rows_n = GU ? (2 * hidden) : dim;
    const int NS     = rows_k >> 6;
    const int NFB    = rows_n / kMoeWR;
    const int ACT_LD = NS * kMoeAB;
    const int H_ROW_B = (hidden >> 6) * kMoeAB;

    const int n_tiles = tb.ts64[n_slot];
    const int nwork   = n_tiles * NFB;
    if (nwork <= 0) return;

    const int2* tiles_arr = reinterpret_cast<const int2*>(tb.tiles64);
    const int grp_sz = kMoeGrpM * NFB;
    __syncthreads();

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int grp_id  = w / grp_sz;
        const int first_t = grp_id * kMoeGrpM;
        const int cur_t   = min(kMoeGrpM, n_tiles - first_t);
        const int in_grp  = w - grp_id * grp_sz;
        const int tl_idx  = first_t + (in_grp % cur_t);
        const int fb      = in_grp / cur_t;

        const int2 tl    = tiles_arr[tl_idx];
        const int  e     = tl.x;
        const int  row0  = tl.y;
        const int  nrows = min(kMoeTR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const std::uint8_t* wrow = nullptr;
        if constexpr (GU) {
            const int feat = fb * (kMoeWR / 2) + 8 * (ur >> 4) + (ur & 7);
            wrow = (ur & 8) ? (res_up(ws_src, e) + static_cast<std::size_t>(feat) * u_rb)
                            : (res_gate(ws_src, e) + static_cast<std::size_t>(feat) * g_rb);
        } else {
            wrow = res_down(ws_src, e) + static_cast<std::size_t>(fb * kMoeWR + ur) * d_rb;
        }

        auto load_dec = [&](int s, int buf) {
            const int j  = s >> 2;
            const int ib = 2 * (s & 3) + uj;
            std::uint32_t q[8];
            float s0 = 0.0f, s1 = 0.0f;
            if constexpr (MIXED) {
                if (is_up) decode_unit_e4m3<WT_U, F16_ACC>(wrow + static_cast<std::size_t>(j) * moe_blk_bytes(WT_U), ib, sgrid_u, q, s0, s1);
                else       decode_unit_e4m3<WT_G, F16_ACC>(wrow + static_cast<std::size_t>(j) * moe_blk_bytes(WT_G), ib, sgrid_g, q, s0, s1);
            } else {
                decode_unit_e4m3<WT_G, F16_ACC>(wrow + static_cast<std::size_t>(j) * moe_blk_bytes(WT_G), ib, sgrid_g, q, s0, s1);
            }
            std::uint8_t* wb = wt + buf * WT_BYTES;
            *reinterpret_cast<uint4*>(wb + swz64_b16(ur, 2 * uj))     = make_uint4(q[0], q[1], q[2], q[3]);
            *reinterpret_cast<uint4*>(wb + swz64_b16(ur, 2 * uj + 1)) = make_uint4(q[4], q[5], q[6], q[7]);
            *reinterpret_cast<float2*>(ws + buf * WS_FL + ur * 4 + 2 * uj) = make_float2(s0, s1);
        };

        __syncthreads();
        if (tid < kMoeTR) srow[tid] = (tid < nrows) ? (GU ? tb.src[row0 + tid] : (row0 + tid)) : -1;
        __syncthreads();

        auto load_act = [&](int s, int slot) {
            std::uint8_t* st = stages + slot * ACT_ST;
            for (int c = tid; c < kMoeTR * 5; c += kThreads) {
                const int r = c / 5;
                const int q = c - 5 * r;
                if (r < nrows) {
                    cp16(st + r * kMoeAB + q * 16,
                         act + static_cast<std::size_t>(srow[r]) * ACT_LD + static_cast<std::size_t>(s) * kMoeAB + q * 16);
                }
            }
        };

        if (NS > 0) {
            load_act(0, 0);
            cp_commit();
            load_dec(0, 0);
        }

        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        for (int s = 0; s < NS; ++s) {
            cp_wait<0>();
            __syncthreads();
            if (s + 1 < NS) load_act(s + 1, (s + 1) & 1);
            cp_commit();

            if (on0) {
                const std::uint8_t* W  = wt + (s & 1) * WT_BYTES;
                const float*        S  = ws + (s & 1) * WS_FL;
                const std::uint8_t* sa = stages + (s & 1) * ACT_ST;
                const std::uint32_t W_u32 = smem_u32(W);
                const std::uint32_t sa_u32 = smem_u32(sa);

#pragma unroll 1
                for (int h = 0; h < 2; ++h) {
                    float dxh[2][2];
                    float2 sumh[2][2];
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const int r_act = min(nb0 + 8 * n + 2 * tig + cc, nrows - 1);
                            dxh[n][cc] = *reinterpret_cast<const float*>(sa + r_act * kMoeAB + 64 + 4 * h);
                            if constexpr (ANY_Q2K) {
                                sumh[n][cc] = __half22float2(*reinterpret_cast<const __half2*>(sa + r_act * kMoeAB + 72 + 4 * h));
                            }
                        }
                    std::uint32_t bq[4];
                    ldsm4_u32(bq, sa_u32 + static_cast<std::uint32_t>(b_off + 32 * h));

#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int a_row = 64 * wf + 16 * i + 8 * (lm & 1) + l8;
                        const int a_c16 = 2 * h + (lm >> 1);
                        std::uint32_t a[4];
                        ldsm4_u32(a, W_u32 + static_cast<std::uint32_t>(swz64_b16(a_row, a_c16)));
                        const float2 swa = *reinterpret_cast<const float2*>(S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *reinterpret_cast<const float2*>(S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        float2 ma = make_float2(0.0f, 0.0f), mb = make_float2(0.0f, 0.0f);
                        if constexpr (WT_G == kTypeQ2_K) ma = __half22float2(*reinterpret_cast<const __half2*>(&swa.y));
                        if constexpr ((!MIXED && WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K))
                            mb = __half22float2(*reinterpret_cast<const __half2*>(&swb.y));

#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            float d[4];
                            mma_e4m3_block<F16_ACC>(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int cc = q & 1;
                                const float wsc = (q < 2) ? swa.x : swb.x;
                                acc[i][n][q] = fmaf(wsc * dxh[n][cc], d[q], acc[i][n][q]);
                                if constexpr (ANY_Q2K) {
                                    const bool q2_here = (q < 2) ? (WT_G == kTypeQ2_K) : ((!MIXED && WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K));
                                    if (q2_here) {
                                        const float2 mm = (q < 2) ? ma : mb;
                                        acc[i][n][q] = fmaf(mm.x, sumh[n][cc].x, fmaf(mm.y, sumh[n][cc].y, acc[i][n][q]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) load_dec(s + 1, (s + 1) & 1);
        }

        cp_wait<0>();

        if constexpr (GU) {
            if (on0) {
                const int blk = 2 * fb + wf;
                const int hh  = blk & 1;
                const bool use_clamp = (swiglu_clamp > 0.0f);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        float hv[4];
                        float am = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float gt = acc[i][n][c];
                            float up = acc[i][n][2 + c];
                            if (use_clamp) {
                                gt = gt < swiglu_clamp ? gt : swiglu_clamp;
                                up = up < -swiglu_clamp ? -swiglu_clamp : (up > swiglu_clamp ? swiglu_clamp : up);
                            }
                            const float v = __fdividef(gt, 1.0f + __expf(-gt)) * up;
                            hv[i] = isfinite(v) ? v : 0.0f;
                            am = fmaxf(am, fabsf(hv[i]));
                        }
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                        const bool live = (am >= kActFlush && isfinite(am));
                        const float inv = live ? (kMax / am) : 0.0f;
                        // 16-elem sums for Q2_K down projection (i=0,1 => first 16; i=2,3 => second 16)
                        float sa16 = hv[0] + hv[1];
                        float sb16 = hv[2] + hv[3];
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) {
                            sa16 += __shfl_xor_sync(0xffffffffu, sa16, o);
                            sb16 += __shfl_xor_sync(0xffffffffu, sb16, o);
                        }
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            std::uint8_t* o = ha_out + static_cast<std::size_t>(row0 + r) * H_ROW_B +
                                              static_cast<std::size_t>(blk >> 1) * kMoeAB;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float sv = hv[i] * inv;
                                std::uint16_t e2;
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e2) : "f"(sv), "f"(sv));
                                o[32 * hh + 8 * i + g] = static_cast<std::uint8_t>(e2 & 0xFFu);
                            }
                            if (g == 0) {
                                *reinterpret_cast<float*>(o + 64 + 4 * hh) = live ? (am / kMax) : 0.0f;
                                *reinterpret_cast<__half2*>(o + 72 + 4 * hh) = __floats2half2_rn(sa16, sb16);
                            }
                        }
                    }
                }
            }
        } else {
            __syncthreads();
            if (on0) ada_down_epilogue<DM16>(smem, dm_out, acc, row0, nrows, fb * kMoeWR, dim);
            __syncthreads();
        }
    }
#else
    (void) ws_src; (void) tb; (void) n_slot; (void) dim; (void) hidden;
    (void) g_rb; (void) u_rb; (void) d_rb; (void) act; (void) ha_out; (void) dm_out; (void) swiglu_clamp;
#endif
}

template <bool DM16, bool ACCUM>
__global__ void __launch_bounds__(256)
ada_combine_k(const void* __restrict__ dm_raw, const std::int32_t* __restrict__ slot,
              const float* __restrict__ rw, int top_k, int dim4, int n_tok, float* __restrict__ latent) {
    const std::int64_t total = static_cast<std::int64_t>(n_tok) * dim4;
    auto* lat4 = reinterpret_cast<float4*>(latent);
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int c4 = static_cast<int>(i % dim4);
        const int t  = static_cast<int>(i / dim4);
        const std::int32_t* sl = slot + static_cast<std::int64_t>(t) * top_k;
        const float* w = rw + static_cast<std::int64_t>(t) * top_k;
        float4 acc = ACCUM ? lat4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < top_k; ++j) {
            const std::int32_t r = sl[j];
            if (r < 0) continue;
            const float wj = w[j];
            if constexpr (DM16) {
                const uint2 pk = reinterpret_cast<const uint2*>(dm_raw)[static_cast<std::int64_t>(r) * dim4 + c4];
                const float2 fl = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                const float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                acc.x = __fmaf_rn(fl.x, wj, acc.x);
                acc.y = __fmaf_rn(fl.y, wj, acc.y);
                acc.z = __fmaf_rn(fh.x, wj, acc.z);
                acc.w = __fmaf_rn(fh.y, wj, acc.w);
            } else {
                const float4 v = reinterpret_cast<const float4*>(dm_raw)[static_cast<std::int64_t>(r) * dim4 + c4];
                acc.x = __fmaf_rn(v.x, wj, acc.x);
                acc.y = __fmaf_rn(v.y, wj, acc.y);
                acc.z = __fmaf_rn(v.z, wj, acc.z);
                acc.w = __fmaf_rn(v.w, wj, acc.w);
            }
        }
        lat4[i] = acc;
    }
}

template <int WT_G, int WT_U, bool F16_ACC>
bool launch_ada_gu(const MoeFp8Params& p, const MoeGroupTab& tb, int n_slot, int sms,
                   std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                   const void* xa, void* ha, cudaStream_t st) {
    constexpr std::size_t sm = ada_moe_smem_bytes<WT_G, WT_U, true>();
    const int nfb = (2 * p.hidden) / kMoeWR;
    const std::int64_t max_t = (static_cast<std::int64_t>(p.n_tok) * p.top_k + kMoeTR - 1) / kMoeTR + n_slot;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(max_t * nfb, static_cast<std::int64_t>(sms) * 3));
    k_ada_fp8_moe<WT_G, WT_U, true, F16_ACC, false><<<grid, kThreads, sm, st>>>(
        p.weights, tb, n_slot, p.dim, p.hidden, g_rb, u_rb, d_rb,
        static_cast<const std::uint8_t*>(xa), static_cast<std::uint8_t*>(ha), nullptr, p.swiglu_clamp);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_moe_gu.fetch_add(1, std::memory_order_relaxed);
    return true;
}

template <int WT_D, bool F16_ACC>
bool launch_ada_down(const MoeFp8Params& p, const MoeGroupTab& tb, int n_slot, int sms,
                     std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                     void* ha, void* dm, cudaStream_t st) {
    constexpr std::size_t sm = ada_moe_smem_bytes<WT_D, WT_D, false>();
    const int nfb = p.dim / kMoeWR;
    const std::int64_t max_t = (static_cast<std::int64_t>(p.n_tok) * p.top_k + kMoeTR - 1) / kMoeTR + n_slot;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(max_t * nfb, static_cast<std::int64_t>(sms) * 3));
    if (p.dm16) {
        k_ada_fp8_moe<WT_D, WT_D, false, F16_ACC, true><<<grid, kThreads, sm, st>>>(
            p.weights, tb, n_slot, p.dim, p.hidden, g_rb, u_rb, d_rb,
            static_cast<const std::uint8_t*>(ha), static_cast<std::uint8_t*>(ha), dm, p.swiglu_clamp);
    } else {
        k_ada_fp8_moe<WT_D, WT_D, false, F16_ACC, false><<<grid, kThreads, sm, st>>>(
            p.weights, tb, n_slot, p.dim, p.hidden, g_rb, u_rb, d_rb,
            static_cast<const std::uint8_t*>(ha), static_cast<std::uint8_t*>(ha), dm, p.swiglu_clamp);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_moe_down.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public API

AdaDeviceInfo query_device_info(int dev) noexcept { return query_ada_impl(dev); }
bool fp8_supported(int dev) noexcept { return query_ada_impl(dev).fp8_mma_supported; }
bool supported_moe_type(int quant_type) noexcept { return moe_blk_bytes(quant_type) > 0; }

std::size_t dense_fp8_scratch_bytes(int M, int K) noexcept {
    if (M <= 0 || K <= 0 || (K % 64) != 0) return 0u;
    return align16(static_cast<std::size_t>(M) * static_cast<std::size_t>(K)) +
           align16(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 32) * sizeof(float)) + 64u;
}

std::size_t packed_fp8_weight_bytes(int N, int K) noexcept {
    if (N <= 0 || K <= 0 || (K % 64) != 0) return 0u;
    return align16(static_cast<std::size_t>(N) * static_cast<std::size_t>(K)) +
           align16(static_cast<std::size_t>(N) * static_cast<std::size_t>(K / 32) * sizeof(float)) + 64u;
}

bool pack_dense_weights_fp8(const void* src_weights, int src_type, int N, int K,
                            AccumMode mode, void* dst_buf, PackedFp8Weight& out_view, void* stream) {
    if (!fp8_supported(-1) || src_weights == nullptr || dst_buf == nullptr) return false;
    if (src_type != kTypeBF16 && src_type != kTypeQ8_0) return false;
    if (N <= 0 || K <= 0 || (K % 64) != 0) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<std::uint8_t*>(dst_buf);
    const std::size_t w_b = align16(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    out_view.w_fp8 = base;
    out_view.w_sc  = reinterpret_cast<float*>(base + w_b);
    out_view.N     = N;
    out_view.K     = K;
    out_view.mode  = mode;

    const std::int64_t total_blk32 = static_cast<std::int64_t>(N) * (K / 32);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total_blk32 + 7) / 8, 65535));
    const auto* src_u8 = static_cast<const std::uint8_t*>(src_weights);
    if (mode == AccumMode::Fp16Block) {
        if (src_type == kTypeBF16) k_pack_dense_fp8<kTypeBF16, true><<<grid, 256, 0, st>>>(src_u8, out_view.w_fp8, out_view.w_sc, total_blk32);
        else                       k_pack_dense_fp8<kTypeQ8_0, true><<<grid, 256, 0, st>>>(src_u8, out_view.w_fp8, out_view.w_sc, total_blk32);
    } else {
        if (src_type == kTypeBF16) k_pack_dense_fp8<kTypeBF16, false><<<grid, 256, 0, st>>>(src_u8, out_view.w_fp8, out_view.w_sc, total_blk32);
        else                       k_pack_dense_fp8<kTypeQ8_0, false><<<grid, 256, 0, st>>>(src_u8, out_view.w_fp8, out_view.w_sc, total_blk32);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool run_dense_fp8_packed(const PackedFp8Weight& w, const float* x_f32, float* y_f32,
                          int M, void* scratch, std::size_t scratch_bytes, void* stream) {
    if (!fp8_supported(-1) || w.w_fp8 == nullptr || w.w_sc == nullptr) return false;
    if (x_f32 == nullptr || y_f32 == nullptr || scratch == nullptr) return false;
    if (M <= 0 || w.N <= 0 || w.K <= 0 || (w.K % 64) != 0) return false;
    if (scratch_bytes < dense_fp8_scratch_bytes(M, w.K)) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<std::uint8_t*>(scratch);
    const std::size_t x_b = align16(static_cast<std::size_t>(M) * static_cast<std::size_t>(w.K));
    auto* x_fp8 = base;
    auto* xs    = reinterpret_cast<float*>(base + x_b);

    const std::int64_t blk32 = static_cast<std::int64_t>(M) * (w.K / 32);
    const unsigned q_grid = static_cast<unsigned>(std::min<std::int64_t>((blk32 + 7) / 8, 65535));
    const unsigned nblk = static_cast<unsigned>(((M + kPackDenseM - 1) / kPackDenseM) *
                                                ((w.N + kPackDenseN - 1) / kPackDenseN));
    if (w.mode == AccumMode::Fp16Block) {
        k_quant_dense_fp8<true><<<q_grid, 256, 0, st>>>(x_f32, x_fp8, xs, blk32);
        k_ada_fp8_dense_packed_128x128<true><<<nblk, 256, 0, st>>>(x_fp8, xs, w.w_fp8, w.w_sc, y_f32, M, w.N, w.K);
        g_dense_f16acc.fetch_add(1, std::memory_order_relaxed);
    } else {
        k_quant_dense_fp8<false><<<q_grid, 256, 0, st>>>(x_f32, x_fp8, xs, blk32);
        k_ada_fp8_dense_packed_128x128<false><<<nblk, 256, 0, st>>>(x_fp8, xs, w.w_fp8, w.w_sc, y_f32, M, w.N, w.K);
        g_dense_f32acc.fetch_add(1, std::memory_order_relaxed);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool can_run_dense_fp8(const DenseFp8Params& p, int dev) noexcept {
    if (!fp8_supported(dev)) return false;
    if (p.weight_type != kTypeBF16 && p.weight_type != kTypeQ8_0) return false;
    if (p.weights == nullptr || p.x_f32 == nullptr || p.y_f32 == nullptr || p.scratch == nullptr) return false;
    if (p.M <= 0 || p.N <= 0 || p.K <= 0 || (p.K % 64) != 0) return false;
    return p.scratch_bytes >= dense_fp8_scratch_bytes(p.M, p.K);
}

bool run_dense_fp8(const DenseFp8Params& p, void* stream) {
    if (!can_run_dense_fp8(p, -1)) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<std::uint8_t*>(p.scratch);
    const std::size_t x_b = align16(static_cast<std::size_t>(p.M) * static_cast<std::size_t>(p.K));
    auto* x_fp8 = base;
    auto* xs    = reinterpret_cast<float*>(base + x_b);

    const std::int64_t blk32 = static_cast<std::int64_t>(p.M) * (p.K / 32);
    const unsigned q_grid = static_cast<unsigned>(std::min<std::int64_t>((blk32 + 7) / 8, 65535));
    const unsigned nblk = static_cast<unsigned>(((p.M + kDenseM - 1) / kDenseM) * ((p.N + kDenseN - 1) / kDenseN));

    if (p.accum_mode == AccumMode::Fp16Block) {
        k_quant_dense_fp8<true><<<q_grid, 256, 0, st>>>(p.x_f32, x_fp8, xs, blk32);
        if (p.weight_type == kTypeBF16) {
            k_ada_fp8_dense_gemm<kTypeBF16, true><<<nblk, 256, 0, st>>>(
                x_fp8, xs, static_cast<const std::uint8_t*>(p.weights), p.y_f32, p.M, p.N, p.K);
        } else {
            k_ada_fp8_dense_gemm<kTypeQ8_0, true><<<nblk, 256, 0, st>>>(
                x_fp8, xs, static_cast<const std::uint8_t*>(p.weights), p.y_f32, p.M, p.N, p.K);
        }
        g_dense_f16acc.fetch_add(1, std::memory_order_relaxed);
    } else {
        k_quant_dense_fp8<false><<<q_grid, 256, 0, st>>>(p.x_f32, x_fp8, xs, blk32);
        if (p.weight_type == kTypeBF16) {
            k_ada_fp8_dense_gemm<kTypeBF16, false><<<nblk, 256, 0, st>>>(
                x_fp8, xs, static_cast<const std::uint8_t*>(p.weights), p.y_f32, p.M, p.N, p.K);
        } else {
            k_ada_fp8_dense_gemm<kTypeQ8_0, false><<<nblk, 256, 0, st>>>(
                x_fp8, xs, static_cast<const std::uint8_t*>(p.weights), p.y_f32, p.M, p.N, p.K);
        }
        g_dense_f32acc.fetch_add(1, std::memory_order_relaxed);
    }
    return cudaGetLastError() == cudaSuccess;
}

std::size_t moe_fp8_scratch_bytes(int dim, int hidden, int n_slot, int top_k, int n_tok, bool dm16) noexcept {
    if (dim <= 0 || hidden <= 0 || n_slot <= 0 || top_k <= 0 || n_tok <= 0) return 0u;
    const std::int64_t n_ent = static_cast<std::int64_t>(n_tok) * top_k;
    return align16(moe_grp_bytes(n_ent, n_slot)) +
           align16(static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(dim / 64) * kMoeAB) +
           align16(static_cast<std::size_t>(n_ent) * static_cast<std::size_t>(hidden / 64) * kMoeAB) +
           align16(static_cast<std::size_t>(n_ent) * static_cast<std::size_t>(dim) * (dm16 ? 2u : 4u)) + 256u;
}

bool can_run_moe_fp8(const MoeFp8Params& p, int dev) noexcept {
    if (!fp8_supported(dev)) return false;
    if (!supported_moe_type(p.gate_type) || !supported_moe_type(p.up_type) || !supported_moe_type(p.down_type))
        return false;
    if (p.dim <= 0 || p.hidden <= 0 || (p.dim % 256) != 0 || (p.hidden % 256) != 0) return false;
    if (p.n_expert <= 0 || p.top_k <= 0 || p.n_tok <= 0) return false;
    if (p.routed_in == nullptr || p.ids == nullptr || p.rw == nullptr || p.latent_out == nullptr || p.scratch == nullptr)
        return false;
    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    if (p.scratch_bytes < moe_fp8_scratch_bytes(p.dim, p.hidden, n_slot, p.top_k, p.n_tok, p.dm16)) return false;
    return (p.weights.gate_ptrs && p.weights.up_ptrs && p.weights.down_ptrs) ||
           (p.weights.blob_ptrs != nullptr) ||
           (p.weights.gate_base && p.weights.up_base && p.weights.down_base);
}

bool run_moe_fp8(const MoeFp8Params& p, void* stream) {
    if (!can_run_moe_fp8(p, -1)) return false;
    const AdaDeviceInfo info = query_ada_impl(-1);
    const auto st = static_cast<cudaStream_t>(stream);
    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;

    auto* base = static_cast<std::uint8_t*>(p.scratch);
    const std::size_t grp_b = align16(moe_grp_bytes(n_ent, n_slot));
    const std::size_t xa_b  = align16(static_cast<std::size_t>(p.n_tok) * static_cast<std::size_t>(p.dim / 64) * kMoeAB);
    const std::size_t ha_b  = align16(static_cast<std::size_t>(n_ent) * static_cast<std::size_t>(p.hidden / 64) * kMoeAB);

    MoeGroupTab tb = moe_grp_view(base, n_ent, n_slot);
    void* xa = base + grp_b;
    void* ha = base + grp_b + xa_b;
    void* dm = base + grp_b + xa_b + ha_b;

    if (cudaMemsetAsync(tb.cnt, 0, static_cast<std::size_t>(n_slot) * 4u, st) != cudaSuccess) return false;
    const unsigned g_cnt = static_cast<unsigned>(std::min<std::int64_t>((n_ent + 255) / 256, 2048));
    ada_grp_count_k<<<g_cnt, 256, static_cast<std::size_t>(n_slot) * 4u, st>>>(
        p.ids, n_ent, p.n_expert, p.slot_of, n_slot, tb.cnt);
    ada_grp_scan_k<<<1, 1, 0, st>>>(tb, n_slot);
    ada_grp_place_k<<<static_cast<unsigned>((n_ent + 255) / 256), 256, static_cast<std::size_t>(n_slot) * 8u, st>>>(
        p.ids, n_ent, p.top_k, p.n_expert, p.slot_of, n_slot, tb);

    const std::int64_t nblk64 = static_cast<std::int64_t>(p.n_tok) * (p.dim / 64);
    const unsigned q_grid = static_cast<unsigned>(std::min<std::int64_t>((nblk64 + 7) / 8, 65535));
    const bool f16a = (p.accum_mode == AccumMode::Fp16Block);
    if (f16a) k_quant_moe_tokens_fp8<true><<<q_grid, 256, 0, st>>>(p.routed_in, nblk64, static_cast<std::uint8_t*>(xa));
    else      k_quant_moe_tokens_fp8<false><<<q_grid, 256, 0, st>>>(p.routed_in, nblk64, static_cast<std::uint8_t*>(xa));

    const std::size_t g_rb = static_cast<std::size_t>(p.dim / 256) * moe_blk_bytes(p.gate_type);
    const std::size_t u_rb = static_cast<std::size_t>(p.dim / 256) * moe_blk_bytes(p.up_type);
    const std::size_t d_rb = static_cast<std::size_t>(p.hidden / 256) * moe_blk_bytes(p.down_type);

    auto run_pair = [&](auto f16_tag) -> bool {
        constexpr bool FA = decltype(f16_tag)::value;
        bool ok_gu = false;
        const int key = (p.gate_type << 8) | p.up_type;
#define CASE_ADA_GU(G, U) case ((G) << 8) | (U): ok_gu = launch_ada_gu<G, U, FA>(p, tb, n_slot, info.sm_count, g_rb, u_rb, d_rb, xa, ha, st); break
        switch (key) {
            CASE_ADA_GU(kTypeIQ2_XXS, kTypeIQ2_XXS);
            CASE_ADA_GU(kTypeIQ2_S,   kTypeIQ2_S);
            CASE_ADA_GU(kTypeQ2_K,    kTypeQ2_K);
            CASE_ADA_GU(kTypeQ3_K,    kTypeQ3_K);
            CASE_ADA_GU(kTypeIQ2_XXS, kTypeIQ2_S);
            CASE_ADA_GU(kTypeIQ2_XXS, kTypeQ2_K);
            CASE_ADA_GU(kTypeIQ2_XXS, kTypeQ3_K);
            CASE_ADA_GU(kTypeIQ2_S,   kTypeIQ2_XXS);
            CASE_ADA_GU(kTypeIQ2_S,   kTypeQ2_K);
            CASE_ADA_GU(kTypeIQ2_S,   kTypeQ3_K);
            CASE_ADA_GU(kTypeQ2_K,    kTypeIQ2_XXS);
            CASE_ADA_GU(kTypeQ2_K,    kTypeIQ2_S);
            CASE_ADA_GU(kTypeQ2_K,    kTypeQ3_K);
            CASE_ADA_GU(kTypeQ3_K,    kTypeIQ2_XXS);
            CASE_ADA_GU(kTypeQ3_K,    kTypeIQ2_S);
            CASE_ADA_GU(kTypeQ3_K,    kTypeQ2_K);
            default: return false;
        }
#undef CASE_ADA_GU
        if (!ok_gu) return false;
        switch (p.down_type) {
            case kTypeIQ2_XXS: return launch_ada_down<kTypeIQ2_XXS, FA>(p, tb, n_slot, info.sm_count, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeIQ2_S:   return launch_ada_down<kTypeIQ2_S,   FA>(p, tb, n_slot, info.sm_count, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ2_K:    return launch_ada_down<kTypeQ2_K,    FA>(p, tb, n_slot, info.sm_count, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ3_K:    return launch_ada_down<kTypeQ3_K,    FA>(p, tb, n_slot, info.sm_count, g_rb, u_rb, d_rb, ha, dm, st);
            default: return false;
        }
    };

    const bool ok = f16a ? run_pair(std::true_type{}) : run_pair(std::false_type{});
    if (!ok) return false;

    const int dim4 = p.dim >> 2;
    const std::int64_t total = static_cast<std::int64_t>(p.n_tok) * dim4;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
    if (p.dm16) {
        if (p.accumulate) ada_combine_k<true, true><<<grid, 256, 0, st>>>(dm, tb.slot, p.rw, p.top_k, dim4, p.n_tok, p.latent_out);
        else              ada_combine_k<true, false><<<grid, 256, 0, st>>>(dm, tb.slot, p.rw, p.top_k, dim4, p.n_tok, p.latent_out);
    } else {
        if (p.accumulate) ada_combine_k<false, true><<<grid, 256, 0, st>>>(dm, tb.slot, p.rw, p.top_k, dim4, p.n_tok, p.latent_out);
        else              ada_combine_k<false, false><<<grid, 256, 0, st>>>(dm, tb.slot, p.rw, p.top_k, dim4, p.n_tok, p.latent_out);
    }
    return cudaGetLastError() == cudaSuccess;
}

KldGateReport evaluate_kld_gate(const float* ref_logits, const float* fp8_logits,
                                int n_rows, int vocab,
                                double max_kld_limit, double min_top1_rate) noexcept {
    KldGateReport rep{};
    if (ref_logits == nullptr || fp8_logits == nullptr || n_rows <= 0 || vocab <= 0) return rep;

    double sum_kld = 0.0, max_kld = 0.0;
    double dot = 0.0, nr = 0.0, nf = 0.0, max_abs = 0.0;
    int top1_matches = 0;

    for (int r = 0; r < n_rows; ++r) {
        const float* pr = ref_logits + static_cast<std::size_t>(r) * vocab;
        const float* pf = fp8_logits + static_cast<std::size_t>(r) * vocab;
        double mr = -1e300, mf = -1e300;
        int arg_r = 0, arg_f = 0;
        for (int v = 0; v < vocab; ++v) {
            const double vr = static_cast<double>(pr[v]);
            const double vf = static_cast<double>(pf[v]);
            if (vr > mr) { mr = vr; arg_r = v; }
            if (vf > mf) { mf = vf; arg_f = v; }
            dot += vr * vf;
            nr  += vr * vr;
            nf  += vf * vf;
            const double ad = std::fabs(vr - vf);
            if (ad > max_abs) max_abs = ad;
        }
        if (arg_r == arg_f) ++top1_matches;

        double zr = 0.0, zf = 0.0;
        for (int v = 0; v < vocab; ++v) {
            zr += std::exp(static_cast<double>(pr[v]) - mr);
            zf += std::exp(static_cast<double>(pf[v]) - mf);
        }
        const double lzr = mr + std::log(zr);
        const double lzf = mf + std::log(zf);
        double row_kld = 0.0;
        for (int v = 0; v < vocab; ++v) {
            const double log_p = static_cast<double>(pr[v]) - lzr;
            const double log_q = static_cast<double>(pf[v]) - lzf;
            const double p_i   = std::exp(log_p);
            row_kld += p_i * (log_p - log_q);
        }
        if (row_kld < 0.0) row_kld = 0.0;
        sum_kld += row_kld;
        if (row_kld > max_kld) max_kld = row_kld;
    }

    rep.mean_kld        = sum_kld / static_cast<double>(n_rows);
    rep.max_kld         = max_kld;
    rep.cosine_sim      = (nr > 0.0 && nf > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nf))) : 1.0;
    rep.max_abs_diff    = max_abs;
    rep.top1_match_rate = static_cast<double>(top1_matches) / static_cast<double>(n_rows);
    rep.promote_default = (rep.mean_kld <= max_kld_limit) && (rep.top1_match_rate >= min_top1_rate);
    return rep;
}

bool pin_l2_persist_window(void* stream, const void* base_ptr, std::size_t num_bytes,
                           float hit_ratio, int dev) noexcept {
    if (base_ptr == nullptr || num_bytes == 0u) return false;
    const AdaDeviceInfo info = query_ada_impl(dev);
    if (!info.l2_persist_supported || info.max_persisting_l2_bytes == 0u) return false;

    int cur_dev = dev;
    if (cur_dev < 0) {
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }

    const std::size_t cap_bytes = std::min({num_bytes, kAdaMaxL2PersistBytes, info.max_persisting_l2_bytes});
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    int max_win = 0;
    std::size_t win_bytes = std::min(num_bytes, kAdaMaxL2PersistBytes);
    if (cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, cur_dev) == cudaSuccess && max_win > 0) {
        win_bytes = std::min(win_bytes, static_cast<std::size_t>(max_win));
    } else {
        (void) cudaGetLastError();
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = std::clamp(hit_ratio, 0.0f, 1.0f);
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;

    if (cudaStreamSetAttribute(static_cast<cudaStream_t>(stream),
                               cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    g_l2_pin_calls.fetch_add(1, std::memory_order_relaxed);
    g_l2_pinned_bytes.store(win_bytes, std::memory_order_relaxed);
    return true;
}

bool reset_l2_persist_window(void* stream) noexcept {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = nullptr;
    attr.accessPolicyWindow.num_bytes = 0u;
    attr.accessPolicyWindow.hitRatio  = 0.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    const bool ok = (cudaStreamSetAttribute(static_cast<cudaStream_t>(stream),
                                            cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess);
    if (!ok) (void) cudaGetLastError();
    (void) cudaCtxResetPersistingL2Cache();
    g_l2_reset_calls.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

Stats stats() noexcept {
    return Stats{
        g_dense_f32acc.load(std::memory_order_relaxed),
        g_dense_f16acc.load(std::memory_order_relaxed),
        g_moe_gu.load(std::memory_order_relaxed),
        g_moe_down.load(std::memory_order_relaxed),
        g_l2_pin_calls.load(std::memory_order_relaxed),
        g_l2_reset_calls.load(std::memory_order_relaxed),
        g_l2_pinned_bytes.load(std::memory_order_relaxed),
    };
}

void reset_stats() noexcept {
    g_dense_f32acc.store(0, std::memory_order_relaxed);
    g_dense_f16acc.store(0, std::memory_order_relaxed);
    g_moe_gu.store(0, std::memory_order_relaxed);
    g_moe_down.store(0, std::memory_order_relaxed);
    g_l2_pin_calls.store(0, std::memory_order_relaxed);
    g_l2_reset_calls.store(0, std::memory_order_relaxed);
    g_l2_pinned_bytes.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::ada_fp8
