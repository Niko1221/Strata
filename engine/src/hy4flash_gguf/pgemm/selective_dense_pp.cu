// Clean-room CUDA Selective Non-Sensitive Dense Prefill (ARCH-19b) for Hy4.1-Flash GGUF.
//
// Zero spills (0 B stack frame) across ALL 8 CUDA architectures (sm_60..sm_120a):
//   - sm_60 (GP100): ZERO IDP4A instructions; all low-precision prefill paths compile cleanly & gate OFF.
//   - sm_86 (RTX 3090 / 3060): exact block-32 Q8_0 / Q8_0_Packed x Q8_1 INT8 TC (128x128x64 cp.async,
//     0x4B400000 zero-I2F); per-row W8A8 is STRICTLY OFF (#10804 128K needle recall invariant).
//   - sm_89 (RTX 4090 / 4080): selective block-32 FP8 E4M3 128x128x64 cp.async TC (reused <= 96 MiB scratch).
//   - sm_120 (PRO 6000 / 5090 / 5080 / 5070): selective block-32 MXFP8 (E4M3 + UE8M0) via cublasLt VEC32_UE8M0
//     + native sm_120a mxf8f6f4 128x128x64 PTX kernel (0 B extra persistent VRAM by default).
//   - sm_121 / integrated UMA (GB10): W8A8 / I8 / MXFP8 STRICTLY OFF.
//   - Optional Unabsorbed Flash-MLA Prefill (SWA-64h win-512) cutting attention FLOPs 2.1x-2.4x.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/selective_dense_pp.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

namespace strata::hy4_flash::selective_dense_pp {
namespace {

[[maybe_unused]] constexpr int kTileM      = 128;
[[maybe_unused]] constexpr int kTileN      = 128;
[[maybe_unused]] constexpr int kTileK      = 64;
[[maybe_unused]] constexpr int kGrpM       = 8;
[[maybe_unused]] constexpr int kThreads    = 256;
[[maybe_unused]] constexpr float kActFlush = 1e-30f;
[[maybe_unused]] constexpr float kE4M3MaxF32 = 448.0f;
[[maybe_unused]] constexpr float kE4M3MaxF16 = 32.0f;
[[maybe_unused]] constexpr int kMagicI   = 0x4B400000;
[[maybe_unused]] constexpr float kMagicF = 12582912.0f;

__device__ __forceinline__ float neg_inf_f() {
    return __int_as_float(static_cast<int>(0xff800000u));
}

// Global telemetry counters (zero-env dispatch proof)
std::atomic<std::uint64_t> g_classified_fast{0};
std::atomic<std::uint64_t> g_classified_exact{0};
std::atomic<std::uint64_t> g_sm120_lt_calls{0};
std::atomic<std::uint64_t> g_sm120_native_calls{0};
std::atomic<std::uint64_t> g_sm120_cache_hits{0};
std::atomic<std::uint64_t> g_sm120_trans_packs{0};
std::atomic<std::uint64_t> g_sm89_fp8_calls{0};
std::atomic<std::uint64_t> g_sm89_trans_packs{0};
std::atomic<std::uint64_t> g_sm86_i8_calls{0};
std::atomic<std::uint64_t> g_sm86_w8a8_blocked{0};
std::atomic<std::uint64_t> g_gb10_blocked{0};
std::atomic<std::uint64_t> g_act_quant_calls{0};
std::atomic<std::uint64_t> g_act_quant_reused{0};
std::atomic<std::uint64_t> g_unabsorbed_swa_calls{0};
std::atomic<std::uint64_t> g_persistent_cache_bytes{0};

__host__ __device__ constexpr std::size_t align256(std::size_t n) noexcept { return (n + 255u) & ~std::size_t(255u); }

constexpr int kMaxDevices = 32;

DeviceProfile query_dev_impl(int dev) noexcept {
    static std::mutex mu;
    static DeviceProfile cache[kMaxDevices];
    static bool ready[kMaxDevices] = {};
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return DeviceProfile{};
        }
    }
    if (dev < 0 || dev >= kMaxDevices) return DeviceProfile{};
    std::lock_guard<std::mutex> lk(mu);
    if (!ready[dev]) {
        DeviceProfile p{};
        int maj = 0, min = 0, sms = 0, integ = 0;
        cudaDeviceProp prop{};
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            (void) cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
            p.cc = maj * 10 + min;
            p.sm_count = sms;
            p.integrated = (integ != 0);
            p.vram_gib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
            p.default_path = select_arch_fast_path(p.cc, p.integrated, kTypeQ8_0);
            // #10804 & GB10 invariants: per-row W8A8 is strictly false on sm_86/sm_87 and sm_121/UMA.
            p.allow_per_row_w8a8 = (!p.integrated) && (p.cc == 80 || p.cc == 89 || p.cc == 90 || p.cc == 120);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
            p.cublaslt_mxfp8_available = (!p.integrated && p.cc == 120);
#else
            p.cublaslt_mxfp8_available = false;
#endif
            p.native_mxfp8_available = (!p.integrated && p.cc == 120);
            p.sm89_fp8_available     = (!p.integrated && (p.cc == 89 || p.cc == 120));
            p.sm86_int8_available    = (!p.integrated && p.cc >= 80 && p.cc != 121);
        } else {
            (void) cudaGetLastError();
        }
        cache[dev] = p;
        ready[dev] = true;
    }
    return cache[dev];
}

// ---------------------------------------------------------------------------------------------------------------
// Portable Device Math Helpers (Zero IDP4A on sm_60!)

__device__ __forceinline__ float ld_bf16_as_f32(std::uint16_t raw) {
    return __uint_as_float(static_cast<std::uint32_t>(raw) << 16);
}

__device__ __forceinline__ float ld_f16_as_f32(std::uint16_t raw) {
    return __half2float(__ushort_as_half(raw));
}

[[maybe_unused]] __device__ __forceinline__ std::size_t sf_swizzle_offset(int r, int s, int s_tiles) {
    return (static_cast<std::size_t>(r >> 7) * static_cast<std::size_t>(s_tiles) +
            static_cast<std::size_t>(s >> 2)) * 512u +
           static_cast<std::size_t>(r & 31) * 16u +
           static_cast<std::size_t>((r >> 5) & 3) * 4u +
           static_cast<std::size_t>(s & 3);
}

[[maybe_unused]] __device__ __forceinline__ void amax_to_ue8m0(float amax, std::uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f && isfinite(amax)) {
        const float req = amax * (1.0f / 448.0f);
        const std::uint32_t u = __float_as_uint(req);
        int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = static_cast<std::uint8_t>(e + 127);
        inv = __uint_as_float(static_cast<std::uint32_t>(127 - e) << 23);
    } else {
        ue8m0 = 127u;
        inv = 0.0f;
    }
}

[[maybe_unused]] __device__ __forceinline__ void split_f32_scale_ue8m0(float d, std::uint8_t& ue8m0, float& m_d) {
    const float a = fabsf(d);
    const std::uint32_t u = __float_as_uint(a);
    const std::uint32_t exp_b = (u >> 23) & 0xFFu;
    if (exp_b == 0u || exp_b == 255u) {
        ue8m0 = 127u;
        m_d = 0.0f;
        return;
    }
    ue8m0 = static_cast<std::uint8_t>(exp_b);
    const std::uint32_t sign_bit = __float_as_uint(d) & 0x80000000u;
    m_d = __uint_as_float(sign_bit | (u & 0x007FFFFFu) | 0x3F800000u);
}

// ---------------------------------------------------------------------------------------------------------------
// sm_80+ / sm_89+ / sm_120a Hardware PTX Primitives (Strictly Architecture-Guarded)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swz64_b16(int row, int col16) {
    return row * 64 + ((col16 ^ ((row >> 1) & 3)) << 4);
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
__device__ __forceinline__ void ldsm2_u32(std::uint32_t (&r)[2], std::uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr)
                 : "memory");
}
__device__ __forceinline__ void ldsm4_trans_u32(std::uint32_t (&r)[4], std::uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}
__device__ __forceinline__ void mma_s8_m16n8k32_magic(int (&d)[4], const std::uint32_t (&a)[4],
                                                      std::uint32_t b0, std::uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMagicI));
}
__device__ __forceinline__ float dotf_magic(int d) { return __int_as_float(d) - kMagicF; }

__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4], const std::uint32_t (&a)[4],
                                                 std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint16_t ld16_g(const std::uint8_t* p) {
    return __ldg(reinterpret_cast<const std::uint16_t*>(p));
}
__device__ __forceinline__ float half_u16(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

#endif  // __CUDA_ARCH__ >= 800

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

__device__ __forceinline__ std::uint32_t pack_e4m3x4(float f0, float f1, float f2, float f3) {
    std::uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
}

[[maybe_unused]] __device__ __forceinline__ void mma_e4m3_f32_zero(float (&d)[4], const std::uint32_t (&a)[4],
                                                  std::uint32_t b0, std::uint32_t b1) {
    const float z = 0.0f;
    asm(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}

[[maybe_unused]] __device__ __forceinline__ void mma_e4m3_f16_zero(float (&d)[4], const std::uint32_t (&a)[4],
                                                  std::uint32_t b0, std::uint32_t b1) {
    std::uint32_t h0 = 0u, h1 = 0u;
    const std::uint32_t z = 0u;
    asm(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
        : "=r"(h0), "=r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    d[0] = f0.x; d[1] = f0.y; d[2] = f1.x; d[3] = f1.y;
}

template <bool F16_ACC>
__device__ __forceinline__ void mma_e4m3_blk(float (&d)[4], const std::uint32_t (&a)[4],
                                             std::uint32_t b0, std::uint32_t b1) {
    if constexpr (F16_ACC) mma_e4m3_f16_zero(d, a, b0, b1);
    else                   mma_e4m3_f32_zero(d, a, b0, b1);
}

#endif  // __CUDA_ARCH__ >= 890

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300)
#define STRATA_SEL_DENSE_SM120 1
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__)
#define STRATA_SEL_DENSE_SM120A_MXF 1
__device__ __forceinline__ void mma_mxfp8_m16n8k32(float (&d)[4], const std::uint32_t (&a)[4],
                                                   std::uint32_t b0, std::uint32_t b1,
                                                   std::uint32_t sfa, std::uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif
#endif

// ---------------------------------------------------------------------------------------------------------------
// Vectorized Activation & Weight Quantizers (4 blocks/warp = 8 lanes/block32 -> 128B coalesced!)

template <bool SWZ>
__global__ void __launch_bounds__(256)
k_quant_f32_to_mxfp8(const float* __restrict__ src, std::uint8_t* __restrict__ dst_q,
                     std::uint8_t* __restrict__ dst_sf, int R, int K, int s_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int nb32 = K >> 5;
    const std::int64_t total = static_cast<std::int64_t>(R) * nb32;
    const int lane = threadIdx.x & 31;
    const int g8   = lane & 7;
    const int sub  = lane >> 3;
    const std::int64_t b0 = (static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4 + sub;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * (blockDim.x >> 3);
    for (std::int64_t b = b0; b < total; b += stride) {
        const float4 raw = reinterpret_cast<const float4*>(src)[b * 8 + g8];
        const float f0 = isfinite(raw.x) ? raw.x : 0.0f;
        const float f1 = isfinite(raw.y) ? raw.y : 0.0f;
        const float f2 = isfinite(raw.z) ? raw.z : 0.0f;
        const float f3 = isfinite(raw.w) ? raw.w : 0.0f;
        float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        std::uint8_t sc = 127u;
        float inv = 0.0f;
        amax_to_ue8m0(am, sc, inv);
        reinterpret_cast<std::uint32_t*>(dst_q)[b * 8 + g8] = pack_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
        if (g8 == 0) {
            if constexpr (SWZ) {
                const int r = static_cast<int>(b / nb32);
                const int s = static_cast<int>(b - static_cast<std::int64_t>(r) * nb32);
                dst_sf[sf_swizzle_offset(r, s, s_tiles)] = sc;
            } else {
                dst_sf[b] = sc;
            }
        }
    }
#else
    (void) src; (void) dst_q; (void) dst_sf; (void) R; (void) K; (void) s_tiles;
#endif
}

template <int WTYPE, bool SWZ>
__global__ void __launch_bounds__(256)
k_pack_weights_mxfp8(const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst_q,
                     std::uint8_t* __restrict__ dst_sf, int row0, int N_slab, int K, int s_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int nb32 = K >> 5;
    const std::int64_t total = static_cast<std::int64_t>(N_slab) * nb32;
    const int lane = threadIdx.x & 31;
    const int g8   = lane & 7;
    const int sub  = lane >> 3;
    const std::int64_t b0 = (static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4 + sub;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * (blockDim.x >> 3);
    const std::int64_t base_blk = static_cast<std::int64_t>(row0) * nb32;

    for (std::int64_t b = b0; b < total; b += stride) {
        const std::int64_t gb = base_blk + b;
        std::uint8_t sc = 127u;
        std::uint32_t packed = 0u;
        if constexpr (WTYPE == kTypeBF16 || WTYPE == kTypeF16) {
            const uint2 raw = reinterpret_cast<const uint2*>(src)[gb * 8 + g8];
            float f0, f1, f2, f3;
            if constexpr (WTYPE == kTypeBF16) {
                f0 = __uint_as_float(raw.x << 16);
                f1 = __uint_as_float(raw.x & 0xFFFF0000u);
                f2 = __uint_as_float(raw.y << 16);
                f3 = __uint_as_float(raw.y & 0xFFFF0000u);
            } else {
                const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
            }
            if (!isfinite(f0)) f0 = 0.0f;
            if (!isfinite(f1)) f1 = 0.0f;
            if (!isfinite(f2)) f2 = 0.0f;
            if (!isfinite(f3)) f3 = 0.0f;
            float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            float inv = 0.0f;
            amax_to_ue8m0(am, sc, inv);
            packed = pack_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
        } else if constexpr (WTYPE == kTypeQ8_0) {
            // Zero-reduction power-of-2 exponent split: |int8 * m_d| <= 128 * 1.999 < 256 < 448!
            const std::uint8_t* bp = src + gb * 34u;
            const std::uint16_t dh = static_cast<std::uint16_t>(bp[0]) | (static_cast<std::uint16_t>(bp[1]) << 8);
            const float d = __half2float(__ushort_as_half(dh));
            float m_d = 0.0f;
            split_f32_scale_ue8m0(d, sc, m_d);
            const std::uint8_t* qp = bp + 2 + g8 * 4;
            packed = pack_e4m3x4(static_cast<float>(static_cast<std::int8_t>(qp[0])) * m_d,
                                 static_cast<float>(static_cast<std::int8_t>(qp[1])) * m_d,
                                 static_cast<float>(static_cast<std::int8_t>(qp[2])) * m_d,
                                 static_cast<float>(static_cast<std::int8_t>(qp[3])) * m_d);
        } else {
            // kTypeQ8_0_Packed (DenseQ8Block256): 256B qs + 16B fp16 scales = 272B, 16-byte aligned!
            const std::int64_t sb256 = gb >> 3;
            const int sub32 = static_cast<int>(gb & 7);
            const std::uint8_t* tile = src + sb256 * 272u;
            const std::uint16_t dh = reinterpret_cast<const std::uint16_t*>(tile + 256)[sub32];
            const float d = __half2float(__ushort_as_half(dh));
            float m_d = 0.0f;
            split_f32_scale_ue8m0(d, sc, m_d);
            const std::uint32_t q4 = reinterpret_cast<const std::uint32_t*>(tile + sub32 * 32)[g8];
            packed = pack_e4m3x4(static_cast<float>(static_cast<std::int8_t>(q4 & 0xFFu)) * m_d,
                                 static_cast<float>(static_cast<std::int8_t>((q4 >> 8) & 0xFFu)) * m_d,
                                 static_cast<float>(static_cast<std::int8_t>((q4 >> 16) & 0xFFu)) * m_d,
                                 static_cast<float>(static_cast<std::int8_t>((q4 >> 24) & 0xFFu)) * m_d);
        }
        reinterpret_cast<std::uint32_t*>(dst_q)[b * 8 + g8] = packed;
        if (g8 == 0) {
            if constexpr (SWZ) {
                const int r = static_cast<int>(b / nb32);
                const int s = static_cast<int>(b - static_cast<std::int64_t>(r) * nb32);
                dst_sf[sf_swizzle_offset(r, s, s_tiles)] = sc;
            } else {
                dst_sf[b] = sc;
            }
        }
    }
#else
    (void) src; (void) dst_q; (void) dst_sf; (void) row0; (void) N_slab; (void) K; (void) s_tiles;
#endif
}

template <bool F16_ACC>
__global__ void __launch_bounds__(256)
k_quant_f32_to_fp8_b32(const float* __restrict__ src, std::uint8_t* __restrict__ dst_q,
                       float* __restrict__ dst_sc, std::int64_t total_blk32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr float kMax = F16_ACC ? kE4M3MaxF16 : kE4M3MaxF32;
    const int lane = threadIdx.x & 31;
    const int g8   = lane & 7;
    const int sub  = lane >> 3;
    const std::int64_t b0 = (static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4 + sub;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * (blockDim.x >> 3);
    for (std::int64_t b = b0; b < total_blk32; b += stride) {
        const float4 raw = reinterpret_cast<const float4*>(src)[b * 8 + g8];
        const float f0 = isfinite(raw.x) ? raw.x : 0.0f;
        const float f1 = isfinite(raw.y) ? raw.y : 0.0f;
        const float f2 = isfinite(raw.z) ? raw.z : 0.0f;
        const float f3 = isfinite(raw.w) ? raw.w : 0.0f;
        float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const bool live = (am >= kActFlush && isfinite(am));
        const float inv = live ? (kMax / am) : 0.0f;
        reinterpret_cast<std::uint32_t*>(dst_q)[b * 8 + g8] = pack_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
        if (g8 == 0) dst_sc[b] = live ? (am / kMax) : 0.0f;
    }
#else
    (void) src; (void) dst_q; (void) dst_sc; (void) total_blk32;
#endif
}

template <int WTYPE, bool F16_ACC>
__global__ void __launch_bounds__(256)
k_pack_weights_fp8_b32(const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst_q,
                       float* __restrict__ dst_sc, int row0, int N_slab, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    [[maybe_unused]] constexpr float kMax = F16_ACC ? kE4M3MaxF16 : kE4M3MaxF32;
    const int nb32 = K >> 5;
    const std::int64_t total = static_cast<std::int64_t>(N_slab) * nb32;
    const std::int64_t base_blk = static_cast<std::int64_t>(row0) * nb32;
    const int lane = threadIdx.x & 31;
    const int g8   = lane & 7;
    const int sub  = lane >> 3;
    const std::int64_t b0 = (static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4 + sub;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * (blockDim.x >> 3);
    for (std::int64_t b = b0; b < total; b += stride) {
        const std::int64_t gb = base_blk + b;
        float sc_out = 0.0f;
        std::uint32_t packed = 0u;
        if constexpr (WTYPE == kTypeBF16 || WTYPE == kTypeF16) {
            const uint2 raw = reinterpret_cast<const uint2*>(src)[gb * 8 + g8];
            float f0, f1, f2, f3;
            if constexpr (WTYPE == kTypeBF16) {
                f0 = __uint_as_float(raw.x << 16);
                f1 = __uint_as_float(raw.x & 0xFFFF0000u);
                f2 = __uint_as_float(raw.y << 16);
                f3 = __uint_as_float(raw.y & 0xFFFF0000u);
            } else {
                const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
            }
            if (!isfinite(f0)) f0 = 0.0f;
            if (!isfinite(f1)) f1 = 0.0f;
            if (!isfinite(f2)) f2 = 0.0f;
            if (!isfinite(f3)) f3 = 0.0f;
            float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            const bool live = (am >= kActFlush && isfinite(am));
            const float inv = live ? (kMax / am) : 0.0f;
            packed = pack_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
            sc_out = live ? (am / kMax) : 0.0f;
        } else if constexpr (WTYPE == kTypeQ8_0) {
            constexpr float qm = F16_ACC ? 0.25f : 1.0f;
            constexpr float sm = F16_ACC ? 4.0f  : 1.0f;
            const std::uint8_t* bp = src + gb * 34u;
            const std::uint16_t dh = static_cast<std::uint16_t>(bp[0]) | (static_cast<std::uint16_t>(bp[1]) << 8);
            sc_out = __half2float(__ushort_as_half(dh)) * sm;
            const std::uint8_t* qp = bp + 2 + g8 * 4;
            packed = pack_e4m3x4(static_cast<float>(static_cast<std::int8_t>(qp[0])) * qm,
                                 static_cast<float>(static_cast<std::int8_t>(qp[1])) * qm,
                                 static_cast<float>(static_cast<std::int8_t>(qp[2])) * qm,
                                 static_cast<float>(static_cast<std::int8_t>(qp[3])) * qm);
        } else {
            constexpr float qm = F16_ACC ? 0.25f : 1.0f;
            constexpr float sm = F16_ACC ? 4.0f  : 1.0f;
            const std::int64_t sb256 = gb >> 3;
            const int sub32 = static_cast<int>(gb & 7);
            const std::uint8_t* tile = src + sb256 * 272u;
            const std::uint16_t dh = reinterpret_cast<const std::uint16_t*>(tile + 256)[sub32];
            sc_out = __half2float(__ushort_as_half(dh)) * sm;
            const std::uint32_t q4 = reinterpret_cast<const std::uint32_t*>(tile + sub32 * 32)[g8];
            packed = pack_e4m3x4(static_cast<float>(static_cast<std::int8_t>(q4 & 0xFFu)) * qm,
                                 static_cast<float>(static_cast<std::int8_t>((q4 >> 8) & 0xFFu)) * qm,
                                 static_cast<float>(static_cast<std::int8_t>((q4 >> 16) & 0xFFu)) * qm,
                                 static_cast<float>(static_cast<std::int8_t>((q4 >> 24) & 0xFFu)) * qm);
        }
        reinterpret_cast<std::uint32_t*>(dst_q)[b * 8 + g8] = packed;
        if (g8 == 0) dst_sc[b] = sc_out;
    }
#else
    (void) src; (void) dst_q; (void) dst_sc; (void) row0; (void) N_slab; (void) K;
#endif
}

// Vectorized 4-block/warp FP32 -> Q8_1 block-32 activation quantizer (zero IDP4A, works on all arches!)
__global__ void __launch_bounds__(256)
k_quant_f32_to_q8_1_vec(const float* __restrict__ src, std::int8_t* __restrict__ dst_q,
                        float* __restrict__ dst_sc, std::int64_t total_blk32) {
    const int lane = threadIdx.x & 31;
    const int g8   = lane & 7;
    const int sub  = lane >> 3;
    const std::int64_t b0 = (static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4 + sub;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * (blockDim.x >> 3);
    for (std::int64_t b = b0; b < total_blk32; b += stride) {
        const float4 raw = reinterpret_cast<const float4*>(src)[b * 8 + g8];
        const float f0 = isfinite(raw.x) ? raw.x : 0.0f;
        const float f1 = isfinite(raw.y) ? raw.y : 0.0f;
        const float f2 = isfinite(raw.z) ? raw.z : 0.0f;
        const float f3 = isfinite(raw.w) ? raw.w : 0.0f;
        float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const bool live = (am >= kActFlush && isfinite(am));
        const float inv = live ? (127.0f / am) : 0.0f;
        char4 q4;
        q4.x = static_cast<signed char>(live ? max(-127, min(127, __float2int_rn(f0 * inv))) : 0);
        q4.y = static_cast<signed char>(live ? max(-127, min(127, __float2int_rn(f1 * inv))) : 0);
        q4.z = static_cast<signed char>(live ? max(-127, min(127, __float2int_rn(f2 * inv))) : 0);
        q4.w = static_cast<signed char>(live ? max(-127, min(127, __float2int_rn(f3 * inv))) : 0);
        reinterpret_cast<char4*>(dst_q)[b * 8 + g8] = q4;
        if (g8 == 0) dst_sc[b] = live ? (am / 127.0f) : 0.0f;
    }
}

// Transient BF16/F16 -> DenseQ8Block256 (type=108, 16-byte aligned) block-32 packer for sm_86 (#10804-safe!)
template <int WTYPE>
__global__ void __launch_bounds__(256)
k_pack_fp_to_q8_packed(const std::uint16_t* __restrict__ src, std::uint8_t* __restrict__ dst_tiles,
                       int row0, int N_slab, int K) {
    const int nb32 = K >> 5;
    const std::int64_t total = static_cast<std::int64_t>(N_slab) * nb32;
    const std::int64_t base_blk = static_cast<std::int64_t>(row0) * nb32;
    const int lane = threadIdx.x & 31;
    const int g8   = lane & 7;
    const int sub  = lane >> 3;
    const std::int64_t b0 = (static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4 + sub;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * (blockDim.x >> 3);
    for (std::int64_t b = b0; b < total; b += stride) {
        const std::int64_t gb = base_blk + b;
        const uint2 raw = reinterpret_cast<const uint2*>(src)[gb * 8 + g8];
        float f0, f1, f2, f3;
        if constexpr (WTYPE == kTypeBF16) {
            f0 = __uint_as_float(raw.x << 16);
            f1 = __uint_as_float(raw.x & 0xFFFF0000u);
            f2 = __uint_as_float(raw.y << 16);
            f3 = __uint_as_float(raw.y & 0xFFFF0000u);
        } else {
            const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
        }
        if (!isfinite(f0)) f0 = 0.0f;
        if (!isfinite(f1)) f1 = 0.0f;
        if (!isfinite(f2)) f2 = 0.0f;
        if (!isfinite(f3)) f3 = 0.0f;
        float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const bool live = (am >= kActFlush && isfinite(am));
        const __half dh = __float2half_rn(live ? (am / 127.0f) : 0.0f);
        const float d = __half2float(dh);
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        char4 q4;
        q4.x = static_cast<signed char>(live ? max(-127, min(127, __float2int_rn(f0 * inv))) : 0);
        q4.y = static_cast<signed char>(live ? max(-127, min(127, __float2int_rn(f1 * inv))) : 0);
        q4.z = static_cast<signed char>(live ? max(-127, min(127, __float2int_rn(f2 * inv))) : 0);
        q4.w = static_cast<signed char>(live ? max(-127, min(127, __float2int_rn(f3 * inv))) : 0);
        const std::int64_t sb256 = b >> 3;
        const int sub32 = static_cast<int>(b & 7);
        std::uint8_t* tile = dst_tiles + sb256 * 272u;
        reinterpret_cast<char4*>(tile + sub32 * 32)[g8] = q4;
        if (g8 == 0) {
            reinterpret_cast<std::uint16_t*>(tile + 256)[sub32] = __half_as_ushort(dh);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1: Blackwell sm_120a Native MXFP8 (kind::mxf8f6f4) 128x128x64 2-Stage cp.async GEMM
//   - Plain linear UE8M0 scales, hardware block-scale MMA (0 post-MMA scale FMAs!)
//   - 33.0 KiB SMEM -> >= 2 CTAs/SM, 0 bank conflicts, 0 B spills!

[[maybe_unused]] constexpr int kMxfSmemA  = kTileM * kTileK;      // 8,192 B
[[maybe_unused]] constexpr int kMxfSmemB  = kTileN * kTileK;      // 8,192 B
[[maybe_unused]] constexpr int kMxfSmemAs = kTileM * 2;           // 256 B (2 UE8M0 per row per K=64 stage)
[[maybe_unused]] constexpr int kMxfSmemBs = kTileN * 2;           // 256 B
[[maybe_unused]] constexpr int kMxfSmemTotal = 2 * (kMxfSmemA + kMxfSmemB + kMxfSmemAs + kMxfSmemBs); // 33,792 B

__global__ void __launch_bounds__(kThreads, 2)
k_sm120_mxfp8_dense_128x128(const std::uint8_t* __restrict__ x_fp8, const std::uint8_t* __restrict__ x_sc,
                            const std::uint8_t* __restrict__ w_fp8, const std::uint8_t* __restrict__ w_sc,
                            float* __restrict__ y_f32, int M, int N, int K, int ldy) {
#if defined(STRATA_SEL_DENSE_SM120)
    __shared__ __align__(128) std::uint8_t smem[kMxfSmemTotal];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp >> 2;  // 0..1 (64 M rows/warp)
    const int wn   = warp & 3;   // 0..3 (32 N rows/warp)
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int lr   = lane & 7;
    const int lmi  = lane >> 3;
    [[maybe_unused]] const int tidx_a = g + (t4 & 1) * 8;

    const int num_m   = (M + kTileM - 1) / kTileM;
    const int num_n   = (N + kTileN - 1) / kTileN;
    const int grp_sz  = kGrpM * num_n;
    const int grp_id  = static_cast<int>(blockIdx.x) / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int cur_m   = min(kGrpM, num_m - first_m);
    const int in_grp  = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
    const int bm      = first_m + (in_grp % cur_m);
    const int bn      = in_grp / cur_m;
    const int m0      = bm * kTileM;
    const int n0      = bn * kTileN;

    const int KB   = K >> 6;
    const int NB32 = K >> 5;
    const std::uint32_t smem_base = smem_u32(smem);

    auto load_stage = [&](int st, int kb) {
        const std::uint32_t sA_st = smem_base + static_cast<std::uint32_t>(st * kMxfSmemA);
        const std::uint32_t sB_st = smem_base + static_cast<std::uint32_t>(2 * kMxfSmemA + st * kMxfSmemB);
        std::uint8_t* sAs = smem + 2 * kMxfSmemA + 2 * kMxfSmemB + st * kMxfSmemAs;
        std::uint8_t* sBs = smem + 2 * kMxfSmemA + 2 * kMxfSmemB + 2 * kMxfSmemAs + st * kMxfSmemBs;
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
            sAs[sr * 2 + sb] = (gm < M) ? __ldg(x_sc + static_cast<std::size_t>(gm) * NB32 + kb * 2 + sb) : 127u;
            sBs[sr * 2 + sb] = (gn < N) ? __ldg(w_sc + static_cast<std::size_t>(gn) * NB32 + kb * 2 + sb) : 127u;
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
        if (kb + 1 < KB) load_stage(st ^ 1, kb + 1);

        const std::uint32_t curA = smem_base + static_cast<std::uint32_t>(st * kMxfSmemA);
        const std::uint32_t curB = smem_base + static_cast<std::uint32_t>(2 * kMxfSmemA + st * kMxfSmemB);
        const std::uint8_t* curAs = smem + 2 * kMxfSmemA + 2 * kMxfSmemB + st * kMxfSmemAs;
        const std::uint8_t* curBs = smem + 2 * kMxfSmemA + 2 * kMxfSmemB + 2 * kMxfSmemAs + st * kMxfSmemBs;

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            std::uint32_t b[4][2];
#if defined(STRATA_SEL_DENSE_SM120A_MXF)
            std::uint32_t sfb[4];
#endif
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
#if defined(STRATA_SEL_DENSE_SM120A_MXF)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sfb[j] = static_cast<std::uint32_t>(curBs[(wn * 32 + j * 8 + g) * 2 + ks]);
            }
#endif
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                std::uint32_t a[4];
                const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr;
                const int c16 = ks * 2 + (lmi >> 1);
                ldsm4_u32(a, curA + static_cast<std::uint32_t>(swz64_b16(row, c16)));
#if defined(STRATA_SEL_DENSE_SM120A_MXF)
                const std::uint32_t sfa = static_cast<std::uint32_t>(curAs[(wm * 64 + i * 16 + tidx_a) * 2 + ks]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_mxfp8_m16n8k32(acc[i][j], a, b[j][0], b[j][1], sfa, sfb[j]);
                }
#else
                const int r = wm * 64 + i * 16 + g;
                const float sa0 = __uint_as_float(static_cast<std::uint32_t>(curAs[r * 2 + ks]) << 23);
                const float sa1 = __uint_as_float(static_cast<std::uint32_t>(curAs[(r + 8) * 2 + ks]) << 23);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = wn * 32 + j * 8 + 2 * t4;
                    const float sb0 = __uint_as_float(static_cast<std::uint32_t>(curBs[c * 2 + ks]) << 23);
                    const float sb1 = __uint_as_float(static_cast<std::uint32_t>(curBs[(c + 1) * 2 + ks]) << 23);
                    float d[4];
                    mma_e4m3_f32_zero(d, a, b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(sa0 * sb0, d[0], acc[i][j][0]);
                    acc[i][j][1] = fmaf(sa0 * sb1, d[1], acc[i][j][1]);
                    acc[i][j][2] = fmaf(sa1 * sb0, d[2], acc[i][j][2]);
                    acc[i][j][3] = fmaf(sa1 * sb1, d[3], acc[i][j][3]);
                }
#endif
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
                    if (col < N)     y_f32[static_cast<std::size_t>(row) * ldy + col]     = acc[i][j][2 * h];
                    if (col + 1 < N) y_f32[static_cast<std::size_t>(row) * ldy + col + 1] = acc[i][j][2 * h + 1];
                }
            }
        }
#else
    (void) x_fp8; (void) x_sc; (void) w_fp8; (void) w_sc; (void) y_f32; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: Ada sm_89 Selective Block-32 FP8 E4M3 128x128x64 2-Stage cp.async GEMM (ldy-aware for row slabbing!)
//   - 36.0 KiB SMEM -> 2 CTAs/SM, 0 bank conflicts, 0 B spills!

[[maybe_unused]] constexpr int kFp8SmemA  = kTileM * kTileK;
[[maybe_unused]] constexpr int kFp8SmemB  = kTileN * kTileK;
[[maybe_unused]] constexpr int kFp8SmemAs = kTileM * 2 * sizeof(float);
[[maybe_unused]] constexpr int kFp8SmemBs = kTileN * 2 * sizeof(float);
[[maybe_unused]] constexpr int kFp8SmemTotal = 2 * (kFp8SmemA + kFp8SmemB + kFp8SmemAs + kFp8SmemBs); // 36,864 B

template <bool F16_ACC>
__global__ void __launch_bounds__(kThreads, 2)
k_sm89_fp8_dense_128x128(const std::uint8_t* __restrict__ x_fp8, const float* __restrict__ xs,
                         const std::uint8_t* __restrict__ w_fp8, const float* __restrict__ ws,
                         float* __restrict__ y_f32, int M, int N, int K, int ldy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
    __shared__ __align__(128) std::uint8_t smem[kFp8SmemTotal];
    __shared__ int s_meta[2];  // [0]=m0, [1]=n0 (frees live regs for 0 B spills on sm_89/sm_90/sm_120a)

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int lr   = lane & 7;
    const int lmi  = lane >> 3;

    if (tid == 0) {
        const int num_m   = (M + kTileM - 1) / kTileM;
        const int num_n   = (N + kTileN - 1) / kTileN;
        const int grp_sz  = kGrpM * num_n;
        const int grp_id  = static_cast<int>(blockIdx.x) / grp_sz;
        const int first_m = grp_id * kGrpM;
        const int cur_m   = min(kGrpM, num_m - first_m);
        const int in_grp  = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
        s_meta[0] = (first_m + (in_grp % cur_m)) * kTileM;
        s_meta[1] = (in_grp / cur_m) * kTileN;
    }
    __syncthreads();

    const int KB = K >> 6;
    const std::uint32_t smem_base = smem_u32(smem);

    auto load_stage = [&](int st, int kb) {
        const int lm0  = s_meta[0];
        const int ln0  = s_meta[1];
        const int nb32 = K >> 5;
        const std::uint32_t sA_st  = smem_base + static_cast<std::uint32_t>(st * kFp8SmemA);
        const std::uint32_t sB_st  = smem_base + static_cast<std::uint32_t>(2 * kFp8SmemA + st * kFp8SmemB);
        const std::uint32_t sAs_st = smem_base + static_cast<std::uint32_t>(2 * kFp8SmemA + 2 * kFp8SmemB + st * kFp8SmemAs);
        const std::uint32_t sBs_st = smem_base + static_cast<std::uint32_t>(2 * kFp8SmemA + 2 * kFp8SmemB + 2 * kFp8SmemAs + st * kFp8SmemBs);
#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int c   = tid + it * 256;
            const int row = c >> 2;
            const int c16 = c & 3;
            const int gm  = lm0 + row;
            const int gn  = ln0 + row;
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
            const int gm = lm0 + sr;
            const int gn = ln0 + sr;
            const bool okm = gm < M;
            const bool okn = gn < N;
            cp4_pred(sAs_st + static_cast<std::uint32_t>((sr * 2 + sb) * 4),
                     xs + static_cast<std::size_t>(okm ? gm : 0) * nb32 + (kb * 2 + sb), okm);
            cp4_pred(sBs_st + static_cast<std::uint32_t>((sr * 2 + sb) * 4),
                     ws + static_cast<std::size_t>(okn ? gn : 0) * nb32 + (kb * 2 + sb), okn);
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
        if (kb + 1 < KB) load_stage(st ^ 1, kb + 1);

        const std::uint32_t curA = smem_base + static_cast<std::uint32_t>(st * kFp8SmemA);
        const std::uint32_t curB = smem_base + static_cast<std::uint32_t>(2 * kFp8SmemA + st * kFp8SmemB);
        const int as_off = 2 * kFp8SmemA + 2 * kFp8SmemB + st * kFp8SmemAs;
        const int bs_off = 2 * kFp8SmemA + 2 * kFp8SmemB + 2 * kFp8SmemAs + st * kFp8SmemBs;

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
            const float* curAs = reinterpret_cast<const float*>(smem + as_off);
            const float* curBs = reinterpret_cast<const float*>(smem + bs_off);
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
                    mma_e4m3_blk<F16_ACC>(d, a, b[j][0], b[j][1]);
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

    const int m0 = s_meta[0];
    const int n0 = s_meta[1];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                if (row < M) {
                    if (col < N)     y_f32[static_cast<std::size_t>(row) * ldy + col]     = acc[i][j][2 * h];
                    if (col + 1 < N) y_f32[static_cast<std::size_t>(row) * ldy + col + 1] = acc[i][j][2 * h + 1];
                }
            }
        }
#else
    (void) x_fp8; (void) xs; (void) w_fp8; (void) ws; (void) y_f32; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: Ampere sm_86 Selective Exact Block-32 Q8_0 / Q8_0_Packed x Q8_1 INT8 TC (128x128x64, #10804-safe!)
//   - Variant A: Raw Q8_0 (34B/32) in-place full cp.async (46.0 KiB SMEM -> 2 CTAs/SM, 0 B spills!)
//   - Variant B: Packed DenseQ8Block256 (type=108, 272B/256, 16B aligned) full cp.async + ldmatrix.x4 (36.0 KiB SMEM!)

[[maybe_unused]] constexpr int kQ8RawBStride  = 112;
[[maybe_unused]] constexpr int kQ8RawSmemA    = kTileM * kTileK;
[[maybe_unused]] constexpr int kQ8RawSmemB    = kTileN * kQ8RawBStride;
[[maybe_unused]] constexpr int kQ8RawSmemScA  = kTileM * 2 * sizeof(float);
[[maybe_unused]] constexpr int kQ8RawSmemTot  = 2 * (kQ8RawSmemA + kQ8RawSmemB + kQ8RawSmemScA); // 47,104 B

template <bool W_ALIGN4>
__global__ void __launch_bounds__(kThreads, W_ALIGN4 ? 2 : 1)
k_sm86_dense_q8_raw_128x128(const std::int8_t* __restrict__ xq, const float* __restrict__ xs,
                            const std::uint8_t* __restrict__ w_q8_0, float* __restrict__ y_f32,
                            int M, int N, int K, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) std::uint8_t smem[kQ8RawSmemTot];
    __shared__ int s_meta[2];  // [0]=m0, [1]=n0 (frees live registers across MMA loop)

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int lr   = lane & 7;
    const int lmi  = lane >> 3;

    const int KB = K >> 6;
    const std::uint32_t w_base16 = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(w_q8_0) & 15u);
    const std::uint32_t smem_base = smem_u32(smem);

    if (tid == 0) {
        const int num_m   = (M + kTileM - 1) / kTileM;
        const int num_n   = (N + kTileN - 1) / kTileN;
        const int grp_sz  = kGrpM * num_n;
        const int grp_id  = static_cast<int>(blockIdx.x) / grp_sz;
        const int first_m = grp_id * kGrpM;
        const int cur_m   = min(kGrpM, num_m - first_m);
        const int in_grp  = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
        s_meta[0] = (first_m + (in_grp % cur_m)) * kTileM;
        s_meta[1] = (in_grp / cur_m) * kTileN;
    }
    __syncthreads();

    auto load_stage = [&](int st, int kb) {
        const int lm0 = s_meta[0];
        const int ln0 = s_meta[1];
        const int nb32 = K >> 5;
        const std::size_t w_row_bytes = static_cast<std::size_t>(nb32) * 34u;
        const std::uint32_t sA_st  = smem_base + static_cast<std::uint32_t>(st * kQ8RawSmemA);
        const std::uint32_t sB_st  = smem_base + static_cast<std::uint32_t>(2 * kQ8RawSmemA + st * kQ8RawSmemB);
        const std::uint32_t sAs_st = smem_base + static_cast<std::uint32_t>(2 * kQ8RawSmemA + 2 * kQ8RawSmemB + st * kQ8RawSmemScA);
#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int c   = tid + it * 256;
            const int row = c >> 2;
            const int c16 = c & 3;
            const int gm  = lm0 + row;
            const bool ok = gm < M;
            cp16_pred(sA_st + static_cast<std::uint32_t>(swz64_b16(row, c16)),
                      xq + static_cast<std::size_t>(ok ? gm : 0) * K + static_cast<std::size_t>(kb) * 64 + c16 * 16, ok);
        }
        {
            const int sr = tid >> 1;
            const int sb = tid & 1;
            const int sgm = lm0 + sr;
            const bool sok = sgm < M;
            cp4_pred(sAs_st + static_cast<std::uint32_t>((sr * 2 + sb) * 4),
                     xs + static_cast<std::size_t>(sok ? sgm : 0) * nb32 + (kb * 2 + sb), sok);
        }
        const std::size_t kb_off = static_cast<std::size_t>(kb) * 68u;
#pragma unroll 1
        for (int it = 0; it < 3; ++it) {
            const int c  = tid + it * 256;
            const int r  = c / 6;
            const int k  = c - 6 * r;
            const int gn = ln0 + r;
            const std::uint32_t dst = sB_st + static_cast<std::uint32_t>(r * kQ8RawBStride + k * 16);
            if (gn < N) {
                const std::uint8_t* bp = w_q8_0 + static_cast<std::size_t>(gn) * w_row_bytes + kb_off;
                const std::uint8_t* aligned = reinterpret_cast<const std::uint8_t*>(
                    reinterpret_cast<std::uintptr_t>(bp) & ~std::uintptr_t(15)) + k * 16;
                if (aligned < bp + 68) {
                    if (gn + 1 < N || kb + 1 < KB || aligned + 16 <= bp + 68) {
                        cp16_pred(dst, aligned, true);
                    } else {
                        std::uint8_t* d8 = smem + 2 * kQ8RawSmemA + st * kQ8RawSmemB + r * kQ8RawBStride + k * 16;
                        for (int b = 0; b < 16; b += 2) {
                            *reinterpret_cast<std::uint16_t*>(d8 + b) =
                                (aligned + b < bp + 68) ? ld16_g(aligned + b) : 0u;
                        }
                    }
                }
            } else {
                cp16_pred(dst, w_q8_0, false);
            }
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

    // n0 (multiple of 128), wn*32 (multiple of 32), and j*8 (multiple of 8) are all 0 mod 4!
    // Therefore row_off16 depends ONLY on (lane_row % 4, KB, kb, w_base16) and is identical for all j=0..3!
    const int off_g_base  = (g * KB) & 3;
    const int off_c0_base = ((2 * t4) * KB) & 3;
    const int off_c1_base = ((2 * t4 + 1) * KB) & 3;

    for (int kb = 0; kb < KB; ++kb) {
        const int st = kb & 1;
        if (kb + 1 < KB) load_stage(st ^ 1, kb + 1);

        const std::uint32_t curA = smem_base + static_cast<std::uint32_t>(st * kQ8RawSmemA);
        const int b_base = 2 * kQ8RawSmemA + st * kQ8RawSmemB;
        const int as_base = 2 * kQ8RawSmemA + 2 * kQ8RawSmemB + st * kQ8RawSmemScA;
        const int off_b = static_cast<int>((w_base16 + (static_cast<std::uint32_t>((off_g_base + kb) & 3) << 2)) & 15u);
        const int off0  = static_cast<int>((w_base16 + (static_cast<std::uint32_t>((off_c0_base + kb) & 3) << 2)) & 15u);
        const int off1  = static_cast<int>((w_base16 + (static_cast<std::uint32_t>((off_c1_base + kb) & 3) << 2)) & 15u);

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            std::uint32_t b[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row_b = wn * 32 + j * 8 + g;
                const std::uint8_t* blk = smem + b_base + row_b * kQ8RawBStride + off_b;
                if constexpr (W_ALIGN4) {
                    if (ks == 0) {
                        const std::uint32_t u0 = *reinterpret_cast<const std::uint32_t*>(blk + 4 * t4);
                        const std::uint32_t u1 = *reinterpret_cast<const std::uint32_t*>(blk + 4 * t4 + 4);
                        b[j][0] = __byte_perm(u0, u1, 0x5432);
                        const std::uint32_t v0 = *reinterpret_cast<const std::uint32_t*>(blk + 16 + 4 * t4);
                        const std::uint32_t v1 = *reinterpret_cast<const std::uint32_t*>(blk + 20 + 4 * t4);
                        b[j][1] = __byte_perm(v0, v1, 0x5432);
                    } else {
                        b[j][0] = *reinterpret_cast<const std::uint32_t*>(blk + 36 + 4 * t4);
                        b[j][1] = *reinterpret_cast<const std::uint32_t*>(blk + 52 + 4 * t4);
                    }
                } else {
                    const std::uint8_t* pq = blk + (ks ? 36 : 2) + 4 * t4;
                    b[j][0] = static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(pq)) |
                              (static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(pq + 2)) << 16);
                    b[j][1] = static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(pq + 16)) |
                              (static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(pq + 18)) << 16);
                }
            }
            const float* curAs = reinterpret_cast<const float*>(smem + as_base);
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
                    const int c0 = wn * 32 + j * 8 + 2 * t4;
                    const float sb0 = half_u16(*reinterpret_cast<const std::uint16_t*>(smem + b_base + c0 * kQ8RawBStride + off0 + ks * 34));
                    const float sb1 = half_u16(*reinterpret_cast<const std::uint16_t*>(smem + b_base + (c0 + 1) * kQ8RawBStride + off1 + ks * 34));
                    int d[4];
                    mma_s8_m16n8k32_magic(d, a, b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(sa0 * sb0, dotf_magic(d[0]), acc[i][j][0]);
                    acc[i][j][1] = fmaf(sa0 * sb1, dotf_magic(d[1]), acc[i][j][1]);
                    acc[i][j][2] = fmaf(sa1 * sb0, dotf_magic(d[2]), acc[i][j][2]);
                    acc[i][j][3] = fmaf(sa1 * sb1, dotf_magic(d[3]), acc[i][j][3]);
                }
            }
        }

        if (kb + 1 < KB) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    const int m0 = s_meta[0];
    const int n0 = s_meta[1];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                if (row < M) {
                    if (col < N)     y_f32[static_cast<std::size_t>(row) * ldy + col]     = acc[i][j][2 * h];
                    if (col + 1 < N) y_f32[static_cast<std::size_t>(row) * ldy + col + 1] = acc[i][j][2 * h + 1];
                }
            }
        }
#else
    (void) xq; (void) xs; (void) w_q8_0; (void) y_f32; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

// 16B-Aligned DenseQ8Block256 (type=108) x Q8_1 INT8 TC 128x128x64:
//   - 100% 16-byte aligned cp.async.cg + ldmatrix.x4 on BOTH A and B (0 byte_perm ALU, 35.0 KiB SMEM!)
[[maybe_unused]] constexpr int kQ8PkSmemA  = kTileM * kTileK;               // 8,192 B
[[maybe_unused]] constexpr int kQ8PkSmemB  = kTileN * kTileK;               // 8,192 B
[[maybe_unused]] constexpr int kQ8PkSmemAs = kTileM * 2 * sizeof(float);    // 1,024 B
[[maybe_unused]] constexpr int kQ8PkSmemBs = kTileN * 2 * sizeof(std::uint16_t); // 512 B
[[maybe_unused]] constexpr int kQ8PkSmemTot = 2 * (kQ8PkSmemA + kQ8PkSmemB + kQ8PkSmemAs + kQ8PkSmemBs); // 35,840 B

__global__ void __launch_bounds__(kThreads, 2)
k_sm86_dense_q8_packed_128x128(const std::int8_t* __restrict__ xq, const float* __restrict__ xs,
                               const std::uint8_t* __restrict__ w_packed, float* __restrict__ y_f32,
                               int M, int N, int K, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) std::uint8_t smem[kQ8PkSmemTot];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int lr   = lane & 7;
    const int lmi  = lane >> 3;

    const int num_m   = (M + kTileM - 1) / kTileM;
    const int num_n   = (N + kTileN - 1) / kTileN;
    const int grp_sz  = kGrpM * num_n;
    const int grp_id  = static_cast<int>(blockIdx.x) / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int cur_m   = min(kGrpM, num_m - first_m);
    const int in_grp  = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
    const int bm      = first_m + (in_grp % cur_m);
    const int bn      = in_grp / cur_m;
    const int m0      = bm * kTileM;
    const int n0      = bn * kTileN;

    const int KB   = K >> 6;   // 64-elem stages
    const int NB32 = K >> 5;
    const std::size_t row_bytes_pk = static_cast<std::size_t>(K >> 8) * 272u;
    const std::uint32_t smem_base = smem_u32(smem);

    auto load_stage = [&](int st, int kb) {
        const std::uint32_t sA_st  = smem_base + static_cast<std::uint32_t>(st * kQ8PkSmemA);
        const std::uint32_t sB_st  = smem_base + static_cast<std::uint32_t>(2 * kQ8PkSmemA + st * kQ8PkSmemB);
        const std::uint32_t sAs_st = smem_base + static_cast<std::uint32_t>(2 * kQ8PkSmemA + 2 * kQ8PkSmemB + st * kQ8PkSmemAs);
        const std::uint32_t sBs_st = smem_base + static_cast<std::uint32_t>(2 * kQ8PkSmemA + 2 * kQ8PkSmemB + 2 * kQ8PkSmemAs + st * kQ8PkSmemBs);
        const int sb256 = kb >> 2;
        const int q64   = kb & 3;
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
                      xq + static_cast<std::size_t>(okm ? gm : 0) * K + static_cast<std::size_t>(kb) * 64 + c16 * 16, okm);
            cp16_pred(sB_st + static_cast<std::uint32_t>(swz),
                      w_packed + static_cast<std::size_t>(okn ? gn : 0) * row_bytes_pk +
                          static_cast<std::size_t>(sb256) * 272u + q64 * 64 + c16 * 16, okn);
        }
        {
            const int sr = tid >> 1;
            const int sb = tid & 1;
            const int gm = m0 + sr;
            const bool okm = gm < M;
            cp4_pred(sAs_st + static_cast<std::uint32_t>((sr * 2 + sb) * 4),
                     xs + static_cast<std::size_t>(okm ? gm : 0) * NB32 + (kb * 2 + sb), okm);
        }
        if (tid < 128) {
            const int gn = n0 + tid;
            const bool okn = gn < N;
            // 2 consecutive fp16 scales = 4 bytes, 4-byte aligned inside DenseQ8Block256::scales[q64*2]!
            cp4_pred(sBs_st + static_cast<std::uint32_t>(tid * 4),
                     w_packed + static_cast<std::size_t>(okn ? gn : 0) * row_bytes_pk +
                         static_cast<std::size_t>(sb256) * 272u + 256u + q64 * 4u, okn);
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
        if (kb + 1 < KB) load_stage(st ^ 1, kb + 1);

        const std::uint32_t curA = smem_base + static_cast<std::uint32_t>(st * kQ8PkSmemA);
        const std::uint32_t curB = smem_base + static_cast<std::uint32_t>(2 * kQ8PkSmemA + st * kQ8PkSmemB);
        const float* curAs = reinterpret_cast<const float*>(smem + 2 * kQ8PkSmemA + 2 * kQ8PkSmemB + st * kQ8PkSmemAs);
        const std::uint16_t* curBs = reinterpret_cast<const std::uint16_t*>(
            smem + 2 * kQ8PkSmemA + 2 * kQ8PkSmemB + 2 * kQ8PkSmemAs + st * kQ8PkSmemBs);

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
                    const int c0 = wn * 32 + j * 8 + 2 * t4;
                    const float sb0 = half_u16(curBs[c0 * 2 + ks]);
                    const float sb1 = half_u16(curBs[(c0 + 1) * 2 + ks]);
                    int d[4];
                    mma_s8_m16n8k32_magic(d, a, b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(sa0 * sb0, dotf_magic(d[0]), acc[i][j][0]);
                    acc[i][j][1] = fmaf(sa0 * sb1, dotf_magic(d[1]), acc[i][j][1]);
                    acc[i][j][2] = fmaf(sa1 * sb0, dotf_magic(d[2]), acc[i][j][2]);
                    acc[i][j][3] = fmaf(sa1 * sb1, dotf_magic(d[3]), acc[i][j][3]);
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
                    if (col < N)     y_f32[static_cast<std::size_t>(row) * ldy + col]     = acc[i][j][2 * h];
                    if (col + 1 < N) y_f32[static_cast<std::size_t>(row) * ldy + col + 1] = acc[i][j][2 * h + 1];
                }
            }
        }
#else
    (void) xq; (void) xs; (void) w_packed; (void) y_f32; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4: Optional Unabsorbed Flash-MLA Prefill (SWA-64h win-512, 2.1x-2.4x Fewer Attention FLOPs!)
//   - Converts/transposes wk_b [H, kv_lora, nope] -> [H * nope, kv_lora] FP16 and wv_b -> [H * v_head, kv_lora] FP16
//   - Expands K_nope[n_kv, H * nope] & V[n_kv, H * v_head] in ONE cuBLAS FP16 TC GEMM each
//   - Executes zero-spill FlashAttention-2 SWA TC kernel (BQ=32, BK=32, 8 warps = 256 threads, 39.6 KiB SMEM)
//     with window tile skipping + exact Hy4.1 attention sinks!

template <int WTYPE>
__global__ void __launch_bounds__(256)
k_swa_transpose_wkb_to_f16(const std::uint8_t* __restrict__ wk_b, __half* __restrict__ dst_t,
                           int n_head, int kv_lora, int nope) {
    // Source wk_b layout: [h, r (kv_lora), d (nope)]
    // Target dst_t layout: [h * nope + d, r (kv_lora)] -> contiguous for K_nope = kv_cmpr @ dst_t^T!
    const std::int64_t total = static_cast<std::int64_t>(n_head) * kv_lora * nope;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int d = static_cast<int>(i % nope);
        const std::int64_t hr = i / nope;
        const int r = static_cast<int>(hr % kv_lora);
        const int h = static_cast<int>(hr / kv_lora);
        float v = 0.0f;
        if constexpr (WTYPE == kTypeBF16) {
            v = ld_bf16_as_f32(reinterpret_cast<const std::uint16_t*>(wk_b)[i]);
        } else if constexpr (WTYPE == kTypeF16) {
            v = ld_f16_as_f32(reinterpret_cast<const std::uint16_t*>(wk_b)[i]);
        } else if constexpr (WTYPE == kTypeF32) {
            v = reinterpret_cast<const float*>(wk_b)[i];
        } else if constexpr (WTYPE == kTypeQ8_0) {
            const std::int64_t blk = i >> 5;
            const int sub = static_cast<int>(i & 31);
            const std::uint8_t* bp = wk_b + blk * 34u;
            const std::uint16_t dh = static_cast<std::uint16_t>(bp[0]) | (static_cast<std::uint16_t>(bp[1]) << 8);
            v = ld_f16_as_f32(dh) * static_cast<float>(static_cast<std::int8_t>(bp[2 + sub]));
        }
        dst_t[(static_cast<std::size_t>(h) * nope + d) * kv_lora + r] = __float2half_rn(v);
    }
}

template <int WTYPE>
__global__ void __launch_bounds__(256)
k_swa_cast_to_f16(const std::uint8_t* __restrict__ src, __half* __restrict__ dst, std::int64_t total) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        float v = 0.0f;
        if constexpr (WTYPE == kTypeBF16) {
            v = ld_bf16_as_f32(reinterpret_cast<const std::uint16_t*>(src)[i]);
        } else if constexpr (WTYPE == kTypeF16) {
            dst[i] = reinterpret_cast<const __half*>(src)[i];
            continue;
        } else if constexpr (WTYPE == kTypeF32) {
            v = reinterpret_cast<const float*>(src)[i];
        } else if constexpr (WTYPE == kTypeQ8_0) {
            const std::int64_t blk = i >> 5;
            const int sub = static_cast<int>(i & 31);
            const std::uint8_t* bp = src + blk * 34u;
            const std::uint16_t dh = static_cast<std::uint16_t>(bp[0]) | (static_cast<std::uint16_t>(bp[1]) << 8);
            v = ld_f16_as_f32(dh) * static_cast<float>(static_cast<std::int8_t>(bp[2 + sub]));
        }
        dst[i] = __float2half_rn(v);
    }
}

// FlashAttention-2 SWA Tensor-Core Kernel (BQ=32, BK=32, 8 warps = 256 threads, <= 40 KiB SMEM, 0 B spills!)
//   - Supports D_QK = nope + n_rot <= 256 (multiple of 16) and D_V <= 256 (multiple of 64, e.g. 128 or 256).
//   - Works with both FP16 and FP32 k_pe; skips KV tiles entirely outside [pos_min - win + 1, pos_max]!
[[maybe_unused]] constexpr int kSwaBQ = 32;
[[maybe_unused]] constexpr int kSwaBK = 32;

template <bool KPE_F16, int V_TILES_N8>
__global__ void __launch_bounds__(256, 2)
k_unabsorbed_swa_flash_mla_tc(
    const float* __restrict__ q,          // [n_tok, n_head, qk_head]
    const float* __restrict__ q_pe,       // [n_tok, n_head, n_rot]
    const __half* __restrict__ k_nope,    // [n_kv, n_head * nope]
    const void* __restrict__ k_pe,        // [n_kv, n_rot] (FP16 or FP32)
    const __half* __restrict__ v_exp,     // [n_kv, n_head * v_head]
    const float* __restrict__ sinks,      // [n_head] or nullptr
    const std::int32_t* __restrict__ q_pos,
    const std::int32_t* __restrict__ kv_pos,
    float* __restrict__ out,              // [n_tok, n_head, v_head]
    int n_tok, int n_kv, int n_head, int qk_head, int nope, int n_rot, int v_head,
    int causal_window, float kq_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kMaxD = 256;
    constexpr int kVColsPerWarp = V_TILES_N8 * 8;
    __shared__ __align__(128) __half sQ[kSwaBQ * kMaxD];     // 16,384 B
    __shared__ __align__(128) __half sKV[kSwaBK * kMaxD];    // 16,384 B (shared between K and V!)
    __shared__ __align__(16) float  sS[kSwaBQ * 36];         //  4,608 B
    __shared__ __align__(16) __half sP[kSwaBQ * 40];         //  2,560 B
    __shared__ float s_m[kSwaBQ];
    __shared__ float s_l[kSwaBQ];
    __shared__ float s_alpha[kSwaBQ];
    __shared__ int   s_qpos[kSwaBQ];
    __shared__ int   s_kpos[kSwaBK];
    __shared__ int   s_pos_min, s_pos_max;

    const int q0   = static_cast<int>(blockIdx.x) * kSwaBQ;
    const int h    = static_cast<int>(blockIdx.y);
    if (q0 >= n_tok || h >= n_head) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wq   = warp >> 2;  // 0..1 (16 queries each)
    const int wv   = warp & 3;   // 0..3 (8 keys each for QK^T; kVColsPerWarp V cols each for PV)
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int lr   = lane & 7;
    const int lmi  = lane >> 3;

    const int d_qk = nope + n_rot;  // <= 256, multiple of 16
    const int k_steps_qk = d_qk >> 4;
    const float kNegInf = neg_inf_f();

    // Load query positions + compute min/max query position for fast window tile skipping
    if (tid < kSwaBQ) {
        const int qi = q0 + tid;
        const int qp = (qi < n_tok) ? q_pos[qi] : -1;
        s_qpos[tid] = qp;
        s_m[tid] = (sinks != nullptr) ? sinks[h] : kNegInf;
        s_l[tid] = (sinks != nullptr) ? 1.0f : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int pmin = 2147483647, pmax = -2147483647;
        for (int i = 0; i < kSwaBQ; ++i) {
            if (q0 + i < n_tok) {
                if (s_qpos[i] < pmin) pmin = s_qpos[i];
                if (s_qpos[i] > pmax) pmax = s_qpos[i];
            }
        }
        s_pos_min = pmin;
        s_pos_max = pmax;
    }

    // Load sQ[32][d_qk] = [q_nope(0..nope), q_pe(0..n_rot)] into FP16 SMEM ONCE!
    const int q_total = kSwaBQ * d_qk;
    for (int idx = tid; idx < q_total; idx += 256) {
        const int r = idx / d_qk;
        const int d = idx - r * d_qk;
        const int qi = q0 + r;
        float val = 0.0f;
        if (qi < n_tok) {
            if (d < nope) {
                val = q[(static_cast<std::size_t>(qi) * n_head + h) * qk_head + d];
            } else {
                val = q_pe[(static_cast<std::size_t>(qi) * n_head + h) * n_rot + (d - nope)];
            }
        }
        sQ[r * kMaxD + d] = __float2half_rn(val);
    }
    __syncthreads();

    const int pos_min = s_pos_min;
    const int pos_max = s_pos_max;
    const std::uint32_t sQ_base  = smem_u32(sQ);
    const std::uint32_t sKV_base = smem_u32(sKV);
    const std::uint32_t sP_base  = smem_u32(sP);

    // Output accumulator registers (compile-time V_TILES_N8 -> 100% register-resident, 0 B stack frame!)
    float accO[V_TILES_N8][4];
#pragma unroll
    for (int j = 0; j < V_TILES_N8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) accO[j][e] = 0.0f;

    for (int j0 = 0; j0 < n_kv; j0 += kSwaBK) {
        // Quick window visibility test across all 32 keys in this KV tile
        int vis = 0;
        if (tid < kSwaBK) {
            const int kj = j0 + tid;
            const int kp = (kj < n_kv) ? kv_pos[kj] : 2147483647;
            s_kpos[tid] = kp;
            if (kj < n_kv && kp <= pos_max && (causal_window <= 0 || (pos_min - kp) < causal_window)) {
                vis = 1;
            }
        }
        if (__syncthreads_or(vis) == 0) continue;

        // 1) Load sK[32][d_qk] = [K_nope(h), k_pe] into sKV
        for (int idx = tid; idx < q_total; idx += 256) {
            const int r = idx / d_qk;
            const int d = idx - r * d_qk;
            const int kj = j0 + r;
            __half hv = __float2half(0.0f);
            if (kj < n_kv) {
                if (d < nope) {
                    hv = k_nope[static_cast<std::size_t>(kj) * (n_head * nope) + h * nope + d];
                } else {
                    const int rd = d - nope;
                    if constexpr (KPE_F16) {
                        hv = static_cast<const __half*>(k_pe)[static_cast<std::size_t>(kj) * n_rot + rd];
                    } else {
                        hv = __float2half_rn(static_cast<const float*>(k_pe)[static_cast<std::size_t>(kj) * n_rot + rd]);
                    }
                }
            }
            sKV[r * kMaxD + d] = hv;
        }
        __syncthreads();

        // 2) QK^T via FP16 TC m16n8k16: warp (wq, wv) owns 16 queries x 8 keys!
        float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ks = 0; ks < k_steps_qk; ++ks) {
            std::uint32_t a[4], b[2];
            const int row_a = wq * 16 + (lmi & 1) * 8 + lr;
            const int col_a = ks * 16 + (lmi >> 1) * 8;
            ldsm4_u32(a, sQ_base + static_cast<std::uint32_t>((row_a * kMaxD + col_a) * 2));
            const int row_b = wv * 8 + lr;
            const int col_b = ks * 16 + (lmi & 1) * 8;
            ldsm2_u32(b, sKV_base + static_cast<std::uint32_t>((row_b * kMaxD + col_b) * 2));
            mma_f16_m16n8k16(s_reg, a, b[0], b[1]);
        }

        // Apply kq_scale + exact causal/window mask and write sS[32][36]
        const int col0 = wv * 8 + 2 * t4;
        const int r0 = wq * 16 + g;
        const int r1 = r0 + 8;
        const int kp0 = s_kpos[col0];
        const int kp1 = s_kpos[col0 + 1];
        auto mask_score = [&](int qr, int col, int kp, float val) -> float {
            const int qi = q0 + qr;
            const int kj = j0 + col;
            if (qi >= n_tok || kj >= n_kv) return kNegInf;
            const int qp = s_qpos[qr];
            if (kp > qp || (causal_window > 0 && (qp - kp) >= causal_window)) return kNegInf;
            return val * kq_scale;
        };
        sS[r0 * 36 + col0]     = mask_score(r0, col0,     kp0, s_reg[0]);
        sS[r0 * 36 + col0 + 1] = mask_score(r0, col0 + 1, kp1, s_reg[1]);
        sS[r1 * 36 + col0]     = mask_score(r1, col0,     kp0, s_reg[2]);
        sS[r1 * 36 + col0 + 1] = mask_score(r1, col0 + 1, kp1, s_reg[3]);
        __syncthreads();

        // 3) Online softmax over the 32 keys for each of the 32 query rows (8 warps x 4 rows each -> 1 warp/row!)
        for (int ri = warp; ri < kSwaBQ; ri += 8) {
            const float sv = sS[ri * 36 + lane];
            float m_tile = sv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, o));
            const float m_old = s_m[ri];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_old == kNegInf || m_new == kNegInf) ? 1.0f : __expf(m_old - m_new);
            const float ev = (sv == kNegInf || m_new == kNegInf) ? 0.0f : __expf(sv - m_new);
            sP[ri * 40 + lane] = __float2half_rn(ev);
            float l_tile = ev;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, o);
            if (lane == 0) {
                s_m[ri] = m_new;
                s_l[ri] = s_l[ri] * alpha + l_tile;
                s_alpha[ri] = alpha;
            }
        }

        // 4) Load V[32][v_head] into sKV (reuses sKV cleanly after QK^T!)
        const int v_total = kSwaBK * v_head;
        for (int idx = tid; idx < v_total; idx += 256) {
            const int r = idx / v_head;
            const int d = idx - r * v_head;
            const int kj = j0 + r;
            sKV[r * kMaxD + d] = (kj < n_kv)
                ? v_exp[static_cast<std::size_t>(kj) * (n_head * v_head) + h * v_head + d]
                : __float2half(0.0f);
        }
        __syncthreads();

        // 5) Rescale accumulators by alpha + PV via FP16 TC m16n8k16 (2 k-steps of 16 across BK=32)
        const float al0 = s_alpha[wq * 16 + g];
        const float al1 = s_alpha[wq * 16 + g + 8];
#pragma unroll
        for (int j = 0; j < V_TILES_N8; ++j) {
            accO[j][0] *= al0;
            accO[j][1] *= al0;
            accO[j][2] *= al1;
            accO[j][3] *= al1;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            std::uint32_t p_frag[4];
            const int pr = wq * 16 + (lmi & 1) * 8 + lr;
            const int pc = ks * 16 + (lmi >> 1) * 8;
            ldsm4_u32(p_frag, sP_base + static_cast<std::uint32_t>((pr * 40 + pc) * 2));
#pragma unroll
            for (int vp = 0; vp < (V_TILES_N8 >> 1); ++vp) {
                std::uint32_t v_frag[4];
                const int vr = ks * 16 + (lmi & 1) * 8 + lr;
                const int vc = wv * kVColsPerWarp + vp * 16 + (lmi >> 1) * 8;
                ldsm4_trans_u32(v_frag, sKV_base + static_cast<std::uint32_t>((vr * kMaxD + vc) * 2));
                mma_f16_m16n8k16(accO[2 * vp + 0], p_frag, v_frag[0], v_frag[1]);
                mma_f16_m16n8k16(accO[2 * vp + 1], p_frag, v_frag[2], v_frag[3]);
            }
        }
        __syncthreads();
    }

    // Normalize and write out[n_tok, n_head, v_head] directly (0 scatter_heads_k needed!)
    const int qr0 = wq * 16 + g;
    const int qr1 = qr0 + 8;
    const float inv0 = (s_l[qr0] > 0.0f) ? (1.0f / s_l[qr0]) : 0.0f;
    const float inv1 = (s_l[qr1] > 0.0f) ? (1.0f / s_l[qr1]) : 0.0f;
    const int qi0 = q0 + qr0;
    const int qi1 = q0 + qr1;
#pragma unroll
    for (int j = 0; j < V_TILES_N8; ++j) {
        const int vc = wv * kVColsPerWarp + j * 8 + 2 * t4;
        if (qi0 < n_tok) {
            float* dst = out + (static_cast<std::size_t>(qi0) * n_head + h) * v_head + vc;
            dst[0] = accO[j][0] * inv0;
            dst[1] = accO[j][1] * inv0;
        }
        if (qi1 < n_tok) {
            float* dst = out + (static_cast<std::size_t>(qi1) * n_head + h) * v_head + vc;
            dst[0] = accO[j][2] * inv1;
            dst[1] = accO[j][3] * inv1;
        }
    }
#else
    (void) q; (void) q_pe; (void) k_nope; (void) k_pe; (void) v_exp; (void) sinks;
    (void) q_pos; (void) kv_pos; (void) out; (void) n_tok; (void) n_kv; (void) n_head;
    (void) qk_head; (void) nope; (void) n_rot; (void) v_head; (void) causal_window; (void) kq_scale;
#endif
}

// Portable fallback for sm_60..sm_75 (zero IDP4A, zero spills!)
template <bool KPE_F16>
__global__ void __launch_bounds__(256)
k_unabsorbed_swa_flash_mla_scalar(
    const float* __restrict__ q, const float* __restrict__ q_pe,
    const __half* __restrict__ k_nope, const void* __restrict__ k_pe,
    const __half* __restrict__ v_exp, const float* __restrict__ sinks,
    const std::int32_t* __restrict__ q_pos, const std::int32_t* __restrict__ kv_pos,
    float* __restrict__ out,
    int n_tok, int n_kv, int n_head, int qk_head, int nope, int n_rot, int v_head,
    int causal_window, float kq_scale) {
    const int qi = static_cast<int>(blockIdx.x);
    const int h  = static_cast<int>(blockIdx.y);
    if (qi >= n_tok || h >= n_head) return;
    const int tid = threadIdx.x;
    const int qp  = q_pos[qi];
    const float* q_row  = q + (static_cast<std::size_t>(qi) * n_head + h) * qk_head;
    const float* qp_row = q_pe + (static_cast<std::size_t>(qi) * n_head + h) * n_rot;
    const float kNegInf = neg_inf_f();

    __shared__ float s_red[8];
    __shared__ float s_m, s_l, s_al, s_w;
    if (tid == 0) {
        s_m = (sinks != nullptr) ? sinks[h] : kNegInf;
        s_l = (sinks != nullptr) ? 1.0f : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;  // v_head <= 256 -> 1 output element per thread!
    for (int kj = 0; kj < n_kv; ++kj) {
        const int kp = kv_pos[kj];
        if (kp > qp || (causal_window > 0 && (qp - kp) >= causal_window)) continue;
        float part = 0.0f;
        if (tid < nope) {
            part = q_row[tid] * __half2float(k_nope[static_cast<std::size_t>(kj) * (n_head * nope) + h * nope + tid]);
        } else if (tid < nope + n_rot) {
            const int rd = tid - nope;
            const float kv = KPE_F16
                ? __half2float(static_cast<const __half*>(k_pe)[static_cast<std::size_t>(kj) * n_rot + rd])
                : static_cast<const float*>(k_pe)[static_cast<std::size_t>(kj) * n_rot + rd];
            part = qp_row[rd] * kv;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
        if ((tid & 31) == 0) s_red[tid >> 5] = part;
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f;
            for (int w = 0; w < 8; ++w) dot += s_red[w];
            const float sc = dot * kq_scale;
            const float m_new = fmaxf(s_m, sc);
            const float al = (s_m == kNegInf) ? 1.0f : __expf(s_m - m_new);
            const float w = __expf(sc - m_new);
            s_l = s_l * al + w;
            s_m = m_new;
            s_al = al;
            s_w = w;
        }
        __syncthreads();
        if (tid < v_head) {
            const float vv = __half2float(v_exp[static_cast<std::size_t>(kj) * (n_head * v_head) + h * v_head + tid]);
            acc = fmaf(s_w, vv, acc * s_al);
        }
        __syncthreads();
    }
    if (tid < v_head) {
        const float inv = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
        out[(static_cast<std::size_t>(qi) * n_head + h) * v_head + tid] = acc * inv;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// String Parsing Helpers for Classifier

bool str_has(const char* s, const char* sub) noexcept {
    return s != nullptr && sub != nullptr && std::strstr(s, sub) != nullptr;
}

bool str_eq(const char* a, const char* b) noexcept {
    return a != nullptr && b != nullptr && std::strcmp(a, b) == 0;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public Classifier, Sizing & Telemetry Functions

DenseProjKind classify_tensor_name(const char* name, int* out_layer) noexcept {
    if (out_layer) *out_layer = -1;
    if (name == nullptr || name[0] == '\0') return DenseProjKind::Unknown;

    if (str_eq(name, "output.weight")) return DenseProjKind::LmHead;
    if (str_has(name, "hc_") && str_has(name, "_fn")) return DenseProjKind::HcFn;
    if (str_has(name, "engram")) return DenseProjKind::Engram;
    if (str_has(name, "indexer")) return DenseProjKind::Indexer;

    int layer = -1;
    const char* suffix = name;
    if (std::strncmp(name, "blk.", 4) == 0) {
        char* end = nullptr;
        const long parsed = std::strtol(name + 4, &end, 10);
        if (end != name + 4 && end != nullptr && *end == '.') {
            layer = static_cast<int>(parsed);
            suffix = end + 1;
        }
    }
    if (out_layer) *out_layer = layer;

    if (layer == 0) return DenseProjKind::FirstLayer;
    if (layer > kMaxSelectiveLayer) return DenseProjKind::MtpLayer;

    // Sensitive projections first
    if (str_has(suffix, "ffn_gate_inp"))    return DenseProjKind::Router;
    if (str_has(suffix, "attn_q_a."))       return DenseProjKind::AttnQA;
    if (str_has(suffix, "attn_k_b."))       return DenseProjKind::AttnKB;
    if (str_has(suffix, "attn_v_b."))       return DenseProjKind::AttnVB;
    if (str_has(suffix, "ffn_routed_"))     return DenseProjKind::RoutedLatent;

    // Strictly allowlisted giant low-sensitivity projections
    if (str_has(suffix, "attn_gate."))      return DenseProjKind::AttnGate;
    if (str_has(suffix, "attn_output."))    return DenseProjKind::AttnOutput;
    if (str_has(suffix, "ffn_gate_shexp.")) return DenseProjKind::ShexpGate;
    if (str_has(suffix, "ffn_up_shexp."))   return DenseProjKind::ShexpUp;
    if (str_has(suffix, "ffn_down_shexp.")) return DenseProjKind::ShexpDown;
    if (str_has(suffix, "attn_q_b."))       return DenseProjKind::AttnQB;

    // Optional A/B KLD-gated projection
    if (str_has(suffix, "attn_kv_a"))       return DenseProjKind::AttnKVA;

    if (str_has(suffix, "ffn_gate.") || str_has(suffix, "ffn_up.") || str_has(suffix, "ffn_down.")) {
        return DenseProjKind::DenseFfn;
    }
    return DenseProjKind::Unknown;
}

DeviceProfile query_device_profile(int dev) noexcept { return query_dev_impl(dev); }

std::size_t act_quant_bytes(ActFormat fmt, int M, int K) noexcept {
    if (M <= 0 || K <= 0 || (K & 63) != 0) return 0u;
    const std::size_t data_b = align256(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
    switch (fmt) {
        case ActFormat::Mxfp8Swizzled: {
            const std::size_t m_pad = static_cast<std::size_t>((M + 127) / 128);
            const std::size_t s_tiles = static_cast<std::size_t>(((K >> 5) + 3) / 4);
            return data_b + align256(m_pad * s_tiles * 512u);
        }
        case ActFormat::Mxfp8Linear:
            return data_b + align256(static_cast<std::size_t>(M) * static_cast<std::size_t>(K >> 5));
        case ActFormat::Fp8Block32:
        case ActFormat::Q8_1Block32:
            return data_b + align256(static_cast<std::size_t>(M) * static_cast<std::size_t>(K >> 5) * sizeof(float));
        default:
            return 0u;
    }
}

std::size_t weight_pack_bytes(ActFormat fmt, int N, int K) noexcept {
    return act_quant_bytes(fmt, N, K);
}

bool quantize_activation(const float* x_f32, int M, int K, ActFormat fmt,
                         void* dst_buf, std::size_t dst_bytes,
                         QuantizedAct& out_act, void* stream,
                         std::uint64_t stamp, Sm89AccumMode mode) {
    out_act = QuantizedAct{};
    if (x_f32 == nullptr || dst_buf == nullptr || M <= 0 || K <= 0 || (K & 63) != 0) return false;
    const std::size_t need = act_quant_bytes(fmt, M, K);
    if (need == 0u || dst_bytes < need) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<std::uint8_t*>(dst_buf);
    const std::size_t data_b = align256(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
    const std::int64_t total_blk32 = static_cast<std::int64_t>(M) * (K >> 5);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total_blk32 + 31) / 32, 65535));

    out_act.format     = fmt;
    out_act.data       = base;
    out_act.scales     = base + data_b;
    out_act.M          = M;
    out_act.K          = K;
    out_act.s_tiles    = ((K >> 5) + 3) / 4;
    out_act.stamp      = stamp;
    out_act.accum_mode = mode;

    switch (fmt) {
        case ActFormat::Mxfp8Swizzled: {
            const std::size_t sf_b = static_cast<std::size_t>((M + 127) / 128) *
                                     static_cast<std::size_t>(out_act.s_tiles) * 512u;
            if ((M & 127) != 0 || ((K >> 5) & 3) != 0) {
                (void) cudaMemsetAsync(out_act.scales, 127, sf_b, st);
            }
            k_quant_f32_to_mxfp8<true><<<grid, 256, 0, st>>>(
                x_f32, base, static_cast<std::uint8_t*>(out_act.scales), M, K, out_act.s_tiles);
            break;
        }
        case ActFormat::Mxfp8Linear:
            k_quant_f32_to_mxfp8<false><<<grid, 256, 0, st>>>(
                x_f32, base, static_cast<std::uint8_t*>(out_act.scales), M, K, out_act.s_tiles);
            break;
        case ActFormat::Fp8Block32:
            if (mode == Sm89AccumMode::Fp16Block) {
                k_quant_f32_to_fp8_b32<true><<<grid, 256, 0, st>>>(
                    x_f32, base, static_cast<float*>(out_act.scales), total_blk32);
            } else {
                k_quant_f32_to_fp8_b32<false><<<grid, 256, 0, st>>>(
                    x_f32, base, static_cast<float*>(out_act.scales), total_blk32);
            }
            break;
        case ActFormat::Q8_1Block32:
            k_quant_f32_to_q8_1_vec<<<grid, 256, 0, st>>>(
                x_f32, reinterpret_cast<std::int8_t*>(base), static_cast<float*>(out_act.scales), total_blk32);
            break;
        default:
            return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_act_quant_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool pack_weights_to_fp8_or_mxfp8(const void* src_weights, int weight_type,
                                  int row0, int N_slab, int K,
                                  ActFormat dst_fmt, void* dst_buf, std::size_t dst_bytes,
                                  void*& out_q, void*& out_sc, void* stream,
                                  Sm89AccumMode mode) {
    out_q = nullptr;
    out_sc = nullptr;
    if (src_weights == nullptr || dst_buf == nullptr || N_slab <= 0 || K <= 0 || (K & 63) != 0) return false;
    if (!weight_type_supported(weight_type)) return false;
    if (weight_type == kTypeQ8_0_Packed && (K & 255) != 0) return false;
    const std::size_t need = weight_pack_bytes(dst_fmt, N_slab, K);
    if (need == 0u || dst_bytes < need) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<std::uint8_t*>(dst_buf);
    const std::size_t data_b = align256(static_cast<std::size_t>(N_slab) * static_cast<std::size_t>(K));
    const std::int64_t total_blk32 = static_cast<std::int64_t>(N_slab) * (K >> 5);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total_blk32 + 31) / 32, 65535));
    const auto* src_u8 = static_cast<const std::uint8_t*>(src_weights);
    const int s_tiles = ((K >> 5) + 3) / 4;

    out_q  = base;
    out_sc = base + data_b;

    if (dst_fmt == ActFormat::Mxfp8Swizzled || dst_fmt == ActFormat::Mxfp8Linear) {
        const bool swz = (dst_fmt == ActFormat::Mxfp8Swizzled);
        if (swz && ((N_slab & 127) != 0 || ((K >> 5) & 3) != 0)) {
            const std::size_t sf_b = static_cast<std::size_t>((N_slab + 127) / 128) *
                                     static_cast<std::size_t>(s_tiles) * 512u;
            (void) cudaMemsetAsync(out_sc, 127, sf_b, st);
        }
        auto* sc_u8 = static_cast<std::uint8_t*>(out_sc);
        if (swz) {
            switch (weight_type) {
                case kTypeBF16:        k_pack_weights_mxfp8<kTypeBF16, true><<<grid, 256, 0, st>>>(src_u8, base, sc_u8, row0, N_slab, K, s_tiles); break;
                case kTypeF16:         k_pack_weights_mxfp8<kTypeF16, true><<<grid, 256, 0, st>>>(src_u8, base, sc_u8, row0, N_slab, K, s_tiles); break;
                case kTypeQ8_0:        k_pack_weights_mxfp8<kTypeQ8_0, true><<<grid, 256, 0, st>>>(src_u8, base, sc_u8, row0, N_slab, K, s_tiles); break;
                case kTypeQ8_0_Packed: k_pack_weights_mxfp8<kTypeQ8_0_Packed, true><<<grid, 256, 0, st>>>(src_u8, base, sc_u8, row0, N_slab, K, s_tiles); break;
                default: return false;
            }
        } else {
            switch (weight_type) {
                case kTypeBF16:        k_pack_weights_mxfp8<kTypeBF16, false><<<grid, 256, 0, st>>>(src_u8, base, sc_u8, row0, N_slab, K, s_tiles); break;
                case kTypeF16:         k_pack_weights_mxfp8<kTypeF16, false><<<grid, 256, 0, st>>>(src_u8, base, sc_u8, row0, N_slab, K, s_tiles); break;
                case kTypeQ8_0:        k_pack_weights_mxfp8<kTypeQ8_0, false><<<grid, 256, 0, st>>>(src_u8, base, sc_u8, row0, N_slab, K, s_tiles); break;
                case kTypeQ8_0_Packed: k_pack_weights_mxfp8<kTypeQ8_0_Packed, false><<<grid, 256, 0, st>>>(src_u8, base, sc_u8, row0, N_slab, K, s_tiles); break;
                default: return false;
            }
        }
    } else if (dst_fmt == ActFormat::Fp8Block32) {
        auto* sc_f = static_cast<float*>(out_sc);
        if (mode == Sm89AccumMode::Fp16Block) {
            switch (weight_type) {
                case kTypeBF16:        k_pack_weights_fp8_b32<kTypeBF16, true><<<grid, 256, 0, st>>>(src_u8, base, sc_f, row0, N_slab, K); break;
                case kTypeF16:         k_pack_weights_fp8_b32<kTypeF16, true><<<grid, 256, 0, st>>>(src_u8, base, sc_f, row0, N_slab, K); break;
                case kTypeQ8_0:        k_pack_weights_fp8_b32<kTypeQ8_0, true><<<grid, 256, 0, st>>>(src_u8, base, sc_f, row0, N_slab, K); break;
                case kTypeQ8_0_Packed: k_pack_weights_fp8_b32<kTypeQ8_0_Packed, true><<<grid, 256, 0, st>>>(src_u8, base, sc_f, row0, N_slab, K); break;
                default: return false;
            }
        } else {
            switch (weight_type) {
                case kTypeBF16:        k_pack_weights_fp8_b32<kTypeBF16, false><<<grid, 256, 0, st>>>(src_u8, base, sc_f, row0, N_slab, K); break;
                case kTypeF16:         k_pack_weights_fp8_b32<kTypeF16, false><<<grid, 256, 0, st>>>(src_u8, base, sc_f, row0, N_slab, K); break;
                case kTypeQ8_0:        k_pack_weights_fp8_b32<kTypeQ8_0, false><<<grid, 256, 0, st>>>(src_u8, base, sc_f, row0, N_slab, K); break;
                case kTypeQ8_0_Packed: k_pack_weights_fp8_b32<kTypeQ8_0_Packed, false><<<grid, 256, 0, st>>>(src_u8, base, sc_f, row0, N_slab, K); break;
                default: return false;
            }
        }
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool pack_weights_to_q8_packed(const void* src_weights, int weight_type,
                               int row0, int N_slab, int K,
                               void* dst_q8_packed, void* stream) {
    if (src_weights == nullptr || dst_q8_packed == nullptr || N_slab <= 0 || K <= 0 || (K & 255) != 0) return false;
    if (weight_type != kTypeBF16 && weight_type != kTypeF16) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    const std::int64_t total_blk32 = static_cast<std::int64_t>(N_slab) * (K >> 5);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total_blk32 + 31) / 32, 65535));
    const auto* src_u16 = static_cast<const std::uint16_t*>(src_weights);
    auto* dst_u8 = static_cast<std::uint8_t*>(dst_q8_packed);
    if (weight_type == kTypeBF16) {
        k_pack_fp_to_q8_packed<kTypeBF16><<<grid, 256, 0, st>>>(src_u16, dst_u8, row0, N_slab, K);
    } else {
        k_pack_fp_to_q8_packed<kTypeF16><<<grid, 256, 0, st>>>(src_u16, dst_u8, row0, N_slab, K);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool run_sm120_mxfp8_native_packed(const QuantizedAct& x_mxfp8_lin,
                                   const std::uint8_t* w_fp8, const std::uint8_t* w_ue8m0,
                                   float* y_f32, int N_slab, int ldy, void* stream) {
    const DeviceProfile prof = query_dev_impl(-1);
    if (!prof.native_mxfp8_available) return false;
    if (x_mxfp8_lin.format != ActFormat::Mxfp8Linear || x_mxfp8_lin.data == nullptr || x_mxfp8_lin.scales == nullptr)
        return false;
    if (w_fp8 == nullptr || w_ue8m0 == nullptr || y_f32 == nullptr || N_slab <= 0 || ldy < N_slab) return false;
    const unsigned nblk = static_cast<unsigned>(((x_mxfp8_lin.M + kTileM - 1) / kTileM) *
                                                ((N_slab + kTileN - 1) / kTileN));
    k_sm120_mxfp8_dense_128x128<<<nblk, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const std::uint8_t*>(x_mxfp8_lin.data),
        static_cast<const std::uint8_t*>(x_mxfp8_lin.scales),
        w_fp8, w_ue8m0, y_f32, x_mxfp8_lin.M, N_slab, x_mxfp8_lin.K, ldy);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_sm120_native_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool run_sm89_fp8_packed(const QuantizedAct& x_fp8,
                         const std::uint8_t* w_fp8, const float* w_sc,
                         float* y_f32, int N_slab, int ldy, void* stream) {
    const DeviceProfile prof = query_dev_impl(-1);
    if (!prof.sm89_fp8_available) return false;
    if (x_fp8.format != ActFormat::Fp8Block32 || x_fp8.data == nullptr || x_fp8.scales == nullptr) return false;
    if (w_fp8 == nullptr || w_sc == nullptr || y_f32 == nullptr || N_slab <= 0 || ldy < N_slab) return false;
    const unsigned nblk = static_cast<unsigned>(((x_fp8.M + kTileM - 1) / kTileM) *
                                                ((N_slab + kTileN - 1) / kTileN));
    const auto st = static_cast<cudaStream_t>(stream);
    if (x_fp8.accum_mode == Sm89AccumMode::Fp16Block) {
        k_sm89_fp8_dense_128x128<true><<<nblk, kThreads, 0, st>>>(
            static_cast<const std::uint8_t*>(x_fp8.data), static_cast<const float*>(x_fp8.scales),
            w_fp8, w_sc, y_f32, x_fp8.M, N_slab, x_fp8.K, ldy);
    } else {
        k_sm89_fp8_dense_128x128<false><<<nblk, kThreads, 0, st>>>(
            static_cast<const std::uint8_t*>(x_fp8.data), static_cast<const float*>(x_fp8.scales),
            w_fp8, w_sc, y_f32, x_fp8.M, N_slab, x_fp8.K, ldy);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_sm89_fp8_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool run_sm86_block32_q8(const QuantizedAct& x_q8, const void* weights, int weight_type,
                         float* y_f32, int N_slab, int ldy, void* stream) {
    const DeviceProfile prof = query_dev_impl(-1);
    if (!prof.sm86_int8_available) return false;
    if (x_q8.format != ActFormat::Q8_1Block32 || x_q8.data == nullptr || x_q8.scales == nullptr) return false;
    if (weights == nullptr || y_f32 == nullptr || N_slab <= 0 || ldy < N_slab) return false;
    if (weight_type != kTypeQ8_0 && weight_type != kTypeQ8_0_Packed) return false;
    if (weight_type == kTypeQ8_0_Packed && (x_q8.K & 255) != 0) return false;

    const unsigned nblk = static_cast<unsigned>(((x_q8.M + kTileM - 1) / kTileM) *
                                                ((N_slab + kTileN - 1) / kTileN));
    const auto st = static_cast<cudaStream_t>(stream);
    if (weight_type == kTypeQ8_0_Packed) {
        k_sm86_dense_q8_packed_128x128<<<nblk, kThreads, 0, st>>>(
            static_cast<const std::int8_t*>(x_q8.data), static_cast<const float*>(x_q8.scales),
            static_cast<const std::uint8_t*>(weights), y_f32, x_q8.M, N_slab, x_q8.K, ldy);
    } else if ((reinterpret_cast<std::uintptr_t>(weights) & 3u) == 0u) {
        k_sm86_dense_q8_raw_128x128<true><<<nblk, kThreads, 0, st>>>(
            static_cast<const std::int8_t*>(x_q8.data), static_cast<const float*>(x_q8.scales),
            static_cast<const std::uint8_t*>(weights), y_f32, x_q8.M, N_slab, x_q8.K, ldy);
    } else {
        k_sm86_dense_q8_raw_128x128<false><<<nblk, kThreads, 0, st>>>(
            static_cast<const std::int8_t*>(x_q8.data), static_cast<const float*>(x_q8.scales),
            static_cast<const std::uint8_t*>(weights), y_f32, x_q8.M, N_slab, x_q8.K, ldy);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_sm86_i8_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

KldReport evaluate_kld(const float* ref_out, const float* test_out, int n_rows, int cols,
                       double per_proj_limit, double golden36_limit) noexcept {
    KldReport rep{};
    if (ref_out == nullptr || test_out == nullptr || n_rows <= 0 || cols <= 0) return rep;
    double sum_kld = 0.0, max_kld = 0.0;
    double dot = 0.0, nr = 0.0, nt = 0.0, max_abs = 0.0;
    int top1 = 0;

    for (int r = 0; r < n_rows; ++r) {
        const float* pr = ref_out + static_cast<std::size_t>(r) * cols;
        const float* pt = test_out + static_cast<std::size_t>(r) * cols;
        double mr = -1e300, mt = -1e300;
        int ar = 0, at = 0;
        for (int c = 0; c < cols; ++c) {
            const double vr = static_cast<double>(pr[c]);
            const double vt = static_cast<double>(pt[c]);
            if (vr > mr) { mr = vr; ar = c; }
            if (vt > mt) { mt = vt; at = c; }
            dot += vr * vt;
            nr  += vr * vr;
            nt  += vt * vt;
            const double ad = std::fabs(vr - vt);
            if (ad > max_abs) max_abs = ad;
        }
        if (ar == at) ++top1;
        double zr = 0.0, zt = 0.0;
        for (int c = 0; c < cols; ++c) {
            zr += std::exp(static_cast<double>(pr[c]) - mr);
            zt += std::exp(static_cast<double>(pt[c]) - mt);
        }
        const double lzr = mr + std::log(zr);
        const double lzt = mt + std::log(zt);
        double rkld = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double lp = static_cast<double>(pr[c]) - lzr;
            const double lq = static_cast<double>(pt[c]) - lzt;
            rkld += std::exp(lp) * (lp - lq);
        }
        if (rkld < 0.0) rkld = 0.0;
        sum_kld += rkld;
        if (rkld > max_kld) max_kld = rkld;
    }

    rep.mean_kld        = sum_kld / static_cast<double>(n_rows);
    rep.max_kld         = max_kld;
    rep.cosine_sim      = (nr > 0.0 && nt > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nt))) : 1.0;
    rep.max_abs_diff    = max_abs;
    rep.top1_match_rate = static_cast<double>(top1) / static_cast<double>(n_rows);
    rep.pass_per_proj   = (rep.mean_kld <= per_proj_limit);
    rep.pass_golden36   = (rep.mean_kld <= golden36_limit);
    return rep;
}

// ---------------------------------------------------------------------------------------------------------------
// SelectiveDensePrefill Unified Executor (Zero Extra Persistent VRAM by Default!)

struct SelectiveDensePrefill::Impl {
    struct CachedWeight {
        const void* key = nullptr;
        int N = 0, K = 0, weight_type = 0;
        ActFormat fmt = ActFormat::None;
        void* buf = nullptr;
        void* q_ptr = nullptr;
        void* sc_ptr = nullptr;
        std::size_t bytes = 0;
    };

    struct LtAlgoEntry {
        int M = 0, N = 0, K = 0, ldy = 0;
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };

    struct ActCacheEntry {
        std::uint64_t stamp = 0;
        const float* x_ptr = nullptr;
        QuantizedAct act{};
    };

    cublasLtHandle_t lt_handle = nullptr;
    cudaStream_t stream = nullptr;
    std::uint8_t* wscratch = nullptr;
    std::size_t wscratch_bytes = 0;
    void* cublas_ws = nullptr;
    std::size_t cublas_ws_bytes = 0;
    DeviceProfile dev{};

    // Configurable knobs (zero-env defaults)
    bool allow_kv_a = false;
    Sm89AccumMode sm89_mode = Sm89AccumMode::Fp32Accum;
    ArchFastPath forced_path = ArchFastPath::Disabled;  // Disabled == auto
    bool force_native_sm120 = false;

    // Optional bounded persistent weight cache (budget_bytes == 0 by default -> 0 B extra persistent VRAM!)
    std::size_t cache_budget = 0;
    std::size_t cache_reserve = (4ull << 30);
    std::size_t cache_used = 0;
    std::vector<CachedWeight> weight_cache;

    // Small per-pass activation reuse table (avoids re-quantizing X across sibling projections!)
    static constexpr int kActCacheCap = 8;
    ActCacheEntry act_cache[kActCacheCap]{};
    int act_cached = 0;

    // Cached cublasLt heuristics keyed by (M, N, K, ldy)
    static constexpr int kLtAlgoCap = 32;
    LtAlgoEntry lt_algos[kLtAlgoCap]{};
    int lt_algo_next = 0;

    void clear_weights() {
        for (const auto& e : weight_cache) {
            if (e.buf != nullptr) (void) cudaFree(e.buf);
        }
        weight_cache.clear();
        if (cache_used > 0) {
            g_persistent_cache_bytes.fetch_sub(cache_used, std::memory_order_relaxed);
            cache_used = 0;
        }
    }

    ~Impl() {
        clear_weights();
        if (lt_handle != nullptr) (void) cublasLtDestroy(lt_handle);
    }

    ArchFastPath effective_path(int weight_type) const noexcept {
        if (dev.cc == 121 || dev.integrated) {
            g_gb10_blocked.fetch_add(1, std::memory_order_relaxed);
            return ArchFastPath::Disabled;
        }
        if (forced_path != ArchFastPath::Disabled) {
            if (forced_path == ArchFastPath::BlackwellSm120Mxfp8 && !dev.native_mxfp8_available)
                return ArchFastPath::Disabled;
            if (forced_path == ArchFastPath::AdaSm89Block32Fp8 && !dev.sm89_fp8_available)
                return ArchFastPath::Disabled;
            if (forced_path == ArchFastPath::AmpereSm86Block32Int8 && !dev.sm86_int8_available)
                return ArchFastPath::Disabled;
            return forced_path;
        }
        return select_arch_fast_path(dev.cc, dev.integrated, weight_type);
    }

    ActFormat act_format_for(ArchFastPath path) const noexcept {
        switch (path) {
            case ArchFastPath::BlackwellSm120Mxfp8:
                return (!force_native_sm120 && dev.cublaslt_mxfp8_available)
                           ? ActFormat::Mxfp8Swizzled
                           : ActFormat::Mxfp8Linear;
            case ArchFastPath::AdaSm89Block32Fp8:
                return ActFormat::Fp8Block32;
            case ArchFastPath::AmpereSm86Block32Int8:
                return ActFormat::Q8_1Block32;
            default:
                return ActFormat::None;
        }
    }

    bool lookup_or_cache_weight(const void* weights, int weight_type, int N, int K, ActFormat fmt,
                                void*& out_q, void*& out_sc) {
        out_q = nullptr;
        out_sc = nullptr;
        if (cache_budget == 0 || weights == nullptr) return false;
        for (const auto& e : weight_cache) {
            if (e.key == weights && e.N == N && e.K == K && e.weight_type == weight_type && e.fmt == fmt) {
                out_q = e.q_ptr;
                out_sc = e.sc_ptr;
                g_sm120_cache_hits.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        const std::size_t need = weight_pack_bytes(fmt, N, K);
        if (need == 0u || cache_used + need > cache_budget) return false;
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b <= need + cache_reserve) {
            (void) cudaGetLastError();
            return false;
        }
        void* buf = nullptr;
        if (cudaMalloc(&buf, need) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        void* q_p = nullptr;
        void* sc_p = nullptr;
        if (!pack_weights_to_fp8_or_mxfp8(weights, weight_type, 0, N, K, fmt, buf, need, q_p, sc_p, stream, sm89_mode)) {
            (void) cudaFree(buf);
            return false;
        }
        weight_cache.push_back(CachedWeight{weights, N, K, weight_type, fmt, buf, q_p, sc_p, need});
        cache_used += need;
        g_persistent_cache_bytes.fetch_add(need, std::memory_order_relaxed);
        out_q = q_p;
        out_sc = sc_p;
        return true;
    }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    bool run_cublaslt_mxfp8(const QuantizedAct& x_q, const void* w_fp8, const void* w_sf,
                            float* y_f32, int N_slab, int ldy) {
        if (lt_handle == nullptr || x_q.format != ActFormat::Mxfp8Swizzled) return false;
        if (w_fp8 == nullptr || w_sf == nullptr || y_f32 == nullptr || N_slab <= 0 || ldy < N_slab) return false;

        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr, lD = nullptr;
        auto cleanup = [&]() {
            if (lD)   (void) cublasLtMatrixLayoutDestroy(lD);
            if (lC)   (void) cublasLtMatrixLayoutDestroy(lC);
            if (lB)   (void) cublasLtMatrixLayoutDestroy(lB);
            if (lA)   (void) cublasLtMatrixLayoutDestroy(lA);
            if (desc) (void) cublasLtMatmulDescDestroy(desc);
        };

        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return false;
        }
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        const std::int32_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        const void* a_sc = w_sf;
        const void* b_sc = x_q.scales;

        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc, sizeof(a_sc)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, x_q.K, N_slab, x_q.K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, x_q.K, x_q.M, x_q.K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, N_slab, x_q.M, ldy) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&lD, CUDA_R_32F, N_slab, x_q.M, ldy) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return false;
        }

        const cublasLtMatmulAlgo_t* chosen_algo = nullptr;
        for (int i = 0; i < kLtAlgoCap; ++i) {
            if (lt_algos[i].valid && lt_algos[i].M == x_q.M && lt_algos[i].N == N_slab &&
                lt_algos[i].K == x_q.K && lt_algos[i].ldy == ldy) {
                chosen_algo = &lt_algos[i].algo;
                break;
            }
        }
        if (chosen_algo == nullptr) {
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
                cleanup();
                return false;
            }
            const std::size_t ws_lim = cublas_ws ? cublas_ws_bytes : 0u;
            (void) cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &ws_lim, sizeof(ws_lim));
            cublasLtMatmulHeuristicResult_t heur[4]{};
            int returned = 0;
            const cublasStatus_t hs =
                cublasLtMatmulAlgoGetHeuristic(lt_handle, desc, lA, lB, lC, lD, pref, 4, heur, &returned);
            (void) cublasLtMatmulPreferenceDestroy(pref);
            if (hs != CUBLAS_STATUS_SUCCESS || returned <= 0) {
                cleanup();
                return false;
            }
            LtAlgoEntry& slot = lt_algos[lt_algo_next];
            lt_algo_next = (lt_algo_next + 1) % kLtAlgoCap;
            slot.M = x_q.M; slot.N = N_slab; slot.K = x_q.K; slot.ldy = ldy;
            slot.algo = heur[0].algo;
            slot.valid = true;
            chosen_algo = &slot.algo;
        }

        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t rc = cublasLtMatmul(
            lt_handle, desc, &alpha, w_fp8, lA, x_q.data, lB, &beta,
            y_f32, lC, y_f32, lD, chosen_algo,
            cublas_ws, cublas_ws ? cublas_ws_bytes : 0u, stream);
        cleanup();
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
        g_sm120_lt_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
#else
    bool run_cublaslt_mxfp8(const QuantizedAct&, const void*, const void*, float*, int, int) { return false; }
#endif

    // Compute maximum row-slab (multiple of 128) fitting inside `avail_bytes` for transient weight packing.
    static int max_rows_for_scratch(ActFormat fmt, int N_total, int K, std::size_t avail_bytes) noexcept {
        if (N_total <= 0 || K <= 0 || avail_bytes == 0u) return 0;
        if (weight_pack_bytes(fmt, N_total, K) <= avail_bytes) return N_total;
        // Row bytes upper bound per row (conservative, rounded up to 128-row slab)
        const std::size_t per_row =
            static_cast<std::size_t>(K) +
            ((fmt == ActFormat::Fp8Block32 || fmt == ActFormat::Q8_1Block32)
                 ? static_cast<std::size_t>(K >> 5) * sizeof(float)
                 : static_cast<std::size_t>(((K >> 5) + 3) / 4) * 4u) + 8u;
        if (avail_bytes <= 1024u) return 0;
        int nr = static_cast<int>((avail_bytes - 1024u) / per_row);
        nr = (nr / 128) * 128;
        while (nr >= 128 && weight_pack_bytes(fmt, nr, K) > avail_bytes) nr -= 128;
        return std::min(nr, N_total);
    }

    bool execute_with_prequant(const DenseProjQuery& q, const QuantizedAct& x_q,
                               const void* weights, float* y_f32,
                               void* slab_scratch, std::size_t slab_bytes) {
        const ArchFastPath path = effective_path(q.weight_type);
        if (path == ArchFastPath::Disabled) return false;

        if (path == ArchFastPath::BlackwellSm120Mxfp8) {
            const ActFormat wfmt = x_q.format;
            if (wfmt != ActFormat::Mxfp8Swizzled && wfmt != ActFormat::Mxfp8Linear) return false;

            // Optional bounded cache hit (only active if caller explicitly configured budget > 0)
            void* w_q = nullptr;
            void* w_sc = nullptr;
            if (lookup_or_cache_weight(weights, q.weight_type, q.N, q.K, wfmt, w_q, w_sc)) {
                if (wfmt == ActFormat::Mxfp8Swizzled) {
                    return run_cublaslt_mxfp8(x_q, w_q, w_sc, y_f32, q.N, q.N);
                }
                return run_sm120_mxfp8_native_packed(x_q, static_cast<const std::uint8_t*>(w_q),
                                                     static_cast<const std::uint8_t*>(w_sc),
                                                     y_f32, q.N, q.N, stream);
            }

            // Default 0 B extra persistent VRAM path: transient vectorized pack into reused scratch (with row-slabbing!)
            if (slab_scratch == nullptr || slab_bytes == 0u) return false;
            const int rows_per = max_rows_for_scratch(wfmt, q.N, q.K, slab_bytes);
            if (rows_per <= 0) return false;
            for (int r0 = 0; r0 < q.N; r0 += rows_per) {
                const int nr = std::min(rows_per, q.N - r0);
                if (!pack_weights_to_fp8_or_mxfp8(weights, q.weight_type, r0, nr, q.K,
                                                  wfmt, slab_scratch, slab_bytes, w_q, w_sc, stream, sm89_mode))
                    return false;
                g_sm120_trans_packs.fetch_add(1, std::memory_order_relaxed);
                bool ok = false;
                if (wfmt == ActFormat::Mxfp8Swizzled) {
                    ok = run_cublaslt_mxfp8(x_q, w_q, w_sc, y_f32 + r0, nr, q.N);
                } else {
                    ok = run_sm120_mxfp8_native_packed(x_q, static_cast<const std::uint8_t*>(w_q),
                                                       static_cast<const std::uint8_t*>(w_sc),
                                                       y_f32 + r0, nr, q.N, stream);
                }
                if (!ok) return false;
            }
            return true;
        }

        if (path == ArchFastPath::AdaSm89Block32Fp8) {
            if (x_q.format != ActFormat::Fp8Block32 || slab_scratch == nullptr || slab_bytes == 0u) return false;
            // Strictly cap reused FP8 scratch <= 96 MiB on Ada (prevents 4090 mla_output VRAM pressure!).
            const std::size_t ada_cap = std::min(slab_bytes, kAdaReusedFp8ScratchCapBytes);
            const int rows_per = max_rows_for_scratch(ActFormat::Fp8Block32, q.N, q.K, ada_cap);
            if (rows_per <= 0) return false;
            for (int r0 = 0; r0 < q.N; r0 += rows_per) {
                const int nr = std::min(rows_per, q.N - r0);
                void* w_q = nullptr;
                void* w_sc = nullptr;
                if (!pack_weights_to_fp8_or_mxfp8(weights, q.weight_type, r0, nr, q.K,
                                                  ActFormat::Fp8Block32, slab_scratch, ada_cap,
                                                  w_q, w_sc, stream, sm89_mode))
                    return false;
                g_sm89_trans_packs.fetch_add(1, std::memory_order_relaxed);
                if (!run_sm89_fp8_packed(x_q, static_cast<const std::uint8_t*>(w_q),
                                         static_cast<const float*>(w_sc), y_f32 + r0, nr, q.N, stream))
                    return false;
            }
            return true;
        }

        if (path == ArchFastPath::AmpereSm86Block32Int8) {
            if (x_q.format != ActFormat::Q8_1Block32) return false;
            g_sm86_w8a8_blocked.fetch_add(1, std::memory_order_relaxed);
            if (q.weight_type == kTypeQ8_0 || q.weight_type == kTypeQ8_0_Packed) {
                // In-place zero-copy Q8_0 / Q8_0_Packed x Q8_1 INT8 TC (0 B weight scratch!)
                return run_sm86_block32_q8(x_q, weights, q.weight_type, y_f32, q.N, q.N, stream);
            }
            // BF16 / F16 on sm_86: transient block-32 pack into DenseQ8Block256 inside reused scratch (#10804-safe!)
            if ((q.K & 255) != 0 || slab_scratch == nullptr || slab_bytes == 0u) return false;
            const std::size_t row_pk_b = static_cast<std::size_t>(q.K >> 8) * 272u;
            int rows_per = static_cast<int>(slab_bytes / row_pk_b);
            if (rows_per >= q.N) rows_per = q.N;
            else rows_per = (rows_per / 128) * 128;
            if (rows_per <= 0) return false;
            for (int r0 = 0; r0 < q.N; r0 += rows_per) {
                const int nr = std::min(rows_per, q.N - r0);
                if (!pack_weights_to_q8_packed(weights, q.weight_type, r0, nr, q.K, slab_scratch, stream))
                    return false;
                if (!run_sm86_block32_q8(x_q, slab_scratch, kTypeQ8_0_Packed, y_f32 + r0, nr, q.N, stream))
                    return false;
            }
            return true;
        }
        return false;
    }
};

SelectiveDensePrefill::SelectiveDensePrefill() : p_(new Impl()) {}
SelectiveDensePrefill::~SelectiveDensePrefill() = default;

bool SelectiveDensePrefill::init_external(void* stream, void* wscratch, std::size_t wscratch_bytes,
                                          void* cublas_workspace, std::size_t cublas_ws_bytes,
                                          std::string& err) {
    Impl& s = *p_;
    s.clear_weights();
    if (s.lt_handle != nullptr) {
        (void) cublasLtDestroy(s.lt_handle);
        s.lt_handle = nullptr;
    }
    if (wscratch == nullptr || wscratch_bytes == 0u) {
        err = "SelectiveDensePrefill: caller-owned wscratch required";
        return false;
    }
    s.dev = query_dev_impl(-1);
    s.stream = static_cast<cudaStream_t>(stream);
    s.wscratch = static_cast<std::uint8_t*>(wscratch);
    s.wscratch_bytes = wscratch_bytes;
    s.cublas_ws = cublas_workspace;
    s.cublas_ws_bytes = cublas_ws_bytes;
    s.act_cached = 0;
    for (int i = 0; i < Impl::kLtAlgoCap; ++i) s.lt_algos[i].valid = false;

    if (s.dev.cublaslt_mxfp8_available) {
        if (cublasLtCreate(&s.lt_handle) != CUBLAS_STATUS_SUCCESS) {
            s.lt_handle = nullptr;  // Cleanly falls back to native sm_120a mxf8f6f4 PTX kernel!
        }
    }
    return true;
}

bool SelectiveDensePrefill::set_stream(void* stream) {
    p_->stream = static_cast<cudaStream_t>(stream);
    return true;
}

void SelectiveDensePrefill::begin_pass() noexcept {
    p_->act_cached = 0;
}

void SelectiveDensePrefill::set_weight_cache_budget(std::size_t budget_bytes, std::size_t vram_reserve_bytes) {
    p_->cache_budget = budget_bytes;
    p_->cache_reserve = vram_reserve_bytes;
    if (budget_bytes == 0u) p_->clear_weights();
}

void SelectiveDensePrefill::clear_weight_cache() { p_->clear_weights(); }
std::size_t SelectiveDensePrefill::weight_cache_bytes() const noexcept { return p_->cache_used; }
void SelectiveDensePrefill::set_allow_kv_a(bool allow) noexcept { p_->allow_kv_a = allow; }
void SelectiveDensePrefill::set_sm89_accum_mode(Sm89AccumMode mode) noexcept { p_->sm89_mode = mode; }
void SelectiveDensePrefill::set_force_arch_path(ArchFastPath forced) noexcept { p_->forced_path = forced; }
void SelectiveDensePrefill::set_force_native_sm120(bool force_native) noexcept { p_->force_native_sm120 = force_native; }

bool SelectiveDensePrefill::can_run(const DenseProjQuery& q) const noexcept {
    DenseProjQuery eff = q;
    eff.allow_kv_a = eff.allow_kv_a || p_->allow_kv_a;
    if (!is_eligible_for_fast_pp(eff)) return false;
    return p_->effective_path(eff.weight_type) != ArchFastPath::Disabled;
}

bool SelectiveDensePrefill::gemm(const DenseProjQuery& q, const float* x_f32, const void* weights, float* y_f32,
                                 void* act_scratch, std::size_t act_scratch_bytes, std::uint64_t act_stamp) {
    Impl& s = *p_;
    DenseProjQuery eff = q;
    eff.allow_kv_a = eff.allow_kv_a || s.allow_kv_a;

    if (!is_eligible_for_fast_pp(eff)) {
        g_classified_exact.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const ArchFastPath path = s.effective_path(eff.weight_type);
    if (path == ArchFastPath::Disabled || x_f32 == nullptr || weights == nullptr || y_f32 == nullptr) {
        g_classified_exact.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_classified_fast.fetch_add(1, std::memory_order_relaxed);

    const ActFormat fmt = s.act_format_for(path);

    // 1) Check sibling activation reuse cache (quantize X ONCE per layer!)
    if (act_stamp != 0u) {
        for (int i = 0; i < s.act_cached; ++i) {
            const auto& e = s.act_cache[i];
            if (e.stamp == act_stamp && e.act.format == fmt && e.act.M == eff.M && e.act.K == eff.K &&
                e.act.accum_mode == s.sm89_mode) {
                g_act_quant_reused.fetch_add(1, std::memory_order_relaxed);
                return s.execute_with_prequant(eff, e.act, weights, y_f32, s.wscratch, s.wscratch_bytes);
            }
        }
    }

    // 2) Quantize X either into caller's act_scratch (preferred for sibling reuse) or front of wscratch.
    const std::size_t need_x = act_quant_bytes(fmt, eff.M, eff.K);
    if (need_x == 0u) return false;

    void* x_dst = nullptr;
    std::size_t x_dst_bytes = 0u;
    void* slab_ptr = s.wscratch;
    std::size_t slab_bytes = s.wscratch_bytes;
    bool cacheable_act = false;

    if (act_scratch != nullptr && act_scratch_bytes >= need_x) {
        x_dst = act_scratch;
        x_dst_bytes = act_scratch_bytes;
        cacheable_act = (act_stamp != 0u);
    } else if (s.wscratch != nullptr && s.wscratch_bytes >= need_x) {
        x_dst = s.wscratch;
        x_dst_bytes = need_x;
        const std::size_t off = align256(need_x);
        slab_ptr = (off < s.wscratch_bytes) ? (s.wscratch + off) : nullptr;
        slab_bytes = (off < s.wscratch_bytes) ? (s.wscratch_bytes - off) : 0u;
    } else {
        return false;
    }

    QuantizedAct x_q{};
    if (!quantize_activation(x_f32, eff.M, eff.K, fmt, x_dst, x_dst_bytes, x_q, s.stream, act_stamp, s.sm89_mode)) {
        return false;
    }
    if (cacheable_act && s.act_cached < Impl::kActCacheCap) {
        s.act_cache[s.act_cached++] = Impl::ActCacheEntry{act_stamp, x_f32, x_q};
    }

    return s.execute_with_prequant(eff, x_q, weights, y_f32, slab_ptr, slab_bytes);
}

bool SelectiveDensePrefill::gemm_prequant(const DenseProjQuery& q, const QuantizedAct& x_q,
                                          const void* weights, float* y_f32) {
    Impl& s = *p_;
    DenseProjQuery eff = q;
    eff.allow_kv_a = eff.allow_kv_a || s.allow_kv_a;

    if (!is_eligible_for_fast_pp(eff)) {
        g_classified_exact.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const ArchFastPath path = s.effective_path(eff.weight_type);
    if (path == ArchFastPath::Disabled || weights == nullptr || y_f32 == nullptr) {
        g_classified_exact.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (x_q.M != eff.M || x_q.K != eff.K || x_q.data == nullptr || x_q.scales == nullptr) return false;
    g_classified_fast.fetch_add(1, std::memory_order_relaxed);
    return s.execute_with_prequant(eff, x_q, weights, y_f32, s.wscratch, s.wscratch_bytes);
}

// ---------------------------------------------------------------------------------------------------------------
// Optional Unabsorbed Flash-MLA SWA Prefill Helper

std::size_t unabsorbed_swa_scratch_bytes(int n_head, int kv_lora, int nope, int v_head, int max_kv_tile) noexcept {
    if (n_head <= 0 || kv_lora <= 0 || nope <= 0 || v_head <= 0 || max_kv_tile <= 0) return 0u;
    const std::size_t w_tmp = std::max(
        static_cast<std::size_t>(n_head) * static_cast<std::size_t>(nope) * static_cast<std::size_t>(kv_lora),
        static_cast<std::size_t>(n_head) * static_cast<std::size_t>(v_head) * static_cast<std::size_t>(kv_lora)) * 2u;
    const std::size_t kv_f16 = static_cast<std::size_t>(max_kv_tile) * static_cast<std::size_t>(kv_lora) * 2u;
    const std::size_t k_exp  = static_cast<std::size_t>(max_kv_tile) * static_cast<std::size_t>(n_head) * static_cast<std::size_t>(nope) * 2u;
    const std::size_t v_exp  = static_cast<std::size_t>(max_kv_tile) * static_cast<std::size_t>(n_head) * static_cast<std::size_t>(v_head) * 2u;
    return align256(w_tmp) + align256(kv_f16) + align256(k_exp) + align256(v_exp) + 1024u;
}

bool can_run_unabsorbed_swa(const UnabsorbedSwaParams& p) noexcept {
    if (p.q == nullptr || p.q_pe == nullptr || p.kv_cmpr == nullptr || p.k_pe == nullptr ||
        p.wk_b == nullptr || p.wv_b == nullptr || p.q_pos == nullptr || p.kv_pos == nullptr ||
        p.out == nullptr || p.scratch == nullptr)
        return false;
    if (p.n_tok <= 0 || p.n_kv <= 0 || p.n_head <= 0 || p.kv_lora <= 0) return false;
    if (p.nope <= 0 || p.n_rot <= 0 || (p.nope + p.n_rot) > 256 || ((p.nope + p.n_rot) & 15) != 0) return false;
    if (p.v_head <= 0 || p.v_head > 256 || (p.v_head & 63) != 0) return false;
    if (p.kv_format != kKvFormatF32 && p.kv_format != kKvFormatF16) return false;
    auto ok_wt = [](int t) { return t == kTypeBF16 || t == kTypeF16 || t == kTypeF32 || t == kTypeQ8_0; };
    if (!ok_wt(p.wk_b_type) || !ok_wt(p.wv_b_type)) return false;
    const int eff_kv = std::min(p.n_kv, std::max(1, p.max_kv_tile));
    if (p.n_kv > eff_kv) return false;  // Caller slices SWA KV range <= max_kv_tile
    return p.scratch_bytes >= unabsorbed_swa_scratch_bytes(p.n_head, p.kv_lora, p.nope, p.v_head, eff_kv);
}

bool run_unabsorbed_swa_prefill(const UnabsorbedSwaParams& p, void* cublas_handle, void* stream) {
    if (!can_run_unabsorbed_swa(p) || cublas_handle == nullptr) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    auto blas = static_cast<cublasHandle_t>(cublas_handle);
    if (cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) return false;

    const std::size_t w_tmp_b = align256(std::max(
        static_cast<std::size_t>(p.n_head) * p.nope * p.kv_lora,
        static_cast<std::size_t>(p.n_head) * p.v_head * p.kv_lora) * 2u);
    const std::size_t kv_f16_b = align256(static_cast<std::size_t>(p.n_kv) * p.kv_lora * 2u);
    const std::size_t k_exp_b  = align256(static_cast<std::size_t>(p.n_kv) * p.n_head * p.nope * 2u);

    auto* base = static_cast<std::uint8_t*>(p.scratch);
    auto* w_f16   = reinterpret_cast<__half*>(base);
    auto* kv_f16  = reinterpret_cast<__half*>(base + w_tmp_b);
    auto* k_nope  = reinterpret_cast<__half*>(base + w_tmp_b + kv_f16_b);
    auto* v_exp   = reinterpret_cast<__half*>(base + w_tmp_b + kv_f16_b + k_exp_b);

    // 1) Prepare kv_cmpr in FP16 [n_kv, kv_lora]
    const __half* kv_src_f16 = nullptr;
    if (p.kv_format == kKvFormatF16) {
        kv_src_f16 = static_cast<const __half*>(p.kv_cmpr);
    } else {
        const std::int64_t n_kv_elems = static_cast<std::int64_t>(p.n_kv) * p.kv_lora;
        const unsigned g_kv = static_cast<unsigned>(std::min<std::int64_t>((n_kv_elems + 255) / 256, 65535));
        k_swa_cast_to_f16<kTypeF32><<<g_kv, 256, 0, st>>>(static_cast<const std::uint8_t*>(p.kv_cmpr), kv_f16, n_kv_elems);
        kv_src_f16 = kv_f16;
    }

    const float alpha = 1.0f, beta = 0.0f;
    // 2) Transpose wk_b -> [H * nope, kv_lora] FP16, then ONE GEMM: K_nope[n_kv, H * nope] = kv_cmpr @ wk_b_T^T
    {
        const std::int64_t wk_elems = static_cast<std::int64_t>(p.n_head) * p.kv_lora * p.nope;
        const unsigned g_wk = static_cast<unsigned>(std::min<std::int64_t>((wk_elems + 255) / 256, 65535));
        const auto* wk_u8 = static_cast<const std::uint8_t*>(p.wk_b);
        switch (p.wk_b_type) {
            case kTypeBF16: k_swa_transpose_wkb_to_f16<kTypeBF16><<<g_wk, 256, 0, st>>>(wk_u8, w_f16, p.n_head, p.kv_lora, p.nope); break;
            case kTypeF16:  k_swa_transpose_wkb_to_f16<kTypeF16><<<g_wk, 256, 0, st>>>(wk_u8, w_f16, p.n_head, p.kv_lora, p.nope); break;
            case kTypeF32:  k_swa_transpose_wkb_to_f16<kTypeF32><<<g_wk, 256, 0, st>>>(wk_u8, w_f16, p.n_head, p.kv_lora, p.nope); break;
            case kTypeQ8_0: k_swa_transpose_wkb_to_f16<kTypeQ8_0><<<g_wk, 256, 0, st>>>(wk_u8, w_f16, p.n_head, p.kv_lora, p.nope); break;
            default: return false;
        }
        const int M_out = p.n_head * p.nope;
        const cublasStatus_t rc = cublasGemmEx(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, M_out, p.n_kv, p.kv_lora,
            &alpha, w_f16, CUDA_R_16F, p.kv_lora, kv_src_f16, CUDA_R_16F, p.kv_lora,
            &beta, k_nope, CUDA_R_16F, M_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
    }

    // 3) Cast wv_b -> [H * v_head, kv_lora] FP16 (already contiguous!), then ONE GEMM: V[n_kv, H * v_head] = kv_cmpr @ wv_b^T
    {
        const __half* wv_src = nullptr;
        if (p.wv_b_type == kTypeF16) {
            wv_src = static_cast<const __half*>(p.wv_b);
        } else {
            const std::int64_t wv_elems = static_cast<std::int64_t>(p.n_head) * p.v_head * p.kv_lora;
            const unsigned g_wv = static_cast<unsigned>(std::min<std::int64_t>((wv_elems + 255) / 256, 65535));
            const auto* wv_u8 = static_cast<const std::uint8_t*>(p.wv_b);
            switch (p.wv_b_type) {
                case kTypeBF16: k_swa_cast_to_f16<kTypeBF16><<<g_wv, 256, 0, st>>>(wv_u8, w_f16, wv_elems); break;
                case kTypeF32:  k_swa_cast_to_f16<kTypeF32><<<g_wv, 256, 0, st>>>(wv_u8, w_f16, wv_elems); break;
                case kTypeQ8_0: k_swa_cast_to_f16<kTypeQ8_0><<<g_wv, 256, 0, st>>>(wv_u8, w_f16, wv_elems); break;
                default: return false;
            }
            wv_src = w_f16;
        }
        const int M_out = p.n_head * p.v_head;
        const cublasStatus_t rc = cublasGemmEx(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, M_out, p.n_kv, p.kv_lora,
            &alpha, wv_src, CUDA_R_16F, p.kv_lora, kv_src_f16, CUDA_R_16F, p.kv_lora,
            &beta, v_exp, CUDA_R_16F, M_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
    }

    // 4) Unabsorbed SWA Flash-MLA Attention (TC on sm_80+, portable scalar on sm_60..sm_75)
    const DeviceProfile prof = query_dev_impl(-1);
    const float scale = (p.kq_scale > 0.0f) ? p.kq_scale : (1.0f / std::sqrt(static_cast<float>(p.qk_head)));
    if (prof.cc >= 80) {
        const dim3 grid(static_cast<unsigned>((p.n_tok + kSwaBQ - 1) / kSwaBQ),
                        static_cast<unsigned>(p.n_head), 1u);
        auto launch_tc = [&](auto kpe_tag) -> bool {
            constexpr bool kF16 = decltype(kpe_tag)::value;
            switch (p.v_head) {
                case 64:
                    k_unabsorbed_swa_flash_mla_tc<kF16, 2><<<grid, 256, 0, st>>>(
                        p.q, p.q_pe, k_nope, p.k_pe, v_exp, p.sinks, p.q_pos, p.kv_pos, p.out,
                        p.n_tok, p.n_kv, p.n_head, p.qk_head, p.nope, p.n_rot, p.v_head, p.causal_window, scale);
                    return true;
                case 128:
                    k_unabsorbed_swa_flash_mla_tc<kF16, 4><<<grid, 256, 0, st>>>(
                        p.q, p.q_pe, k_nope, p.k_pe, v_exp, p.sinks, p.q_pos, p.kv_pos, p.out,
                        p.n_tok, p.n_kv, p.n_head, p.qk_head, p.nope, p.n_rot, p.v_head, p.causal_window, scale);
                    return true;
                case 192:
                    k_unabsorbed_swa_flash_mla_tc<kF16, 6><<<grid, 256, 0, st>>>(
                        p.q, p.q_pe, k_nope, p.k_pe, v_exp, p.sinks, p.q_pos, p.kv_pos, p.out,
                        p.n_tok, p.n_kv, p.n_head, p.qk_head, p.nope, p.n_rot, p.v_head, p.causal_window, scale);
                    return true;
                case 256:
                    k_unabsorbed_swa_flash_mla_tc<kF16, 8><<<grid, 256, 0, st>>>(
                        p.q, p.q_pe, k_nope, p.k_pe, v_exp, p.sinks, p.q_pos, p.kv_pos, p.out,
                        p.n_tok, p.n_kv, p.n_head, p.qk_head, p.nope, p.n_rot, p.v_head, p.causal_window, scale);
                    return true;
                default:
                    return false;
            }
        };
        if (p.kv_format == kKvFormatF16) {
            if (!launch_tc(std::true_type{})) return false;
        } else {
            if (!launch_tc(std::false_type{})) return false;
        }
    } else {
        const dim3 grid(static_cast<unsigned>(p.n_tok), static_cast<unsigned>(p.n_head), 1u);
        if (p.kv_format == kKvFormatF16) {
            k_unabsorbed_swa_flash_mla_scalar<true><<<grid, 256, 0, st>>>(
                p.q, p.q_pe, k_nope, p.k_pe, v_exp, p.sinks, p.q_pos, p.kv_pos, p.out,
                p.n_tok, p.n_kv, p.n_head, p.qk_head, p.nope, p.n_rot, p.v_head, p.causal_window, scale);
        } else {
            k_unabsorbed_swa_flash_mla_scalar<false><<<grid, 256, 0, st>>>(
                p.q, p.q_pe, k_nope, p.k_pe, v_exp, p.sinks, p.q_pos, p.kv_pos, p.out,
                p.n_tok, p.n_kv, p.n_head, p.qk_head, p.nope, p.n_rot, p.v_head, p.causal_window, scale);
        }
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_unabsorbed_swa_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

Stats stats() noexcept {
    return Stats{
        g_classified_fast.load(std::memory_order_relaxed),
        g_classified_exact.load(std::memory_order_relaxed),
        g_sm120_lt_calls.load(std::memory_order_relaxed),
        g_sm120_native_calls.load(std::memory_order_relaxed),
        g_sm120_cache_hits.load(std::memory_order_relaxed),
        g_sm120_trans_packs.load(std::memory_order_relaxed),
        g_sm89_fp8_calls.load(std::memory_order_relaxed),
        g_sm89_trans_packs.load(std::memory_order_relaxed),
        g_sm86_i8_calls.load(std::memory_order_relaxed),
        g_sm86_w8a8_blocked.load(std::memory_order_relaxed),
        g_gb10_blocked.load(std::memory_order_relaxed),
        g_act_quant_calls.load(std::memory_order_relaxed),
        g_act_quant_reused.load(std::memory_order_relaxed),
        g_unabsorbed_swa_calls.load(std::memory_order_relaxed),
        g_persistent_cache_bytes.load(std::memory_order_relaxed),
    };
}

void reset_stats() noexcept {
    g_classified_fast.store(0, std::memory_order_relaxed);
    g_classified_exact.store(0, std::memory_order_relaxed);
    g_sm120_lt_calls.store(0, std::memory_order_relaxed);
    g_sm120_native_calls.store(0, std::memory_order_relaxed);
    g_sm120_cache_hits.store(0, std::memory_order_relaxed);
    g_sm120_trans_packs.store(0, std::memory_order_relaxed);
    g_sm89_fp8_calls.store(0, std::memory_order_relaxed);
    g_sm89_trans_packs.store(0, std::memory_order_relaxed);
    g_sm86_i8_calls.store(0, std::memory_order_relaxed);
    g_sm86_w8a8_blocked.store(0, std::memory_order_relaxed);
    g_gb10_blocked.store(0, std::memory_order_relaxed);
    g_act_quant_calls.store(0, std::memory_order_relaxed);
    g_act_quant_reused.store(0, std::memory_order_relaxed);
    g_unabsorbed_swa_calls.store(0, std::memory_order_relaxed);
    g_persistent_cache_bytes.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::selective_dense_pp
