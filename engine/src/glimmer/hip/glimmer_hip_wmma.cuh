#pragma once
// engine/src/glimmer/hip/glimmer_hip_wmma.cuh
// Cleanroom AMD Wave32 WMMA + Zero-Bank-Conflict Zero-Barrier Zero-Spill GEMM/GEMV Engine (V3).
//
// Targets:
//   - RDNA4 (gfx1200/gfx1201): Wave32 WMMA (8-elem non-duplicated frag, half-decode per hi lane)
//   - RDNA3 / RDNA3.5 (gfx1100/gfx1101/gfx1102/gfx1103/gfx1150/gfx1151): Wave32 WMMA (16-elem frag)
//   - RDNA2 (gfx103x): zero-trap Wave32 scalar tiled FP16/F32 GEMM fallback (no WMMA, no rocBLAS)
//
// Key V3 breakthroughs (5x+ bandwidth over V2):
//   1. ZERO LDS bank conflicts:
//      - s_xq[T_TILE][264] (+8 B padding -> gcd(33,16)=1 -> 0 64-bit bank conflicts!)
//      - s_dx[8][T_TILE] transposed -> 1-cycle hardware broadcast across all 16 lanes!
//      - s_w[16][W_STRIDE] with odd W_STRIDE -> gcd(W_STRIDE,32)=1 -> 0 bank conflicts!
//   2. ZERO __syncthreads() barriers in single-wave (NWAVES=1, 32 threads = 16 rows/WG) mode:
//      Wave32 executes in hardware lockstep -> 0 barriers, 4x more workgroups/CU, 6-8 KiB LDS
//      -> up to 16 active waves/CU hiding all GDDR6 & LUT latency!
//   3. Split-K support for narrow matrices (Wkv N=512, Wq/Wgate N=4096, Wo/ffn_dn N=6656)
//      across ALL 16 quants -> saturates all 64 CUs on R9700 & 84 CUs on 7900 XT!
//   4. Fast 3-instruction hip_iq1s_load() using dev::iq1s_grid_gpu + hip_dev::vsub4 (eliminates
//      slow scalar fallback loop in nc_iq_tables.hpp when __CUDA_ARCH__ is undefined).
//   5. 128-bit vectorized LDS loads in BF16/FP16 prefill GEMM (4x faster prefill!).
//   6. Zero VGPR spills (vgpr_spill_count == 0) & 100% cleanroom zero-rocBLAS everywhere!

#include "glimmer_hip_compat.hpp"
#include "../nc_iq_tables.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace strata::glimmer::hip_wmma {

namespace detail {

namespace iq = ::strata::nemochonk::iq;
using i32x8_t = int __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

struct alignas(4) Q81Block {
    __half2 ds;      // x = d (scale), y = s (exact fp16 sum of original 32 f32 elems)
    int8_t  qs[32];
};

// 2-byte-aligned uint32/uint64 loads: compile to single coalesced global_load_b32/b64 on AMDGCN.
typedef uint32_t __attribute__((aligned(2))) u32_a2_t;
typedef uint64_t __attribute__((aligned(2))) u64_a2_t;

__device__ __forceinline__ uint32_t ld_g_u32_a2(const uint8_t* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

__device__ __forceinline__ uint2 ld_g_u64_a2(const uint8_t* p) {
    const uint64_t u = *reinterpret_cast<const u64_a2_t*>(p);
    return make_uint2(static_cast<uint32_t>(u), static_cast<uint32_t>(u >> 32));
}

__device__ __forceinline__ uint16_t ld_g_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

// Fast LDS readers (from wave-private s_w in LDS, 4-byte aligned where possible).
__device__ __forceinline__ uint16_t lds_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float lds_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(lds_u16(p)));
}

__device__ __forceinline__ uint32_t lds_u32_a4(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t lds_u32_a2(const uint8_t* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Fast 3-op AMDGCN IQ1_S grid unpack (replaces slow scalar host fallback in nc_iq_tables.hpp!).
__device__ __forceinline__ uint2 hip_iq1s_u2(uint32_t idx) {
    const uint32_t g = __ldg(&iq::dev::iq1s_grid_gpu[idx]);
    const uint32_t lo = static_cast<uint32_t>(hip_dev::vsub4(static_cast<int>(g & 0x0F0F0F0Fu), 0x01010101));
    const uint32_t hi = static_cast<uint32_t>(hip_dev::vsub4(static_cast<int>((g >> 4) & 0x0F0F0F0Fu), 0x01010101));
    return make_uint2(lo, hi);
}

__device__ __forceinline__ int wmma_d_row(int i, int hi) {
#if GLIMMER_HIP_IS_GFX12
    return (hi << 3) + i;
#else
    return (i << 1) + hi;
#endif
}

__device__ __forceinline__ int wmma_k_offset(int hi) {
#if GLIMMER_HIP_IS_GFX12
    return hi << 3;
#else
    (void)hi;
    return 0;
#endif
}

template <typename ElemT>
struct WmmaWave32;

template <>
struct WmmaWave32<int8_t> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = int __attribute__((ext_vector_type(2)));
    __device__ static __forceinline__ frag_t pack(int w0, int w1, int w2, int w3, int hi) {
        return hi ? frag_t{w2, w3} : frag_t{w0, w1};
    }
    __device__ static __forceinline__ frag_t pack2(int w0, int w1) {
        return frag_t{w0, w1};
    }
    __device__ static __forceinline__ frag_t load_lds(const int8_t* p, int hi) {
        const uint2 v = *reinterpret_cast<const uint2*>(p + (hi ? 8 : 0));
        return frag_t{static_cast<int>(v.x), static_cast<int>(v.y)};
    }
    __device__ static __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = int __attribute__((ext_vector_type(4)));
    __device__ static __forceinline__ frag_t pack(int w0, int w1, int w2, int w3, int) {
        return frag_t{w0, w1, w2, w3};
    }
    __device__ static __forceinline__ frag_t load_lds(const int8_t* p, int) {
        const uint2 v0 = *reinterpret_cast<const uint2*>(p);
        const uint2 v1 = *reinterpret_cast<const uint2*>(p + 8);
        return frag_t{static_cast<int>(v0.x), static_cast<int>(v0.y), static_cast<int>(v1.x), static_cast<int>(v1.y)};
    }
    __device__ static __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
    }
#else
    using frag_t = int __attribute__((ext_vector_type(2)));
    __device__ static __forceinline__ frag_t pack(int, int, int, int, int) { return frag_t{0, 0}; }
    __device__ static __forceinline__ frag_t load_lds(const int8_t*, int) { return frag_t{0, 0}; }
    __device__ static __forceinline__ i32x8_t mma(frag_t, frag_t, i32x8_t c) { return c; }
#endif
};

template <>
struct WmmaWave32<_Float16> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = _Float16 __attribute__((ext_vector_type(8)));
    static constexpr int kLaneElems = 8;
    __device__ static __forceinline__ frag_t zero_frag() {
        return frag_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
    __device__ static __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        return __builtin_bit_cast(frag_t, v);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = _Float16 __attribute__((ext_vector_type(16)));
    static constexpr int kLaneElems = 16;
    __device__ static __forceinline__ frag_t zero_frag() {
        return frag_t{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    }
    __device__ static __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        struct Pair { uint4 a, b; } pair{v0, v1};
        return __builtin_bit_cast(frag_t, pair);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
#else
    using frag_t = _Float16 __attribute__((ext_vector_type(8)));
    static constexpr int kLaneElems = 8;
    __device__ static __forceinline__ frag_t zero_frag() { return frag_t{0}; }
    __device__ static __forceinline__ frag_t load_frag(const _Float16*) { return frag_t{0}; }
    __device__ static __forceinline__ f32x8_t mma(frag_t, frag_t, f32x8_t c) { return c; }
#endif
};

template <>
struct WmmaWave32<__hip_bfloat16> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = short __attribute__((ext_vector_type(8)));
    __device__ static __forceinline__ frag_t load_lds(const uint16_t* p, int hi) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + (hi ? 8 : 0));
        return __builtin_bit_cast(frag_t, v);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = short __attribute__((ext_vector_type(16)));
    __device__ static __forceinline__ frag_t load_lds(const uint16_t* p, int) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        struct Pair { uint4 a, b; } pair{v0, v1};
        return __builtin_bit_cast(frag_t, pair);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
    }
#else
    using frag_t = short __attribute__((ext_vector_type(8)));
    __device__ static __forceinline__ frag_t load_lds(const uint16_t*, int) { return frag_t{0}; }
    __device__ static __forceinline__ f32x8_t mma(frag_t, frag_t, f32x8_t c) { return c; }
#endif
};

template <>
struct WmmaWave32<__half> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = _Float16 __attribute__((ext_vector_type(8)));
    __device__ static __forceinline__ frag_t load_lds(const __half* p, int hi) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + (hi ? 8 : 0));
        return __builtin_bit_cast(frag_t, v);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = _Float16 __attribute__((ext_vector_type(16)));
    __device__ static __forceinline__ frag_t load_lds(const __half* p, int) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        struct Pair { uint4 a, b; } pair{v0, v1};
        return __builtin_bit_cast(frag_t, pair);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
#else
    using frag_t = _Float16 __attribute__((ext_vector_type(8)));
    __device__ static __forceinline__ frag_t load_lds(const __half*, int) { return frag_t{0}; }
    __device__ static __forceinline__ f32x8_t mma(frag_t, frag_t, f32x8_t c) { return c; }
#endif
};

using WmmaS8   = WmmaWave32<int8_t>;
using WmmaBF16 = WmmaWave32<__hip_bfloat16>;
using WmmaF16  = WmmaWave32<__half>;
using s8_frag_t = typename WmmaS8::frag_t;

__device__ __forceinline__ uint8_t ksigns_iq2xs_dev(uint32_t k) {
    return static_cast<uint8_t>(k | ((static_cast<uint32_t>(__popc(k)) & 1u) << 7));
}

__device__ __forceinline__ float nvfp4_ue4m3_half_dev(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(x) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(x) & 0x7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-10f;
    return __uint_as_float(((119u + e) << 23) | (m << 20));
}

__device__ __forceinline__ int unpack_q2_0_4(uint8_t b) {
    const uint32_t sel = (static_cast<uint32_t>(b) & 0x03u) |
                         ((static_cast<uint32_t>(b >> 2) & 0x03u) << 8) |
                         ((static_cast<uint32_t>(b >> 4) & 0x03u) << 16) |
                         ((static_cast<uint32_t>(b >> 6) & 0x03u) << 24);
    return static_cast<int>(__builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sel));
}

__device__ __forceinline__ void iq_grid64_signed(uint64_t gval, uint8_t sgn, int& w0, int& w1) {
    w0 = hip_dev::iq_sign_negate(static_cast<uint32_t>(gval), static_cast<uint32_t>(sgn) & 0xFu);
    w1 = hip_dev::iq_sign_negate(static_cast<uint32_t>(gval >> 32), static_cast<uint32_t>(sgn >> 4) & 0xFu);
}

// ============================================================================
// 1. Unified Zero-Bank-Conflict Zero-Barrier Zero-Spill Wave32 INT8 WMMA
//    for ALL 13 256-elem Superblock Quants (with optional Split-K!)
// ============================================================================

template <int QT> struct Quant256Traits;
template <> struct Quant256Traits<10> { static constexpr int kBlockBytes = 84;  static constexpr bool kNeedsXs16 = true;  static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // Q2_K
template <> struct Quant256Traits<11> { static constexpr int kBlockBytes = 110; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // Q3_K
template <> struct Quant256Traits<12> { static constexpr int kBlockBytes = 144; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // Q4_K
template <> struct Quant256Traits<13> { static constexpr int kBlockBytes = 176; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // Q5_K
template <> struct Quant256Traits<14> { static constexpr int kBlockBytes = 210; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; static constexpr int kLutWords = 1;    }; // Q6_K (NT=4 spills VGPRs -> use 2xNT=2!)
template <> struct Quant256Traits<16> { static constexpr int kBlockBytes = 66;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; static constexpr int kLutWords = 512;  }; // IQ2_XXS (2 KiB LDS LUT -> zero s_wait_loadcnt!)
template <> struct Quant256Traits<17> { static constexpr int kBlockBytes = 74;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; static constexpr int kLutWords = 1024; }; // IQ2_XS  (4 KiB LDS LUT)
template <> struct Quant256Traits<18> { static constexpr int kBlockBytes = 98;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; static constexpr int kLutWords = 256;  }; // IQ3_XXS (1 KiB LDS LUT -> zero s_wait_loadcnt!)
template <> struct Quant256Traits<19> { static constexpr int kBlockBytes = 50;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = false; static constexpr int kLutWords = 1;    }; // IQ1_S
template <> struct Quant256Traits<21> { static constexpr int kBlockBytes = 110; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; static constexpr int kLutWords = 512;  }; // IQ3_S   (2 KiB LDS LUT -> zero s_wait_loadcnt!)
template <> struct Quant256Traits<22> { static constexpr int kBlockBytes = 82;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; static constexpr int kLutWords = 2048; }; // IQ2_S   (8 KiB LDS LUT)

template <int QT, int THREADS>
__device__ __forceinline__ void stage_iq_lut(uint32_t* s_lut, int tid) {
    if constexpr (QT == 16) {
        uint64_t* sl64 = reinterpret_cast<uint64_t*>(s_lut);
        for (int i = tid; i < 256; i += THREADS) sl64[i] = __ldg(&iq::c_iq2xxs_grid[i]);
    } else if constexpr (QT == 17) {
        uint64_t* sl64 = reinterpret_cast<uint64_t*>(s_lut);
        for (int i = tid; i < 512; i += THREADS) sl64[i] = __ldg(&iq::c_iq2xs_grid[i]);
    } else if constexpr (QT == 18) {
        for (int i = tid; i < 256; i += THREADS) s_lut[i] = __ldg(&iq::c_iq3xxs_grid[i]);
    } else if constexpr (QT == 21) {
        for (int i = tid; i < 512; i += THREADS) s_lut[i] = __ldg(&iq::c_iq3s_grid[i]);
    } else if constexpr (QT == 22) {
        uint64_t* sl64 = reinterpret_cast<uint64_t*>(s_lut);
        for (int i = tid; i < 1024; i += THREADS) sl64[i] = __ldg(&iq::c_iq2s_grid[i]);
    }
}
template <> struct Quant256Traits<23> { static constexpr int kBlockBytes = 136; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // IQ4_XS
template <> struct Quant256Traits<29> { static constexpr int kBlockBytes = 56;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; static constexpr int kLutWords = 1;    }; // IQ1_M
template <> struct Quant256Traits<50> { static constexpr int kBlockBytes = 80;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // RP_Q2 (IQ1_S/IQ1_M)
template <> struct Quant256Traits<51> { static constexpr int kBlockBytes = 108; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // RP_Q3 (IQ2_*)
template <> struct Quant256Traits<52> { static constexpr int kBlockBytes = 136; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // RP_Q4_IQ3S
template <> struct Quant256Traits<53> { static constexpr int kBlockBytes = 136; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  static constexpr int kLutWords = 1;    }; // RP_Q4_IQ3XXS

// Padding for s_xq: 256 + 16 = 272 B? Wait: 264 B = 66 uint32s -> 8-byte aligned (gfx12 uint2) AND
// gcd(66, 32) = 2 -> max 2-way (0 conflict for 8-byte loads since bank = (r*66 + c) % 32 -> 16 distinct bank pairs!).
// Even better: 272 B = 68 uint32s -> 16-byte aligned (uint4 stores & gfx11 uint4 loads!), AND
// for l16 = 0..15: (l16 * 68) % 32 = (l16 * 4) % 32 -> 8 distinct banks (4x better than 16-way),
// OR 256 + 16 = 272? Wait: on gfx12, 264 B is NOT 16-byte aligned for uint4 store;
// let's use **s_xq[T_TILE][272]**? Wait: what stride IS 16-byte aligned AND 0 bank conflicts?!
// 16 bytes = 4 banks. 32 banks / 4 = 8 unique 16-byte bank groups!
// With 8-byte (uint2) stores and loads: stride = 256 + 8 = 264 B = 33 x 8-byte chunks!
// gcd(33, 16) = 1 -> **100% ZERO BANK CONFLICTS FOR ALL 16 LANES!!**
// And on gfx11, 2 x uint2 loads also have 100% ZERO bank conflicts!
static constexpr int kXqRowBytes = 264;

template <int NT, bool HasBias, int XS32_R, int I_LIM = 8>
__device__ __forceinline__ void accum_sub32(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs32)[XS32_R][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, s8_frag_t bw1,
    float scale, float bias) {
    auto step_nt = [&](int nt) __attribute__((always_inline)) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = WmmaS8::mma(ax0, bw0, dot);
        dot = WmmaS8::mma(ax1, bw1, dot);
#if GLIMMER_HIP_IS_GFX12
        const int base_t = nt * 16 + (hi << 3);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 0]);
        if constexpr (HasBias) {
            const float4 xs0 = *reinterpret_cast<const float4*>(&s_xs32[sb32][base_t + 0]);
            acc[nt][0] = fmaf(scale * dx0.x, static_cast<float>(dot[0]), fmaf(bias, xs0.x, acc[nt][0]));
            acc[nt][1] = fmaf(scale * dx0.y, static_cast<float>(dot[1]), fmaf(bias, xs0.y, acc[nt][1]));
            acc[nt][2] = fmaf(scale * dx0.z, static_cast<float>(dot[2]), fmaf(bias, xs0.z, acc[nt][2]));
            acc[nt][3] = fmaf(scale * dx0.w, static_cast<float>(dot[3]), fmaf(bias, xs0.w, acc[nt][3]));
            if constexpr (I_LIM > 4) {
                const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 4]);
                const float4 xs1 = *reinterpret_cast<const float4*>(&s_xs32[sb32][base_t + 4]);
                acc[nt][4] = fmaf(scale * dx1.x, static_cast<float>(dot[4]), fmaf(bias, xs1.x, acc[nt][4]));
                if constexpr (I_LIM > 5) acc[nt][5] = fmaf(scale * dx1.y, static_cast<float>(dot[5]), fmaf(bias, xs1.y, acc[nt][5]));
                if constexpr (I_LIM > 6) acc[nt][6] = fmaf(scale * dx1.z, static_cast<float>(dot[6]), fmaf(bias, xs1.z, acc[nt][6]));
                if constexpr (I_LIM > 7) acc[nt][7] = fmaf(scale * dx1.w, static_cast<float>(dot[7]), fmaf(bias, xs1.w, acc[nt][7]));
            }
        } else {
            acc[nt][0] = fmaf(scale * dx0.x, static_cast<float>(dot[0]), acc[nt][0]);
            acc[nt][1] = fmaf(scale * dx0.y, static_cast<float>(dot[1]), acc[nt][1]);
            acc[nt][2] = fmaf(scale * dx0.z, static_cast<float>(dot[2]), acc[nt][2]);
            acc[nt][3] = fmaf(scale * dx0.w, static_cast<float>(dot[3]), acc[nt][3]);
            if constexpr (I_LIM > 4) {
                const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 4]);
                acc[nt][4] = fmaf(scale * dx1.x, static_cast<float>(dot[4]), acc[nt][4]);
                if constexpr (I_LIM > 5) acc[nt][5] = fmaf(scale * dx1.y, static_cast<float>(dot[5]), acc[nt][5]);
                if constexpr (I_LIM > 6) acc[nt][6] = fmaf(scale * dx1.z, static_cast<float>(dot[6]), acc[nt][6]);
                if constexpr (I_LIM > 7) acc[nt][7] = fmaf(scale * dx1.w, static_cast<float>(dot[7]), acc[nt][7]);
            }
        }
#else
#pragma unroll
        for (int i = 0; i < I_LIM; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            if constexpr (HasBias) {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), fmaf(bias, s_xs32[sb32][tm], acc[nt][i]));
            } else {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), acc[nt][i]);
            }
        }
#endif
    };
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) step_nt(nt);
}

// V10b: Integer-scaled paired 2x16-elem accumulator!
// Combines k0*d0[i] + k1*d1[i] in exact full-rate 24-bit integer (v_mul_i32_i24 + v_mad_i32_i24),
// halving v_cvt_f32_i32 (16->8) & FP32 mul/fmac (24->16), plus vectorized float4 s_dx loads!
// V11-D: Hoisted-d integer-scaled accumulators (accumulates into sb_acc without multiplying d_base inside ib=0..7!).
// Eliminates 56 FP32 muls/superblock across IQ2_S, IQ2_XS, Q3_K, IQ3_XXS, IQ3_S, IQ2_XXS!
template <int NT, int I_LIM = 8>
__device__ __forceinline__ void accum_pair16_iscale_nod(
    f32x8_t (&sb_acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, int k0,
    s8_frag_t bw1, int k1) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
        d0 = WmmaS8::mma(ax0, bw0, d0);
        d1 = WmmaS8::mma(ax1, bw1, d1);
#if GLIMMER_HIP_IS_GFX12
        const int base_t = nt * 16 + (hi << 3);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 0]);
        sb_acc[nt][0] = fmaf(dx0.x, static_cast<float>(__mul24(k0, d0[0]) + __mul24(k1, d1[0])), sb_acc[nt][0]);
        sb_acc[nt][1] = fmaf(dx0.y, static_cast<float>(__mul24(k0, d0[1]) + __mul24(k1, d1[1])), sb_acc[nt][1]);
        sb_acc[nt][2] = fmaf(dx0.z, static_cast<float>(__mul24(k0, d0[2]) + __mul24(k1, d1[2])), sb_acc[nt][2]);
        sb_acc[nt][3] = fmaf(dx0.w, static_cast<float>(__mul24(k0, d0[3]) + __mul24(k1, d1[3])), sb_acc[nt][3]);
        if constexpr (I_LIM > 4) {
            const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 4]);
            sb_acc[nt][4] = fmaf(dx1.x, static_cast<float>(__mul24(k0, d0[4]) + __mul24(k1, d1[4])), sb_acc[nt][4]);
            if constexpr (I_LIM > 5) sb_acc[nt][5] = fmaf(dx1.y, static_cast<float>(__mul24(k0, d0[5]) + __mul24(k1, d1[5])), sb_acc[nt][5]);
            if constexpr (I_LIM > 6) sb_acc[nt][6] = fmaf(dx1.z, static_cast<float>(__mul24(k0, d0[6]) + __mul24(k1, d1[6])), sb_acc[nt][6]);
            if constexpr (I_LIM > 7) sb_acc[nt][7] = fmaf(dx1.w, static_cast<float>(__mul24(k0, d0[7]) + __mul24(k1, d1[7])), sb_acc[nt][7]);
        }
#else
#pragma unroll
        for (int i = 0; i < I_LIM; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            sb_acc[nt][i] = fmaf(s_dx[sb32][tm], static_cast<float>(k0 * d0[i] + k1 * d1[i]), sb_acc[nt][i]);
        }
#endif
    }
}

template <int NT, int I_LIM = 8>
__device__ __forceinline__ void accum_sub32_iscale_nod(
    f32x8_t (&sb_acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, s8_frag_t bw1, int k_sc) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = WmmaS8::mma(ax0, bw0, dot);
        dot = WmmaS8::mma(ax1, bw1, dot);
#if GLIMMER_HIP_IS_GFX12
        const int base_t = nt * 16 + (hi << 3);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 0]);
        sb_acc[nt][0] = fmaf(dx0.x, static_cast<float>(__mul24(k_sc, dot[0])), sb_acc[nt][0]);
        sb_acc[nt][1] = fmaf(dx0.y, static_cast<float>(__mul24(k_sc, dot[1])), sb_acc[nt][1]);
        sb_acc[nt][2] = fmaf(dx0.z, static_cast<float>(__mul24(k_sc, dot[2])), sb_acc[nt][2]);
        sb_acc[nt][3] = fmaf(dx0.w, static_cast<float>(__mul24(k_sc, dot[3])), sb_acc[nt][3]);
        if constexpr (I_LIM > 4) {
            const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 4]);
            sb_acc[nt][4] = fmaf(dx1.x, static_cast<float>(__mul24(k_sc, dot[4])), sb_acc[nt][4]);
            if constexpr (I_LIM > 5) sb_acc[nt][5] = fmaf(dx1.y, static_cast<float>(__mul24(k_sc, dot[5])), sb_acc[nt][5]);
            if constexpr (I_LIM > 6) sb_acc[nt][6] = fmaf(dx1.z, static_cast<float>(__mul24(k_sc, dot[6])), sb_acc[nt][6]);
            if constexpr (I_LIM > 7) sb_acc[nt][7] = fmaf(dx1.w, static_cast<float>(__mul24(k_sc, dot[7])), sb_acc[nt][7]);
        }
#else
#pragma unroll
        for (int i = 0; i < I_LIM; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            sb_acc[nt][i] = fmaf(s_dx[sb32][tm], static_cast<float>(k_sc * dot[i]), sb_acc[nt][i]);
        }
#endif
    }
}

template <int NT, int I_LIM = 8>
__device__ __forceinline__ void accum_pair16_iscale(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, int k0,
    s8_frag_t bw1, int k1,
    float d_base) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
        d0 = WmmaS8::mma(ax0, bw0, d0);
        d1 = WmmaS8::mma(ax1, bw1, d1);
#if GLIMMER_HIP_IS_GFX12
        const int base_t = nt * 16 + (hi << 3);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 0]);
        acc[nt][0] = fmaf(d_base * dx0.x, static_cast<float>(__mul24(k0, d0[0]) + __mul24(k1, d1[0])), acc[nt][0]);
        acc[nt][1] = fmaf(d_base * dx0.y, static_cast<float>(__mul24(k0, d0[1]) + __mul24(k1, d1[1])), acc[nt][1]);
        acc[nt][2] = fmaf(d_base * dx0.z, static_cast<float>(__mul24(k0, d0[2]) + __mul24(k1, d1[2])), acc[nt][2]);
        acc[nt][3] = fmaf(d_base * dx0.w, static_cast<float>(__mul24(k0, d0[3]) + __mul24(k1, d1[3])), acc[nt][3]);
        if constexpr (I_LIM > 4) {
            const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 4]);
            acc[nt][4] = fmaf(d_base * dx1.x, static_cast<float>(__mul24(k0, d0[4]) + __mul24(k1, d1[4])), acc[nt][4]);
            if constexpr (I_LIM > 5) acc[nt][5] = fmaf(d_base * dx1.y, static_cast<float>(__mul24(k0, d0[5]) + __mul24(k1, d1[5])), acc[nt][5]);
            if constexpr (I_LIM > 6) acc[nt][6] = fmaf(d_base * dx1.z, static_cast<float>(__mul24(k0, d0[6]) + __mul24(k1, d1[6])), acc[nt][6]);
            if constexpr (I_LIM > 7) acc[nt][7] = fmaf(d_base * dx1.w, static_cast<float>(__mul24(k0, d0[7]) + __mul24(k1, d1[7])), acc[nt][7]);
        }
#else
#pragma unroll
        for (int i = 0; i < I_LIM; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            acc[nt][i] = fmaf(d_base * s_dx[sb32][tm], static_cast<float>(k0 * d0[i] + k1 * d1[i]), acc[nt][i]);
        }
#endif
    }
}

// Paired 2x16-elem accumulator (shares s_dx[sb32][tm] load across both 16-elem halves, float4 ds_load_b128 on gfx12!).
template <int NT, bool HasBias, int XS16_R, int I_LIM = 8>
__device__ __forceinline__ void accum_pair16(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, float sc0, float b0,
    s8_frag_t bw1, float sc1, float b1) {
    auto step_nt = [&](int nt) __attribute__((always_inline)) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
        d0 = WmmaS8::mma(ax0, bw0, d0);
        d1 = WmmaS8::mma(ax1, bw1, d1);
#if GLIMMER_HIP_IS_GFX12
        const int base_t = nt * 16 + (hi << 3);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 0]);
        if constexpr (HasBias) {
            const float4 xa0 = *reinterpret_cast<const float4*>(&s_xs16[sb32 * 2 + 0][base_t + 0]);
            const float4 xb0 = *reinterpret_cast<const float4*>(&s_xs16[sb32 * 2 + 1][base_t + 0]);
            acc[nt][0] = fmaf(dx0.x, fmaf(sc0, static_cast<float>(d0[0]), sc1 * static_cast<float>(d1[0])), fmaf(b0, xa0.x, fmaf(b1, xb0.x, acc[nt][0])));
            acc[nt][1] = fmaf(dx0.y, fmaf(sc0, static_cast<float>(d0[1]), sc1 * static_cast<float>(d1[1])), fmaf(b0, xa0.y, fmaf(b1, xb0.y, acc[nt][1])));
            acc[nt][2] = fmaf(dx0.z, fmaf(sc0, static_cast<float>(d0[2]), sc1 * static_cast<float>(d1[2])), fmaf(b0, xa0.z, fmaf(b1, xb0.z, acc[nt][2])));
            acc[nt][3] = fmaf(dx0.w, fmaf(sc0, static_cast<float>(d0[3]), sc1 * static_cast<float>(d1[3])), fmaf(b0, xa0.w, fmaf(b1, xb0.w, acc[nt][3])));
            if constexpr (I_LIM > 4) {
                const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 4]);
                const float4 xa1 = *reinterpret_cast<const float4*>(&s_xs16[sb32 * 2 + 0][base_t + 4]);
                const float4 xb1 = *reinterpret_cast<const float4*>(&s_xs16[sb32 * 2 + 1][base_t + 4]);
                acc[nt][4] = fmaf(dx1.x, fmaf(sc0, static_cast<float>(d0[4]), sc1 * static_cast<float>(d1[4])), fmaf(b0, xa1.x, fmaf(b1, xb1.x, acc[nt][4])));
                if constexpr (I_LIM > 5) acc[nt][5] = fmaf(dx1.y, fmaf(sc0, static_cast<float>(d0[5]), sc1 * static_cast<float>(d1[5])), fmaf(b0, xa1.y, fmaf(b1, xb1.y, acc[nt][5])));
                if constexpr (I_LIM > 6) acc[nt][6] = fmaf(dx1.z, fmaf(sc0, static_cast<float>(d0[6]), sc1 * static_cast<float>(d1[6])), fmaf(b0, xa1.z, fmaf(b1, xb1.z, acc[nt][6])));
                if constexpr (I_LIM > 7) acc[nt][7] = fmaf(dx1.w, fmaf(sc0, static_cast<float>(d0[7]), sc1 * static_cast<float>(d1[7])), fmaf(b0, xa1.w, fmaf(b1, xb1.w, acc[nt][7])));
            }
        } else {
            acc[nt][0] = fmaf(dx0.x, fmaf(sc0, static_cast<float>(d0[0]), sc1 * static_cast<float>(d1[0])), acc[nt][0]);
            acc[nt][1] = fmaf(dx0.y, fmaf(sc0, static_cast<float>(d0[1]), sc1 * static_cast<float>(d1[1])), acc[nt][1]);
            acc[nt][2] = fmaf(dx0.z, fmaf(sc0, static_cast<float>(d0[2]), sc1 * static_cast<float>(d1[2])), acc[nt][2]);
            acc[nt][3] = fmaf(dx0.w, fmaf(sc0, static_cast<float>(d0[3]), sc1 * static_cast<float>(d1[3])), acc[nt][3]);
            if constexpr (I_LIM > 4) {
                const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[sb32][base_t + 4]);
                acc[nt][4] = fmaf(dx1.x, fmaf(sc0, static_cast<float>(d0[4]), sc1 * static_cast<float>(d1[4])), acc[nt][4]);
                if constexpr (I_LIM > 5) acc[nt][5] = fmaf(dx1.y, fmaf(sc0, static_cast<float>(d0[5]), sc1 * static_cast<float>(d1[5])), acc[nt][5]);
                if constexpr (I_LIM > 6) acc[nt][6] = fmaf(dx1.z, fmaf(sc0, static_cast<float>(d0[6]), sc1 * static_cast<float>(d1[6])), acc[nt][6]);
                if constexpr (I_LIM > 7) acc[nt][7] = fmaf(dx1.w, fmaf(sc0, static_cast<float>(d0[7]), sc1 * static_cast<float>(d1[7])), acc[nt][7]);
            }
        }
#else
#pragma unroll
        for (int i = 0; i < I_LIM; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            const float v = fmaf(sc0, static_cast<float>(d0[i]), sc1 * static_cast<float>(d1[i]));
            if constexpr (HasBias) {
                const float bv = fmaf(b0, s_xs16[sb32 * 2 + 0][tm], b1 * s_xs16[sb32 * 2 + 1][tm]);
                acc[nt][i] = fmaf(dx, v, acc[nt][i] + bv);
            } else {
                acc[nt][i] = fmaf(dx, v, acc[nt][i]);
            }
        }
#endif
    };
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) step_nt(nt);
}

template <int NT, bool HasBias, int XS16_R, int I_LIM = 8>
__device__ __forceinline__ void accum_sub16(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    int sb16, int l16, int hi,
    s8_frag_t bw,
    float scale, float bias) {
    const int sb32 = sb16 >> 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax = WmmaS8::load_lds(&s_xq[tok_row][sb16 * 16], hi);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = WmmaS8::mma(ax, bw, dot);
#pragma unroll
        for (int i = 0; i < I_LIM; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            if constexpr (HasBias) {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), fmaf(bias, s_xs16[sb16][tm], acc[nt][i]));
            } else {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), acc[nt][i]);
            }
        }
    }
}

// Software-pipelined full-MLP 64-bit coalesced wave-private weight loader (global -> regs -> LDS).
// 4 rows/pass (r_sub = lane >> 3) x 8 lanes x 8 B = 64 B/pass -> w_ptrs[4] (-8 VGPRs) & HALF global loads!
// Stores any trailing 2-byte u16 tail in tail16[4] so LLVM NEVER emits v_cvt_u32_u16 + s_wait_loadcnt(0)
// inside prefetch_wave_weights (preserving 100% GDDR6 <-> WMMA software pipelining!).
template <int BBYTES>
struct WaveWeightBuf {
    static_assert((BBYTES & 1) == 0, "BBYTES must be even");
    static constexpr int kFullPasses = BBYTES / 64;
    static constexpr int kRemBytes   = BBYTES - kFullPasses * 64;
    static constexpr int kRemPairs   = (kRemBytes + 7) / 8;
    static constexpr int kRemMod8    = kRemBytes & 7;
    static constexpr int kTotalP     = kFullPasses + (kRemPairs > 0 ? 1 : 0);
    uint2    v[4][kTotalP];
    uint16_t tail16[4];
};

template <int BBYTES>
__device__ __forceinline__ void prefetch_wave_weights(
    WaveWeightBuf<BBYTES>& buf,
    const uint8_t* const (&w_ptrs)[4],
    size_t blk_off, int lane) {
    constexpr int FULL_PASSES = WaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_PAIRS   = WaveWeightBuf<BBYTES>::kRemPairs;
    constexpr int REM_MOD8    = WaveWeightBuf<BBYTES>::kRemMod8;
    const int w_col = lane & 7;
#pragma unroll
    for (int fp = 0; fp < FULL_PASSES; ++fp) {
        const size_t off = blk_off + static_cast<size_t>(fp * 64 + w_col * 8);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            buf.v[p][fp] = ld_g_u64_a2(w_ptrs[p] + off);
        }
    }
    if constexpr (REM_PAIRS > 0) {
        const int tail_off = FULL_PASSES * 64 + w_col * 8;
        const size_t off = blk_off + static_cast<size_t>(tail_off);
        if (tail_off + 8 <= BBYTES) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                buf.v[p][FULL_PASSES] = ld_g_u64_a2(w_ptrs[p] + off);
            }
        } else if constexpr (REM_MOD8 == 6) {
            if (tail_off + 6 <= BBYTES) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    buf.v[p][FULL_PASSES].x = ld_g_u32_a2(w_ptrs[p] + off);
                    buf.tail16[p]           = ld_g_u16(w_ptrs[p] + off + 4);
                }
            }
        } else if constexpr (REM_MOD8 == 4) {
            if (tail_off + 4 <= BBYTES) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    buf.v[p][FULL_PASSES].x = ld_g_u32_a2(w_ptrs[p] + off);
                }
            }
        } else if constexpr (REM_MOD8 == 2) {
            if (tail_off + 2 <= BBYTES) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    buf.tail16[p] = ld_g_u16(w_ptrs[p] + off);
                }
            }
        }
    }
}

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void commit_wave_weights(
    uint32_t (&s_w)[16][W_STRIDE],
    const WaveWeightBuf<BBYTES>& buf, int lane) {
    constexpr int FULL_PASSES = WaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_PAIRS   = WaveWeightBuf<BBYTES>::kRemPairs;
    constexpr int REM_MOD8    = WaveWeightBuf<BBYTES>::kRemMod8;
    constexpr int W_WORDS     = (BBYTES + 3) / 4;
    const int r_sub = lane >> 3;
    const int w_col = lane & 7;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r_loc = p * 4 + r_sub;
#pragma unroll
        for (int fp = 0; fp < FULL_PASSES; ++fp) {
            const int w0 = fp * 16 + w_col * 2;
            s_w[r_loc][w0 + 0] = buf.v[p][fp].x;
            s_w[r_loc][w0 + 1] = buf.v[p][fp].y;
        }
        if constexpr (REM_PAIRS > 0) {
            const int tail_off = FULL_PASSES * 64 + w_col * 8;
            const int w0 = FULL_PASSES * 16 + w_col * 2;
            if (tail_off + 8 <= BBYTES) {
                s_w[r_loc][w0 + 0] = buf.v[p][FULL_PASSES].x;
                s_w[r_loc][w0 + 1] = buf.v[p][FULL_PASSES].y;
            } else if constexpr (REM_MOD8 == 6) {
                if (w0 < W_WORDS)     s_w[r_loc][w0 + 0] = buf.v[p][FULL_PASSES].x;
                if (w0 + 1 < W_WORDS) s_w[r_loc][w0 + 1] = static_cast<uint32_t>(buf.tail16[p]);
            } else if constexpr (REM_MOD8 == 4) {
                if (w0 < W_WORDS)     s_w[r_loc][w0 + 0] = buf.v[p][FULL_PASSES].x;
            } else if constexpr (REM_MOD8 == 2) {
                if (w0 < W_WORDS)     s_w[r_loc][w0 + 0] = static_cast<uint32_t>(buf.tail16[p]);
            }
        }
    }
}

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void stage_wave_weights_ptrs(
    uint32_t (&s_w)[16][W_STRIDE],
    const uint8_t* const (&w_ptrs)[4],
    size_t blk_off, int lane) {
    WaveWeightBuf<BBYTES> buf;
    prefetch_wave_weights<BBYTES>(buf, w_ptrs, blk_off, lane);
    commit_wave_weights<BBYTES, W_STRIDE>(s_w, buf, lane);
}

// V12b: Zero-persistent-VGPR prefetch helper (recomputes row pointers from W_base + n0, enables 100% GDDR6<->WMMA overlap!).
template <int BBYTES>
__device__ __forceinline__ void prefetch_wave_weights_base(
    WaveWeightBuf<BBYTES>& buf,
    const uint8_t* __restrict__ W_base,
    int n0, int N, size_t rbytes, size_t blk_off, int lane) {
    const uint8_t* w_ptrs[4];
    const int r_sub = lane >> 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_ptrs[p] = W_base + static_cast<size_t>(min(n0 + p * 4 + r_sub, N - 1)) * rbytes;
    }
    prefetch_wave_weights<BBYTES>(buf, w_ptrs, blk_off, lane);
}

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void stage_wave_weights_base(
    uint32_t (&s_w)[16][W_STRIDE],
    const uint8_t* __restrict__ W_base,
    int n0, int N, size_t rbytes, size_t blk_off, int lane) {
    WaveWeightBuf<BBYTES> buf;
    prefetch_wave_weights_base<BBYTES>(buf, W_base, n0, N, rbytes, blk_off, lane);
    commit_wave_weights<BBYTES, W_STRIDE>(s_w, buf, lane);
}

template <int QT, int NT, int XS32_R, int XS16_R, int I_LIM = 8>
__device__ __forceinline__ void eval_sb256_lds(
    const uint8_t* __restrict__ blk,
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs32)[XS32_R][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    const uint32_t* __restrict__ s_lut,
    int l16, int hi) {

    if constexpr (QT == 12) {
        // Q4_K (144 B): 4-byte aligned in LDS! Register-lean to stay <= 96 VGPRs (16 waves/SIMD on RDNA4!).
        const uint32_t h0 = lds_u32_a4(blk + 0);
        const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
        const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(h0 >> 16)));
        const uint8_t* qs = blk + 16;
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const uint32_t a0 = lds_u32_a4(blk + 4) >> sh;
            const uint32_t a1 = lds_u32_a4(blk + 8) >> sh;
            const uint32_t a2 = (g < 2) ? 0u : (lds_u32_a4(blk + 12) >> sh);
            const uint32_t sc0 = (g < 2) ? (a0 & 0x3Fu) : ((a2 & 0x0Fu) | (((a0 >> 6) & 3u) << 4));
            const uint32_t m0  = (g < 2) ? (a1 & 0x3Fu) : (((a2 >> 4) & 0x0Fu) | (((a1 >> 6) & 3u) << 4));
            const uint8_t* qg = qs + g * 32;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qg + h_off + 0),      q01 = lds_u32_a4(qg + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qg + 16 + h_off + 0), q11 = lds_u32_a4(qg + 16 + h_off + 4);
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack2(static_cast<int>(q00 & 0x0F0F0F0Fu), static_cast<int>(q01 & 0x0F0F0F0Fu)),
                WmmaS8::pack2(static_cast<int>(q10 & 0x0F0F0F0Fu), static_cast<int>(q11 & 0x0F0F0F0Fu)),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            const uint32_t sc1 = (g < 2) ? ((a0 >> 8) & 0x3Fu) : (((a2 >> 8) & 0x0Fu) | (((a0 >> 14) & 3u) << 4));
            const uint32_t m1  = (g < 2) ? ((a1 >> 8) & 0x3Fu) : (((a2 >> 12) & 0x0Fu) | (((a1 >> 14) & 3u) << 4));
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack2(static_cast<int>((q00 >> 4) & 0x0F0F0F0Fu), static_cast<int>((q01 >> 4) & 0x0F0F0F0Fu)),
                WmmaS8::pack2(static_cast<int>((q10 >> 4) & 0x0F0F0F0Fu), static_cast<int>((q11 >> 4) & 0x0F0F0F0Fu)),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#else
            const uint32_t sc1 = (g < 2) ? ((a0 >> 8) & 0x3Fu) : (((a2 >> 8) & 0x0Fu) | (((a0 >> 14) & 3u) << 4));
            const uint32_t m1  = (g < 2) ? ((a1 >> 8) & 0x3Fu) : (((a2 >> 12) & 0x0Fu) | (((a1 >> 14) & 3u) << 4));
            const uint32_t q00 = lds_u32_a4(qg + 0),  q01 = lds_u32_a4(qg + 4),  q02 = lds_u32_a4(qg + 8),  q03 = lds_u32_a4(qg + 12);
            const uint32_t q10 = lds_u32_a4(qg + 16), q11 = lds_u32_a4(qg + 20), q12 = lds_u32_a4(qg + 24), q13 = lds_u32_a4(qg + 28);
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack(q00 & 0x0F0F0F0Fu, q01 & 0x0F0F0F0Fu, q02 & 0x0F0F0F0Fu, q03 & 0x0F0F0F0Fu, hi),
                WmmaS8::pack(q10 & 0x0F0F0F0Fu, q11 & 0x0F0F0F0Fu, q12 & 0x0F0F0F0Fu, q13 & 0x0F0F0F0Fu, hi),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack((q00 >> 4) & 0x0F0F0F0Fu, (q01 >> 4) & 0x0F0F0F0Fu, (q02 >> 4) & 0x0F0F0F0Fu, (q03 >> 4) & 0x0F0F0F0Fu, hi),
                WmmaS8::pack((q10 >> 4) & 0x0F0F0F0Fu, (q11 >> 4) & 0x0F0F0F0Fu, (q12 >> 4) & 0x0F0F0F0Fu, (q13 >> 4) & 0x0F0F0F0Fu, hi),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#endif
        }
    } else if constexpr (QT == 13) {
        // Q5_K (176 B): 4-byte aligned in LDS!
        const uint32_t h0 = lds_u32_a4(blk + 0);
        const uint32_t h1 = lds_u32_a4(blk + 4);
        const uint32_t h2 = lds_u32_a4(blk + 8);
        const uint32_t h3 = lds_u32_a4(blk + 12);
        const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
        const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(h0 >> 16)));
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        auto hbit = [](uint32_t qhw, int bit) -> uint32_t {
            return ((qhw >> bit) & 0x01010101u) << 4;
        };
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const uint32_t a0 = h1 >> sh;
            const uint32_t a1 = h2 >> sh;
            uint32_t sc0, sc1, m0, m1;
            if (g < 2) {
                sc0 = a0 & 0x3Fu; sc1 = (a0 >> 8) & 0x3Fu;
                m0  = a1 & 0x3Fu; m1  = (a1 >> 8) & 0x3Fu;
            } else {
                const uint32_t a2 = h3 >> sh;
                sc0 = (a2 & 0x0Fu) | (((a0 >> 6) & 3u) << 4);
                sc1 = ((a2 >> 8) & 0x0Fu) | (((a0 >> 14) & 3u) << 4);
                m0  = ((a2 >> 4) & 0x0Fu) | (((a1 >> 6) & 3u) << 4);
                m1  = ((a2 >> 12) & 0x0Fu) | (((a1 >> 14) & 3u) << 4);
            }
            const int b0s = 2 * g, b1s = 2 * g + 1;
            const uint8_t* qg = qs + g * 32;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qg + h_off + 0),      q01 = lds_u32_a4(qg + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qg + 16 + h_off + 0), q11 = lds_u32_a4(qg + 16 + h_off + 4);
            const uint32_t m00 = lds_u32_a4(qh + h_off + 0),      m01 = lds_u32_a4(qh + h_off + 4);
            const uint32_t m10 = lds_u32_a4(qh + 16 + h_off + 0), m11 = lds_u32_a4(qh + 16 + h_off + 4);
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack2(static_cast<int>((q00 & 0x0F0F0F0Fu) | hbit(m00, b0s)), static_cast<int>((q01 & 0x0F0F0F0Fu) | hbit(m01, b0s))),
                WmmaS8::pack2(static_cast<int>((q10 & 0x0F0F0F0Fu) | hbit(m10, b0s)), static_cast<int>((q11 & 0x0F0F0F0Fu) | hbit(m11, b0s))),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack2(static_cast<int>(((q00 >> 4) & 0x0F0F0F0Fu) | hbit(m00, b1s)), static_cast<int>(((q01 >> 4) & 0x0F0F0F0Fu) | hbit(m01, b1s))),
                WmmaS8::pack2(static_cast<int>(((q10 >> 4) & 0x0F0F0F0Fu) | hbit(m10, b1s)), static_cast<int>(((q11 >> 4) & 0x0F0F0F0Fu) | hbit(m11, b1s))),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#else
            const uint32_t q00 = lds_u32_a4(qg + 0),  q01 = lds_u32_a4(qg + 4),  q02 = lds_u32_a4(qg + 8),  q03 = lds_u32_a4(qg + 12);
            const uint32_t q10 = lds_u32_a4(qg + 16), q11 = lds_u32_a4(qg + 20), q12 = lds_u32_a4(qg + 24), q13 = lds_u32_a4(qg + 28);
            const uint32_t m00 = lds_u32_a4(qh + 0),  m01 = lds_u32_a4(qh + 4),  m02 = lds_u32_a4(qh + 8),  m03 = lds_u32_a4(qh + 12);
            const uint32_t m10 = lds_u32_a4(qh + 16), m11 = lds_u32_a4(qh + 20), m12 = lds_u32_a4(qh + 24), m13 = lds_u32_a4(qh + 28);
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack((q00 & 0x0F0F0F0Fu) | hbit(m00, b0s), (q01 & 0x0F0F0F0Fu) | hbit(m01, b0s),
                             (q02 & 0x0F0F0F0Fu) | hbit(m02, b0s), (q03 & 0x0F0F0F0Fu) | hbit(m03, b0s), hi),
                WmmaS8::pack((q10 & 0x0F0F0F0Fu) | hbit(m10, b0s), (q11 & 0x0F0F0F0Fu) | hbit(m11, b0s),
                             (q12 & 0x0F0F0F0Fu) | hbit(m12, b0s), (q13 & 0x0F0F0F0Fu) | hbit(m13, b0s), hi),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack(((q00 >> 4) & 0x0F0F0F0Fu) | hbit(m00, b1s), ((q01 >> 4) & 0x0F0F0F0Fu) | hbit(m01, b1s),
                             ((q02 >> 4) & 0x0F0F0F0Fu) | hbit(m02, b1s), ((q03 >> 4) & 0x0F0F0F0Fu) | hbit(m03, b1s), hi),
                WmmaS8::pack(((q10 >> 4) & 0x0F0F0F0Fu) | hbit(m10, b1s), ((q11 >> 4) & 0x0F0F0F0Fu) | hbit(m11, b1s),
                             ((q12 >> 4) & 0x0F0F0F0Fu) | hbit(m12, b1s), ((q13 >> 4) & 0x0F0F0F0Fu) | hbit(m13, b1s), hi),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#endif
        }
    } else if constexpr (QT == 10) {
        // Q2_K (84 B): 4-byte aligned in LDS! Uses accum_pair16 (1x s_dx load per 32 elems!).
        const float d     = lds_f16(blk + 80);
        const float ndmin = -lds_f16(blk + 82);
        const uint8_t* sc = blk;
        const uint8_t* qs = blk + 16;
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qh = qs + half * 32;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qh + h_off + 0),      q01 = lds_u32_a4(qh + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qh + 16 + h_off + 0), q11 = lds_u32_a4(qh + 16 + h_off + 4);
#else
            const uint32_t q00 = lds_u32_a4(qh + 0),  q01 = lds_u32_a4(qh + 4),  q02 = lds_u32_a4(qh + 8),  q03 = lds_u32_a4(qh + 12);
            const uint32_t q10 = lds_u32_a4(qh + 16), q11 = lds_u32_a4(qh + 20), q12 = lds_u32_a4(qh + 24), q13 = lds_u32_a4(qh + 28);
#endif
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int sh = k * 2;
                const int sb32 = half * 4 + k;
                const uint16_t s01 = lds_u16(sc + sb32 * 2);
                const uint32_t s0 = s01 & 0xFFu;
                const uint32_t s1 = s01 >> 8;
#if GLIMMER_HIP_IS_GFX12
                accum_pair16<NT, true, XS16_R, I_LIM>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack2(static_cast<int>((q00 >> sh) & 0x03030303u), static_cast<int>((q01 >> sh) & 0x03030303u)),
                    d * static_cast<float>(s0 & 0x0Fu), ndmin * static_cast<float>(s0 >> 4),
                    WmmaS8::pack2(static_cast<int>((q10 >> sh) & 0x03030303u), static_cast<int>((q11 >> sh) & 0x03030303u)),
                    d * static_cast<float>(s1 & 0x0Fu), ndmin * static_cast<float>(s1 >> 4));
#else
                accum_pair16<NT, true, XS16_R, I_LIM>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack((q00 >> sh) & 0x03030303u, (q01 >> sh) & 0x03030303u,
                                 (q02 >> sh) & 0x03030303u, (q03 >> sh) & 0x03030303u, hi),
                    d * static_cast<float>(s0 & 0x0Fu), ndmin * static_cast<float>(s0 >> 4),
                    WmmaS8::pack((q10 >> sh) & 0x03030303u, (q11 >> sh) & 0x03030303u,
                                 (q12 >> sh) & 0x03030303u, (q13 >> sh) & 0x03030303u, hi),
                    d * static_cast<float>(s1 & 0x0Fu), ndmin * static_cast<float>(s1 >> 4));
#endif
            }
        }
    } else if constexpr (QT == 11) {
        // Q3_K (110 B): zero-extra-VGPR accum_pair16_direct!
        const float d_all = lds_f16(blk + 108);
        const uint32_t scw0 = lds_u32_a4(blk + 96);
        const uint32_t scw1 = lds_u32_a4(blk + 100);
        const uint32_t scwh = lds_u32_a4(blk + 104);
        const uint32_t sc_words[4] = {
            (scw0 & 0x0F0F0F0Fu) | (((scwh >> 0) & 0x03030303u) << 4),
            (scw1 & 0x0F0F0F0Fu) | (((scwh >> 2) & 0x03030303u) << 4),
            ((scw0 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 4) & 0x03030303u) << 4),
            ((scw1 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 6) & 0x03030303u) << 4)
        };
        auto q3_sub = [](uint32_t qw, int sh, uint32_t hmw, int bit) -> int {
            const uint32_t q2 = (qw >> sh) & 0x03030303u;
            const uint32_t miss = ((~hmw) >> bit) & 0x01010101u;
            return hip_dev::vsub4(static_cast<int>(q2), static_cast<int>(miss << 2));
        };
#if GLIMMER_HIP_IS_GFX12
        const int h_off = hi ? 8 : 0;
        const uint32_t hm00 = lds_u32_a4(blk + h_off + 0),      hm01 = lds_u32_a4(blk + h_off + 4);
        const uint32_t hm10 = lds_u32_a4(blk + 16 + h_off + 0), hm11 = lds_u32_a4(blk + 16 + h_off + 4);
#else
        const uint32_t hm00 = lds_u32_a4(blk + 0),  hm01 = lds_u32_a4(blk + 4),  hm02 = lds_u32_a4(blk + 8),  hm03 = lds_u32_a4(blk + 12);
        const uint32_t hm10 = lds_u32_a4(blk + 16), hm11 = lds_u32_a4(blk + 20), hm12 = lds_u32_a4(blk + 24), hm13 = lds_u32_a4(blk + 28);
#endif
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qs = blk + 32 + half * 32;
#if GLIMMER_HIP_IS_GFX12
            const uint32_t q00 = lds_u32_a4(qs + h_off + 0),      q01 = lds_u32_a4(qs + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qs + 16 + h_off + 0), q11 = lds_u32_a4(qs + 16 + h_off + 4);
#else
            const uint32_t q00 = lds_u32_a4(qs + 0),  q01 = lds_u32_a4(qs + 4),  q02 = lds_u32_a4(qs + 8),  q03 = lds_u32_a4(qs + 12);
            const uint32_t q10 = lds_u32_a4(qs + 16), q11 = lds_u32_a4(qs + 20), q12 = lds_u32_a4(qs + 24), q13 = lds_u32_a4(qs + 28);
#endif
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int sh = k * 2;
                const int bit = half * 4 + k;
                const int sb32 = half * 4 + k;
                const int is = sb32 * 2;
                const int s0 = static_cast<int>((sc_words[is >> 2] >> (8 * (is & 3))) & 0xFFu) - 32;
                const int s1 = static_cast<int>((sc_words[(is + 1) >> 2] >> (8 * ((is + 1) & 3))) & 0xFFu) - 32;
#if GLIMMER_HIP_IS_GFX12
                accum_pair16_iscale<NT, I_LIM>(acc, s_xq, s_dx, sb32, l16, hi,
                    WmmaS8::pack2(q3_sub(q00, sh, hm00, bit), q3_sub(q01, sh, hm01, bit)), s0,
                    WmmaS8::pack2(q3_sub(q10, sh, hm10, bit), q3_sub(q11, sh, hm11, bit)), s1, d_all);
#else
                accum_pair16_iscale<NT, I_LIM>(acc, s_xq, s_dx, sb32, l16, hi,
                    WmmaS8::pack(q3_sub(q00, sh, hm00, bit), q3_sub(q01, sh, hm01, bit),
                                 q3_sub(q02, sh, hm02, bit), q3_sub(q03, sh, hm03, bit), hi), s0,
                    WmmaS8::pack(q3_sub(q10, sh, hm10, bit), q3_sub(q11, sh, hm11, bit),
                                 q3_sub(q12, sh, hm12, bit), q3_sub(q13, sh, hm13, bit), hi), s1, d_all);
#endif
            }
        }
    } else if constexpr (QT == 14) {
        // Q6_K (210 B): ql (0..127), qh (128..191) ALL 4-byte aligned in LDS!
        const float d = lds_f16(blk + 208);
        auto mk6 = [](uint32_t l, int lsh, uint32_t h, int hsh) -> int {
            const uint32_t u = ((l >> lsh) & 0x0F0F0F0Fu) | (((h >> hsh) & 0x03030303u) << 4);
            return hip_dev::sub32_bytes(u);
        };
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
#pragma nounroll
            for (int is = 0; is < 2; ++is) {
                const int loff = is * 16;
                const int base16 = half * 8 + is;
#if GLIMMER_HIP_IS_GFX12
                const int h_off = hi ? 8 : 0;
                const uint32_t ql00 = lds_u32_a4(ql + loff + h_off + 0),      ql01 = lds_u32_a4(ql + loff + h_off + 4);
                const uint32_t ql10 = lds_u32_a4(ql + 32 + loff + h_off + 0), ql11 = lds_u32_a4(ql + 32 + loff + h_off + 4);
                const uint32_t qh0  = lds_u32_a4(qh + loff + h_off + 0),      qh1  = lds_u32_a4(qh + loff + h_off + 4);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 0, l16, hi,
                    WmmaS8::pack2(mk6(ql00,0,qh0,0), mk6(ql01,0,qh1,0)), d * static_cast<float>(sc[is + 0]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 2, l16, hi,
                    WmmaS8::pack2(mk6(ql10,0,qh0,2), mk6(ql11,0,qh1,2)), d * static_cast<float>(sc[is + 2]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 4, l16, hi,
                    WmmaS8::pack2(mk6(ql00,4,qh0,4), mk6(ql01,4,qh1,4)), d * static_cast<float>(sc[is + 4]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 6, l16, hi,
                    WmmaS8::pack2(mk6(ql10,4,qh0,6), mk6(ql11,4,qh1,6)), d * static_cast<float>(sc[is + 6]), 0.0f);
#else
                const uint32_t ql00 = lds_u32_a4(ql + loff + 0),  ql01 = lds_u32_a4(ql + loff + 4),
                               ql02 = lds_u32_a4(ql + loff + 8),  ql03 = lds_u32_a4(ql + loff + 12);
                const uint32_t ql10 = lds_u32_a4(ql + 32 + loff + 0),  ql11 = lds_u32_a4(ql + 32 + loff + 4),
                               ql12 = lds_u32_a4(ql + 32 + loff + 8),  ql13 = lds_u32_a4(ql + 32 + loff + 12);
                const uint32_t qh0  = lds_u32_a4(qh + loff + 0),  qh1  = lds_u32_a4(qh + loff + 4),
                               qh2  = lds_u32_a4(qh + loff + 8),  qh3  = lds_u32_a4(qh + loff + 12);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 0, l16, hi,
                    WmmaS8::pack(mk6(ql00,0,qh0,0), mk6(ql01,0,qh1,0), mk6(ql02,0,qh2,0), mk6(ql03,0,qh3,0), hi),
                    d * static_cast<float>(sc[is + 0]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 2, l16, hi,
                    WmmaS8::pack(mk6(ql10,0,qh0,2), mk6(ql11,0,qh1,2), mk6(ql12,0,qh2,2), mk6(ql13,0,qh3,2), hi),
                    d * static_cast<float>(sc[is + 2]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 4, l16, hi,
                    WmmaS8::pack(mk6(ql00,4,qh0,4), mk6(ql01,4,qh1,4), mk6(ql02,4,qh2,4), mk6(ql03,4,qh3,4), hi),
                    d * static_cast<float>(sc[is + 4]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 6, l16, hi,
                    WmmaS8::pack(mk6(ql10,4,qh0,6), mk6(ql11,4,qh1,6), mk6(ql12,4,qh2,6), mk6(ql13,4,qh3,6), hi),
                    d * static_cast<float>(sc[is + 6]), 0.0f);
#endif
            }
        }
    } else if constexpr (QT == 23) {
        // IQ4_XS (136 B): register-lean accum_sub32!
        const float d = lds_f16(blk);
        const uint16_t sc_h = lds_u16(blk + 2);
        const uint32_t sc_l = lds_u32_a4(blk + 4);
        const uint8_t* qs = blk + 8;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((sc_l >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4)) - 32;
            const float dl = d * static_cast<float>(ls);
            const uint8_t* qb = qs + ib * 16;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const int2 v0 = hip_dev::iq4_lut16(lds_u32_a4(qb + h_off + 0));
            const int2 v1 = hip_dev::iq4_lut16(lds_u32_a4(qb + h_off + 4));
            accum_sub32<NT, false, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack2(v0.x, v1.x), WmmaS8::pack2(v0.y, v1.y), dl, 0.0f);
#else
            const int2 v0 = hip_dev::iq4_lut16(lds_u32_a4(qb + 0));
            const int2 v1 = hip_dev::iq4_lut16(lds_u32_a4(qb + 4));
            const int2 v2 = hip_dev::iq4_lut16(lds_u32_a4(qb + 8));
            const int2 v3 = hip_dev::iq4_lut16(lds_u32_a4(qb + 12));
            accum_sub32<NT, false, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(v0.x, v1.x, v2.x, v3.x, hi),
                                   WmmaS8::pack(v0.y, v1.y, v2.y, v3.y, hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 18) {
        // IQ3_XXS (98 B): hoisted-d + integer-scale accum_sub32_iscale_nod!
        const float d4 = lds_f16(blk) * 0.25f;
        const uint8_t* qs = blk + 2;
        uint32_t w_ss = lds_u32_a4(blk + 64);
        f32x8_t sb_acc[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) sb_acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t wn_ss = lds_u32_a4(blk + 68 + ib * 4);
            const uint32_t aux   = __builtin_amdgcn_alignbyte(wn_ss, w_ss, 2);
            w_ss = wn_ss;
            const int k_sc = static_cast<int>((aux >> 28) << 1) | 1;
            const uint8_t* qb = qs + ib * 8;
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint16_t p0 = lds_u16(qb + (hi ? 2 : 0));
            const uint16_t p1 = lds_u16(qb + (hi ? 6 : 4));
            const uint8_t s0 = ksigns_iq2xs_dev((aux >> (7 * l0)) & 127u);
            const uint8_t s1 = ksigns_iq2xs_dev((aux >> (7 * l1)) & 127u);
            const int w00 = hip_dev::iq_sign_negate(s_lut[p0 & 0xFFu], static_cast<uint32_t>(s0) & 0xFu);
            const int w01 = hip_dev::iq_sign_negate(s_lut[p0 >> 8],    static_cast<uint32_t>(s0 >> 4) & 0xFu);
            const int w10 = hip_dev::iq_sign_negate(s_lut[p1 & 0xFFu], static_cast<uint32_t>(s1) & 0xFu);
            const int w11 = hip_dev::iq_sign_negate(s_lut[p1 >> 8],    static_cast<uint32_t>(s1 >> 4) & 0xFu);
            accum_sub32_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                              WmmaS8::pack2(w00, w01), WmmaS8::pack2(w10, w11), k_sc);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint8_t sgn = ksigns_iq2xs_dev((aux >> (7 * l)) & 127u);
                w[2 * l + 0] = hip_dev::iq_sign_negate(s_lut[qb[2 * l + 0]], static_cast<uint32_t>(sgn) & 0xFu);
                w[2 * l + 1] = hip_dev::iq_sign_negate(s_lut[qb[2 * l + 1]], static_cast<uint32_t>(sgn >> 4) & 0xFu);
            }
            accum_sub32_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                              WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                              WmmaS8::pack(w[4], w[5], w[6], w[7], hi), k_sc);
#endif
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < I_LIM; ++i) acc[nt][i] = fmaf(d4, sb_acc[nt][i], acc[nt][i]);
    } else if constexpr (QT == 21) {
        // IQ3_S (110 B): LDS-resident 2 KiB LUT + hoisted-d + integer-scale accum_sub32_iscale_nod!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
        const uint32_t w16 = lds_u32_a4(blk + 64);
        const uint32_t w17 = lds_u32_a4(blk + 68);
        const uint32_t w18 = lds_u32_a4(blk + 72);
        const uint32_t qh0 = __builtin_amdgcn_alignbyte(w17, w16, 2);
        const uint32_t qh1 = __builtin_amdgcn_alignbyte(w18, w17, 2);
        const uint32_t scw = __builtin_amdgcn_alignbyte(lds_u32_a4(blk + 108), lds_u32_a4(blk + 104), 2);
        uint32_t w_sgn = w18;
        f32x8_t sb_acc[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) sb_acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const int k_sc = static_cast<int>(((scw >> (4 * ib)) & 0x0Fu) << 1) | 1;
            const uint32_t hb = (((ib < 4) ? qh0 : qh1) >> (8 * (ib & 3))) & 0xFFu;
            const uint32_t wn_sgn = lds_u32_a4(blk + 76 + ib * 4);
            const uint32_t sgw    = __builtin_amdgcn_alignbyte(wn_sgn, w_sgn, 2);
            w_sgn = wn_sgn;
            const uint8_t* qb = qs + ib * 8;
#if GLIMMER_HIP_IS_GFX12
            const uint16_t p0 = lds_u16(qb + (hi ? 2 : 0));
            const uint16_t p1 = lds_u16(qb + (hi ? 6 : 4));
            const uint32_t ssh = sgw >> (hi ? 8 : 0);
            const uint32_t hsh = hb  >> (hi ? 2 : 0);
            const uint32_t i00 = (p0 & 0xFFu) | ((hsh & 1u) << 8);
            const uint32_t i01 = (p0 >> 8)    | (((hsh >> 1) & 1u) << 8);
            const uint32_t i10 = (p1 & 0xFFu) | (((hsh >> 4) & 1u) << 8);
            const uint32_t i11 = (p1 >> 8)    | (((hsh >> 5) & 1u) << 8);
            const uint32_t s0 = ssh & 0xFFu, s1 = (ssh >> 16) & 0xFFu;
            accum_sub32_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                WmmaS8::pack2(hip_dev::iq_sign_negate(s_lut[i00], s0 & 0xFu),
                              hip_dev::iq_sign_negate(s_lut[i01], (s0 >> 4) & 0xFu)),
                WmmaS8::pack2(hip_dev::iq_sign_negate(s_lut[i10], s1 & 0xFu),
                              hip_dev::iq_sign_negate(s_lut[i11], (s1 >> 4) & 0xFu)),
                k_sc);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t i0 = static_cast<uint32_t>(qb[2 * l + 0]) | (((hb >> (2 * l + 0)) & 1u) << 8);
                const uint32_t i1 = static_cast<uint32_t>(qb[2 * l + 1]) | (((hb >> (2 * l + 1)) & 1u) << 8);
                const uint32_t s = (sgw >> (8 * l)) & 0xFFu;
                w[2 * l + 0] = hip_dev::iq_sign_negate(s_lut[i0], s & 0xFu);
                w[2 * l + 1] = hip_dev::iq_sign_negate(s_lut[i1], (s >> 4) & 0xFu);
            }
            accum_sub32_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                              WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                              WmmaS8::pack(w[4], w[5], w[6], w[7], hi), k_sc);
#endif
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < I_LIM; ++i) acc[nt][i] = fmaf(d, sb_acc[nt][i], acc[nt][i]);
    } else if constexpr (QT == 16) {
        // IQ2_XXS (66 B): LDS-resident 2 KiB LUT + hoisted-d + integer-scale accum_sub32_iscale_nod!
        const uint64_t* sl64 = reinterpret_cast<const uint64_t*>(s_lut);
        uint32_t w_cur = lds_u32_a4(blk + 0);
        const float d8 = __half2float(__ushort_as_half(static_cast<uint16_t>(w_cur & 0xFFFFu))) * 0.125f;
        f32x8_t sb_acc[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) sb_acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t w_mid = lds_u32_a4(blk + 4 + ib * 8);
            const uint32_t w_end = lds_u32_a4(blk + 8 + ib * 8);
            const uint32_t gw    = __builtin_amdgcn_alignbyte(w_mid, w_cur, 2);
            const uint32_t aux   = __builtin_amdgcn_alignbyte(w_end, w_mid, 2);
            w_cur = w_end;
            const int k_sc = static_cast<int>((aux >> 28) << 1) | 1;
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint32_t gsh = gw >> (hi ? 8 : 0);
            int w00, w01, w10, w11;
            iq_grid64_signed(sl64[gsh & 0xFFu],          ksigns_iq2xs_dev((aux >> (7 * l0)) & 127u), w00, w01);
            iq_grid64_signed(sl64[(gsh >> 16) & 0xFFu],  ksigns_iq2xs_dev((aux >> (7 * l1)) & 127u), w10, w11);
            accum_sub32_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                              WmmaS8::pack2(w00, w01), WmmaS8::pack2(w10, w11), k_sc);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                iq_grid64_signed(sl64[(gw >> (8 * l)) & 0xFFu], ksigns_iq2xs_dev((aux >> (7 * l)) & 127u),
                                 w[2 * l + 0], w[2 * l + 1]);
            }
            accum_sub32_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                              WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                              WmmaS8::pack(w[4], w[5], w[6], w[7], hi), k_sc);
#endif
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < I_LIM; ++i) acc[nt][i] = fmaf(d8, sb_acc[nt][i], acc[nt][i]);
    } else if constexpr (QT == 17) {
        // IQ2_XS (74 B): LDS-resident 4 KiB codebook LUT + hoisted-d accum_pair16_iscale_nod!
        const uint64_t* sl64 = reinterpret_cast<const uint64_t*>(s_lut);
        const float d8 = lds_f16(blk) * 0.125f;
        const uint8_t* qs = blk + 2;
        const uint32_t w16 = lds_u32_a4(blk + 64);
        const uint32_t w17 = lds_u32_a4(blk + 68);
        const uint32_t w18 = lds_u32_a4(blk + 72);
        const uint32_t sc0 = __builtin_amdgcn_alignbyte(w17, w16, 2);
        const uint32_t sc1 = __builtin_amdgcn_alignbyte(w18, w17, 2);
        f32x8_t sb_acc[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) sb_acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t scb = (((ib < 4) ? sc0 : sc1) >> (8 * (ib & 3))) & 0xFFu;
            const int k0 = static_cast<int>((scb & 0x0Fu) << 1) | 1;
            const int k1 = static_cast<int>((scb >> 4) << 1) | 1;
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint16_t qw0 = lds_u16(qs + (ib * 4 + l0) * 2);
            const uint16_t qw1 = lds_u16(qs + (ib * 4 + l1) * 2);
            int w00, w01, w10, w11;
            iq_grid64_signed(sl64[qw0 & 511u], ksigns_iq2xs_dev(qw0 >> 9), w00, w01);
            iq_grid64_signed(sl64[qw1 & 511u], ksigns_iq2xs_dev(qw1 >> 9), w10, w11);
            accum_pair16_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                               WmmaS8::pack2(w00, w01), k0, WmmaS8::pack2(w10, w11), k1);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint16_t qw = lds_u16(qs + (ib * 4 + l) * 2);
                iq_grid64_signed(sl64[qw & 511u], ksigns_iq2xs_dev(qw >> 9),
                                 w[2 * l + 0], w[2 * l + 1]);
            }
            accum_pair16_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                               WmmaS8::pack(w[0], w[1], w[2], w[3], hi), k0,
                                               WmmaS8::pack(w[4], w[5], w[6], w[7], hi), k1);
#endif
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < I_LIM; ++i) acc[nt][i] = fmaf(d8, sb_acc[nt][i], acc[nt][i]);
    } else if constexpr (QT == 22) {
        // IQ2_S (82 B): LDS-resident 8 KiB codebook LUT + VGPR-lean hoisted-d (<= 95 VGPRs = 16 waves/SIMD!).
        const uint64_t* sl64 = reinterpret_cast<const uint64_t*>(s_lut);
        uint32_t w_qs  = lds_u32_a4(blk + 0);
        uint32_t w_sgn = lds_u32_a4(blk + 32);
        f32x8_t sb_acc[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) sb_acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t qh_lo = lds_u32_a4(blk + 64 + half * 4);
            const uint32_t qh_hi = lds_u32_a4(blk + 68 + half * 4);
            const uint32_t sc_lo = lds_u32_a4(blk + 72 + half * 4);
            const uint32_t sc_hi = lds_u32_a4(blk + 76 + half * 4);
            const uint32_t qhw   = __builtin_amdgcn_alignbyte(qh_hi, qh_lo, 2);
            const uint32_t scw   = __builtin_amdgcn_alignbyte(sc_hi, sc_lo, 2);
#pragma nounroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t scb = (scw >> (8 * j)) & 0xFFu;
                const uint32_t hb  = (qhw >> (8 * j)) & 0xFFu;
                const int k0 = static_cast<int>((scb & 0x0Fu) << 1) | 1;
                const int k1 = static_cast<int>((scb >> 4) << 1) | 1;
                const uint32_t wn_qs  = lds_u32_a4(blk + 4  + ib * 4);
                const uint32_t wn_sgn = lds_u32_a4(blk + 36 + ib * 4);
                const uint32_t qsw    = __builtin_amdgcn_alignbyte(wn_qs,  w_qs,  2);
                const uint32_t sgw    = __builtin_amdgcn_alignbyte(wn_sgn, w_sgn, 2);
                w_qs  = wn_qs;
                w_sgn = wn_sgn;
#if GLIMMER_HIP_IS_GFX12
                const uint32_t qsh = qsw >> (hi ? 8 : 0);
                const uint32_t ssh = sgw >> (hi ? 8 : 0);
                const uint32_t hsh = hb  >> (hi ? 2 : 0);
                const uint32_t i0 = (qsh & 0xFFu)         | ((hsh & 3u) << 8);
                const uint32_t i1 = ((qsh >> 16) & 0xFFu) | (((hsh >> 4) & 3u) << 8);
                int w00, w01, w10, w11;
                iq_grid64_signed(sl64[i0], static_cast<uint8_t>(ssh),       w00, w01);
                iq_grid64_signed(sl64[i1], static_cast<uint8_t>(ssh >> 16), w10, w11);
                accum_pair16_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                                   WmmaS8::pack2(w00, w01), k0, WmmaS8::pack2(w10, w11), k1);
#else
                int w[8];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = ((qsw >> (8 * l)) & 0xFFu) | (((hb >> (2 * l)) & 3u) << 8);
                    iq_grid64_signed(sl64[idx], static_cast<uint8_t>(sgw >> (8 * l)), w[2 * l + 0], w[2 * l + 1]);
                }
                accum_pair16_iscale_nod<NT, I_LIM>(sb_acc, s_xq, s_dx, ib, l16, hi,
                                                   WmmaS8::pack(w[0], w[1], w[2], w[3], hi), k0,
                                                   WmmaS8::pack(w[4], w[5], w[6], w[7], hi), k1);
#endif
            }
        }
        const float d8 = lds_f16(blk) * 0.125f;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < I_LIM; ++i) acc[nt][i] = fmaf(d8, sb_acc[nt][i], acc[nt][i]);
    } else if constexpr (QT == 19) {
        // IQ1_S (50 B) -> uses fast 3-op hip_iq1s_u2!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 34;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t hw = lds_u16(qh + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float bias = dl * ((hw & 0x8000u) ? -0.125f : 0.125f);
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint32_t i0 = static_cast<uint32_t>(qs[ib * 4 + l0]) | (((hw >> (3 * l0)) & 7u) << 8);
            const uint32_t i1 = static_cast<uint32_t>(qs[ib * 4 + l1]) | (((hw >> (3 * l1)) & 7u) << 8);
            const uint2 g0 = hip_iq1s_u2(i0);
            const uint2 g1 = hip_iq1s_u2(i1);
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2(static_cast<int>(g0.x), static_cast<int>(g0.y)),
                WmmaS8::pack2(static_cast<int>(g1.x), static_cast<int>(g1.y)),
                dl, bias);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | (((hw >> (3 * l)) & 7u) << 8);
                const uint2 g = hip_iq1s_u2(idx);
                w[2 * l + 0] = static_cast<int>(g.x);
                w[2 * l + 1] = static_cast<int>(g.y);
            }
            accum_sub32<NT, true, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                  WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                  WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, bias);
#endif
        }
    } else if constexpr (QT == 29) {
        // IQ1_M (56 B) -> uses fast hip_iq1s_u2 + accum_pair16!
        const uint16_t s0 = lds_u16(blk + 48), s1 = lds_u16(blk + 50);
        const uint16_t s2 = lds_u16(blk + 52), s3 = lds_u16(blk + 54);
        const uint16_t scw[4] = {s0, s1, s2, s3};
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                      ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = __half2float(__ushort_as_half(d_bits)) * 0.125f;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        auto mk_iq1m_8x = [](uint2 g, bool neg_delta, int& out0, int& out1) {
            const uint32_t a8 = (g.x << 3) & 0xF8F8F8F8u;
            const uint32_t b8 = (g.y << 3) & 0xF8F8F8F8u;
            if (neg_delta) {
                out0 = hip_dev::vsub4(static_cast<int>(a8), 0x01010101);
                out1 = hip_dev::vsub4(static_cast<int>(b8), 0x01010101);
            } else {
                out0 = static_cast<int>(a8 | 0x01010101u);
                out1 = static_cast<int>(b8 | 0x01010101u);
            }
        };
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t sw = scw[ib >> 1];
            const int sh = 6 * (ib & 1);
            const float dl0 = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const float dl1 = d * static_cast<float>(2 * ((sw >> (sh + 3)) & 7u) + 1);
            const uint8_t h0 = qh[ib * 2 + 0], h1 = qh[ib * 2 + 1];
#if GLIMMER_HIP_IS_GFX12
            const uint32_t idx0 = static_cast<uint32_t>(qs[ib * 4 + hi])     | ((static_cast<uint32_t>(h0) << (hi ? 4 : 8)) & 0x700u);
            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 4 + 2 + hi]) | ((static_cast<uint32_t>(h1) << (hi ? 4 : 8)) & 0x700u);
            int w00, w01, w10, w11;
            mk_iq1m_8x(hip_iq1s_u2(idx0), (h0 & (hi ? 0x80u : 0x08u)) != 0u, w00, w01);
            mk_iq1m_8x(hip_iq1s_u2(idx1), (h1 & (hi ? 0x80u : 0x08u)) != 0u, w10, w11);
            accum_pair16<NT, false, XS16_R, I_LIM>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack2(w00, w01), dl0, 0.0f, WmmaS8::pack2(w10, w11), dl1, 0.0f);
#else
            const uint32_t idx0 = static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
            const uint32_t idx2 = static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
            const uint32_t idx3 = static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
            int w0, w1, w2, w3, w4, w5, w6, w7;
            mk_iq1m_8x(hip_iq1s_u2(idx0), (h0 & 0x08u) != 0u, w0, w1);
            mk_iq1m_8x(hip_iq1s_u2(idx1), (h0 & 0x80u) != 0u, w2, w3);
            mk_iq1m_8x(hip_iq1s_u2(idx2), (h1 & 0x08u) != 0u, w4, w5);
            mk_iq1m_8x(hip_iq1s_u2(idx3), (h1 & 0x80u) != 0u, w6, w7);
            accum_pair16<NT, false, XS16_R, I_LIM>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack(w0, w1, w2, w3, hi), dl0, 0.0f,
                                    WmmaS8::pack(w4, w5, w6, w7, hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 50) {
        // RP_Q2 (80 B): 100% lossless zero-LUT repack of IQ1_S & IQ1_M (1 v_perm_b32 / 4 weights!).
        const float d = lds_f16(blk + 76) * 0.125f;
        const uint32_t dmask = lds_u32_a4(blk + 64);
        const uint8_t* sc = blk + 68;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sb = sc[ib];
            const float dl0 = d * static_cast<float>(2 * static_cast<int>(sb & 0x0Fu) + 1);
            const float dl1 = d * static_cast<float>(2 * static_cast<int>(sb >> 4) + 1);
            const uint32_t qw0 = lds_u32_a4(blk + ib * 8 + 0);
            const uint32_t qw1 = lds_u32_a4(blk + ib * 8 + 4);
#if GLIMMER_HIP_IS_GFX12
            const bool n0 = ((dmask >> (ib * 4 + hi)) & 1u) != 0u;
            const bool n1 = ((dmask >> (ib * 4 + 2 + hi)) & 1u) != 0u;
            const uint32_t h0 = hi ? (qw0 >> 16) : qw0;
            const uint32_t h1 = hi ? (qw1 >> 16) : qw1;
            accum_pair16<NT, false, XS16_R, I_LIM>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack2(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(h0 & 0xFFu), n0),
                              hip_dev::rp_q2_unpack4(static_cast<uint8_t>((h0 >> 8) & 0xFFu), n0)), dl0, 0.0f,
                WmmaS8::pack2(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(h1 & 0xFFu), n1),
                              hip_dev::rp_q2_unpack4(static_cast<uint8_t>((h1 >> 8) & 0xFFu), n1)), dl1, 0.0f);
#else
            const bool n0a = ((dmask >> (ib * 4 + 0)) & 1u) != 0u;
            const bool n0b = ((dmask >> (ib * 4 + 1)) & 1u) != 0u;
            const bool n1a = ((dmask >> (ib * 4 + 2)) & 1u) != 0u;
            const bool n1b = ((dmask >> (ib * 4 + 3)) & 1u) != 0u;
            accum_pair16<NT, false, XS16_R, I_LIM>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw0 & 0xFFu), n0a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw0 >> 8) & 0xFFu), n0a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw0 >> 16) & 0xFFu), n0b),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw0 >> 24), n0b), hi), dl0, 0.0f,
                WmmaS8::pack(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw1 & 0xFFu), n1a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw1 >> 8) & 0xFFu), n1a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw1 >> 16) & 0xFFu), n1b),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw1 >> 24), n1b), hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 51) {
        // RP_Q3 (108 B): 100% lossless zero-LUT repack of IQ2_XXS / IQ2_XS / IQ2_S (1 v_perm_b32 / 4 weights!).
        const float d = lds_f16(blk + 104);
        const uint8_t* sc = blk + 96;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sb = sc[ib];
            const float dl0 = d * (0.125f + 0.25f * static_cast<float>(sb & 0x0Fu));
            const float dl1 = d * (0.125f + 0.25f * static_cast<float>(sb >> 4));
            const uint32_t u0 = lds_u32_a4(blk + ib * 12 + 0);
            const uint32_t u1 = lds_u32_a4(blk + ib * 12 + 4);
            const uint32_t u2 = lds_u32_a4(blk + ib * 12 + 8);
#if GLIMMER_HIP_IS_GFX12
            uint32_t c0, c1, c2, c3;
            if (hi == 0) {
                c0 = u0 & 0x07070707u;
                c1 = (u0 >> 3) & 0x07070707u;
                c2 = u2 & 0x07070707u;
                c3 = (u2 >> 3) & 0x07070707u;
            } else {
                c0 = u1 & 0x07070707u;
                c1 = (u1 >> 3) & 0x07070707u;
                c2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                c3 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
            }
            accum_pair16<NT, false, XS16_R, I_LIM>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack2(hip_dev::rp_q3_unpack4(c0), hip_dev::rp_q3_unpack4(c1)), dl0, 0.0f,
                WmmaS8::pack2(hip_dev::rp_q3_unpack4(c2), hip_dev::rp_q3_unpack4(c3)), dl1, 0.0f);
#else
            accum_pair16<NT, false, XS16_R, I_LIM>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack(hip_dev::rp_q3_unpack4(u0 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u0 >> 3) & 0x07070707u),
                             hip_dev::rp_q3_unpack4(u1 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u1 >> 3) & 0x07070707u), hi), dl0, 0.0f,
                WmmaS8::pack(hip_dev::rp_q3_unpack4(u2 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u2 >> 3) & 0x07070707u),
                             hip_dev::rp_q3_unpack4(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u)),
                             hip_dev::rp_q3_unpack4(((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u)), hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 52) {
        // RP_Q4_IQ3S (136 B): 100% lossless zero-LUT repack of IQ3_S (exact signed int8 2*q-15, zero FP16 xs32 bias!).
        const float d = lds_f16(blk + 132);
        const uint32_t sc8 = lds_u32_a4(blk + 128);
        auto q4_to_s8 = [](uint32_t u) -> int {
            return hip_dev::vsub4(static_cast<int>((u & 0x0F0F0F0Fu) << 1), 0x0F0F0F0F);
        };
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib)) & 0x0Fu));
            const uint8_t* qb = blk + ib * 16;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q0 = lds_u32_a4(qb + h_off + 0), q1 = lds_u32_a4(qb + h_off + 4);
            accum_sub32<NT, false, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2(q4_to_s8(q0), q4_to_s8(q1)),
                WmmaS8::pack2(q4_to_s8(q0 >> 4), q4_to_s8(q1 >> 4)),
                dl, 0.0f);
#else
            const uint32_t q0 = lds_u32_a4(qb + 0), q1 = lds_u32_a4(qb + 4),
                           q2 = lds_u32_a4(qb + 8), q3 = lds_u32_a4(qb + 12);
            accum_sub32<NT, false, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack(q4_to_s8(q0), q4_to_s8(q1), q4_to_s8(q2), q4_to_s8(q3), hi),
                WmmaS8::pack(q4_to_s8(q0 >> 4), q4_to_s8(q1 >> 4), q4_to_s8(q2 >> 4), q4_to_s8(q3 >> 4), hi),
                dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 53) {
        // RP_Q4_IQ3XXS (136 B): 100% lossless zero-LUT repack of IQ3_XXS (iq3xxs_lut16 v_perm_b32!).
        const float d = lds_f16(blk + 132);
        const uint32_t sc8 = lds_u32_a4(blk + 128);
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * (0.5f + static_cast<float>((sc8 >> (4 * ib)) & 0x0Fu));
            const uint8_t* qb = blk + ib * 16;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const int2 v0 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + h_off + 0));
            const int2 v1 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + h_off + 4));
            accum_sub32<NT, false, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2(v0.x, v1.x), WmmaS8::pack2(v0.y, v1.y), dl, 0.0f);
#else
            const int2 v0 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 0));
            const int2 v1 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 4));
            const int2 v2 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 8));
            const int2 v3 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 12));
            accum_sub32<NT, false, XS32_R, I_LIM>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack(v0.x, v1.x, v2.x, v3.x, hi),
                WmmaS8::pack(v0.y, v1.y, v2.y, v3.y, hi), dl, 0.0f);
#endif
        }
    }
}

template <int QT, int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul, int I_LIM = 8, bool FusedSiLUQ8 = false>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_q256(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits,
    Q81Block* __restrict__ y_q8 = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int BN = NWAVES * 16;
    constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
    constexpr int W_WORDS = (BBYTES + 3) / 4;
    constexpr int W_STRIDE = W_WORDS | 1;  // ODD uint32 stride -> ZERO LDS bank conflicts!
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int n0 = static_cast<int>(blockIdx.x) * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = row < N;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int ch_start = SPLIT_K ? ((chunks * split_id) / n_splits) : 0;
    const int ch_end   = SPLIT_K ? ((chunks * (split_id + 1)) / n_splits) : chunks;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);

    // Precompute clamped row pointers ONCE outside K-loop (64-bit coalesced: 4 ptrs = 8 VGPRs!).
    const uint8_t* w_ptrs[4];
    const int r_sub = lane >> 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int g_row = min(n0 + p * 4 + r_sub, N - 1);
        w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
    }

    constexpr int XS32_R = Quant256Traits<QT>::kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = Quant256Traits<QT>::kNeedsXs16 ? 16 : 1;
    constexpr int LUT_N  = Quant256Traits<QT>::kLutWords;
    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ alignas(16) float s_dx[8][T_TILE];
    __shared__ alignas(16) float s_xs32[XS32_R][T_TILE];
    __shared__ alignas(16) float s_xs16[XS16_R][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];
    __shared__ alignas(8) uint32_t s_lut[LUT_N];

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int THREADS = NWAVES * 32;
    constexpr int XQ_ITERS = ((T_TILE * 8) + THREADS - 1) / THREADS;  // 1 for NT=1 NW=4/8, 2 for NT=1 NW=2!
    auto stage_xq = [&](int ch_idx) {
#pragma unroll
        for (int it = 0; it < XQ_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            if constexpr (THREADS > T_TILE * 8) {
                if (idx >= T_TILE * 8) continue;
            }
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const bool tk_ok = (tk < T_cur);
            if (!tk_ok) {
                s_dx[b][tk] = 0.0f;
                if constexpr (Quant256Traits<QT>::kNeedsXs32) s_xs32[b][tk] = 0.0f;
                if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                    s_xs16[2 * b + 0][tk] = 0.0f;
                    s_xs16[2 * b + 1][tk] = 0.0f;
                }
                continue;
            }
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = __low2float(ds);
            s_dx[b][tk] = dx;
            if constexpr (Quant256Traits<QT>::kNeedsXs32) {
                s_xs32[b][tk] = __high2float(ds);
            }
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
            dst2[0] = make_uint2(x0, x1);
            dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5);
            dst2[3] = make_uint2(x6, x7);
            if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
                s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
            }
        }
    };

    if (ch_start < ch_end) {
        stage_iq_lut<QT, THREADS>(s_lut, tid);
        {
            WaveWeightBuf<BBYTES> wbuf;
            prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch_start) * static_cast<size_t>(BBYTES), lane);
            stage_xq(ch_start);
            commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
            if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();

            for (int ch = ch_start; ch < ch_end; ++ch) {
                const bool has_next = (ch + 1 < ch_end);
                if (has_next) {
                    // Issue NEXT superblock's 16-row GDDR6 fetch into registers BEFORE WMMA compute!
                    prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
                }
                eval_sb256_lds<QT, NT, XS32_R, XS16_R, I_LIM>(reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                                       acc, s_xq, s_dx, s_xs32, s_xs16, s_lut, l16, hi);
                if (has_next) {
                    if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();
                    stage_xq(ch + 1);
                    commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                    if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();
                }
            }
        }
    }

    if constexpr (FusedSiLUQ8 && !SPLIT_K && NT == 1 && NWAVES == 4) {
        // Zero-extra-LDS fused SwiGLU + Q8_1 quantization epilogue: reuses dead s_xq[16][264] (4224 B >= 4096 B)!
        hip_dev::lds_barrier();
        float (*s_ep)[64] = reinterpret_cast<float (*)[64]>(&s_xq[0][0]);
#pragma unroll
        for (int i = 0; i < I_LIM; ++i) {
            const int out_t = t_base + wmma_d_row(i, hi);
            if (out_t < T) {
                float val = 0.0f;
                if (valid) {
                    const float g = y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row];
                    val = (g / (1.0f + expf(-g))) * acc[0][i];
                }
                s_ep[out_t - t_base][wave * 16 + l16] = val;
            }
        }
        hip_dev::lds_barrier();
        const int n_blk_base = (static_cast<int>(blockIdx.x) * 64) >> 5;
        const int nb_out = N >> 5;
        for (int idx = wave; idx < T_cur * 2; idx += 4) {
            const int tk = idx >> 1;
            const int grp = idx & 1;
            const int blk_n = n_blk_base + grp;
            if (blk_n < nb_out) {
                const float v = s_ep[tk][grp * 32 + lane];
                const float amax = hip_dev::wmax32(fabsf(v));
                const float sum  = hip_dev::wsum32(v);
                const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int8_t qv = 0;
                if (amax > 0.0f) {
                    const float qf = roundf(v * inv_d);
                    qv = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
                }
                Q81Block* dst = y_q8 + static_cast<size_t>(t_base + tk) * static_cast<size_t>(nb_out) + blk_n;
                dst->qs[lane] = qv;
                if (lane == 0) {
                    const float sum_c = fminf(fmaxf(sum, -65504.0f), 65504.0f);
                    dst->ds = __halves2half2(__float2half(d), __float2half(sum_c));
                }
            }
        }
    } else if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < I_LIM; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
#endif
}

// ============================================================================
// 1b. Warp-Partitioned 2x2 Wave Tile for T=17..32 (k_hip_wmma_q256_tp2):
//     4 waves (128 threads) = 2 N-tiles (BN=32) x 2 T-tiles (tokens 0..15 / 16..31).
//     Each wave pair shares s_w[n_grp][16] (1x GDDR6 weight read!), uses HALF the
//     wbuf VGPRs (4 rows/wave instead of 8!), and holds ONLY acc[1] (8 VGPRs) ->
//     ZERO RDNA4 register-occupancy cliff at W=24 / W=32!
// ============================================================================

template <int BBYTES>
struct HalfWaveWeightBuf {
    static constexpr int kFullPasses = BBYTES / 64;
    static constexpr int kRemBytes   = BBYTES - kFullPasses * 64;
    static constexpr int kRemWords   = (kRemBytes + 3) / 4;
    static constexpr int kTotalP     = kFullPasses + (kRemWords > 0 ? 1 : 0);
    uint32_t v[4][kTotalP];
};

template <int BBYTES>
__device__ __forceinline__ void prefetch_half_weights(
    HalfWaveWeightBuf<BBYTES>& buf,
    const uint8_t* const (&w_ptrs)[4],
    size_t blk_off, int lane) {
    constexpr int FULL_PASSES = HalfWaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_WORDS   = HalfWaveWeightBuf<BBYTES>::kRemWords;
    const int w_col = lane & 15;
#pragma unroll
    for (int fp = 0; fp < FULL_PASSES; ++fp) {
        const size_t off = blk_off + static_cast<size_t>(fp * 64 + w_col * 4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            buf.v[p][fp] = ld_g_u32_a2(w_ptrs[p] + off);
        }
    }
    if constexpr (REM_WORDS > 0) {
        const int tail_off = FULL_PASSES * 64 + w_col * 4;
        if (tail_off + 4 <= BBYTES) {
            const size_t off = blk_off + static_cast<size_t>(tail_off);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                buf.v[p][FULL_PASSES] = ld_g_u32_a2(w_ptrs[p] + off);
            }
        } else if (tail_off + 2 <= BBYTES) {
            const size_t off = blk_off + static_cast<size_t>(tail_off);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                buf.v[p][FULL_PASSES] = static_cast<uint32_t>(ld_g_u16(w_ptrs[p] + off));
            }
        }
    }
}

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void commit_half_weights(
    uint32_t (&s_w)[16][W_STRIDE],
    const HalfWaveWeightBuf<BBYTES>& buf, int lane, int t_grp) {
    constexpr int FULL_PASSES = HalfWaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_WORDS   = HalfWaveWeightBuf<BBYTES>::kRemWords;
    const int r_sub = (t_grp << 1) | (lane >> 4);
    const int w_col = lane & 15;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r_loc = p * 4 + r_sub;
#pragma unroll
        for (int fp = 0; fp < FULL_PASSES; ++fp) {
            s_w[r_loc][fp * 16 + w_col] = buf.v[p][fp];
        }
        if constexpr (REM_WORDS > 0) {
            if (w_col < REM_WORDS) {
                s_w[r_loc][FULL_PASSES * 16 + w_col] = buf.v[p][FULL_PASSES];
            }
        }
    }
}

template <int QT, bool SPLIT_K, bool FusedSiLUMul, bool FusedSiLUQ8 = false>
__global__ void __launch_bounds__(128) k_hip_wmma_q256_tp2(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits,
    Q81Block* __restrict__ y_q8 = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
    constexpr int W_WORDS = (BBYTES + 3) / 4;
    constexpr int W_STRIDE = W_WORDS | 1;
    const int T_cur = min(32, T - t_base);
    if (T_cur <= 0) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int n_grp = wave >> 1;  // 0 or 1 (16 rows each -> BN=32)
    const int t_grp = wave & 1;   // 0 (tokens 0..15) or 1 (tokens 16..31)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int n0 = static_cast<int>(blockIdx.x) * 32 + n_grp * 16;
    const int row = n0 + l16;
    const bool valid = row < N;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int ch_start = SPLIT_K ? ((chunks * split_id) / n_splits) : 0;
    const int ch_end   = SPLIT_K ? ((chunks * (split_id + 1)) / n_splits) : chunks;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);

    const uint8_t* w_ptrs[4];
    const int r_sub = (t_grp << 1) | hi;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int g_row = min(n0 + p * 4 + r_sub, N - 1);
        w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
    }

    constexpr int XS32_R = Quant256Traits<QT>::kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = Quant256Traits<QT>::kNeedsXs16 ? 16 : 1;
    constexpr int LUT_N  = Quant256Traits<QT>::kLutWords;
    __shared__ alignas(8) int8_t s_xq[2][16][kXqRowBytes];
    __shared__ alignas(16) float s_dx[2][8][16];
    __shared__ alignas(16) float s_xs32[2][XS32_R][16];
    __shared__ alignas(16) float s_xs16[2][XS16_R][16];
    __shared__ alignas(4) uint32_t s_w[2][16][W_STRIDE];
    __shared__ alignas(8) uint32_t s_lut[LUT_N];

    f32x8_t acc[1];
    acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto stage_xq = [&](int ch_idx) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 128 + tid;
            const int tk  = idx >> 3;
            const int tg  = tk >> 4;
            const int tl  = tk & 15;
            const int b   = idx & 7;
            if (tk >= T_cur) {
                s_dx[tg][b][tl] = 0.0f;
                if constexpr (Quant256Traits<QT>::kNeedsXs32) s_xs32[tg][b][tl] = 0.0f;
                if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                    s_xs16[tg][2 * b + 0][tl] = 0.0f;
                    s_xs16[tg][2 * b + 1][tl] = 0.0f;
                }
                continue;
            }
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = __low2float(ds);
            s_dx[tg][b][tl] = dx;
            if constexpr (Quant256Traits<QT>::kNeedsXs32) {
                s_xs32[tg][b][tl] = __high2float(ds);
            }
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tg][tl][b * 32]);
            dst2[0] = make_uint2(x0, x1);
            dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5);
            dst2[3] = make_uint2(x6, x7);
            if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                s_xs16[tg][2 * b + 0][tl] = dx * static_cast<float>(q0);
                s_xs16[tg][2 * b + 1][tl] = dx * static_cast<float>(q1);
            }
        }
    };

    if (ch_start < ch_end) {
        stage_iq_lut<QT, 128>(s_lut, tid);
        HalfWaveWeightBuf<BBYTES> wbuf;
        prefetch_half_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch_start) * static_cast<size_t>(BBYTES), lane);
        stage_xq(ch_start);
        commit_half_weights<BBYTES, W_STRIDE>(s_w[n_grp], wbuf, lane, t_grp);
        hip_dev::lds_barrier();

        for (int ch = ch_start; ch < ch_end; ++ch) {
            const bool has_next = (ch + 1 < ch_end);
            if (has_next) {
                prefetch_half_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
            }
            eval_sb256_lds<QT, 1, XS32_R, XS16_R, 8>(
                reinterpret_cast<const uint8_t*>(s_w[n_grp][l16]),
                acc, s_xq[t_grp], s_dx[t_grp], s_xs32[t_grp], s_xs16[t_grp], s_lut, l16, hi);
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq(ch + 1);
                commit_half_weights<BBYTES, W_STRIDE>(s_w[n_grp], wbuf, lane, t_grp);
                hip_dev::lds_barrier();
            }
        }
    }

    if constexpr (FusedSiLUQ8 && !SPLIT_K) {
        // Zero-extra-LDS fused SwiGLU + Q8_1 epilogue: BN=32 = 1 exact Q8_1 block/WG, reuses dead s_xq (8448 B >= 4096 B)!
        hip_dev::lds_barrier();
        float (*s_ep)[32] = reinterpret_cast<float (*)[32]>(&s_xq[0][0][0]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = t_base + t_grp * 16 + wmma_d_row(i, hi);
            if (out_t < T) {
                float val = 0.0f;
                if (valid) {
                    const float g = y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row];
                    val = (g / (1.0f + expf(-g))) * acc[0][i];
                }
                s_ep[out_t - t_base][n_grp * 16 + l16] = val;
            }
        }
        hip_dev::lds_barrier();
        const int blk_n = static_cast<int>(blockIdx.x);
        const int nb_out = N >> 5;
        if (blk_n < nb_out) {
            for (int tk = wave; tk < T_cur; tk += 4) {
                const float v = s_ep[tk][lane];
                const float amax = hip_dev::wmax32(fabsf(v));
                const float sum  = hip_dev::wsum32(v);
                const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int8_t qv = 0;
                if (amax > 0.0f) {
                    const float qf = roundf(v * inv_d);
                    qv = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
                }
                Q81Block* dst = y_q8 + static_cast<size_t>(t_base + tk) * static_cast<size_t>(nb_out) + blk_n;
                dst->qs[lane] = qv;
                if (lane == 0) {
                    const float sum_c = fminf(fmaxf(sum, -65504.0f), 65504.0f);
                    dst->ds = __halves2half2(__float2half(d), __float2half(sum_c));
                }
            }
        }
    } else if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = t_base + t_grp * 16 + wmma_d_row(i, hi);
            if (out_t < T) {
                const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                if constexpr (FusedSiLUMul && !SPLIT_K) {
                    const float g = dst_base[idx];
                    dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[0][i];
                } else {
                    dst_base[idx] = acc[0][i];
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits; (void)y_q8;
#endif
}

// ============================================================================
// 2. Zero-Bank-Conflict Zero-Barrier Wave32 INT8 WMMA for Q8_0 (8), NVFP4 (40), Q2_0 (42)
// ============================================================================

template <int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul, int I_LIM = 8>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_q8_0(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int BN = NWAVES * 16;
    constexpr int K_STEP = 4;        // 4 x 34 B = 136 B = 34 uint32s/row
    constexpr int W_BYTES = K_STEP * 34;
    constexpr int W_STRIDE = 35;     // ODD -> ZERO LDS bank conflicts!
    constexpr int XQ_ROW = K_STEP * 32 + 8;  // 136 B = 17 uint2 -> ZERO bank conflicts!
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int n0 = static_cast<int>(blockIdx.x) * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = row < N;

    const int nb32 = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int b_start = SPLIT_K ? ((nb32 * split_id) / n_splits) : 0;
    const int b_end   = SPLIT_K ? ((nb32 * (split_id + 1)) / n_splits) : nb32;
    const size_t rbytes = static_cast<size_t>(nb32) * 34u;
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);
    const uint8_t* w_ptrs[4];
    const int r_sub = lane >> 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_ptrs[p] = weights + static_cast<size_t>(min(n0 + p * 4 + r_sub, N - 1)) * rbytes;
    }

    __shared__ alignas(8) int8_t s_xq[T_TILE][XQ_ROW];
    __shared__ float s_dx[K_STEP][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int THREADS = NWAVES * 32;
    auto stage_xq_q8 = [&](int b0, int b_cnt) {
        for (int idx = tid; idx < T_TILE * K_STEP; idx += THREADS) {
            const int tk = idx / K_STEP;
            const int sb = idx - tk * K_STEP;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][sb * 32]);
            if (tk < T_cur && sb < b_cnt) {
                const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + b0 + sb];
                s_dx[sb][tk] = __low2float(__ldg(&blk.ds));
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
                dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
                dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
                dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
            } else {
                s_dx[sb][tk] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
    };
    auto stage_tail_q8 = [&](int b0, int b_cnt) {
        const int r_sub_l = lane >> 4, w_col = lane & 15;
        const int cur_bytes = b_cnt * 34;
        const int cur_words = (cur_bytes + 3) / 4;
#pragma unroll
        for (int rp = 0; rp < 16; rp += 2) {
            const int r_loc = rp + r_sub_l;
            const int g_row = n0 + r_loc;
            const uint8_t* src = weights + static_cast<size_t>(g_row < N ? g_row : 0) * rbytes + static_cast<size_t>(b0) * 34u;
            for (int u = w_col; u < cur_words; u += 16) {
                uint32_t v = 0u;
                if (g_row < N) {
                    if (u * 4 + 4 <= cur_bytes) v = ld_g_u32_a2(src + u * 4);
                    else if (u * 4 + 2 <= cur_bytes) v = static_cast<uint32_t>(ld_g_u16(src + u * 4));
                }
                s_w[wave][r_loc][u] = v;
            }
        }
    };
    if (b_start < b_end) {
        WaveWeightBuf<W_BYTES> wbuf;
        const int first_cnt = min(K_STEP, b_end - b_start);
        if (first_cnt == K_STEP) {
            prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(b_start) * 34u, lane);
            stage_xq_q8(b_start, first_cnt);
            commit_wave_weights<W_BYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        } else {
            stage_xq_q8(b_start, first_cnt);
            stage_tail_q8(b_start, first_cnt);
        }
        if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();

        for (int b0 = b_start; b0 < b_end; b0 += K_STEP) {
            const int b_cnt = min(K_STEP, b_end - b0);
            const int next_b0 = b0 + K_STEP;
            const bool has_next = (next_b0 < b_end);
            const int next_cnt = has_next ? min(K_STEP, b_end - next_b0) : 0;
            if (has_next && next_cnt == K_STEP) {
                prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(next_b0) * 34u, lane);
            }
            const uint8_t* w_base = reinterpret_cast<const uint8_t*>(s_w[wave][l16]);
#pragma nounroll
            for (int sb = 0; sb < b_cnt; ++sb) {
                const uint8_t* p = w_base + sb * 34;
                const float dw = lds_f16(p);
#if GLIMMER_HIP_IS_GFX12
                const int h_off = hi ? 8 : 0;
                s8_frag_t bw0, bw1;
                if ((sb & 1) == 0) {
                    const uint32_t a0 = lds_u32_a4(p + h_off + 0),  a1 = lds_u32_a4(p + h_off + 4),  a2 = lds_u32_a4(p + h_off + 8);
                    const uint32_t b0 = lds_u32_a4(p + 16 + h_off + 0), b1 = lds_u32_a4(p + 16 + h_off + 4), b2 = lds_u32_a4(p + 16 + h_off + 8);
                    bw0 = WmmaS8::pack2(static_cast<int>(__builtin_amdgcn_alignbyte(a1, a0, 2)),
                                        static_cast<int>(__builtin_amdgcn_alignbyte(a2, a1, 2)));
                    bw1 = WmmaS8::pack2(static_cast<int>(__builtin_amdgcn_alignbyte(b1, b0, 2)),
                                        static_cast<int>(__builtin_amdgcn_alignbyte(b2, b1, 2)));
                } else {
                    bw0 = WmmaS8::pack2(static_cast<int>(lds_u32_a4(p + 2 + h_off + 0)),
                                        static_cast<int>(lds_u32_a4(p + 2 + h_off + 4)));
                    bw1 = WmmaS8::pack2(static_cast<int>(lds_u32_a4(p + 18 + h_off + 0)),
                                        static_cast<int>(lds_u32_a4(p + 18 + h_off + 4)));
                }
#else
                const s8_frag_t bw0 = WmmaS8::pack(static_cast<int>(lds_u32_a2(p + 2)), static_cast<int>(lds_u32_a2(p + 6)),
                                                   static_cast<int>(lds_u32_a2(p + 10)), static_cast<int>(lds_u32_a2(p + 14)), hi);
                const s8_frag_t bw1 = WmmaS8::pack(static_cast<int>(lds_u32_a2(p + 18)), static_cast<int>(lds_u32_a2(p + 22)),
                                                   static_cast<int>(lds_u32_a2(p + 26)), static_cast<int>(lds_u32_a2(p + 30)), hi);
#endif
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int tok_row = nt * 16 + l16;
                    const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb * 32 + 0], hi);
                    const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb * 32 + 16], hi);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = WmmaS8::mma(ax0, bw0, dot);
                    dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
                    for (int i = 0; i < I_LIM; ++i) {
                        const int tm = nt * 16 + wmma_d_row(i, hi);
                        acc[nt][i] = fmaf(dw * s_dx[sb][tm], static_cast<float>(dot[i]), acc[nt][i]);
                    }
                }
            }
            if (has_next) {
                if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();
                stage_xq_q8(next_b0, next_cnt);
                if (next_cnt == K_STEP) commit_wave_weights<W_BYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                else stage_tail_q8(next_b0, next_cnt);
                if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();
            }
        }
    }

    if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < I_LIM; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
#endif
}

template <int QT, int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul, int I_LIM = 8, bool FusedSiLUQ8 = false>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_q64(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits,
    Q81Block* __restrict__ y_q8 = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int BN = NWAVES * 16;
    constexpr int BBYTES = (QT == 40) ? 36 : 18;
    constexpr int K_STEP = 4;  // 4 * 64 = 256 elems
    constexpr int W_BYTES = K_STEP * BBYTES;
    constexpr int W_STRIDE = ((W_BYTES + 3) / 4) | 1;  // ODD -> ZERO LDS bank conflicts!
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int n0 = static_cast<int>(blockIdx.x) * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = row < N;

    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int b64_start = SPLIT_K ? ((nb64 * split_id) / n_splits) : 0;
    const int b64_end   = SPLIT_K ? ((nb64 * (split_id + 1)) / n_splits) : nb64;
    const size_t rbytes = static_cast<size_t>(nb64) * static_cast<size_t>(BBYTES);
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);
    const uint8_t* w_ptrs[4];
    const int r_sub = lane >> 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_ptrs[p] = weights + static_cast<size_t>(min(n0 + p * 4 + r_sub, N - 1)) * rbytes;
    }

    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ float s_dx[K_STEP * 2][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int THREADS = NWAVES * 32;
    auto stage_xq_q64 = [&](int b64_0, int cnt32) {
        for (int idx = tid; idx < T_TILE * (K_STEP * 2); idx += THREADS) {
            const int tk = idx >> 3;
            const int sb = idx & 7;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][sb * 32]);
            if (tk < T_cur && sb < cnt32) {
                const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + b64_0 * 2 + sb];
                s_dx[sb][tk] = __low2float(__ldg(&blk.ds));
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
                dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
                dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
                dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
            } else {
                s_dx[sb][tk] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
    };
    auto stage_tail_q64 = [&](int b64_0, int cnt64) {
        const int r_sub_l = lane >> 4, w_col = lane & 15;
        const int cur_bytes = cnt64 * BBYTES;
        const int cur_words = (cur_bytes + 3) / 4;
#pragma unroll
        for (int rp = 0; rp < 16; rp += 2) {
            const int r_loc = rp + r_sub_l;
            const int g_row = n0 + r_loc;
            const uint8_t* src = weights + static_cast<size_t>(g_row < N ? g_row : 0) * rbytes + static_cast<size_t>(b64_0) * static_cast<size_t>(BBYTES);
            for (int u = w_col; u < cur_words; u += 16) {
                uint32_t v = 0u;
                if (g_row < N) {
                    if (u * 4 + 4 <= cur_bytes) v = ld_g_u32_a2(src + u * 4);
                    else if (u * 4 + 2 <= cur_bytes) v = static_cast<uint32_t>(ld_g_u16(src + u * 4));
                }
                s_w[wave][r_loc][u] = v;
            }
        }
    };
    if (b64_start < b64_end) {
        WaveWeightBuf<W_BYTES> wbuf;
        const int first_cnt = min(K_STEP, b64_end - b64_start);
        if (first_cnt == K_STEP) {
            prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(b64_start) * static_cast<size_t>(BBYTES), lane);
            stage_xq_q64(b64_start, first_cnt * 2);
            commit_wave_weights<W_BYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        } else {
            stage_xq_q64(b64_start, first_cnt * 2);
            stage_tail_q64(b64_start, first_cnt);
        }
        if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();

        for (int b64_0 = b64_start; b64_0 < b64_end; b64_0 += K_STEP) {
            const int cnt64 = min(K_STEP, b64_end - b64_0);
            const int next_b64 = b64_0 + K_STEP;
            const bool has_next = (next_b64 < b64_end);
            const int next_cnt = has_next ? min(K_STEP, b64_end - next_b64) : 0;
            if (has_next && next_cnt == K_STEP) {
                prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(next_b64) * static_cast<size_t>(BBYTES), lane);
            }
            const uint8_t* w_base = reinterpret_cast<const uint8_t*>(s_w[wave][l16]);
#pragma nounroll
            for (int s64 = 0; s64 < cnt64; ++s64) {
                const uint8_t* p = w_base + s64 * BBYTES;
                if constexpr (QT == 40) {
                    const uint32_t sc4 = lds_u32_a4(p);
#pragma nounroll
                    for (int s = 0; s < 4; ++s) {
                        const float dw = nvfp4_ue4m3_half_dev(static_cast<uint8_t>((sc4 >> (8 * s)) & 0xFFu));
                        const int2 v0 = hip_dev::fp4_lut16(lds_u32_a4(p + 4 + s * 8 + 0));
                        const int2 v1 = hip_dev::fp4_lut16(lds_u32_a4(p + 4 + s * 8 + 4));
                        const s8_frag_t bw = WmmaS8::pack(v0.x, v1.x, v0.y, v1.y, hi);
                        const int sb32 = s64 * 2 + (s >> 1);
                        const int k_off = s64 * 64 + s * 16;
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            const int tok_row = nt * 16 + l16;
                            const s8_frag_t ax = WmmaS8::load_lds(&s_xq[tok_row][k_off], hi);
                            i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                            dot = WmmaS8::mma(ax, bw, dot);
#pragma unroll
                            for (int i = 0; i < I_LIM; ++i) {
                                const int tm = nt * 16 + wmma_d_row(i, hi);
                                acc[nt][i] = fmaf(dw * s_dx[sb32][tm], static_cast<float>(dot[i]), acc[nt][i]);
                            }
                        }
                    }
                } else {
                    // Q2_0 (18 B): 100% 2-byte aligned ds_load_u16 on gfx12 (ZERO misaligned lds_u32_a2 / ds_load_u8!)
                    const float dw = lds_f16(p);
#pragma nounroll
                    for (int h = 0; h < 2; ++h) {
#if GLIMMER_HIP_IS_GFX12
                        const uint16_t ha = lds_u16(p + 2 + h * 8 + (hi ? 2 : 0));
                        const uint16_t hb = lds_u16(p + 2 + h * 8 + (hi ? 6 : 4));
                        const s8_frag_t bw0 = WmmaS8::pack2(unpack_q2_0_4(static_cast<uint8_t>(ha & 0xFFu)),
                                                            unpack_q2_0_4(static_cast<uint8_t>(ha >> 8)));
                        const s8_frag_t bw1 = WmmaS8::pack2(unpack_q2_0_4(static_cast<uint8_t>(hb & 0xFFu)),
                                                            unpack_q2_0_4(static_cast<uint8_t>(hb >> 8)));
#else
                        const uint32_t qa = lds_u32_a2(p + 2 + h * 8 + 0);
                        const uint32_t qb = lds_u32_a2(p + 2 + h * 8 + 4);
                        const s8_frag_t bw0 = WmmaS8::pack(
                            unpack_q2_0_4(static_cast<uint8_t>(qa & 0xFFu)),
                            unpack_q2_0_4(static_cast<uint8_t>((qa >> 8) & 0xFFu)),
                            unpack_q2_0_4(static_cast<uint8_t>((qa >> 16) & 0xFFu)),
                            unpack_q2_0_4(static_cast<uint8_t>(qa >> 24)), hi);
                        const s8_frag_t bw1 = WmmaS8::pack(
                            unpack_q2_0_4(static_cast<uint8_t>(qb & 0xFFu)),
                            unpack_q2_0_4(static_cast<uint8_t>((qb >> 8) & 0xFFu)),
                            unpack_q2_0_4(static_cast<uint8_t>((qb >> 16) & 0xFFu)),
                            unpack_q2_0_4(static_cast<uint8_t>(qb >> 24)), hi);
#endif
                        const int sb32 = s64 * 2 + h;
                        const int k_off = sb32 * 32;
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            const int tok_row = nt * 16 + l16;
                            const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][k_off + 0], hi);
                            const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][k_off + 16], hi);
                            i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                            dot = WmmaS8::mma(ax0, bw0, dot);
                            dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
                            for (int i = 0; i < I_LIM; ++i) {
                                const int tm = nt * 16 + wmma_d_row(i, hi);
                                acc[nt][i] = fmaf(dw * s_dx[sb32][tm], static_cast<float>(dot[i]), acc[nt][i]);
                            }
                        }
                    }
                }
            }
            if (has_next) {
                if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();
                stage_xq_q64(next_b64, next_cnt * 2);
                if (next_cnt == K_STEP) commit_wave_weights<W_BYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                else stage_tail_q64(next_b64, next_cnt);
                if constexpr (NWAVES > 1) hip_dev::lds_barrier(); else __builtin_amdgcn_wave_barrier();
            }
        }
    }

    if constexpr (FusedSiLUQ8 && !SPLIT_K && NT == 1 && NWAVES == 4) {
        // Zero-extra-LDS fused SwiGLU + Q8_1 quantization epilogue: reuses dead s_xq[16][264] (4224 B >= 4096 B)!
        hip_dev::lds_barrier();
        float (*s_ep)[64] = reinterpret_cast<float (*)[64]>(&s_xq[0][0]);
#pragma unroll
        for (int i = 0; i < I_LIM; ++i) {
            const int out_t = t_base + wmma_d_row(i, hi);
            if (out_t < T) {
                float val = 0.0f;
                if (valid) {
                    const float g = y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row];
                    val = (g / (1.0f + expf(-g))) * acc[0][i];
                }
                s_ep[out_t - t_base][wave * 16 + l16] = val;
            }
        }
        hip_dev::lds_barrier();
        const int n_blk_base = (static_cast<int>(blockIdx.x) * 64) >> 5;
        const int nb_out = N >> 5;
        for (int idx = wave; idx < T_cur * 2; idx += 4) {
            const int tk = idx >> 1;
            const int grp = idx & 1;
            const int blk_n = n_blk_base + grp;
            if (blk_n < nb_out) {
                const float v = s_ep[tk][grp * 32 + lane];
                const float amax = hip_dev::wmax32(fabsf(v));
                const float sum  = hip_dev::wsum32(v);
                const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int8_t qv = 0;
                if (amax > 0.0f) {
                    const float qf = roundf(v * inv_d);
                    qv = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
                }
                Q81Block* dst = y_q8 + static_cast<size_t>(t_base + tk) * static_cast<size_t>(nb_out) + blk_n;
                dst->qs[lane] = qv;
                if (lane == 0) {
                    const float sum_c = fminf(fmaxf(sum, -65504.0f), 65504.0f);
                    dst->ds = __halves2half2(__float2half(d), __float2half(sum_c));
                }
            }
        }
    } else if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < I_LIM; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
#endif
}

// ============================================================================
// 2b. V11-B & V11-C: Single-Stream HIP-Graph-Native Fused Kernels
//     - k_hip_wmma_qkvg_pair<QT_A, QT_B, NWAVES>: Target wq + wgate + wkv (Q8_0) in 1 grid launch
//     - k_hip_wmma_qkv_q4k<NWAVES>:               Draft dl.wq + dl.wk + dl.wv (Q4_K) in 1 grid launch
//     - k_hip_wmma_ffn_gu_q4k_swiglu_q8:          Draft dl.wffn_gate + dl.wffn_up + SwiGLU + Q8_1
// ============================================================================

template <int QT, int NWAVES>
struct Q256Smem {
    static constexpr int BBYTES   = Quant256Traits<QT>::kBlockBytes;
    static constexpr int W_STRIDE = ((BBYTES + 3) / 4) | 1;
    static constexpr int XS32_R   = Quant256Traits<QT>::kNeedsXs32 ? 8 : 1;
    static constexpr int XS16_R   = Quant256Traits<QT>::kNeedsXs16 ? 16 : 1;
    static constexpr int LUT_N    = Quant256Traits<QT>::kLutWords;
    alignas(8)  int8_t   s_xq[16][kXqRowBytes];
    alignas(16) float    s_dx[8][16];
    alignas(16) float    s_xs32[XS32_R][16];
    alignas(16) float    s_xs16[XS16_R][16];
    alignas(4)  uint32_t s_w[NWAVES][16][W_STRIDE];
    alignas(8)  uint32_t s_lut[LUT_N];
};

template <int NWAVES>
struct Q80Smem {
    static constexpr int K_STEP   = 4;
    static constexpr int W_STRIDE = 35;
    static constexpr int XQ_ROW   = K_STEP * 32 + 8;
    alignas(8)  int8_t   s_xq[16][XQ_ROW];
    alignas(16) float    s_dx[K_STEP][16];
    alignas(4)  uint32_t s_w[NWAVES][16][W_STRIDE];
};

template <int QT, int NWAVES>
__device__ __forceinline__ void run_q256_branch(
    Q256Smem<QT, NWAVES>& sm,
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int bx) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BN       = NWAVES * 16;
    constexpr int BBYTES   = Quant256Traits<QT>::kBlockBytes;
    constexpr int W_STRIDE = Q256Smem<QT, NWAVES>::W_STRIDE;
    constexpr int XS32_R   = Q256Smem<QT, NWAVES>::XS32_R;
    constexpr int XS16_R   = Q256Smem<QT, NWAVES>::XS16_R;
    constexpr int THREADS  = NWAVES * 32;
    constexpr int XQ_ITERS = (16 * 8) / THREADS;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = bx * BN + wave * 16;
    const int row  = n0 + l16;
    const bool valid = row < N;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);

    const uint8_t* w_ptrs[4];
    const int r_sub = lane >> 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_ptrs[p] = weights + static_cast<size_t>(min(n0 + p * 4 + r_sub, N - 1)) * rbytes;
    }

    f32x8_t acc[1];
    acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto stage_xq = [&](int ch_idx) {
#pragma unroll
        for (int it = 0; it < XQ_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            const int tk  = idx >> 3;
            const int b   = idx & 7;
            if (tk >= T) {
                sm.s_dx[b][tk] = 0.0f;
                if constexpr (Quant256Traits<QT>::kNeedsXs32) sm.s_xs32[b][tk] = 0.0f;
                if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                    sm.s_xs16[2 * b + 0][tk] = 0.0f;
                    sm.s_xs16[2 * b + 1][tk] = 0.0f;
                }
                continue;
            }
            const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = __low2float(ds);
            sm.s_dx[b][tk] = dx;
            if constexpr (Quant256Traits<QT>::kNeedsXs32) sm.s_xs32[b][tk] = __high2float(ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&sm.s_xq[tk][b * 32]);
            dst2[0] = make_uint2(x0, x1);
            dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5);
            dst2[3] = make_uint2(x6, x7);
            if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                sm.s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
                sm.s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
            }
        }
    };

    if (chunks > 0) {
        stage_iq_lut<QT, THREADS>(sm.s_lut, tid);
        WaveWeightBuf<BBYTES> wbuf;
        prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, 0, lane);
        stage_xq(0);
        commit_wave_weights<BBYTES, W_STRIDE>(sm.s_w[wave], wbuf, lane);
        hip_dev::lds_barrier();

        for (int ch = 0; ch < chunks; ++ch) {
            const bool has_next = (ch + 1 < chunks);
            if (has_next) {
                prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
            }
            eval_sb256_lds<QT, 1, XS32_R, XS16_R, 8>(
                reinterpret_cast<const uint8_t*>(sm.s_w[wave][l16]),
                acc, sm.s_xq, sm.s_dx, sm.s_xs32, sm.s_xs16, sm.s_lut, l16, hi);
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq(ch + 1);
                commit_wave_weights<BBYTES, W_STRIDE>(sm.s_w[wave], wbuf, lane);
                hip_dev::lds_barrier();
            }
        }
    }

    if (valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = wmma_d_row(i, hi);
            if (out_t < T) {
                y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
            }
        }
    }
#endif
}

template <int NWAVES>
__device__ __forceinline__ void run_q8_0_branch(
    Q80Smem<NWAVES>& sm,
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int bx) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BN       = NWAVES * 16;
    constexpr int K_STEP   = 4;
    constexpr int W_BYTES  = K_STEP * 34;
    constexpr int W_STRIDE = 35;
    constexpr int THREADS  = NWAVES * 32;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = bx * BN + wave * 16;
    const int row  = n0 + l16;
    const bool valid = row < N;

    const int nb32 = K >> 5;
    const size_t rbytes = static_cast<size_t>(nb32) * 34u;
    const uint8_t* w_ptrs[4];
    const int r_sub = lane >> 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_ptrs[p] = weights + static_cast<size_t>(min(n0 + p * 4 + r_sub, N - 1)) * rbytes;
    }

    f32x8_t acc[1];
    acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto stage_xq_q8 = [&](int b0) {
        for (int idx = tid; idx < 16 * K_STEP; idx += THREADS) {
            const int tk = idx >> 2;
            const int sb = idx & 3;
            uint2* dst2 = reinterpret_cast<uint2*>(&sm.s_xq[tk][sb * 32]);
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + b0 + sb];
                sm.s_dx[sb][tk] = __low2float(__ldg(&blk.ds));
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
                dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
                dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
                dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
            } else {
                sm.s_dx[sb][tk] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
    };

    if (nb32 > 0) {
        WaveWeightBuf<W_BYTES> wbuf;
        prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, 0, lane);
        stage_xq_q8(0);
        commit_wave_weights<W_BYTES, W_STRIDE>(sm.s_w[wave], wbuf, lane);
        hip_dev::lds_barrier();

        for (int b0 = 0; b0 < nb32; b0 += K_STEP) {
            const bool has_next = (b0 + K_STEP < nb32);
            if (has_next) {
                prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(b0 + K_STEP) * 34u, lane);
            }
            const uint8_t* w_base = reinterpret_cast<const uint8_t*>(sm.s_w[wave][l16]);
#pragma nounroll
            for (int sb = 0; sb < K_STEP; ++sb) {
                const uint8_t* p = w_base + sb * 34;
                const float dw = lds_f16(p);
#if GLIMMER_HIP_IS_GFX12
                const int h_off = hi ? 8 : 0;
                s8_frag_t bw0, bw1;
                if ((sb & 1) == 0) {
                    const uint32_t a0 = lds_u32_a4(p + h_off + 0),  a1 = lds_u32_a4(p + h_off + 4),  a2 = lds_u32_a4(p + h_off + 8);
                    const uint32_t b0w = lds_u32_a4(p + 16 + h_off + 0), b1w = lds_u32_a4(p + 16 + h_off + 4), b2w = lds_u32_a4(p + 16 + h_off + 8);
                    bw0 = WmmaS8::pack2(static_cast<int>(__builtin_amdgcn_alignbyte(a1, a0, 2)),
                                        static_cast<int>(__builtin_amdgcn_alignbyte(a2, a1, 2)));
                    bw1 = WmmaS8::pack2(static_cast<int>(__builtin_amdgcn_alignbyte(b1w, b0w, 2)),
                                        static_cast<int>(__builtin_amdgcn_alignbyte(b2w, b1w, 2)));
                } else {
                    bw0 = WmmaS8::pack2(static_cast<int>(lds_u32_a4(p + 2 + h_off + 0)),
                                        static_cast<int>(lds_u32_a4(p + 2 + h_off + 4)));
                    bw1 = WmmaS8::pack2(static_cast<int>(lds_u32_a4(p + 18 + h_off + 0)),
                                        static_cast<int>(lds_u32_a4(p + 18 + h_off + 4)));
                }
#else
                const s8_frag_t bw0 = WmmaS8::pack(static_cast<int>(lds_u32_a2(p + 2)), static_cast<int>(lds_u32_a2(p + 6)),
                                                   static_cast<int>(lds_u32_a2(p + 10)), static_cast<int>(lds_u32_a2(p + 14)), hi);
                const s8_frag_t bw1 = WmmaS8::pack(static_cast<int>(lds_u32_a2(p + 18)), static_cast<int>(lds_u32_a2(p + 22)),
                                                   static_cast<int>(lds_u32_a2(p + 26)), static_cast<int>(lds_u32_a2(p + 30)), hi);
#endif
                const s8_frag_t ax0 = WmmaS8::load_lds(&sm.s_xq[l16][sb * 32 + 0], hi);
                const s8_frag_t ax1 = WmmaS8::load_lds(&sm.s_xq[l16][sb * 32 + 16], hi);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = WmmaS8::mma(ax0, bw0, dot);
                dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tm = wmma_d_row(i, hi);
                    acc[0][i] = fmaf(dw * sm.s_dx[sb][tm], static_cast<float>(dot[i]), acc[0][i]);
                }
            }
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq_q8(b0 + K_STEP);
                commit_wave_weights<W_BYTES, W_STRIDE>(sm.s_w[wave], wbuf, lane);
                hip_dev::lds_barrier();
            }
        }
    }

    if (valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = wmma_d_row(i, hi);
            if (out_t < T) {
                y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
            }
        }
    }
#endif
}

template <int NWAVES>
struct Q20Smem {
    static constexpr int K_STEP   = 4;
    static constexpr int BBYTES   = 18;
    static constexpr int W_BYTES  = K_STEP * BBYTES;
    static constexpr int W_STRIDE = ((W_BYTES + 3) / 4) | 1;
    alignas(8)  int8_t   s_xq[16][kXqRowBytes];
    alignas(16) float    s_dx[K_STEP * 2][16];
    alignas(4)  uint32_t s_w[NWAVES][16][W_STRIDE];
};

template <int NWAVES>
__device__ __forceinline__ void run_q2_0_branch(
    Q20Smem<NWAVES>& sm,
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int bx) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BN       = NWAVES * 16;
    constexpr int K_STEP   = 4;
    constexpr int BBYTES   = 18;
    constexpr int W_BYTES  = K_STEP * BBYTES;
    constexpr int W_STRIDE = Q20Smem<NWAVES>::W_STRIDE;
    constexpr int THREADS  = NWAVES * 32;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = bx * BN + wave * 16;
    const int row  = n0 + l16;
    const bool valid = row < N;

    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const size_t rbytes = static_cast<size_t>(nb64) * static_cast<size_t>(BBYTES);
    const uint8_t* w_ptrs[4];
    const int r_sub = lane >> 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_ptrs[p] = weights + static_cast<size_t>(min(n0 + p * 4 + r_sub, N - 1)) * rbytes;
    }

    f32x8_t acc[1];
    acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto stage_xq_q64 = [&](int b64_0) {
        for (int idx = tid; idx < 16 * 8; idx += THREADS) {
            const int tk = idx >> 3;
            const int sb = idx & 7;
            uint2* dst2 = reinterpret_cast<uint2*>(&sm.s_xq[tk][sb * 32]);
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + b64_0 * 2 + sb];
                sm.s_dx[sb][tk] = __low2float(__ldg(&blk.ds));
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
                dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
                dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
                dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
            } else {
                sm.s_dx[sb][tk] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
    };

    if (nb64 > 0) {
        WaveWeightBuf<W_BYTES> wbuf;
        prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, 0, lane);
        stage_xq_q64(0);
        commit_wave_weights<W_BYTES, W_STRIDE>(sm.s_w[wave], wbuf, lane);
        hip_dev::lds_barrier();

        for (int b64_0 = 0; b64_0 < nb64; b64_0 += K_STEP) {
            const bool has_next = (b64_0 + K_STEP < nb64);
            if (has_next) {
                prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(b64_0 + K_STEP) * static_cast<size_t>(BBYTES), lane);
            }
            const uint8_t* w_base = reinterpret_cast<const uint8_t*>(sm.s_w[wave][l16]);
#pragma nounroll
            for (int s64 = 0; s64 < K_STEP; ++s64) {
                const uint8_t* p = w_base + s64 * BBYTES;
                const float dw = lds_f16(p);
#pragma nounroll
                for (int h = 0; h < 2; ++h) {
#if GLIMMER_HIP_IS_GFX12
                    const uint16_t ha = lds_u16(p + 2 + h * 8 + (hi ? 2 : 0));
                    const uint16_t hb = lds_u16(p + 2 + h * 8 + (hi ? 6 : 4));
                    const s8_frag_t bw0 = WmmaS8::pack2(unpack_q2_0_4(static_cast<uint8_t>(ha & 0xFFu)),
                                                        unpack_q2_0_4(static_cast<uint8_t>(ha >> 8)));
                    const s8_frag_t bw1 = WmmaS8::pack2(unpack_q2_0_4(static_cast<uint8_t>(hb & 0xFFu)),
                                                        unpack_q2_0_4(static_cast<uint8_t>(hb >> 8)));
#else
                    const uint32_t qa = lds_u32_a2(p + 2 + h * 8 + 0);
                    const uint32_t qb = lds_u32_a2(p + 2 + h * 8 + 4);
                    const s8_frag_t bw0 = WmmaS8::pack(
                        unpack_q2_0_4(static_cast<uint8_t>(qa & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>((qa >> 8) & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>((qa >> 16) & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>(qa >> 24)), hi);
                    const s8_frag_t bw1 = WmmaS8::pack(
                        unpack_q2_0_4(static_cast<uint8_t>(qb & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>((qb >> 8) & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>((qb >> 16) & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>(qb >> 24)), hi);
#endif
                    const int sb32 = s64 * 2 + h;
                    const int k_off = sb32 * 32;
                    const s8_frag_t ax0 = WmmaS8::load_lds(&sm.s_xq[l16][k_off + 0], hi);
                    const s8_frag_t ax1 = WmmaS8::load_lds(&sm.s_xq[l16][k_off + 16], hi);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = WmmaS8::mma(ax0, bw0, dot);
                    dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int tm = wmma_d_row(i, hi);
                        acc[0][i] = fmaf(dw * sm.s_dx[sb32][tm], static_cast<float>(dot[i]), acc[0][i]);
                    }
                }
            }
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq_q64(b64_0 + K_STEP);
                commit_wave_weights<W_BYTES, W_STRIDE>(sm.s_w[wave], wbuf, lane);
                hip_dev::lds_barrier();
            }
        }
    }

    if (valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = wmma_d_row(i, hi);
            if (out_t < T) {
                y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
            }
        }
    }
#endif
}

template <int QT_A, int NWAVES>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_qkvg_q20(
    const uint8_t* __restrict__ Wa, float* __restrict__ Ya, int Na,
    const uint8_t* __restrict__ W42, float* __restrict__ Y42, int N42,
    const uint8_t* __restrict__ Wkv, float* __restrict__ Ykv, int Nkv,
    const Q81Block* __restrict__ xq, int K, int T) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BN = NWAVES * 16;
    __shared__ union {
        Q256Smem<QT_A, NWAVES> a;
        Q20Smem<NWAVES> b;
        Q80Smem<NWAVES> kv;
    } sm;
    const int bx    = static_cast<int>(blockIdx.x);
    const int nb_kv = (Nkv + BN - 1) / BN;
    const int nb_a  = (Na  + BN - 1) / BN;
    // V17-1: Schedule fast Q8_0 W_kv FIRST (bx < nb_kv) so those 8 CUs finish early and absorb Wave-3 tail!
    if (bx < nb_kv) {
        run_q8_0_branch<NWAVES>(sm.kv, Wkv, xq, Ykv, K, Nkv, T, bx);
        return;
    }
    const int bx2 = bx - nb_kv;
    if (bx2 < nb_a) {
        run_q256_branch<QT_A, NWAVES>(sm.a, Wa, xq, Ya, K, Na, T, bx2);
        return;
    }
    run_q2_0_branch<NWAVES>(sm.b, W42, xq, Y42, K, N42, T, bx2 - nb_a);
#else
    (void)Wa; (void)Ya; (void)Na; (void)W42; (void)Y42; (void)N42;
    (void)Wkv; (void)Ykv; (void)Nkv; (void)xq; (void)K; (void)T;
#endif
}

template <int QT_A, int QT_B, int NWAVES>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_qkvg_pair(
    const uint8_t* __restrict__ Wa, float* __restrict__ Ya, int Na,
    const uint8_t* __restrict__ Wb, float* __restrict__ Yb, int Nb,
    const uint8_t* __restrict__ Wkv, float* __restrict__ Ykv, int Nkv,
    const Q81Block* __restrict__ xq, int K, int T) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BN = NWAVES * 16;
    __shared__ union {
        Q256Smem<QT_A, NWAVES> a;
        Q256Smem<QT_B, NWAVES> b;
        Q80Smem<NWAVES> kv;
    } sm;
    const int bx    = static_cast<int>(blockIdx.x);
    const int nb_kv = (Nkv + BN - 1) / BN;
    const int nb_a  = (Na  + BN - 1) / BN;
    // V17-1: Schedule fast Q8_0 W_kv FIRST (bx < nb_kv) so those 8 CUs finish early and absorb Wave-3 tail!
    if (bx < nb_kv) {
        run_q8_0_branch<NWAVES>(sm.kv, Wkv, xq, Ykv, K, Nkv, T, bx);
        return;
    }
    const int bx2 = bx - nb_kv;
    if constexpr (QT_A == QT_B) {
        const bool is_a = (bx2 < nb_a);
        run_q256_branch<QT_A, NWAVES>(sm.a, is_a ? Wa : Wb, xq, is_a ? Ya : Yb,
                                      K, is_a ? Na : Nb, T, is_a ? bx2 : (bx2 - nb_a));
        return;
    } else {
        if (bx2 < nb_a) {
            run_q256_branch<QT_A, NWAVES>(sm.a, Wa, xq, Ya, K, Na, T, bx2);
            return;
        }
        run_q256_branch<QT_B, NWAVES>(sm.b, Wb, xq, Yb, K, Nb, T, bx2 - nb_a);
        return;
    }
#else
    (void)Wa; (void)Ya; (void)Na; (void)Wb; (void)Yb; (void)Nb;
    (void)Wkv; (void)Ykv; (void)Nkv; (void)xq; (void)K; (void)T;
#endif
}

// V11-C1: Single-stream fused QKV for Q4_K (all 5 DFlash-2 draft layers: 4096 + 1024 + 1024 = 6144 rows!).
// Direct-stage Q4_K keeps VGPRs <= 96 (16 waves/SIMD)!
template <int NWAVES>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_qkv_q4k(
    const uint8_t* __restrict__ Wq, float* __restrict__ Yq, int Nq,
    const uint8_t* __restrict__ Wk, float* __restrict__ Yk, int Nk,
    const uint8_t* __restrict__ Wv, float* __restrict__ Yv, int Nv,
    const Q81Block* __restrict__ xq, int K, int T) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BN       = NWAVES * 16;
    constexpr int BBYTES   = 144;
    constexpr int W_STRIDE = 37;
    constexpr int THREADS  = NWAVES * 32;
    constexpr int XQ_ITERS = (16 * 8) / THREADS;

    const int bx   = static_cast<int>(blockIdx.x);
    const int nb_q = (Nq + BN - 1) / BN;
    const int nb_k = (Nk + BN - 1) / BN;
    const uint8_t* weights;
    float* y;
    int N, bx_loc;
    if (bx < nb_q) {
        weights = Wq; y = Yq; N = Nq; bx_loc = bx;
    } else if (bx < nb_q + nb_k) {
        weights = Wk; y = Yk; N = Nk; bx_loc = bx - nb_q;
    } else {
        weights = Wv; y = Yv; N = Nv; bx_loc = bx - nb_q - nb_k;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = bx_loc * BN + wave * 16;
    const int row  = n0 + l16;
    const bool valid = row < N;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);

    const uint8_t* w_ptrs[4];
    const int r_sub = lane >> 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_ptrs[p] = weights + static_cast<size_t>(min(n0 + p * 4 + r_sub, N - 1)) * rbytes;
    }

    __shared__ alignas(8)  int8_t   s_xq[16][kXqRowBytes];
    __shared__ alignas(16) float    s_dx[8][16];
    __shared__ alignas(16) float    s_xs32[8][16];
    __shared__ alignas(16) float    s_xs16[1][16];
    __shared__ alignas(4)  uint32_t s_w[NWAVES][16][W_STRIDE];
    __shared__ alignas(8)  uint32_t s_lut[1];

    f32x8_t acc[1];
    acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto stage_xq_qkv = [&](int ch_idx) {
#pragma unroll
        for (int it = 0; it < XQ_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            const int tk  = idx >> 3;
            const int b   = idx & 7;
            if (tk >= T) {
                s_dx[b][tk] = 0.0f;
                s_xs32[b][tk] = 0.0f;
                continue;
            }
            const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            s_dx[b][tk]   = __low2float(ds);
            s_xs32[b][tk] = __high2float(ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
            dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
            dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
            dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
            dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
        }
    };

    if (chunks > 0) {
        WaveWeightBuf<BBYTES> wbuf;
        prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, 0, lane);
        stage_xq_qkv(0);
        commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        hip_dev::lds_barrier();

        for (int ch = 0; ch < chunks; ++ch) {
            const bool has_next = (ch + 1 < chunks);
            if (has_next) {
                prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
            }
            eval_sb256_lds<12, 1, 8, 1, 8>(
                reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                acc, s_xq, s_dx, s_xs32, s_xs16, s_lut, l16, hi);
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq_qkv(ch + 1);
                commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                hip_dev::lds_barrier();
            }
        }
    }

    if (valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = wmma_d_row(i, hi);
            if (out_t < T) {
                y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
            }
        }
    }
#else
    (void)Wq; (void)Yq; (void)Nq; (void)Wk; (void)Yk; (void)Nk;
    (void)Wv; (void)Yv; (void)Nv; (void)xq; (void)K; (void)T;
#endif
}

// V11-C2: Single-stream fused Q4_K FFN gate + up + SwiGLU + Q8_1 (ALL 5 DFlash-2 draft layers!).
// Stages s_xq ONCE per superblock, reuses wave-private s_w[wave] with ZERO extra cross-wave barrier,
// eliminates 100% of w.ffn_g DRAM write+read, and quantizes directly to Q8_1!
__global__ void __launch_bounds__(128) k_hip_wmma_ffn_gu_q4k_swiglu_q8(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const Q81Block* __restrict__ xq,
    Q81Block* __restrict__ y_q8,
    int K, int N, int T) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BBYTES   = 144;
    constexpr int W_STRIDE = 37;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = static_cast<int>(blockIdx.x) * 64 + wave * 16;
    const int row  = n0 + l16;
    const bool valid = row < N;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);

    __shared__ alignas(8)  int8_t   s_xq[16][kXqRowBytes];
    __shared__ alignas(16) float    s_dx[8][16];
    __shared__ alignas(16) float    s_xs32[8][16];
    __shared__ alignas(16) float    s_xs16[1][16];
    __shared__ alignas(4)  uint32_t s_w[4][16][W_STRIDE];
    __shared__ alignas(8)  uint32_t s_lut[1];

    f32x8_t acc_g[1];
    f32x8_t acc_u[1];
    acc_g[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    acc_u[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto stage_xq_df = [&](int ch_idx) {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        if (tk < T) {
            const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            s_dx[b][tk]   = __low2float(ds);
            s_xs32[b][tk] = __high2float(ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
            dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
            dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
            dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
            dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
        } else {
            s_dx[b][tk]   = 0.0f;
            s_xs32[b][tk] = 0.0f;
        }
    };

    if (chunks > 0) {
        WaveWeightBuf<BBYTES> wbuf;
        prefetch_wave_weights_base<BBYTES>(wbuf, W_gate, n0, N, rbytes, 0, lane);
        stage_xq_df(0);
        commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        hip_dev::lds_barrier();

        for (int ch = 0; ch < chunks; ++ch) {
            const bool has_next = (ch + 1 < chunks);
            prefetch_wave_weights_base<BBYTES>(wbuf, W_up, n0, N, rbytes, static_cast<size_t>(ch) * static_cast<size_t>(BBYTES), lane);
            eval_sb256_lds<12, 1, 8, 1, 8>(
                reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                acc_g, s_xq, s_dx, s_xs32, s_xs16, s_lut, l16, hi);
            __builtin_amdgcn_wave_barrier();
            commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
            __builtin_amdgcn_wave_barrier();
            if (has_next) {
                prefetch_wave_weights_base<BBYTES>(wbuf, W_gate, n0, N, rbytes, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
            }
            eval_sb256_lds<12, 1, 8, 1, 8>(
                reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                acc_u, s_xq, s_dx, s_xs32, s_xs16, s_lut, l16, hi);
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq_df(ch + 1);
                commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                hip_dev::lds_barrier();
            }
        }
    }

    // Zero-extra-LDS fused SwiGLU + Q8_1 epilogue reusing s_xq[16][264] (4224 B >= 4096 B).
    hip_dev::lds_barrier();
    float (*s_ep)[64] = reinterpret_cast<float (*)[64]>(&s_xq[0][0]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int out_t = wmma_d_row(i, hi);
        if (out_t < T) {
            float val = 0.0f;
            if (valid) {
                const float g = acc_g[0][i];
                val = (g / (1.0f + expf(-g))) * acc_u[0][i];
            }
            s_ep[out_t][wave * 16 + l16] = val;
        }
    }
    hip_dev::lds_barrier();
    const int n_blk_base = (static_cast<int>(blockIdx.x) * 64) >> 5;
    const int nb_out = N >> 5;
    for (int idx = wave; idx < T * 2; idx += 4) {
        const int tk  = idx >> 1;
        const int grp = idx & 1;
        const int blk_n = n_blk_base + grp;
        if (blk_n < nb_out) {
            const float v = s_ep[tk][grp * 32 + lane];
            const float amax = hip_dev::wmax32(fabsf(v));
            const float sum  = hip_dev::wsum32(v);
            const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int8_t qv = 0;
            if (amax > 0.0f) {
                const float qf = roundf(v * inv_d);
                qv = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
            }
            Q81Block* dst = y_q8 + static_cast<size_t>(tk) * static_cast<size_t>(nb_out) + blk_n;
            dst->qs[lane] = qv;
            if (lane == 0) {
                const float sum_c = fminf(fmaxf(sum, -65504.0f), 65504.0f);
                dst->ds = __halves2half2(__float2half(d), __float2half(sum_c));
            }
        }
    }
#else
    (void)W_gate; (void)W_up; (void)xq; (void)y_q8; (void)K; (void)N; (void)T;
#endif
}

// V14-1: Single-stream HIP-Graph-native fused target FFN gate + up + SwiGLU + Q8_1 for unordered (QT_A <= QT_B).
// Supports NWAVES=4 (BN=64, 224 WGs) and NWAVES=2 (BN=32, 448 WGs = exact 7.00 x 64 CUs, ZERO tail wave, half s_w LDS!).
template <int QT_A, int QT_B, int NWAVES = 4>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_ffn_gu_pair(
    const uint8_t* __restrict__ W_a,
    const uint8_t* __restrict__ W_b,
    const Q81Block* __restrict__ xq,
    Q81Block* __restrict__ y_q8,
    int K, int N, int T, int swap_gu) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BN       = NWAVES * 16;
    constexpr int THREADS  = NWAVES * 32;
    constexpr int XQ_ITERS = ((16 * 8) + THREADS - 1) / THREADS;
    constexpr int BBYTES_A = Quant256Traits<QT_A>::kBlockBytes;
    constexpr int BBYTES_B = Quant256Traits<QT_B>::kBlockBytes;
    constexpr int MAX_BB   = (BBYTES_A > BBYTES_B) ? BBYTES_A : BBYTES_B;
    constexpr int W_STRIDE = ((MAX_BB + 3) / 4) | 1;
    constexpr bool NEEDS_XS32 = Quant256Traits<QT_A>::kNeedsXs32 || Quant256Traits<QT_B>::kNeedsXs32;
    constexpr bool NEEDS_XS16 = Quant256Traits<QT_A>::kNeedsXs16 || Quant256Traits<QT_B>::kNeedsXs16;
    constexpr int XS32_R = NEEDS_XS32 ? 8 : 1;
    constexpr int XS16_R = NEEDS_XS16 ? 16 : 1;
    constexpr int LUT_A_N = Quant256Traits<QT_A>::kLutWords;
    constexpr int LUT_B_N = (QT_A == QT_B) ? 1 : Quant256Traits<QT_B>::kLutWords;
    constexpr bool DB_XQ = false;
    constexpr int DB_N = 1;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = static_cast<int>(blockIdx.x) * BN + wave * 16;
    const int row  = n0 + l16;
    const bool valid = row < N;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const size_t rbytes_a = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES_A);
    const size_t rbytes_b = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES_B);

    __shared__ alignas(8)  int8_t   s_xq[DB_N][16][kXqRowBytes];
    __shared__ alignas(16) float    s_dx[DB_N][8][16];
    __shared__ alignas(16) float    s_xs32[XS32_R][16];
    __shared__ alignas(16) float    s_xs16[XS16_R][16];
    __shared__ alignas(4)  uint32_t s_w[NWAVES][16][W_STRIDE];
    __shared__ alignas(8)  uint32_t s_lut_a[LUT_A_N];
    __shared__ alignas(8)  uint32_t s_lut_b[LUT_B_N];

    stage_iq_lut<QT_A, THREADS>(s_lut_a, tid);
    if constexpr (QT_B != QT_A) {
        stage_iq_lut<QT_B, THREADS>(s_lut_b, tid);
    }
    const uint32_t* lut_b_ptr = (QT_A == QT_B) ? s_lut_a : s_lut_b;

    f32x8_t acc_a[1];
    f32x8_t acc_b[1];
    acc_a[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    acc_b[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto stage_xq_gu = [&](int ch_idx, int buf_i) {
#pragma unroll
        for (int it = 0; it < XQ_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            if constexpr (THREADS > 128) {
                if (idx >= 128) continue;
            }
            const int tk  = idx >> 3;
            const int b   = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + ch_idx * 8 + b];
                const __half2 ds = __ldg(&blk.ds);
                const float dx = __low2float(ds);
                s_dx[buf_i][b][tk] = dx;
                if constexpr (NEEDS_XS32) s_xs32[b][tk] = __high2float(ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
                const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
                uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[buf_i][tk][b * 32]);
                dst2[0] = make_uint2(x0, x1);
                dst2[1] = make_uint2(x2, x3);
                dst2[2] = make_uint2(x4, x5);
                dst2[3] = make_uint2(x6, x7);
                if constexpr (NEEDS_XS16) {
                    int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                    q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                    q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                    q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                    int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                    q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                    q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                    q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                    s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
                    s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
                }
            } else {
                s_dx[buf_i][b][tk] = 0.0f;
                if constexpr (NEEDS_XS32) s_xs32[b][tk] = 0.0f;
                if constexpr (NEEDS_XS16) {
                    s_xs16[2 * b + 0][tk] = 0.0f;
                    s_xs16[2 * b + 1][tk] = 0.0f;
                }
            }
        }
    };

    if (chunks > 0) {
        union {
            WaveWeightBuf<BBYTES_A> a;
            WaveWeightBuf<BBYTES_B> b;
        } wbuf;
        prefetch_wave_weights_base<BBYTES_A>(wbuf.a, W_a, n0, N, rbytes_a, 0, lane);
        stage_xq_gu(0, 0);
        commit_wave_weights<BBYTES_A, W_STRIDE>(s_w[wave], wbuf.a, lane);
        hip_dev::lds_barrier();

        for (int ch = 0; ch < chunks; ++ch) {
            const bool has_next = (ch + 1 < chunks);
            const int cur = DB_XQ ? (ch & 1) : 0;
            const int nxt = DB_XQ ? ((ch + 1) & 1) : 0;
            prefetch_wave_weights_base<BBYTES_B>(wbuf.b, W_b, n0, N, rbytes_b, static_cast<size_t>(ch) * static_cast<size_t>(BBYTES_B), lane);
            if constexpr (DB_XQ) {
                if (has_next) stage_xq_gu(ch + 1, nxt);
            }
            eval_sb256_lds<QT_A, 1, XS32_R, XS16_R, 8>(
                reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                acc_a, s_xq[cur], s_dx[cur], s_xs32, s_xs16, s_lut_a, l16, hi);
            __builtin_amdgcn_wave_barrier();
            commit_wave_weights<BBYTES_B, W_STRIDE>(s_w[wave], wbuf.b, lane);
            __builtin_amdgcn_wave_barrier();
            if (has_next) {
                prefetch_wave_weights_base<BBYTES_A>(wbuf.a, W_a, n0, N, rbytes_a, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES_A), lane);
            }
            eval_sb256_lds<QT_B, 1, XS32_R, XS16_R, 8>(
                reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                acc_b, s_xq[cur], s_dx[cur], s_xs32, s_xs16, lut_b_ptr, l16, hi);
            if (has_next) {
                if constexpr (DB_XQ) {
                    __builtin_amdgcn_wave_barrier();
                    commit_wave_weights<BBYTES_A, W_STRIDE>(s_w[wave], wbuf.a, lane);
                    hip_dev::lds_barrier();
                } else {
                    hip_dev::lds_barrier();
                    stage_xq_gu(ch + 1, 0);
                    commit_wave_weights<BBYTES_A, W_STRIDE>(s_w[wave], wbuf.a, lane);
                    hip_dev::lds_barrier();
                }
            }
        }
    }

    // Zero-extra-LDS fused SwiGLU + Q8_1 epilogue: NW<=4 reuses s_xq (4224 B >= 4096 B), NW==8 reuses s_w (8704+ B >= 8192 B)!
    hip_dev::lds_barrier();
    float (*s_ep)[BN] = (NWAVES == 8)
        ? reinterpret_cast<float (*)[BN]>(&s_w[0][0][0])
        : reinterpret_cast<float (*)[BN]>(&s_xq[0][0][0]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int out_t = wmma_d_row(i, hi);
        if (out_t < T) {
            float val = 0.0f;
            if (valid) {
                const float g = swap_gu ? acc_b[0][i] : acc_a[0][i];
                const float u = swap_gu ? acc_a[0][i] : acc_b[0][i];
                val = (g / (1.0f + expf(-g))) * u;
            }
            s_ep[out_t][wave * 16 + l16] = val;
        }
    }
    hip_dev::lds_barrier();
    constexpr int Q8_PER_WG = BN >> 5;  // 1 for NW=2, 2 for NW=4, 4 for NW=8!
    const int n_blk_base = (static_cast<int>(blockIdx.x) * BN) >> 5;
    const int nb_out = N >> 5;
    for (int idx = wave; idx < T * Q8_PER_WG; idx += NWAVES) {
        const int tk  = (Q8_PER_WG == 1) ? idx : ((Q8_PER_WG == 2) ? (idx >> 1) : (idx >> 2));
        const int grp = (Q8_PER_WG == 1) ? 0   : ((Q8_PER_WG == 2) ? (idx & 1)  : (idx & 3));
        const int blk_n = n_blk_base + grp;
        if (blk_n < nb_out) {
            const float v = s_ep[tk][grp * 32 + lane];
            const float amax = hip_dev::wmax32(fabsf(v));
            const float sum  = hip_dev::wsum32(v);
            const float d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int8_t qv = 0;
            if (amax > 0.0f) {
                const float qf = roundf(v * inv_d);
                qv = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
            }
            Q81Block* dst = y_q8 + static_cast<size_t>(tk) * static_cast<size_t>(nb_out) + blk_n;
            dst->qs[lane] = qv;
            if (lane == 0) {
                const float sum_c = fminf(fmaxf(sum, -65504.0f), 65504.0f);
                dst->ds = __halves2half2(__float2half(d), __float2half(sum_c));
            }
        }
    }
#else
    (void)W_a; (void)W_b; (void)xq; (void)y_q8; (void)K; (void)N; (void)T; (void)swap_gu;
#endif
}

__global__ void __launch_bounds__(256) k_hip_splitk_reduce(
    const float* __restrict__ partials, float* __restrict__ out,
    int total_elems, int n_splits) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total_elems) return;
    float s = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        s += partials[static_cast<size_t>(sp) * static_cast<size_t>(total_elems) + i];
    }
    out[i] = s;
}

// ============================================================================
// 3. Cleanroom Dense GEMM/GEMV Kernels (BF16, FP16, F32) for ANY (M, N, K)
//    Vectorized 128-bit LDS loads (4x faster prefill!), ZERO rocBLAS!
// ============================================================================

template <bool IsBF16>
__global__ void __launch_bounds__(128) k_hip_wmma_dense_64x64(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha) {
#if GLIMMER_HIP_HAS_WMMA
    // High-occupancy 64x64 BK=64 4-wave WMMA (18 KiB LDS, <=80 VGPRs -> 3 WGs/CU = 12 waves/CU!).
    constexpr int BM = 64, BN = 64, BK = 64;
    constexpr int STRIDE = BK + 8;  // 72 u16 = 144 B (16 B aligned + bank-conflict free!)
    __shared__ alignas(16) uint16_t sA[BM][STRIDE];
    __shared__ alignas(16) uint16_t sB[BN][STRIDE];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = (wave >> 1) * 32;  // 0 or 32
    const int wn   = (wave & 1) * 32;   // 0 or 32
    const int bm   = static_cast<int>(blockIdx.y) * BM;
    const int bn   = static_cast<int>(blockIdx.x) * BN;

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    // 128 threads: r_off = tid >> 3 (0..15), c_off = (tid & 7) << 3 (0..56 -> 8 elems = uint4!).
    const int r_off = tid >> 3;
    const int c_off = (tid & 7) << 3;
    const bool m_full = (bm + BM <= M);
    const bool n_full = (bn + BN <= N);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool k_full = (k0 + BK <= K);
        if (m_full && k_full) {
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(bm + 0  + r_off) * K + k0 + c_off));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(bm + 16 + r_off) * K + k0 + c_off));
            const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(bm + 32 + r_off) * K + k0 + c_off));
            const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(bm + 48 + r_off) * K + k0 + c_off));
            *reinterpret_cast<uint4*>(&sA[0  + r_off][c_off]) = a0;
            *reinterpret_cast<uint4*>(&sA[16 + r_off][c_off]) = a1;
            *reinterpret_cast<uint4*>(&sA[32 + r_off][c_off]) = a2;
            *reinterpret_cast<uint4*>(&sA[48 + r_off][c_off]) = a3;
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int rm = s * 16 + r_off, gm = bm + rm;
                if (gm < M && k0 + c_off + 8 <= K) {
                    *reinterpret_cast<uint4*>(&sA[rm][c_off]) = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k0 + c_off));
                } else {
                    for (int u = 0; u < 8; ++u) sA[rm][c_off + u] = (gm < M && k0 + c_off + u < K) ? __ldg(A + static_cast<size_t>(gm) * K + k0 + c_off + u) : 0u;
                }
            }
        }
        if (n_full && k_full) {
            const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(bn + 0  + r_off) * K + k0 + c_off));
            const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(bn + 16 + r_off) * K + k0 + c_off));
            const uint4 b2 = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(bn + 32 + r_off) * K + k0 + c_off));
            const uint4 b3 = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(bn + 48 + r_off) * K + k0 + c_off));
            *reinterpret_cast<uint4*>(&sB[0  + r_off][c_off]) = b0;
            *reinterpret_cast<uint4*>(&sB[16 + r_off][c_off]) = b1;
            *reinterpret_cast<uint4*>(&sB[32 + r_off][c_off]) = b2;
            *reinterpret_cast<uint4*>(&sB[48 + r_off][c_off]) = b3;
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int rn = s * 16 + r_off, gn = bn + rn;
                if (gn < N && k0 + c_off + 8 <= K) {
                    *reinterpret_cast<uint4*>(&sB[rn][c_off]) = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(gn) * K + k0 + c_off));
                } else {
                    for (int u = 0; u < 8; ++u) sB[rn][c_off + u] = (gn < N && k0 + c_off + u < K) ? __ldg(B + static_cast<size_t>(gn) * K + k0 + c_off + u) : 0u;
                }
            }
        }
        hip_dev::lds_barrier();

#pragma nounroll
        for (int kk = 0; kk < BK; kk += 16) {
            if constexpr (IsBF16) {
                typename WmmaBF16::frag_t a0 = WmmaBF16::load_lds(&sA[wm + 0  + l16][kk], hi);
                typename WmmaBF16::frag_t a1 = WmmaBF16::load_lds(&sA[wm + 16 + l16][kk], hi);
                typename WmmaBF16::frag_t b0 = WmmaBF16::load_lds(&sB[wn + 0  + l16][kk], hi);
                typename WmmaBF16::frag_t b1 = WmmaBF16::load_lds(&sB[wn + 16 + l16][kk], hi);
                acc[0][0] = WmmaBF16::mma(a0, b0, acc[0][0]);
                acc[0][1] = WmmaBF16::mma(a0, b1, acc[0][1]);
                acc[1][0] = WmmaBF16::mma(a1, b0, acc[1][0]);
                acc[1][1] = WmmaBF16::mma(a1, b1, acc[1][1]);
            } else {
                typename WmmaF16::frag_t a0 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[wm + 0  + l16][kk]), hi);
                typename WmmaF16::frag_t a1 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[wm + 16 + l16][kk]), hi);
                typename WmmaF16::frag_t b0 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[wn + 0  + l16][kk]), hi);
                typename WmmaF16::frag_t b1 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[wn + 16 + l16][kk]), hi);
                acc[0][0] = WmmaF16::mma(a0, b0, acc[0][0]);
                acc[0][1] = WmmaF16::mma(a0, b1, acc[0][1]);
                acc[1][0] = WmmaF16::mma(a1, b0, acc[1][0]);
                acc[1][1] = WmmaF16::mma(a1, b1, acc[1][1]);
            }
        }
        hip_dev::lds_barrier();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gn = bn + wn + ni * 16 + l16;
            if (gn < N) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = bm + wm + mi * 16 + wmma_d_row(r, hi);
                    if (gm < M) {
                        C[static_cast<size_t>(gm) * static_cast<size_t>(ldc) + gn] = alpha * acc[mi][ni][r];
                    }
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)ldc; (void)alpha;
#endif
}

template <bool IsBF16, int NT>
__global__ void __launch_bounds__(128) k_hip_wmma_dense_smallm(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int TM = NT * 16;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = BK + 8;
    __shared__ alignas(16) uint16_t sA[TM][STRIDE];
    __shared__ alignas(16) uint16_t sB[BN][STRIDE];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bn   = static_cast<int>(blockIdx.x) * BN;

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int r_off = tid >> 3;
        const int c_off = (tid & 7) << 3;
        const bool k_full = (k0 + c_off + 8 <= K);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int rm = nt * 16 + r_off;
            if (rm < M && k_full) {
                *reinterpret_cast<uint4*>(&sA[rm][c_off]) =
                    __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(rm) * K + k0 + c_off));
            } else {
                for (int u = 0; u < 8; ++u) {
                    sA[rm][c_off + u] = (rm < M && k0 + c_off + u < K)
                        ? __ldg(A + static_cast<size_t>(rm) * K + k0 + c_off + u) : 0u;
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int rn = s * 16 + r_off;
            const int gn = bn + rn;
            if (gn < N && k_full) {
                *reinterpret_cast<uint4*>(&sB[rn][c_off]) =
                    __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(gn) * K + k0 + c_off));
            } else {
                for (int u = 0; u < 8; ++u) {
                    sB[rn][c_off + u] = (gn < N && k0 + c_off + u < K)
                        ? __ldg(B + static_cast<size_t>(gn) * K + k0 + c_off + u) : 0u;
                }
            }
        }
        hip_dev::lds_barrier();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            if constexpr (IsBF16) {
                typename WmmaBF16::frag_t b = WmmaBF16::load_lds(&sB[wave * 16 + l16][kk], hi);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    typename WmmaBF16::frag_t a = WmmaBF16::load_lds(&sA[nt * 16 + l16][kk], hi);
                    acc[nt] = WmmaBF16::mma(a, b, acc[nt]);
                }
            } else {
                typename WmmaF16::frag_t b = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[wave * 16 + l16][kk]), hi);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    typename WmmaF16::frag_t a = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[nt * 16 + l16][kk]), hi);
                    acc[nt] = WmmaF16::mma(a, b, acc[nt]);
                }
            }
        }
        hip_dev::lds_barrier();
    }

    const int gn = bn + wave * 16 + l16;
    if (gn < N) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = nt * 16 + wmma_d_row(r, hi);
                if (gm < M) {
                    C[static_cast<size_t>(gm) * static_cast<size_t>(ldc) + gn] = alpha * acc[nt][r];
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)ldc; (void)alpha;
#endif
}

template <int TypeMode>
__device__ __forceinline__ float ld_dense_elem(const void* ptr, size_t idx) {
    if constexpr (TypeMode == 0) {
        return __ldg(static_cast<const float*>(ptr) + idx);
    } else if constexpr (TypeMode == 1) {
        return __half2float(__ldg(static_cast<const __half*>(ptr) + idx));
    } else {
        const uint16_t u = __ldg(static_cast<const uint16_t*>(ptr) + idx);
        return __uint_as_float(static_cast<uint32_t>(u) << 16);
    }
}

template <int TypeMode, int MMAX>
__global__ void __launch_bounds__(128) k_hip_dense_gemv_w32(
    const void* __restrict__ A,
    const void* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= N) return;

    float acc[MMAX];
#pragma unroll
    for (int m = 0; m < MMAX; ++m) acc[m] = 0.0f;

    const size_t b_base = static_cast<size_t>(row) * static_cast<size_t>(K);
    for (int k = lane; k < K; k += 32) {
        const float w = ld_dense_elem<TypeMode>(B, b_base + k);
#pragma unroll
        for (int m = 0; m < MMAX; ++m) {
            if (m < M) {
                const float x = ld_dense_elem<TypeMode>(A, static_cast<size_t>(m) * K + k);
                acc[m] = fmaf(w, x, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MMAX; ++m) {
        if (m < M) {
            const float s = hip_dev::wsum32(acc[m]);
            if (lane == 0) C[static_cast<size_t>(m) * static_cast<size_t>(ldc) + row] = alpha * s;
        }
    }
}

template <int TypeMode>
__global__ void __launch_bounds__(256) k_hip_dense_tiled_gemm(
    const void* __restrict__ A,
    const void* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ float sA[BK][BM + 1];
    __shared__ float sB[BK][BN + 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty  = tid >> 4;
    const int tx  = tid & 15;
    const int bm  = static_cast<int>(blockIdx.y) * BM;
    const int bn  = static_cast<int>(blockIdx.x) * BN;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 256 + tid;
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gm = bm + r;
            const int gn = bn + r;
            const int gk = k0 + c;
            sA[c][r] = (gm < M && gk < K) ? ld_dense_elem<TypeMode>(A, static_cast<size_t>(gm) * K + gk) : 0.0f;
            sB[c][r] = (gn < N && gk < K) ? ld_dense_elem<TypeMode>(B, static_cast<size_t>(gn) * K + gk) : 0.0f;
        }
        hip_dev::lds_barrier();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[kk][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[kk][tx * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        hip_dev::lds_barrier();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = bm + ty * 4 + i;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = bn + tx * 4 + j;
                if (gn < N) {
                    C[static_cast<size_t>(gm) * static_cast<size_t>(ldc) + gn] = alpha * acc[i][j];
                }
            }
        }
    }
}

template <int QT, bool FusedSiLUMul>
inline bool launch_q256(const uint8_t* W, const Q81Block* X, float* Y,
                        int K, int N, int T, hipStream_t stream,
                        float* splitk_scratch, size_t splitk_scratch_floats) {
    if ((K & 255) != 0) return false;
    const int chunks = K >> 8;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);

    if (T <= 16) {
        // NWAVES=4 (64 rows/WG, XQ_ITERS=1 -> minimal xq traffic!) + Split-K (chunks>=12 covers K=3840..5120!).
        // Opt-in GLIMMER_WMMA_NW1=1 uses single-wave lockstep (0 workgroup barriers, 4x WGs/CU!).
        static const int min_splitk_chunks = []() {
            const char* e = std::getenv("GLIMMER_WMMA_SPLITK_MIN_CHUNKS");
            return (e && *e) ? std::max(4, std::atoi(e)) : 12;
        }();
        static const int force_nw1 = []() {
            const char* e = std::getenv("GLIMMER_WMMA_NW1");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const int qkv_splits_cfg = []() {
            const char* e = std::getenv("GLIMMER_QKV_SPLITS");
            return (e && *e) ? std::max(1, std::atoi(e)) : 4;
        }();
        static const int qkv_nw_cfg = []() {
            const char* e = std::getenv("GLIMMER_QKV_NW");
            return (e && *e) ? std::atoi(e) : 4;
        }();
        int n_splits = 1;
        if (!FusedSiLUMul && splitk_scratch != nullptr && chunks >= min_splitk_chunks) {
            if (N <= 512) n_splits = 4;
            else if (N <= 4096) n_splits = qkv_splits_cfg;
            else if (N <= 6656) n_splits = 4;
            while (n_splits > 1 &&
                   (chunks / n_splits < 4 || static_cast<size_t>(n_splits) * total > splitk_scratch_floats)) {
                n_splits >>= 1;
            }
        }
        const bool use_nw1 = (N <= 512) || (force_nw1 == 1) || (force_nw1 == 2 && N <= 6656);
        const bool use_nw2 = (!use_nw1) && ((force_nw1 == 3 && N <= 6656) || (qkv_nw_cfg == 2 && N == 4096));
        const bool use_ilim5 = (T <= 5);
        if (use_nw2) {
            int ns2 = 1;
            if (!FusedSiLUMul && splitk_scratch != nullptr && chunks >= min_splitk_chunks) {
                ns2 = (N <= 4096) ? std::min(2, qkv_splits_cfg) : ((chunks >= 32) ? 2 : 1);
                while (ns2 > 1 && (chunks / ns2 < 4 || static_cast<size_t>(ns2) * total > splitk_scratch_floats)) ns2 >>= 1;
            }
            if (ns2 > 1) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>(ns2));
                if (use_ilim5) k_hip_wmma_q256<QT, 1, 2, true, false, 5><<<grid, 64, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, ns2);
                else           k_hip_wmma_q256<QT, 1, 2, true, false, 8><<<grid, 64, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, ns2);
                k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y, static_cast<int>(total), ns2);
            } else {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                if (use_ilim5) k_hip_wmma_q256<QT, 1, 2, false, FusedSiLUMul, 5><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
                else           k_hip_wmma_q256<QT, 1, 2, false, FusedSiLUMul, 8><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
            }
            return true;
        }
        if (use_nw1) {
            if (force_nw1 && N > 512) n_splits = 1; // NWAVES=1 already produces 256-1024 blocks!
            if (n_splits > 1) {
                const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>(n_splits));
                if (use_ilim5) k_hip_wmma_q256<QT, 1, 1, true, false, 5><<<grid, 32, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                else           k_hip_wmma_q256<QT, 1, 1, true, false, 8><<<grid, 32, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y, static_cast<int>(total), n_splits);
            } else {
                const dim3 grid(static_cast<unsigned>((N + 15) / 16));
                if (use_ilim5) k_hip_wmma_q256<QT, 1, 1, false, FusedSiLUMul, 5><<<grid, 32, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
                else           k_hip_wmma_q256<QT, 1, 1, false, FusedSiLUMul, 8><<<grid, 32, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
            }
            return true;
        }
        if (n_splits > 1) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(n_splits));
            if (use_ilim5) k_hip_wmma_q256<QT, 1, 4, true, false, 5><<<grid, 128, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
            else           k_hip_wmma_q256<QT, 1, 4, true, false, 8><<<grid, 128, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
            k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                splitk_scratch, Y, static_cast<int>(total), n_splits);
            return true;
        }
        const dim3 grid(static_cast<unsigned>((N + 63) / 64));
        if (use_ilim5) k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 5><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        else           k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 8><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        return true;
    }
    // T = 17..32: Warp-partitioned 2x2 wave tile (k_hip_wmma_q256_tp2, default ON via GLIMMER_WMMA_TP2=1)!
    // Solves the NT=2 register-occupancy cliff (HALF wbuf VGPRs, single acc[1], 1x GDDR6 weight read!).
    if (T > 16 && T <= 32) {
        static const bool use_tp2 = []() {
            const char* e = std::getenv("GLIMMER_WMMA_TP2");
            return (e == nullptr || std::atoi(e) != 0);
        }();
        static const int min_splitk_chunks_tp2 = []() {
            const char* e = std::getenv("GLIMMER_WMMA_SPLITK_MIN_CHUNKS");
            return (e && *e) ? std::max(4, std::atoi(e)) : 20;
        }();
        int n_splits = 1;
        if (!FusedSiLUMul && splitk_scratch != nullptr && chunks >= min_splitk_chunks_tp2) {
            if (N <= 1024) n_splits = 4;
            else if (N <= 4096) n_splits = 2;
            else if (N <= 6656 && chunks >= 32) n_splits = 2;
            while (n_splits > 1 &&
                   (chunks / n_splits < 4 || static_cast<size_t>(n_splits) * total > splitk_scratch_floats)) {
                n_splits >>= 1;
            }
        }
        if (use_tp2) {
            if (n_splits > 1) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>(n_splits));
                k_hip_wmma_q256_tp2<QT, true, false, false><<<grid, 128, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y, static_cast<int>(total), n_splits);
                return true;
            }
            const dim3 grid(static_cast<unsigned>((N + 31) / 32));
            k_hip_wmma_q256_tp2<QT, false, FusedSiLUMul, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
            return true;
        }
        if (QT != 14) {
            if (n_splits > 1) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>(n_splits));
                k_hip_wmma_q256<QT, 2, 2, true, false><<<grid, 64, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y, static_cast<int>(total), n_splits);
                return true;
            }
            const dim3 grid(static_cast<unsigned>((N + 31) / 32));
            k_hip_wmma_q256<QT, 2, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
            return true;
        }
    }
    // T = 33..64: single-pass NT=4, NWAVES=2 (reads every weight matrix ONCE instead of TWICE -> ~2x Wide-64!).
    if constexpr (Quant256Traits<QT>::kAllowNt4) {
        if (T > 32 && T <= 64) {
            const dim3 grid(static_cast<unsigned>((N + 31) / 32));
            k_hip_wmma_q256<QT, 4, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
            return true;
        }
    }
    // T = 17..64 fallback: tile in 32-token slices with NT=2, NWAVES=2 (or NT=1 for Q6_K -> 0 spills on gfx1151/1100!).
    if constexpr (QT == 14) {
        for (int tb = 0; tb < T; tb += 16) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
        }
        return true;
    } else {
        for (int tb = 0; tb < T; tb += 32) {
            const int cur = std::min(32, T - tb);
            if (cur <= 16) {
                const dim3 grid(static_cast<unsigned>((N + 63) / 64));
                k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
            } else {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                k_hip_wmma_q256<QT, 2, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
            }
        }
        return true;
    }
}

}  // namespace detail

// ============================================================================
// Public Dispatchers
// ============================================================================

inline bool device_has_wmma(int dev = -1) noexcept {
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess) return false;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    return hip_compat::gcn_has_wmma(prop.gcnArchName);
}

inline bool supports_int8_qtype(int qtype) noexcept {
    switch (qtype) {
        case 8: case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 21: case 22:
        case 23: case 29: case 40: case 42:
        case 50: case 51: case 52: case 53:
            return true;
        default:
            return false;
    }
}

template <bool FusedSiLUMul = false>
inline bool dispatch_int8_ex(
    int qtype, const void* W, const void* X_q8_1, float* Y_f32,
    int K, int N, int T, hipStream_t stream,
    float* splitk_scratch = nullptr, size_t splitk_scratch_floats = 0) {
    if (!W || !X_q8_1 || !Y_f32 || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const detail::Q81Block*>(X_q8_1);

    switch (qtype) {
        case 8: {  // Q8_0
            if ((K & 31) != 0) return false;
            const int nb32 = K >> 5;
            const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
            int n_splits = 1;
            if (!FusedSiLUMul && T <= 32 && nb32 >= 64 && splitk_scratch != nullptr) {
                if (N <= 1024) n_splits = (T <= 16) ? 8 : 4;
                else if (N <= 4096) n_splits = 4;
                else if (N <= 6656) n_splits = 2;
                while (n_splits > 1 && static_cast<size_t>(n_splits) * total > splitk_scratch_floats) {
                    n_splits >>= 1;
                }
            }
            if (n_splits > 1) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>(n_splits));
                if (T <= 16) {
                    detail::k_hip_wmma_q8_0<1, 2, true, false><<<grid, 64, 0, stream>>>(
                        w, x, splitk_scratch, K, N, T, 0, n_splits);
                } else {
                    detail::k_hip_wmma_q8_0<2, 2, true, false><<<grid, 64, 0, stream>>>(
                        w, x, splitk_scratch, K, N, T, 0, n_splits);
                }
                detail::k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y_f32, static_cast<int>(total), n_splits);
                return hipGetLastError() == hipSuccess;
            }
            if (T > 32 && T <= 64) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                detail::k_hip_wmma_q8_0<4, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
                return hipGetLastError() == hipSuccess;
            }
            for (int tb = 0; tb < T; tb += 32) {
                const int cur = std::min(32, T - tb);
                if (cur <= 16) {
                    if (N <= 512) {
                        const dim3 grid(static_cast<unsigned>((N + 15) / 16));
                        detail::k_hip_wmma_q8_0<1, 1, false, FusedSiLUMul><<<grid, 32, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                    } else {
                        const dim3 grid(static_cast<unsigned>((N + 63) / 64));
                        detail::k_hip_wmma_q8_0<1, 4, false, FusedSiLUMul><<<grid, 128, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                    }
                } else {
                    const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                    detail::k_hip_wmma_q8_0<2, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                }
            }
            return hipGetLastError() == hipSuccess;
        }
        case 40:
        case 42: {  // NVFP4 / Q2_0
            if ((K & 63) != 0) return false;
            const int nb64 = K >> 6;
            const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
            int n_splits = 1;
            if (!FusedSiLUMul && T <= 32 && nb64 >= 32 && splitk_scratch != nullptr) {
                if (N <= 1024) n_splits = (T <= 16) ? 8 : 4;
                else if (N <= 4096) n_splits = 4;
                else if (N <= 6656) n_splits = 2;
                while (n_splits > 1 && static_cast<size_t>(n_splits) * total > splitk_scratch_floats) {
                    n_splits >>= 1;
                }
            }
            if (n_splits > 1) {
                if (T <= 16) {
                    const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(n_splits));
                    if (qtype == 40) detail::k_hip_wmma_q64<40, 1, 4, true, false><<<grid, 128, 0, stream>>>(w, x, splitk_scratch, K, N, T, 0, n_splits);
                    else             detail::k_hip_wmma_q64<42, 1, 4, true, false><<<grid, 128, 0, stream>>>(w, x, splitk_scratch, K, N, T, 0, n_splits);
                } else {
                    const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>(n_splits));
                    if (qtype == 40) detail::k_hip_wmma_q64<40, 2, 2, true, false><<<grid, 64, 0, stream>>>(w, x, splitk_scratch, K, N, T, 0, n_splits);
                    else             detail::k_hip_wmma_q64<42, 2, 2, true, false><<<grid, 64, 0, stream>>>(w, x, splitk_scratch, K, N, T, 0, n_splits);
                }
                detail::k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y_f32, static_cast<int>(total), n_splits);
                return hipGetLastError() == hipSuccess;
            }
            if (T > 32 && T <= 64) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                if (qtype == 40) detail::k_hip_wmma_q64<40, 4, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
                else             detail::k_hip_wmma_q64<42, 4, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
                return hipGetLastError() == hipSuccess;
            }
            for (int tb = 0; tb < T; tb += 32) {
                const int cur = std::min(32, T - tb);
                if (qtype == 40) {
                    if (cur <= 16) detail::k_hip_wmma_q64<40, 1, 4, false, FusedSiLUMul><<<static_cast<unsigned>((N + 63) / 64), 128, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                    else           detail::k_hip_wmma_q64<40, 2, 2, false, FusedSiLUMul><<<static_cast<unsigned>((N + 31) / 32), 64, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                } else {
                    if (cur <= 16) detail::k_hip_wmma_q64<42, 1, 4, false, FusedSiLUMul><<<static_cast<unsigned>((N + 63) / 64), 128, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                    else           detail::k_hip_wmma_q64<42, 2, 2, false, FusedSiLUMul><<<static_cast<unsigned>((N + 31) / 32), 64, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                }
            }
            return hipGetLastError() == hipSuccess;
        }
        case 10: return detail::launch_q256<10, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 11: return detail::launch_q256<11, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 12: return detail::launch_q256<12, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 13: return detail::launch_q256<13, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 14: return detail::launch_q256<14, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 16: return detail::launch_q256<16, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 17: return detail::launch_q256<17, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 18: return detail::launch_q256<18, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 19: return detail::launch_q256<19, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 21: return detail::launch_q256<21, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 22: return detail::launch_q256<22, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 23: return detail::launch_q256<23, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 29: return detail::launch_q256<29, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 50: return detail::launch_q256<50, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 51: return detail::launch_q256<51, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 52: return detail::launch_q256<52, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 53: return detail::launch_q256<53, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        default: return false;
    }
}

inline bool dispatch_int8(
    int qtype, const void* W, const void* X_q8_1, float* Y_f32,
    int K, int N, int T, hipStream_t stream,
    float* splitk_scratch = nullptr, size_t splitk_scratch_floats = 0) {
    return dispatch_int8_ex<false>(qtype, W, X_q8_1, Y_f32, K, N, T, stream,
                                   splitk_scratch, splitk_scratch_floats);
}

// V10: Raw Split-K dispatch (T <= 16) that writes partials into splitk_scratch WITHOUT launching
// k_hip_splitk_reduce so the following k_residual_rmsnorm_q8_1_vec4 fuses the reduction in registers!
// Returns > 0 (number of splits written: 1 -> wrote directly to Y_direct, >1 -> wrote to partials), 0 on fallback.
inline int dispatch_int8_raw_splitk(
    int qtype, const void* W, const void* X_q8_1,
    float* partials, float* Y_direct,
    int K, int N, int T, hipStream_t stream,
    size_t partials_floats, int req_splits, int nw = 4) {
    if (!W || !X_q8_1 || !partials || !Y_direct || K <= 0 || N <= 0 || T <= 0 || T > 16) return 0;
    if ((K & 255) != 0) return 0;
    const int chunks = K >> 8;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
    int n_splits = req_splits;
    while (n_splits > 1 &&
           (chunks / n_splits < 4 || static_cast<size_t>(n_splits) * total > partials_floats)) {
        n_splits >>= 1;
    }
    if (n_splits <= 1) {
        return dispatch_int8(qtype, W, X_q8_1, Y_direct, K, N, T, stream, nullptr, 0) ? 1 : 0;
    }
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const detail::Q81Block*>(X_q8_1);
    const bool use_nw2 = (nw == 2);
    const bool use_nw8 = (nw == 8);
    const dim3 grid2(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>(n_splits));
    const dim3 grid4(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(n_splits));
    const dim3 grid8(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>(n_splits));
    const bool use_i5 = (T <= 5);
    auto launch = [&]<int QT>() -> int {
        if (use_nw8) {
            if (use_i5) detail::k_hip_wmma_q256<QT, 1, 8, true, false, 5><<<grid8, 256, 0, stream>>>(w, x, partials, K, N, T, 0, n_splits);
            else        detail::k_hip_wmma_q256<QT, 1, 8, true, false, 8><<<grid8, 256, 0, stream>>>(w, x, partials, K, N, T, 0, n_splits);
        } else if (use_nw2) {
            if (use_i5) detail::k_hip_wmma_q256<QT, 1, 2, true, false, 5><<<grid2, 64, 0, stream>>>(w, x, partials, K, N, T, 0, n_splits);
            else        detail::k_hip_wmma_q256<QT, 1, 2, true, false, 8><<<grid2, 64, 0, stream>>>(w, x, partials, K, N, T, 0, n_splits);
        } else {
            if (use_i5) detail::k_hip_wmma_q256<QT, 1, 4, true, false, 5><<<grid4, 128, 0, stream>>>(w, x, partials, K, N, T, 0, n_splits);
            else        detail::k_hip_wmma_q256<QT, 1, 4, true, false, 8><<<grid4, 128, 0, stream>>>(w, x, partials, K, N, T, 0, n_splits);
        }
        return (hipGetLastError() == hipSuccess) ? n_splits : 0;
    };
    switch (qtype) {
        case 10: return launch.template operator()<10>();
        case 11: return launch.template operator()<11>();
        case 12: return launch.template operator()<12>();
        case 13: return launch.template operator()<13>();
        case 14: return launch.template operator()<14>();
        case 16: return launch.template operator()<16>();
        case 17: return launch.template operator()<17>();
        case 18: return launch.template operator()<18>();
        case 19: return launch.template operator()<19>();
        case 21: return launch.template operator()<21>();
        case 22: return launch.template operator()<22>();
        case 23: return launch.template operator()<23>();
        case 29: return launch.template operator()<29>();
        case 40:
            detail::k_hip_wmma_q64<40, 1, 4, true, false><<<grid4, 128, 0, stream>>>(w, x, partials, K, N, T, 0, n_splits);
            return (hipGetLastError() == hipSuccess) ? n_splits : 0;
        case 42:
            detail::k_hip_wmma_q64<42, 1, 4, true, false><<<grid4, 128, 0, stream>>>(w, x, partials, K, N, T, 0, n_splits);
            return (hipGetLastError() == hipSuccess) ? n_splits : 0;
        case 50: return launch.template operator()<50>();
        case 51: return launch.template operator()<51>();
        case 52: return launch.template operator()<52>();
        case 53: return launch.template operator()<53>();
        default: return 0;
    }
}

// V10: Direct no-Split-K dispatch with explicit NWAVES (2 or 4) for concurrent multi-stream QKVG fork/join!
inline bool dispatch_int8_nosplit_nw(
    int qtype, const void* W, const void* X_q8_1, float* Y_f32,
    int K, int N, int T, int nw, hipStream_t stream) {
    if (!W || !X_q8_1 || !Y_f32 || K <= 0 || N <= 0 || T <= 0 || T > 16) return false;
    if (qtype == 8 || qtype == 40 || qtype == 42) {
        return dispatch_int8(qtype, W, X_q8_1, Y_f32, K, N, T, stream, nullptr, 0);
    }
    if ((K & 255) != 0) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const detail::Q81Block*>(X_q8_1);
    const bool use_i5 = (T <= 5);
    auto launch = [&]<int QT>() -> bool {
        if (nw == 1) {
            const dim3 grid(static_cast<unsigned>((N + 15) / 16));
            if (use_i5) detail::k_hip_wmma_q256<QT, 1, 1, false, false, 5><<<grid, 32, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
            else        detail::k_hip_wmma_q256<QT, 1, 1, false, false, 8><<<grid, 32, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
        } else if (nw == 2) {
            const dim3 grid(static_cast<unsigned>((N + 31) / 32));
            if (use_i5) detail::k_hip_wmma_q256<QT, 1, 2, false, false, 5><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
            else        detail::k_hip_wmma_q256<QT, 1, 2, false, false, 8><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
        } else {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            if (use_i5) detail::k_hip_wmma_q256<QT, 1, 4, false, false, 5><<<grid, 128, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
            else        detail::k_hip_wmma_q256<QT, 1, 4, false, false, 8><<<grid, 128, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
        }
        return hipGetLastError() == hipSuccess;
    };
    switch (qtype) {
        case 10: return launch.template operator()<10>();
        case 11: return launch.template operator()<11>();
        case 12: return launch.template operator()<12>();
        case 13: return launch.template operator()<13>();
        case 14: return launch.template operator()<14>();
        case 16: return launch.template operator()<16>();
        case 17: return launch.template operator()<17>();
        case 18: return launch.template operator()<18>();
        case 19: return launch.template operator()<19>();
        case 21: return launch.template operator()<21>();
        case 22: return launch.template operator()<22>();
        case 23: return launch.template operator()<23>();
        case 29: return launch.template operator()<29>();
        case 50: return launch.template operator()<50>();
        case 51: return launch.template operator()<51>();
        case 52: return launch.template operator()<52>();
        case 53: return launch.template operator()<53>();
        default: return false;
    }
}

// V11-B: Single-stream HIP-Graph-native fused target QKVG (wq + wgate + Q8_0 wkv in 1 grid launch).
// Covers all 17 unordered (qt_a <= qt_b) pairs in {10,16,17,18,21,22} (40 of 52 layers = 77% of IQ2_S!).
inline bool dispatch_fused_qkvg(
    int qt_q, const void* Wq, float* Yq, int Nq,
    int qt_g, const void* Wg, float* Yg, int Ng,
    int qt_kv, const void* Wkv, float* Ykv, int Nkv,
    const void* X_q8_1, int K, int T, int nw, hipStream_t stream) {
    if (qt_kv != 8 || !Wq || !Wg || !Wkv || !X_q8_1 || T <= 0 || T > 16 || (K & 255) != 0) return false;
    const auto* x   = static_cast<const detail::Q81Block*>(X_q8_1);
    const auto* wkv = static_cast<const uint8_t*>(Wkv);
    int qt_a = qt_q, qt_b = qt_g;
    const auto* wa = static_cast<const uint8_t*>(Wq);
    const auto* wb = static_cast<const uint8_t*>(Wg);
    float* ya = Yq;
    float* yb = Yg;
    int na = Nq, nb = Ng;
    if (qt_a > qt_b) {
        std::swap(qt_a, qt_b);
        std::swap(wa, wb);
        std::swap(ya, yb);
        std::swap(na, nb);
    }
    const bool use_nw2 = (nw == 2);
    const int bn = use_nw2 ? 32 : 64;
    const unsigned grid_x = static_cast<unsigned>(((na + bn - 1) / bn) + ((nb + bn - 1) / bn) + ((Nkv + bn - 1) / bn));
    auto launch_pair = [&]<int QTA, int QTB>() -> bool {
        if (use_nw2) {
            detail::k_hip_wmma_qkvg_pair<QTA, QTB, 2><<<grid_x, 64, 0, stream>>>(
                wa, ya, na, wb, yb, nb, wkv, Ykv, Nkv, x, K, T);
        } else {
            detail::k_hip_wmma_qkvg_pair<QTA, QTB, 4><<<grid_x, 128, 0, stream>>>(
                wa, ya, na, wb, yb, nb, wkv, Ykv, Nkv, x, K, T);
        }
        return hipGetLastError() == hipSuccess;
    };
    const int key = (qt_a << 8) | qt_b;
    switch (key) {
        case (10 << 8) | 16: return launch_pair.template operator()<10, 16>();
        case (10 << 8) | 17: return launch_pair.template operator()<10, 17>();
        case (10 << 8) | 22: return launch_pair.template operator()<10, 22>();
        case (10 << 8) | 23: return launch_pair.template operator()<10, 23>();
        case (10 << 8) | 29: return launch_pair.template operator()<10, 29>();
        case (16 << 8) | 16: return launch_pair.template operator()<16, 16>();
        case (16 << 8) | 17: return launch_pair.template operator()<16, 17>();
        case (16 << 8) | 18: return launch_pair.template operator()<16, 18>();
        case (16 << 8) | 21: return launch_pair.template operator()<16, 21>();
        case (16 << 8) | 22: return launch_pair.template operator()<16, 22>();
        case (16 << 8) | 29: return launch_pair.template operator()<16, 29>();
        case (17 << 8) | 17: return launch_pair.template operator()<17, 17>();
        case (17 << 8) | 18: return launch_pair.template operator()<17, 18>();
        case (17 << 8) | 21: return launch_pair.template operator()<17, 21>();
        case (17 << 8) | 22: return launch_pair.template operator()<17, 22>();
        case (17 << 8) | 29: return launch_pair.template operator()<17, 29>();
        case (18 << 8) | 18: return launch_pair.template operator()<18, 18>();
        case (18 << 8) | 21: return launch_pair.template operator()<18, 21>();
        case (18 << 8) | 22: return launch_pair.template operator()<18, 22>();
        case (19 << 8) | 21: return launch_pair.template operator()<19, 21>();
        case (19 << 8) | 22: return launch_pair.template operator()<19, 22>();
        case (21 << 8) | 21: return launch_pair.template operator()<21, 21>();
        case (21 << 8) | 22: return launch_pair.template operator()<21, 22>();
        case (22 << 8) | 22: return launch_pair.template operator()<22, 22>();
        case (16 << 8) | 42:
        case (17 << 8) | 42:
        case (21 << 8) | 42:
        case (22 << 8) | 42: {
            auto launch_q20 = [&]<int QTA>() -> bool {
                if (use_nw2) detail::k_hip_wmma_qkvg_q20<QTA, 2><<<grid_x, 64, 0, stream>>>(wa, ya, na, wb, yb, nb, wkv, Ykv, Nkv, x, K, T);
                else         detail::k_hip_wmma_qkvg_q20<QTA, 4><<<grid_x, 128, 0, stream>>>(wa, ya, na, wb, yb, nb, wkv, Ykv, Nkv, x, K, T);
                return hipGetLastError() == hipSuccess;
            };
            if (qt_a == 16) return launch_q20.template operator()<16>();
            if (qt_a == 17) return launch_q20.template operator()<17>();
            if (qt_a == 21) return launch_q20.template operator()<21>();
            if (qt_a == 22) return launch_q20.template operator()<22>();
            return false;
        }
        default: return false;
    }
}

// V14-1: Single-stream fused target FFN gate + up + SwiGLU + Q8_1 (covers 44 of 52 layers = 84.6% of IQ2_S!).
inline bool dispatch_fused_target_ffn_gu_swiglu_q8(
    int qt_g, const void* W_gate,
    int qt_u, const void* W_up,
    const void* X_q8_1, void* out_q8_1,
    int K, int N, int T, hipStream_t stream, int nw = 4) {
    if (!W_gate || !W_up || !X_q8_1 || !out_q8_1 || T <= 0 || T > 16 || (K & 255) != 0 || (N & 31) != 0) return false;
    int qt_a = qt_g, qt_b = qt_u;
    const auto* wa = static_cast<const uint8_t*>(W_gate);
    const auto* wb = static_cast<const uint8_t*>(W_up);
    int swap_gu = 0;
    if (qt_a > qt_b) {
        std::swap(qt_a, qt_b);
        std::swap(wa, wb);
        swap_gu = 1;
    }
    const auto* x  = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* yq       = static_cast<detail::Q81Block*>(out_q8_1);
    const bool use_nw2 = (nw == 2);
    const bool use_nw8 = (nw == 8);
    const dim3 grid(static_cast<unsigned>(use_nw8 ? ((N + 127) / 128) : (use_nw2 ? ((N + 31) / 32) : ((N + 63) / 64))));
    auto launch = [&]<int QTA, int QTB>() -> bool {
        if (use_nw8)      detail::k_hip_wmma_ffn_gu_pair<QTA, QTB, 8><<<grid, 256, 0, stream>>>(wa, wb, x, yq, K, N, T, swap_gu);
        else if (use_nw2) detail::k_hip_wmma_ffn_gu_pair<QTA, QTB, 2><<<grid, 64, 0, stream>>>(wa, wb, x, yq, K, N, T, swap_gu);
        else              detail::k_hip_wmma_ffn_gu_pair<QTA, QTB, 4><<<grid, 128, 0, stream>>>(wa, wb, x, yq, K, N, T, swap_gu);
        return hipGetLastError() == hipSuccess;
    };
    const int key = (qt_a << 8) | qt_b;
    switch (key) {
        case (10 << 8) | 17: return launch.template operator()<10, 17>();
        case (10 << 8) | 18: return launch.template operator()<10, 18>();
        case (10 << 8) | 21: return launch.template operator()<10, 21>();
        case (10 << 8) | 22: return launch.template operator()<10, 22>();
        case (10 << 8) | 29: return launch.template operator()<10, 29>();
        case (11 << 8) | 16: return launch.template operator()<11, 16>();
        case (11 << 8) | 17: return launch.template operator()<11, 17>();
        case (11 << 8) | 18: return launch.template operator()<11, 18>();
        case (11 << 8) | 22: return launch.template operator()<11, 22>();
        case (16 << 8) | 17: return launch.template operator()<16, 17>();
        case (16 << 8) | 22: return launch.template operator()<16, 22>();
        case (17 << 8) | 17: return launch.template operator()<17, 17>();
        case (17 << 8) | 18: return launch.template operator()<17, 18>();
        case (17 << 8) | 21: return launch.template operator()<17, 21>();
        case (17 << 8) | 22: return launch.template operator()<17, 22>();
        case (18 << 8) | 18: return launch.template operator()<18, 18>();
        case (18 << 8) | 19: return launch.template operator()<18, 19>();
        case (18 << 8) | 22: return launch.template operator()<18, 22>();
        case (21 << 8) | 22: return launch.template operator()<21, 22>();
        case (22 << 8) | 22: return launch.template operator()<22, 22>();
        default: return false;
    }
}

// V11-C1: Single-stream fused Q4_K draft QKV (dl.wq + dl.wk + dl.wv in 1 grid launch).
inline bool dispatch_fused_draft_qkv_q4k(
    const void* Wq, float* Yq, int Nq,
    const void* Wk, float* Yk, int Nk,
    const void* Wv, float* Yv, int Nv,
    const void* X_q8_1, int K, int T, int nw, hipStream_t stream) {
    if (!Wq || !Wk || !Wv || !X_q8_1 || T <= 0 || T > 16 || (K & 255) != 0) return false;
    const auto* wq = static_cast<const uint8_t*>(Wq);
    const auto* wk = static_cast<const uint8_t*>(Wk);
    const auto* wv = static_cast<const uint8_t*>(Wv);
    const auto* x  = static_cast<const detail::Q81Block*>(X_q8_1);
    const bool use_nw2 = (nw == 2);
    const int bn = use_nw2 ? 32 : 64;
    const unsigned grid_x = static_cast<unsigned>(((Nq + bn - 1) / bn) + ((Nk + bn - 1) / bn) + ((Nv + bn - 1) / bn));
    if (use_nw2) {
        detail::k_hip_wmma_qkv_q4k<2><<<grid_x, 64, 0, stream>>>(wq, Yq, Nq, wk, Yk, Nk, wv, Yv, Nv, x, K, T);
    } else {
        detail::k_hip_wmma_qkv_q4k<4><<<grid_x, 128, 0, stream>>>(wq, Yq, Nq, wk, Yk, Nk, wv, Yv, Nv, x, K, T);
    }
    return hipGetLastError() == hipSuccess;
}

// V11-C2: Single-stream fused Q4_K draft FFN gate+up+SwiGLU+Q8_1 (all 5 draft layers).
inline bool dispatch_fused_ffn_gu_q4k_swiglu_q8(
    const void* W_gate, const void* W_up,
    const void* X_q8_1, void* out_q8_1,
    int K, int N, int T, hipStream_t stream) {
    if (!W_gate || !W_up || !X_q8_1 || !out_q8_1 || T <= 0 || T > 16 || (K & 255) != 0 || (N & 31) != 0) return false;
    const dim3 grid(static_cast<unsigned>((N + 63) / 64));
    detail::k_hip_wmma_ffn_gu_q4k_swiglu_q8<<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate),
        static_cast<const uint8_t*>(W_up),
        static_cast<const detail::Q81Block*>(X_q8_1),
        static_cast<detail::Q81Block*>(out_q8_1),
        K, N, T);
    return hipGetLastError() == hipSuccess;
}

inline bool dispatch_ffn_up_swiglu_q8(
    int qt_up, const void* W_up, const void* X_q8_1,
    float* gate_f32, void* out_q8_1,
    int K, int N, int T, hipStream_t stream) {
    if (!W_up || !X_q8_1 || !gate_f32 || !out_q8_1 || K <= 0 || N <= 0 || T <= 0 || T > 32) return false;
    if ((K & 255) != 0 || (N & 31) != 0 || N <= 6656) return false;
    const auto* w = static_cast<const uint8_t*>(W_up);
    const auto* x = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* yq = static_cast<detail::Q81Block*>(out_q8_1);
    const bool use_tp2 = (T > 16);
    const dim3 grid(static_cast<unsigned>(use_tp2 ? ((N + 31) / 32) : ((N + 63) / 64)));
    const bool use_i5 = (T <= 5);
    auto launch = [&]<int QT>() -> bool {
        if (use_tp2)      detail::k_hip_wmma_q256_tp2<QT, false, false, true><<<grid, 128, 0, stream>>>(w, x, gate_f32, K, N, T, 0, 1, yq);
        else if (use_i5)  detail::k_hip_wmma_q256<QT, 1, 4, false, false, 5, true><<<grid, 128, 0, stream>>>(w, x, gate_f32, K, N, T, 0, 1, yq);
        else              detail::k_hip_wmma_q256<QT, 1, 4, false, false, 8, true><<<grid, 128, 0, stream>>>(w, x, gate_f32, K, N, T, 0, 1, yq);
        return hipGetLastError() == hipSuccess;
    };
    switch (qt_up) {
        case 10: return launch.template operator()<10>();
        case 11: return launch.template operator()<11>();
        case 12: return launch.template operator()<12>();
        case 13: return launch.template operator()<13>();
        case 14: return launch.template operator()<14>();
        case 16: return launch.template operator()<16>();
        case 17: return launch.template operator()<17>();
        case 18: return launch.template operator()<18>();
        case 19: return launch.template operator()<19>();
        case 21: return launch.template operator()<21>();
        case 22: return launch.template operator()<22>();
        case 23: return launch.template operator()<23>();
        case 29: return launch.template operator()<29>();
        case 40:
            if (use_tp2) return false;
            if (use_i5) detail::k_hip_wmma_q64<40, 1, 4, false, false, 5, true><<<grid, 128, 0, stream>>>(w, x, gate_f32, K, N, T, 0, 1, yq);
            else        detail::k_hip_wmma_q64<40, 1, 4, false, false, 8, true><<<grid, 128, 0, stream>>>(w, x, gate_f32, K, N, T, 0, 1, yq);
            return hipGetLastError() == hipSuccess;
        case 42:
            if (use_tp2) return false;
            if (use_i5) detail::k_hip_wmma_q64<42, 1, 4, false, false, 5, true><<<grid, 128, 0, stream>>>(w, x, gate_f32, K, N, T, 0, 1, yq);
            else        detail::k_hip_wmma_q64<42, 1, 4, false, false, 8, true><<<grid, 128, 0, stream>>>(w, x, gate_f32, K, N, T, 0, 1, yq);
            return hipGetLastError() == hipSuccess;
        case 50: return launch.template operator()<50>();
        case 51: return launch.template operator()<51>();
        case 52: return launch.template operator()<52>();
        case 53: return launch.template operator()<53>();
        default: return false;
    }
}

inline bool dispatch_ffn_swiglu_int8(
    int qt_gate, const void* W_gate,
    int qt_up,   const void* W_up,
    const void* X_q8_1, float* Y_act,
    int K, int N, int T, hipStream_t stream) {
    if (!supports_int8_qtype(qt_gate) || !supports_int8_qtype(qt_up)) return false;
    return dispatch_int8_ex<false>(qt_gate, W_gate, X_q8_1, Y_act, K, N, T, stream) &&
           dispatch_int8_ex<true>(qt_up, W_up, X_q8_1, Y_act, K, N, T, stream);
}

inline bool gemm_bf16(
    const __hip_bfloat16* A, const __hip_bfloat16* B, float* C,
    int M, int N, int K, int ldc, float alpha, hipStream_t stream,
    bool has_wmma = true) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return false;
    const auto* a16 = reinterpret_cast<const uint16_t*>(A);
    const auto* b16 = reinterpret_cast<const uint16_t*>(B);
    if (has_wmma) {
        if (M <= 16) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            detail::k_hip_wmma_dense_smallm<true, 1><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            return hipGetLastError() == hipSuccess;
        }
        if (M <= 32) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            detail::k_hip_wmma_dense_smallm<true, 2><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            return hipGetLastError() == hipSuccess;
        }
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_wmma_dense_64x64<true><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
        return hipGetLastError() == hipSuccess;
    }
    if (M <= 4) {
        detail::k_hip_dense_gemv_w32<2, 4><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else if (M <= 8) {
        detail::k_hip_dense_gemv_w32<2, 8><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_dense_tiled_gemm<2><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    }
    return hipGetLastError() == hipSuccess;
}

inline bool gemm_f16(
    const __half* A, const __half* B, float* C,
    int M, int N, int K, int ldc, float alpha, hipStream_t stream,
    bool has_wmma = true) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return false;
    const auto* a16 = reinterpret_cast<const uint16_t*>(A);
    const auto* b16 = reinterpret_cast<const uint16_t*>(B);
    if (has_wmma) {
        if (M <= 16) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            detail::k_hip_wmma_dense_smallm<false, 1><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            return hipGetLastError() == hipSuccess;
        }
        if (M <= 32) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            detail::k_hip_wmma_dense_smallm<false, 2><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            return hipGetLastError() == hipSuccess;
        }
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_wmma_dense_64x64<false><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
        return hipGetLastError() == hipSuccess;
    }
    if (M <= 4) {
        detail::k_hip_dense_gemv_w32<1, 4><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else if (M <= 8) {
        detail::k_hip_dense_gemv_w32<1, 8><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_dense_tiled_gemm<1><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    }
    return hipGetLastError() == hipSuccess;
}

inline bool gemm_f32(
    const float* A, const float* B, float* C,
    int M, int N, int K, int ldc, float alpha, hipStream_t stream) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return false;
    if (M <= 4) {
        detail::k_hip_dense_gemv_w32<0, 4><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else if (M <= 8) {
        detail::k_hip_dense_gemv_w32<0, 8><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_dense_tiled_gemm<0><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::glimmer::hip_wmma
