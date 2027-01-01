#pragma once
// engine/src/glimmer/glimmer_volta_sm70.cuh
// Clean-room MIT NVIDIA Volta (sm_70, Tesla V100 / TITAN V) FP16 Tensor Core kernels
// for Muse-Glimmer 1.5:
//   1. Exact int8/quant -> FP16 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 verify kernel
//      (T = 4..16) covering Q6_K (14), Q5_K (13), Q8_0 (8), NVFP4 (40), and unpacked Q4_K (12):
//        - Converts decoded integer quants and Q8_1 activations to exact FP16 via 4-instruction
//          0x6400 exponent-bias packing (zero I2F stalls, exact integer sums < 2^24 in FP32).
//        - 32 rows x 16 tokens x 128 K/stage, 4 warps (2N x 2K), 15.25 KiB SMEM (up to 6 CTAs/SM).
//   2. 4P+8C (384 threads, 72 KiB opt-in SMEM) double-buffered FP16 WMMA prefill kernel
//      (T >= 17) with PTX named barriers (bar.arrive / bar.sync) fusing weight dequantization
//      and FP32->FP16 activation conversion directly into the SMEM ring (zero HBM panel write).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors

#include "glimmer_tc16.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::glimmer::volta70 {

inline bool is_volta_sm70(int sm_major, int sm_minor) noexcept {
    return sm_major == 7 && sm_minor == 0;
}

inline bool i8h_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_VOLTA_I8H");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

inline bool hmma4p8c_enabled() noexcept {
    // Rejected as default-ON on dense Muse-Glimmer after real Tesla V100-SXM2-32GB A/B:
    // 256 MiB full-panel CUBLAS_GEMM_DEFAULT_TENSOR_OP beats 4P+8C WMMA by +58.3% on short PP
    // (160.1 vs 101.1 tok/s on UD-Q6_K_XL) and +13.7% on 1.1K PP (966.9 vs 850.2 tok/s).
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_VOLTA_HMMA4P8C");
        return (v != nullptr && v[0] == '1' && v[1] == '\0');
    }();
    return on;
}

inline int hmma4p8c_max_t() noexcept {
    static const int max_t = [] {
        const char* v = std::getenv("GLIMMER_VOLTA_HMMA4P8C_MAX_T");
        if (v != nullptr && v[0] != '\0') {
            const int parsed = std::atoi(v);
            if (parsed >= 0) return parsed;
        }
        return 128; // Fused SMEM beats HBM dequant+cuBLAS on short/medium prompts; A/B tunable on V100.
    }();
    return max_t;
}

inline bool supports_qtype(int qtype) noexcept {
    switch (qtype) {
        case 8:  // Q8_0
        case 12: // Q4_K
        case 13: // Q5_K
        case 14: // Q6_K
        case 40: // NVFP4
            return true;
        default:
            return false;
    }
}

namespace detail {

struct __align__(4) Q81BlkV70 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlkV70) == 36, "Q81BlkV70 must be 36 bytes");

__device__ __forceinline__ uint16_t ld_u16_v70(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t ld_u32_v70(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const auto* h = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
    }
    return static_cast<uint32_t>(__ldg(p)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ void decode_k4_sm_v70(const uint8_t* sc, int b, float& s, float& m) {
    if (b < 4) {
        s = static_cast<float>(__ldg(sc + b) & 63u);
        m = static_cast<float>(__ldg(sc + b + 4) & 63u);
    } else {
        s = static_cast<float>((__ldg(sc + b + 4) & 0x0Fu) | ((__ldg(sc + b - 4) >> 6) << 4));
        m = static_cast<float>((__ldg(sc + b + 4) >> 4) | ((__ldg(sc + b) >> 6) << 4));
    }
}

// Four signed int8 bytes -> four exact FP16 values: (x + 128) + 1024 - 1152 = x.
__device__ __forceinline__ uint2 i8_to_h4_v70(uint32_t w) {
    const uint32_t c = w ^ 0x80808080u;
    const uint32_t lo = __byte_perm(c, 0x64646464u, 0x5140);
    const uint32_t hi = __byte_perm(c, 0x64646464u, 0x7362);
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&lo), m);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&hi), m);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&l),
                      *reinterpret_cast<const uint32_t*>(&h));
}

// Four unsigned uint8 bytes [0..255] -> four exact FP16 values shifted by -bias_sub (1024.0f or 1056.0f).
__device__ __forceinline__ uint2 u8_to_h4_v70(uint32_t u, float bias_sub) {
    const uint32_t lo = __byte_perm(u, 0x64646464u, 0x5140);
    const uint32_t hi = __byte_perm(u, 0x64646464u, 0x7362);
    const __half2 m = __floats2half2_rn(bias_sub, bias_sub);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&lo), m);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&hi), m);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&l),
                      *reinterpret_cast<const uint32_t*>(&h));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void mma_m8n8k4_v70(float (&d)[8], uint2 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void bar_arrive_v70(int id, int count) {
    asm volatile("bar.arrive %0, %1;" : : "r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ void bar_sync_v70(int id, int count) {
    asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(count) : "memory");
}
#endif

// ---- 1. Exact Volta m8n8k4 Verify Kernel (T = 4..16, BN = 32, KS = 128, 4 warps = 128 threads) ----

constexpr int kV70_BN  = 32;
constexpr int kV70_BM  = 16;
constexpr int kV70_KS  = 128;
constexpr int kV70_LDH = 136; // 128 + 8 halves bank-conflict pad

template <int QT>
__device__ __forceinline__ void decode_sub32_to_smem_v70(
    const uint8_t* __restrict__ row_ptr, int st, int wp, bool row_ok,
    float nvfp4_scale, __half* __restrict__ dst_h, float4* __restrict__ dst_rc) {
    uint2* dst2 = reinterpret_cast<uint2*>(dst_h);
    if (!row_ok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) dst2[k] = make_uint2(0u, 0u);
        *dst_rc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    if constexpr (QT == 8) {
        // Q8_0: 34 B per 32 vals (fp16 d + 32 int8 qs)
        const uint8_t* blk = row_ptr + static_cast<size_t>(st * 4 + wp) * 34u;
        const float d = __half2float(__ushort_as_half(ld_u16_v70(blk)));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst2[k] = i8_to_h4_v70(ld_u32_v70(blk + 2 + k * 4));
        }
        *dst_rc = make_float4(d, 0.0f, 1.0f, 0.0f);
    } else if constexpr (QT == 12) {
        // Q4_K: 144 B per 256 vals (2 stages/super-block -> sb = st >> 1, sub = (st & 1)*4 + wp)
        const int sb = st >> 1;
        const int sub = ((st & 1) << 2) + wp;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 144u;
        const float d = __half2float(__ushort_as_half(ld_u16_v70(blk)));
        const float dmin = __half2float(__ushort_as_half(ld_u16_v70(blk + 2)));
        float sc = 0.0f, mn = 0.0f;
        decode_k4_sm_v70(blk + 4, sub, sc, mn);
        const int g = sub >> 1;
        const int hi = sub & 1;
        const uint8_t* qs = blk + 16 + g * 32;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t raw = ld_u32_v70(qs + k * 4);
            const uint32_t nib = hi ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
            dst2[k] = u8_to_h4_v70(nib, 1024.0f);
        }
        *dst_rc = make_float4(d * sc, dmin * mn, 1.0f, 0.0f);
    } else if constexpr (QT == 13) {
        // Q5_K: 176 B per 256 vals (fp16 d, fp16 dmin, 12B sc, 32B qh, 128B qs)
        const int sb = st >> 1;
        const int sub = ((st & 1) << 2) + wp;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 176u;
        const float d = __half2float(__ushort_as_half(ld_u16_v70(blk)));
        const float dmin = __half2float(__ushort_as_half(ld_u16_v70(blk + 2)));
        float sc = 0.0f, mn = 0.0f;
        decode_k4_sm_v70(blk + 4, sub, sc, mn);
        const int g = sub >> 1;
        const int hi = sub & 1;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + g * 32;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t raw = ld_u32_v70(qs + k * 4);
            const uint32_t lo4 = hi ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
            const uint32_t hi4 = ((ld_u32_v70(qh + k * 4) >> sub) & 0x01010101u) << 4;
            dst2[k] = u8_to_h4_v70(lo4 | hi4, 1024.0f);
        }
        *dst_rc = make_float4(d * sc, dmin * mn, 1.0f, 0.0f);
    } else if constexpr (QT == 14) {
        // Q6_K: 210 B per 256 vals (128B ql, 64B qh, 16B int8 sc, fp16 d)
        const int sb = st >> 1;
        const int sub = ((st & 1) << 2) + wp;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 210u;
        const int half = sub >> 2;
        const int qp = sub & 3;
        const uint8_t* ql = blk + half * 64 + (qp & 1) * 32;
        const uint8_t* qh = blk + 128 + half * 32;
        const int ql_sh = (qp & 2) ? 4 : 0;
        const int qh_sh = qp * 2;
        const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = __half2float(__ushort_as_half(ld_u16_v70(blk + 208)));
        const float s0 = static_cast<float>(__ldg(sc + 2 * sub));
        const float s1 = static_cast<float>(__ldg(sc + 2 * sub + 1));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t l4 = (ld_u32_v70(ql + k * 4) >> ql_sh) & 0x0F0F0F0Fu;
            const uint32_t h4 = ((ld_u32_v70(qh + k * 4) >> qh_sh) & 0x03030303u) << 4;
            // Subtract 1056.0f = 1024.0f + 32.0f -> exact signed [-32..31] in FP16!
            dst2[k] = u8_to_h4_v70(l4 | h4, 1056.0f);
        }
        *dst_rc = make_float4(s0, s1, d, 0.0f);
    } else if constexpr (QT == 40) {
        // NVFP4: 36 B per 64 vals (4B UE4M3 scales + 32B E2M1 split-half nibbles)
        // 128 vals/stage = 2 blocks of 64; wp in 0..3 -> blk_idx = st*2 + (wp >> 1), sub_pair = (wp & 1)*2
        const int b64 = st * 2 + (wp >> 1);
        const int s_base = (wp & 1) * 2;
        const uint8_t* blk = row_ptr + static_cast<size_t>(b64) * 36u;
        const float s0 = tc16::nvfp4_ue4m3_half(__ldg(blk + s_base));
        const float s1 = tc16::nvfp4_ue4m3_half(__ldg(blk + s_base + 1));
        const uint8_t* qs0 = blk + 4 + s_base * 8;
        const uint8_t* qs1 = qs0 + 8;
        const uint32_t r0 = ld_u32_v70(qs0 + 0);
        const uint32_t r1 = ld_u32_v70(qs0 + 4);
        const uint32_t r2 = ld_u32_v70(qs1 + 0);
        const uint32_t r3 = ld_u32_v70(qs1 + 4);
        dst2[0] = i8_to_h4_v70(tc16::unpack_e2m1x2_4(r0, false));
        dst2[1] = i8_to_h4_v70(tc16::unpack_e2m1x2_4(r1, false));
        dst2[2] = i8_to_h4_v70(tc16::unpack_e2m1x2_4(r0, true));
        dst2[3] = i8_to_h4_v70(tc16::unpack_e2m1x2_4(r1, true));
        dst2[4] = i8_to_h4_v70(tc16::unpack_e2m1x2_4(r2, false));
        dst2[5] = i8_to_h4_v70(tc16::unpack_e2m1x2_4(r3, false));
        dst2[6] = i8_to_h4_v70(tc16::unpack_e2m1x2_4(r2, true));
        dst2[7] = i8_to_h4_v70(tc16::unpack_e2m1x2_4(r3, true));
        *dst_rc = make_float4(s0, s1, nvfp4_scale, 0.0f);
    }
}

template <int QT>
__global__ void __launch_bounds__(128, 4)
k_volta_i8h_m884_t16(const uint8_t* __restrict__ weights,
                     const Q81BlkV70* __restrict__ x_q81,
                     float* __restrict__ y_f32,
                     int K, int N, int T, float nvfp4_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    constexpr bool kTwoScale = (QT == 14 || QT == 40);
    constexpr bool kHasMin   = (QT == 12 || QT == 13);

    __shared__ alignas(16) __half s_w[kV70_BN * kV70_LDH];
    __shared__ alignas(16) __half s_a[kV70_BM * kV70_LDH];
    __shared__ alignas(16) float4 s_r[kV70_BN * 4];
    __shared__ alignas(8)  float2 s_ad[kV70_BM * 4]; // {d_x, s_x}

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int row_base = static_cast<int>(blockIdx.x) * kV70_BN;
    const int ns = K / kV70_KS;
    const int nb32 = K >> 5;

    size_t row_bytes = 0;
    if constexpr (QT == 8)       row_bytes = static_cast<size_t>(K >> 5) * 34u;
    else if constexpr (QT == 12) row_bytes = static_cast<size_t>(K >> 8) * 144u;
    else if constexpr (QT == 13) row_bytes = static_cast<size_t>(K >> 8) * 176u;
    else if constexpr (QT == 14) row_bytes = static_cast<size_t>(K >> 8) * 210u;
    else if constexpr (QT == 40) row_bytes = static_cast<size_t>(K >> 6) * 36u;

    const int wr = tid >> 2; // 0..31
    const int wp = tid & 3;  // 0..3
    const int g_wr = row_base + wr;
    const bool wr_ok = (g_wr < N);
    const uint8_t* w_row_ptr = wr_ok ? (weights + static_cast<size_t>(g_wr) * row_bytes) : weights;

    const int atok = tid >> 2; // 0..15 for tid < 64
    const int awp  = tid & 3;  // 0..3
    const bool a_active = (tid < 64);

    auto stage_act = [&](int st) {
        if (!a_active) return;
        uint2* dst2 = reinterpret_cast<uint2*>(s_a + atok * kV70_LDH + awp * 32);
        if (atok < T) {
            const Q81BlkV70& xb = x_q81[static_cast<size_t>(atok) * nb32 + st * 4 + awp];
            const float dx = __low2float(__ldg(&xb.ds));
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(xb.qs);
            int32_t qsum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t v = __ldg(xp + k);
                dst2[k] = i8_to_h4_v70(v);
                if constexpr (kHasMin) qsum = __dp4a(0x01010101, static_cast<int32_t>(v), qsum);
            }
            s_ad[atok * 4 + awp] = make_float2(dx, kHasMin ? (dx * static_cast<float>(qsum)) : 0.0f);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) dst2[k] = make_uint2(0u, 0u);
            s_ad[atok * 4 + awp] = make_float2(0.0f, 0.0f);
        }
    };

    // Warp tile mapping: warp_n = warp & 1 (16 rows each), warp_k = warp >> 1 (2 sub-blocks of 32 each).
    const int warp_n = warp & 1;
    const int warp_k = warp >> 1;
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3;
    const int hh = lane >> 4;
    const int r0 = 16 * warp_n + 8 * (qp & 1);
    const int c0 = 8 * (qp >> 1);
    const __half* const a_row = s_w + (r0 + tl) * kV70_LDH;
    const __half* const b_col = s_a + (c0 + tl) * kV70_LDH;

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (int st = 0; st < ns; ++st) {
        decode_sub32_to_smem_v70<QT>(
            w_row_ptr, st, wp, wr_ok, nvfp4_scale,
            s_w + wr * kV70_LDH + wp * 32,
            &s_r[wr * 4 + wp]);
        stage_act(st);
        __syncthreads();

#pragma unroll
        for (int b_it = 0; b_it < 2; ++b_it) {
            const int blk = warp_k * 2 + b_it;
            float p0[8], p1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { p0[i] = 0.0f; p1[i] = 0.0f; }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int k = blk * 32 + kk * 4;
                const uint2 a = *reinterpret_cast<const uint2*>(a_row + k);
                const uint2 b = *reinterpret_cast<const uint2*>(b_col + k);
                if constexpr (kTwoScale) {
                    if (kk >= 4) mma_m8n8k4_v70(p1, a, b);
                    else         mma_m8n8k4_v70(p0, a, b);
                } else {
                    mma_m8n8k4_v70(p0, a, b);
                }
            }
            float2 ad[4];
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                const int col = c0 + ((cc & 2) << 1) + (gg & 2) + (cc & 1);
                ad[cc] = s_ad[col * 4 + blk];
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = r0 + (gg & 1) + 2 * rr + 4 * hh;
                const float4 rc = s_r[row * 4 + blk];
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    const int i = (cc & 1) | (rr << 1) | ((cc & 2) << 1);
                    if constexpr (kTwoScale) {
                        const float t = fmaf(p1[i], rc.y, p0[i] * rc.x);
                        acc[i] = fmaf(t, rc.z * ad[cc].x, acc[i]);
                    } else if constexpr (kHasMin) {
                        acc[i] = fmaf(p0[i], rc.x * ad[cc].x, fmaf(-rc.y, ad[cc].y, acc[i]));
                    } else {
                        acc[i] = fmaf(p0[i], rc.x * ad[cc].x, acc[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Cross-K-warp reduction (warp_k == 1 -> warp_k == 0) using s_w (now free: 8.7 KiB >> 2.2 KiB).
    float* const F = reinterpret_cast<float*>(s_w);
    if (warp_k == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = r0 + (gg & 1) + (i & 2) + 4 * hh;
            const int col = c0 + (i & 4) + (gg & 2) + (i & 1);
            F[row * 17 + col] = acc[i];
        }
    }
    __syncthreads();
    if (warp_k == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = r0 + (gg & 1) + (i & 2) + 4 * hh;
            const int col = c0 + (i & 4) + (gg & 2) + (i & 1);
            const int gr = row_base + row;
            if (gr < N && col < T) {
                y_f32[static_cast<size_t>(col) * N + gr] = acc[i] + F[row * 17 + col];
            }
        }
    }
#else
    (void)weights; (void)x_q81; (void)y_f32; (void)K; (void)N; (void)T; (void)nvfp4_scale;
#endif
}

// ---- 2. Volta 4P+8C 72 KiB Opt-In SMEM Double-Buffered FP16 WMMA Prefill (T >= 17) ----
// Tile: BN=128 weight rows x BM=128 tokens x KS=64 per stage; 8 consumer + 4 producer warps.

constexpr int k4P_BN = 128;
constexpr int k4P_BM = 128;
constexpr int k4P_KS = 64;
constexpr int k4P_LD = 72; // 64 + 8 halves pad
constexpr int k4P_NT = 384;
constexpr size_t k4P_StageActElems = static_cast<size_t>(k4P_BM) * k4P_LD;
constexpr size_t k4P_StageWgtElems = static_cast<size_t>(k4P_BN) * k4P_LD;
constexpr size_t k4P_SmemBytes = 2u * (k4P_StageActElems + k4P_StageWgtElems) * sizeof(__half); // 73,728 B <= 96 KiB

template <int QT>
__device__ __forceinline__ void dequant64_to_f16_v70(
    const uint8_t* __restrict__ row_ptr, int st, bool row_ok, float nvfp4_scale, __half* __restrict__ dst) {
    __half2* dst2 = reinterpret_cast<__half2*>(dst);
    if (!row_ok) {
        const __half2 z = __float2half2_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 32; ++i) dst2[i] = z;
        return;
    }
    if constexpr (QT == 8) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(st * 2 + h) * 34u;
            const float d = __half2float(__ushort_as_half(ld_u16_v70(blk)));
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t q4 = ld_u32_v70(blk + 2 + k * 4);
                const float v0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * d;
                const float v1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * d;
                const float v2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * d;
                const float v3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * d;
                dst2[h * 16 + k * 2 + 0] = __float22half2_rn(make_float2(v0, v1));
                dst2[h * 16 + k * 2 + 1] = __float22half2_rn(make_float2(v2, v3));
            }
        }
    } else if constexpr (QT == 12) {
        const int sb = st >> 2;
        const int g = st & 3;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 144u;
        const float d = __half2float(__ushort_as_half(ld_u16_v70(blk)));
        const float dmin = __half2float(__ushort_as_half(ld_u16_v70(blk + 2)));
        float s0 = 0.0f, m0 = 0.0f, s1 = 0.0f, m1 = 0.0f;
        decode_k4_sm_v70(blk + 4, 2 * g + 0, s0, m0);
        decode_k4_sm_v70(blk + 4, 2 * g + 1, s1, m1);
        const float d0 = d * s0, mn0 = dmin * m0;
        const float d1 = d * s1, mn1 = dmin * m1;
        const uint8_t* qs = blk + 16 + g * 32;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t raw = ld_u32_v70(qs + k * 4);
            const float a0 = fmaf(d0, static_cast<float>(raw & 0xFu), -mn0);
            const float a1 = fmaf(d0, static_cast<float>((raw >> 8) & 0xFu), -mn0);
            const float a2 = fmaf(d0, static_cast<float>((raw >> 16) & 0xFu), -mn0);
            const float a3 = fmaf(d0, static_cast<float>((raw >> 24) & 0xFu), -mn0);
            dst2[k * 2 + 0] = __float22half2_rn(make_float2(a0, a1));
            dst2[k * 2 + 1] = __float22half2_rn(make_float2(a2, a3));
            const float b0 = fmaf(d1, static_cast<float>((raw >> 4) & 0xFu), -mn1);
            const float b1 = fmaf(d1, static_cast<float>((raw >> 12) & 0xFu), -mn1);
            const float b2 = fmaf(d1, static_cast<float>((raw >> 20) & 0xFu), -mn1);
            const float b3 = fmaf(d1, static_cast<float>((raw >> 28) & 0xFu), -mn1);
            dst2[16 + k * 2 + 0] = __float22half2_rn(make_float2(b0, b1));
            dst2[16 + k * 2 + 1] = __float22half2_rn(make_float2(b2, b3));
        }
    } else if constexpr (QT == 13) {
        const int sb = st >> 2;
        const int g = st & 3;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 176u;
        const float d = __half2float(__ushort_as_half(ld_u16_v70(blk)));
        const float dmin = __half2float(__ushort_as_half(ld_u16_v70(blk + 2)));
        float s0 = 0.0f, m0 = 0.0f, s1 = 0.0f, m1 = 0.0f;
        decode_k4_sm_v70(blk + 4, 2 * g + 0, s0, m0);
        decode_k4_sm_v70(blk + 4, 2 * g + 1, s1, m1);
        const float d0 = d * s0, mn0 = dmin * m0;
        const float d1 = d * s1, mn1 = dmin * m1;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + g * 32;
        const int sh0 = 2 * g;
        const int sh1 = 2 * g + 1;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t raw = ld_u32_v70(qs + k * 4);
            const uint32_t hw  = ld_u32_v70(qh + k * 4);
            const uint32_t lo = (raw & 0x0F0F0F0Fu) | (((hw >> sh0) & 0x01010101u) << 4);
            const uint32_t hi = ((raw >> 4) & 0x0F0F0F0Fu) | (((hw >> sh1) & 0x01010101u) << 4);
            dst2[k * 2 + 0] = __float22half2_rn(make_float2(
                fmaf(d0, static_cast<float>(lo & 0xFFu), -mn0),
                fmaf(d0, static_cast<float>((lo >> 8) & 0xFFu), -mn0)));
            dst2[k * 2 + 1] = __float22half2_rn(make_float2(
                fmaf(d0, static_cast<float>((lo >> 16) & 0xFFu), -mn0),
                fmaf(d0, static_cast<float>((lo >> 24) & 0xFFu), -mn0)));
            dst2[16 + k * 2 + 0] = __float22half2_rn(make_float2(
                fmaf(d1, static_cast<float>(hi & 0xFFu), -mn1),
                fmaf(d1, static_cast<float>((hi >> 8) & 0xFFu), -mn1)));
            dst2[16 + k * 2 + 1] = __float22half2_rn(make_float2(
                fmaf(d1, static_cast<float>((hi >> 16) & 0xFFu), -mn1),
                fmaf(d1, static_cast<float>((hi >> 24) & 0xFFu), -mn1)));
        }
    } else if constexpr (QT == 14) {
        const int sb = st >> 2;
        const int g = st & 3; // 0..3 -> half = g>>1, qp_base = (g&1)*2
        const int half = g >> 1;
        const int hi_ql = (g & 1) ? 4 : 0;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 210u;
        const uint8_t* ql0 = blk + half * 64;
        const uint8_t* ql1 = ql0 + 32;
        const uint8_t* qh  = blk + 128 + half * 32;
        const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = __half2float(__ushort_as_half(ld_u16_v70(blk + 208)));
        const int sub0 = g * 2;
        const int qh_sh0 = (g & 1) * 4;
        const int qh_sh1 = qh_sh0 + 2;
        const float ds0 = d * static_cast<float>(__ldg(sc + sub0 * 2 + 0));
        const float ds1 = d * static_cast<float>(__ldg(sc + sub0 * 2 + 1));
        const float ds2 = d * static_cast<float>(__ldg(sc + sub0 * 2 + 2));
        const float ds3 = d * static_cast<float>(__ldg(sc + sub0 * 2 + 3));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float s_a = (k < 4) ? ds0 : ds1;
            const float s_b = (k < 4) ? ds2 : ds3;
            const uint32_t l0 = (ld_u32_v70(ql0 + k * 4) >> hi_ql) & 0x0F0F0F0Fu;
            const uint32_t l1 = (ld_u32_v70(ql1 + k * 4) >> hi_ql) & 0x0F0F0F0Fu;
            const uint32_t hw = ld_u32_v70(qh + k * 4);
            const uint32_t q0 = l0 | (((hw >> qh_sh0) & 0x03030303u) << 4);
            const uint32_t q1 = l1 | (((hw >> qh_sh1) & 0x03030303u) << 4);
            dst2[k * 2 + 0] = __float22half2_rn(make_float2(
                s_a * static_cast<float>(static_cast<int>(q0 & 0xFFu) - 32),
                s_a * static_cast<float>(static_cast<int>((q0 >> 8) & 0xFFu) - 32)));
            dst2[k * 2 + 1] = __float22half2_rn(make_float2(
                s_a * static_cast<float>(static_cast<int>((q0 >> 16) & 0xFFu) - 32),
                s_a * static_cast<float>(static_cast<int>((q0 >> 24) & 0xFFu) - 32)));
            dst2[16 + k * 2 + 0] = __float22half2_rn(make_float2(
                s_b * static_cast<float>(static_cast<int>(q1 & 0xFFu) - 32),
                s_b * static_cast<float>(static_cast<int>((q1 >> 8) & 0xFFu) - 32)));
            dst2[16 + k * 2 + 1] = __float22half2_rn(make_float2(
                s_b * static_cast<float>(static_cast<int>((q1 >> 16) & 0xFFu) - 32),
                s_b * static_cast<float>(static_cast<int>((q1 >> 24) & 0xFFu) - 32)));
        }
    } else if constexpr (QT == 40) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(st) * 36u;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float sc = tc16::nvfp4_ue4m3_half(__ldg(blk + s)) * nvfp4_scale;
            const uint8_t* qs = blk + 4 + s * 8;
            const uint32_t r0 = ld_u32_v70(qs + 0);
            const uint32_t r1 = ld_u32_v70(qs + 4);
            const uint32_t q[4] = {
                tc16::unpack_e2m1x2_4(r0, false),
                tc16::unpack_e2m1x2_4(r1, false),
                tc16::unpack_e2m1x2_4(r0, true),
                tc16::unpack_e2m1x2_4(r1, true),
            };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w4 = q[k];
                dst2[s * 8 + k * 2 + 0] = __float22half2_rn(make_float2(
                    static_cast<float>(static_cast<int8_t>(w4 & 0xFFu)) * sc,
                    static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu)) * sc));
                dst2[s * 8 + k * 2 + 1] = __float22half2_rn(make_float2(
                    static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu)) * sc,
                    static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu)) * sc));
            }
        }
    }
}

template <int QT>
__global__ void __launch_bounds__(k4P_NT, 1)
k_volta_hmma_4p8c(const uint8_t* __restrict__ weights,
                  const float* __restrict__ x_f32,
                  float* __restrict__ y_f32,
                  int K, int N, int T, float nvfp4_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    extern __shared__ __align__(128) uint8_t smem[];
    const int row0 = static_cast<int>(blockIdx.x) * k4P_BN;
    const int tok0 = static_cast<int>(blockIdx.y) * k4P_BM;
    const int nt = min(k4P_BM, T - tok0);
    if (nt <= 0 || row0 >= N) return;

    __half* s_act[2];
    __half* s_wgt[2];
    s_act[0] = reinterpret_cast<__half*>(smem);
    s_wgt[0] = s_act[0] + k4P_StageActElems;
    s_act[1] = s_wgt[0] + k4P_StageWgtElems;
    s_wgt[1] = s_act[1] + k4P_StageActElems;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nstages = K / k4P_KS;

    size_t row_bytes = 0;
    if constexpr (QT == 8)       row_bytes = static_cast<size_t>(K >> 5) * 34u;
    else if constexpr (QT == 12) row_bytes = static_cast<size_t>(K >> 8) * 144u;
    else if constexpr (QT == 13) row_bytes = static_cast<size_t>(K >> 8) * 176u;
    else if constexpr (QT == 14) row_bytes = static_cast<size_t>(K >> 8) * 210u;
    else if constexpr (QT == 40) row_bytes = static_cast<size_t>(K >> 6) * 36u;

    if (warp >= 8) {
        // Producer warps 8..11 (128 threads): 1 thread per weight row & 1 thread per token row.
        const int ptid = tid - 256; // 0..127
        const int g_row = (row0 + ptid < N) ? (row0 + ptid) : row0;
        const bool w_ok = (row0 + ptid < N);
        const uint8_t* w_row_ptr = weights + static_cast<size_t>(g_row) * row_bytes;
        const bool a_ok = (ptid < nt);
        const float* x_row_ptr = x_f32 + static_cast<size_t>(a_ok ? (tok0 + ptid) : tok0) * static_cast<size_t>(K);

        for (int st = 0; st < nstages; ++st) {
            const int b = st & 1;
            if (st >= 2) bar_sync_v70(3 + b, k4P_NT);

            // 1) Activations: 128 tokens x 64 floats (16 float4 -> 32 half2 per producer thread).
            __half2* adst2 = reinterpret_cast<__half2*>(s_act[b] + ptid * k4P_LD);
            if (a_ok) {
                const float4* xp = reinterpret_cast<const float4*>(x_row_ptr + st * k4P_KS);
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const float4 v = __ldg(xp + q);
                    adst2[2 * q + 0] = __float22half2_rn(make_float2(v.x, v.y));
                    adst2[2 * q + 1] = __float22half2_rn(make_float2(v.z, v.w));
                }
            } else {
                const __half2 z = __float2half2_rn(0.0f);
#pragma unroll
                for (int q = 0; q < 32; ++q) adst2[q] = z;
            }

            // 2) Weights: 128 rows x 64 values directly decoded to FP16.
            dequant64_to_f16_v70<QT>(w_row_ptr, st, w_ok, nvfp4_scale, s_wgt[b] + ptid * k4P_LD);
            bar_arrive_v70(1 + b, k4P_NT);
        }
    } else {
        // Consumer warps 0..7 (256 threads): 2 row-halves (64 tokens = 4x16) x 4 col-quarters (32 rows = 2x16).
        using namespace nvcuda::wmma;
        const int wm = warp >> 2; // 0..1
        const int wn = warp & 3;  // 0..3

        fragment<accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) fill_fragment(acc[mi][ni], 0.0f);

        for (int st = 0; st < nstages; ++st) {
            const int b = st & 1;
            bar_sync_v70(1 + b, k4P_NT);

            const __half* abase = s_act[b] + (wm * 64) * k4P_LD;
            const __half* wbase = s_wgt[b] + (wn * 32) * k4P_LD;
#pragma unroll
            for (int ks = 0; ks < k4P_KS; ks += 16) {
                fragment<matrix_b, 16, 16, 16, __half, col_major> fb[2];
                load_matrix_sync(fb[0], wbase + 0 * k4P_LD + ks, k4P_LD);
                load_matrix_sync(fb[1], wbase + 16 * k4P_LD + ks, k4P_LD);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    fragment<matrix_a, 16, 16, 16, __half, row_major> fa;
                    load_matrix_sync(fa, abase + (mi * 16) * k4P_LD + ks, k4P_LD);
                    mma_sync(acc[mi][0], fa, fb[0], acc[mi][0]);
                    mma_sync(acc[mi][1], fa, fb[1], acc[mi][1]);
                }
            }
            if (st + 2 < nstages) bar_arrive_v70(3 + b, k4P_NT);
        }

        // Epilogue: 8 consumer warps reuse SMEM as 8 x (16 x 20) FP32 staging.
        bar_sync_v70(5, 256);
        constexpr int kEpLd = 20;
        float* ep_warp = reinterpret_cast<float*>(smem) + warp * (16 * kEpLd);
        for (int mi = 0; mi < 4; ++mi) {
            const int m0 = wm * 64 + mi * 16;
            if (m0 >= nt) break;
            for (int ni = 0; ni < 2; ++ni) {
                const int n0 = row0 + wn * 32 + ni * 16;
                if (n0 >= N) continue;
                store_matrix_sync(ep_warp, acc[mi][ni], kEpLd, mem_row_major);
                __syncwarp();
                for (int idx = lane; idx < 16 * 16; idx += 32) {
                    const int rm = idx >> 4;
                    const int cn = idx & 15;
                    if (m0 + rm < nt && n0 + cn < N) {
                        y_f32[static_cast<size_t>(tok0 + m0 + rm) * static_cast<size_t>(N) + (n0 + cn)] =
                            ep_warp[rm * kEpLd + cn];
                    }
                }
                __syncwarp();
            }
        }
    }
#else
    (void)weights; (void)x_f32; (void)y_f32; (void)K; (void)N; (void)T; (void)nvfp4_scale;
#endif
}

}  // namespace detail

// Verify device `dev` is sm_70 AND this binary actually contains sm_70 CUBIN/PTX code.
inline bool has_sm70_device_code(int dev) noexcept {
    static int8_t cached[64] = {};
    if (dev < 0 || dev >= 64) return false;
    if (cached[dev] != 0) return cached[dev] > 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major != 7 || prop.minor != 0) {
        cached[dev] = -1;
        return false;
    }
    cudaFuncAttributes attr{};
    const cudaError_t e = cudaFuncGetAttributes(&attr, detail::k_volta_i8h_m884_t16<8>);
    if (e != cudaSuccess) {
        cudaGetLastError();
        cached[dev] = -1;
        return false;
    }
    const bool ok = (attr.binaryVersion == 70 && attr.ptxVersion == 70);
    cached[dev] = ok ? 1 : -1;
    return ok;
}

inline bool hmma4p8c_ready(int dev) noexcept {
    static int8_t cached[64] = {};
    if (dev < 0 || dev >= 64) return false;
    if (cached[dev] != 0) return cached[dev] > 0;
    if (!has_sm70_device_code(dev)) {
        cached[dev] = -1;
        return false;
    }
    int max_optin = 0;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        static_cast<size_t>(max_optin) < detail::k4P_SmemBytes) {
        cudaGetLastError();
        cached[dev] = -1;
        return false;
    }
    auto set_optin = [](auto fn) -> bool {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess ||
            attr.binaryVersion != 70 || attr.ptxVersion != 70) {
            cudaGetLastError();
            return false;
        }
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(detail::k4P_SmemBytes)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    };
    const bool ok = set_optin(detail::k_volta_hmma_4p8c<8>) &&
                    set_optin(detail::k_volta_hmma_4p8c<12>) &&
                    set_optin(detail::k_volta_hmma_4p8c<13>) &&
                    set_optin(detail::k_volta_hmma_4p8c<14>) &&
                    set_optin(detail::k_volta_hmma_4p8c<40>);
    cached[dev] = ok ? 1 : -1;
    return ok;
}

// Launch Volta exact m8n8k4 FP16 TC verify kernel (T = 4..16).
inline bool launch_volta_i8h_m884(int dev, int qtype, const void* weights, const void* x_q8_1,
                                  float* y_f32, int K, int N, int T, float nvfp4_scale, cudaStream_t s) {
    if (!i8h_enabled() || !has_sm70_device_code(dev)) return false;
    if (!weights || !x_q8_1 || !y_f32 || K <= 0 || N <= 0 || T < 4 || T > 16) return false;
    if (qtype == 8 || qtype == 40) {
        if ((K & 127) != 0) return false;
    } else if (qtype == 12 || qtype == 13 || qtype == 14) {
        if ((K & 255) != 0) return false;
    } else {
        return false;
    }
    const unsigned grid = static_cast<unsigned>((N + detail::kV70_BN - 1) / detail::kV70_BN);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const detail::Q81BlkV70*>(x_q8_1);
    switch (qtype) {
        case 8:  detail::k_volta_i8h_m884_t16<8><<<grid, 128, 0, s>>>(w, x, y_f32, K, N, T, 1.0f); break;
        case 12: detail::k_volta_i8h_m884_t16<12><<<grid, 128, 0, s>>>(w, x, y_f32, K, N, T, 1.0f); break;
        case 13: detail::k_volta_i8h_m884_t16<13><<<grid, 128, 0, s>>>(w, x, y_f32, K, N, T, 1.0f); break;
        case 14: detail::k_volta_i8h_m884_t16<14><<<grid, 128, 0, s>>>(w, x, y_f32, K, N, T, 1.0f); break;
        case 40: detail::k_volta_i8h_m884_t16<40><<<grid, 128, 0, s>>>(w, x, y_f32, K, N, T, nvfp4_scale); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

// Launch Volta 4P+8C 72 KiB SMEM FP16 WMMA prefill kernel (T >= 17).
inline bool launch_volta_hmma_4p8c(int dev, int qtype, const void* weights, const float* x_f32,
                                   float* y_f32, int K, int N, int T, float nvfp4_scale, cudaStream_t s) {
    if (!hmma4p8c_ready(dev)) return false;
    if (!weights || !x_f32 || !y_f32 || K <= 0 || N <= 0 || T < 17) return false;
    if ((reinterpret_cast<uintptr_t>(x_f32) & 15u) != 0u) return false;
    if (qtype == 8 || qtype == 40) {
        if ((K & 63) != 0) return false;
    } else if (qtype == 12 || qtype == 13 || qtype == 14) {
        if ((K & 255) != 0) return false;
    } else {
        return false;
    }
    const dim3 grid(static_cast<unsigned>((N + detail::k4P_BN - 1) / detail::k4P_BN),
                    static_cast<unsigned>((T + detail::k4P_BM - 1) / detail::k4P_BM));
    const auto* w = static_cast<const uint8_t*>(weights);
    switch (qtype) {
        case 8:
            detail::k_volta_hmma_4p8c<8><<<grid, detail::k4P_NT, detail::k4P_SmemBytes, s>>>(
                w, x_f32, y_f32, K, N, T, 1.0f);
            break;
        case 12:
            detail::k_volta_hmma_4p8c<12><<<grid, detail::k4P_NT, detail::k4P_SmemBytes, s>>>(
                w, x_f32, y_f32, K, N, T, 1.0f);
            break;
        case 13:
            detail::k_volta_hmma_4p8c<13><<<grid, detail::k4P_NT, detail::k4P_SmemBytes, s>>>(
                w, x_f32, y_f32, K, N, T, 1.0f);
            break;
        case 14:
            detail::k_volta_hmma_4p8c<14><<<grid, detail::k4P_NT, detail::k4P_SmemBytes, s>>>(
                w, x_f32, y_f32, K, N, T, 1.0f);
            break;
        case 40:
            detail::k_volta_hmma_4p8c<40><<<grid, detail::k4P_NT, detail::k4P_SmemBytes, s>>>(
                w, x_f32, y_f32, K, N, T, nvfp4_scale);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::glimmer::volta70
