#pragma once
// engine/src/glimmer/glimmer_flash_attn_tc.cuh
// Clean-room MIT Blackwell / Ampere Tensor-Core GQA-16 & DFlash-2 GQA-4 Attention Engines.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Three standalone Tensor-Core attention kernels (head_dim = 128, sm_80..sm_121a, 0 spills):
//   1. `launch_flash_prefill_gqa16_tc`: 419-TFLOPS FP16-accum cp.async.cg + ldmatrix.x4/.trans
//      FlashAttention-2 prefill (BN=32 FP16-accum for SWA-2048; BN=64 FP32-outer-accum for Global NoPE).
//      Supports Fp16(0), Q8_0(1), Q4_1(4), NvFp4(5) KV caches + compact modulo SWA rings.
//   2. `launch_gqa16_splitk_tc`: 16:1 GQA Tensor-Core Split-K Decode & Verify (M=16 filled 100% by the
//      16 Q heads of 1 KV head even at T=1; up to 4 warps = 4 tokens/CTA at T=4..16; double-buffered
//      32-key SMEM with __ldcs streaming loads, 2^15 FP16 prob scaling + FP32 denominator).
//      Drop-in compatible with `strata::glimmer::kernels::launch_gqa_split_reduce`.
//   3. `launch_dflash_gqa4_splitk_tc`: 4:1 GQA non-causal Tensor-Core Split-K attention for the 5-layer
//      DFlash-2 drafter (4 Q heads x 4 tokens = 16 MMA rows per warp; 4 warps = 16 tokens per CTA).
//      Drop-in compatible with `strata::glimmer::kernels::launch_gqa_split_reduce`.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::fatc {

// KV cache format IDs matching strata::glimmer::kernels::KvCacheFmt.
inline constexpr int kKvFp16  = 0;
inline constexpr int kKvQ8_0  = 1;
inline constexpr int kKvQ4_1  = 4;
inline constexpr int kKvNvFp4 = 5;

inline bool available(int sm_major, int sm_minor) noexcept {
    return (sm_major > 7) || (sm_major == 7 && sm_minor >= 5);
}

inline bool supports_kv_fmt(int kv_fmt) noexcept {
    return kv_fmt == kKvFp16 || kv_fmt == kKvQ8_0 || kv_fmt == kKvQ4_1 || kv_fmt == kKvNvFp4;
}

namespace detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#define GLIMMER_FATC_SM75 1
#else
#define GLIMMER_FATC_SM75 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define GLIMMER_FATC_SM80 1
#else
#define GLIMMER_FATC_SM80 0
#endif

constexpr int kHeadDim = 128;
constexpr int kSplitTile = 32;     // keys per split-K SMEM tile
constexpr int kSplitLd = 136;      // 272 B padded FP16 row stride (conflict-free ldmatrix)
constexpr float kPScale = 32768.0f; // 2^15 FP16 probability scaling for PV MMA

__device__ __forceinline__ float neg_inf_f32() {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

__host__ __device__ __forceinline__ int sw_pow2_mask(int ring_cap) noexcept {
    if (ring_cap <= 0) return -1;
    return ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
}

__host__ __device__ __forceinline__ int sw_slot_fast(int abs_pos, int ring_cap, int sw_mask) noexcept {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return (abs_pos >= 0)
        ? static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap))
        : ((abs_pos % ring_cap) + ring_cap) % ring_cap;
}

__host__ __device__ __forceinline__ int kv8_stride(int n_kv) noexcept {
    return n_kv * kHeadDim + (n_kv * kHeadDim / 32) * 2;
}

__host__ __device__ __forceinline__ int kv_q4_1_stride(int n_kv) noexcept {
    return (n_kv * kHeadDim / 32) * 20;
}

__host__ __device__ __forceinline__ int kv_nvfp4_stride(int n_kv) noexcept {
    return (n_kv * kHeadDim / 16) * 9;
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2_sat(float lo, float hi) {
    return pack_h2(fminf(lo, 65504.0f), fminf(hi, 65504.0f));
}

__device__ __forceinline__ float nvfp4_e4m3_to_f32(uint8_t raw) {
    const uint32_t u = static_cast<uint32_t>(raw & 0x7Fu);
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t man = u & 0x7u;
    if (exp == 0u) return static_cast<float>(man) * (1.0f / 512.0f);
    return __uint_as_float(((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ float nvfp4_e2m1_deq(uint32_t nib, float half_scale) {
    const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = static_cast<float>(mag2) * half_scale;
    return (nib & 8u) ? -v : v;
}

#if GLIMMER_FATC_SM75

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_async(void* smem_dst, const void* glob_src) {
#if GLIMMER_FATC_SM80
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(smem_dst)), "l"(glob_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = __ldg(reinterpret_cast<const uint4*>(glob_src));
#endif
}

__device__ __forceinline__ void cp_commit() {
#if GLIMMER_FATC_SM80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_wait0()  {
#if GLIMMER_FATC_SM80
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* smem_ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(smem_ptr)));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* smem_ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(smem_ptr)));
}

__device__ __forceinline__ void mma_f16_f32_m16n8k16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if GLIMMER_FATC_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16_acc16_m16n8k16(
    uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if GLIMMER_FATC_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

#endif // GLIMMER_FATC_SM75

// Decode 16 elements of one KV row (piece in 0..7) from Q8_0 / Q4_1 / NvFp4 into 2 x uint4 (16 FP16).
template <int KV_FMT>
__device__ __forceinline__ void decode_kv_piece16_to_h16(
    const uint8_t* cache_ptr, int slot, int n_kv, int kvh, int piece,
    uint4& out_lo8, uint4& out_hi8) {
    if constexpr (KV_FMT == kKvQ8_0) {
        const int nv = n_kv * kHeadDim;
        const int stride = kv8_stride(n_kv);
        const uint8_t* cell = cache_ptr + static_cast<size_t>(slot) * static_cast<size_t>(stride);
        const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(cell + kvh * kHeadDim) + piece);
        const float sc = __half2float(__ldg(reinterpret_cast<const __half*>(cell + nv) + kvh * 4 + (piece >> 1)));
        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[2 * i + 0] = pack_h2(static_cast<float>(static_cast<int8_t>(u[i] & 0xFFu)) * sc,
                                   static_cast<float>(static_cast<int8_t>((u[i] >> 8) & 0xFFu)) * sc);
            w[2 * i + 1] = pack_h2(static_cast<float>(static_cast<int8_t>((u[i] >> 16) & 0xFFu)) * sc,
                                   static_cast<float>(static_cast<int8_t>((u[i] >> 24) & 0xFFu)) * sc);
        }
        out_lo8 = make_uint4(w[0], w[1], w[2], w[3]);
        out_hi8 = make_uint4(w[4], w[5], w[6], w[7]);
    } else if constexpr (KV_FMT == kKvQ4_1) {
        const int stride = kv_q4_1_stride(n_kv);
        const int grp = piece >> 1; // 0..3
        const int hi = piece & 1;   // 0 = low nibbles (0..15), 1 = high nibbles (16..31)
        const uint8_t* cell = cache_ptr + static_cast<size_t>(slot) * static_cast<size_t>(stride);
        const uint8_t* blk = cell + (kvh * 4 + grp) * 20;
        const float2 dm = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4);
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t raw = __ldg(qp + i);
            const uint32_t q = hi ? (raw >> 4) : raw;
            w[2 * i + 0] = pack_h2(fmaf(static_cast<float>(q & 0xFu), dm.x, dm.y),
                                   fmaf(static_cast<float>((q >> 8) & 0xFu), dm.x, dm.y));
            w[2 * i + 1] = pack_h2(fmaf(static_cast<float>((q >> 16) & 0xFu), dm.x, dm.y),
                                   fmaf(static_cast<float>((q >> 24) & 0xFu), dm.x, dm.y));
        }
        out_lo8 = make_uint4(w[0], w[1], w[2], w[3]);
        out_hi8 = make_uint4(w[4], w[5], w[6], w[7]);
    } else if constexpr (KV_FMT == kKvNvFp4) {
        const int stride = kv_nvfp4_stride(n_kv);
        const uint8_t* cell = cache_ptr + static_cast<size_t>(slot) * static_cast<size_t>(stride);
        const uint8_t* blk = cell + (kvh * 8 + piece) * 9;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
        const float sc = nvfp4_e4m3_to_f32(__ldg(blk));
        const uint32_t sc_h2 = pack_h2(sc, sc);
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t b16 = static_cast<uint16_t>(__ldg(blk + 1 + i));
            uint32_t h2_raw;
            asm("{ .reg .b8 __b0, __b1; mov.b16 {__b0, __b1}, %1; cvt.rn.f16x2.e2m1x2 %0, __b0; }\n"
                : "=r"(h2_raw) : "h"(b16));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w[i]) : "r"(h2_raw), "r"(sc_h2));
        }
#else
        const float half_s = 0.5f * nvfp4_e4m3_to_f32(__ldg(blk));
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(blk + 1 + i);
            w[i] = pack_h2(nvfp4_e2m1_deq(b & 0xFu, half_s), nvfp4_e2m1_deq(b >> 4, half_s));
        }
#endif
        out_lo8 = make_uint4(w[0], w[1], w[2], w[3]);
        out_hi8 = make_uint4(w[4], w[5], w[6], w[7]);
    } else {
        out_lo8 = make_uint4(0u, 0u, 0u, 0u);
        out_hi8 = make_uint4(0u, 0u, 0u, 0u);
    }
}

// ============================================================================
// 1. 419-TFLOPS FP16-Accum FlashAttention-2 Prefill (GQA 16:1, head_dim = 128)
//    Grid: (n_head=32, (T + 63) / 64), Block: 128 (4 warps = 4 Q-tiles of 16 tokens).
//    - BN = 32 (32 KiB SMEM, FP16 running accum) for SWA-2048 layers.
//    - BN = 64 (48 KiB SMEM, FP32 outer tile accum ACC32=true) for Global NoPE layers.
//    - Direct cp.async.cg for Fp16 KV; streaming 16-elem dequant for Q8_0 / Q4_1 / NvFp4 KV.
// ============================================================================
template <int KV_FMT, int BN>
__global__ void __launch_bounds__(128, (BN == 64 ? 2 : 3)) k_flash_prefill_gqa16_tc(
    const float* __restrict__ q_in,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, float scale,
    int hm_cap = 0) {
#if GLIMMER_FATC_SM75
    constexpr int BM = 64;
    constexpr int D = kHeadDim;
    constexpr int NK8 = BN / 8;
    constexpr int NK16 = BN / 16;
    constexpr bool ACC32 = (BN == 64);

    const int h = static_cast<int>(blockIdx.x);
    // Reverse Q-tile scheduling: launch longest causal tiles first to eliminate wave-tail drain at 128K!
    const int q_base = (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y)) * BM;
    if (q_base >= T || h >= n_head) return;

    const int pos0 = *d_pos;
    const int gqa = n_head / n_kv;
    const int kvh = h / gqa;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int qr0 = q_base + warp * 16 + g;
    const int qr1 = qr0 + 8;
    const bool vq0 = (qr0 < T);
    const bool vq1 = (qr1 < T);
    const int qp0 = pos0 + qr0;
    const int qp1 = pos0 + qr1;

    __shared__ alignas(16) uint16_t s_q[BM][D];
    __shared__ alignas(16) uint16_t s_k[BN][D];
    __shared__ alignas(16) uint16_t s_v[BN][D];

    auto swiz = [](int r, int c8) -> int { return (c8 ^ (r & 7)) * 8; };

    // Load Q[64, 128] pre-scaled by `scale_log2e` into XOR-swizzled FP16 s_q (enables direct exp2f MUFU.EX2!).
    const float scale_log2e = scale * 1.4426950408889634f;
    for (int r = 0; r < 16; ++r) {
        const int sr = warp * 16 + r;
        const int qr = q_base + sr;
        const int c8 = lane >> 1;
        const int sub4 = lane & 1;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&s_q[sr][swiz(sr, c8) + sub4 * 4]);
        if (qr < T) {
            const float4 qv = __ldg(reinterpret_cast<const float4*>(
                q_in + (static_cast<size_t>(qr) * n_head + h) * D + lane * 4));
            dst[0] = pack_h2(qv.x * scale_log2e, qv.y * scale_log2e);
            dst[1] = pack_h2(qv.z * scale_log2e, qv.w * scale_log2e);
        } else {
            dst[0] = 0u;
            dst[1] = 0u;
        }
    }

    float m_row0 = -1e30f;
    float m_row1 = -1e30f;
    float l_row0 = 0.0f;
    float l_row1 = 0.0f;
    uint32_t acc_o[16][2];
    float acc_f[ACC32 ? 16 : 1][4];
#pragma unroll
    for (int jd = 0; jd < 16; ++jd) {
        acc_o[jd][0] = 0u;
        acc_o[jd][1] = 0u;
        if constexpr (ACC32) {
            acc_f[jd][0] = 0.0f; acc_f[jd][1] = 0.0f; acc_f[jd][2] = 0.0f; acc_f[jd][3] = 0.0f;
        }
    }

    const int q_end = min(T, q_base + BM);
    const bool is_swa = (sw_win > 0);
    const int k_beg = is_swa ? max(0, pos0 + q_base - sw_win + 1) : 0;
    const int k_end = pos0 + q_end;

    const int ld_r0 = tid >> 4; // 0..7
    const int ld_c8 = tid & 15; // 0..15

    auto load_kv_fp16_async = [&](uint16_t (&s_dst)[BN][D], const __half* g_ptr, int kt, int n_k) {
#pragma unroll
        for (int rep = 0; rep < NK8; ++rep) {
            const int ki = rep * 8 + ld_r0;
            uint16_t* dptr = &s_dst[ki][swiz(ki, ld_c8)];
            if (ki < n_k) {
                const int slot = sw_slot_fast(kt + ki, kv_cap, kv_mask);
                const size_t row_off = (hm_cap > 0)
                    ? (static_cast<size_t>(kvh) * static_cast<size_t>(hm_cap) + static_cast<size_t>(slot)) * D
                    : (static_cast<size_t>(slot) * n_kv + kvh) * D;
                const __half* sp = g_ptr + row_off + ld_c8 * 8;
                cp16_async(dptr, sp);
            } else {
                *reinterpret_cast<uint4*>(dptr) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_commit();
    };

    auto load_kv_quant = [&](uint16_t (&s_dst)[BN][D], const uint8_t* g_ptr, int kt, int n_k) {
        constexpr int kPasses = BN / 16;
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < kPasses; ++ps) {
            const int ki = ps * 16 + (tid >> 3);
            uint4 lo8 = make_uint4(0u, 0u, 0u, 0u);
            uint4 hi8 = make_uint4(0u, 0u, 0u, 0u);
            if (ki < n_k) {
                const int slot = sw_slot_fast(kt + ki, kv_cap, kv_mask);
                decode_kv_piece16_to_h16<KV_FMT>(g_ptr, slot, n_kv, kvh, piece, lo8, hi8);
            }
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece)]) = lo8;
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece + 1)]) = hi8;
        }
    };

    const __half* ck_h = static_cast<const __half*>(cache_k);
    const __half* cv_h = static_cast<const __half*>(cache_v);
    const uint8_t* ck_u8 = static_cast<const uint8_t*>(cache_k);
    const uint8_t* cv_u8 = static_cast<const uint8_t*>(cache_v);

    if (k_beg < k_end) {
        const int n_k0 = min(BN, k_end - k_beg);
        if constexpr (KV_FMT == kKvFp16) load_kv_fp16_async(s_k, ck_h, k_beg, n_k0);
        else                             load_kv_quant(s_k, ck_u8, k_beg, n_k0);
    }

    const int q_ld_r = warp * 16 + (lane & 15);
    const int q_ld_c = (lane >> 4) & 1;
    const int k_ld_r_in = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_c_in = (lane >> 3) & 1;
    const int v_ld_r_in = lane & 15;
    const int v_ld_c_in = (lane >> 4) & 1;

    for (int kt = k_beg; kt < k_end; kt += BN) {
        const int n_k = min(BN, k_end - kt);
        if constexpr (KV_FMT == kKvFp16) cp_wait0();
        __syncthreads();

        if constexpr (KV_FMT == kKvFp16) load_kv_fp16_async(s_v, cv_h, kt, n_k);

        // S[16, BN] = Q_scaled[16, 128] @ K[BN, 128]^T via 419-TFLOPS FP16-accum MMA.
        uint32_t s_h2[NK8][2];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) { s_h2[kn][0] = 0u; s_h2[kn][1] = 0u; }
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a[4];
            ldsm_x4(a, &s_q[q_ld_r][swiz(q_ld_r, kd * 2 + q_ld_c)]);
#pragma unroll
            for (int k2 = 0; k2 < NK16; ++k2) {
                uint32_t b[4];
                const int kr = k2 * 16 + k_ld_r_in;
                ldsm_x4(b, &s_k[kr][swiz(kr, kd * 2 + k_ld_c_in)]);
                mma_f16_acc16_m16n8k16(s_h2[2 * k2 + 0], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma_f16_acc16_m16n8k16(s_h2[2 * k2 + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }

        float s_reg[NK8][4];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][1]));
            s_reg[kn][0] = f0.x; s_reg[kn][1] = f0.y;
            s_reg[kn][2] = f1.x; s_reg[kn][3] = f1.y;
        }

        // Causal + sliding-window mask & online softmax max.
        const bool all_inside = (n_k == BN) &&
                                ((kt + BN - 1) <= (pos0 + q_base)) &&
                                (!is_swa || ((pos0 + q_end - 1) - kt) < sw_win);
        float tm0 = -1e30f, tm1 = -1e30f;
        if (all_inside) {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                if (vq0) {
                    tm0 = fmaxf(tm0, fmaxf(s_reg[kn][0], s_reg[kn][1]));
                } else {
                    s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f;
                }
                if (vq1) {
                    tm1 = fmaxf(tm1, fmaxf(s_reg[kn][2], s_reg[kn][3]));
                } else {
                    s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                const int ki0 = kn * 8 + 2 * tig;
                const int kp_a = kt + ki0;
                const int kp_b = kp_a + 1;
                const bool in_a = (ki0 < n_k);
                const bool in_b = (ki0 + 1 < n_k);
                if (vq0) {
                    const int da = qp0 - kp_a;
                    const int db = qp0 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < sw_win);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < sw_win);
                    s_reg[kn][0] = oka ? s_reg[kn][0] : -1e30f;
                    s_reg[kn][1] = okb ? s_reg[kn][1] : -1e30f;
                    tm0 = fmaxf(tm0, fmaxf(s_reg[kn][0], s_reg[kn][1]));
                } else {
                    s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f;
                }
                if (vq1) {
                    const int da = qp1 - kp_a;
                    const int db = qp1 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < sw_win);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < sw_win);
                    s_reg[kn][2] = oka ? s_reg[kn][2] : -1e30f;
                    s_reg[kn][3] = okb ? s_reg[kn][3] : -1e30f;
                    tm1 = fmaxf(tm1, fmaxf(s_reg[kn][2], s_reg[kn][3]));
                } else {
                    s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f;
                }
            }
        }

        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float mn0 = fmaxf(m_row0, tm0);
        const float mn1 = fmaxf(m_row1, tm1);
        const float al0 = (m_row0 > -1e29f && mn0 > -1e29f) ? exp2f(m_row0 - mn0) : 0.0f;
        const float al1 = (m_row1 > -1e29f && mn1 > -1e29f) ? exp2f(m_row1 - mn1) : 0.0f;
        l_row0 *= al0;
        l_row1 *= al1;
        if constexpr (ACC32) {
            if (al0 != 1.0f || al1 != 1.0f) {
#pragma unroll
                for (int jd = 0; jd < 16; ++jd) {
                    acc_f[jd][0] *= al0; acc_f[jd][1] *= al0;
                    acc_f[jd][2] *= al1; acc_f[jd][3] *= al1;
                }
            }
        } else {
            const __half2 h_al0 = __float2half2_rn(al0);
            const __half2 h_al1 = __float2half2_rn(al1);
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                const __half2 o0 = __hmul2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]), h_al0);
                const __half2 o1 = __hmul2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]), h_al1);
                acc_o[jd][0] = *reinterpret_cast<const uint32_t*>(&o0);
                acc_o[jd][1] = *reinterpret_cast<const uint32_t*>(&o1);
            }
        }
        m_row0 = mn0;
        m_row1 = mn1;

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t rp[NK16][4];
        if (all_inside && vq0 && vq1) {
#pragma unroll
            for (int kk = 0; kk < NK16; ++kk) {
                const float p00 = exp2f(s_reg[2 * kk + 0][0] - mn0);
                const float p01 = exp2f(s_reg[2 * kk + 0][1] - mn0);
                const float p02 = exp2f(s_reg[2 * kk + 1][0] - mn0);
                const float p03 = exp2f(s_reg[2 * kk + 1][1] - mn0);
                tl0 += (p00 + p01) + (p02 + p03);

                const float p10 = exp2f(s_reg[2 * kk + 0][2] - mn1);
                const float p11 = exp2f(s_reg[2 * kk + 0][3] - mn1);
                const float p12 = exp2f(s_reg[2 * kk + 1][2] - mn1);
                const float p13 = exp2f(s_reg[2 * kk + 1][3] - mn1);
                tl1 += (p10 + p11) + (p12 + p13);

                rp[kk][0] = pack_h2(p00, p01);
                rp[kk][1] = pack_h2(p10, p11);
                rp[kk][2] = pack_h2(p02, p03);
                rp[kk][3] = pack_h2(p12, p13);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < NK16; ++kk) {
                const float p00 = (s_reg[2 * kk + 0][0] > -1e29f) ? exp2f(s_reg[2 * kk + 0][0] - mn0) : 0.0f;
                const float p01 = (s_reg[2 * kk + 0][1] > -1e29f) ? exp2f(s_reg[2 * kk + 0][1] - mn0) : 0.0f;
                const float p02 = (s_reg[2 * kk + 1][0] > -1e29f) ? exp2f(s_reg[2 * kk + 1][0] - mn0) : 0.0f;
                const float p03 = (s_reg[2 * kk + 1][1] > -1e29f) ? exp2f(s_reg[2 * kk + 1][1] - mn0) : 0.0f;
                tl0 += (p00 + p01) + (p02 + p03);

                const float p10 = (s_reg[2 * kk + 0][2] > -1e29f) ? exp2f(s_reg[2 * kk + 0][2] - mn1) : 0.0f;
                const float p11 = (s_reg[2 * kk + 0][3] > -1e29f) ? exp2f(s_reg[2 * kk + 0][3] - mn1) : 0.0f;
                const float p12 = (s_reg[2 * kk + 1][2] > -1e29f) ? exp2f(s_reg[2 * kk + 1][2] - mn1) : 0.0f;
                const float p13 = (s_reg[2 * kk + 1][3] > -1e29f) ? exp2f(s_reg[2 * kk + 1][3] - mn1) : 0.0f;
                tl1 += (p10 + p11) + (p12 + p13);

                rp[kk][0] = pack_h2(p00, p01);
                rp[kk][1] = pack_h2(p10, p11);
                rp[kk][2] = pack_h2(p02, p03);
                rp[kk][3] = pack_h2(p12, p13);
            }
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l_row0 += tl0;
        l_row1 += tl1;

        if constexpr (KV_FMT == kKvFp16) cp_wait0();
        else                             load_kv_quant(s_v, cv_u8, kt, n_k);
        __syncthreads();

        if (kt + BN < k_end) {
            const int n_kn = min(BN, k_end - (kt + BN));
            if constexpr (KV_FMT == kKvFp16) load_kv_fp16_async(s_k, ck_h, kt + BN, n_kn);
            else                             load_kv_quant(s_k, ck_u8, kt + BN, n_kn);
        }

        // O += P[16, BN] @ V[BN, 128] via ldmatrix.x4.trans + 419-TFLOPS FP16-accum TC.
        if constexpr (ACC32) {
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) { acc_o[jd][0] = 0u; acc_o[jd][1] = 0u; }
        }
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const uint32_t a0 = rp[kk][0], a1 = rp[kk][1], a2 = rp[kk][2], a3 = rp[kk][3];
            const int vr = kk * 16 + v_ld_r_in;
#pragma unroll
            for (int j2 = 0; j2 < 8; ++j2) {
                uint32_t v[4];
                ldsm_x4_t(v, &s_v[vr][swiz(vr, j2 * 2 + v_ld_c_in)]);
                mma_f16_acc16_m16n8k16(acc_o[2 * j2 + 0], a0, a1, a2, a3, v[0], v[1]);
                mma_f16_acc16_m16n8k16(acc_o[2 * j2 + 1], a0, a1, a2, a3, v[2], v[3]);
            }
        }
        if constexpr (ACC32) {
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                const float2 t0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]));
                const float2 t1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]));
                acc_f[jd][0] += t0.x; acc_f[jd][1] += t0.y;
                acc_f[jd][2] += t1.x; acc_f[jd][3] += t1.y;
            }
        }
    }

    const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (vq0) {
        float* ob = out + (static_cast<size_t>(qr0) * n_head + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            float2 f;
            if constexpr (ACC32) f = make_float2(acc_f[jd][0], acc_f[jd][1]);
            else                 f = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]));
            *reinterpret_cast<float2*>(ob + c0) = make_float2(f.x * inv0, f.y * inv0);
        }
    }
    if (vq1) {
        float* ob = out + (static_cast<size_t>(qr1) * n_head + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            float2 f;
            if constexpr (ACC32) f = make_float2(acc_f[jd][2], acc_f[jd][3]);
            else                 f = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]));
            *reinterpret_cast<float2*>(ob + c0) = make_float2(f.x * inv1, f.y * inv1);
        }
    }
#else
    (void)q_in; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)scale; (void)hm_cap;
#endif
}

// ============================================================================
// 1b. Global NoPE FP16 FlashAttention-2 Prefill BM=128, BN=64 (8 warps, 64 KiB dyn SMEM)
//     Halves K/V HBM traffic across all 13 global layers at 128K with direct exp2f (MUFU.EX2).
//     Requires cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, 65536).
// ============================================================================
// SEG = true processes keys [seg_beg, seg_end) only (seg_beg % 64 == 0, cache row 0 = key seg_beg). Between segments the
// unnormalized accumulators live in `out` and the per-row running max / denominator in st_m / st_l [T, n_head].
template <bool SEG>
__global__ void __launch_bounds__(256, 1) k_flash_prefill_gqa16_tc_bm128(
    const float* __restrict__ q_in,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, float scale,
    float* __restrict__ st_m, float* __restrict__ st_l, int seg_beg, int seg_end, bool seg_last,
    int hm_cap = 0) {
#if GLIMMER_FATC_SM75
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int D = kHeadDim;
    constexpr int NK8 = BN / 8;   // 8
    constexpr int NK16 = BN / 16; // 4

    const int h = static_cast<int>(blockIdx.x);
    // Reverse Q-tile scheduling: launch longest causal tiles first to eliminate wave-tail drain at 128K!
    const int q_base = (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y)) * BM;
    if (q_base >= T || h >= n_head) return;

    const int pos0 = *d_pos;
    const int gqa = n_head / n_kv;
    const int kvh = h / gqa;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int qr0 = q_base + warp * 16 + g;
    const int qr1 = qr0 + 8;
    const bool vq0 = (qr0 < T);
    const bool vq1 = (qr1 < T);
    const int qp0 = pos0 + qr0;
    const int qp1 = pos0 + qr1;

    // 64 KiB dynamic shared memory: s_q[128][128] (32 KiB) + s_k[64][128] (16 KiB) + s_v[64][128] (16 KiB).
    extern __shared__ __align__(16) uint16_t smem_raw[];
    uint16_t (*s_q)[D] = reinterpret_cast<uint16_t (*)[D]>(smem_raw);
    uint16_t (*s_k)[D] = reinterpret_cast<uint16_t (*)[D]>(smem_raw + BM * D);
    uint16_t (*s_v)[D] = reinterpret_cast<uint16_t (*)[D]>(smem_raw + (BM + BN) * D);

    auto swiz = [](int r, int c8) -> int { return (c8 ^ (r & 7)) * 8; };

    // Load Q[128, 128] pre-scaled by scale * log2(e) for direct MUFU.EX2 softmax.
    const float scale_log2e = scale * 1.4426950408889634f;
    for (int r = 0; r < 16; ++r) {
        const int sr = warp * 16 + r;
        const int qr = q_base + sr;
        const int c8 = lane >> 1;
        const int sub4 = lane & 1;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&s_q[sr][swiz(sr, c8) + sub4 * 4]);
        if (qr < T) {
            const float4 qv = __ldg(reinterpret_cast<const float4*>(
                q_in + (static_cast<size_t>(qr) * n_head + h) * D + lane * 4));
            dst[0] = pack_h2(qv.x * scale_log2e, qv.y * scale_log2e);
            dst[1] = pack_h2(qv.z * scale_log2e, qv.w * scale_log2e);
        } else {
            dst[0] = 0u;
            dst[1] = 0u;
        }
    }

    float m_row0 = -1e30f;
    float m_row1 = -1e30f;
    float l_row0 = 0.0f;
    float l_row1 = 0.0f;
    float acc_f[16][4];
#pragma unroll
    for (int jd = 0; jd < 16; ++jd) {
        acc_f[jd][0] = 0.0f; acc_f[jd][1] = 0.0f; acc_f[jd][2] = 0.0f; acc_f[jd][3] = 0.0f;
    }

    const int q_end = min(T, q_base + BM);
    const bool is_swa = (sw_win > 0);
    const int k_beg = SEG ? seg_beg : (is_swa ? max(0, pos0 + q_base - sw_win + 1) : 0);
    const int k_end = SEG ? min(pos0 + q_end, seg_end) : (pos0 + q_end);
    const int k_org = SEG ? seg_beg : 0;
    const size_t st0 = static_cast<size_t>(qr0) * n_head + h;
    const size_t st1 = static_cast<size_t>(qr1) * n_head + h;
    if constexpr (SEG) {
        // Tile ends before this segment: its state is already stored; only the last segment still has to normalize.
        if (k_beg >= k_end && !seg_last) return;
        if (seg_beg > 0) {
            if (vq0) {
                m_row0 = st_m[st0]; l_row0 = st_l[st0];
#pragma unroll
                for (int jd = 0; jd < 16; ++jd) {
                    const float2 f = *reinterpret_cast<const float2*>(out + st0 * D + jd * 8 + 2 * tig);
                    acc_f[jd][0] = f.x; acc_f[jd][1] = f.y;
                }
            }
            if (vq1) {
                m_row1 = st_m[st1]; l_row1 = st_l[st1];
#pragma unroll
                for (int jd = 0; jd < 16; ++jd) {
                    const float2 f = *reinterpret_cast<const float2*>(out + st1 * D + jd * 8 + 2 * tig);
                    acc_f[jd][2] = f.x; acc_f[jd][3] = f.y;
                }
            }
            __syncthreads();
        }
    }

    // 256 threads load 16 rows per cp.async.cg iteration (NK16 = 4 passes -> 64 rows).
    const int ld_r0 = tid >> 4; // 0..15
    const int ld_c8 = tid & 15; // 0..15

    auto load_kv_fp16_async = [&](uint16_t (*s_dst)[D], const __half* g_ptr, int kt, int n_k) {
#pragma unroll
        for (int rep = 0; rep < NK16; ++rep) {
            const int ki = rep * 16 + ld_r0;
            uint16_t* dptr = &s_dst[ki][swiz(ki, ld_c8)];
            if (ki < n_k) {
                const int slot = SEG ? (kt + ki - k_org) : sw_slot_fast(kt + ki, kv_cap, kv_mask);
                const size_t row_off = (!SEG && hm_cap > 0)
                    ? (static_cast<size_t>(kvh) * static_cast<size_t>(hm_cap) + static_cast<size_t>(slot)) * D
                    : (static_cast<size_t>(slot) * n_kv + kvh) * D;
                const __half* sp = g_ptr + row_off + ld_c8 * 8;
                cp16_async(dptr, sp);
            } else {
                *reinterpret_cast<uint4*>(dptr) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_commit();
    };

    const __half* ck_h = static_cast<const __half*>(cache_k);
    const __half* cv_h = static_cast<const __half*>(cache_v);

    if (k_beg < k_end) {
        load_kv_fp16_async(s_k, ck_h, k_beg, min(BN, k_end - k_beg));
    }

    const int q_ld_r = warp * 16 + (lane & 15);
    const int q_ld_c = (lane >> 4) & 1;
    const int k_ld_r_in = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_c_in = (lane >> 3) & 1;
    const int v_ld_r_in = lane & 15;
    const int v_ld_c_in = (lane >> 4) & 1;

    for (int kt = k_beg; kt < k_end; kt += BN) {
        const int n_k = min(BN, k_end - kt);
        cp_wait0();
        __syncthreads();

        load_kv_fp16_async(s_v, cv_h, kt, n_k);

        uint32_t s_h2[NK8][2];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) { s_h2[kn][0] = 0u; s_h2[kn][1] = 0u; }
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a[4];
            ldsm_x4(a, &s_q[q_ld_r][swiz(q_ld_r, kd * 2 + q_ld_c)]);
#pragma unroll
            for (int k2 = 0; k2 < NK16; ++k2) {
                uint32_t b[4];
                const int kr = k2 * 16 + k_ld_r_in;
                ldsm_x4(b, &s_k[kr][swiz(kr, kd * 2 + k_ld_c_in)]);
                mma_f16_acc16_m16n8k16(s_h2[2 * k2 + 0], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma_f16_acc16_m16n8k16(s_h2[2 * k2 + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }

        float s_reg[NK8][4];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][1]));
            s_reg[kn][0] = f0.x; s_reg[kn][1] = f0.y;
            s_reg[kn][2] = f1.x; s_reg[kn][3] = f1.y;
        }

        const bool all_inside = (n_k == BN) &&
                                ((kt + BN - 1) <= (pos0 + q_base)) &&
                                (!is_swa || ((pos0 + q_end - 1) - kt) < sw_win);
        float tm0 = -1e30f, tm1 = -1e30f;
        if (all_inside) {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                if (vq0) {
                    tm0 = fmaxf(tm0, fmaxf(s_reg[kn][0], s_reg[kn][1]));
                } else {
                    s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f;
                }
                if (vq1) {
                    tm1 = fmaxf(tm1, fmaxf(s_reg[kn][2], s_reg[kn][3]));
                } else {
                    s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                const int ki0 = kn * 8 + 2 * tig;
                const int kp_a = kt + ki0;
                const int kp_b = kp_a + 1;
                const bool in_a = (ki0 < n_k);
                const bool in_b = (ki0 + 1 < n_k);
                if (vq0) {
                    const int da = qp0 - kp_a;
                    const int db = qp0 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < sw_win);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < sw_win);
                    s_reg[kn][0] = oka ? s_reg[kn][0] : -1e30f;
                    s_reg[kn][1] = okb ? s_reg[kn][1] : -1e30f;
                    tm0 = fmaxf(tm0, fmaxf(s_reg[kn][0], s_reg[kn][1]));
                } else {
                    s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f;
                }
                if (vq1) {
                    const int da = qp1 - kp_a;
                    const int db = qp1 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < sw_win);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < sw_win);
                    s_reg[kn][2] = oka ? s_reg[kn][2] : -1e30f;
                    s_reg[kn][3] = okb ? s_reg[kn][3] : -1e30f;
                    tm1 = fmaxf(tm1, fmaxf(s_reg[kn][2], s_reg[kn][3]));
                } else {
                    s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f;
                }
            }
        }

        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float mn0 = fmaxf(m_row0, tm0);
        const float mn1 = fmaxf(m_row1, tm1);
        const float al0 = (m_row0 > -1e29f && mn0 > -1e29f) ? exp2f(m_row0 - mn0) : 0.0f;
        const float al1 = (m_row1 > -1e29f && mn1 > -1e29f) ? exp2f(m_row1 - mn1) : 0.0f;
        l_row0 *= al0;
        l_row1 *= al1;
        if (al0 != 1.0f || al1 != 1.0f) {
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                acc_f[jd][0] *= al0; acc_f[jd][1] *= al0;
                acc_f[jd][2] *= al1; acc_f[jd][3] *= al1;
            }
        }
        m_row0 = mn0;
        m_row1 = mn1;

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t rp[NK16][4];
        if (all_inside && vq0 && vq1) {
#pragma unroll
            for (int kk = 0; kk < NK16; ++kk) {
                const float p00 = exp2f(s_reg[2 * kk + 0][0] - mn0);
                const float p01 = exp2f(s_reg[2 * kk + 0][1] - mn0);
                const float p02 = exp2f(s_reg[2 * kk + 1][0] - mn0);
                const float p03 = exp2f(s_reg[2 * kk + 1][1] - mn0);
                tl0 += (p00 + p01) + (p02 + p03);

                const float p10 = exp2f(s_reg[2 * kk + 0][2] - mn1);
                const float p11 = exp2f(s_reg[2 * kk + 0][3] - mn1);
                const float p12 = exp2f(s_reg[2 * kk + 1][2] - mn1);
                const float p13 = exp2f(s_reg[2 * kk + 1][3] - mn1);
                tl1 += (p10 + p11) + (p12 + p13);

                rp[kk][0] = pack_h2(p00, p01);
                rp[kk][1] = pack_h2(p10, p11);
                rp[kk][2] = pack_h2(p02, p03);
                rp[kk][3] = pack_h2(p12, p13);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < NK16; ++kk) {
                const float p00 = (s_reg[2 * kk + 0][0] > -1e29f) ? exp2f(s_reg[2 * kk + 0][0] - mn0) : 0.0f;
                const float p01 = (s_reg[2 * kk + 0][1] > -1e29f) ? exp2f(s_reg[2 * kk + 0][1] - mn0) : 0.0f;
                const float p02 = (s_reg[2 * kk + 1][0] > -1e29f) ? exp2f(s_reg[2 * kk + 1][0] - mn0) : 0.0f;
                const float p03 = (s_reg[2 * kk + 1][1] > -1e29f) ? exp2f(s_reg[2 * kk + 1][1] - mn0) : 0.0f;
                tl0 += (p00 + p01) + (p02 + p03);

                const float p10 = (s_reg[2 * kk + 0][2] > -1e29f) ? exp2f(s_reg[2 * kk + 0][2] - mn1) : 0.0f;
                const float p11 = (s_reg[2 * kk + 0][3] > -1e29f) ? exp2f(s_reg[2 * kk + 0][3] - mn1) : 0.0f;
                const float p12 = (s_reg[2 * kk + 1][2] > -1e29f) ? exp2f(s_reg[2 * kk + 1][2] - mn1) : 0.0f;
                const float p13 = (s_reg[2 * kk + 1][3] > -1e29f) ? exp2f(s_reg[2 * kk + 1][3] - mn1) : 0.0f;
                tl1 += (p10 + p11) + (p12 + p13);

                rp[kk][0] = pack_h2(p00, p01);
                rp[kk][1] = pack_h2(p10, p11);
                rp[kk][2] = pack_h2(p02, p03);
                rp[kk][3] = pack_h2(p12, p13);
            }
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l_row0 += tl0;
        l_row1 += tl1;

        cp_wait0();
        __syncthreads();

        if (kt + BN < k_end) {
            load_kv_fp16_async(s_k, ck_h, kt + BN, min(BN, k_end - (kt + BN)));
        }

        uint32_t acc_o[16][2];
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) { acc_o[jd][0] = 0u; acc_o[jd][1] = 0u; }
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const uint32_t a0 = rp[kk][0], a1 = rp[kk][1], a2 = rp[kk][2], a3 = rp[kk][3];
            const int vr = kk * 16 + v_ld_r_in;
#pragma unroll
            for (int j2 = 0; j2 < 8; ++j2) {
                uint32_t v[4];
                ldsm_x4_t(v, &s_v[vr][swiz(vr, j2 * 2 + v_ld_c_in)]);
                mma_f16_acc16_m16n8k16(acc_o[2 * j2 + 0], a0, a1, a2, a3, v[0], v[1]);
                mma_f16_acc16_m16n8k16(acc_o[2 * j2 + 1], a0, a1, a2, a3, v[2], v[3]);
            }
        }
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const float2 t0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]));
            const float2 t1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]));
            acc_f[jd][0] += t0.x; acc_f[jd][1] += t0.y;
            acc_f[jd][2] += t1.x; acc_f[jd][3] += t1.y;
        }
    }

    float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if constexpr (SEG) {
        if (!seg_last) {
            inv0 = 1.0f;
            inv1 = 1.0f;
            if (tig == 0) {
                if (vq0) { st_m[st0] = m_row0; st_l[st0] = l_row0; }
                if (vq1) { st_m[st1] = m_row1; st_l[st1] = l_row1; }
            }
        }
    }
    if (vq0) {
        float* ob = out + (static_cast<size_t>(qr0) * n_head + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            *reinterpret_cast<float2*>(ob + c0) = make_float2(acc_f[jd][0] * inv0, acc_f[jd][1] * inv0);
        }
    }
    if (vq1) {
        float* ob = out + (static_cast<size_t>(qr1) * n_head + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            *reinterpret_cast<float2*>(ob + c0) = make_float2(acc_f[jd][2] * inv1, acc_f[jd][3] * inv1);
        }
    }
#else
    (void)q_in; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)scale; (void)hm_cap;
    (void)st_m; (void)st_l; (void)seg_beg; (void)seg_end; (void)seg_last; (void)hm_cap;
#endif
}

// ============================================================================
// 2. 16:1 GQA Tensor-Core Split-K Decode & Verify (M=16 = 16 Q heads per token!)
//    Grid: (n_kv=2, ceil(T / kRowTile), num_splits), Block: 128 (4 warps).
//    - Each compute warp owns 1 token x all 16 Q heads = 100% full m16n8k16 tile even at T=1!
//    - Double-buffered 32-key SMEM (34 KiB -> 2 CTAs/SM), __ldcs streaming loads, 2^15 FP16 prob scaling.
//    - Outputs (part_o, part_m, part_l) directly compatible with kernels::launch_gqa_split_reduce.
// ============================================================================

struct alignas(16) SplitTcSmem {
    __half k[2][kSplitTile][kSplitLd];
    __half v[2][kSplitTile][kSplitLd];
};

template <int KV_FMT>
__device__ __forceinline__ void split_load_kv_tile(
    __half (&sk)[kSplitTile][kSplitLd], __half (&sv)[kSplitTile][kSplitLd],
    const void* cache_k, const void* cache_v,
    int n_kv, int kvh, int min_p0, int tile_lo, int sp_end, int kv_cap, int kv_mask, int tid) {
#if GLIMMER_FATC_SM75
    if constexpr (KV_FMT == kKvFp16) {
        const __half* ck = static_cast<const __half*>(cache_k);
        const __half* cv = static_cast<const __half*>(cache_v);
        const int piece = tid & 15; // 16 pieces of 8 halves (16B) per 128-dim row
        const int j0 = tid >> 4;    // 0..7
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int j = j0 + p * 8;
            if (tile_lo + j < sp_end) {
                const int slot = sw_slot_fast(min_p0 + tile_lo + j, kv_cap, kv_mask);
                const size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * kHeadDim + piece * 8;
                cp16_async(&sk[j][piece * 8], ck + off);
                cp16_async(&sv[j][piece * 8], cv + off);
            } else {
                *reinterpret_cast<uint4*>(&sk[j][piece * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sv[j][piece * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_commit();
    } else {
#else
    if constexpr (KV_FMT == kKvFp16) {
        (void)sk; (void)sv; (void)cache_k; (void)cache_v;
        (void)n_kv; (void)kvh; (void)min_p0; (void)tile_lo; (void)sp_end; (void)kv_cap; (void)kv_mask; (void)tid;
    } else {
#endif
        const uint8_t* ck = static_cast<const uint8_t*>(cache_k);
        const uint8_t* cv = static_cast<const uint8_t*>(cache_v);
        const int piece = tid & 7; // 8 pieces of 16 elems per 128-dim row
        const int j0 = tid >> 3;   // 0..15
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = j0 + p * 16;
            uint4 klo = make_uint4(0u, 0u, 0u, 0u), khi = make_uint4(0u, 0u, 0u, 0u);
            uint4 vlo = make_uint4(0u, 0u, 0u, 0u), vhi = make_uint4(0u, 0u, 0u, 0u);
            if (tile_lo + j < sp_end) {
                const int slot = sw_slot_fast(min_p0 + tile_lo + j, kv_cap, kv_mask);
                decode_kv_piece16_to_h16<KV_FMT>(ck, slot, n_kv, kvh, piece, klo, khi);
                decode_kv_piece16_to_h16<KV_FMT>(cv, slot, n_kv, kvh, piece, vlo, vhi);
            }
            *reinterpret_cast<uint4*>(&sk[j][piece * 16 + 0]) = klo;
            *reinterpret_cast<uint4*>(&sk[j][piece * 16 + 8]) = khi;
            *reinterpret_cast<uint4*>(&sv[j][piece * 16 + 0]) = vlo;
            *reinterpret_cast<uint4*>(&sv[j][piece * 16 + 8]) = vhi;
        }
    }
}

template <int KV_FMT, int kRowTile>
__global__ void __launch_bounds__(128, 2) k_gqa16_splitk_tc(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap,
    bool causal, float scale, int num_splits, int split_stride,
    const uint16_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
#if GLIMMER_FATC_SM75
    __shared__ SplitTcSmem sm;

    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const int pos0 = *d_pos;
    const int kvh = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * kRowTile;
    const int sp = static_cast<int>(blockIdx.z);
    const int tile_r = min(kRowTile, T - row0);
    if (tile_r <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int min_end_p = causal ? (d_tree_mask ? (pos0 + 1) : (pos0 + row0 + 1)) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end = min(sp_start + chunk_sz, n_pos_tile);

    const bool compute = (warp < tile_r);
    const int row = row0 + warp;
    const int hA = kvh * 16 + g;
    const int hB = hA + 8;
    const size_t idxA = (static_cast<size_t>(row) * n_head + hA) * sp_stride + sp;
    const size_t idxB = (static_cast<size_t>(row) * n_head + hB) * sp_stride + sp;

    if (sp_start >= sp_end) {
        if (compute && c == 0) {
            part_m[idxA] = neg_inf_f32();
            part_l[idxA] = 0.0f;
            part_m[idxB] = neg_inf_f32();
            part_l[idxB] = 0.0f;
        }
        return;
    }

    const float scale_log2e = scale * 1.4426950408889634f;
    uint32_t qf[8][4] = {};
    if (compute) {
        const float* qa = q + (static_cast<size_t>(row) * n_head + hA) * kHeadDim;
        const float* qb = q + (static_cast<size_t>(row) * n_head + hB) * kHeadDim;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float2 fa0 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 2 * c));
            const float2 fa1 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 8 + 2 * c));
            const float2 fb0 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 2 * c));
            const float2 fb1 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 8 + 2 * c));
            qf[d][0] = pack_h2(fa0.x * scale_log2e, fa0.y * scale_log2e);
            qf[d][1] = pack_h2(fb0.x * scale_log2e, fb0.y * scale_log2e);
            qf[d][2] = pack_h2(fa1.x * scale_log2e, fa1.y * scale_log2e);
            qf[d][3] = pack_h2(fb1.x * scale_log2e, fb1.y * scale_log2e);
        }
    }

    const int end_p_r = causal ? (pos0 + row + 1) : pos0;
    const int logical_end_r = (causal && d_tree_depth && compute) ? (pos0 + d_tree_depth[row] + 1) : end_p_r;
    const int p0_r = (sw_win > 0 && logical_end_r > sw_win) ? (logical_end_r - sw_win) : 0;
    const uint16_t tree_mask_r = (d_tree_mask && compute) ? d_tree_mask[row] : 0u;

    float mrA = -1e30f, mrB = -1e30f;
    float lrA = 0.0f, lrB = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

    int buf = 0;
    split_load_kv_tile<KV_FMT>(sm.k[0], sm.v[0], cache_k, cache_v,
                               n_kv, kvh, min_p0, sp_start, sp_end, kv_cap, kv_mask, tid);

    for (int tile = sp_start; tile < sp_end; tile += kSplitTile) {
        if constexpr (KV_FMT == kKvFp16) cp_wait0();
        __syncthreads();
        const int nxt = buf ^ 1;
        if (tile + kSplitTile < sp_end) {
            split_load_kv_tile<KV_FMT>(sm.k[nxt], sm.v[nxt], cache_k, cache_v,
                                       n_kv, kvh, min_p0, tile + kSplitTile, sp_end, kv_cap, kv_mask, tid);
        }

        if (compute) {
            // S[16 heads, 32 keys] = (Q * scale * log2e) @ K^T (FP32 accum).
            float sc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) { sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f; }
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    ldsm_x4(b, &sm.k[buf][8 * (2 * np + (lane >> 4)) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
                    mma_f16_f32_m16n8k16(sc[2 * np + 0], qf[d], b[0], b[1]);
                    mma_f16_f32_m16n8k16(sc[2 * np + 1], qf[d], b[2], b[3]);
                }
            }

            float mxA = -1e30f, mxB = -1e30f;
            const bool tile_all_ok = (tile + kSplitTile <= sp_end) &&
                                     (min_p0 + tile >= p0_r) &&
                                     (min_p0 + tile + kSplitTile <= (d_tree_mask ? pos0 : end_p_r));
            if (tile_all_ok) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mxA = fmaxf(mxA, fmaxf(sc[n][0], sc[n][1]));
                    mxB = fmaxf(mxB, fmaxf(sc[n][2], sc[n][3]));
                }
            } else {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int j = 8 * n + 2 * c + e;
                        const int abs_k = min_p0 + tile + j;
                        bool ok = (tile + j < sp_end) && (abs_k >= p0_r) && (abs_k < end_p_r);
                        if (ok && d_tree_mask != nullptr && abs_k >= pos0) {
                            const int rel_k = abs_k - pos0;
                            ok = (rel_k < 16) && (((tree_mask_r >> rel_k) & 1u) != 0u);
                        }
                        const float a = ok ? sc[n][e] : -1e30f;
                        const float b = ok ? sc[n][2 + e] : -1e30f;
                        sc[n][e] = a;
                        sc[n][2 + e] = b;
                        mxA = fmaxf(mxA, a);
                        mxB = fmaxf(mxB, b);
                    }
                }
            }
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

            const float mnA = fmaxf(mrA, mxA);
            const float mnB = fmaxf(mrB, mxB);
            const float corA = (mrA > -1e29f && mnA > -1e29f) ? exp2f(mrA - mnA) : 0.0f;
            const float corB = (mrB > -1e29f && mnB > -1e29f) ? exp2f(mrB - mnB) : 0.0f;
            mrA = mnA;
            mrB = mnB;

            float suA = 0.0f, suB = 0.0f;
            if (tile_all_ok) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float pa0 = exp2f(sc[n][0] - mnA);
                    const float pa1 = exp2f(sc[n][1] - mnA);
                    const float pb0 = exp2f(sc[n][2] - mnB);
                    const float pb1 = exp2f(sc[n][3] - mnB);
                    sc[n][0] = pa0; sc[n][1] = pa1;
                    sc[n][2] = pb0; sc[n][3] = pb1;
                    suA += pa0 + pa1;
                    suB += pb0 + pb1;
                }
            } else {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float pa = (sc[n][e] > -1e29f) ? exp2f(sc[n][e] - mnA) : 0.0f;
                        const float pb = (sc[n][2 + e] > -1e29f) ? exp2f(sc[n][2 + e] - mnB) : 0.0f;
                        sc[n][e] = pa;
                        sc[n][2 + e] = pb;
                        suA += pa;
                        suB += pb;
                    }
                }
            }
            lrA = lrA * corA + suA;
            lrB = lrB * corB + suB;

#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= corA; acc[n][1] *= corA;
                acc[n][2] *= corB; acc[n][3] *= corB;
            }

            // O += (P * 2^15) @ V via ldmatrix.x4.trans + m16n8k16 FP32 accum.
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a[4];
                a[0] = pack_h2_sat(sc[2 * kk][0] * kPScale, sc[2 * kk][1] * kPScale);
                a[1] = pack_h2_sat(sc[2 * kk][2] * kPScale, sc[2 * kk][3] * kPScale);
                a[2] = pack_h2_sat(sc[2 * kk + 1][0] * kPScale, sc[2 * kk + 1][1] * kPScale);
                a[3] = pack_h2_sat(sc[2 * kk + 1][2] * kPScale, sc[2 * kk + 1][3] * kPScale);
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    uint32_t b[4];
                    ldsm_x4_t(b, &sm.v[buf][16 * kk + (lane & 15)][np * 16 + (lane >> 4) * 8]);
                    mma_f16_f32_m16n8k16(acc[2 * np + 0], a, b[0], b[1]);
                    mma_f16_f32_m16n8k16(acc[2 * np + 1], a, b[2], b[3]);
                }
            }
        }
        buf = nxt;
    }

    if (compute) {
        lrA += __shfl_xor_sync(0xffffffffu, lrA, 1);
        lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
        lrB += __shfl_xor_sync(0xffffffffu, lrB, 1);
        lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
        const float inv_ps = 1.0f / kPScale;
        constexpr float kLn2 = 0.6931471805599453f;
        if (c == 0) {
            part_m[idxA] = (mrA > -1e29f) ? (mrA * kLn2) : neg_inf_f32();
            part_l[idxA] = (mrA > -1e29f) ? lrA : 0.0f;
            part_m[idxB] = (mrB > -1e29f) ? (mrB * kLn2) : neg_inf_f32();
            part_l[idxB] = (mrB > -1e29f) ? lrB : 0.0f;
        }
        float* oA = part_o + idxA * kHeadDim;
        float* oB = part_o + idxB * kHeadDim;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            *reinterpret_cast<float2*>(oA + 8 * n + 2 * c) = make_float2(acc[n][0] * inv_ps, acc[n][1] * inv_ps);
            *reinterpret_cast<float2*>(oB + 8 * n + 2 * c) = make_float2(acc[n][2] * inv_ps, acc[n][3] * inv_ps);
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap;
    (void)causal; (void)scale; (void)num_splits; (void)split_stride;
#endif
}

// ============================================================================
// 3. DFlash-2 4:1 GQA Non-Causal FP16 Tensor-Core Split-K Attention
//    (n_head = 32, n_kv = 8, G = 4, head_dim = 128, T = 16 block tokens).
//    Grid: (n_kv=8, ceil(T / 16), num_splits), Block: 128 (4 warps).
//    - Each warp handles 4 consecutive tokens x 4 Q heads = 16 rows (100% full m16n8k16 M-tile!).
//    - All 16 tokens in a DFlash-2 block share 1 single KV ring stream per KV head!
//    - Drop-in compatible with `strata::glimmer::kernels::launch_gqa_split_reduce`.
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_dflash_gqa4_splitk_tc(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k,
    const __half* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_kv_len,
    int T, int n_head, int n_kv, int sw_win, int kv_cap,
    float scale, int num_splits, int split_stride,
    const int* __restrict__ d_min_pos = nullptr) {
#if GLIMMER_FATC_SM75
    __shared__ SplitTcSmem sm;

    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const int end_p = *d_kv_len;
    const int kvh = static_cast<int>(blockIdx.x);
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int sp = static_cast<int>(blockIdx.z);
    if (row_base >= T) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int c = lane & 3;   // 0..3
    const int kv_mask = sw_pow2_mask(kv_cap);

    // 4 tokens x 4 Q heads per warp:
    //   rowA in {0, 1} of warp's 4 tokens (g >> 2), head = kvh*4 + (g & 3)
    //   rowB in {2, 3} of warp's 4 tokens (2 + (g >> 2)), head = kvh*4 + (g & 3)
    const int rowA = row_base + warp * 4 + (g >> 2);
    const int rowB = row_base + warp * 4 + 2 + (g >> 2);
    const int hq = kvh * 4 + (g & 3);
    const bool vA = (rowA < T);
    const bool vB = (rowB < T);
    const size_t idxA = (static_cast<size_t>(vA ? rowA : 0) * n_head + hq) * sp_stride + sp;
    const size_t idxB = (static_cast<size_t>(vB ? rowB : 0) * n_head + hq) * sp_stride + sp;

    int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    if (d_min_pos != nullptr) {
        const int mp = min(*d_min_pos, max(0, end_p - 1));
        if (mp > p0) p0 = mp;
    }
    const int n_pos = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end = min(sp_start + chunk_sz, n_pos);

    if (sp_start >= sp_end) {
        if (c == 0) {
            if (vA) { part_m[idxA] = neg_inf_f32(); part_l[idxA] = 0.0f; }
            if (vB) { part_m[idxB] = neg_inf_f32(); part_l[idxB] = 0.0f; }
        }
        return;
    }

    uint32_t qf[8][4] = {};
    if (vA) {
        const float* qa = q + (static_cast<size_t>(rowA) * n_head + hq) * kHeadDim;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float2 f0 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 2 * c));
            const float2 f1 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 8 + 2 * c));
            qf[d][0] = pack_h2(f0.x, f0.y);
            qf[d][2] = pack_h2(f1.x, f1.y);
        }
    }
    if (vB) {
        const float* qb = q + (static_cast<size_t>(rowB) * n_head + hq) * kHeadDim;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float2 f0 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 2 * c));
            const float2 f1 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 8 + 2 * c));
            qf[d][1] = pack_h2(f0.x, f0.y);
            qf[d][3] = pack_h2(f1.x, f1.y);
        }
    }

    const bool warp_active = ((row_base + warp * 4) < T);
    float mrA = -1e30f, mrB = -1e30f;
    float lrA = 0.0f, lrB = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

    int buf = 0;
    split_load_kv_tile<kKvFp16>(sm.k[0], sm.v[0], cache_k, cache_v,
                                n_kv, kvh, p0, sp_start, sp_end, kv_cap, kv_mask, tid);

    for (int tile = sp_start; tile < sp_end; tile += kSplitTile) {
        cp_wait0();
        __syncthreads();
        const int nxt = buf ^ 1;
        if (tile + kSplitTile < sp_end) {
            split_load_kv_tile<kKvFp16>(sm.k[nxt], sm.v[nxt], cache_k, cache_v,
                                        n_kv, kvh, p0, tile + kSplitTile, sp_end, kv_cap, kv_mask, tid);
        }

        if (warp_active) {
            float sc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) { sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f; }
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    ldsm_x4(b, &sm.k[buf][8 * (2 * np + (lane >> 4)) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
                    mma_f16_f32_m16n8k16(sc[2 * np + 0], qf[d], b[0], b[1]);
                    mma_f16_f32_m16n8k16(sc[2 * np + 1], qf[d], b[2], b[3]);
                }
            }

            float mxA = -1e30f, mxB = -1e30f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = 8 * n + 2 * c + e;
                    const bool ok = (tile + j < sp_end);
                    const float a = (ok && vA) ? (sc[n][e] * scale) : -1e30f;
                    const float b = (ok && vB) ? (sc[n][2 + e] * scale) : -1e30f;
                    sc[n][e] = a;
                    sc[n][2 + e] = b;
                    mxA = fmaxf(mxA, a);
                    mxB = fmaxf(mxB, b);
                }
            }
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

            const float mnA = fmaxf(mrA, mxA);
            const float mnB = fmaxf(mrB, mxB);
            const float corA = (mrA > -1e29f && mnA > -1e29f) ? __expf(mrA - mnA) : 0.0f;
            const float corB = (mrB > -1e29f && mnB > -1e29f) ? __expf(mrB - mnB) : 0.0f;
            mrA = mnA;
            mrB = mnB;

            float suA = 0.0f, suB = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float pa = (sc[n][e] > -1e29f) ? __expf(sc[n][e] - mnA) : 0.0f;
                    const float pb = (sc[n][2 + e] > -1e29f) ? __expf(sc[n][2 + e] - mnB) : 0.0f;
                    sc[n][e] = pa;
                    sc[n][2 + e] = pb;
                    suA += pa;
                    suB += pb;
                }
            }
            lrA = lrA * corA + suA;
            lrB = lrB * corB + suB;

#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= corA; acc[n][1] *= corA;
                acc[n][2] *= corB; acc[n][3] *= corB;
            }

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a[4];
                a[0] = pack_h2_sat(sc[2 * kk][0] * kPScale, sc[2 * kk][1] * kPScale);
                a[1] = pack_h2_sat(sc[2 * kk][2] * kPScale, sc[2 * kk][3] * kPScale);
                a[2] = pack_h2_sat(sc[2 * kk + 1][0] * kPScale, sc[2 * kk + 1][1] * kPScale);
                a[3] = pack_h2_sat(sc[2 * kk + 1][2] * kPScale, sc[2 * kk + 1][3] * kPScale);
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    uint32_t b[4];
                    ldsm_x4_t(b, &sm.v[buf][16 * kk + (lane & 15)][np * 16 + (lane >> 4) * 8]);
                    mma_f16_f32_m16n8k16(acc[2 * np + 0], a, b[0], b[1]);
                    mma_f16_f32_m16n8k16(acc[2 * np + 1], a, b[2], b[3]);
                }
            }
        }
        buf = nxt;
    }

    if (warp_active) {
        lrA += __shfl_xor_sync(0xffffffffu, lrA, 1);
        lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
        lrB += __shfl_xor_sync(0xffffffffu, lrB, 1);
        lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
        const float inv_ps = 1.0f / kPScale;
        if (vA) {
            if (c == 0) {
                part_m[idxA] = (mrA > -1e29f) ? mrA : neg_inf_f32();
                part_l[idxA] = (mrA > -1e29f) ? lrA : 0.0f;
            }
            float* oA = part_o + idxA * kHeadDim;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(oA + 8 * n + 2 * c) = make_float2(acc[n][0] * inv_ps, acc[n][1] * inv_ps);
            }
        }
        if (vB) {
            if (c == 0) {
                part_m[idxB] = (mrB > -1e29f) ? mrB : neg_inf_f32();
                part_l[idxB] = (mrB > -1e29f) ? lrB : 0.0f;
            }
            float* oB = part_o + idxB * kHeadDim;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(oB + 8 * n + 2 * c) = make_float2(acc[n][2] * inv_ps, acc[n][3] * inv_ps);
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_kv_len; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap;
    (void)scale; (void)num_splits; (void)split_stride; (void)d_min_pos;
#endif
}

// ============================================================================
// 4. Once-per-layer Quantized Global KV -> Contiguous FP16 Staging (for bm128 prefill).
//    Decodes tokens [tok0, tok0 + grid tokens) (bounded by *d_pos + T) x n_kv x 128 from Q8_0 / Q4_1 / NvFp4 into contiguous FP16 K & V.
// ============================================================================
template <int KV_FMT>
__global__ void __launch_bounds__(256) k_stage_kv_to_fp16(
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v,
    const int* __restrict__ d_pos,
    int T, int n_kv, int tok0) {
    const int n_tokens = *d_pos + T - tok0;
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int piece = tid & 7;      // 8 pieces of 16 elems per 128-dim head
    const int row_idx = tid >> 3;   // tok * n_kv + kvh
    if (row_idx >= n_tokens * n_kv) return;
    const int tok = row_idx / n_kv;
    const int kvh = row_idx - tok * n_kv;

    uint4 klo, khi, vlo, vhi;
    decode_kv_piece16_to_h16<KV_FMT>(static_cast<const uint8_t*>(cache_k), tok0 + tok, n_kv, kvh, piece, klo, khi);
    decode_kv_piece16_to_h16<KV_FMT>(static_cast<const uint8_t*>(cache_v), tok0 + tok, n_kv, kvh, piece, vlo, vhi);
    const size_t dst_off = (static_cast<size_t>(tok) * n_kv + kvh) * kHeadDim + piece * 16;
    *reinterpret_cast<uint4*>(out_k + dst_off + 0) = klo;
    *reinterpret_cast<uint4*>(out_k + dst_off + 8) = khi;
    *reinterpret_cast<uint4*>(out_v + dst_off + 0) = vlo;
    *reinterpret_cast<uint4*>(out_v + dst_off + 8) = vhi;
}

// ============================================================================
// 5. 16:1 GQA Tensor-Core Split-K Paged / SWA Batched Decode (C2..C64, 0 spills, 17 KiB SMEM).
//    Grid: (n_kv=2, B, num_splits), Block: 64 (2 warps, 100% active in BOTH load AND TC MMA!).
//    - Warp 0 owns keys [0..15] of each 32-key tile; Warp 1 owns keys [16..31].
//    - Both warps run full M=16 m16n8k16 QK & PV MMAs across all 16 Q heads simultaneously.
//    - 2-warp merge in unioned SMEM -> outputs (part_o, part_m, part_l) for k_gqa_split_reduce_gated.
// ============================================================================
union alignas(16) PagedTcSmem {
    struct {
        __half k[kSplitTile][kSplitLd];
        __half v[kSplitTile][kSplitLd];
    } kv;
    struct {
        float o[2][16][kHeadDim];
        float m[2][16];
        float l[2][16];
    } merge;
};
static_assert(sizeof(PagedTcSmem) <= 18432u, "PagedTcSmem <= 18 KiB for 5 CTAs/SM");

template <int KV_FMT, bool IS_SWA>
__global__ void __launch_bounds__(64, 4) k_gqa16_paged_splitk_tc(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_slot_ids,
    const int* __restrict__ d_slot_pos,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int sw_win, int swa_cap,
    float scale, int num_splits) {
#if GLIMMER_FATC_SM75
    __shared__ PagedTcSmem u;
    __shared__ uint8_t s_valid[kSplitTile];

    const int kvh = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5; // 0..1
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int c = lane & 3;    // 0..3

    const int slot = d_slot_ids[b];
    const int q_pos = d_slot_pos[b];
    if (slot < 0 || q_pos < 0) {
        if (tid < 16) {
            const int h = kvh * 16 + tid;
            const size_t idx = (static_cast<size_t>(b) * n_head + h) * num_splits + sp;
            part_m[idx] = neg_inf_f32();
            part_l[idx] = 0.0f;
        }
        return;
    }

    const int end_p = q_pos + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end = min(sp_start + chunk_sz, n_pos);

    if (sp_start >= sp_end) {
        if (tid < 16) {
            const int h = kvh * 16 + tid;
            const size_t idx = (static_cast<size_t>(b) * n_head + h) * num_splits + sp;
            part_m[idx] = neg_inf_f32();
            part_l[idx] = 0.0f;
        }
        return;
    }

    const int sw_mask = IS_SWA ? sw_pow2_mask(swa_cap) : -1;
    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    const float scale_log2e = scale * 1.4426950408889634f;
    const int hA = kvh * 16 + g;
    const int hB = hA + 8;
    uint32_t qf[8][4];
    {
        const float* qa = q + (static_cast<size_t>(b) * n_head + hA) * kHeadDim;
        const float* qb = q + (static_cast<size_t>(b) * n_head + hB) * kHeadDim;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float2 fa0 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 2 * c));
            const float2 fa1 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 8 + 2 * c));
            const float2 fb0 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 2 * c));
            const float2 fb1 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 8 + 2 * c));
            qf[d][0] = pack_h2(fa0.x * scale_log2e, fa0.y * scale_log2e);
            qf[d][1] = pack_h2(fb0.x * scale_log2e, fb0.y * scale_log2e);
            qf[d][2] = pack_h2(fa1.x * scale_log2e, fa1.y * scale_log2e);
            qf[d][3] = pack_h2(fb1.x * scale_log2e, fb1.y * scale_log2e);
        }
    }

    float mrA = -1e30f, mrB = -1e30f;
    float lrA = 0.0f, lrB = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

    const int w_k0 = warp * 16; // warp 0: keys 0..15; warp 1: keys 16..31

    for (int tile = sp_start; tile < sp_end; tile += kSplitTile) {
        // Cooperative load of 32 keys into u.kv.k / u.kv.v by all 64 threads.
        if constexpr (KV_FMT == kKvFp16) {
            const __half* ck = static_cast<const __half*>(cache_k);
            const __half* cv = static_cast<const __half*>(cache_v);
            const int piece = tid & 15; // 16 x uint4 per 128-dim row
            const int j0 = tid >> 4;    // 0..3
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int j = j0 + p * 4;
                bool ok = (tile + j < sp_end);
                size_t phys_tok = 0;
                if (ok) {
                    const int abs_k = p0 + tile + j;
                    if constexpr (IS_SWA) {
                        const int rslot = sw_slot_fast(abs_k, swa_cap, sw_mask);
                        phys_tok = static_cast<size_t>(slot) * static_cast<size_t>(swa_cap) + static_cast<size_t>(rslot);
                    } else {
                        const int p_idx = (page_size == 64) ? (abs_k >> 6) : (abs_k / page_size);
                        const int p_off = (page_size == 64) ? (abs_k & 63) : (abs_k - p_idx * page_size);
                        const int phys_page = __ldg(slot_pt + p_idx);
                        if (phys_page < 0) ok = false;
                        else phys_tok = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) + static_cast<size_t>(p_off);
                    }
                }
                if (piece == 0) s_valid[j] = ok ? 1u : 0u;
                if (ok) {
                    const size_t off = (phys_tok * n_kv + kvh) * kHeadDim + piece * 8;
                    cp16_async(&u.kv.k[j][piece * 8], ck + off);
                    cp16_async(&u.kv.v[j][piece * 8], cv + off);
                } else {
                    *reinterpret_cast<uint4*>(&u.kv.k[j][piece * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&u.kv.v[j][piece * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_commit();
            cp_wait0();
        } else {
            const uint8_t* ck = static_cast<const uint8_t*>(cache_k);
            const uint8_t* cv = static_cast<const uint8_t*>(cache_v);
            const int piece = tid & 7; // 8 pieces of 16 elems
            const int j0 = tid >> 3;   // 0..7
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int j = j0 + p * 8;
                bool ok = (tile + j < sp_end);
                int phys_tok = 0;
                if (ok) {
                    const int abs_k = p0 + tile + j;
                    if constexpr (IS_SWA) {
                        const int rslot = sw_slot_fast(abs_k, swa_cap, sw_mask);
                        phys_tok = slot * swa_cap + rslot;
                    } else {
                        const int p_idx = (page_size == 64) ? (abs_k >> 6) : (abs_k / page_size);
                        const int p_off = (page_size == 64) ? (abs_k & 63) : (abs_k - p_idx * page_size);
                        const int phys_page = __ldg(slot_pt + p_idx);
                        if (phys_page < 0) ok = false;
                        else phys_tok = phys_page * page_size + p_off;
                    }
                }
                if (piece == 0) s_valid[j] = ok ? 1u : 0u;
                uint4 klo = make_uint4(0u, 0u, 0u, 0u), khi = make_uint4(0u, 0u, 0u, 0u);
                uint4 vlo = make_uint4(0u, 0u, 0u, 0u), vhi = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    decode_kv_piece16_to_h16<KV_FMT>(ck, phys_tok, n_kv, kvh, piece, klo, khi);
                    decode_kv_piece16_to_h16<KV_FMT>(cv, phys_tok, n_kv, kvh, piece, vlo, vhi);
                }
                *reinterpret_cast<uint4*>(&u.kv.k[j][piece * 16 + 0]) = klo;
                *reinterpret_cast<uint4*>(&u.kv.k[j][piece * 16 + 8]) = khi;
                *reinterpret_cast<uint4*>(&u.kv.v[j][piece * 16 + 0]) = vlo;
                *reinterpret_cast<uint4*>(&u.kv.v[j][piece * 16 + 8]) = vhi;
            }
        }
        __syncthreads();

        // Each warp processes 16 keys [w_k0 .. w_k0 + 15] across all 16 Q heads!
        if (tile + w_k0 < sp_end) {
            float sc[2][4];
            sc[0][0] = sc[0][1] = sc[0][2] = sc[0][3] = 0.0f;
            sc[1][0] = sc[1][1] = sc[1][2] = sc[1][3] = 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                uint32_t b_k[4];
                ldsm_x4(b_k, &u.kv.k[w_k0 + 8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
                mma_f16_f32_m16n8k16(sc[0], qf[d], b_k[0], b_k[1]);
                mma_f16_f32_m16n8k16(sc[1], qf[d], b_k[2], b_k[3]);
            }

            float mxA = -1e30f, mxB = -1e30f;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = w_k0 + 8 * n + 2 * c + e;
                    const bool ok = (s_valid[j] != 0u);
                    const float a = ok ? sc[n][e] : -1e30f;
                    const float bv = ok ? sc[n][2 + e] : -1e30f;
                    sc[n][e] = a;
                    sc[n][2 + e] = bv;
                    mxA = fmaxf(mxA, a);
                    mxB = fmaxf(mxB, bv);
                }
            }
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

            const float mnA = fmaxf(mrA, mxA);
            const float mnB = fmaxf(mrB, mxB);
            const float corA = (mrA > -1e29f && mnA > -1e29f) ? exp2f(mrA - mnA) : 0.0f;
            const float corB = (mrB > -1e29f && mnB > -1e29f) ? exp2f(mrB - mnB) : 0.0f;
            mrA = mnA;
            mrB = mnB;

            float suA = 0.0f, suB = 0.0f;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float pa = (sc[n][e] > -1e29f) ? exp2f(sc[n][e] - mnA) : 0.0f;
                    const float pb = (sc[n][2 + e] > -1e29f) ? exp2f(sc[n][2 + e] - mnB) : 0.0f;
                    sc[n][e] = pa;
                    sc[n][2 + e] = pb;
                    suA += pa;
                    suB += pb;
                }
            }
            lrA = lrA * corA + suA;
            lrB = lrB * corB + suB;

#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= corA; acc[n][1] *= corA;
                acc[n][2] *= corB; acc[n][3] *= corB;
            }

            uint32_t a_p[4];
            a_p[0] = pack_h2_sat(sc[0][0] * kPScale, sc[0][1] * kPScale);
            a_p[1] = pack_h2_sat(sc[0][2] * kPScale, sc[0][3] * kPScale);
            a_p[2] = pack_h2_sat(sc[1][0] * kPScale, sc[1][1] * kPScale);
            a_p[3] = pack_h2_sat(sc[1][2] * kPScale, sc[1][3] * kPScale);
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                uint32_t b_v[4];
                ldsm_x4_t(b_v, &u.kv.v[w_k0 + (lane & 15)][np * 16 + (lane >> 4) * 8]);
                mma_f16_f32_m16n8k16(acc[2 * np + 0], a_p, b_v[0], b_v[1]);
                mma_f16_f32_m16n8k16(acc[2 * np + 1], a_p, b_v[2], b_v[3]);
            }
        }
        __syncthreads();
    }

    // Merge the 2 warps via unioned SMEM u.merge.
    lrA += __shfl_xor_sync(0xffffffffu, lrA, 1);
    lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
    lrB += __shfl_xor_sync(0xffffffffu, lrB, 1);
    lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
    if (c == 0) {
        u.merge.m[warp][g] = mrA;
        u.merge.l[warp][g] = (mrA > -1e29f) ? lrA : 0.0f;
        u.merge.m[warp][g + 8] = mrB;
        u.merge.l[warp][g + 8] = (mrB > -1e29f) ? lrB : 0.0f;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        *reinterpret_cast<float2*>(&u.merge.o[warp][g][8 * n + 2 * c]) = make_float2(acc[n][0], acc[n][1]);
        *reinterpret_cast<float2*>(&u.merge.o[warp][g + 8][8 * n + 2 * c]) = make_float2(acc[n][2], acc[n][3]);
    }
    __syncthreads();

    // 64 threads -> 16 local heads x 4 thread-groups of 32 dims (8 float4s per thread).
    const int hl = tid >> 2; // 0..15
    const int cg = tid & 3;  // 0..3
    const float m0 = u.merge.m[0][hl];
    const float m1 = u.merge.m[1][hl];
    const float mx = fmaxf(m0, m1);
    const float w0 = (m0 > -1e29f && mx > -1e29f) ? exp2f(m0 - mx) : 0.0f;
    const float w1 = (m1 > -1e29f && mx > -1e29f) ? exp2f(m1 - mx) : 0.0f;
    const float l_tot = u.merge.l[0][hl] * w0 + u.merge.l[1][hl] * w1;
    const int h = kvh * 16 + hl;
    const size_t idx = (static_cast<size_t>(b) * n_head + h) * num_splits + sp;
    constexpr float kLn2 = 0.6931471805599453f;
    if (cg == 0) {
        part_m[idx] = (mx > -1e29f) ? (mx * kLn2) : neg_inf_f32();
        part_l[idx] = (mx > -1e29f) ? l_tot : 0.0f;
    }
    const float inv_ps = 1.0f / kPScale;
    const float s0 = w0 * inv_ps;
    const float s1 = w1 * inv_ps;
    float4* dst4 = reinterpret_cast<float4*>(part_o + idx * kHeadDim);
    const float4* src0 = reinterpret_cast<const float4*>(u.merge.o[0][hl]);
    const float4* src1 = reinterpret_cast<const float4*>(u.merge.o[1][hl]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d4 = cg + i * 4;
        const float4 a = src0[d4];
        const float4 bv = src1[d4];
        dst4[d4] = make_float4(a.x * s0 + bv.x * s1, a.y * s0 + bv.y * s1,
                               a.z * s0 + bv.z * s1, a.w * s0 + bv.w * s1);
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_slot_ids; (void)d_slot_pos; (void)d_page_tables; (void)max_pages_per_slot;
    (void)page_size; (void)n_head; (void)n_kv; (void)sw_win; (void)swa_cap; (void)scale; (void)num_splits;
#endif
}

// Fused Split-K reduction (+ optional sigmoid(attn_gate)) for up to 128 splits (0 spills).
// Grid: (n_head, B), Block: 128 (1 thread per head_dim element).
__global__ void __launch_bounds__(128) k_gqa_split_reduce_gated(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    int n_head, int num_splits) {
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int n_sp = min(num_splits, 128);
    const size_t base_ml = (static_cast<size_t>(b) * n_head + h) * num_splits;

    __shared__ float sm[128], sw[128], s_inv_denom;
    if (d < n_sp) {
        sm[d] = __ldg(part_m + base_ml + d);
    }
    __syncthreads();

    if (d == 0) {
        float mx = neg_inf_f32();
        for (int sp = 0; sp < n_sp; ++sp) {
            mx = fmaxf(mx, sm[sp]);
        }
        float denom = 0.0f;
        if (mx > -1e29f) {
            for (int sp = 0; sp < n_sp; ++sp) {
                const float m = sm[sp];
                const float w = (m > -1e29f) ? expf(m - mx) : 0.0f;
                sw[sp] = w;
                denom = fmaf(__ldg(part_l + base_ml + sp), w, denom);
            }
        } else {
            for (int sp = 0; sp < n_sp; ++sp) sw[sp] = 0.0f;
        }
        s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int sp = 0; sp < n_sp; ++sp) {
        const float w = sw[sp];
        if (w > 0.0f) {
            acc = fmaf(__ldg(part_o + (base_ml + sp) * kHeadDim + d), w, acc);
        }
    }
    const size_t out_off = (static_cast<size_t>(b) * n_head + h) * kHeadDim + d;
    float res = acc * s_inv_denom;
    if (attn_gate != nullptr) {
        const float gv = __ldg(attn_gate + out_off);
        res *= 1.0f / (1.0f + expf(-gv));
    }
    out[out_off] = res;
}

#undef GLIMMER_FATC_SM80
#undef GLIMMER_FATC_SM75

} // namespace detail

// Raises the dynamic SMEM limit of the BM=128 kernels to 64 KiB (once per device); false when the device rejects it.
// Per device: cudaFuncSetAttribute only affects the current device, and a dual-GPU split launches these kernels on both.
inline bool prefill_bm128_ready() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void)cudaGetLastError();
        return false;
    }
    static std::atomic<int> state[32] = {}; // per device: 0=untried, 1=ok, -1=failed
    int s = state[dev].load(std::memory_order_acquire);
    if (s == 0) {
        s = 1;
        if (cudaFuncSetAttribute(detail::k_flash_prefill_gqa16_tc_bm128<false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) != cudaSuccess ||
            cudaFuncSetAttribute(detail::k_flash_prefill_gqa16_tc_bm128<true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) != cudaSuccess) {
            (void)cudaGetLastError();
            s = -1;
        }
        state[dev].store(s, std::memory_order_release);
    }
    return s == 1;
}

// 1. Launch 419-TFLOPS FP16-accum FlashAttention-2 Prefill (SWA BN=32 FP16-accum; Global BN=64 FP32-outer-accum).
inline bool launch_flash_prefill_gqa16_tc(
    int kv_fmt,
    const float* q, const void* cache_k, const void* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int sm_major, cudaStream_t stream,
    int hm_cap = 0, int sm_minor = 0) {
    if (!available(sm_major, sm_minor) || !q || !cache_k || !cache_v || !out || !d_pos) return false;
    if (T <= 0 || head_dim != detail::kHeadDim || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    if (!supports_kv_fmt(kv_fmt)) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0u || (reinterpret_cast<uintptr_t>(out) & 7u) != 0u) return false;
    if (kv_fmt == kKvFp16 && ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 15u) != 0u) return false;
    if (kv_fmt == kKvQ8_0 && ((detail::kv8_stride(n_kv) & 15) != 0 || ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 15u) != 0u)) return false;
    if (kv_fmt == kKvQ4_1 && ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 3u) != 0u) return false;

    const bool use_bn64 = (sw_win <= 0 || sw_win > 2048);

    // Use BM=128, BN=64 (64 KiB dyn SMEM) for Global FP16 KV when T > 64 to halve K/V HBM traffic.
    if (use_bn64 && kv_fmt == kKvFp16 && T > 64) {
        if (prefill_bm128_ready()) {
            const dim3 grid128(static_cast<unsigned>(n_head), static_cast<unsigned>((T + 127) / 128));
            detail::k_flash_prefill_gqa16_tc_bm128<false><<<grid128, 256, 65536, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale,
                nullptr, nullptr, 0, 0, true, hm_cap);
            return cudaGetLastError() == cudaSuccess;
        }
    }

    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>((T + 63) / 64));

    if (use_bn64) {
        switch (kv_fmt) {
            case kKvFp16:
                detail::k_flash_prefill_gqa16_tc<kKvFp16, 64><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, hm_cap);
                break;
            case kKvQ8_0:
                detail::k_flash_prefill_gqa16_tc<kKvQ8_0, 64><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
                break;
            case kKvQ4_1:
                detail::k_flash_prefill_gqa16_tc<kKvQ4_1, 64><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
                break;
            case kKvNvFp4:
                detail::k_flash_prefill_gqa16_tc<kKvNvFp4, 64><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
                break;
            default:
                return false;
        }
    } else {
        switch (kv_fmt) {
            case kKvFp16:
                detail::k_flash_prefill_gqa16_tc<kKvFp16, 32><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
                break;
            case kKvQ8_0:
                detail::k_flash_prefill_gqa16_tc<kKvQ8_0, 32><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
                break;
            case kKvQ4_1:
                detail::k_flash_prefill_gqa16_tc<kKvQ4_1, 32><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
                break;
            case kKvNvFp4:
                detail::k_flash_prefill_gqa16_tc<kKvNvFp4, 32><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
                break;
            default:
                return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

// 1b. One key segment [seg_beg, seg_end) of the global FP16 BM=128 prefill (cache row 0 = key seg_beg).
//     Launch segments in ascending order from 0; `out`, st_m and st_l ([T, n_head] each) carry the state.
inline bool launch_flash_prefill_gqa16_seg(
    const float* q, const __half* seg_k, const __half* seg_v, float* out, float* st_m, float* st_l,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int seg_beg, int seg_end, bool seg_last, float scale, cudaStream_t stream) {
    if (!q || !seg_k || !seg_v || !out || !st_m || !st_l || !d_pos) return false;
    if (T <= 0 || head_dim != detail::kHeadDim || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    if (seg_beg < 0 || (seg_beg & 63) != 0 || seg_end <= seg_beg || (!seg_last && (seg_end & 63) != 0)) return false;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(seg_k) | reinterpret_cast<uintptr_t>(seg_v)) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 7u) != 0u) return false;
    if (!prefill_bm128_ready()) return false;
    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>((T + 127) / 128));
    detail::k_flash_prefill_gqa16_tc_bm128<true><<<grid, 256, 65536, stream>>>(
        q, seg_k, seg_v, out, d_pos, T, n_head, n_kv, 0, 0, scale, st_m, st_l, seg_beg, seg_end, seg_last);
    return cudaGetLastError() == cudaSuccess;
}

// 2. Launch 16:1 GQA Tensor-Core Split-K Decode & Verify (Stage 1; pair with kernels::launch_gqa_split_reduce).
inline bool launch_gqa16_splitk_tc(
    int kv_fmt,
    const float* q, const void* cache_k, const void* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale,
    int num_splits, int sm_major, cudaStream_t stream,
    int split_stride = 0,
    int sm_minor = 0,
    const uint16_t* d_tree_mask = nullptr,
    const int32_t* d_tree_depth = nullptr) {
    if (!available(sm_major, sm_minor) || !q || !cache_k || !cache_v || !part_o || !part_m || !part_l || !d_pos) return false;
    if (T <= 0 || head_dim != detail::kHeadDim || n_kv <= 0 || n_head != n_kv * 16) return false;
    if (num_splits <= 0 || num_splits > 96 || !supports_kv_fmt(kv_fmt)) return false;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(part_o)) & 7u) != 0u) return false;
    if (kv_fmt == kKvFp16 && ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 15u) != 0u) return false;
    if (kv_fmt == kKvQ8_0 && ((detail::kv8_stride(n_kv) & 15) != 0 || ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 15u) != 0u)) return false;
    if (kv_fmt == kKvQ4_1 && ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 3u) != 0u) return false;

    const int eff_stride = (split_stride > 0) ? split_stride : num_splits;

#define GLIMMER_FATC_SPLIT16_LAUNCH(FMT, RT) \
    detail::k_gqa16_splitk_tc<FMT, RT><<<dim3(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + (RT) - 1) / (RT)), static_cast<unsigned>(num_splits)), 128, 0, stream>>>( \
        q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, causal, scale, num_splits, eff_stride, d_tree_mask, d_tree_depth)

    if (T == 1) {
        switch (kv_fmt) {
            case kKvFp16:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvFp16, 1);  break;
            case kKvQ8_0:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvQ8_0, 1);  break;
            case kKvQ4_1:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvQ4_1, 1);  break;
            case kKvNvFp4: GLIMMER_FATC_SPLIT16_LAUNCH(kKvNvFp4, 1); break;
            default: return false;
        }
    } else if (T <= 3) {
        switch (kv_fmt) {
            case kKvFp16:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvFp16, 2);  break;
            case kKvQ8_0:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvQ8_0, 2);  break;
            case kKvQ4_1:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvQ4_1, 2);  break;
            case kKvNvFp4: GLIMMER_FATC_SPLIT16_LAUNCH(kKvNvFp4, 2); break;
            default: return false;
        }
    } else {
        switch (kv_fmt) {
            case kKvFp16:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvFp16, 4);  break;
            case kKvQ8_0:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvQ8_0, 4);  break;
            case kKvQ4_1:  GLIMMER_FATC_SPLIT16_LAUNCH(kKvQ4_1, 4);  break;
            case kKvNvFp4: GLIMMER_FATC_SPLIT16_LAUNCH(kKvNvFp4, 4); break;
            default: return false;
        }
    }
#undef GLIMMER_FATC_SPLIT16_LAUNCH
    return cudaGetLastError() == cudaSuccess;
}

// 3. Launch DFlash-2 4:1 GQA Non-Causal FP16 Tensor-Core Split-K Attention (Stage 1; pair with launch_gqa_split_reduce).
inline bool launch_dflash_gqa4_splitk_tc(
    const float* q, const __half* cache_k, const __half* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_kv_len, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale,
    int num_splits, int sm_major, cudaStream_t stream,
    int split_stride = 0, const int* d_min_pos = nullptr, int sm_minor = 0) {
    if (!available(sm_major, sm_minor) || !q || !cache_k || !cache_v || !part_o || !part_m || !part_l || !d_kv_len) return false;
    if (T <= 0 || head_dim != detail::kHeadDim || n_kv <= 0 || n_head != n_kv * 4) return false;
    if (num_splits <= 0 || num_splits > 64) return false;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(part_o)) & 7u) != 0u) return false;
    if (((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 15u) != 0u) return false;

    const int eff_stride = (split_stride > 0) ? split_stride : num_splits;
    const dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(num_splits));
    detail::k_dflash_gqa4_splitk_tc<<<grid, 128, 0, stream>>>(
        q, cache_k, cache_v, part_o, part_m, part_l, d_kv_len, T, n_head, n_kv,
        sw_win, kv_cap, scale, num_splits, eff_stride, d_min_pos);
    return cudaGetLastError() == cudaSuccess;
}

// 4. Stage max_tokens rows of quantized global KV, starting at tok0 and bounded by pos0 + T, into contiguous FP16.
inline bool launch_stage_kv_to_fp16(
    int kv_fmt, const void* cache_k, const void* cache_v,
    __half* out_k, __half* out_v, const int* d_pos, int max_tokens, int T, int n_kv, cudaStream_t stream, int tok0 = 0) {
    if (kv_fmt == kKvFp16 || !supports_kv_fmt(kv_fmt) || !cache_k || !cache_v || !out_k || !out_v || !d_pos) return false;
    if (max_tokens <= 0 || tok0 < 0 || n_kv <= 0) return false;
    const size_t total_threads = static_cast<size_t>(max_tokens) * static_cast<size_t>(n_kv) * 8u;
    const unsigned blocks = static_cast<unsigned>((total_threads + 255u) / 256u);
    switch (kv_fmt) {
        case kKvQ8_0:
            detail::k_stage_kv_to_fp16<kKvQ8_0><<<blocks, 256, 0, stream>>>(cache_k, cache_v, out_k, out_v, d_pos, T, n_kv, tok0);
            break;
        case kKvQ4_1:
            detail::k_stage_kv_to_fp16<kKvQ4_1><<<blocks, 256, 0, stream>>>(cache_k, cache_v, out_k, out_v, d_pos, T, n_kv, tok0);
            break;
        case kKvNvFp4:
            detail::k_stage_kv_to_fp16<kKvNvFp4><<<blocks, 256, 0, stream>>>(cache_k, cache_v, out_k, out_v, d_pos, T, n_kv, tok0);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

// 5. Launch 16:1 GQA Tensor-Core Split-K Paged / SWA Batched Decode with fused attn_gate reduction.
inline bool launch_gqa16_paged_splitk_tc(
    int kv_fmt,
    const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    float* part_o, float* part_m, float* part_l,
    size_t part_o_floats, size_t part_ml_floats,
    const int* d_slot_ids, const int* d_slot_pos,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int B, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale,
    int sm_major, int sm_count, cudaStream_t stream, int sm_minor = 0) {
    if (!available(sm_major, sm_minor) || !q || !cache_k || !cache_v || !out || !part_o || !part_m || !part_l) return false;
    if (!d_slot_ids || !d_slot_pos || B <= 0 || head_dim != detail::kHeadDim || n_kv <= 0 || n_head != n_kv * 16) return false;
    if (!supports_kv_fmt(kv_fmt)) return false;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(out)) & 7u) != 0u) return false;
    if (kv_fmt == kKvFp16 && ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 15u) != 0u) return false;
    if (kv_fmt == kKvQ8_0 && ((detail::kv8_stride(n_kv) & 15) != 0 || ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 15u) != 0u)) return false;
    if (kv_fmt == kKvQ4_1 && ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 3u) != 0u) return false;

    const bool is_swa = (swa_cap > 0);
    const int base_ctas = n_kv * B;
    int num_splits = (base_ctas > 0) ? ((sm_count + base_ctas - 1) / base_ctas) : 1;
    if (num_splits < 1) num_splits = 1;
    if (is_swa && num_splits > 4) num_splits = 4;
    if (!is_swa && num_splits > 12) num_splits = 12;

    while (num_splits > 1) {
        const size_t need_ml = static_cast<size_t>(B) * static_cast<size_t>(n_head) * static_cast<size_t>(num_splits);
        const size_t need_o = need_ml * static_cast<size_t>(detail::kHeadDim);
        if (need_ml <= part_ml_floats && need_o <= part_o_floats) break;
        --num_splits;
    }
    if (static_cast<size_t>(B) * static_cast<size_t>(n_head) * static_cast<size_t>(num_splits) > part_ml_floats ||
        static_cast<size_t>(B) * static_cast<size_t>(n_head) * static_cast<size_t>(num_splits) * static_cast<size_t>(detail::kHeadDim) > part_o_floats) {
        return false;
    }

    const dim3 g1(static_cast<unsigned>(n_kv), static_cast<unsigned>(B), static_cast<unsigned>(num_splits));
#define GLIMMER_FATC_PAGED_LAUNCH(FMT, SWA_B) \
    detail::k_gqa16_paged_splitk_tc<FMT, SWA_B><<<g1, 64, 0, stream>>>( \
        q, cache_k, cache_v, part_o, part_m, part_l, d_slot_ids, d_slot_pos, \
        d_page_tables, max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale, num_splits)

    if (is_swa) {
        switch (kv_fmt) {
            case kKvFp16:  GLIMMER_FATC_PAGED_LAUNCH(kKvFp16, true);  break;
            case kKvQ8_0:  GLIMMER_FATC_PAGED_LAUNCH(kKvQ8_0, true);  break;
            case kKvQ4_1:  GLIMMER_FATC_PAGED_LAUNCH(kKvQ4_1, true);  break;
            case kKvNvFp4: GLIMMER_FATC_PAGED_LAUNCH(kKvNvFp4, true); break;
            default: return false;
        }
    } else {
        switch (kv_fmt) {
            case kKvFp16:  GLIMMER_FATC_PAGED_LAUNCH(kKvFp16, false);  break;
            case kKvQ8_0:  GLIMMER_FATC_PAGED_LAUNCH(kKvQ8_0, false);  break;
            case kKvQ4_1:  GLIMMER_FATC_PAGED_LAUNCH(kKvQ4_1, false);  break;
            case kKvNvFp4: GLIMMER_FATC_PAGED_LAUNCH(kKvNvFp4, false); break;
            default: return false;
        }
    }
#undef GLIMMER_FATC_PAGED_LAUNCH

    const dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(B));
    detail::k_gqa_split_reduce_gated<<<g2, 128, 0, stream>>>(part_o, part_m, part_l, attn_gate, out, n_head, num_splits);
    return cudaGetLastError() == cudaSuccess;
}

// 6. Launch wide Split-K reduction (supports up to 128 splits for RTX 5090 170-SM saturation).
inline void launch_gqa_split_reduce_wide(
    const float* part_o, const float* part_m, const float* part_l, float* out,
    int T, int n_head, int num_splits, cudaStream_t stream) {
    const dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(T));
    detail::k_gqa_split_reduce_gated<<<g2, 128, 0, stream>>>(part_o, part_m, part_l, nullptr, out, n_head, num_splits);
}

} // namespace strata::glimmer::fatc
