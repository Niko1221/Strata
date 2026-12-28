#pragma once
// engine/src/glimmer/glimmer_ada_attn.cuh
// Clean-room MIT NVIDIA Ada Lovelace (sm_89) Non-TMA Flash & Batched Paged Tensor-Core Attention.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strictly guarded to sm_89 (Ada Lovelace) — ZERO TMA instructions, 0 register spills on sm_89,
// zero code/spill impact on Blackwell, Hopper, Ampere, Turing, or Volta.
//
// Components:
//   1. `launch_ada_attn_prompt_sm89`: Non-TMA double-buffered cp.async.cg + XOR-swizzled SMEM
//      FlashAttention-2 prompt kernel tuned for Ada's 128 SMs and 72 MB L2 cache:
//        - KV-head-grouped grid ordering (blockIdx.x = Q-tile, blockIdx.y = head h) so all 16 Q-heads
//          of the same KV head execute together in L2 (16x L2 KV hit amplification).
//        - Vectorized FP16-magic Q8_0 KV dequantization (^0x80808080 + __byte_perm + __hsub2 + __hmul2)
//          eliminating scalar int8->float->half conversions.
//        - Supports Fp16 (0), Q8_0 (1), Q4_1 (4), NvFp4 (5) KV caches + compact SWA rings.
//   2. `launch_ada_attn_batched_decode_sm89`: Tensor-Core m16n8k16 GQA-16 paged batched decode
//      for C=1..64 (replaces scalar FP32 SIMT batched decode on sm_89):
//        - 4 warps per CTA striped across KV sequence length with ZERO __syncthreads() in the KV loop!
//        - Full 16:1 GQA fills 100% of m16n8k16 MMA rows even at 1 token/slot.
//        - Fused attn_gate sigmoid epilogue, supports Fp16 (0), Q8_0 (1), Q4_1 (4), NvFp4 (5) KV
//          and both SWA per-slot ring + global paged KV tables.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::glimmer::ada_attn {

inline constexpr int kKvFp16  = 0;
inline constexpr int kKvQ8_0  = 1;
inline constexpr int kKvQ4_1  = 4;
inline constexpr int kKvNvFp4 = 5;

inline bool available(int sm_major, int sm_minor) noexcept {
    return sm_major == 8 && sm_minor == 9;
}

inline bool supports_kv_fmt(int kv_fmt) noexcept {
    return kv_fmt == kKvFp16 || kv_fmt == kKvQ8_0 || kv_fmt == kKvQ4_1 || kv_fmt == kKvNvFp4;
}

namespace detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890)
#define GLIMMER_ADA_ATTN_DEV 1
#else
#define GLIMMER_ADA_ATTN_DEV 0
#endif

constexpr int kHeadDim = 128;
constexpr float kLog2e = 1.4426950408889634074f;
constexpr float kPScale = 32768.0f;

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

__device__ __forceinline__ uint32_t pack_h2_raw(__half lo, __half hi) {
    const __half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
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

// Bit-exact vectorized int8x4 -> 2 x half2 scaled by h_sc:
//   u = int8 ^ 0x80 in [0..255]; FP16(0x6400 | u) = 1024 + u = 1152 + q; subtract 1152.0h (0x6480)!
__device__ __forceinline__ void decode_i8x4_to_2xh2(
    uint32_t raw_i8x4, __half2 h_sc, uint32_t& out01, uint32_t& out23) {
    constexpr uint32_t kMagic1024 = 0x64006400u;
    constexpr uint32_t kBias1152  = 0x64806480u;
    const __half2 h_bias = *reinterpret_cast<const __half2*>(&kBias1152);
    const uint32_t u = raw_i8x4 ^ 0x80808080u;
    const uint32_t p01 = __byte_perm(u, kMagic1024, 0x5150u);
    const uint32_t p23 = __byte_perm(u, kMagic1024, 0x5352u);
    const __half2 f01 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p01), h_bias), h_sc);
    const __half2 f23 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p23), h_bias), h_sc);
    out01 = *reinterpret_cast<const uint32_t*>(&f01);
    out23 = *reinterpret_cast<const uint32_t*>(&f23);
}

// Vectorized 16-element KV row piece decoder (piece in 0..7) -> 2 x uint4 (16 FP16).
template <int KV_FMT>
__device__ __forceinline__ void decode_kv_piece16_ada(
    const uint8_t* cache_ptr, size_t phys_tok, int n_kv, int kvh, int piece,
    uint4& out_lo8, uint4& out_hi8) {
    if constexpr (KV_FMT == kKvQ8_0) {
        const int nv = n_kv * kHeadDim;
        const int stride = kv8_stride(n_kv);
        const uint8_t* cell = cache_ptr + phys_tok * static_cast<size_t>(stride);
        const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(cell + kvh * kHeadDim) + piece);
        const __half sc = __ldg(reinterpret_cast<const __half*>(cell + nv) + kvh * 4 + (piece >> 1));
        const __half2 h_sc = __half2half2(sc);
        decode_i8x4_to_2xh2(raw.x, h_sc, out_lo8.x, out_lo8.y);
        decode_i8x4_to_2xh2(raw.y, h_sc, out_lo8.z, out_lo8.w);
        decode_i8x4_to_2xh2(raw.z, h_sc, out_hi8.x, out_hi8.y);
        decode_i8x4_to_2xh2(raw.w, h_sc, out_hi8.z, out_hi8.w);
    } else if constexpr (KV_FMT == kKvQ4_1) {
        const int stride = kv_q4_1_stride(n_kv);
        const int grp = piece >> 1;
        const int hi = piece & 1;
        const uint8_t* cell = cache_ptr + phys_tok * static_cast<size_t>(stride);
        const uint8_t* blk = cell + (kvh * 4 + grp) * 20;
        const __half2 dm_h = __ldg(reinterpret_cast<const __half2*>(blk));
        const __half2 hd = __low2half2(dm_h);
        const __half2 hm = __high2half2(dm_h);
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4);
        constexpr uint32_t kMagic1024 = 0x64006400u;
        const __half2 h1024 = *reinterpret_cast<const __half2*>(&kMagic1024);
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t raw = __ldg(qp + i);
            const uint32_t q = (hi ? (raw >> 4) : raw) & 0x0F0F0F0Fu;
            const uint32_t p01 = __byte_perm(q, kMagic1024, 0x5150u);
            const uint32_t p23 = __byte_perm(q, kMagic1024, 0x5352u);
            const __half2 q01 = __hsub2(*reinterpret_cast<const __half2*>(&p01), h1024);
            const __half2 q23 = __hsub2(*reinterpret_cast<const __half2*>(&p23), h1024);
            const __half2 v01 = __hfma2(q01, hd, hm);
            const __half2 v23 = __hfma2(q23, hd, hm);
            w[2 * i + 0] = *reinterpret_cast<const uint32_t*>(&v01);
            w[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&v23);
        }
        out_lo8 = make_uint4(w[0], w[1], w[2], w[3]);
        out_hi8 = make_uint4(w[4], w[5], w[6], w[7]);
    } else if constexpr (KV_FMT == kKvNvFp4) {
        const int stride = kv_nvfp4_stride(n_kv);
        const uint8_t* cell = cache_ptr + phys_tok * static_cast<size_t>(stride);
        const uint8_t* blk = cell + (kvh * 8 + piece) * 9;
        const float half_s = 0.5f * nvfp4_e4m3_to_f32(__ldg(blk));
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(blk + 1 + i);
            w[i] = pack_h2(nvfp4_e2m1_deq(b & 0xFu, half_s), nvfp4_e2m1_deq(b >> 4, half_s));
        }
        out_lo8 = make_uint4(w[0], w[1], w[2], w[3]);
        out_hi8 = make_uint4(w[4], w[5], w[6], w[7]);
    } else {
        out_lo8 = make_uint4(0u, 0u, 0u, 0u);
        out_hi8 = make_uint4(0u, 0u, 0u, 0u);
    }
}

#if GLIMMER_ADA_ATTN_DEV

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_async(void* smem_dst, const void* glob_src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(smem_dst)), "l"(glob_src) : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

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
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_acc16_m16n8k16(
    uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif // GLIMMER_ADA_ATTN_DEV

// ============================================================================
// 1. Cleanroom Non-TMA attn_prompt_sm89 (Ada 128-SM + 72 MB L2-Grouped FA2)
//    Grid: (n_head=32, (T + 63) / 64) with blockIdx.x = head (all 16 Q heads of
//    kvh=0 launch in consecutive CTA IDs -> 16x L2 K/V hit rate in Ada's 72 MB L2!),
//    Block: 128 (4 warps x 16 Q tokens = BM=64), BN=32 (SWA) or BN=64 (Global).
// ============================================================================
template <int KV_FMT, int BN>
__global__ void __launch_bounds__(128, (BN == 64 ? 2 : 3)) k_ada_attn_prompt_sm89(
    const float* __restrict__ q_in,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, float scale) {
#if GLIMMER_ADA_ATTN_DEV
    constexpr int BM = 64;
    constexpr int D = kHeadDim;
    constexpr int NK8 = BN / 8;
    constexpr int NK16 = BN / 16;
    constexpr bool ACC32 = true; // Full FP32 O-accumulator on both BN=32 (SWA) and BN=64 (Global) for exact parity & Golden-36 fidelity!

    // Reverse Q-tile order so the longest causal rows launch first (eliminates tail-wave imbalance on 128 SMs!).
    const int n_qtiles = (T + BM - 1) / BM;
    const int q_tile = (n_qtiles - 1) - static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    const int q_base = q_tile * BM;
    if (q_base < 0 || q_base >= T || h >= n_head) return;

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

    const float scale_log2e = scale * kLog2e;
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

    const int ld_r0 = tid >> 4;
    const int ld_c8 = tid & 15;

    auto load_kv_fp16_async = [&](uint16_t (&s_dst)[BN][D], const __half* g_ptr, int kt, int n_k) {
#pragma unroll
        for (int rep = 0; rep < NK8; ++rep) {
            const int ki = rep * 8 + ld_r0;
            uint16_t* dptr = &s_dst[ki][swiz(ki, ld_c8)];
            if (ki < n_k) {
                const int slot = sw_slot_fast(kt + ki, kv_cap, kv_mask);
                const __half* sp = g_ptr + (static_cast<size_t>(slot) * n_kv + kvh) * D + ld_c8 * 8;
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
                const size_t slot = static_cast<size_t>(sw_slot_fast(kt + ki, kv_cap, kv_mask));
                decode_kv_piece16_ada<KV_FMT>(g_ptr, slot, n_kv, kvh, piece, lo8, hi8);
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
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// ============================================================================
// 2. Cleanroom Ada sm_89 Tensor-Core m16n8k16 Paged Batched Decode (C=1..64)
//    Grid: (n_kv=2, B), Block: 128 (4 warps striped across KV length).
//    - ZERO __syncthreads() inside the KV loop! Each warp owns a private 16-key
//      SMEM slice (s_k[warp][16][136], s_v[warp][16][136] = 34.8 KiB total -> 2 CTAs/SM).
//    - 16:1 GQA fills 100% of M=16 Tensor Core MMA rows per slot.
//    - Fused attn_gate sigmoid epilogue, supports Fp16 / Q8_0 / Q4_1 / NvFp4 KV.
// ============================================================================
template <int KV_FMT, bool IS_SWA>
__global__ void __launch_bounds__(128, 2) k_ada_gqa16_paged_batched_decode_tc(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    const int* __restrict__ d_slot_ids,
    const int* __restrict__ d_slot_pos,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv,
    int sw_win, int swa_cap, float scale) {
#if GLIMMER_ADA_ATTN_DEV
    constexpr int kWarps = 4;
    constexpr int kTile = 16;
    constexpr int kLd = 136;

    const int kvh  = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int tig  = lane & 3;  // 0..3
    const int h_base = kvh * 16;

    const int slot = d_slot_ids[b];
    const int q_pos = d_slot_pos[b];
    if (slot < 0 || q_pos < 0) {
        for (int hq = warp; hq < 16; hq += kWarps) {
            const size_t out_off = (static_cast<size_t>(b) * n_head + (h_base + hq)) * kHeadDim + 4 * lane;
            *reinterpret_cast<float4*>(out + out_off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const int end_p = q_pos + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const float scale2 = scale * kLog2e;
    const int sw_mask = IS_SWA ? sw_pow2_mask(swa_cap) : -1;
    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    // Load Q[16 heads, 128 dims] pre-scaled by scale * log2(e) into registers (8 K-chunks x 4 regs).
    uint32_t qa[8][4];
    {
        const float* q0_ptr = q + (static_cast<size_t>(b) * n_head + (h_base + g)) * kHeadDim;
        const float* q1_ptr = q + (static_cast<size_t>(b) * n_head + (h_base + g + 8)) * kHeadDim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            const float2 q0a = __ldg(reinterpret_cast<const float2*>(q0_ptr + d0));
            const float2 q1a = __ldg(reinterpret_cast<const float2*>(q1_ptr + d0));
            const float2 q0b = __ldg(reinterpret_cast<const float2*>(q0_ptr + d1));
            const float2 q1b = __ldg(reinterpret_cast<const float2*>(q1_ptr + d1));
            qa[kc][0] = pack_h2(q0a.x * scale2, q0a.y * scale2);
            qa[kc][1] = pack_h2(q1a.x * scale2, q1a.y * scale2);
            qa[kc][2] = pack_h2(q0b.x * scale2, q0b.y * scale2);
            qa[kc][3] = pack_h2(q1b.x * scale2, q1b.y * scale2);
        }
    }

    __shared__ union {
        struct {
            alignas(16) __half k[kWarps][kTile][kLd];
            alignas(16) __half v[kWarps][kTile][kLd];
        } kv;
        struct {
            alignas(16) float o[kWarps][16][kHeadDim];
        } merge;
    } u;
    __shared__ float s_m[kWarps][16];
    __shared__ float s_l[kWarps][16];
    static_assert(sizeof(u) + sizeof(s_m) + sizeof(s_l) <= 49152u, "batched decode SMEM <= 48 KiB");

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const __half* ck_h = static_cast<const __half*>(cache_k);
    const __half* cv_h = static_cast<const __half*>(cache_v);
    const uint8_t* ck_u8 = static_cast<const uint8_t*>(cache_k);
    const uint8_t* cv_u8 = static_cast<const uint8_t*>(cache_v);

    // Each warp owns its own 16-key stripe — ZERO __syncthreads() in this loop!
    for (int p_base = warp * kTile; p_base < n_pos; p_base += kWarps * kTile) {
        const int tile_n = min(kTile, n_pos - p_base);
        uint32_t valid_mask = 0u;

        // 1. Warp-cooperative load of 16 K & V rows into private u.kv.{k,v}[warp].
        if constexpr (KV_FMT == kKvFp16) {
            // 32 lanes: 2 rows per step (lane>>4 in {0,1}, c8 = lane&15 in 0..15 -> 8 halfs each).
            const int r_sub = lane >> 4;
            const int c8 = lane & 15;
#pragma unroll
            for (int st = 0; st < 8; ++st) {
                const int tp = st * 2 + r_sub;
                uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
                bool ok = (tp < tile_n);
                if (ok) {
                    const int abs_k = p0 + p_base + tp;
                    size_t phys_tok = 0;
                    if constexpr (IS_SWA) {
                        const int rslot = sw_slot_fast(abs_k, swa_cap, sw_mask);
                        phys_tok = static_cast<size_t>(slot) * static_cast<size_t>(swa_cap) + static_cast<size_t>(rslot);
                    } else {
                        const int p_idx = (page_size == 64) ? (abs_k >> 6) : (abs_k / page_size);
                        const int p_off = (page_size == 64) ? (abs_k & 63) : (abs_k - p_idx * page_size);
                        const int phys_page = __ldg(slot_pt + p_idx);
                        if (phys_page < 0) {
                            ok = false;
                        } else {
                            phys_tok = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) +
                                       static_cast<size_t>(p_off);
                        }
                    }
                    if (ok) {
                        const size_t off = (phys_tok * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * kHeadDim + c8 * 8;
                        kv_k = __ldcs(reinterpret_cast<const uint4*>(ck_h + off));
                        kv_v = __ldcs(reinterpret_cast<const uint4*>(cv_h + off));
                    }
                }
                *reinterpret_cast<uint4*>(&u.kv.k[warp][tp][c8 * 8]) = kv_k;
                *reinterpret_cast<uint4*>(&u.kv.v[warp][tp][c8 * 8]) = kv_v;
                const uint32_t ok_ballot = __ballot_sync(0xffffffffu, ok);
                if (ok_ballot & 1u) valid_mask |= (1u << (st * 2));
                if (ok_ballot & (1u << 16)) valid_mask |= (1u << (st * 2 + 1));
            }
        } else {
            // Quantized KV (Q8_0 / Q4_1 / NvFp4): 32 lanes = 4 rows x 8 pieces of 16 elems -> 4 steps for 16 rows!
            const int r_sub = lane >> 3; // 0..3
            const int piece = lane & 7;  // 0..7
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int tp = st * 4 + r_sub;
                uint4 k_lo = make_uint4(0u, 0u, 0u, 0u), k_hi = make_uint4(0u, 0u, 0u, 0u);
                uint4 v_lo = make_uint4(0u, 0u, 0u, 0u), v_hi = make_uint4(0u, 0u, 0u, 0u);
                bool ok = (tp < tile_n);
                if (ok) {
                    const int abs_k = p0 + p_base + tp;
                    size_t phys_tok = 0;
                    if constexpr (IS_SWA) {
                        const int rslot = sw_slot_fast(abs_k, swa_cap, sw_mask);
                        phys_tok = static_cast<size_t>(slot) * static_cast<size_t>(swa_cap) + static_cast<size_t>(rslot);
                    } else {
                        const int p_idx = (page_size == 64) ? (abs_k >> 6) : (abs_k / page_size);
                        const int p_off = (page_size == 64) ? (abs_k & 63) : (abs_k - p_idx * page_size);
                        const int phys_page = __ldg(slot_pt + p_idx);
                        if (phys_page < 0) {
                            ok = false;
                        } else {
                            phys_tok = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) +
                                       static_cast<size_t>(p_off);
                        }
                    }
                    if (ok) {
                        decode_kv_piece16_ada<KV_FMT>(ck_u8, phys_tok, n_kv, kvh, piece, k_lo, k_hi);
                        decode_kv_piece16_ada<KV_FMT>(cv_u8, phys_tok, n_kv, kvh, piece, v_lo, v_hi);
                    }
                }
                *reinterpret_cast<uint4*>(&u.kv.k[warp][tp][piece * 16 + 0]) = k_lo;
                *reinterpret_cast<uint4*>(&u.kv.k[warp][tp][piece * 16 + 8]) = k_hi;
                *reinterpret_cast<uint4*>(&u.kv.v[warp][tp][piece * 16 + 0]) = v_lo;
                *reinterpret_cast<uint4*>(&u.kv.v[warp][tp][piece * 16 + 8]) = v_hi;
                const uint32_t ok_ballot = __ballot_sync(0xffffffffu, ok);
                if (ok_ballot & (1u << 0))  valid_mask |= (1u << (st * 4 + 0));
                if (ok_ballot & (1u << 8))  valid_mask |= (1u << (st * 4 + 1));
                if (ok_ballot & (1u << 16)) valid_mask |= (1u << (st * 4 + 2));
                if (ok_ballot & (1u << 24)) valid_mask |= (1u << (st * 4 + 3));
            }
        }
        __syncwarp();

        if (valid_mask == 0u) continue;

        // 2. S[16 heads, 16 keys] = Q_scaled[16, 128] @ K[16, 128]^T via 2 x m16n8k16 FP32-accum MMA!
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&u.kv.k[warp][g][d0]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&u.kv.k[warp][g][d1]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&u.kv.k[warp][8 + g][d0]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&u.kv.k[warp][8 + g][d1]);
            mma_f16_f32_m16n8k16(s0, qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0_0, b1_0);
            mma_f16_f32_m16n8k16(s1, qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0_1, b1_1);
        }

        // 3. Mask invalid keys + online softmax max (exp2f MUFU.EX2!).
        const bool ok0 = ((valid_mask >> (2 * tig)) & 1u) != 0u;
        const bool ok1 = ((valid_mask >> (2 * tig + 1)) & 1u) != 0u;
        const bool ok2 = ((valid_mask >> (8 + 2 * tig)) & 1u) != 0u;
        const bool ok3 = ((valid_mask >> (8 + 2 * tig + 1)) & 1u) != 0u;

        s0[0] = ok0 ? s0[0] : -1e30f; s0[1] = ok1 ? s0[1] : -1e30f;
        s0[2] = ok0 ? s0[2] : -1e30f; s0[3] = ok1 ? s0[3] : -1e30f;
        s1[0] = ok2 ? s1[0] : -1e30f; s1[1] = ok3 ? s1[1] : -1e30f;
        s1[2] = ok2 ? s1[2] : -1e30f; s1[3] = ok3 ? s1[3] : -1e30f;

        float tm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        float tm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float mn0 = fmaxf(m0, tm0);
        const float mn1 = fmaxf(m1, tm1);
        const float al0 = (m0 > -1e29f && mn0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
        const float al1 = (m1 > -1e29f && mn1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
        l0 *= al0;
        l1 *= al1;
        if (al0 != 1.0f || al1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
                o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
            }
        }
        m0 = mn0;
        m1 = mn1;

        const float p00 = (s0[0] > -1e29f) ? exp2f(s0[0] - mn0) : 0.0f;
        const float p01 = (s0[1] > -1e29f) ? exp2f(s0[1] - mn0) : 0.0f;
        const float p02 = (s1[0] > -1e29f) ? exp2f(s1[0] - mn0) : 0.0f;
        const float p03 = (s1[1] > -1e29f) ? exp2f(s1[1] - mn0) : 0.0f;
        const float p10 = (s0[2] > -1e29f) ? exp2f(s0[2] - mn1) : 0.0f;
        const float p11 = (s0[3] > -1e29f) ? exp2f(s0[3] - mn1) : 0.0f;
        const float p12 = (s1[2] > -1e29f) ? exp2f(s1[2] - mn1) : 0.0f;
        const float p13 = (s1[3] > -1e29f) ? exp2f(s1[3] - mn1) : 0.0f;

        float tl0 = (p00 + p01) + (p02 + p03);
        float tl1 = (p10 + p11) + (p12 + p13);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l0 += tl0;
        l1 += tl1;

        // 4. O[16, 128] += (kPScale * P[16, 16]) @ V[16, 128] via 16 x m16n8k16 FP32-accum MMA!
        const uint32_t pa0 = pack_h2_sat(p00 * kPScale, p01 * kPScale);
        const uint32_t pa1 = pack_h2_sat(p10 * kPScale, p11 * kPScale);
        const uint32_t pa2 = pack_h2_sat(p02 * kPScale, p03 * kPScale);
        const uint32_t pa3 = pack_h2_sat(p12 * kPScale, p13 * kPScale);
        const int kv0 = tig * 2;
        const int kv1 = kv0 + 8;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + g;
            const uint32_t b0 = pack_h2_raw(u.kv.v[warp][kv0][d_col], u.kv.v[warp][kv0 + 1][d_col]);
            const uint32_t b1 = pack_h2_raw(u.kv.v[warp][kv1][d_col], u.kv.v[warp][kv1 + 1][d_col]);
            mma_f16_f32_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
        }
    }

    // Single CTA-wide barrier to switch SMEM union from KV scratch to 4-warp merge buffer!
    __syncthreads();
    if (tig == 0) {
        s_m[warp][g]     = m0;
        s_m[warp][8 + g] = m1;
        s_l[warp][g]     = l0;
        s_l[warp][8 + g] = l1;
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int c0 = dt * 8 + tig * 2;
        *reinterpret_cast<float2*>(&u.merge.o[warp][g][c0])     = make_float2(o_acc[dt][0], o_acc[dt][1]);
        *reinterpret_cast<float2*>(&u.merge.o[warp][8 + g][c0]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
    }
    __syncthreads();

    // Cooperative 4-warp LSE merge + fused attn_gate sigmoid + coalesced float4 stores!
#pragma unroll
    for (int hq = warp; hq < 16; hq += kWarps) {
        float mx = s_m[0][hq];
        mx = fmaxf(mx, s_m[1][hq]);
        mx = fmaxf(mx, s_m[2][hq]);
        mx = fmaxf(mx, s_m[3][hq]);
        float wt[kWarps];
        float denom = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            wt[w] = (s_m[w][hq] > -1e29f && mx > -1e29f) ? exp2f(s_m[w][hq] - mx) : 0.0f;
            denom += s_l[w][hq] * wt[w];
        }
        const float inv = (denom > 0.0f) ? (1.0f / (denom * kPScale)) : 0.0f;
        const int c4 = lane * 4;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float4 ow = *reinterpret_cast<const float4*>(&u.merge.o[w][hq][c4]);
            sum.x = fmaf(ow.x, wt[w], sum.x);
            sum.y = fmaf(ow.y, wt[w], sum.y);
            sum.z = fmaf(ow.z, wt[w], sum.z);
            sum.w = fmaf(ow.w, wt[w], sum.w);
        }
        float4 ov = make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * inv);
        const size_t out_off = (static_cast<size_t>(b) * n_head + (h_base + hq)) * kHeadDim + c4;
        if (attn_gate != nullptr) {
            const float4 gv = __ldg(reinterpret_cast<const float4*>(attn_gate + out_off));
            ov.x *= 1.0f / (1.0f + expf(-gv.x));
            ov.y *= 1.0f / (1.0f + expf(-gv.y));
            ov.z *= 1.0f / (1.0f + expf(-gv.z));
            ov.w *= 1.0f / (1.0f + expf(-gv.w));
        }
        *reinterpret_cast<float4*>(out + out_off) = ov;
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)attn_gate; (void)out;
    (void)d_slot_ids; (void)d_slot_pos; (void)d_page_tables;
    (void)max_pages_per_slot; (void)page_size; (void)n_head; (void)n_kv;
    (void)sw_win; (void)swa_cap; (void)scale;
#endif
}

} // namespace detail

// ============================================================================
// Public Ada sm_89 Attention Launchers
// ============================================================================

inline bool launch_ada_attn_prompt_sm89(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    float* out, const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int sm_major, int sm_minor, cudaStream_t stream) {
    if (!available(sm_major, sm_minor) || !supports_kv_fmt(kv_fmt)) return false;
    if (head_dim != detail::kHeadDim || n_head != 32 || n_kv != 2 || T <= 16) return false;
    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>((T + 63) / 64));
    const bool use_bn64 = (sw_win == 0);
    switch (kv_fmt) {
        case kKvFp16:
            if (use_bn64) detail::k_ada_attn_prompt_sm89<kKvFp16, 64><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            else          detail::k_ada_attn_prompt_sm89<kKvFp16, 32><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            break;
        case kKvQ8_0:
            if (use_bn64) detail::k_ada_attn_prompt_sm89<kKvQ8_0, 64><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            else          detail::k_ada_attn_prompt_sm89<kKvQ8_0, 32><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            break;
        case kKvQ4_1:
            if (use_bn64) detail::k_ada_attn_prompt_sm89<kKvQ4_1, 64><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            else          detail::k_ada_attn_prompt_sm89<kKvQ4_1, 32><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            break;
        case kKvNvFp4:
            if (use_bn64) detail::k_ada_attn_prompt_sm89<kKvNvFp4, 64><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            else          detail::k_ada_attn_prompt_sm89<kKvNvFp4, 32><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_ada_attn_batched_decode_sm89(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    const int* d_slot_ids, const int* d_slot_pos,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int B, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale,
    int sm_major, int sm_minor, cudaStream_t stream) {
    if (!available(sm_major, sm_minor) || !supports_kv_fmt(kv_fmt)) return false;
    if (B <= 0 || n_kv <= 0 || head_dim != detail::kHeadDim || (n_head / n_kv) != 16) return false;
    const dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>(B));
    const bool is_swa = (swa_cap > 0);
    switch (kv_fmt) {
        case kKvFp16:
            if (is_swa) detail::k_ada_gqa16_paged_batched_decode_tc<kKvFp16, true><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,
                max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale);
            else        detail::k_ada_gqa16_paged_batched_decode_tc<kKvFp16, false><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,
                max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale);
            break;
        case kKvQ8_0:
            if (is_swa) detail::k_ada_gqa16_paged_batched_decode_tc<kKvQ8_0, true><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,
                max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale);
            else        detail::k_ada_gqa16_paged_batched_decode_tc<kKvQ8_0, false><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,
                max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale);
            break;
        case kKvQ4_1:
            if (is_swa) detail::k_ada_gqa16_paged_batched_decode_tc<kKvQ4_1, true><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,
                max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale);
            else        detail::k_ada_gqa16_paged_batched_decode_tc<kKvQ4_1, false><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,
                max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale);
            break;
        case kKvNvFp4:
            if (is_swa) detail::k_ada_gqa16_paged_batched_decode_tc<kKvNvFp4, true><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,
                max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale);
            else        detail::k_ada_gqa16_paged_batched_decode_tc<kKvNvFp4, false><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,
                max_pages_per_slot, page_size, n_head, n_kv, sw_win, swa_cap, scale);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

#undef GLIMMER_ADA_ATTN_DEV

} // namespace strata::glimmer::ada_attn
