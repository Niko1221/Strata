// src/q4lite/q4_verify_bw.cu - Blackwell sm_120 m16n8k32 INT8 Tensor-Core N=2..16 Verify Kernels.
//
// Coalesced 16-byte cp.async.cg.shared.global superblock staging (odd 16B row stride -> 0 bank conflicts,
// 100% cacheline-aligned GDDR7 bursts, 1 barrier per 256-weight superblock, 0 register spills on sm_120):
//   - Dense trunk: packed S8_K (qp/ep) & wire S8_K / S6_K / S5_K / S4_K / S3_K with wave-matched split-K
//     and shared-activation prequant (sh_gate+sh_up, hc.down+inject, gdn qkv+z+ba, attn q+k+v).
//   - Routed MoE: single-CTA expert dedup (P <= 128 pairs -> distinct active experts), per-layer GU/DN
//     code masks, S4_K branchless 3-prmt LUT + S3/S5/S6/S8_K + m16n8k32 + 0x4B400000 fast exact I2F.
//   - Stream isolation: dense uses ws.x* + ws.part; MoE uses ws.mx* exclusively (0 race with s2!).
#include "q4_verify_bw.hpp"
#include "q4_bw.hpp"
#include "q4_moe.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace strata::q4lite::gpu {

#if !defined(STRATA_USE_HIP)
namespace {

constexpr int kVerMaxN   = 16;
constexpr int kVerMaxK   = 8192;
constexpr int kVerMaxP   = 128;      // N <= 16, top_k <= 8
constexpr int kVerMaxExp = 256;
constexpr int kVerMaxNz  = 8;        // part buffer holds 8 * 16 * 8192 floats (allows nz up to 32 for rows <= 2048!)
constexpr int kVerMaxRow = 8192;
constexpr int kActRowPad = 272;      // 256B + 16B odd-stride pad -> 16B aligned for cp.async.cg + 0 bank conflicts

struct BwVerifyWs {
    bool inited = false;
    int device = -1;
    int8_t* x1 = nullptr;         // [16][8192] dense activation slice 1 (stream s / s2)
    int8_t* x2 = nullptr;         // [16][8192] slice 2
    int8_t* x3 = nullptr;         // [16][8192] slice 3
    float*  xs = nullptr;         // [16][128]  per-64-group scales
    int8_t* mx1 = nullptr;        // [128][2048] MoE activation slice 1 (isolated from dense ws.x*!)
    int8_t* mx2 = nullptr;        // [128][2048] slice 2
    int8_t* mx3 = nullptr;        // [128][2048] slice 3
    float*  mxs = nullptr;        // [128][32]   per-64-group scales
    float*  part = nullptr;       // [8][16][8192] split-K partial output (dense only)
    int*    perm = nullptr;       // [128]
    int*    tile_e = nullptr;     // [256]
    int*    exp_start = nullptr;  // [256]
    int*    exp_cnt = nullptr;    // [256]
    int*    ntiles = nullptr;     // [1]
    void*   arena = nullptr;
};

std::mutex g_ws_mu;
BwVerifyWs g_ws[64];

__device__ __forceinline__ float ver_div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

__device__ __forceinline__ uint16_t ver_ld16_u(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t ver_ld32_u2(const uint8_t* p) {
    // p is guaranteed 2-byte aligned (all S_K superblock sizes are even: 102, 134, 166, 198, 262)
    const uint32_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return lo | (hi << 16);
}

__host__ __device__ __forceinline__ constexpr int ver_sb_bytes(int C) {
    return C == 1 ? 58 : C == 2 ? 70 : C == 3 ? 102 : C == 4 ? 134 : C == 5 ? 166 : C == 6 ? 198 : C == 7 ? 70 : 262;
}

__device__ __forceinline__ uint32_t ver_swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

template <int C>
struct VerSbStage {
    static constexpr int kB        = ver_sb_bytes(C);
    static constexpr int kN16      = (kB + 15 + 15) / 16;  // max aligned 16B chunks covering kB bytes at any alignment
    static constexpr int kStride16 = kN16 | 1;             // odd multiple of 16B: 16B aligned + 0 SMEM bank conflicts
    static constexpr int kRowBytes = kStride16 * 16;
    static constexpr int kBytes    = 64 * kRowBytes;
};

__device__ __forceinline__ void ver_cp16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                 "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem_dst))), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void ver_cp_commit_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int C>
__device__ __forceinline__ void ver_stage_sb(uint8_t* stage, const uint8_t* wbase,
                                             int row0, int rows, int nsb, int sb, int tid) {
    constexpr int kB   = VerSbStage<C>::kB;
    constexpr int kN16 = VerSbStage<C>::kN16;
    constexpr int kStr = VerSbStage<C>::kStride16;
    const int nr = min(64, rows - row0);
    for (int i = tid; i < nr * kN16; i += 128) {
        const int r = i / kN16;
        const int w = i - r * kN16;
        const uint64_t ua = reinterpret_cast<uint64_t>(
            wbase + static_cast<size_t>(row0 + r) * nsb * kB + static_cast<size_t>(sb) * kB);
        if (w * 16 < static_cast<int>(ua & 15u) + kB) {
            ver_cp16(stage + (r * kStr + w) * 16, reinterpret_cast<const void*>((ua & ~15ull) + 16u * w));
        }
    }
}

template <int C>
__device__ __forceinline__ const uint8_t* ver_stage_row(const uint8_t* stage, const uint8_t* wbase,
                                                        int gr, int r_local, int nsb, int sb) {
    constexpr int kB = VerSbStage<C>::kB;
    const uint64_t ua = reinterpret_cast<uint64_t>(
        wbase + static_cast<size_t>(gr) * nsb * kB + static_cast<size_t>(sb) * kB);
    return stage + r_local * VerSbStage<C>::kRowBytes + static_cast<int>(ua & 15u);
}

// Decode 4 consecutive elements starting at idx (multiple of 4) inside a staged SMEM 256-weight superblock payload (blk + 6)
// into 4 packed signed int8 bytes for m16n8k32.
//   C = 8 (S8_K):   signed int8 verbatim, half-scale = 1.0f
//   C = 7 (S2_E8P): 2-bit E8P codebook (256 x 8 bytes in s_tab), signed integers, half-scale = 1.0f
//   C = 6 (S6_K):   6-bit unsigned q in [0..63] -> 2q - 63 in [-63..+63], half-scale = 0.5f
//   C = 5 (S5_K):   5-bit unsigned q in [0..31] -> 2q - 31 in [-31..+31], half-scale = 0.5f
//   C = 4 (S4_K):   4-bit unsigned q in [0..15] -> 2q - 15 in [-15..+15] via branchless 3-prmt LUT, half-scale = 0.5f
//   C = 3 (S3_K):   3-bit unsigned q in [0..7]  -> 2q -  7 in [ -7.. +7], half-scale = 0.5f
//   C = 2 (S2_K):   2-bit unsigned q in [0..3]  -> 2q -  3 in [ -3.. +3], half-scale = 0.5f
//   C = 1 (S1.5):   base-3 ternary (5 trits/byte via s_tab), signed {-1, 0, +1}, half-scale = 1.0f
template <int C>
__device__ __forceinline__ uint32_t ver_decode4(const uint8_t* pl, int idx, const uint32_t* s_tab = nullptr) {
    if constexpr (C == 8) {
        (void)s_tab;
        return ver_ld32_u2(pl + idx);
    } else if constexpr (C == 1) {
        const int k0 = idx / 5;
        const int o  = idx - 5 * k0;
        const int b0 = pl[k0];
        const int b1 = pl[k0 + 1];
        const uint64_t u0 = static_cast<uint64_t>(s_tab[2 * b0]) | (static_cast<uint64_t>(s_tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(s_tab[2 * b1]) | (static_cast<uint64_t>(s_tab[2 * b1 + 1]) << 32);
        return static_cast<uint32_t>((u0 | (u1 << 40)) >> (8 * o));
    } else if constexpr (C == 2) {
        (void)s_tab;
        const uint32_t c0 = pl[idx >> 2];
        const uint32_t w = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) |
                           (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        return ((w << 1) + 0x7D7D7D7Du) ^ 0x80808080u;   // 2q - 3 (0x80 - 3 = 0x7D)
    } else if constexpr (C == 3) {
        (void)s_tab;
        const uint32_t c0 = pl[idx >> 2];
        const uint32_t hb = (static_cast<uint32_t>(pl[64 + (idx >> 3)]) >> (idx & 7)) & 0x0Fu;
        uint32_t w = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) |
                     (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        w |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) |
             (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
        return ((w << 1) + 0x79797979u) ^ 0x80808080u;   // 2q - 7 (0x80 - 7 = 0x79)
    } else if constexpr (C == 4) {
        (void)s_tab;
        static constexpr uint32_t kS4Lut[4] = {
            0xF7F5F3F1u,  // -15, -13, -11, -9
            0xFFFDFBF9u,  //  -7,  -5,  -3, -1
            0x07050301u,  //  +1,  +3,  +5, +7
            0x0F0D0B09u   //  +9, +11, +13, +15
        };
        const uint32_t u16 = ver_ld16_u(pl + (idx >> 1));
        const uint32_t idx4 = (u16 & 0x000Fu) | ((u16 & 0x00F0u) << 4) |
                              ((u16 & 0x0F00u) << 8) | ((u16 & 0xF000u) << 12);
        return bw::prmt_lut16_s8x4(idx4, kS4Lut);
    } else if constexpr (C == 5) {
        (void)s_tab;
        const uint32_t u16 = ver_ld16_u(pl + (idx >> 1));
        const uint32_t hb  = (static_cast<uint32_t>(pl[128 + (idx >> 3)]) >> (idx & 7)) & 0x0Fu;
        const uint32_t q0 = (u16 & 0x0Fu) | ((hb & 1u) << 4);
        const uint32_t q1 = ((u16 >> 4) & 0x0Fu) | (((hb >> 1) & 1u) << 4);
        const uint32_t q2 = ((u16 >> 8) & 0x0Fu) | (((hb >> 2) & 1u) << 4);
        const uint32_t q3 = ((u16 >> 12) & 0x0Fu) | (((hb >> 3) & 1u) << 4);
        const uint32_t w = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        return ((w << 1) + 0x61616161u) ^ 0x80808080u;   // 2q - 31 (0x80 - 31 = 0x61)
    } else if constexpr (C == 7) {
        const uint32_t v   = ver_ld16_u(pl + 2 * (idx >> 3));
        const uint32_t ci  = v & 0xFFu;
        const uint32_t sg  = v >> 8;
        const int half4    = (idx >> 2) & 1;
        const uint32_t mag = s_tab[ci * 2 + half4];
        const uint32_t s4  = half4 ? ((sg >> 4) & 15u) : (sg & 15u);
        const uint32_t neg = ((s4 * 0x00204081u) & 0x01010101u) * 255u;
        return ver_swar_sub4(mag ^ neg, neg);
    } else {
        (void)s_tab;
        // C == 6 (S6_K): low 4 bits in pl[0..127], high 2 bits in pl[128..191]
        const uint32_t u16 = ver_ld16_u(pl + (idx >> 1));
        const uint32_t hb  = pl[128 + (idx >> 2)];
        const uint32_t q0 = (u16 & 0x0Fu) | ((hb & 3u) << 4);
        const uint32_t q1 = ((u16 >> 4) & 0x0Fu) | (((hb >> 2) & 3u) << 4);
        const uint32_t q2 = ((u16 >> 8) & 0x0Fu) | (((hb >> 4) & 3u) << 4);
        const uint32_t q3 = ((u16 >> 12) & 0x0Fu) | (((hb >> 6) & 3u) << 4);
        const uint32_t w = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        return ((w << 1) + 0x41414141u) ^ 0x80808080u;   // 2q - 63 (0x80 - 63 = 0x41)
    }
}

// Per-64-group activation quantizer for NS in {1, 2, 3} slices (1 warp per 64-group, 8 warps/CTA).
template <int NS>
__global__ void __launch_bounds__(256) k_bw_ver_split_act(
    const float* __restrict__ x, size_t n_groups,
    int8_t* __restrict__ q1, int8_t* __restrict__ q2, int8_t* __restrict__ q3,
    float* __restrict__ sc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * 8u + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const float u0 = v.x * inv, u1 = v.y * inv;
    const float r0 = rintf(u0), r1 = rintf(u1);
    const uint32_t h1 = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                        ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8);
    *reinterpret_cast<uint16_t*>(q1 + gi * 64 + lane * 2) = static_cast<uint16_t>(h1);
    if constexpr (NS >= 2) {
        const float e0 = (u0 - r0) * 254.0f, e1 = (u1 - r1) * 254.0f;
        const float d0 = rintf(e0), d1 = rintf(e1);
        const uint32_t h2 = (static_cast<uint32_t>(static_cast<int>(d0)) & 0xFFu) |
                            ((static_cast<uint32_t>(static_cast<int>(d1)) & 0xFFu) << 8);
        *reinterpret_cast<uint16_t*>(q2 + gi * 64 + lane * 2) = static_cast<uint16_t>(h2);
        if constexpr (NS >= 3) {
            const float t0 = rintf((e0 - d0) * 254.0f), t1 = rintf((e1 - d1) * 254.0f);
            const uint32_t h3 = (static_cast<uint32_t>(static_cast<int>(t0)) & 0xFFu) |
                                ((static_cast<uint32_t>(static_cast<int>(t1)) & 0xFFu) << 8);
            *reinterpret_cast<uint16_t*>(q3 + gi * 64 + lane * 2) = static_cast<uint16_t>(h3);
        }
    }
    if (lane == 0) {
        if constexpr (NS == 1) sc_out[gi] = am * (1.0f / 127.0f);
        else if constexpr (NS == 2) sc_out[gi] = am * (1.0f / (127.0f * 254.0f));
        else sc_out[gi] = am * (1.0f / (127.0f * 254.0f * 254.0f));
    }
}

// =====================================================================================================================
// 1. Dense Trunk N=2..16 Verify Kernel (Packed S8_K qp/ep): coalesced 16B cp.async.cg superblock staging!
// =====================================================================================================================
template <int NS>
__global__ void __launch_bounds__(128, 3) k_bw_ver_dense_qp(
    const int8_t* __restrict__ qp, const float* __restrict__ ep,
    int rows, int K, int N,
    const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const int8_t* __restrict__ x3,
    const float* __restrict__ xs,
    float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) int8_t s_w[64][kActRowPad];             // 17,408 B (64 rows x 256B + 16B odd pad)
    __shared__ float s_ep[64][4];                                    //  1,024 B
    __shared__ __align__(16) int8_t s_x1[16][kActRowPad];            //  4,352 B
    __shared__ __align__(16) int8_t s_x2[NS >= 2 ? 16 : 1][kActRowPad];
    __shared__ __align__(16) int8_t s_x3[NS >= 3 ? 16 : 1][kActRowPad];
    __shared__ float s_xs[16][4];                                    //    256 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq   = lane >> 2;
    const int tq   = lane & 3;
    const int t0   = 2 * tq;
    const int t1   = t0 + 1;

    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int nr   = min(64, rows - row0);
    const int rA_l = warp * 16 + gq;
    const int rB_l = rA_l + 8;
    const int rA   = row0 + rA_l;
    const int rB   = row0 + rB_l;
    const bool okA = (rA < rows);
    const bool okB = (rB < rows);

    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int per_sb = nsb / static_cast<int>(gridDim.z);
    const int sb0 = static_cast<int>(blockIdx.z) * per_sb;
    const int sb1 = sb0 + per_sb;
    const bool has_hi = (N > 8);

    // Zero unused token rows in SMEM once before the superblock loop
    for (int i = tid; i < 256; i += 128) {
        const int xt = i >> 4;
        const int c16 = i & 15;
        if (xt >= N) {
            *reinterpret_cast<uint4*>(&s_x1[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NS >= 2) *reinterpret_cast<uint4*>(&s_x2[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NS >= 3) *reinterpret_cast<uint4*>(&s_x3[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = sb0; sb < sb1; ++sb) {
        // 100% coalesced 16B cp.async.cg for 64 rows x 256 B of qp (16 chunks/row -> 2 full cachelines/row!)
        for (int i = tid; i < nr * 16; i += 128) {
            const int r = i >> 4;
            const int c16 = i & 15;
            ver_cp16(&s_w[r][c16 * 16], qp + static_cast<size_t>(row0 + r) * K + static_cast<size_t>(sb) * 256 + c16 * 16);
        }
        // Coalesced 16B cp.async.cg for N <= 16 tokens x 256 B of x1/x2/x3
        for (int i = tid; i < N * 16; i += 128) {
            const int xt = i >> 4;
            const int c16 = i & 15;
            const size_t xo = static_cast<size_t>(xt) * K + static_cast<size_t>(sb) * 256 + c16 * 16;
            ver_cp16(&s_x1[xt][c16 * 16], x1 + xo);
            if constexpr (NS >= 2) ver_cp16(&s_x2[xt][c16 * 16], x2 + xo);
            if constexpr (NS >= 3) ver_cp16(&s_x3[xt][c16 * 16], x3 + xo);
        }
        if (tid < nr) {
            *reinterpret_cast<float4*>(&s_ep[tid][0]) =
                *reinterpret_cast<const float4*>(ep + static_cast<size_t>(row0 + tid) * ngr + sb * 4);
        }
        if (tid < 64) {
            const int xt = tid >> 2;
            const int g  = tid & 3;
            s_xs[xt][g] = (xt < N) ? xs[static_cast<size_t>(xt) * ngr + sb * 4 + g] : 0.0f;
        }
        ver_cp_commit_wait();
        __syncthreads();

        const int8_t* pA0 = &s_w[okA ? rA_l : 0][0];
        const int8_t* pB0 = &s_w[okB ? rB_l : 0][0];

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int goff = g * 64;
            const int8_t* pA = pA0 + goff;
            const int8_t* pB = pB0 + goff;
            uint32_t a0[4], a1[4];
            a0[0] = *reinterpret_cast<const uint32_t*>(pA + tq * 4);
            a0[1] = *reinterpret_cast<const uint32_t*>(pB + tq * 4);
            a0[2] = *reinterpret_cast<const uint32_t*>(pA + 16 + tq * 4);
            a0[3] = *reinterpret_cast<const uint32_t*>(pB + 16 + tq * 4);
            a1[0] = *reinterpret_cast<const uint32_t*>(pA + 32 + tq * 4);
            a1[1] = *reinterpret_cast<const uint32_t*>(pB + 32 + tq * 4);
            a1[2] = *reinterpret_cast<const uint32_t*>(pA + 48 + tq * 4);
            a1[3] = *reinterpret_cast<const uint32_t*>(pB + 48 + tq * 4);

            const float effA = okA ? s_ep[rA_l][g] : 0.0f;
            const float effB = okB ? s_ep[rB_l][g] : 0.0f;

            auto do_half = [&](int tok_base, float (&tot)[4]) {
                int32_t d0[4] = {0, 0, 0, 0};
                {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d0, a0, b, d0);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d0, a1, b, d0);
                }
                float f0 = bw::i32_to_f32_fast_0x4B400000(d0[0]);
                float f1 = bw::i32_to_f32_fast_0x4B400000(d0[1]);
                float f2 = bw::i32_to_f32_fast_0x4B400000(d0[2]);
                float f3 = bw::i32_to_f32_fast_0x4B400000(d0[3]);
                if constexpr (NS >= 2) {
                    int32_t d1[4] = {0, 0, 0, 0};
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d1, a0, b, d1);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d1, a1, b, d1);
                    f0 = fmaf(254.0f, f0, bw::i32_to_f32_fast_0x4B400000(d1[0]));
                    f1 = fmaf(254.0f, f1, bw::i32_to_f32_fast_0x4B400000(d1[1]));
                    f2 = fmaf(254.0f, f2, bw::i32_to_f32_fast_0x4B400000(d1[2]));
                    f3 = fmaf(254.0f, f3, bw::i32_to_f32_fast_0x4B400000(d1[3]));
                }
                if constexpr (NS >= 3) {
                    int32_t d2[4] = {0, 0, 0, 0};
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d2, a0, b, d2);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d2, a1, b, d2);
                    f0 = fmaf(254.0f, f0, bw::i32_to_f32_fast_0x4B400000(d2[0]));
                    f1 = fmaf(254.0f, f1, bw::i32_to_f32_fast_0x4B400000(d2[1]));
                    f2 = fmaf(254.0f, f2, bw::i32_to_f32_fast_0x4B400000(d2[2]));
                    f3 = fmaf(254.0f, f3, bw::i32_to_f32_fast_0x4B400000(d2[3]));
                }
                const float c0 = s_xs[tok_base + t0][g];
                const float c1 = s_xs[tok_base + t1][g];
                tot[0] = fmaf(effA * c0, f0, tot[0]);
                tot[1] = fmaf(effA * c1, f1, tot[1]);
                tot[2] = fmaf(effB * c0, f2, tot[2]);
                tot[3] = fmaf(effB * c1, f3, tot[3]);
            };

            do_half(0, tot0);
            if (has_hi) do_half(8, tot1);
        }
        if (sb + 1 < sb1) __syncthreads();
    }

    float* dst = out + static_cast<size_t>(blockIdx.z) * zstride;
    if (okA) {
        if (t0 < N) dst[static_cast<size_t>(t0) * out_stride + rA] = tot0[0];
        if (t1 < N) dst[static_cast<size_t>(t1) * out_stride + rA] = tot0[1];
        if (8 + t0 < N) dst[static_cast<size_t>(8 + t0) * out_stride + rA] = tot1[0];
        if (8 + t1 < N) dst[static_cast<size_t>(8 + t1) * out_stride + rA] = tot1[1];
    }
    if (okB) {
        if (t0 < N) dst[static_cast<size_t>(t0) * out_stride + rB] = tot0[2];
        if (t1 < N) dst[static_cast<size_t>(t1) * out_stride + rB] = tot0[3];
        if (8 + t0 < N) dst[static_cast<size_t>(8 + t0) * out_stride + rB] = tot1[2];
        if (8 + t1 < N) dst[static_cast<size_t>(8 + t1) * out_stride + rB] = tot1[3];
    }
#else
    (void)qp; (void)ep; (void)rows; (void)K; (void)N;
    (void)x1; (void)x2; (void)x3; (void)xs; (void)out; (void)out_stride; (void)zstride;
#endif
}

// =====================================================================================================================
// 2. Dense Trunk N=2..16 Verify Kernel (Wire S8_K / S6_K / S5_K / S4_K / S3_K): coalesced 16B cp.async.cg staging!
// =====================================================================================================================
template <int C, int NS>
__global__ void __launch_bounds__(128, C == 8 ? 3 : 4) k_bw_ver_dense_wire(
    const uint8_t* __restrict__ W,
    int rows, int K, int N,
    const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const int8_t* __restrict__ x3,
    const float* __restrict__ xs,
    float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) uint8_t s_w[VerSbStage<C>::kBytes];
    __shared__ __align__(16) int8_t  s_x1[16][kActRowPad];
    __shared__ __align__(16) int8_t  s_x2[NS >= 2 ? 16 : 1][kActRowPad];
    __shared__ __align__(16) int8_t  s_x3[NS >= 3 ? 16 : 1][kActRowPad];
    __shared__ float s_xs[16][4];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq   = lane >> 2;
    const int tq   = lane & 3;
    const int t0   = 2 * tq;
    const int t1   = t0 + 1;

    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int rA_l = warp * 16 + gq;
    const int rB_l = rA_l + 8;
    const int rA   = row0 + rA_l;
    const int rB   = row0 + rB_l;
    const bool okA = (rA < rows);
    const bool okB = (rB < rows);
    const int grA  = okA ? rA : row0;
    const int grB  = okB ? rB : row0;
    const int rlA  = okA ? rA_l : 0;
    const int rlB  = okB ? rB_l : 0;

    constexpr float kHalf = (C == 8) ? 1.0f : 0.5f;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int per_sb = nsb / static_cast<int>(gridDim.z);
    const int sb0 = static_cast<int>(blockIdx.z) * per_sb;
    const int sb1 = sb0 + per_sb;
    const bool has_hi = (N > 8);

    // Zero unused token rows in SMEM once before the superblock loop
    for (int i = tid; i < 256; i += 128) {
        const int xt = i >> 4;
        const int c16 = i & 15;
        if (xt >= N) {
            *reinterpret_cast<uint4*>(&s_x1[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NS >= 2) *reinterpret_cast<uint4*>(&s_x2[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NS >= 3) *reinterpret_cast<uint4*>(&s_x3[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = sb0; sb < sb1; ++sb) {
        ver_stage_sb<C>(s_w, W, row0, rows, nsb, sb, tid);
        for (int i = tid; i < N * 16; i += 128) {
            const int xt = i >> 4;
            const int c16 = i & 15;
            const size_t xo = static_cast<size_t>(xt) * K + static_cast<size_t>(sb) * 256 + c16 * 16;
            ver_cp16(&s_x1[xt][c16 * 16], x1 + xo);
            if constexpr (NS >= 2) ver_cp16(&s_x2[xt][c16 * 16], x2 + xo);
            if constexpr (NS >= 3) ver_cp16(&s_x3[xt][c16 * 16], x3 + xo);
        }
        if (tid < 64) {
            const int xt = tid >> 2;
            const int g  = tid & 3;
            s_xs[xt][g] = (xt < N) ? xs[static_cast<size_t>(xt) * ngr + sb * 4 + g] : 0.0f;
        }
        ver_cp_commit_wait();
        __syncthreads();

        const uint8_t* blkA = ver_stage_row<C>(s_w, W, grA, rlA, nsb, sb);
        const uint8_t* blkB = ver_stage_row<C>(s_w, W, grB, rlB, nsb, sb);
        const float DhA = okA ? (__half2float(__ushort_as_half(ver_ld16_u(blkA))) * kHalf) : 0.0f;
        const float DhB = okB ? (__half2float(__ushort_as_half(ver_ld16_u(blkB))) * kHalf) : 0.0f;
        const uint8_t* plA = blkA + 6;
        const uint8_t* plB = blkB + 6;

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int goff = g * 64;
            const int base_idx = goff + tq * 4;
            uint32_t a0[4], a1[4];
            a0[0] = ver_decode4<C>(plA, base_idx);
            a0[1] = ver_decode4<C>(plB, base_idx);
            a0[2] = ver_decode4<C>(plA, base_idx + 16);
            a0[3] = ver_decode4<C>(plB, base_idx + 16);
            a1[0] = ver_decode4<C>(plA, base_idx + 32);
            a1[1] = ver_decode4<C>(plB, base_idx + 32);
            a1[2] = ver_decode4<C>(plA, base_idx + 48);
            a1[3] = ver_decode4<C>(plB, base_idx + 48);

            const float effA = okA ? (DhA * ver_div255(blkA[2 + g])) : 0.0f;
            const float effB = okB ? (DhB * ver_div255(blkB[2 + g])) : 0.0f;

            auto do_half = [&](int tok_base, float (&tot)[4]) {
                int32_t d0[4] = {0, 0, 0, 0};
                {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d0, a0, b, d0);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d0, a1, b, d0);
                }
                float f0 = bw::i32_to_f32_fast_0x4B400000(d0[0]);
                float f1 = bw::i32_to_f32_fast_0x4B400000(d0[1]);
                float f2 = bw::i32_to_f32_fast_0x4B400000(d0[2]);
                float f3 = bw::i32_to_f32_fast_0x4B400000(d0[3]);
                if constexpr (NS >= 2) {
                    int32_t d1[4] = {0, 0, 0, 0};
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d1, a0, b, d1);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d1, a1, b, d1);
                    f0 = fmaf(254.0f, f0, bw::i32_to_f32_fast_0x4B400000(d1[0]));
                    f1 = fmaf(254.0f, f1, bw::i32_to_f32_fast_0x4B400000(d1[1]));
                    f2 = fmaf(254.0f, f2, bw::i32_to_f32_fast_0x4B400000(d1[2]));
                    f3 = fmaf(254.0f, f3, bw::i32_to_f32_fast_0x4B400000(d1[3]));
                }
                if constexpr (NS >= 3) {
                    int32_t d2[4] = {0, 0, 0, 0};
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d2, a0, b, d2);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d2, a1, b, d2);
                    f0 = fmaf(254.0f, f0, bw::i32_to_f32_fast_0x4B400000(d2[0]));
                    f1 = fmaf(254.0f, f1, bw::i32_to_f32_fast_0x4B400000(d2[1]));
                    f2 = fmaf(254.0f, f2, bw::i32_to_f32_fast_0x4B400000(d2[2]));
                    f3 = fmaf(254.0f, f3, bw::i32_to_f32_fast_0x4B400000(d2[3]));
                }
                const float c0 = s_xs[tok_base + t0][g];
                const float c1 = s_xs[tok_base + t1][g];
                tot[0] = fmaf(effA * c0, f0, tot[0]);
                tot[1] = fmaf(effA * c1, f1, tot[1]);
                tot[2] = fmaf(effB * c0, f2, tot[2]);
                tot[3] = fmaf(effB * c1, f3, tot[3]);
            };

            do_half(0, tot0);
            if (has_hi) do_half(8, tot1);
        }
        if (sb + 1 < sb1) __syncthreads();
    }

    float* dst = out + static_cast<size_t>(blockIdx.z) * zstride;
    if (okA) {
        if (t0 < N) dst[static_cast<size_t>(t0) * out_stride + rA] = tot0[0];
        if (t1 < N) dst[static_cast<size_t>(t1) * out_stride + rA] = tot0[1];
        if (8 + t0 < N) dst[static_cast<size_t>(8 + t0) * out_stride + rA] = tot1[0];
        if (8 + t1 < N) dst[static_cast<size_t>(8 + t1) * out_stride + rA] = tot1[1];
    }
    if (okB) {
        if (t0 < N) dst[static_cast<size_t>(t0) * out_stride + rB] = tot0[2];
        if (t1 < N) dst[static_cast<size_t>(t1) * out_stride + rB] = tot0[3];
        if (8 + t0 < N) dst[static_cast<size_t>(8 + t0) * out_stride + rB] = tot1[2];
        if (8 + t1 < N) dst[static_cast<size_t>(8 + t1) * out_stride + rB] = tot1[3];
    }
#else
    (void)W; (void)rows; (void)K; (void)N;
    (void)x1; (void)x2; (void)x3; (void)xs; (void)out; (void)out_stride; (void)zstride;
#endif
}

__global__ void __launch_bounds__(256) k_bw_ver_sum_z(
    const float* __restrict__ part, int nz, size_t zstride,
    int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows;
    const size_t r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}

// =====================================================================================================================
// 3. Expert-Deduplicated N=2..16 Routed MoE Verify Kernels (P <= 128 pairs -> distinct active experts <= P!)
// =====================================================================================================================
__global__ void __launch_bounds__(256) k_bw_ver_route(
    const int* __restrict__ idx, int P, int n_exp,
    int* __restrict__ perm, int* __restrict__ tile_e,
    int* __restrict__ exp_start, int* __restrict__ exp_cnt,
    int* __restrict__ ntiles) {
    __shared__ int cnt[kVerMaxExp];
    __shared__ int off[kVerMaxExp];
    const int tid = threadIdx.x;
    if (tid < n_exp) { cnt[tid] = 0; off[tid] = 0; }
    __syncthreads();
    if (tid < P) {
        const int e = idx[tid];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, nt = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = cnt[e];
            exp_start[e] = s;
            exp_cnt[e] = c;
            off[e] = s;
            if (c > 0) tile_e[nt++] = e;
            s += c;
        }
        *ntiles = nt;
    }
    __syncthreads();
    if (tid < P) {
        const int e = idx[tid];
        if (e >= 0 && e < n_exp) {
            const int pos = atomicAdd(&off[e], 1);
            perm[pos] = tid;
        }
    }
}

// Coalesced 16B cp.async.cg expert-deduplicated m16n8k32 MoE verify kernel (S1.5/S2_K/S3/S4/S5/S6/S2_E8P/S8_K).
// Grid: ((rows + 63) / 64, P) where P = N * top_k <= 128. Block: 128 (4 warps x 16 rows).
// One coalesced expert read serves ALL nt <= 16 tokens routed to it!
template <int C, bool DN, int NS>
__global__ void __launch_bounds__(128, C == 8 ? 3 : 4) k_bw_ver_moe(
    const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc,
    int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
    const int* __restrict__ perm, const int* __restrict__ tile_e,
    const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
    const int* __restrict__ ntiles,
    int top_k, int rows, int K, int I_moe,
    const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const int8_t* __restrict__ x3,
    const float* __restrict__ xs, float* __restrict__ out,
    const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
    if (!slab) return;

    __shared__ __align__(16) uint8_t s_w[VerSbStage<C>::kBytes];
    __shared__ __align__(16) int8_t  s_x1[16][kActRowPad];
    __shared__ __align__(16) int8_t  s_x2[NS >= 2 ? 16 : 1][kActRowPad];
    __shared__ __align__(16) int8_t  s_x3[NS >= 3 ? 16 : 1][kActRowPad];
    __shared__ uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ float s_xs[16][4];
    __shared__ int s_pair[16];
    __shared__ int s_xrow[16];

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gq    = lane >> 2;
    const int tq    = lane & 3;
    const int t0    = 2 * tq;
    const int t1    = t0 + 1;
    const int first = exp_start[e];
    const int nt    = min(16, exp_cnt[e]);
    if (nt <= 0) return;

    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += 128) s_tab[i] = e8p[i];
    } else if constexpr (C == 1) {
        (void)e8p;
        for (int b = tid; b < 256; b += 128) {
            uint32_t lo = 0, hi = 0;
            if (b < 243) {
                int x = b;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                    x /= 3;
                }
                hi = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
            }
            s_tab[2 * b] = lo;
            s_tab[2 * b + 1] = hi;
        }
    } else {
        (void)e8p;
    }

    if (tid < 16) {
        if (tid < nt) {
            const int p = perm[first + tid];
            s_pair[tid] = p;
            s_xrow[tid] = DN ? p : (p / top_k);
        } else {
            s_pair[tid] = -1;
            s_xrow[tid] = -1;
        }
    }
    // Zero unused token slots in SMEM once before the superblock loop
    for (int i = tid; i < 256; i += 128) {
        const int xt = i >> 4;
        const int c16 = i & 15;
        if (xt >= nt) {
            *reinterpret_cast<uint4*>(&s_x1[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NS >= 2) *reinterpret_cast<uint4*>(&s_x2[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NS >= 3) *reinterpret_cast<uint4*>(&s_x3[xt][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int rA_l = warp * 16 + gq;
    const int rB_l = rA_l + 8;
    const int rA   = row0 + rA_l;
    const int rB   = row0 + rB_l;
    const bool okA = (rA < rows);
    const bool okB = (rB < rows);
    const int grA  = okA ? rA : row0;
    const int grB  = okB ? rB : row0;
    const int rlA  = okA ? rA_l : 0;
    const int rlB  = okB ? rB_l : 0;

    constexpr float kHalf = (C == 1 || C == 7 || C == 8) ? 1.0f : 0.5f;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const bool has_hi = (nt > 8);

    const uint8_t* wbase = slab + (DN ? d.dn_off : static_cast<size_t>(2 * I_moe));

    float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = 0; sb < nsb; ++sb) {
        ver_stage_sb<C>(s_w, wbase, row0, rows, nsb, sb, tid);
        for (int i = tid; i < nt * 16; i += 128) {
            const int xt = i >> 4;
            const int c16 = i & 15;
            const int xr = s_xrow[xt];
            const size_t xo = static_cast<size_t>(xr) * K + static_cast<size_t>(sb) * 256 + c16 * 16;
            ver_cp16(&s_x1[xt][c16 * 16], x1 + xo);
            if constexpr (NS >= 2) ver_cp16(&s_x2[xt][c16 * 16], x2 + xo);
            if constexpr (NS >= 3) ver_cp16(&s_x3[xt][c16 * 16], x3 + xo);
        }
        if (tid < 64) {
            const int xt = tid >> 2;
            const int g  = tid & 3;
            const int xr = (xt < nt) ? s_xrow[xt] : -1;
            s_xs[xt][g] = (xr >= 0) ? xs[static_cast<size_t>(xr) * ngr + sb * 4 + g] : 0.0f;
        }
        ver_cp_commit_wait();
        __syncthreads();

        const uint8_t* blkA = ver_stage_row<C>(s_w, wbase, grA, rlA, nsb, sb);
        const uint8_t* blkB = ver_stage_row<C>(s_w, wbase, grB, rlB, nsb, sb);
        const float DhA = okA ? (__half2float(__ushort_as_half(ver_ld16_u(blkA))) * kHalf) : 0.0f;
        const float DhB = okB ? (__half2float(__ushort_as_half(ver_ld16_u(blkB))) * kHalf) : 0.0f;
        const uint8_t* plA = blkA + 6;
        const uint8_t* plB = blkB + 6;

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int goff = g * 64;
            const int base_idx = goff + tq * 4;
            uint32_t a0[4], a1[4];
            a0[0] = ver_decode4<C>(plA, base_idx, s_tab);
            a0[1] = ver_decode4<C>(plB, base_idx, s_tab);
            a0[2] = ver_decode4<C>(plA, base_idx + 16, s_tab);
            a0[3] = ver_decode4<C>(plB, base_idx + 16, s_tab);
            a1[0] = ver_decode4<C>(plA, base_idx + 32, s_tab);
            a1[1] = ver_decode4<C>(plB, base_idx + 32, s_tab);
            a1[2] = ver_decode4<C>(plA, base_idx + 48, s_tab);
            a1[3] = ver_decode4<C>(plB, base_idx + 48, s_tab);

            const float effA = okA ? (DhA * ver_div255(blkA[2 + g])) : 0.0f;
            const float effB = okB ? (DhB * ver_div255(blkB[2 + g])) : 0.0f;

            auto do_half = [&](int tok_base, float (&tot)[4]) {
                int32_t d0[4] = {0, 0, 0, 0};
                {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d0, a0, b, d0);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x1[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d0, a1, b, d0);
                }
                float f0 = bw::i32_to_f32_fast_0x4B400000(d0[0]);
                float f1 = bw::i32_to_f32_fast_0x4B400000(d0[1]);
                float f2 = bw::i32_to_f32_fast_0x4B400000(d0[2]);
                float f3 = bw::i32_to_f32_fast_0x4B400000(d0[3]);
                if constexpr (NS >= 2) {
                    int32_t d1[4] = {0, 0, 0, 0};
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d1, a0, b, d1);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x2[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d1, a1, b, d1);
                    f0 = fmaf(254.0f, f0, bw::i32_to_f32_fast_0x4B400000(d1[0]));
                    f1 = fmaf(254.0f, f1, bw::i32_to_f32_fast_0x4B400000(d1[1]));
                    f2 = fmaf(254.0f, f2, bw::i32_to_f32_fast_0x4B400000(d1[2]));
                    f3 = fmaf(254.0f, f3, bw::i32_to_f32_fast_0x4B400000(d1[3]));
                }
                if constexpr (NS >= 3) {
                    int32_t d2[4] = {0, 0, 0, 0};
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 16 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d2, a0, b, d2);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 32 + tq * 4]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_x3[tok_base + gq][goff + 48 + tq * 4]);
                    bw::sm120_mma_s8_m16n8k32(d2, a1, b, d2);
                    f0 = fmaf(254.0f, f0, bw::i32_to_f32_fast_0x4B400000(d2[0]));
                    f1 = fmaf(254.0f, f1, bw::i32_to_f32_fast_0x4B400000(d2[1]));
                    f2 = fmaf(254.0f, f2, bw::i32_to_f32_fast_0x4B400000(d2[2]));
                    f3 = fmaf(254.0f, f3, bw::i32_to_f32_fast_0x4B400000(d2[3]));
                }
                const float c0 = s_xs[tok_base + t0][g];
                const float c1 = s_xs[tok_base + t1][g];
                tot[0] = fmaf(effA * c0, f0, tot[0]);
                tot[1] = fmaf(effA * c1, f1, tot[1]);
                tot[2] = fmaf(effB * c0, f2, tot[2]);
                tot[3] = fmaf(effB * c1, f3, tot[3]);
            };

            do_half(0, tot0);
            if (has_hi) do_half(8, tot1);
        }
        if (sb + 1 < nsb) __syncthreads();
    }

    if (okA) {
        if (t0 < nt) out[static_cast<size_t>(s_pair[t0]) * rows + rA] = tot0[0];
        if (t1 < nt) out[static_cast<size_t>(s_pair[t1]) * rows + rA] = tot0[1];
        if (8 + t0 < nt) out[static_cast<size_t>(s_pair[8 + t0]) * rows + rA] = tot1[0];
        if (8 + t1 < nt) out[static_cast<size_t>(s_pair[8 + t1]) * rows + rA] = tot1[1];
    }
    if (okB) {
        if (t0 < nt) out[static_cast<size_t>(s_pair[t0]) * rows + rB] = tot0[2];
        if (t1 < nt) out[static_cast<size_t>(s_pair[t1]) * rows + rB] = tot0[3];
        if (8 + t0 < nt) out[static_cast<size_t>(s_pair[8 + t0]) * rows + rB] = tot1[2];
        if (8 + t1 < nt) out[static_cast<size_t>(s_pair[8 + t1]) * rows + rB] = tot1[3];
    }
#else
    (void)sec4; (void)desc; (void)layer_base; (void)slab_ptrs; (void)perm; (void)tile_e;
    (void)exp_start; (void)exp_cnt; (void)ntiles; (void)top_k; (void)rows; (void)K;
    (void)I_moe; (void)x1; (void)x2; (void)x3; (void)xs; (void)out; (void)e8p;
#endif
}

template <int NS>
void launch_split_act(const float* x, size_t n_groups, int8_t* q1, int8_t* q2, int8_t* q3, float* xs, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n_groups + 7u) / 8u);
    k_bw_ver_split_act<NS><<<blocks, 256, 0, s>>>(x, n_groups, q1, q2, q3, xs);
}

template <int NS>
void launch_dense_qp_ns(const int8_t* qp, const float* ep, int rows, int K, int N,
                        const BwVerifyWs& ws, float* dst, int stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 63) / 64), 1u, static_cast<unsigned>(nz));
    k_bw_ver_dense_qp<NS><<<grid, 128, 0, s>>>(qp, ep, rows, K, N, ws.x1, ws.x2, ws.x3, ws.xs, dst, stride, zstride);
}

template <int C, int NS>
void launch_dense_wire_ns(const uint8_t* W, int rows, int K, int N,
                          const BwVerifyWs& ws, float* dst, int stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 63) / 64), 1u, static_cast<unsigned>(nz));
    k_bw_ver_dense_wire<C, NS><<<grid, 128, 0, s>>>(W, rows, K, N, ws.x1, ws.x2, ws.x3, ws.xs, dst, stride, zstride);
}

template <bool DN, int NS>
void launch_moe_codes(unsigned code_mask, const BwVerifyWs& ws, const uint8_t* sec4, const ExpertDesc* desc,
                      int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I_moe,
                      const int8_t* x1, const int8_t* x2, const int8_t* x3, const float* xs, float* out,
                      const uint32_t* e8p, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>(P));
    if (code_mask & (1u << 1))
        k_bw_ver_moe<1, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                     ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 2))
        k_bw_ver_moe<2, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                     ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 3))
        k_bw_ver_moe<3, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                     ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 4))
        k_bw_ver_moe<4, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                     ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 5))
        k_bw_ver_moe<5, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                     ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 6))
        k_bw_ver_moe<6, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                     ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 7))
        k_bw_ver_moe<7, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                     ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 8))
        k_bw_ver_moe<8, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                     ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
}

}  // namespace
#endif  // !defined(STRATA_USE_HIP)

bool bw_verify_init(int device) {
#if defined(STRATA_USE_HIP)
    (void)device;
    return false;
#else
    if (device < 0 || device >= 64) return false;
    if (!bw::win_tc_on(device)) return false;
    std::lock_guard<std::mutex> lk(g_ws_mu);
    BwVerifyWs& ws = g_ws[device];
    if (ws.inited) return true;
    cudaSetDevice(device);
    auto al = [](size_t x) { return (x + 255u) & ~size_t(255); };
    const size_t bx  = al(static_cast<size_t>(kVerMaxN) * kVerMaxK);
    const size_t bxs = al(static_cast<size_t>(kVerMaxN) * (kVerMaxK / 64) * sizeof(float));
    const size_t bmx = al(static_cast<size_t>(kVerMaxP) * 2048u);
    const size_t bmxs= al(static_cast<size_t>(kVerMaxP) * 32u * sizeof(float));
    const size_t bp  = al(static_cast<size_t>(kVerMaxNz) * kVerMaxN * kVerMaxRow * sizeof(float));
    const size_t br  = al(static_cast<size_t>(kVerMaxP + 3 * kVerMaxExp + 16) * sizeof(int));
    const size_t total = 3 * bx + bxs + 3 * bmx + bmxs + bp + br;
    if (cudaMalloc(&ws.arena, total) != cudaSuccess) {
        (void)cudaGetLastError();
        ws.arena = nullptr;
        return false;
    }
    uint8_t* p = static_cast<uint8_t*>(ws.arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += b; return static_cast<void*>(r); };
    ws.x1   = static_cast<int8_t*>(take(bx));
    ws.x2   = static_cast<int8_t*>(take(bx));
    ws.x3   = static_cast<int8_t*>(take(bx));
    ws.xs   = static_cast<float*>(take(bxs));
    ws.mx1  = static_cast<int8_t*>(take(bmx));
    ws.mx2  = static_cast<int8_t*>(take(bmx));
    ws.mx3  = static_cast<int8_t*>(take(bmx));
    ws.mxs  = static_cast<float*>(take(bmxs));
    ws.part = static_cast<float*>(take(bp));
    int* ri = static_cast<int*>(take(br));
    ws.perm      = ri; ri += kVerMaxP;
    ws.tile_e    = ri; ri += kVerMaxExp;
    ws.exp_start = ri; ri += kVerMaxExp;
    ws.exp_cnt   = ri; ri += kVerMaxExp;
    ws.ntiles    = ri;
    ws.device = device;
    ws.inited = true;
    return true;
#endif
}

void bw_verify_release() {
#if !defined(STRATA_USE_HIP)
    std::lock_guard<std::mutex> lk(g_ws_mu);
    for (int d = 0; d < 64; ++d) {
        if (g_ws[d].arena) {
            cudaFree(g_ws[d].arena);
            g_ws[d] = BwVerifyWs{};
        }
    }
#endif
}

bool bw_verify_dense_prequant(const float* x, int N, int K, int device, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)x; (void)N; (void)K; (void)device; (void)s;
    return false;
#else
    if (device < 0 || device >= 64) return false;
    if (N < bw::win_tc_min_n(device) || N > kVerMaxN || K < 256 || K > kVerMaxK || (K & 255) != 0) return false;
    if (!bw::win_tc_on(device)) return false;
    const BwVerifyWs& ws = g_ws[device];
    if (!ws.inited) return false;

    const int ns = bw::win_tc_ns(device);
    const size_t n_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    if (ns >= 3) launch_split_act<3>(x, n_groups, ws.x1, ws.x2, ws.x3, ws.xs, s);
    else if (ns == 2) launch_split_act<2>(x, n_groups, ws.x1, ws.x2, ws.x3, ws.xs, s);
    else launch_split_act<1>(x, n_groups, ws.x1, ws.x2, ws.x3, ws.xs, s);
    return true;
#endif
}

bool bw_verify_dense_use_x(const uint8_t* W, int code, int rows, int K,
                           const int8_t* qp, const float* ep,
                           int N, float* out, int out_stride,
                           int device, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)W; (void)code; (void)rows; (void)K; (void)qp; (void)ep;
    (void)N; (void)out; (void)out_stride; (void)device; (void)s;
    return false;
#else
    if (device < 0 || device >= 64) return false;
    if (N < bw::win_tc_min_n(device) || N > kVerMaxN || rows < 1 || rows > kVerMaxRow || K < 256 || K > kVerMaxK || (K & 255) != 0) return false;
    if (code != 2 && code != 3 && code != 4 && code != 5 && code != 6 && code != 8) return false;
    if (code == 2 && bw::exact_mode(device)) return false;
    if (!bw::win_tc_on(device)) return false;
    const BwVerifyWs& ws = g_ws[device];
    if (!ws.inited) return false;

    const int ns = bw::win_tc_ns(device);
    const int rb = (rows + 63) / 64;
    const int nsb = K >> 8;
    const int target_ctas = std::max(128, bw::device_profile(device).persistent_gemm_ctas);
    const size_t part_cap_floats = static_cast<size_t>(kVerMaxNz) * kVerMaxN * kVerMaxRow;
    int nz = 1;
    while (rb * nz < target_ctas && nz < 32 && (nsb % (nz * 2)) == 0 &&
           static_cast<size_t>(nz * 2) * static_cast<size_t>(N) * static_cast<size_t>(rows) <= part_cap_floats) {
        nz *= 2;
    }

    float* dst = (nz > 1) ? ws.part : out;
    const int stride = (nz > 1) ? rows : out_stride;
    const size_t zstride = (nz > 1) ? (static_cast<size_t>(N) * static_cast<size_t>(rows)) : 0u;

    if (code == 8 && qp && ep) {
        if (ns >= 3) launch_dense_qp_ns<3>(qp, ep, rows, K, N, ws, dst, stride, zstride, nz, s);
        else if (ns == 2) launch_dense_qp_ns<2>(qp, ep, rows, K, N, ws, dst, stride, zstride, nz, s);
        else launch_dense_qp_ns<1>(qp, ep, rows, K, N, ws, dst, stride, zstride, nz, s);
    } else if (code == 8) {
        if (ns >= 3) launch_dense_wire_ns<8, 3>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else if (ns == 2) launch_dense_wire_ns<8, 2>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else launch_dense_wire_ns<8, 1>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
    } else if (code == 6) {
        if (ns >= 3) launch_dense_wire_ns<6, 3>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else if (ns == 2) launch_dense_wire_ns<6, 2>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else launch_dense_wire_ns<6, 1>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
    } else if (code == 5) {
        if (ns >= 3) launch_dense_wire_ns<5, 3>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else if (ns == 2) launch_dense_wire_ns<5, 2>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else launch_dense_wire_ns<5, 1>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
    } else if (code == 4) {
        if (ns >= 3) launch_dense_wire_ns<4, 3>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else if (ns == 2) launch_dense_wire_ns<4, 2>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else launch_dense_wire_ns<4, 1>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
    } else if (code == 3) {
        if (ns >= 3) launch_dense_wire_ns<3, 3>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else if (ns == 2) launch_dense_wire_ns<3, 2>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else launch_dense_wire_ns<3, 1>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
    } else {
        if (ns >= 3) launch_dense_wire_ns<2, 3>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else if (ns == 2) launch_dense_wire_ns<2, 2>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
        else launch_dense_wire_ns<2, 1>(W, rows, K, N, ws, dst, stride, zstride, nz, s);
    }

    if (nz > 1) {
        const unsigned blocks = static_cast<unsigned>((static_cast<size_t>(N) * rows + 255u) / 256u);
        k_bw_ver_sum_z<<<blocks, 256, 0, s>>>(ws.part, nz, zstride, N, rows, out, out_stride);
    }
    return true;
#endif
}

bool bw_verify_dense(const uint8_t* W, int code, int rows, int K,
                     const int8_t* qp, const float* ep,
                     const float* x, int N, float* out, int out_stride,
                     int device, cudaStream_t s) {
#if defined(STRATA_USE_HIP)   // NVIDIA-only path (bw::device_profile is off on HIP): no kernels, so the caller keeps the stock verify
    (void)W; (void)code; (void)rows; (void)K; (void)qp; (void)ep; (void)x; (void)N; (void)out; (void)out_stride; (void)device; (void)s;
    return false;
#else
    if (N < 2 || N > 64) return false;
    if (N <= kVerMaxN) {
        if (!bw_verify_dense_prequant(x, N, K, device, s)) return false;
        return bw_verify_dense_use_x(W, code, rows, K, qp, ep, N, out, out_stride, device, s);
    }
    for (int off = 0; off < N; off += kVerMaxN) {
        const int nb = std::min(kVerMaxN, N - off);
        if (!bw_verify_dense_prequant(x + static_cast<size_t>(off) * K, nb, K, device, s)) return false;
        if (!bw_verify_dense_use_x(W, code, rows, K, qp, ep, nb, out + static_cast<size_t>(off) * out_stride, out_stride, device, s)) return false;
    }
    return true;
#endif
}

bool bw_verify_moe(const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                   const uint8_t* const* slab_ptrs, const int* d_idx,
                   int N, int top_k, int n_exp, int D, int I_moe,
                   unsigned gu_code_mask, const float* d_xr,
                   float* d_gu, float* d_act, float* d_ye,
                   int device, cudaStream_t s,
                   unsigned dn_code_mask) {
#if defined(STRATA_USE_HIP)
    (void)sec4; (void)desc; (void)layer_base; (void)slab_ptrs; (void)d_idx;
    (void)N; (void)top_k; (void)n_exp; (void)D; (void)I_moe; (void)gu_code_mask; (void)dn_code_mask;
    (void)d_xr; (void)d_gu; (void)d_act; (void)d_ye; (void)device; (void)s;
    return false;
#else
    if (device < 0 || device >= 64) return false;
    if (N > kVerMaxN && N <= 64) {
        for (int off = 0; off < N; off += kVerMaxN) {
            const int nb = std::min(kVerMaxN, N - off);
            if (!bw_verify_moe(sec4, desc, layer_base, slab_ptrs,
                               d_idx + static_cast<size_t>(off) * top_k,
                               nb, top_k, n_exp, D, I_moe, gu_code_mask,
                               d_xr + static_cast<size_t>(off) * D,
                               d_gu + static_cast<size_t>(off) * top_k * 2 * I_moe,
                               d_act + static_cast<size_t>(off) * top_k * I_moe,
                               d_ye + static_cast<size_t>(off) * top_k * D,
                               device, s, dn_code_mask)) {
                return false;
            }
        }
        return true;
    }
    const int P = N * top_k;
    if (N < bw::win_tc_min_n(device) || N > kVerMaxN || P > kVerMaxP || n_exp > kVerMaxExp || D > 2048 || I_moe > 2048) return false;
    if ((D & 255) != 0 || (I_moe & 255) != 0) return false;
    const unsigned dn_mask = (dn_code_mask != 0u) ? dn_code_mask : gu_code_mask;
    // Compact low-bit mixed-code experts (S1.5/S2_K/S2_E8P): faster on 1-launch k_fused at N < 4 (nt ~= 1),
    // and skipped in EXACT mode across all archs (incl. sm_120 Wide-64) to keep 0-ULP greedy parity with Plain N=1.
    constexpr unsigned kCompactLowBit = (1u << 1) | (1u << 2) | (1u << 7);
    if ((N < 4 || bw::exact_mode(device)) && ((gu_code_mask | dn_mask) & kCompactLowBit) != 0u) return false;
    // Supported fast verify codes: S1.5 (1), S2_K (2), S3_K (3), S4_K (4), S5_K (5), S6_K (6), S2_E8P (7), S8_K (8).
    constexpr unsigned kSupported = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8);
    if (gu_code_mask == 0u || ((gu_code_mask | dn_mask) & ~kSupported) != 0u) return false;
    if (!bw::win_tc_on(device)) return false;
    const BwVerifyWs& ws = g_ws[device];
    if (!ws.inited) return false;
    const uint32_t* e8p = ((gu_code_mask | dn_mask) & (1u << 7)) ? moe_e8p_table_dev(device) : nullptr;
    if (((gu_code_mask | dn_mask) & (1u << 7)) && !e8p) return false;

    const int ns = bw::win_tc_ns(device);
    // 1. Deduplicate P <= 128 pairs into distinct active experts
    k_bw_ver_route<<<1, 256, 0, s>>>(d_idx, P, n_exp, ws.perm, ws.tile_e, ws.exp_start, ws.exp_cnt, ws.ntiles);

    // 2. Quantize N input rows [N][D] into ws.mx* (100% isolated from concurrent dense ws.x* on stream s2!)
    //    and run expert-deduplicated Gate+Up m16n8k32.
    const size_t gu_groups = static_cast<size_t>(N) * static_cast<size_t>(D >> 6);
    if (ns >= 3) {
        launch_split_act<3>(d_xr, gu_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<false, 3>(gu_code_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I_moe, D, I_moe,
                                   ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_gu, e8p, s);
    } else if (ns == 2) {
        launch_split_act<2>(d_xr, gu_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<false, 2>(gu_code_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I_moe, D, I_moe,
                                   ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_gu, e8p, s);
    } else {
        launch_split_act<1>(d_xr, gu_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<false, 1>(gu_code_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I_moe, D, I_moe,
                                   ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_gu, e8p, s);
    }

    // 3. SwiGLU + sxd divide + FWHT-128 -> float d_act[P][I_moe]
    moe_act(sec4, desc, layer_base, d_idx, d_gu, N, top_k, I_moe, 0.0f, false, d_act, false, s, slab_ptrs);

    // 4. Quantize P intermediate rows [P][I_moe] into ws.mx* and run expert-deduplicated Down m16n8k32
    const size_t dn_groups = static_cast<size_t>(P) * static_cast<size_t>(I_moe >> 6);
    if (ns >= 3) {
        launch_split_act<3>(d_act, dn_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<true, 3>(dn_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I_moe, I_moe,
                                  ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_ye, e8p, s);
    } else if (ns == 2) {
        launch_split_act<2>(d_act, dn_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<true, 2>(dn_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I_moe, I_moe,
                                  ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_ye, e8p, s);
    } else {
        launch_split_act<1>(d_act, dn_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<true, 1>(dn_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I_moe, I_moe,
                                  ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_ye, e8p, s);
    }
    return true;
#endif
}

}  // namespace strata::q4lite::gpu
