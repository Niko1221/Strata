// engine/src/inkling2/cuda/ink_pascal_sm61.cuh - Cleanroom Strata-native Pascal (sm_61 / sm_60) MoE & Dense Kernels
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Ported from Strata's cleanroom QFN Pascal kernels (strata_pascal_dp4a.cuh + q8_sm60.cuh):
//   - Strictly arch-separated: sm_61 (GTX 1080 Ti / TITAN Xp / Tesla P40) has 47 TOPS __dp4a and 1/64-rate HFMA2,
//     whereas sm_60 (Tesla P100) has native 2x-rate HFMA2 and no __dp4a.
//   - Zero-I2F 0x4B400000 magic bias int32->float conversion + 4-row x 8-token register-tiled DP4A with
//     cooperative shared-memory activation tiling (4x fewer activation reads, 8x weight reuse, zero spills).
//   - Covers SF4 (exact E2M1x2 int8 -> 47 TOPS __dp4a!), MX8 (FP32 FMA tiled -> avoids 1/64-rate HFMA2!),
//     S_K (fixes SM_M=1 global thrash), and ALL GGUF quant families (Q8_0, IQ3_S, IQ4_NL, Q2_0, K-quants).
//   - Also provides shared-activation S_K unembed GEMV for sm_61 / sm_60.
//   - Included from ink_moe_cuda.cuh after ink_iq_wfrag, sk_unpack8_lane8, and InkMoeTables are defined.
#pragma once

#if defined(__CUDACC__)

inline std::atomic<uint64_t>& ink_diag_pascal_dp4a_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }

// Exact zero-I2F int32 -> float conversion for |v| < 2^22 (ported from strata_pascal_dp4a.cuh)
__device__ __forceinline__ float ink_i2f_magic(int32_t v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f;
}

// 4-register branchless LUT converting four 4-bit E2M1 nibbles (one per byte, 0..15) to exact signed int8 E2M1 * 2:
//   0..7  -> { 0,  1,  2,  3,  4,  6,  8, 12}
//   8..15 -> { 0, -1, -2, -3, -4, -6, -8,-12}
// Enables exact 47 TOPS hardware __dp4a for NVFP4 (SF4) on Pascal sm_61!
__device__ __forceinline__ uint32_t ink_sf4_x2_lut4(uint32_t b) {
    constexpr uint32_t L0 = 0x03020100u;  // { 0,  1,  2,  3}
    constexpr uint32_t L1 = 0x0C080604u;  // { 4,  6,  8, 12}
    constexpr uint32_t H0 = 0xFDFEFF00u;  // { 0, -1, -2, -3}
    constexpr uint32_t H1 = 0xF4F8FAFCu;  // {-4, -6, -8,-12}
    const uint32_t t = b & 0x07070707u;
    const uint32_t u = t | (t >> 4);
    const uint32_t s = (u & 0x000000FFu) | ((u >> 8) & 0x0000FF00u);
    const uint32_t lo = __byte_perm(L0, L1, s);
    const uint32_t hi = __byte_perm(H0, H1, s);
    const uint32_t m  = __vcmpgtu4(b, 0x07070707u);
    return lo ^ ((lo ^ hi) & m);
}

// Unpack 4 packed SF4 bytes (8 E2M1 elements) -> two uint32_t of 4 exact signed int8 E2M1*2 values each
__device__ __forceinline__ void ink_sf4_unpack8_i8x2(uint32_t p4, uint32_t& w0, uint32_t& w1) {
    const uint32_t n0 = (p4 & 0x0000000Fu) | ((p4 & 0x000000F0u) << 4) |
                        ((p4 & 0x00000F00u) << 8) | ((p4 & 0x0000F000u) << 12);
    const uint32_t ph = p4 >> 16;
    const uint32_t n1 = (ph & 0x0000000Fu) | ((ph & 0x000000F0u) << 4) |
                        ((ph & 0x00000F00u) << 8) | ((ph & 0x0000F000u) << 12);
    w0 = ink_sf4_x2_lut4(n0);
    w1 = ink_sf4_x2_lut4(n1);
}

// ============================================================================
// 1. Pascal sm_61 4-Row x 8-Token SMEM-Tiled DP4A Prefill Kernel for NVFP4 (SF4) Experts!
//    Unlocks 47 TOPS hardware __dp4a on GTX 1080 Ti / TITAN Xp / Tesla P40 (vs 0.18 TFLOPS HFMA2!).
//    Grid: (ROWS_N / 16 = 144, max_act), Block: 128 (4 warps x 4 output rows = 16 rows/CTA).
//    GU=true: rows are interleaved (gate_f, up_f) = (2*f, 2*f+1), so 4 rows = 2 complete features!
// ============================================================================
template <bool GU>
__global__ void __launch_bounds__(128) k_ink_moe_sf4_pascal_dp4a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ aq,       // GU: xq_g32 [M][72]; DN: hq_g32 [P][36]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out) {                // GU: h_f32 [P][1152]; DN: y_pair [P][2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (GU ? ed.gu_code : ed.dn_code) != FMT_SF4) return;

    constexpr int K      = GU ? kInkHidden : kInkInter;
    constexpr int NB     = K >> 5;            // 72 (GU) or 36 (DN) 32-element blocks
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden;  // 2304
    constexpr int kR     = 4;
    constexpr int kNC    = 8;
    constexpr int kBS    = 4;                 // 4 x 32-elem blocks = 128 elems per SMEM tile (72 = 18*4, 36 = 9*4!)
    constexpr size_t W_P_ROW = K / 2;
    constexpr size_t W_S_ROW = K / 16;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * kR;
    if (row0 >= ROWS_N) return;

    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    const uint8_t* body = sec4_base + ed.body_off;
    const float2 h_sc = *reinterpret_cast<const float2*>(body + (GU ? 0 : 8));
    const float w_outer = (h_sc.x / h_sc.y) * 0.5f;  // * 0.5f compensates for exact E2M1 * 2 int8 LUT!
    const uint8_t* base_p = body + (GU ? 16u : ed.dn_off);
    const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;

    // 32 lanes split across 4 blocks of 32 elements: sub = lane >> 3 (0..3), seg = lane & 7 (4 elems/lane -> 1 dp4a? Wait:
    // Better: 2 blocks per iter or 4 blocks with 8 lanes/block = 4 elems/lane, or 8 blocks with 4 lanes/block = 8 elems/lane!)
    // Use 4 blocks (kBS = 4), 8 lanes/block (sub = lane >> 3 in 0..3, l8 = lane & 7 in 0..7):
    //   each lane handles 4 consecutive elements (2 packed SF4 bytes -> 1 __dp4a per token!),
    //   l8 < 4 uses SF4 scale 2*b+0 (elems 0..15), l8 >= 4 uses SF4 scale 2*b+1 (elems 16..31)!
    const int sub = lane >> 3;  // 0..3 block in tile
    const int l8  = lane & 7;   // 0..7 group of 4 elements within 32-elem block

    // Cooperative SMEM tile: 4 blocks x 8 tokens x 8 uint32 = 1,024 B + scales 128 B + src 32 B = 1,184 B!
    __shared__ int      s_src[kNC];
    __shared__ uint32_t s_xq[kBS][kNC][8];
    __shared__ float    s_xd[kBS][kNC];

    for (int k0 = 0; k0 < cnt; k0 += kNC) {
        const int n_e = min(kNC, cnt - k0);
        if (tid < n_e) {
            const int slot = beg + k0 + tid;
            s_src[tid] = GU ? tb.tok_idx[slot] : slot;
        }
        __syncthreads();

        float acc[kR][kNC];
#pragma unroll
        for (int r = 0; r < kR; ++r)
#pragma unroll
            for (int c = 0; c < kNC; ++c) acc[r][c] = 0.0f;

        for (int b0 = 0; b0 < NB; b0 += kBS) {
            // 128 threads load n_e * 4 blocks (<= 32 blocks x 4 threads/block = 128 threads -> 1 single coalesced wave!)
            const int total_b = n_e * kBS;
            if (tid < total_b * 4) {
                const int blk_idx = tid >> 2;
                const int q2 = tid & 3;
                const int c  = blk_idx / kBS;
                const int bb = blk_idx - c * kBS;
                const InkQ8_1_G32* xb = aq + (size_t)s_src[c] * NB + (b0 + bb);
                const uint2 v = reinterpret_cast<const uint2*>(xb->qs)[q2];
                s_xq[bb][c][2 * q2 + 0] = v.x;
                s_xq[bb][c][2 * q2 + 1] = v.y;
                if (q2 == 0) s_xd[bb][c] = xb->d;
            }
            __syncthreads();

            const int b = b0 + sub;
            const int p_off = b * 16 + l8 * 2;
            const int s_off = b * 2 + (l8 >> 2);
            uint32_t xv[kNC];
            float xd[kNC];
#pragma unroll
            for (int c = 0; c < kNC; ++c) {
                xv[c] = (c < n_e) ? s_xq[sub][c][l8] : 0u;
                xd[c] = (c < n_e) ? s_xd[sub][c]     : 0.0f;
            }

#pragma unroll
            for (int r = 0; r < kR; ++r) {
                const int gr = row0 + r;
                const uint16_t p2 = ld16_u(base_p + (size_t)gr * W_P_ROW + p_off);
                const uint32_t nib4 = (p2 & 0x000Fu) | ((p2 & 0x00F0u) << 4) |
                                      ((p2 & 0x0F00u) << 8) | ((p2 & 0xF000u) << 12);
                const uint32_t w4 = ink_sf4_x2_lut4(nib4);
                const float sw = e4m3_to_f32(base_s[(size_t)gr * W_S_ROW + s_off]);
#pragma unroll
                for (int c = 0; c < kNC; ++c) {
                    if (c < n_e) {
                        const int32_t dot = __dp4a((int)w4, (int)xv[c], 0);
                        acc[r][c] = fmaf(sw * xd[c], ink_i2f_magic(dot), acc[r][c]);
                    }
                }
            }
            __syncthreads();
        }

        // Warp-reduce and write outputs
#pragma unroll
        for (int c = 0; c < kNC; ++c) {
            if (c < n_e) {
                const int slot = beg + k0 + c;
                if constexpr (GU) {
                    const float g0 = warp_sum(acc[0][c]) * w_outer;
                    const float u0 = warp_sum(acc[1][c]) * w_outer;
                    const float g1 = warp_sum(acc[2][c]) * w_outer;
                    const float u1 = warp_sum(acc[3][c]) * w_outer;
                    if (lane == 0) {
                        const int f0 = row0 >> 1;
                        out[(size_t)slot * kInkInter + f0 + 0] = situ_f32(g0, u0);
                        out[(size_t)slot * kInkInter + f0 + 1] = situ_f32(g1, u1);
                    }
                } else {
                    const int pair = tb.pairs[slot];
                    const float s = w_outer * topk_w[pair];
                    const float v0 = warp_sum(acc[0][c]) * s;
                    const float v1 = warp_sum(acc[1][c]) * s;
                    const float v2 = warp_sum(acc[2][c]) * s;
                    const float v3 = warp_sum(acc[3][c]) * s;
                    if (lane == 0) {
                        float* dst = out + (size_t)pair * kInkHidden + row0;
                        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)aq; (void)topk_w; (void)out;
#endif
}

// ============================================================================
// 2. Pascal sm_61 4-Row x 8-Token SMEM-Tiled FP32 Prefill Kernel for MX8 Experts (avoids 1/64-rate HFMA2!)
// ============================================================================
template <bool GU>
__global__ void __launch_bounds__(128) k_ink_moe_mx8_pascal_f32(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,
    const float* __restrict__ topk_w,
    float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (GU ? ed.gu_code : ed.dn_code) != FMT_MX8) return;

    constexpr int K      = GU ? kInkHidden : kInkInter;
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden;
    constexpr int kR     = 4;
    constexpr int kNC    = 8;
    constexpr int kKT    = 128;  // 4 x 32-elem MX8 blocks per SMEM tile (128 * 8 * 4 = 4 KB!)
    constexpr size_t W_P_ROW = K;
    constexpr size_t W_S_ROW = K / 32;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * kR;
    if (row0 >= ROWS_N) return;

    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* base_p = body + (GU ? 0u : ed.dn_off);
    const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;

    __shared__ int   s_src[kNC];
    __shared__ float s_x[kNC][kKT];

    for (int k0 = 0; k0 < cnt; k0 += kNC) {
        const int n_e = min(kNC, cnt - k0);
        if (tid < n_e) {
            const int slot = beg + k0 + tid;
            s_src[tid] = GU ? tb.tok_idx[slot] : slot;
        }
        __syncthreads();

        float acc[kR][kNC];
#pragma unroll
        for (int r = 0; r < kR; ++r)
#pragma unroll
            for (int c = 0; c < kNC; ++c) acc[r][c] = 0.0f;

        for (int ko = 0; ko < K; ko += kKT) {
            // Load n_e * 128 floats (n_e * 32 float4s -> <= 2 iterations of 128 threads!)
            for (int idx = tid; idx < n_e * (kKT / 4); idx += 128) {
                const int c = idx >> 5;
                const int q = idx & 31;
                reinterpret_cast<float4*>(s_x[c])[q] =
                    *reinterpret_cast<const float4*>(act_f32 + (size_t)s_src[c] * K + ko + q * 4);
            }
            __syncthreads();

            // 32 lanes handle 128 elements = 4 consecutive elements/lane!
            float4 xv[kNC];
#pragma unroll
            for (int c = 0; c < kNC; ++c) {
                xv[c] = (c < n_e) ? reinterpret_cast<const float4*>(s_x[c])[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const int blk_s = (ko + lane * 4) >> 5;
#pragma unroll
            for (int r = 0; r < kR; ++r) {
                const int gr = row0 + r;
                const float sc = ue8m0_to_f32(base_s[(size_t)gr * W_S_ROW + blk_s]);
                const uint32_t w4 = *reinterpret_cast<const uint32_t*>(base_p + (size_t)gr * W_P_ROW + ko + lane * 4);
                const float f0 = e4m3_to_f32((uint8_t)(w4 & 0xFFu)) * sc;
                const float f1 = e4m3_to_f32((uint8_t)((w4 >> 8) & 0xFFu)) * sc;
                const float f2 = e4m3_to_f32((uint8_t)((w4 >> 16) & 0xFFu)) * sc;
                const float f3 = e4m3_to_f32((uint8_t)(w4 >> 24)) * sc;
#pragma unroll
                for (int c = 0; c < kNC; ++c) {
                    if (c < n_e) {
                        acc[r][c] = fmaf(f0, xv[c].x, acc[r][c]);
                        acc[r][c] = fmaf(f1, xv[c].y, acc[r][c]);
                        acc[r][c] = fmaf(f2, xv[c].z, acc[r][c]);
                        acc[r][c] = fmaf(f3, xv[c].w, acc[r][c]);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int c = 0; c < kNC; ++c) {
            if (c < n_e) {
                const int slot = beg + k0 + c;
                if constexpr (GU) {
                    const float g0 = warp_sum(acc[0][c]), u0 = warp_sum(acc[1][c]);
                    const float g1 = warp_sum(acc[2][c]), u1 = warp_sum(acc[3][c]);
                    if (lane == 0) {
                        const int f0 = row0 >> 1;
                        out[(size_t)slot * kInkInter + f0 + 0] = situ_f32(g0, u0);
                        out[(size_t)slot * kInkInter + f0 + 1] = situ_f32(g1, u1);
                    }
                } else {
                    const int pair = tb.pairs[slot];
                    const float rw = topk_w[pair];
                    const float v0 = warp_sum(acc[0][c]) * rw, v1 = warp_sum(acc[1][c]) * rw;
                    const float v2 = warp_sum(acc[2][c]) * rw, v3 = warp_sum(acc[3][c]) * rw;
                    if (lane == 0) {
                        float* dst = out + (size_t)pair * kInkHidden + row0;
                        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out;
#endif
}

// ============================================================================
// 3. Pascal sm_61 4-Row x 8-Token SMEM-Tiled DP4A Prefill Kernel for ALL S_K Experts (SQ-15 / SQ-10)!
//    Fixes SM_M=1 global-memory thrash in k_ink_moe_gu_sk_fmt<FMT, 16> with cooperative 2.56 KB SMEM tiling!
// ============================================================================
template <bool GU, int FMT>
__global__ void __launch_bounds__(128) k_ink_moe_sk_pascal_dp4a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ act_sk,   // GU: [M, 36]; DN: [P, 18]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out) {                // GU: h_f32 [P][1152]; DN: y_pair [P][2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (GU ? ed.gu_code : ed.dn_code) != FMT) return;

    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden;  // 2304
    constexpr int NG       = GU ? (kInkHidden / 64) : (kInkInter / 64);  // 36 (GU) or 18 (DN)
    constexpr int SB       = ink_sb_bytes(FMT);
    constexpr float HALF   = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    constexpr int kR       = 4;
    constexpr int kNC      = 8;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * kR;
    if (row0 >= ROWS_N) return;

    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t gu_row_b  = 9ull * (size_t)SB;
    constexpr size_t dn_pair_b = 9ull * (size_t)SB;

    // 32 lanes split across kGT=2 groups of 64 elements -> g_loc = lane >> 4 (0..1), l16 = lane & 15 (0..15):
    //   each lane handles 4 consecutive elements! Wait: sk_unpack8_lane8 handles 8 elements (lg in 0..7).
    //   Use kGT = 4 (4 groups of 64 = 256 elems, 8 lanes/group -> exact match for sk_unpack8_lane8!!),
    //   with boundary check `g_cur < NG` (for DN NG=18: last tile has 2 valid groups, 0 wasted work!).
    const int g_loc = lane >> 3;  // 0..3
    const int lg    = lane & 7;   // 0..7 (8 elements per lane -> 2x __dp4a!)
    const int in_g  = lg * 8;

    __shared__ int         s_src[kNC];
    __shared__ InkQ8_1_G64 s_aq[kNC][4];  // 8 * 4 * 80 = 2,560 B SMEM!

    for (int k0 = 0; k0 < cnt; k0 += kNC) {
        const int n_e = min(kNC, cnt - k0);
        if (tid < n_e) {
            const int slot = beg + k0 + tid;
            s_src[tid] = GU ? tb.tok_idx[slot] : slot;
        }
        __syncthreads();

        float acc[kR][kNC];
#pragma unroll
        for (int r = 0; r < kR; ++r)
#pragma unroll
            for (int c = 0; c < kNC; ++c) acc[r][c] = 0.0f;

        for (int g0 = 0; g0 < NG; g0 += 4) {
            const int ng_t = min(4, NG - g0);
            // Load n_e * ng_t InkQ8_1_G64 structs (5 uint4s each = <= 160 uint4s -> 1-2 iterations of 128 thr!)
            const int total_u4 = n_e * ng_t * 5;
            for (int idx = tid; idx < total_u4; idx += 128) {
                const int blk_i = idx / 5;
                const int u_i   = idx - blk_i * 5;
                const int c     = blk_i / ng_t;
                const int gl    = blk_i - c * ng_t;
                const uint4* src = reinterpret_cast<const uint4*>(act_sk + (size_t)s_src[c] * NG + g0 + gl);
                reinterpret_cast<uint4*>(&s_aq[c][gl])[u_i] = src[u_i];
            }
            __syncthreads();

            const bool g_ok = (g_loc < ng_t);
            const int xg = g0 + g_loc;
            uint2 x2[kNC];
            float xd[kNC], xs[kNC];
#pragma unroll
            for (int c = 0; c < kNC; ++c) {
                if (c < n_e && g_ok) {
                    const InkQ8_1_G64& xb = s_aq[c][g_loc];
                    x2[c] = *reinterpret_cast<const uint2*>(xb.qs + in_g);
                    xd[c] = xb.d;
                    xs[c] = xb.s;
                } else {
                    x2[c] = make_uint2(0u, 0u); xd[c] = 0.0f; xs[c] = 0.0f;
                }
            }

            if (g_ok) {
#pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int phys_row = row0 + r;
                    const uint8_t* blk;
                    int sg;
                    if constexpr (GU) {
                        blk = gu_base + (size_t)phys_row * gu_row_b + (size_t)(xg >> 2) * SB;
                        sg  = xg & 3;
                    } else {
                        const int pair_r = phys_row >> 1;
                        const int sub_glob = xg + (phys_row & 1) * 18;
                        blk = body + ed.dn_off + (size_t)pair_r * dn_pair_b + (size_t)(sub_glob >> 2) * SB;
                        sg  = sub_glob & 3;
                    }
                    const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
                    uint32_t w0, w1;
                    sk_unpack8_lane8<FMT>(blk + 6, sg, lg, w0, w1);
#pragma unroll
                    for (int c = 0; c < kNC; ++c) {
                        if (c < n_e) {
                            const int32_t dot = __dp4a((int)w1, (int)x2[c].y, __dp4a((int)w0, (int)x2[c].x, 0));
                            acc[r][c] = fmaf(eff * xd[c], ink_i2f_magic(dot), acc[r][c]);
                            if constexpr (HAS_HALF) {
                                if (lg == 0) acc[r][c] = fmaf(-eff * HALF, xs[c], acc[r][c]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int c = 0; c < kNC; ++c) {
            if (c < n_e) {
                const int slot = beg + k0 + c;
                if constexpr (GU) {
                    const float g0v = warp_sum(acc[0][c]), u0v = warp_sum(acc[1][c]);
                    const float g1v = warp_sum(acc[2][c]), u1v = warp_sum(acc[3][c]);
                    if (lane == 0) {
                        const int f0 = row0 >> 1;
                        const float isq0 = 1.0f / f16_to_f32(ld16_u(body + (f0 + 0) * 2));
                        const float isq1 = 1.0f / f16_to_f32(ld16_u(body + (f0 + 1) * 2));
                        out[(size_t)slot * kInkInter + f0 + 0] = situ_f32(g0v, u0v) * isq0;
                        out[(size_t)slot * kInkInter + f0 + 1] = situ_f32(g1v, u1v) * isq1;
                    }
                } else {
                    const int pair = tb.pairs[slot];
                    const float rw = topk_w[pair];
                    const float v0 = warp_sum(acc[0][c]) * rw, v1 = warp_sum(acc[1][c]) * rw;
                    const float v2 = warp_sum(acc[2][c]) * rw, v3 = warp_sum(acc[3][c]) * rw;
                    if (lane == 0) {
                        float* dst = out + (size_t)pair * kInkHidden + row0;
                        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_sk; (void)topk_w; (void)out;
#endif
}

// ============================================================================
// 4. Pascal sm_61 4-Row x 8-Token SMEM-Tiled DP4A Prefill Kernel for ALL GGUF Experts!
//    Reuses ink_iq_wfrag<WT> -> covers Q8_0(8), IQ4_NL(20), Q2_0(42), IQ3_S(21), IQ3_XXS(18),
//    IQ2_XXS(16), IQ2_XS(17), IQ2_S(22), IQ1_S(19), Q4_K(12), Q5_K(13), Q6_K(14), IQ4_XS(23), Q4_0(2), Q5_0(6)!
//    8x weight reuse + 4x cooperative SMEM activation reuse + zero inner shuffles + zero-I2F magic bias!
// ============================================================================
template <bool GU, int WT>
__global__ void __launch_bounds__(128) k_ink_moe_gguf_pascal_dp4a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ aq,       // GU: xq_g32 [M][72]; DN: hq_g32 [P][36]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out) {                // GU: h_f32 [P][1152]; DN: y_pair [P][2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if ((GU ? ex.gu_code : ex.dn_code) != FMT_GGUF_RAW) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if ((GU ? hdr->gu_type : hdr->dn_type) != (uint32_t)WT) return;

    constexpr int K  = GU ? kInkHidden : kInkInter;
    constexpr int NB = K >> 5;   // 72 (GU) or 36 (DN)
    constexpr int kR = 4;        // GU: 2 features x {gate, up} = 4 rows; DN: 4 output rows
    constexpr int kNC = 8;
    constexpr int kBS = 8;       // 8 blocks = 256 elems per SMEM tile (sub=0..7, tig=0..3)
    constexpr bool DUAL     = (WT == 14 || WT == 17 || WT == 22);
    constexpr bool DELTA    = (WT == 19);
    constexpr bool MIN_TERM = (WT == 12 || WT == 13);
    constexpr bool USES_XS  = (DELTA || MIN_TERM);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub  = lane >> 2;  // 0..7 block within 8-block tile
    const int tig  = lane & 3;   // 0..3 (low 4 elems 4*tig..+3, high 4 elems 16+4*tig..+3)

    const int block_rows = (blockIdx.x * 4 + warp) * (GU ? 2 : 4);
    if constexpr (GU) { if (block_rows >= kInkInter) return; }
    else              { if (block_rows >= kInkHidden) return; }

    const size_t rb = ink_gguf_row_bytes((uint32_t)WT, K);
    const uint8_t* wr[kR];
    if constexpr (GU) {
        const uint8_t* base = body + sizeof(InkGgufExpertHeader);
        wr[0] = base + (size_t)(block_rows + 0) * rb;
        wr[1] = base + (size_t)(kInkInter + block_rows + 0) * rb;
        wr[2] = base + (size_t)(block_rows + 1) * rb;
        wr[3] = base + (size_t)(kInkInter + block_rows + 1) * rb;
    } else {
        const uint8_t* base = body + ex.dn_off;
        wr[0] = base + (size_t)(block_rows + 0) * rb;
        wr[1] = base + (size_t)(block_rows + 1) * rb;
        wr[2] = base + (size_t)(block_rows + 2) * rb;
        wr[3] = base + (size_t)(block_rows + 3) * rb;
    }

    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    // SMEM: s_xq[8][8][8] = 2,048 B + s_xd[8][8] = 256 B + s_xs = 256 B + s_src = 32 B = 2.6 KB!
    __shared__ int      s_src[kNC];
    __shared__ uint32_t s_xq[kBS][kNC][8];
    __shared__ float    s_xd[kBS][kNC];
    __shared__ float    s_xs[USES_XS ? kBS : 1][kNC];

    for (int k0 = 0; k0 < cnt; k0 += kNC) {
        const int n_e = min(kNC, cnt - k0);
        if (tid < n_e) {
            const int slot = beg + k0 + tid;
            s_src[tid] = GU ? tb.tok_idx[slot] : slot;
        }
        __syncthreads();

        float acc[kR][kNC];
#pragma unroll
        for (int r = 0; r < kR; ++r)
#pragma unroll
            for (int c = 0; c < kNC; ++c) acc[r][c] = 0.0f;

        for (int b0 = 0; b0 < NB; b0 += kBS) {
            const int nb_t = min(kBS, NB - b0);
            const int total_b = n_e * nb_t;
            for (int idx = tid; idx < total_b; idx += 128) {
                const int c  = idx / nb_t;
                const int bb = idx - c * nb_t;
                const InkQ8_1_G32* xb = aq + (size_t)s_src[c] * NB + (b0 + bb);
                const uint2* qs2 = reinterpret_cast<const uint2*>(xb->qs);
                uint2* ds2 = reinterpret_cast<uint2*>(&s_xq[bb][c][0]);
                ds2[0] = qs2[0]; ds2[1] = qs2[1]; ds2[2] = qs2[2]; ds2[3] = qs2[3];
                s_xd[bb][c] = xb->d;
                if constexpr (USES_XS) s_xs[bb][c] = xb->s;
            }
            __syncthreads();

            if (sub < nb_t) {
                const int b = b0 + sub;
                uint32_t xl[kNC], xh[kNC];
                float xd[kNC], xs[kNC];
#pragma unroll
                for (int c = 0; c < kNC; ++c) {
                    if (c < n_e) {
                        xl[c] = s_xq[sub][c][tig];
                        xh[c] = s_xq[sub][c][4 + tig];
                        xd[c] = s_xd[sub][c];
                        if constexpr (USES_XS) xs[c] = s_xs[sub][c];
                        else xs[c] = 0.0f;
                    } else {
                        xl[c] = 0u; xh[c] = 0u; xd[c] = 0.0f; xs[c] = 0.0f;
                    }
                }
#pragma unroll
                for (int r = 0; r < kR; ++r) {
                    uint32_t wlo, whi;
                    float dlo, dhi, del;
                    ink_iq_wfrag<WT>(wr[r], b, tig, wlo, whi, dlo, dhi, del);
#pragma unroll
                    for (int c = 0; c < kNC; ++c) {
                        if (c < n_e) {
                            if constexpr (DUAL) {
                                const int32_t d0 = __dp4a((int)wlo, (int)xl[c], 0);
                                const int32_t d1 = __dp4a((int)whi, (int)xh[c], 0);
                                acc[r][c] = fmaf(dlo * xd[c], ink_i2f_magic(d0),
                                            fmaf(dhi * xd[c], ink_i2f_magic(d1), acc[r][c]));
                            } else {
                                const int32_t dot = __dp4a((int)whi, (int)xh[c], __dp4a((int)wlo, (int)xl[c], 0));
                                acc[r][c] = fmaf(dlo * xd[c], ink_i2f_magic(dot), acc[r][c]);
                                if constexpr (DELTA) {
                                    if (tig == 0) acc[r][c] = fmaf(dlo * del, xs[c], acc[r][c]);
                                } else if constexpr (MIN_TERM) {
                                    if (tig == 0) acc[r][c] = fmaf(del, xs[c], acc[r][c]);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int c = 0; c < kNC; ++c) {
            if (c < n_e) {
                const int slot = beg + k0 + c;
                if constexpr (GU) {
                    const float g0v = warp_sum(acc[0][c]) * hdr->gate_scale;
                    const float u0v = warp_sum(acc[1][c]) * hdr->up_scale;
                    const float g1v = warp_sum(acc[2][c]) * hdr->gate_scale;
                    const float u1v = warp_sum(acc[3][c]) * hdr->up_scale;
                    if (lane == 0) {
                        out[(size_t)slot * kInkInter + block_rows + 0] = situ_f32(g0v, u0v);
                        out[(size_t)slot * kInkInter + block_rows + 1] = situ_f32(g1v, u1v);
                    }
                } else {
                    const int pair = tb.pairs[slot];
                    const float s = hdr->dn_scale * topk_w[pair];
                    const float v0 = warp_sum(acc[0][c]) * s, v1 = warp_sum(acc[1][c]) * s;
                    const float v2 = warp_sum(acc[2][c]) * s, v3 = warp_sum(acc[3][c]) * s;
                    if (lane == 0) {
                        float* dst = out + (size_t)pair * kInkHidden + block_rows;
                        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)aq; (void)topk_w; (void)out;
#endif
}

// ============================================================================
// 5. Pascal sm_61 / sm_60 Shared-Activation Direct S_K Unembed GEMV (q8_sm60 style!)
//    Caches X in SMEM once per CTA (shared across 4 warps = 4 output rows), cutting L2/DRAM
//    activation traffic 4x on SQ-15 / SQ-10 S6_K unembed decode & verify (M = 1..16)!
// ============================================================================
template <int FMT, int MT>
__global__ void __launch_bounds__(128) k_ink_gemv_sk_pascal_smem(
    const uint8_t* __restrict__ raw,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, int ldy) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 4 + warp;

    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    const int nsb = K >> 8;

    // 1 superblock (256 floats) x MT tokens in SMEM: 1 KB (MT=1), 4 KB (MT=4), 8 KB (MT=8), 16 KB (MT=16)!
    __shared__ alignas(16) float s_x[MT][256];
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int i0 = lane * 8;
    const int g_sub = i0 >> 6;
    for (int s = 0; s < nsb; ++s) {
        for (int m = 0; m < M; ++m) {
            const float4* src = reinterpret_cast<const float4*>(X + (size_t)m * K + s * 256);
            float4* dst = reinterpret_cast<float4*>(s_x[m]);
            if (tid < 64) dst[tid] = src[tid];
        }
        __syncthreads();

        if (row < N) {
            const uint8_t* blk = raw + ((size_t)row * nsb + s) * SB;
            const float D = f16_to_f32(ld16_u(blk));
            const uint8_t* pl = blk + 6;
            const float eff = D * ((float)blk[2 + g_sub] * (1.0f / 255.0f));
            float w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int idx = i0 + j;
                float v;
                if constexpr (FMT == FMT_S5_K) {
                    const uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
                    const uint32_t hi = (pl[128 + (idx >> 3)] >> (idx & 7)) & 1u;
                    v = ((float)(lo | (hi << 4)) - HALF) * eff;
                } else if constexpr (FMT == FMT_S6_K) {
                    const uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
                    const uint32_t hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
                    v = ((float)(lo | (hi << 4)) - HALF) * eff;
                } else {
                    v = (float)((int8_t)pl[idx]) * eff;
                }
                w[j] = v;
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float4 xa = *reinterpret_cast<const float4*>(&s_x[m][i0]);
                    const float4 xb = *reinterpret_cast<const float4*>(&s_x[m][i0 + 4]);
                    float t = w[0] * xa.x;
                    t = fmaf(w[1], xa.y, t); t = fmaf(w[2], xa.z, t); t = fmaf(w[3], xa.w, t);
                    t = fmaf(w[4], xb.x, t); t = fmaf(w[5], xb.y, t); t = fmaf(w[6], xb.z, t); t = fmaf(w[7], xb.w, t);
                    acc[m] += t;
                }
            }
        }
        if (s + 1 < nsb) __syncthreads();
    }
    if (row >= N) return;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) Y[(size_t)m * ldy + row] = v;
        }
    }
}

// ---- Host Launchers for Pascal sm_61 Prefill MoE ----
inline bool ink_is_pascal_sm61() {
    static strata::core::PerDeviceFlag flag;
    const int dev = ink_cap_device();
    return flag.get(dev, [dev] {
        cudaDeviceProp p{};
        return cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major == 6 && p.minor == 1;
    });
}

inline void launch_ink_moe_sk_pascal_mask(
    bool is_gu, dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* act_sk, const float* topk_w, float* out) {
    ink_diag_pascal_dp4a_hits().fetch_add(1, std::memory_order_relaxed);
    auto disp = [&](auto gu_tag) {
        constexpr bool G = decltype(gu_tag)::value;
        const uint32_t m = mask ? mask : ((1u << FMT_S1_5) | (1u << FMT_S2_K) | (1u << FMT_S3_K) |
                                          (1u << FMT_S4_K) | (1u << FMT_S5_K) | (1u << FMT_S6_K) | (1u << FMT_S8_K));
        if (m & (1u << FMT_S1_5)) k_ink_moe_sk_pascal_dp4a<G, FMT_S1_5><<<grid, 128, 0, st>>>(sec4_base, experts, tb, act_sk, topk_w, out);
        if (m & (1u << FMT_S2_K)) k_ink_moe_sk_pascal_dp4a<G, FMT_S2_K><<<grid, 128, 0, st>>>(sec4_base, experts, tb, act_sk, topk_w, out);
        if (m & (1u << FMT_S3_K)) k_ink_moe_sk_pascal_dp4a<G, FMT_S3_K><<<grid, 128, 0, st>>>(sec4_base, experts, tb, act_sk, topk_w, out);
        if (m & (1u << FMT_S4_K)) k_ink_moe_sk_pascal_dp4a<G, FMT_S4_K><<<grid, 128, 0, st>>>(sec4_base, experts, tb, act_sk, topk_w, out);
        if (m & (1u << FMT_S5_K)) k_ink_moe_sk_pascal_dp4a<G, FMT_S5_K><<<grid, 128, 0, st>>>(sec4_base, experts, tb, act_sk, topk_w, out);
        if (m & (1u << FMT_S6_K)) k_ink_moe_sk_pascal_dp4a<G, FMT_S6_K><<<grid, 128, 0, st>>>(sec4_base, experts, tb, act_sk, topk_w, out);
        if (m & (1u << FMT_S8_K)) k_ink_moe_sk_pascal_dp4a<G, FMT_S8_K><<<grid, 128, 0, st>>>(sec4_base, experts, tb, act_sk, topk_w, out);
    };
    if (is_gu) disp(std::true_type{});
    else       disp(std::false_type{});
}

template <bool GU>
inline bool launch_ink_moe_gguf_pascal_dp4a(
    uint32_t gt, int max_act, cudaStream_t st,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G32* aq, const float* topk_w, float* out) {
    const dim3 g(GU ? (kInkInter / 8) : (kInkHidden / 16), max_act);
    switch (gt) {
        case 2:  k_ink_moe_gguf_pascal_dp4a<GU, 2><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 6:  k_ink_moe_gguf_pascal_dp4a<GU, 6><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 8:  k_ink_moe_gguf_pascal_dp4a<GU, 8><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 12: k_ink_moe_gguf_pascal_dp4a<GU, 12><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 13: k_ink_moe_gguf_pascal_dp4a<GU, 13><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 14: k_ink_moe_gguf_pascal_dp4a<GU, 14><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 16: k_ink_moe_gguf_pascal_dp4a<GU, 16><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 17: k_ink_moe_gguf_pascal_dp4a<GU, 17><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 18: k_ink_moe_gguf_pascal_dp4a<GU, 18><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 19: k_ink_moe_gguf_pascal_dp4a<GU, 19><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 20: k_ink_moe_gguf_pascal_dp4a<GU, 20><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 21: k_ink_moe_gguf_pascal_dp4a<GU, 21><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 22: k_ink_moe_gguf_pascal_dp4a<GU, 22><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 23: k_ink_moe_gguf_pascal_dp4a<GU, 23><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 42: k_ink_moe_gguf_pascal_dp4a<GU, 42><<<g, 128, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        default: return false;
    }
    ink_diag_pascal_dp4a_hits().fetch_add(1, std::memory_order_relaxed);
    return true;
}

#endif  // __CUDACC__
