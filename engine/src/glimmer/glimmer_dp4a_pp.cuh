// SPDX-License-Identifier: MIT
// Cleanroom CUDA INT8 DP4A prefill GEMM for Q4_K weights x Q8_1 activations (sm_61+).
//
// Reads Q4_K weights [N, K] and Q8_1 activations [T, K/32] directly with zero dequant
// scratch buffer, producing row-major FP32 output y[T, N].
//
// Single unified BK=64 double-buffered kernel family (k_dp4a_prefill_q4k_bk64_v2):
//   - Running global pointers eliminate 64-bit address math in the main K-loop.
//   - Cross-barrier global prefetch (W, X, and Q4_K header) hides DRAM/L2 stalls.
//   - Pre-converted FP32 activation scales (s_d8), quantized subgroup sums (s_qsum),
//     and negated mins (s_ndmin) keep half-to-float conversions out of the inner DP4A loop.
//   - 2D L2 CTA swizzle (GROUP_Y = 8) keeps weight row-tiles L2-resident across T tiles.
//   - Q8_1 blocks are 36 bytes (__align__(4), qs at offset +4): all qs reads use 4-byte
//     aligned int32_t __ldg loads.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

namespace strata::glimmer::dp4a_sm61 {

namespace detail {

// Matches strata::glimmer::kernels::Q81BlockRaw (36 bytes, 4-byte aligned).
struct __align__(4) Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

__device__ __forceinline__ void swizzle_cta_2d(
    int bid, int gx, int gy, int& bx, int& by) {
    constexpr int GROUP_Y = 8;
    const int strip_blocks = gx * GROUP_Y;
    const int strip = bid / strip_blocks;
    const int y0 = strip * GROUP_Y;
    const int cur_gy = (gy - y0 < GROUP_Y) ? (gy - y0) : GROUP_Y;
    const int rem = bid - strip * strip_blocks;
    bx = rem / cur_gy;
    by = y0 + (rem - bx * cur_gy);
}

// Decode effective scales (d * sc) and negated mins (-dmin * m) for Q4_K nibble group g in 0..3.
__device__ __forceinline__ void decode_q4k_group_scales(
    const uint4& hdr, int g,
    float& dsc0, float& dsc1, float& ndmin0, float& ndmin1) {
    const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)));
    const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
    const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
    const uint32_t a0 = hdr.y >> sh;
    const uint32_t a1 = hdr.z >> sh;
    uint32_t sc0, sc1, m0, m1;
    if (g < 2) {
        sc0 = a0 & 0x3Fu;
        sc1 = (a0 >> 8) & 0x3Fu;
        m0  = a1 & 0x3Fu;
        m1  = (a1 >> 8) & 0x3Fu;
    } else {
        const uint32_t a2 = hdr.w >> sh;
        sc0 = (a2 & 0x0Fu)         | (((a0 >> 6)  & 0x03u) << 4);
        sc1 = ((a2 >> 8) & 0x0Fu)  | (((a0 >> 14) & 0x03u) << 4);
        m0  = ((a2 >> 4) & 0x0Fu)  | (((a1 >> 6)  & 0x03u) << 4);
        m1  = ((a2 >> 12) & 0x0Fu) | (((a1 >> 14) & 0x03u) << 4);
    }
    dsc0   = d * static_cast<float>(sc0);
    dsc1   = d * static_cast<float>(sc1);
    ndmin0 = ndmin * static_cast<float>(m0);
    ndmin1 = ndmin * static_cast<float>(m1);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
__device__ __forceinline__ void accum_col4_f32(
    float& a0, float& a1, float& a2, float& a3,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    const float4& dsc4, const float4& ndmin4,
    float d8, float sumx) {
    a0 = fmaf(dsc4.x * d8, static_cast<float>(d0), fmaf(ndmin4.x, sumx, a0));
    a1 = fmaf(dsc4.y * d8, static_cast<float>(d1), fmaf(ndmin4.y, sumx, a1));
    a2 = fmaf(dsc4.z * d8, static_cast<float>(d2), fmaf(ndmin4.z, sumx, a2));
    a3 = fmaf(dsc4.w * d8, static_cast<float>(d3), fmaf(ndmin4.w, sumx, a3));
}

template <int K4_UNROLL = 8>
__device__ __forceinline__ void mma_4x4_sb(
    float (&acc_sub)[4][4],
    const int32_t* __restrict__ sW_base, int w_stride,
    const int32_t* __restrict__ sX_base, int x_stride,
    const float* __restrict__ s_dsc_ptr,
    const float* __restrict__ s_ndmin_ptr,
    const float* __restrict__ s_d8_ptr,
    const int32_t* __restrict__ s_qsum0_ptr,
    const int32_t* __restrict__ s_qsum1_ptr) {
    int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
    int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
    int32_t d20 = 0, d21 = 0, d22 = 0, d23 = 0;
    int32_t d30 = 0, d31 = 0, d32 = 0, d33 = 0;

#pragma unroll K4_UNROLL
    for (int k4 = 0; k4 < 8; ++k4) {
        const int4 av = *reinterpret_cast<const int4*>(sW_base + k4 * w_stride);
        const int4 bv = *reinterpret_cast<const int4*>(sX_base + k4 * x_stride);
        d00 = __dp4a(av.x, bv.x, d00);
        d01 = __dp4a(av.x, bv.y, d01);
        d02 = __dp4a(av.x, bv.z, d02);
        d03 = __dp4a(av.x, bv.w, d03);
        d10 = __dp4a(av.y, bv.x, d10);
        d11 = __dp4a(av.y, bv.y, d11);
        d12 = __dp4a(av.y, bv.z, d12);
        d13 = __dp4a(av.y, bv.w, d13);
        d20 = __dp4a(av.z, bv.x, d20);
        d21 = __dp4a(av.z, bv.y, d21);
        d22 = __dp4a(av.z, bv.z, d22);
        d23 = __dp4a(av.z, bv.w, d23);
        d30 = __dp4a(av.w, bv.x, d30);
        d31 = __dp4a(av.w, bv.y, d31);
        d32 = __dp4a(av.w, bv.z, d32);
        d33 = __dp4a(av.w, bv.w, d33);
    }

    const float4 dsc4   = *reinterpret_cast<const float4*>(s_dsc_ptr);
    const float4 ndmin4 = *reinterpret_cast<const float4*>(s_ndmin_ptr);
    const float4 d8_4   = *reinterpret_cast<const float4*>(s_d8_ptr);
    const int4 qs0_4    = *reinterpret_cast<const int4*>(s_qsum0_ptr);
    const int4 qs1_4    = *reinterpret_cast<const int4*>(s_qsum1_ptr);

    const float sx0 = d8_4.x * static_cast<float>(qs0_4.x + qs1_4.x);
    const float sx1 = d8_4.y * static_cast<float>(qs0_4.y + qs1_4.y);
    const float sx2 = d8_4.z * static_cast<float>(qs0_4.z + qs1_4.z);
    const float sx3 = d8_4.w * static_cast<float>(qs0_4.w + qs1_4.w);

    accum_col4_f32(acc_sub[0][0], acc_sub[1][0], acc_sub[2][0], acc_sub[3][0],
                   d00, d10, d20, d30, dsc4, ndmin4, d8_4.x, sx0);
    accum_col4_f32(acc_sub[0][1], acc_sub[1][1], acc_sub[2][1], acc_sub[3][1],
                   d01, d11, d21, d31, dsc4, ndmin4, d8_4.y, sx1);
    accum_col4_f32(acc_sub[0][2], acc_sub[1][2], acc_sub[2][2], acc_sub[3][2],
                   d02, d12, d22, d32, dsc4, ndmin4, d8_4.z, sx2);
    accum_col4_f32(acc_sub[0][3], acc_sub[1][3], acc_sub[2][3], acc_sub[3][3],
                   d03, d13, d23, d33, dsc4, ndmin4, d8_4.w, sx3);
}
#endif

template <int BM, int BN, int PAD_WORDS>
struct alignas(16) Bk64Stage {
    int32_t sW[16][BM];
    int32_t sX[16][BN];
    float   s_dsc[2][BM];
    float   s_ndmin[2][BM];
    float   s_d8[2][BN];
    int32_t s_qsum[2][2][BN];
    int32_t _pad[PAD_WORDS];
};

template <int BM, int BN>
struct alignas(16) Bk64Stage<BM, BN, 0> {
    int32_t sW[16][BM];
    int32_t sX[16][BN];
    float   s_dsc[2][BM];
    float   s_ndmin[2][BM];
    float   s_d8[2][BN];
    int32_t s_qsum[2][2][BN];
};

template <int BM, int BN, int TM, int TN, int MIN_BLOCKS, bool PAD_POW2>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
#else
__global__ void __launch_bounds__((BM / TM) * (BN / TN), MIN_BLOCKS)
#endif
k_dp4a_prefill_q4k_bk64_v2(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T,
    int gx, int gy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    constexpr int TX        = BM / TM;
    constexpr int TY        = BN / TN;
    constexpr int THREADS   = TX * TY;
    constexpr int M_HALVES  = TM / 4;
    constexpr int W_LOADERS = BM * 2;
    constexpr int BM_SHIFT  = (BM == 128) ? 7 : 6;
    constexpr int BN_SHIFT  = (BN == 64) ? 6 : 5;
    constexpr int X_VEC     = 4;

    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
    static_assert(TN == 4, "TN must be 4");
    static_assert((TX == 16 && TY == 8 && THREADS == 128 && BN == 32) ||
                  (TX == 16 && TY == 16 && THREADS == 256 && BN == 64),
                  "Unsupported block geometry");
    static_assert(W_LOADERS <= THREADS, "W_LOADERS must not exceed THREADS");

    constexpr size_t RAW_STAGE_BYTES =
        (16 * BM + 16 * BN + 4 * BM + 6 * BN) * sizeof(int32_t);
    constexpr int PAD_WORDS =
        (PAD_POW2 && RAW_STAGE_BYTES < 16384u)
            ? static_cast<int>((16384u - RAW_STAGE_BYTES) / sizeof(int32_t))
            : 0;
    using StageT = Bk64Stage<BM, BN, PAD_WORDS>;
    __shared__ alignas(16) StageT st[2];

    int bx, by;
    swizzle_cta_2d(static_cast<int>(blockIdx.x), gx, gy, bx, by);
    const int m0 = bx * BM;
    const int n0 = by * BN;
    if (m0 >= N || n0 >= T) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int tx  = tid & 15;
    const int ty  = tid >> 4;

    const int n_tiles   = K >> 6;
    const size_t rbytes = static_cast<size_t>(K >> 8) * 144u;
    const size_t nb32   = static_cast<size_t>(K >> 5);

    const bool do_w    = (W_LOADERS == THREADS) ? true : (tid < W_LOADERS);
    const bool do_hdr  = (tid < BM);
    const int  w_row   = tid & (BM - 1);
    const int  w_half  = tid >> BM_SHIFT;
    const bool w_valid = do_w && ((m0 + w_row) < N);

    const uint8_t* const w_base =
        w_valid ? (weights + static_cast<size_t>(m0 + w_row) * rbytes) : nullptr;
    const uint8_t* w_ptr = w_valid ? (w_base + 16 + w_half * 16) : nullptr;
    const uint8_t* h_ptr = (do_hdr && w_valid) ? w_base : nullptr;

    const int  x_tok   = tid & (BN - 1);
    const int  x_sb    = (tid >> BN_SHIFT) & 1;
    const int  x_half  = tid >> (BN_SHIFT + 1);
    const bool x_valid = (n0 + x_tok) < T;
    const Q81Block* x_ptr = x_valid
        ? (xq + static_cast<size_t>(n0 + x_tok) * nb32 + static_cast<size_t>(x_sb))
        : nullptr;

    const int k_lo = w_half * 4;
    const int k_hi = 8 + w_half * 4;
    const int xk   = x_sb * 8 + x_half * 4;

    float acc[M_HALVES][4][4];
#pragma unroll
    for (int mh = 0; mh < M_HALVES; ++mh) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[mh][i][j] = 0.0f;
            }
        }
    }

    // Prologue: stage tile 0 (g=0) into st[0].
    uint4 hdr_reg = make_uint4(0u, 0u, 0u, 0u);
    if (do_w) {
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
        if (w_valid) {
            w0 = __ldg(reinterpret_cast<const uint4*>(w_ptr));
            if (1 < n_tiles) w_ptr += 32;
        }
        st[0].sW[k_lo + 0][w_row] = static_cast<int32_t>(w0.x & 0x0F0F0F0Fu);
        st[0].sW[k_lo + 1][w_row] = static_cast<int32_t>(w0.y & 0x0F0F0F0Fu);
        st[0].sW[k_lo + 2][w_row] = static_cast<int32_t>(w0.z & 0x0F0F0F0Fu);
        st[0].sW[k_lo + 3][w_row] = static_cast<int32_t>(w0.w & 0x0F0F0F0Fu);
        st[0].sW[k_hi + 0][w_row] = static_cast<int32_t>((w0.x >> 4) & 0x0F0F0F0Fu);
        st[0].sW[k_hi + 1][w_row] = static_cast<int32_t>((w0.y >> 4) & 0x0F0F0F0Fu);
        st[0].sW[k_hi + 2][w_row] = static_cast<int32_t>((w0.z >> 4) & 0x0F0F0F0Fu);
        st[0].sW[k_hi + 3][w_row] = static_cast<int32_t>((w0.w >> 4) & 0x0F0F0F0Fu);

        if (do_hdr) {
            if (w_valid) {
                hdr_reg = __ldg(reinterpret_cast<const uint4*>(h_ptr));
                if (4 < n_tiles) h_ptr += 144;
            }
            float dsc0, dsc1, ndmin0, ndmin1;
            decode_q4k_group_scales(hdr_reg, 0, dsc0, dsc1, ndmin0, ndmin1);
            st[0].s_dsc[0][w_row]   = dsc0;
            st[0].s_dsc[1][w_row]   = dsc1;
            st[0].s_ndmin[0][w_row] = ndmin0;
            st[0].s_ndmin[1][w_row] = ndmin1;
        }
    }

    {
        int32_t q[X_VEC] = {0, 0, 0, 0};
        uint32_t ds_raw = 0u;
        if (x_valid) {
            const int32_t* q32 = reinterpret_cast<const int32_t*>(x_ptr->qs) + x_half * 4;
#pragma unroll
            for (int v = 0; v < X_VEC; ++v) q[v] = __ldg(q32 + v);
            if (x_half == 0) ds_raw = __ldg(reinterpret_cast<const uint32_t*>(&x_ptr->ds));
            if (1 < n_tiles) x_ptr += 2;
        }
        int32_t qsum_h = 0;
#pragma unroll
        for (int v = 0; v < X_VEC; ++v) {
            st[0].sX[xk + v][x_tok] = q[v];
            qsum_h = __dp4a(0x01010101, q[v], qsum_h);
        }
        st[0].s_qsum[x_sb][x_half][x_tok] = qsum_h;
        if (x_half == 0) {
            st[0].s_d8[x_sb][x_tok] =
                __half2float(__ushort_as_half(static_cast<uint16_t>(ds_raw & 0xFFFFu)));
        }
    }

    // Issue prefetch for tile 1 before prologue barrier.
    uint4 w_reg = make_uint4(0u, 0u, 0u, 0u);
    int32_t xq_r[X_VEC] = {0, 0, 0, 0};
    uint32_t xds_r = 0u;
    if (1 < n_tiles) {
        if (w_valid) {
            w_reg = __ldg(reinterpret_cast<const uint4*>(w_ptr));
            if (2 < n_tiles) w_ptr += 32;
        }
        if (x_valid) {
            const int32_t* q32 = reinterpret_cast<const int32_t*>(x_ptr->qs) + x_half * 4;
#pragma unroll
            for (int v = 0; v < X_VEC; ++v) xq_r[v] = __ldg(q32 + v);
            if (x_half == 0) xds_r = __ldg(reinterpret_cast<const uint32_t*>(&x_ptr->ds));
            if (2 < n_tiles) x_ptr += 2;
        }
    }
    __syncthreads();

    StageT* sc_ptr = &st[0];
    StageT* sn_ptr = &st[1];

#pragma unroll 1
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        const int t1  = tile + 1;
        const int t2  = tile + 2;
        StageT& sc = (!PAD_POW2) ? *sc_ptr : st[cur];
        StageT& sn = (!PAD_POW2) ? *sn_ptr : st[nxt];
        const int n_off = ty * 4;

        // Step 1: Compute sb=0 of stage[cur].
#pragma unroll
        for (int mh = 0; mh < M_HALVES; ++mh) {
            const int m_off = mh * 64 + tx * 4;
            mma_4x4_sb<8>(acc[mh],
                          &sc.sW[0][m_off], BM,
                          &sc.sX[0][n_off], BN,
                          &sc.s_dsc[0][m_off], &sc.s_ndmin[0][m_off],
                          &sc.s_d8[0][n_off], &sc.s_qsum[0][0][n_off],
                          &sc.s_qsum[0][1][n_off]);
        }

        // Step 2: Unpack tile+1 from registers into stage[nxt].
        if (t1 < n_tiles) {
            const int t1_g = t1 & 3;
            if (do_w) {
                sn.sW[k_lo + 0][w_row] = static_cast<int32_t>(w_reg.x & 0x0F0F0F0Fu);
                sn.sW[k_lo + 1][w_row] = static_cast<int32_t>(w_reg.y & 0x0F0F0F0Fu);
                sn.sW[k_lo + 2][w_row] = static_cast<int32_t>(w_reg.z & 0x0F0F0F0Fu);
                sn.sW[k_lo + 3][w_row] = static_cast<int32_t>(w_reg.w & 0x0F0F0F0Fu);
                sn.sW[k_hi + 0][w_row] = static_cast<int32_t>((w_reg.x >> 4) & 0x0F0F0F0Fu);
                sn.sW[k_hi + 1][w_row] = static_cast<int32_t>((w_reg.y >> 4) & 0x0F0F0F0Fu);
                sn.sW[k_hi + 2][w_row] = static_cast<int32_t>((w_reg.z >> 4) & 0x0F0F0F0Fu);
                sn.sW[k_hi + 3][w_row] = static_cast<int32_t>((w_reg.w >> 4) & 0x0F0F0F0Fu);
            }
            int32_t qsum_h = 0;
#pragma unroll
            for (int v = 0; v < X_VEC; ++v) {
                sn.sX[xk + v][x_tok] = xq_r[v];
                qsum_h = __dp4a(0x01010101, xq_r[v], qsum_h);
            }
            sn.s_qsum[x_sb][x_half][x_tok] = qsum_h;
            if (x_half == 0) {
                sn.s_d8[x_sb][x_tok] =
                    __half2float(__ushort_as_half(static_cast<uint16_t>(xds_r & 0xFFFFu)));
            }
            if (do_hdr) {
                float dsc0, dsc1, ndmin0, ndmin1;
                decode_q4k_group_scales(hdr_reg, t1_g, dsc0, dsc1, ndmin0, ndmin1);
                sn.s_dsc[0][w_row]   = dsc0;
                sn.s_dsc[1][w_row]   = dsc1;
                sn.s_ndmin[0][w_row] = ndmin0;
                sn.s_ndmin[1][w_row] = ndmin1;
            }
        }

        // Step 3: Cross-barrier global prefetch for tile+2.
        if (t2 < n_tiles) {
            const int t2_g = t2 & 3;
            if (w_valid) {
                w_reg = __ldg(reinterpret_cast<const uint4*>(w_ptr));
                if (t2 + 1 < n_tiles) w_ptr += (t2_g == 3) ? 48 : 32;
                if (do_hdr && t2_g == 0) {
                    hdr_reg = __ldg(reinterpret_cast<const uint4*>(h_ptr));
                    if (t2 + 4 < n_tiles) h_ptr += 144;
                }
            }
            if (x_valid) {
                const int32_t* q32 = reinterpret_cast<const int32_t*>(x_ptr->qs) + x_half * 4;
#pragma unroll
                for (int v = 0; v < X_VEC; ++v) xq_r[v] = __ldg(q32 + v);
                if (x_half == 0) xds_r = __ldg(reinterpret_cast<const uint32_t*>(&x_ptr->ds));
                if (t2 + 1 < n_tiles) x_ptr += 2;
            }
        }

        // Step 4: Compute sb=1 of stage[cur].
#pragma unroll
        for (int mh = 0; mh < M_HALVES; ++mh) {
            const int m_off = mh * 64 + tx * 4;
            mma_4x4_sb<8>(acc[mh],
                          &sc.sW[8][m_off], BM,
                          &sc.sX[8][n_off], BN,
                          &sc.s_dsc[1][m_off], &sc.s_ndmin[1][m_off],
                          &sc.s_d8[1][n_off], &sc.s_qsum[1][0][n_off],
                          &sc.s_qsum[1][1][n_off]);
        }

        if constexpr (!PAD_POW2) {
            StageT* tmp = sc_ptr;
            sc_ptr = sn_ptr;
            sn_ptr = tmp;
        }
        if (t1 < n_tiles) __syncthreads();
    }

    // Epilogue: coalesced float4 stores to row-major y[T, N].
    const bool vec4_ok = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tok = n0 + ty * 4 + j;
        if (tok < T) {
            float* const y_tok = y + static_cast<size_t>(tok) * static_cast<size_t>(N);
#pragma unroll
            for (int mh = 0; mh < M_HALVES; ++mh) {
                const int r0 = m0 + mh * 64 + tx * 4;
                if (vec4_ok && (r0 + 3 < N)) {
                    *reinterpret_cast<float4*>(y_tok + r0) = make_float4(
                        acc[mh][0][j], acc[mh][1][j], acc[mh][2][j], acc[mh][3][j]);
                } else {
                    if (r0 + 0 < N) y_tok[r0 + 0] = acc[mh][0][j];
                    if (r0 + 1 < N) y_tok[r0 + 1] = acc[mh][1][j];
                    if (r0 + 2 < N) y_tok[r0 + 2] = acc[mh][2][j];
                    if (r0 + 3 < N) y_tok[r0 + 3] = acc[mh][3][j];
                }
            }
        }
    }
#else
    (void)weights;
    (void)xq;
    (void)y;
    (void)K;
    (void)N;
    (void)T;
    (void)gx;
    (void)gy;
#endif
}

} // namespace detail

inline bool launch_dp4a_prefill_q4k(
    const void* weights,
    const void* x_q8_1,
    float* y,
    int K, int N, int T,
    cudaStream_t stream) {
    if ((K & 255) != 0 || K <= 0 || N <= 0 || T <= 0 || !weights || !x_q8_1 || !y) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u) {
        return false;
    }

    const auto* w_ptr = static_cast<const uint8_t*>(weights);
    const auto* x_ptr = static_cast<const detail::Q81Block*>(x_q8_1);

    // Narrow matrices (T <= 32 or N <= 512): <64, 32> (128 threads, 15.5 KiB SMEM).
    if (T <= 32 || N <= 512) {
        const int64_t gx64_i = (static_cast<int64_t>(N) + 63) / 64;
        const int64_t gy32_i = (static_cast<int64_t>(T) + 31) / 32;
        const int64_t grid_i = gx64_i * gy32_i;
        if (gx64_i <= 0 || gy32_i <= 0 || grid_i <= 0 || grid_i > INT_MAX) return false;
        detail::k_dp4a_prefill_q4k_bk64_v2<64, 32, 4, 4, 4, false>
            <<<static_cast<unsigned>(grid_i), 128, 0, stream>>>(
                w_ptr, x_ptr, y, K, N, T, static_cast<int>(gx64_i), static_cast<int>(gy32_i));
        return true;
    }

    // Large prefill grids: <128, 64> (256 threads, 32 KiB SMEM, 2 blks/SM).
    const int64_t gx128_i = (static_cast<int64_t>(N) + 127) / 128;
    const int64_t gy64_i  = (static_cast<int64_t>(T) + 63) / 64;
    const int64_t grid128 = gx128_i * gy64_i;
    if (gx128_i <= 0 || gy64_i <= 0 || grid128 <= 0 || grid128 > INT_MAX) return false;
    if (T >= 64 && grid128 >= 30) {
        detail::k_dp4a_prefill_q4k_bk64_v2<128, 64, 8, 4, 2, true>
            <<<static_cast<unsigned>(grid128), 256, 0, stream>>>(
                w_ptr, x_ptr, y, K, N, T, static_cast<int>(gx128_i), static_cast<int>(gy64_i));
        return true;
    }

    // Medium grids (T in 33..63 or <30 CTAs): <64, 64> (256 threads, 21 KiB SMEM, 2 blks/SM).
    const int64_t gx64_i = (static_cast<int64_t>(N) + 63) / 64;
    const int64_t grid64 = gx64_i * gy64_i;
    if (gx64_i <= 0 || grid64 <= 0 || grid64 > INT_MAX) return false;
    detail::k_dp4a_prefill_q4k_bk64_v2<64, 64, 4, 4, 2, false>
        <<<static_cast<unsigned>(grid64), 256, 0, stream>>>(
            w_ptr, x_ptr, y, K, N, T, static_cast<int>(gx64_i), static_cast<int>(gy64_i));
    return true;
}

} // namespace strata::glimmer::dp4a_sm61
