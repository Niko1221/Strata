// Bit-exact XMAD v6 (sm_60):
// - Q6_K: branchless funnel-shift load32 + unsigned [0..63] weights with -32*ss16 (saves 64 ALU ops / 64w!)
// - Q5_K / Q4_K: 16B vectorized LDG.128 loads
// - IQ4_XS: 8B vectorized LDG.64 loads + PRMT LUT
// - IQ4_NL (20) & Q8_0 (8) for n_in % 32 == 0 (covers 48x ffn_down_shexp 640->2560 & MTP Q8_0!)
// - K-tiling <= 20 KB smem (>= 3 blocks/SM), 0 smem bank conflicts, TPR=32 for small n_out <= 1024!
#pragma once
#include <cuda_fp16.h>
#include "kq_sm60_common.cuh"

namespace kqdsm60 {

using kqsm60::THREADS;
using kqsm60::Fmt;
using kqsm60::b32_swz_u4;
using kqsm60::b32_dp4a_swz_u4;
using kqsm60::dp4a_s8;
using kqsm60::q8_1_interleave_iq4;
using kqsm60::is_sm61_device;
using kqsm60::kq_kquant_dp4a_on;
using kqsm60::sm_device_info;
using kqsm60::prmt;
using kqsm60::xmad2;
using kqsm60::xmad4;
using kqsm60::s8_even_to_s16x2;
using kqsm60::s8_odd_to_s16x2;
using kqsm60::load32_a16;
using kqsm60::load32_q6;
using kqsm60::load_blk18_qs;
using kqsm60::byte_of;
using kqsm60::scale_min;
using kqsm60::iq4nl_raw;
using kqsm60::iq4nl_unpack;

constexpr int MAX_COLS = 8;
constexpr int U16_BYTES = 144;   // 64 int16 (128 B) + 16 B pad -> 36 banks -> 0 bank conflicts on int4 LDS!
constexpr int B32_BYTES = 64;    // 32 int16 (64 B), zero-padding XOR-swizzled -> 0 bank conflicts on uint4 LDS!

__device__ __forceinline__ void load32_a8(const uint8_t* p, uint32_t (&w)[8]) {
    const uint2* q = reinterpret_cast<const uint2*>(p);
    const uint2 a = __ldg(q), b = __ldg(q + 1), c = __ldg(q + 2), d = __ldg(q + 3);
    w[0] = a.x; w[1] = a.y; w[2] = b.x; w[3] = b.y;
    w[4] = c.x; w[5] = c.y; w[6] = d.x; w[7] = d.y;
}

inline int tile_blks_for(int n_in, int ncols, int tpr) {
    const int nblks = n_in / 256;
    const int step_b = tpr / 4;   // 2 (TPR=8), 4 (TPR=16), 8 (TPR=32)
    // Per 256-blk per col: 4*144 B (s16) + 8*4 B (sd) + 16*2 B (ss16) = 640 B
    const int max_b = 20480 / (640 * ncols);
    if (nblks <= max_b) return nblks;
    // Align tile_blks to a multiple of step_b so tile_u = tile_blks * 4 is a multiple of tpr ->
    // every lane visits identical block indices in identical order for all ncols (0 bits diff vs T=1!).
    int tb = (max_b / step_b) * step_b;
    if (tb < step_b) tb = step_b;
    return tb;
}

inline std::size_t smem_bytes_tiled(int ncols, int tile_blks) {
    const int tile_u = tile_blks * 4;
    const int tile_b32 = tile_blks * 8;
    const int tile_b16 = tile_blks * 16;
    return std::size_t(ncols) * std::size_t(tile_u) * U16_BYTES +
           std::size_t(ncols) * std::size_t(tile_b32) * sizeof(float) +
           std::size_t(ncols) * std::size_t(tile_b16) * sizeof(int16_t);
}

template<int FMT, int NCOLS, int TPR>
__launch_bounds__(THREADS, 3)
__global__ void kernel_xmad_v6(const uint8_t* __restrict__ wq, const Q81Block* __restrict__ x, float* __restrict__ y,
                               int n_in, int n_out, int tile_blks) {
    extern __shared__ int4 kq_v6_smem[];
    uint8_t* sx_base = reinterpret_cast<uint8_t*>(kq_v6_smem);
    const int nblks = n_in / 256;
    const int nb32 = n_in / 32;
    const int tile_u = tile_blks * 4;
    const int tile_b32 = tile_blks * 8;
    const int tile_b16 = tile_blks * 16;
    const std::size_t act_bytes = std::size_t(NCOLS) * std::size_t(tile_u) * U16_BYTES;
    float* sd = reinterpret_cast<float*>(sx_base + act_bytes);
    int16_t* ss16 = reinterpret_cast<int16_t*>(sd + std::size_t(NCOLS) * tile_b32);

    constexpr int RPB = THREADS / TPR;
    constexpr int BYTES = Fmt<FMT>::BYTES;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const std::size_t row_bytes = std::size_t(nblks) * BYTES;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b32) {
        for (int idx = int(threadIdx.x); idx < NCOLS * cur_b32; idx += THREADS) {
            const int j = idx / cur_b32, lb32 = idx % cur_b32;
            const Q81Block* xb = x + std::size_t(j) * nb32 + (b0 * 8 + lb32);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* dst4 = reinterpret_cast<uint4*>(sx_base + std::size_t(j * tile_u + (lb32 >> 1)) * U16_BYTES + (lb32 & 1) * 64);
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i];
                const uint32_t v1 = src[2 * i + 1];
                const uint32_t e0 = s8_even_to_s16x2(v0), o0 = s8_odd_to_s16x2(v0);
                const uint32_t e1 = s8_even_to_s16x2(v1), o1 = s8_odd_to_s16x2(v1);
                dst4[i] = make_uint4(e0, o0, e1, o1);
                if constexpr (FMT == 14 || FMT == 12 || FMT == 13) {
                    const int s8 = xmad2(0x00010001u, e0, xmad2(0x00010001u, o0,
                                   xmad2(0x00010001u, e1, xmad2(0x00010001u, o1, 0))));
                    if (i < 2) s0 += s8; else s1 += s8;
                }
            }
            sd[j * tile_b32 + lb32] = __low2float(xb->ds);
            if constexpr (FMT == 14) {
                ss16[j * tile_b16 + 2 * lb32] = int16_t(s0);
                ss16[j * tile_b16 + 2 * lb32 + 1] = int16_t(s1);
            } else if constexpr (FMT == 12 || FMT == 13) {
                ss16[j * tile_b16 + lb32] = int16_t(s0 + s1);
            }
        }
        __syncthreads();
    };

    const bool single_tile = (nblks <= tile_blks);
    if (single_tile) stage_tile(0, nb32);

    for (int gidx = int(blockIdx.x); gidx < groups; gidx += int(gridDim.x)) {
        const int row = gidx * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nblks; b0 += tile_blks) {
            const int cur_b = (b0 + tile_blks < nblks) ? tile_blks : (nblks - b0);
            const int cur_u = cur_b * 4;
            if (!single_tile) stage_tile(b0, cur_b * 8);

            if (row < n_out) {
                const uint8_t* wr = wq + std::size_t(row) * row_bytes + std::size_t(b0) * BYTES;
                for (int lu = lane; lu < cur_u; lu += TPR) {
                    const int lb = lu >> 2, q = lu & 3;
                    const uint8_t* blk = wr + std::size_t(lb) * BYTES;
                    if constexpr (FMT == 14) {
                        const int h = q >> 1, p = q & 1;
                        uint32_t ql[8], qh[8];
                        load32_q6(blk + 64 * h + 32 * p, ql);
                        load32_q6(blk + 128 + 32 * h, qh);
                        const int lb32a = 8 * lb + 4 * h + p, lb32b = lb32a + 2;
                        const float d = __half2float(*reinterpret_cast<const __half*>(blk + 208));
                        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h + 2 * p);
                        const float dsa0 = d * float(__ldg(sc)), dsa1 = d * float(__ldg(sc + 1));
                        const float dsb0 = d * float(__ldg(sc + 4)), dsb1 = d * float(__ldg(sc + 5));
                        const int sh_a = 2 * p, sh_b = 2 * p + 4;
                        int s0[NCOLS], s1[NCOLS];
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) { s0[j] = 0; s1[j] = 0; }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t l0 = ql[2 * i], h0 = qh[2 * i];
                            const uint32_t l1 = ql[2 * i + 1], h1 = qh[2 * i + 1];
                            const uint32_t w0 = (l0 & 0x000F000Fu) | (((h0 >> sh_a) & 0x00030003u) << 4);
                            const uint32_t w1 = ((l0 >> 8) & 0x000F000Fu) | (((h0 >> (sh_a + 8)) & 0x00030003u) << 4);
                            const uint32_t w2 = (l1 & 0x000F000Fu) | (((h1 >> sh_a) & 0x00030003u) << 4);
                            const uint32_t w3 = ((l1 >> 8) & 0x000F000Fu) | (((h1 >> (sh_a + 8)) & 0x00030003u) << 4);
                            const int off = (lb32a >> 1) * U16_BYTES + (lb32a & 1) * 64 + i * 16;
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + std::size_t(j * tile_u) * U16_BYTES + off);
                                if (i < 2) s0[j] = xmad4(w0, w1, w2, w3, xv, s0[j]);
                                else       s1[j] = xmad4(w0, w1, w2, w3, xv, s1[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const int16_t* sj = ss16 + j * tile_b16 + 2 * lb32a;
                            const float va = fmaf(dsa0, float(s0[j] - 32 * int(sj[0])), dsa1 * float(s1[j] - 32 * int(sj[1])));
                            acc[j] = fmaf(sd[j * tile_b32 + lb32a], va, acc[j]);
                            s0[j] = 0; s1[j] = 0;
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t l0 = ql[2 * i], h0 = qh[2 * i];
                            const uint32_t l1 = ql[2 * i + 1], h1 = qh[2 * i + 1];
                            const uint32_t w0 = ((l0 >> 4) & 0x000F000Fu) | (((h0 >> sh_b) & 0x00030003u) << 4);
                            const uint32_t w1 = ((l0 >> 12) & 0x000F000Fu) | (((h0 >> (sh_b + 8)) & 0x00030003u) << 4);
                            const uint32_t w2 = ((l1 >> 4) & 0x000F000Fu) | (((h1 >> sh_b) & 0x00030003u) << 4);
                            const uint32_t w3 = ((l1 >> 12) & 0x000F000Fu) | (((h1 >> (sh_b + 8)) & 0x00030003u) << 4);
                            const int off = (lb32b >> 1) * U16_BYTES + (lb32b & 1) * 64 + i * 16;
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + std::size_t(j * tile_u) * U16_BYTES + off);
                                if (i < 2) s0[j] = xmad4(w0, w1, w2, w3, xv, s0[j]);
                                else       s1[j] = xmad4(w0, w1, w2, w3, xv, s1[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const int16_t* sj = ss16 + j * tile_b16 + 2 * lb32b;
                            const float vb = fmaf(dsb0, float(s0[j] - 32 * int(sj[0])), dsb1 * float(s1[j] - 32 * int(sj[1])));
                            acc[j] = fmaf(sd[j * tile_b32 + lb32b], vb, acc[j]);
                        }
                    } else if constexpr (FMT == 13 || FMT == 12) {
                        const int4 hd = __ldg(reinterpret_cast<const int4*>(blk));
                        uint32_t qs[8];
                        load32_a16(blk + (FMT == 13 ? 48 : 16) + 32 * q, qs);
                        uint32_t qh[8];
                        if constexpr (FMT == 13) load32_a16(blk + 16, qh);
                        const int lb32a = 8 * lb + 2 * q, lb32b = lb32a + 1;
                        const int sh_a = 2 * q, sh_b = 2 * q + 1;
                        const uint32_t sc3[3] = {uint32_t(hd.y), uint32_t(hd.z), uint32_t(hd.w)};
                        int sca, ma, scb, mb;
                        scale_min(sc3, 2 * q, sca, ma);
                        scale_min(sc3, 2 * q + 1, scb, mb);
                        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hd.x));
                        const float da = dm.x * float(sca), mma = dm.y * float(ma);
                        const float db = dm.x * float(scb), mmb = dm.y * float(mb);

                        int sa[NCOLS];
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) sa[j] = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t w0, w1, w2, w3;
                            if constexpr (FMT == 13) {
                                w0 = (qs[2 * i] & 0x000F000Fu) | (((qh[2 * i] >> sh_a) & 0x00010001u) << 4);
                                w1 = ((qs[2 * i] >> 8) & 0x000F000Fu) | (((qh[2 * i] >> (sh_a + 8)) & 0x00010001u) << 4);
                                w2 = (qs[2 * i + 1] & 0x000F000Fu) | (((qh[2 * i + 1] >> sh_a) & 0x00010001u) << 4);
                                w3 = ((qs[2 * i + 1] >> 8) & 0x000F000Fu) | (((qh[2 * i + 1] >> (sh_a + 8)) & 0x00010001u) << 4);
                            } else {
                                w0 = qs[2 * i] & 0x000F000Fu;
                                w1 = (qs[2 * i] >> 8) & 0x000F000Fu;
                                w2 = qs[2 * i + 1] & 0x000F000Fu;
                                w3 = (qs[2 * i + 1] >> 8) & 0x000F000Fu;
                            }
                            const int off = (lb32a >> 1) * U16_BYTES + i * 16;
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + std::size_t(j * tile_u) * U16_BYTES + off);
                                sa[j] = xmad4(w0, w1, w2, w3, xv, sa[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const float va = fmaf(da, float(sa[j]), -mma * float(ss16[j * tile_b16 + lb32a]));
                            acc[j] = fmaf(sd[j * tile_b32 + lb32a], va, acc[j]);
                            sa[j] = 0;
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t w0, w1, w2, w3;
                            if constexpr (FMT == 13) {
                                w0 = ((qs[2 * i] >> 4) & 0x000F000Fu) | (((qh[2 * i] >> sh_b) & 0x00010001u) << 4);
                                w1 = ((qs[2 * i] >> 12) & 0x000F000Fu) | (((qh[2 * i] >> (sh_b + 8)) & 0x00010001u) << 4);
                                w2 = ((qs[2 * i + 1] >> 4) & 0x000F000Fu) | (((qh[2 * i + 1] >> sh_b) & 0x00010001u) << 4);
                                w3 = ((qs[2 * i + 1] >> 12) & 0x000F000Fu) | (((qh[2 * i + 1] >> (sh_b + 8)) & 0x00010001u) << 4);
                            } else {
                                w0 = (qs[2 * i] >> 4) & 0x000F000Fu;
                                w1 = (qs[2 * i] >> 12) & 0x000F000Fu;
                                w2 = (qs[2 * i + 1] >> 4) & 0x000F000Fu;
                                w3 = (qs[2 * i + 1] >> 12) & 0x000F000Fu;
                            }
                            const int off = (lb32a >> 1) * U16_BYTES + 64 + i * 16;
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + std::size_t(j * tile_u) * U16_BYTES + off);
                                sa[j] = xmad4(w0, w1, w2, w3, xv, sa[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const float vb = fmaf(db, float(sa[j]), -mmb * float(ss16[j * tile_b16 + lb32b]));
                            acc[j] = fmaf(sd[j * tile_b32 + lb32b], vb, acc[j]);
                        }
                    } else {   // IQ4_XS
                        const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(blk));
                        uint32_t qs[8];
                        load32_a8(blk + 8 + 32 * q, qs);
                        const int lb32a = 8 * lb + 2 * q, lb32b = lb32a + 1;
                        const float d = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
                        const uint32_t sh = hdr.x >> 16;
                        const int s_a = 2 * q, s_b = 2 * q + 1;
                        const int lsa = int(((hdr.y >> (8 * (s_a >> 1) + 4 * (s_a & 1))) & 0xFu) | (((sh >> (2 * s_a)) & 3u) << 4)) - 32;
                        const int lsb = int(((hdr.y >> (8 * (s_b >> 1) + 4 * (s_b & 1))) & 0xFu) | (((sh >> (2 * s_b)) & 3u) << 4)) - 32;

                        int sa[NCOLS];
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) sa[j] = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t a0, a1, b0, b1;
                            iq4nl_unpack(qs[i], a0, a1, b0, b1);
                            const int off0 = (lb32a >> 1) * U16_BYTES + i * 8;
                            const int off1 = off0 + 32;
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint8_t* col_p = sx_base + std::size_t(j * tile_u) * U16_BYTES;
                                const uint2 x0 = *reinterpret_cast<const uint2*>(col_p + off0);
                                const uint2 x1 = *reinterpret_cast<const uint2*>(col_p + off1);
                                sa[j] = xmad2(a0, x0.x, sa[j]);
                                sa[j] = xmad2(a1, x0.y, sa[j]);
                                sa[j] = xmad2(b0, x1.x, sa[j]);
                                sa[j] = xmad2(b1, x1.y, sa[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            acc[j] = fmaf(d * float(lsa) * sd[j * tile_b32 + lb32a], float(sa[j]), acc[j]);
                            sa[j] = 0;
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t a0, a1, b0, b1;
                            iq4nl_unpack(qs[i + 4], a0, a1, b0, b1);
                            const int off0 = (lb32a >> 1) * U16_BYTES + 64 + i * 8;
                            const int off1 = off0 + 32;
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint8_t* col_p = sx_base + std::size_t(j * tile_u) * U16_BYTES;
                                const uint2 x0 = *reinterpret_cast<const uint2*>(col_p + off0);
                                const uint2 x1 = *reinterpret_cast<const uint2*>(col_p + off1);
                                sa[j] = xmad2(a0, x0.x, sa[j]);
                                sa[j] = xmad2(a1, x0.y, sa[j]);
                                sa[j] = xmad2(b0, x1.x, sa[j]);
                                sa[j] = xmad2(b1, x1.y, sa[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            acc[j] = fmaf(d * float(lsb) * sd[j * tile_b32 + lb32b], float(sa[j]), acc[j]);
                        }
                    }
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

// K-tiled 32-element block kernel for Q4_0 (type 2, 18 B/blk), IQ4_NL (type 20, 18 B/blk), and Q8_0 (type 8, 34 B/blk)
// when n_in % 32 == 0! Covers all Q8_0 dense projections, Q4_0 --mtp-q4 projections + draft head, and IQ4_NL tensors.
inline int tile_b32_for(int nb32, int ncols, int tpr, bool need_sum = false) {
    // Per 32-blk per col: 64 B (XOR-swizzled s16x2) + 4 B (float sd) [+ 4 B float ss for Q4_0]
    const int per_b = (need_sum ? 72 : 68) * ncols;
    const int max_b = 21760 / per_b;
    if (nb32 <= max_b) return nb32;
    int tb = (max_b / tpr) * tpr;
    if (tb < tpr) tb = tpr;
    return tb;
}

inline std::size_t smem_bytes_b32(int ncols, int tile_b32, bool need_sum = false) {
    return std::size_t(ncols) * std::size_t(tile_b32) * (B32_BYTES + (need_sum ? 2u : 1u) * sizeof(float));
}

template<int FMT, int NCOLS, int TPR>
__launch_bounds__(THREADS, 3)
__global__ void kernel_blk32_xmad(const uint8_t* __restrict__ wq, const Q81Block* __restrict__ x, float* __restrict__ y,
                                  int n_in, int n_out, int tile_b32) {
    extern __shared__ int4 kq_b32_smem[];
    uint4* sx_u4 = reinterpret_cast<uint4*>(kq_b32_smem);
    const int nb32 = n_in / 32;
    const std::size_t col_u4 = std::size_t(tile_b32) * 4u;
    float* sd = reinterpret_cast<float*>(sx_u4 + std::size_t(NCOLS) * col_u4);
    float* ss = sd + std::size_t(NCOLS) * std::size_t(tile_b32);   // used only when FMT == 2 (Q4_0)

    constexpr int RPB = THREADS / TPR;
    constexpr int BYTES = (FMT == 20 || FMT == 2) ? 18 : 34;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const std::size_t row_bytes = std::size_t(nb32) * BYTES;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b32) {
        for (int idx = int(threadIdx.x); idx < NCOLS * cur_b32; idx += THREADS) {
            const int j = idx / cur_b32, lb = idx % cur_b32;
            const Q81Block* xb = x + std::size_t(j) * nb32 + (b0 + lb);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + std::size_t(j) * col_u4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                col_dst[b32_swz_u4(lb, i)] = make_uint4(s8_even_to_s16x2(v0), s8_odd_to_s16x2(v0),
                                                        s8_even_to_s16x2(v1), s8_odd_to_s16x2(v1));
            }
            if constexpr (FMT == 2) {
                const float2 ds = __half22float2(xb->ds);
                sd[j * tile_b32 + lb] = ds.x;
                ss[j * tile_b32 + lb] = ds.y;
            } else {
                sd[j * tile_b32 + lb] = __low2float(xb->ds);
            }
        }
        __syncthreads();
    };

    const bool single_tile = (nb32 <= tile_b32);
    if (single_tile) stage_tile(0, nb32);

    for (int gidx = int(blockIdx.x); gidx < groups; gidx += int(gridDim.x)) {
        const int row = gidx * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nb32; b0 += tile_b32) {
            const int cur_b = (b0 + tile_b32 < nb32) ? tile_b32 : (nb32 - b0);
            if (!single_tile) stage_tile(b0, cur_b);

            if (row < n_out) {
                const uint8_t* wr = wq + std::size_t(row) * row_bytes + std::size_t(b0) * BYTES;
                for (int lb = lane; lb < cur_b; lb += TPR) {
                    const uint8_t* blk = wr + std::size_t(lb) * BYTES;
                    int s[NCOLS];
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) s[j] = 0;
                    float d;
                    if constexpr (FMT == 2) {   // Q4_0: d(2B) + qs[16B] (2-byte aligned); nibbles [0..15] - 8
                        d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                        uint32_t q4v[4];
                        load_blk18_qs(blk, q4v);
                        uint32_t al[4], ah[4], bl[4], bh[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t q4 = q4v[i];
                            al[i] = q4 & 0x000F000Fu;
                            ah[i] = (q4 >> 8) & 0x000F000Fu;
                            bl[i] = (q4 >> 4) & 0x000F000Fu;
                            bh[i] = (q4 >> 12) & 0x000F000Fu;
                        }
                        const int u0 = b32_swz_u4(lb, 0), u1 = b32_swz_u4(lb, 1);
                        const int u2 = b32_swz_u4(lb, 2), u3 = b32_swz_u4(lb, 3);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
                            s[j] = xmad4(al[0], ah[0], al[1], ah[1], col_p[u0], s[j]);
                            s[j] = xmad4(al[2], ah[2], al[3], ah[3], col_p[u1], s[j]);
                            s[j] = xmad4(bl[0], bh[0], bl[1], bh[1], col_p[u2], s[j]);
                            s[j] = xmad4(bl[2], bh[2], bl[3], bh[3], col_p[u3], s[j]);
                        }
                    } else if constexpr (FMT == 20) {   // IQ4_NL: d(2B) + qs[16B] (2-byte aligned)
                        d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                        // Unpack low (0..15) in i=0..3 into chunks 0,1 and high (16..31) into chunks 2,3
                        uint32_t q4v[4];
                        load_blk18_qs(blk, q4v);
                        uint32_t al[4], ah[4], bl[4], bh[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            iq4nl_unpack(q4v[i], al[i], ah[i], bl[i], bh[i]);
                        }
                        const int u0 = b32_swz_u4(lb, 0), u1 = b32_swz_u4(lb, 1);
                        const int u2 = b32_swz_u4(lb, 2), u3 = b32_swz_u4(lb, 3);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
                            s[j] = xmad4(al[0], ah[0], al[1], ah[1], col_p[u0], s[j]);
                            s[j] = xmad4(al[2], ah[2], al[3], ah[3], col_p[u1], s[j]);
                            s[j] = xmad4(bl[0], bh[0], bl[1], bh[1], col_p[u2], s[j]);
                            s[j] = xmad4(bl[2], bh[2], bl[3], bh[3], col_p[u3], s[j]);
                        }
                    } else {   // Q8_0: d(2B) + qs[32B] (2-byte aligned, 9 uint32 loads cover d + all 32 bytes!)
                        const uintptr_t pa = reinterpret_cast<uintptr_t>(blk);
                        const uint32_t* pq = reinterpret_cast<const uint32_t*>(pa & ~uintptr_t(3));
                        const bool hi_d = (pa & 2u) != 0;
                        uint32_t prev = __ldg(pq);
                        d = __half2float(__ushort_as_half(uint16_t(hi_d ? (prev >> 16) : (prev & 0xFFFFu))));
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t n0 = __ldg(pq + 2 * i + 1);
                            const uint32_t v0 = hi_d ? n0 : __funnelshift_r(prev, n0, 16);
                            const uint32_t n1 = (i < 3 || hi_d)
                                                    ? __ldg(pq + 2 * i + 2)
                                                    : uint32_t(__ldg(reinterpret_cast<const uint16_t*>(blk + 32)));
                            const uint32_t v1 = hi_d ? n1 : __funnelshift_r(n0, n1, 16);
                            prev = n1;
                            const uint32_t w0 = s8_even_to_s16x2(v0), w1 = s8_odd_to_s16x2(v0);
                            const uint32_t w2 = s8_even_to_s16x2(v1), w3 = s8_odd_to_s16x2(v1);
                            const int ui = b32_swz_u4(lb, i);
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 xv = sx_u4[std::size_t(j) * col_u4 + ui];
                                s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        if constexpr (FMT == 2) {
                            acc[j] = fmaf(d, fmaf(sd[j * tile_b32 + lb], float(s[j]), -8.0f * ss[j * tile_b32 + lb]), acc[j]);
                        } else {
                            acc[j] = fmaf(d * sd[j * tile_b32 + lb], float(s[j]), acc[j]);
                        }
                    }
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

// ---- sm_61 native DP4A dense kernels: IQ4_XS (23), Q4_0 (2), IQ4_NL (20), Q8_0 (8) ----
// Packed int8x4 smem (32 B/32-blk) restores single_tile=true at ncols=8, n_in=2048 on GP102 (96 KB smem/SM).
inline int grid_cap_for_device() {
    const auto info = sm_device_info();
    if (info.sm61 && info.sm_count > 0) return info.sm_count * 12;   // 4 full waves @ 3 CTAs/SM (336 on 28-SM 1080 Ti)
    return 448;                                                      // 56 SMs x 8 (P100 sm_60 default)
}

inline int tile_blks_iqxs_dp4a(int n_in, int ncols, int tpr) {
    const int nblks = n_in / 256;
    const int step_b = tpr / 4;
    // Per 256-blk per col: 8*32 B (interleaved int8x4) + 8*4 B (float sd) = 288 B.
    // On sm_61 (96 KB smem/SM), 30720 B/CTA keeps >= 3 CTAs/SM.
    const int max_b = 30720 / (288 * ncols);
    if (nblks <= max_b) return nblks;
    int tb = (max_b / step_b) * step_b;
    if (tb < step_b) tb = step_b;
    return tb;
}

inline std::size_t smem_bytes_iqxs_dp4a(int ncols, int tile_blks) {
    return std::size_t(ncols) * std::size_t(tile_blks) * 288u;
}

template<int NCOLS, int TPR>
__launch_bounds__(THREADS, 3)
__global__ void kernel_iqxs_dp4a(const uint8_t* __restrict__ wq, const Q81Block* __restrict__ x, float* __restrict__ y,
                                 int n_in, int n_out, int tile_blks) {
    extern __shared__ uint4 kq_iqxs_dp4a_smem[];
    uint4* sx_u4 = kq_iqxs_dp4a_smem;
    const int nblks = n_in / 256;
    const int nb32 = n_in / 32;
    const int tile_b32 = tile_blks * 8;
    const std::size_t col_u4 = std::size_t(tile_b32) * 2u;
    float* sd = reinterpret_cast<float*>(sx_u4 + std::size_t(NCOLS) * col_u4);

    constexpr int RPB = THREADS / TPR;
    constexpr int BYTES = Fmt<23>::BYTES;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const std::size_t row_bytes = std::size_t(nblks) * BYTES;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b32) {
        for (int idx = int(threadIdx.x); idx < NCOLS * cur_b32; idx += THREADS) {
            const int j = idx / cur_b32, lb32 = idx % cur_b32;
            const Q81Block* xb = x + std::size_t(j) * nb32 + (b0 * 8 + lb32);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + std::size_t(j) * col_u4;
            uint4 q0, q1;
            q8_1_interleave_iq4(src, q0, q1);
            col_dst[b32_dp4a_swz_u4(lb32, 0)] = q0;
            col_dst[b32_dp4a_swz_u4(lb32, 1)] = q1;
            sd[j * tile_b32 + lb32] = __low2float(xb->ds);
        }
        __syncthreads();
    };

    const bool single_tile = (nblks <= tile_blks);
    if (single_tile) stage_tile(0, nb32);

    for (int gidx = int(blockIdx.x); gidx < groups; gidx += int(gridDim.x)) {
        const int row = gidx * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nblks; b0 += tile_blks) {
            const int cur_b = (b0 + tile_blks < nblks) ? tile_blks : (nblks - b0);
            const int cur_u = cur_b * 4;
            if (!single_tile) stage_tile(b0, cur_b * 8);

            if (row < n_out) {
                const uint8_t* wr = wq + std::size_t(row) * row_bytes + std::size_t(b0) * BYTES;
                for (int lu = lane; lu < cur_u; lu += TPR) {
                    const int lb = lu >> 2, q = lu & 3;
                    const uint8_t* blk = wr + std::size_t(lb) * BYTES;
                    const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(blk));
                    uint32_t qs[8];
                    load32_a8(blk + 8 + 32 * q, qs);
                    const int lb32a = 8 * lb + 2 * q, lb32b = lb32a + 1;
                    const float d = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
                    const uint32_t sh = hdr.x >> 16;
                    const int s_a = 2 * q, s_b = 2 * q + 1;
                    const int lsa = int(((hdr.y >> (8 * (s_a >> 1) + 4 * (s_a & 1))) & 0xFu) | (((sh >> (2 * s_a)) & 3u) << 4)) - 32;
                    const int lsb = int(((hdr.y >> (8 * (s_b >> 1) + 4 * (s_b & 1))) & 0xFu) | (((sh >> (2 * s_b)) & 3u) << 4)) - 32;
                    const float dsca = d * float(lsa), dscb = d * float(lsb);

                    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                    iq4nl_raw(qs[0], w0, w1); iq4nl_raw(qs[1], w2, w3);
                    iq4nl_raw(qs[2], w4, w5); iq4nl_raw(qs[3], w6, w7);
                    const int ua0 = b32_dp4a_swz_u4(lb32a, 0), ua1 = b32_dp4a_swz_u4(lb32a, 1);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
                        const uint4 x0 = col_p[ua0], x1 = col_p[ua1];
                        int sv = 0;
                        sv = dp4a_s8(w0, x0.x, sv); sv = dp4a_s8(w1, x0.y, sv);
                        sv = dp4a_s8(w2, x0.z, sv); sv = dp4a_s8(w3, x0.w, sv);
                        sv = dp4a_s8(w4, x1.x, sv); sv = dp4a_s8(w5, x1.y, sv);
                        sv = dp4a_s8(w6, x1.z, sv); sv = dp4a_s8(w7, x1.w, sv);
                        acc[j] = fmaf(dsca * sd[j * tile_b32 + lb32a], float(sv), acc[j]);
                    }

                    iq4nl_raw(qs[4], w0, w1); iq4nl_raw(qs[5], w2, w3);
                    iq4nl_raw(qs[6], w4, w5); iq4nl_raw(qs[7], w6, w7);
                    const int ub0 = b32_dp4a_swz_u4(lb32b, 0), ub1 = b32_dp4a_swz_u4(lb32b, 1);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
                        const uint4 x0 = col_p[ub0], x1 = col_p[ub1];
                        int sv = 0;
                        sv = dp4a_s8(w0, x0.x, sv); sv = dp4a_s8(w1, x0.y, sv);
                        sv = dp4a_s8(w2, x0.z, sv); sv = dp4a_s8(w3, x0.w, sv);
                        sv = dp4a_s8(w4, x1.x, sv); sv = dp4a_s8(w5, x1.y, sv);
                        sv = dp4a_s8(w6, x1.z, sv); sv = dp4a_s8(w7, x1.w, sv);
                        acc[j] = fmaf(dscb * sd[j * tile_b32 + lb32b], float(sv), acc[j]);
                    }
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

inline int tile_b32_dp4a_for(int nb32, int ncols, int tpr, bool need_sum = false) {
    // Per 32-blk per col: 32 B (XOR-swizzled int8x4) + 4 B (float sd) [+ 4 B float ss for Q4_0]
    const int per_b = (need_sum ? 40 : 36) * ncols;
    const int max_b = 30720 / per_b;
    if (nb32 <= max_b) return nb32;
    int tb = (max_b / tpr) * tpr;
    if (tb < tpr) tb = tpr;
    return tb;
}

inline std::size_t smem_bytes_b32_dp4a(int ncols, int tile_b32, bool need_sum = false) {
    return std::size_t(ncols) * std::size_t(tile_b32) * (32u + (need_sum ? 2u : 1u) * sizeof(float));
}

template<int FMT, int NCOLS, int TPR>
__launch_bounds__(THREADS, 3)
__global__ void kernel_blk32_dp4a(const uint8_t* __restrict__ wq, const Q81Block* __restrict__ x, float* __restrict__ y,
                                  int n_in, int n_out, int tile_b32) {
    extern __shared__ uint4 kq_b32_dp4a_smem[];
    uint4* sx_u4 = kq_b32_dp4a_smem;
    const int nb32 = n_in / 32;
    const std::size_t col_u4 = std::size_t(tile_b32) * 2u;
    float* sd = reinterpret_cast<float*>(sx_u4 + std::size_t(NCOLS) * col_u4);
    float* ss = sd + std::size_t(NCOLS) * std::size_t(tile_b32);   // used only when FMT == 2 (Q4_0)

    constexpr int RPB = THREADS / TPR;
    constexpr int BYTES = (FMT == 20 || FMT == 2) ? 18 : 34;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const std::size_t row_bytes = std::size_t(nb32) * BYTES;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b32) {
        for (int idx = int(threadIdx.x); idx < NCOLS * cur_b32; idx += THREADS) {
            const int j = idx / cur_b32, lb = idx % cur_b32;
            const Q81Block* xb = x + std::size_t(j) * nb32 + (b0 + lb);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + std::size_t(j) * col_u4;
            uint4 q0, q1;
            if constexpr (FMT == 20) {
                q8_1_interleave_iq4(src, q0, q1);
            } else {
                q0 = make_uint4(src[0], src[1], src[2], src[3]);
                q1 = make_uint4(src[4], src[5], src[6], src[7]);
            }
            col_dst[b32_dp4a_swz_u4(lb, 0)] = q0;
            col_dst[b32_dp4a_swz_u4(lb, 1)] = q1;
            if constexpr (FMT == 2) {
                const float2 ds = __half22float2(xb->ds);
                sd[j * tile_b32 + lb] = ds.x;
                ss[j * tile_b32 + lb] = ds.y;
            } else {
                sd[j * tile_b32 + lb] = __low2float(xb->ds);
            }
        }
        __syncthreads();
    };

    const bool single_tile = (nb32 <= tile_b32);
    if (single_tile) stage_tile(0, nb32);

    for (int gidx = int(blockIdx.x); gidx < groups; gidx += int(gridDim.x)) {
        const int row = gidx * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nb32; b0 += tile_b32) {
            const int cur_b = (b0 + tile_b32 < nb32) ? tile_b32 : (nb32 - b0);
            if (!single_tile) stage_tile(b0, cur_b);

            if (row < n_out) {
                const uint8_t* wr = wq + std::size_t(row) * row_bytes + std::size_t(b0) * BYTES;
                for (int lb = lane; lb < cur_b; lb += TPR) {
                    const uint8_t* blk = wr + std::size_t(lb) * BYTES;
                    const int u0 = b32_dp4a_swz_u4(lb, 0), u1 = b32_dp4a_swz_u4(lb, 1);
                    float d;
                    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                    if constexpr (FMT == 2) {   // Q4_0: unsigned nibbles [0..15] fit in signed int8; -8*ds.y
                        d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                        uint32_t q4v[4];
                        load_blk18_qs(blk, q4v);
                        w0 = q4v[0] & 0x0F0F0F0Fu; w4 = (q4v[0] >> 4) & 0x0F0F0F0Fu;
                        w1 = q4v[1] & 0x0F0F0F0Fu; w5 = (q4v[1] >> 4) & 0x0F0F0F0Fu;
                        w2 = q4v[2] & 0x0F0F0F0Fu; w6 = (q4v[2] >> 4) & 0x0F0F0F0Fu;
                        w3 = q4v[3] & 0x0F0F0F0Fu; w7 = (q4v[3] >> 4) & 0x0F0F0F0Fu;
                    } else if constexpr (FMT == 20) {   // IQ4_NL: iq4nl_raw matches stage-interleaved x0, x1
                        d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                        uint32_t q4v[4];
                        load_blk18_qs(blk, q4v);
                        iq4nl_raw(q4v[0], w0, w1); iq4nl_raw(q4v[1], w2, w3);
                        iq4nl_raw(q4v[2], w4, w5); iq4nl_raw(q4v[3], w6, w7);
                    } else {   // Q8_0: 9 uint32 loads -> 8 packed int8x4 words, 0 prmts!
                        const uintptr_t pa = reinterpret_cast<uintptr_t>(blk);
                        const uint32_t* pq = reinterpret_cast<const uint32_t*>(pa & ~uintptr_t(3));
                        const bool hi_d = (pa & 2u) != 0;
                        uint32_t prev = __ldg(pq);
                        d = __half2float(__ushort_as_half(uint16_t(hi_d ? (prev >> 16) : (prev & 0xFFFFu))));
                        uint32_t v[8];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t n0 = __ldg(pq + 2 * i + 1);
                            v[2 * i] = hi_d ? n0 : __funnelshift_r(prev, n0, 16);
                            const uint32_t n1 = (i < 3 || hi_d)
                                                    ? __ldg(pq + 2 * i + 2)
                                                    : uint32_t(__ldg(reinterpret_cast<const uint16_t*>(blk + 32)));
                            v[2 * i + 1] = hi_d ? n1 : __funnelshift_r(n0, n1, 16);
                            prev = n1;
                        }
                        w0 = v[0]; w1 = v[1]; w2 = v[2]; w3 = v[3];
                        w4 = v[4]; w5 = v[5]; w6 = v[6]; w7 = v[7];
                    }
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
                        const uint4 x0 = col_p[u0], x1 = col_p[u1];
                        int sv = 0;
                        sv = dp4a_s8(w0, x0.x, sv); sv = dp4a_s8(w1, x0.y, sv);
                        sv = dp4a_s8(w2, x0.z, sv); sv = dp4a_s8(w3, x0.w, sv);
                        sv = dp4a_s8(w4, x1.x, sv); sv = dp4a_s8(w5, x1.y, sv);
                        sv = dp4a_s8(w6, x1.z, sv); sv = dp4a_s8(w7, x1.w, sv);
                        if constexpr (FMT == 2) {
                            acc[j] = fmaf(d, fmaf(sd[j * tile_b32 + lb], float(sv), -8.0f * ss[j * tile_b32 + lb]), acc[j]);
                        } else {
                            acc[j] = fmaf(d * sd[j * tile_b32 + lb], float(sv), acc[j]);
                        }
                    }
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

// ---- sm_61 native DP4A dense kernels for Q5_K (13) and Q6_K (14), opt-in via STRATA_KQ_KQUANT_DP4A=1 ----
// Per 256-blk per col: 8*32 B (XOR-swizzled int8x4) + 8*4 B (float sd) + 32 B (float ss[8] for Q5_K or int16_t ss16[16] for Q6_K) = 320 B.
// On sm_61 (96 KB smem/SM), 30,720 B/CTA keeps >= 3 CTAs/SM and single_tile=true at ncols=8, n_in=2048 (20.0 KB).
inline int tile_blks_kq_dp4a(int n_in, int ncols, int tpr) {
    const int nblks = n_in / 256;
    const int step_b = tpr / 4;
    const int max_b = 30720 / (320 * ncols);
    if (nblks <= max_b) return nblks;
    int tb = (max_b / step_b) * step_b;
    if (tb < step_b) tb = step_b;
    return tb;
}

inline std::size_t smem_bytes_kq_dp4a(int ncols, int tile_blks) {
    return std::size_t(ncols) * std::size_t(tile_blks) * 320u;
}

template<int FMT, int NCOLS, int TPR>
__launch_bounds__(THREADS, NCOLS >= 6 ? 2 : 3)
__global__ void kernel_kquant_dp4a(const uint8_t* __restrict__ wq, const Q81Block* __restrict__ x, float* __restrict__ y,
                                   int n_in, int n_out, int tile_blks) {
    static_assert(FMT == 13 || FMT == 14, "kernel_kquant_dp4a supports Q5_K (13) and Q6_K (14)");
    extern __shared__ uint4 kq_kq_dp4a_smem[];
    uint4* sx_u4 = kq_kq_dp4a_smem;
    const int nblks = n_in / 256;
    const int nb32 = n_in / 32;
    const int tile_b32 = tile_blks * 8;
    const int tile_b16 = tile_blks * 16;
    const std::size_t col_u4 = std::size_t(tile_b32) * 2u;
    float* sd = reinterpret_cast<float*>(sx_u4 + std::size_t(NCOLS) * col_u4);
    float* ss_f32 = sd + std::size_t(NCOLS) * std::size_t(tile_b32);       // Q5_K: block_q8_1::ds.y (d_x * sum(q8))
    int16_t* ss16 = reinterpret_cast<int16_t*>(ss_f32);                    // Q6_K: two int16_t 16-elem q8 sums per 32-blk

    constexpr int RPB = THREADS / TPR;
    constexpr int BYTES = Fmt<FMT>::BYTES;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const std::size_t row_bytes = std::size_t(nblks) * BYTES;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b32) {
        for (int idx = int(threadIdx.x); idx < NCOLS * cur_b32; idx += THREADS) {
            const int j = idx / cur_b32, lb32 = idx % cur_b32;
            const Q81Block* xb = x + std::size_t(j) * nb32 + (b0 * 8 + lb32);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + std::size_t(j) * col_u4;
            const uint4 q0 = make_uint4(src[0], src[1], src[2], src[3]);
            const uint4 q1 = make_uint4(src[4], src[5], src[6], src[7]);
            col_dst[b32_dp4a_swz_u4(lb32, 0)] = q0;
            col_dst[b32_dp4a_swz_u4(lb32, 1)] = q1;
            if constexpr (FMT == 13) {
                const float2 ds = __half22float2(xb->ds);
                sd[j * tile_b32 + lb32] = ds.x;
                ss_f32[j * tile_b32 + lb32] = ds.y;
            } else {
                sd[j * tile_b32 + lb32] = __low2float(xb->ds);
                int s0 = 0, s1 = 0;
                s0 = dp4a_s8(0x01010101u, q0.x, s0); s0 = dp4a_s8(0x01010101u, q0.y, s0);
                s0 = dp4a_s8(0x01010101u, q0.z, s0); s0 = dp4a_s8(0x01010101u, q0.w, s0);
                s1 = dp4a_s8(0x01010101u, q1.x, s1); s1 = dp4a_s8(0x01010101u, q1.y, s1);
                s1 = dp4a_s8(0x01010101u, q1.z, s1); s1 = dp4a_s8(0x01010101u, q1.w, s1);
                ss16[j * tile_b16 + 2 * lb32]     = int16_t(s0);
                ss16[j * tile_b16 + 2 * lb32 + 1] = int16_t(s1);
            }
        }
        __syncthreads();
    };

    const bool single_tile = (nblks <= tile_blks);
    if (single_tile) stage_tile(0, nb32);

    for (int gidx = int(blockIdx.x); gidx < groups; gidx += int(gridDim.x)) {
        const int row = gidx * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nblks; b0 += tile_blks) {
            const int cur_b = (b0 + tile_blks < nblks) ? tile_blks : (nblks - b0);
            const int cur_u = cur_b * 4;
            if (!single_tile) stage_tile(b0, cur_b * 8);

            if (row < n_out) {
                const uint8_t* wr = wq + std::size_t(row) * row_bytes + std::size_t(b0) * BYTES;
                for (int lu = lane; lu < cur_u; lu += TPR) {
                    const int lb = lu >> 2, q = lu & 3;
                    const uint8_t* blk = wr + std::size_t(lb) * BYTES;
                    if constexpr (FMT == 13) {
                        // Q5_K: 176 B/blk (176 % 16 == 0 -> blk, qh@+16, qs@+48+32*q are all 16B-aligned).
                        const int4 hd = __ldg(reinterpret_cast<const int4*>(blk));
                        uint32_t qs[8], qh[8];
                        load32_a16(blk + 48 + 32 * q, qs);
                        load32_a16(blk + 16, qh);
                        const int lb32a = 8 * lb + 2 * q, lb32b = lb32a + 1;
                        const int sh_a = 2 * q, sh_b = 2 * q + 1;
                        const uint32_t sc3[3] = {uint32_t(hd.y), uint32_t(hd.z), uint32_t(hd.w)};
                        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hd.x));
                        int sca, ma;
                        scale_min(sc3, 2 * q, sca, ma);
                        const float da = dm.x * float(sca), mma = dm.y * float(ma);

                        // Unpack low nibbles + 5th bit [0..31] once before NCOLS loop; load x0/x1 sequentially to save 4 regs.
                        {
                            uint32_t w[8];
#pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                w[k] = (qs[k] & 0x0F0F0F0Fu) | (((qh[k] >> sh_a) & 0x01010101u) << 4);
                            }
                            const int ua0 = b32_dp4a_swz_u4(lb32a, 0), ua1 = b32_dp4a_swz_u4(lb32a, 1);
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
                                int sv = 0;
                                {
                                    const uint4 x0 = col_p[ua0];
                                    sv = dp4a_s8(w[0], x0.x, sv); sv = dp4a_s8(w[1], x0.y, sv);
                                    sv = dp4a_s8(w[2], x0.z, sv); sv = dp4a_s8(w[3], x0.w, sv);
                                }
                                {
                                    const uint4 x1 = col_p[ua1];
                                    sv = dp4a_s8(w[4], x1.x, sv); sv = dp4a_s8(w[5], x1.y, sv);
                                    sv = dp4a_s8(w[6], x1.z, sv); sv = dp4a_s8(w[7], x1.w, sv);
                                }
                                acc[j] = fmaf(da * sd[j * tile_b32 + lb32a], float(sv), fmaf(-mma, ss_f32[j * tile_b32 + lb32a], acc[j]));
                            }
                        }

                        // Unpack high nibbles + 5th bit [0..31] in-place into qs[] (frees qh[] & w[] before NCOLS loop).
                        int scb, mb;
                        scale_min(sc3, 2 * q + 1, scb, mb);
                        const float db = dm.x * float(scb), mmb = dm.y * float(mb);
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            qs[k] = ((qs[k] >> 4) & 0x0F0F0F0Fu) | (((qh[k] >> sh_b) & 0x01010101u) << 4);
                        }
                        const int ub0 = b32_dp4a_swz_u4(lb32b, 0), ub1 = b32_dp4a_swz_u4(lb32b, 1);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
                            int sv = 0;
                            {
                                const uint4 x0 = col_p[ub0];
                                sv = dp4a_s8(qs[0], x0.x, sv); sv = dp4a_s8(qs[1], x0.y, sv);
                                sv = dp4a_s8(qs[2], x0.z, sv); sv = dp4a_s8(qs[3], x0.w, sv);
                            }
                            {
                                const uint4 x1 = col_p[ub1];
                                sv = dp4a_s8(qs[4], x1.x, sv); sv = dp4a_s8(qs[5], x1.y, sv);
                                sv = dp4a_s8(qs[6], x1.z, sv); sv = dp4a_s8(qs[7], x1.w, sv);
                            }
                            acc[j] = fmaf(db * sd[j * tile_b32 + lb32b], float(sv), fmaf(-mmb, ss_f32[j * tile_b32 + lb32b], acc[j]));
                        }
                    } else {
                        // Q6_K: 210 B/blk (210 % 4 == 2 -> ONLY 2B-aligned; load32_q6 uses aligned u32 + funnelshift_r).
                        const int h = q >> 1, p = q & 1;
                        uint32_t ql[8], qh[8];
                        load32_q6(blk + 64 * h + 32 * p, ql);
                        load32_q6(blk + 128 + 32 * h, qh);
                        const int lb32a = 8 * lb + 4 * h + p, lb32b = lb32a + 2;
                        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
                        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h + 2 * p);
                        const int sh_a = 2 * p, sh_b = 2 * p + 4;

                        // Unsigned u6 = ql | (qh << 4) in [0..63]; split each 32-blk into its two 16-elem halves (saves 8 live regs).
                        {
                            const float dsa0 = d * float(__ldg(sc));
                            const uint32_t w0 = (ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> sh_a) & 0x03030303u) << 4);
                            const uint32_t w1 = (ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> sh_a) & 0x03030303u) << 4);
                            const uint32_t w2 = (ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> sh_a) & 0x03030303u) << 4);
                            const uint32_t w3 = (ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> sh_a) & 0x03030303u) << 4);
                            const int ua0 = b32_dp4a_swz_u4(lb32a, 0);
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 x0 = sx_u4[std::size_t(j) * col_u4 + ua0];
                                int s0 = 0;
                                s0 = dp4a_s8(w0, x0.x, s0); s0 = dp4a_s8(w1, x0.y, s0);
                                s0 = dp4a_s8(w2, x0.z, s0); s0 = dp4a_s8(w3, x0.w, s0);
                                const int16_t sj0 = ss16[j * tile_b16 + 2 * lb32a];
                                acc[j] = fmaf(sd[j * tile_b32 + lb32a] * dsa0, float(s0 - 32 * int(sj0)), acc[j]);
                            }
                        }
                        {
                            const float dsa1 = d * float(__ldg(sc + 1));
                            const uint32_t w0 = (ql[4] & 0x0F0F0F0Fu) | (((qh[4] >> sh_a) & 0x03030303u) << 4);
                            const uint32_t w1 = (ql[5] & 0x0F0F0F0Fu) | (((qh[5] >> sh_a) & 0x03030303u) << 4);
                            const uint32_t w2 = (ql[6] & 0x0F0F0F0Fu) | (((qh[6] >> sh_a) & 0x03030303u) << 4);
                            const uint32_t w3 = (ql[7] & 0x0F0F0F0Fu) | (((qh[7] >> sh_a) & 0x03030303u) << 4);
                            const int ua1 = b32_dp4a_swz_u4(lb32a, 1);
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 x1 = sx_u4[std::size_t(j) * col_u4 + ua1];
                                int s1 = 0;
                                s1 = dp4a_s8(w0, x1.x, s1); s1 = dp4a_s8(w1, x1.y, s1);
                                s1 = dp4a_s8(w2, x1.z, s1); s1 = dp4a_s8(w3, x1.w, s1);
                                const int16_t sj1 = ss16[j * tile_b16 + 2 * lb32a + 1];
                                acc[j] = fmaf(sd[j * tile_b32 + lb32a] * dsa1, float(s1 - 32 * int(sj1)), acc[j]);
                            }
                        }
                        {
                            const float dsb0 = d * float(__ldg(sc + 4));
                            const uint32_t w0 = ((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> sh_b) & 0x03030303u) << 4);
                            const uint32_t w1 = ((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> sh_b) & 0x03030303u) << 4);
                            const uint32_t w2 = ((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> sh_b) & 0x03030303u) << 4);
                            const uint32_t w3 = ((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> sh_b) & 0x03030303u) << 4);
                            const int ub0 = b32_dp4a_swz_u4(lb32b, 0);
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 x0 = sx_u4[std::size_t(j) * col_u4 + ub0];
                                int s0 = 0;
                                s0 = dp4a_s8(w0, x0.x, s0); s0 = dp4a_s8(w1, x0.y, s0);
                                s0 = dp4a_s8(w2, x0.z, s0); s0 = dp4a_s8(w3, x0.w, s0);
                                const int16_t sj0 = ss16[j * tile_b16 + 2 * lb32b];
                                acc[j] = fmaf(sd[j * tile_b32 + lb32b] * dsb0, float(s0 - 32 * int(sj0)), acc[j]);
                            }
                        }
                        {
                            const float dsb1 = d * float(__ldg(sc + 5));
                            const uint32_t w0 = ((ql[4] >> 4) & 0x0F0F0F0Fu) | (((qh[4] >> sh_b) & 0x03030303u) << 4);
                            const uint32_t w1 = ((ql[5] >> 4) & 0x0F0F0F0Fu) | (((qh[5] >> sh_b) & 0x03030303u) << 4);
                            const uint32_t w2 = ((ql[6] >> 4) & 0x0F0F0F0Fu) | (((qh[6] >> sh_b) & 0x03030303u) << 4);
                            const uint32_t w3 = ((ql[7] >> 4) & 0x0F0F0F0Fu) | (((qh[7] >> sh_b) & 0x03030303u) << 4);
                            const int ub1 = b32_dp4a_swz_u4(lb32b, 1);
#pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                const uint4 x1 = sx_u4[std::size_t(j) * col_u4 + ub1];
                                int s1 = 0;
                                s1 = dp4a_s8(w0, x1.x, s1); s1 = dp4a_s8(w1, x1.y, s1);
                                s1 = dp4a_s8(w2, x1.z, s1); s1 = dp4a_s8(w3, x1.w, s1);
                                const int16_t sj1 = ss16[j * tile_b16 + 2 * lb32b + 1];
                                acc[j] = fmaf(sd[j * tile_b32 + lb32b] * dsb1, float(s1 - 32 * int(sj1)), acc[j]);
                            }
                        }
                    }
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

inline int lanes_for(int n_in, int n_out) {
    if (n_out <= 1024) return 32;
    return n_in >= 4096 ? 16 : 8;
}

template<int FMT, int NCOLS>
inline bool launch_cols(const uint8_t* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const int tpr = lanes_for(n_in, n_out);
    const int rpb = THREADS / tpr;
    const int groups = (n_out + rpb - 1) / rpb;
    const int gcap = grid_cap_for_device();
    if constexpr (FMT == 23) {
        if (is_sm61_device()) {
            const int tb = tile_blks_iqxs_dp4a(n_in, NCOLS, tpr);
            const std::size_t smem = smem_bytes_iqxs_dp4a(NCOLS, tb);
            if (smem <= 48 * 1024) {
                const int grid = (n_in / 256 <= tb) ? (groups < gcap ? groups : gcap) : groups;
                if (tpr == 32) kernel_iqxs_dp4a<NCOLS, 32><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
                else if (tpr == 16) kernel_iqxs_dp4a<NCOLS, 16><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
                else kernel_iqxs_dp4a<NCOLS, 8><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
                return true;
            }
        }
    } else if constexpr (FMT == 13 || FMT == 14) {
        const bool ptr_ok = (FMT == 13) ? ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)
                                        : ((reinterpret_cast<uintptr_t>(w) & 1u) == 0u);
        if (is_sm61_device() && kq_kquant_dp4a_on() && ptr_ok) {
            const int tb = tile_blks_kq_dp4a(n_in, NCOLS, tpr);
            const std::size_t smem = smem_bytes_kq_dp4a(NCOLS, tb);
            if (smem <= 30720u) {
                const int grid = (n_in / 256 <= tb) ? (groups < gcap ? groups : gcap) : groups;
                if (tpr == 32) kernel_kquant_dp4a<FMT, NCOLS, 32><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
                else if (tpr == 16) kernel_kquant_dp4a<FMT, NCOLS, 16><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
                else kernel_kquant_dp4a<FMT, NCOLS, 8><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
                return true;
            }
        }
    }
    const int tb = tile_blks_for(n_in, NCOLS, tpr);
    const std::size_t smem = smem_bytes_tiled(NCOLS, tb);
    if (smem > 48 * 1024) return false;
    const int grid = (n_in / 256 <= tb) ? (groups < gcap ? groups : gcap) : groups;
    if (tpr == 32) kernel_xmad_v6<FMT, NCOLS, 32><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
    else if (tpr == 16) kernel_xmad_v6<FMT, NCOLS, 16><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
    else kernel_xmad_v6<FMT, NCOLS, 8><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
    return true;
}

template<int FMT, int NCOLS>
inline bool launch_blk32_cols(const uint8_t* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const int nb32 = n_in / 32;
    const int tpr = (nb32 >= 64 || n_out <= 1024) ? 16 : 8;
    const int rpb = THREADS / tpr;
    const int groups = (n_out + rpb - 1) / rpb;
    const int gcap = grid_cap_for_device();
    if (is_sm61_device()) {
        const int tb = tile_b32_dp4a_for(nb32, NCOLS, tpr, FMT == 2);
        const std::size_t smem = smem_bytes_b32_dp4a(NCOLS, tb, FMT == 2);
        if (smem <= 48 * 1024) {
            const int grid = (nb32 <= tb) ? (groups < gcap ? groups : gcap) : groups;
            if (tpr == 16) kernel_blk32_dp4a<FMT, NCOLS, 16><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
            else kernel_blk32_dp4a<FMT, NCOLS, 8><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
            return true;
        }
    }
    const int tb = tile_b32_for(nb32, NCOLS, tpr, FMT == 2);
    const std::size_t smem = smem_bytes_b32(NCOLS, tb, FMT == 2);
    if (smem > 48 * 1024) return false;
    // Single-tile: grid-stride cap keeps activation staging amortized; multi-tile: 1 group/CTA avoids re-staging!
    const int grid = (nb32 <= tb) ? (groups < gcap ? groups : gcap) : groups;
    if (tpr == 16) kernel_blk32_xmad<FMT, NCOLS, 16><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
    else kernel_blk32_xmad<FMT, NCOLS, 8><<<grid, THREADS, smem, s>>>(w, x, y, n_in, n_out, tb);
    return true;
}

template<int FMT>
inline bool launch_fmt(const uint8_t* w, const Q81Block* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    switch (ncols) {
    case 1: return launch_cols<FMT, 1>(w, x, y, n_in, n_out, s);
    case 2: return launch_cols<FMT, 2>(w, x, y, n_in, n_out, s);
    case 3: return launch_cols<FMT, 3>(w, x, y, n_in, n_out, s);
    case 4: return launch_cols<FMT, 4>(w, x, y, n_in, n_out, s);
    case 5: return launch_cols<FMT, 5>(w, x, y, n_in, n_out, s);
    case 6: return launch_cols<FMT, 6>(w, x, y, n_in, n_out, s);
    case 7: return launch_cols<FMT, 7>(w, x, y, n_in, n_out, s);
    default: return launch_cols<FMT, 8>(w, x, y, n_in, n_out, s);
    }
}

template<int FMT>
inline bool launch_blk32_fmt(const uint8_t* w, const Q81Block* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    switch (ncols) {
    case 1: return launch_blk32_cols<FMT, 1>(w, x, y, n_in, n_out, s);
    case 2: return launch_blk32_cols<FMT, 2>(w, x, y, n_in, n_out, s);
    case 3: return launch_blk32_cols<FMT, 3>(w, x, y, n_in, n_out, s);
    case 4: return launch_blk32_cols<FMT, 4>(w, x, y, n_in, n_out, s);
    case 5: return launch_blk32_cols<FMT, 5>(w, x, y, n_in, n_out, s);
    case 6: return launch_blk32_cols<FMT, 6>(w, x, y, n_in, n_out, s);
    case 7: return launch_blk32_cols<FMT, 7>(w, x, y, n_in, n_out, s);
    default: return launch_blk32_cols<FMT, 8>(w, x, y, n_in, n_out, s);
    }
}

inline bool takes_type(int ggml_type) {
    return ggml_type == 14 || ggml_type == 13 || ggml_type == 12 || ggml_type == 23 || ggml_type == 20 || ggml_type == 8 || ggml_type == 2;
}

inline bool launch(int ggml_type, const void* w, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t s) {
    if (!takes_type(ggml_type) || ncols < 1 || ncols > MAX_COLS) return false;
    const uint8_t* wq = static_cast<const uint8_t*>(w);
    if (ggml_type == 2 || ggml_type == 20 || ggml_type == 8) {
        if (n_in % 32 != 0) return false;
        if (ggml_type == 2) return launch_blk32_fmt<2>(wq, x, y, n_in, n_out, ncols, s);
        return ggml_type == 20 ? launch_blk32_fmt<20>(wq, x, y, n_in, n_out, ncols, s)
                               : launch_blk32_fmt<8>(wq, x, y, n_in, n_out, ncols, s);
    }
    if (n_in % 256 != 0) return false;
    switch (ggml_type) {
    case 14: return launch_fmt<14>(wq, x, y, n_in, n_out, ncols, s);
    case 13: return launch_fmt<13>(wq, x, y, n_in, n_out, ncols, s);
    case 12: return launch_fmt<12>(wq, x, y, n_in, n_out, ncols, s);
    default: return launch_fmt<23>(wq, x, y, n_in, n_out, ncols, s);
    }
}

}  // namespace kqdsm60
