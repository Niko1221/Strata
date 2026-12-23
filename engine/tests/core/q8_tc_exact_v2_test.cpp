// engine/tests/core/q8_tc_exact_v2_test.cpp - Exhaustive CPU contract + warp-level
// PTX mma.m16n8k16 / mma.m8n8k16 simulator verification for STRATA_Q8_TC_EXACT_V2=1|2|3.
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Zero GPU calls. Verifies:
//   1. Strict default-OFF env parsing and 6/6 non-CUDA compile-time OFF guards.
//   2. Eligibility, alignment, BM=8/BM=16 mode routing, and blocks_dense_tc isolation.
//   3. Zero-bank-conflict SMEM layout & cp.async transfer bijections for all 4 (BM, TW) kernels.
//   4. LDS.32 + __funnelshift_r exact byte equivalence (even kw) & 4B alignment (odd kw).
//   5. Paired K_CHUNK=512 stage schedule bijection across n_in = 256..8192.
//   6. Full CTA-level PTX warp simulation of all 4 instantiations (<16,2>, <8,2>, <16,1>, <8,1>)
//      achieving exact 0-ULP bitwise parity (memcmp) against stock SmallTraits<Q80Block, 8> +
//      native_mmvq_multi_kernel across T = 5..16, n_in = 256..4096, tail rows, 1/2/3-matrix
//      fusion, signed-zero (-0.0f), saturation (-128*-128), and subnormal/FTZ edge cases.
//   7. Negative controls proving detector sensitivity: m16n8k32 fails 0-ULP, wrong warp fold
//      fails 0-ULP, and naive scalar-per-warp KS=4 (reducing lanes before w-fold) fails 0-ULP.

#include "strata/kernels/q8_tc_exact_v2_contract.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::q8_tc_exact_v2;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint32_t f2u(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float u2f(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Match CUDA --use_fast_math FTZ + FMA single-precision semantics.
float ftz_f32(float x) {
    const uint32_t u = f2u(x);
    if ((u & 0x7f800000u) == 0u) return u2f(u & 0x80000000u);
    return x;
}

float fmul_ftz(float a, float b) { return ftz_f32(ftz_f32(a) * ftz_f32(b)); }
float fadd_ftz(float a, float b) { return ftz_f32(ftz_f32(a) + ftz_f32(b)); }
float fma_ftz(float a, float b, float c) { return ftz_f32(std::fmaf(ftz_f32(a), ftz_f32(b), ftz_f32(c))); }

float i2f_small_cpu(int32_t p) {
    constexpr int32_t kI2fMagic = 0x4B400000;
    return u2f(static_cast<uint32_t>(p + kI2fMagic)) - 12582912.0f;
}

uint32_t funnelshift_r_cpu(uint32_t lo, uint32_t hi, uint32_t shift) {
    const uint32_t s = shift & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

uint16_t f32_to_f16_rn(float x) {
    const uint32_t u = f2u(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127;
    const uint32_t mant = u & 0x007fffffu;
    if (exp == 128) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp < -14) {
        if (exp < -25) return static_cast<uint16_t>(sign);
        const uint32_t sig = mant | 0x00800000u;
        const uint32_t sh = static_cast<uint32_t>(-14 - exp) + 13u;
        uint32_t hm = sig >> sh;
        const uint32_t half = 1u << (sh - 1u);
        const uint32_t rem = sig & ((1u << sh) - 1u);
        if (rem > half || (rem == half && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t he = static_cast<uint32_t>(exp + 15);
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        if (++hm == 0x400u) {
            hm = 0u;
            ++he;
        }
    }
    return he >= 31u ? static_cast<uint16_t>(sign | 0x7c00u) : static_cast<uint16_t>(sign | (he << 10) | hm);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return u2f(sign);
        int32_t e = -14;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --e;
        }
        mant &= 0x03ffu;
        return u2f(sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) return u2f(sign | 0x7f800000u | (mant << 13));
    return u2f(sign | ((exp + 112u) << 23) | (mant << 13));
}

uint16_t read_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t read_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void write_u16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); }

// Exact PTX 9.5 warp-level mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 (zero C)
void ptx_mma_m16n8k16_z_warp(const std::array<uint32_t, 32>& a0,
                             const std::array<uint32_t, 32>& a1,
                             const std::array<uint32_t, 32>& b0,
                             std::array<std::array<int32_t, 4>, 32>& d) {
    int8_t A[16][16] = {};
    int8_t B[16][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        for (int i = 0; i < 4; ++i) {
            A[g][tig * 4 + i] = static_cast<int8_t>((a0[lane] >> (8 * i)) & 0xffu);
            A[g + 8][tig * 4 + i] = static_cast<int8_t>((a1[lane] >> (8 * i)) & 0xffu);
            B[tig * 4 + i][g] = static_cast<int8_t>((b0[lane] >> (8 * i)) & 0xffu);
        }
    }
    int32_t D[16][8] = {};
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < 16; ++k) acc += int32_t(A[m][k]) * int32_t(B[k][n]);
            D[m][n] = acc;
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        d[lane][0] = D[g][tig * 2];
        d[lane][1] = D[g][tig * 2 + 1];
        d[lane][2] = D[g + 8][tig * 2];
        d[lane][3] = D[g + 8][tig * 2 + 1];
    }
}

// Exact PTX 9.5 sec. 9.7.16.5.3 warp-level mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 (zero C)
void ptx_mma_m8n8k16_z_warp(const std::array<uint32_t, 32>& a0,
                            const std::array<uint32_t, 32>& b0,
                            std::array<std::array<int32_t, 2>, 32>& d) {
    int8_t A[8][16] = {};
    int8_t B[16][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        for (int i = 0; i < 4; ++i) {
            A[g][tig * 4 + i] = static_cast<int8_t>((a0[lane] >> (8 * i)) & 0xffu);
            B[tig * 4 + i][g] = static_cast<int8_t>((b0[lane] >> (8 * i)) & 0xffu);
        }
    }
    int32_t D[8][8] = {};
    for (int m = 0; m < 8; ++m) {
        for (int n = 0; n < 8; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < 16; ++k) acc += int32_t(A[m][k]) * int32_t(B[k][n]);
            D[m][n] = acc;
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        d[lane][0] = D[g][tig * 2];
        d[lane][1] = D[g][tig * 2 + 1];
    }
}

// Exact stock reference: SmallTraits<Q80Block, 8> + native_mmvq_multi_kernel (NW=4, BPI=32, XOR-butterfly)
void ref_stock_q8_0_mmvq(const uint8_t* weights, const uint8_t* xq, float* y,
                         int n_in, int n_out, int T) {
    const int nb = n_in / 32;
    const std::size_t w_rbytes = std::size_t(nb) * kBlockWBytes;
    const std::size_t x_rbytes = std::size_t(nb) * kBlockXBytes;
    for (int col = 0; col < T; ++col) {
        const uint8_t* xcol = xq + std::size_t(col) * x_rbytes;
        for (int row = 0; row < n_out; ++row) {
            const uint8_t* wrow = weights + std::size_t(row) * w_rbytes;
            float wp[4][32] = {};
            for (int w = 0; w < 4; ++w) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int bw = lane >> 2;
                    const int t = lane & 3;
                    float tmp = 0.0f;
                    for (int kbx = bw + 8 * w; kbx < nb; kbx += 32) {
                        const uint8_t* wb = wrow + std::size_t(kbx) * kBlockWBytes;
                        const uint8_t* xb = xcol + std::size_t(kbx) * kBlockXBytes;
                        const float dw = f16_to_f32(read_u16(wb));
                        const float dx = f16_to_f32(read_u16(xb));
                        int32_t sumi = 0;
                        for (int i = 0; i < 8; ++i) {
                            const int8_t wv = static_cast<int8_t>(wb[2 + 8 * t + i]);
                            const int8_t xv = static_cast<int8_t>(xb[4 + 8 * t + i]);
                            sumi += int32_t(wv) * int32_t(xv);
                        }
                        const float sc = fmul_ftz(dw, dx);
                        tmp = fma_ftz(sc, static_cast<float>(sumi), tmp);
                    }
                    wp[w][lane] = tmp;
                }
            }
            float lane_s[32];
            for (int lane = 0; lane < 32; ++lane) {
                float s = wp[0][lane];
                for (int w = 1; w < 4; ++w) s = fadd_ftz(s, wp[w][lane]);
                lane_s[lane] = s;
            }
            for (int off = 16; off > 0; off >>= 1) {
                float nxt[32];
                for (int i = 0; i < 32; ++i) nxt[i] = fadd_ftz(lane_s[i], lane_s[i ^ off]);
                for (int i = 0; i < 32; ++i) lane_s[i] = nxt[i];
            }
            y[std::size_t(col) * std::size_t(n_out) + std::size_t(row)] = lane_s[0];
        }
    }
}

// Cycle/thread-accurate CPU simulator of q8_0_tc_exact_v2_kernel<BM, TW> (multi-matrix 1/2/3)
template<int BM, int TW>
void sim_q8_tc_exact_v2_kernel(
    const uint8_t* w0, float* y0, int n0,
    const uint8_t* w1, float* y1, int n1,
    const uint8_t* w2, float* y2, int n2,
    const uint8_t* xq, int n_in, int T) {
    using L = Layout<BM, TW>;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    const int b0 = cta_count(n0, BM);
    const int b1 = b0 + cta_count(n1, BM);
    const int total_blocks = b1 + cta_count(n2, BM);
    const int chunks = n_in / kSubChunkElems;
    const std::size_t w_rbytes = std::size_t(chunks) * kSubChunkWBytes;
    const std::size_t x_rbytes = std::size_t(chunks) * kSubChunkXBytes;

    for (int bxi = 0; bxi < total_blocks; ++bxi) {
        const uint8_t* weights = w0;
        float* y = y0;
        int n_out = n0;
        int m0 = bxi * BM;
        if (bxi >= b1) {
            weights = w2;
            y = y2;
            n_out = n2;
            m0 = (bxi - b1) * BM;
        } else if (bxi >= b0) {
            weights = w1;
            y = y1;
            n_out = n1;
            m0 = (bxi - b0) * BM;
        }

        // Per-CTA SMEM
        uint8_t sw[2][kSubChunksPerStage][BM][kSmemWStride] = {};
        uint8_t sx[2][kSubChunksPerStage][L::kTileCols][kSmemXStride] = {};
        float red[8][L::kRedSlices][L::kTileCols][BM] = {};

        auto stage_w_sub = [&](int chunk, int slot, int sub) {
            for (int tid = 0; tid < L::kThreads; ++tid) {
                for (int idx = tid; idx < L::kStageWTransfers; idx += L::kThreads) {
                    const int wr = idx / kSubChunkWU4;
                    const int ws = idx - wr * kSubChunkWU4;
                    const bool wok = (m0 + wr) < n_out;
                    uint8_t* dst = &sw[slot][sub][wr][ws * 16];
                    if (wok) {
                        const uint8_t* src = weights + std::size_t(m0 + wr) * w_rbytes +
                                             std::size_t(chunk) * kSubChunkWBytes + std::size_t(ws) * 16u;
                        std::memcpy(dst, src, 16);
                    } else {
                        std::memset(dst, 0, 16);
                    }
                }
            }
        };

        auto stage_x_sub = [&](int chunk, int slot, int sub) {
            for (int tid = L::kStageXBaseTid; tid < L::kThreads; ++tid) {
                const int x_idx = tid - L::kStageXBaseTid;
                const int x_tk = x_idx / kSubChunkXU4;
                const int x_seg = x_idx - x_tk * kSubChunkXU4;
                uint8_t* dst = &sx[slot][sub][x_tk][x_seg * 16];
                if (x_tk < T) {
                    const uint8_t* src = xq + std::size_t(x_tk) * x_rbytes +
                                         std::size_t(chunk) * kSubChunkXBytes + std::size_t(x_seg) * 16u;
                    std::memcpy(dst, src, 16);
                } else {
                    std::memset(dst, 0, 16);
                }
            }
        };

        // Per-thread register state
        std::vector<std::array<std::array<float, kNR>, 4>> sum_w(L::kThreads);
        std::vector<std::array<std::array<float, kNR>, 4>> tmp_w(L::kThreads);
        for (int tid = 0; tid < L::kThreads; ++tid) {
            for (int t = 0; t < 4; ++t) {
                sum_w[tid][t].fill(0.0f);
                tmp_w[tid][t].fill(0.0f);
            }
        }

        const StageSpec st0 = stage_spec(0, 0, chunks);
        stage_w_sub(st0.chunk0, 0, 0);
        if (st0.chunk1 >= 0) stage_w_sub(st0.chunk1, 0, 1);
        stage_x_sub(st0.chunk0, 0, 0);
        if (st0.chunk1 >= 0) stage_x_sub(st0.chunk1, 0, 1);

        auto eval_sub = [&](int slot, int sub) {
            constexpr int kWarps = L::kThreads / 32;
            for (int warp = 0; warp < kWarps; ++warp) {
                const int kw = warp & 7;
                const int tw = (TW == 2) ? (warp >> 3) : 0;
                const bool odd_kw = (kw & 1) != 0;

                float sc[32][kNR] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const bool v0 = (m0 + g) < n_out;
                    const int t0 = tw * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const uint8_t* blk0 = sw[slot][sub][g] + kw * kBlockWBytes;
                    const float dw0 = v0 ? f16_to_f32(read_u16(blk0)) : 0.0f;
                    const float dx0 = (t0 < T) ? f16_to_f32(read_u16(sx[slot][sub][t0] + kw * kBlockXBytes)) : 0.0f;
                    const float dx1 = (t1 < T) ? f16_to_f32(read_u16(sx[slot][sub][t1] + kw * kBlockXBytes)) : 0.0f;
                    sc[lane][0] = fmul_ftz(dw0, dx0);
                    sc[lane][1] = fmul_ftz(dw0, dx1);
                    if constexpr (BM == 16) {
                        const bool v1 = (m0 + 8 + g) < n_out;
                        const uint8_t* blk1 = sw[slot][sub][g + 8] + kw * kBlockWBytes;
                        const float dw1 = v1 ? f16_to_f32(read_u16(blk1)) : 0.0f;
                        sc[lane][2] = fmul_ftz(dw1, dx0);
                        sc[lane][3] = fmul_ftz(dw1, dx1);
                    }
                }

                for (int half = 0; half < 2; ++half) {
                    std::array<uint32_t, 32> a0_lo{}, a0_hi{}, a1_lo{}, a1_hi{}, b0{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int tig = lane & 3;
                        const int tg = tw * 8 + g;
                        const bool v0 = (m0 + g) < n_out;
                        const uint8_t* blk0 = sw[slot][sub][g] + kw * kBlockWBytes;
                        uint32_t a0 = 0u;
                        if (v0) {
                            a0 = odd_kw
                                ? read_u32(blk0 + (half ? 18 : 2) + tig * 4)
                                : funnelshift_r_cpu(read_u32(blk0 + (half * 4 + tig) * 4),
                                                    read_u32(blk0 + (half * 4 + tig + 1) * 4), 16u);
                        }
                        a0_lo[lane] = (tig < 2) ? a0 : 0u;
                        a0_hi[lane] = (tig >= 2) ? a0 : 0u;
                        if constexpr (BM == 16) {
                            const bool v1 = (m0 + 8 + g) < n_out;
                            const uint8_t* blk1 = sw[slot][sub][g + 8] + kw * kBlockWBytes;
                            uint32_t a1 = 0u;
                            if (v1) {
                                a1 = odd_kw
                                    ? read_u32(blk1 + (half ? 18 : 2) + tig * 4)
                                    : funnelshift_r_cpu(read_u32(blk1 + (half * 4 + tig) * 4),
                                                        read_u32(blk1 + (half * 4 + tig + 1) * 4), 16u);
                            }
                            a1_lo[lane] = (tig < 2) ? a1 : 0u;
                            a1_hi[lane] = (tig >= 2) ? a1 : 0u;
                        }
                        b0[lane] = read_u32(sx[slot][sub][tg] + kw * kBlockXBytes + (half ? 20 : 4) + tig * 4);
                    }

                    if constexpr (BM == 16) {
                        std::array<std::array<int32_t, 4>, 32> d_lo{}, d_hi{};
                        ptx_mma_m16n8k16_z_warp(a0_lo, a1_lo, b0, d_lo);
                        ptx_mma_m16n8k16_z_warp(a0_hi, a1_hi, b0, d_hi);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = warp * 32 + lane;
                            for (int r = 0; r < 4; ++r) {
                                tmp_w[tid][half * 2 + 0][r] =
                                    fma_ftz(sc[lane][r], i2f_small_cpu(d_lo[lane][r]), tmp_w[tid][half * 2 + 0][r]);
                                tmp_w[tid][half * 2 + 1][r] =
                                    fma_ftz(sc[lane][r], i2f_small_cpu(d_hi[lane][r]), tmp_w[tid][half * 2 + 1][r]);
                            }
                        }
                    } else {
                        std::array<std::array<int32_t, 2>, 32> d_lo{}, d_hi{};
                        ptx_mma_m8n8k16_z_warp(a0_lo, b0, d_lo);
                        ptx_mma_m8n8k16_z_warp(a0_hi, b0, d_hi);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = warp * 32 + lane;
                            for (int r = 0; r < 2; ++r) {
                                tmp_w[tid][half * 2 + 0][r] =
                                    fma_ftz(sc[lane][r], i2f_small_cpu(d_lo[lane][r]), tmp_w[tid][half * 2 + 0][r]);
                                tmp_w[tid][half * 2 + 1][r] =
                                    fma_ftz(sc[lane][r], i2f_small_cpu(d_hi[lane][r]), tmp_w[tid][half * 2 + 1][r]);
                            }
                        }
                    }
                }
            }
        };

        int w_idx = 0, it_idx = 0, cur = 0;
        for (;;) {
            const StageSpec si = stage_spec(w_idx, it_idx, chunks);
            const StageSpec nxt = next_stage_spec(w_idx, it_idx, chunks);
            const bool has_nxt = (nxt.chunk0 >= 0);
            if (has_nxt) {
                stage_w_sub(nxt.chunk0, cur ^ 1, 0);
                stage_x_sub(nxt.chunk0, cur ^ 1, 0);
                if (nxt.chunk1 >= 0) {
                    stage_w_sub(nxt.chunk1, cur ^ 1, 1);
                    stage_x_sub(nxt.chunk1, cur ^ 1, 1);
                }
            }
            if (si.is_first) {
                for (int tid = 0; tid < L::kThreads; ++tid)
                    for (int t = 0; t < 4; ++t) tmp_w[tid][t].fill(0.0f);
            }
            eval_sub(cur, 0);
            if (si.chunk1 >= 0) eval_sub(cur, 1);
            if (si.is_last) {
                for (int tid = 0; tid < L::kThreads; ++tid) {
                    for (int t = 0; t < 4; ++t) {
                        for (int r = 0; r < kNR; ++r) {
                            if (si.w == 0) sum_w[tid][t][r] = tmp_w[tid][t][r];
                            else sum_w[tid][t][r] = fadd_ftz(sum_w[tid][t][r], tmp_w[tid][t][r]);
                        }
                    }
                }
            }
            if (!has_nxt) break;
            if (si.is_last) {
                ++w_idx;
                it_idx = 0;
            } else {
                it_idx += 2;
            }
            cur ^= 1;
        }

        if (chunks < 4) {
            for (int tid = 0; tid < L::kThreads; ++tid)
                for (int t = 0; t < 4; ++t)
                    for (int r = 0; r < kNR; ++r)
                        sum_w[tid][t][r] = fadd_ftz(sum_w[tid][t][r], 0.0f);
        }

        auto xor8 = [&](int slice, int ecol, int erow) -> float {
            const float a = fadd_ftz(fadd_ftz(red[0][slice][ecol][erow], red[4][slice][ecol][erow]),
                                     fadd_ftz(red[2][slice][ecol][erow], red[6][slice][ecol][erow]));
            const float b = fadd_ftz(fadd_ftz(red[1][slice][ecol][erow], red[5][slice][ecol][erow]),
                                     fadd_ftz(red[3][slice][ecol][erow], red[7][slice][ecol][erow]));
            return fadd_ftz(a, b);
        };

        if constexpr (L::kSinglePassEpilogue) {
            for (int tid = 0; tid < L::kThreads; ++tid) {
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int kw = warp & 7;
                const int tw = (TW == 2) ? (warp >> 3) : 0;
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int t0 = tw * 8 + 2 * tig;
                const int t1 = t0 + 1;
                for (int t = 0; t < 4; ++t) {
                    red[kw][t][t0][g] = sum_w[tid][t][0];
                    red[kw][t][t1][g] = sum_w[tid][t][1];
                    if constexpr (BM == 16) {
                        red[kw][t][t0][g + 8] = sum_w[tid][t][2];
                        red[kw][t][t1][g + 8] = sum_w[tid][t][3];
                    }
                }
            }
            constexpr int kEpi = L::kTileCols * BM;
            for (int tid = 0; tid < kEpi; ++tid) {
                const int erow = tid & (BM - 1);
                const int ecol = tid >> ((BM == 16) ? 4 : 3);
                const int row = m0 + erow;
                if (ecol < T && row < n_out) {
                    const float c0 = xor8(0, ecol, erow);
                    const float c1 = xor8(1, ecol, erow);
                    const float c2 = xor8(2, ecol, erow);
                    const float c3 = xor8(3, ecol, erow);
                    y[std::size_t(ecol) * std::size_t(n_out) + std::size_t(row)] =
                        fadd_ftz(fadd_ftz(c0, c2), fadd_ftz(c1, c3));
                }
            }
        } else {
            // 2-pass epilogue for BM=16 TW=2
            std::array<float, 256> s02{};
            for (int tid = 0; tid < L::kThreads; ++tid) {
                const int warp = tid >> 5, lane = tid & 31, kw = warp & 7, tw = warp >> 3;
                const int g = lane >> 2, tig = lane & 3, t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
                red[kw][0][t0][g] = sum_w[tid][0][0];
                red[kw][0][t1][g] = sum_w[tid][0][1];
                red[kw][0][t0][g + 8] = sum_w[tid][0][2];
                red[kw][0][t1][g + 8] = sum_w[tid][0][3];
                red[kw][1][t0][g] = sum_w[tid][2][0];
                red[kw][1][t1][g] = sum_w[tid][2][1];
                red[kw][1][t0][g + 8] = sum_w[tid][2][2];
                red[kw][1][t1][g + 8] = sum_w[tid][2][3];
            }
            for (int tid = 0; tid < 256; ++tid) {
                const int erow = tid & 15, ecol = tid >> 4;
                s02[tid] = fadd_ftz(xor8(0, ecol, erow), xor8(1, ecol, erow));
            }
            for (int tid = 0; tid < L::kThreads; ++tid) {
                const int warp = tid >> 5, lane = tid & 31, kw = warp & 7, tw = warp >> 3;
                const int g = lane >> 2, tig = lane & 3, t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
                red[kw][0][t0][g] = sum_w[tid][1][0];
                red[kw][0][t1][g] = sum_w[tid][1][1];
                red[kw][0][t0][g + 8] = sum_w[tid][1][2];
                red[kw][0][t1][g + 8] = sum_w[tid][1][3];
                red[kw][1][t0][g] = sum_w[tid][3][0];
                red[kw][1][t1][g] = sum_w[tid][3][1];
                red[kw][1][t0][g + 8] = sum_w[tid][3][2];
                red[kw][1][t1][g + 8] = sum_w[tid][3][3];
            }
            for (int tid = 0; tid < 256; ++tid) {
                const int erow = tid & 15, ecol = tid >> 4;
                const int row = m0 + erow;
                if (ecol < T && row < n_out) {
                    const float s13 = fadd_ftz(xor8(0, ecol, erow), xor8(1, ecol, erow));
                    y[std::size_t(ecol) * std::size_t(n_out) + std::size_t(row)] = fadd_ftz(s02[tid], s13);
                }
            }
        }
    }
}

std::vector<uint8_t> make_random_q8_0(std::mt19937& rng, int n_out, int n_in) {
    const int nb = n_in / 32;
    std::vector<uint8_t> buf(std::size_t(n_out) * std::size_t(nb) * kBlockWBytes);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::normal_distribution<float> dd(0.0f, 0.05f);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = buf.data() + (std::size_t(r) * nb + b) * kBlockWBytes;
            write_u16(blk, f32_to_f16_rn(dd(rng)));
            for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(qd(rng)));
        }
    }
    return buf;
}

std::vector<uint8_t> make_random_q8_1(std::mt19937& rng, int T, int n_in) {
    const int nb = n_in / 32;
    std::vector<uint8_t> buf(std::size_t(T) * std::size_t(nb) * kBlockXBytes);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::normal_distribution<float> dd(0.0f, 0.05f);
    for (int c = 0; c < T; ++c) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = buf.data() + (std::size_t(c) * nb + b) * kBlockXBytes;
            write_u16(blk, f32_to_f16_rn(dd(rng)));
            write_u16(blk + 2, 0u);  // s unused by Q8_0 dot
            for (int i = 0; i < 32; ++i) blk[4 + i] = static_cast<uint8_t>(static_cast<int8_t>(qd(rng)));
        }
    }
    return buf;
}

bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (f2u(a[i]) != f2u(b[i])) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Test 1: Strict env parser + backend guard + eligibility matrix
// ---------------------------------------------------------------------------
void test_contract_and_eligibility() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    check(!kBackendSupported, "non-CUDA backend must disable kBackendSupported");
    check(parse_mode("1") == 0, "non-CUDA parse_mode(\"1\") must be 0");
    check(parse_mode("2") == 0, "non-CUDA parse_mode(\"2\") must be 0");
    check(parse_mode("3") == 0, "non-CUDA parse_mode(\"3\") must be 0");
    check(!eligible_single(1, true, 2048, 2048, 16, 16, 0x1000, 0x2000, 0x3000),
          "non-CUDA eligible_single must be false");
    check(!blocks_dense_tc(1, true, 8, 2048, 16, 16), "non-CUDA blocks_dense_tc must be false");
#else
    check(kBackendSupported, "CUDA/host build enables contract kBackendSupported");
    check(parse_mode(nullptr) == 0, "nullptr -> 0 (default OFF)");
    check(parse_mode("") == 0, "empty -> 0");
    check(parse_mode("0") == 0, "\"0\" -> 0");
    check(parse_mode("1") == 1, "\"1\" -> 1");
    check(parse_mode("2") == 2, "\"2\" -> 2");
    check(parse_mode("3") == 3, "\"3\" -> 3");
    check(parse_mode("4") == 0, "\"4\" rejected");
    check(parse_mode("-1") == 0, "\"-1\" rejected");
    check(parse_mode("1x") == 0, "\"1x\" rejected");
    check(parse_mode("01") == 0, "\"01\" rejected");
    check(parse_mode(" 1") == 0, "\" 1\" rejected");
    check(parse_mode("true") == 0, "\"true\" rejected");

    // Simulated non-CUDA backend_ok=false overrides
    check(!eligible_single(1, true, 2048, 2048, 16, 16, 0x1000, 0x2000, 0x3000, false), "backend_ok=false rejected");
    check(!blocks_dense_tc(1, true, 8, 2048, 16, 16, false), "blocks_dense_tc backend_ok=false");

    // Mode 0 always ineligible
    check(!eligible_single(0, true, 2048, 2048, 16, 16, 0x1000, 0x2000, 0x3000), "mode=0 ineligible");
    check(!eligible_single(1, false, 2048, 2048, 16, 16, 0x1000, 0x2000, 0x3000), "multi_exact=false ineligible");

    // Column range across modes & max_cols=8 vs 16
    for (int c = 1; c <= 17; ++c) {
        const bool e1_16 = eligible_single(1, true, 2048, 2048, c, 16, 0x1000, 0x2000, 0x3000);
        const bool e1_8 = eligible_single(1, true, 2048, 2048, c, 8, 0x1000, 0x2000, 0x3000);
        const bool e3_16 = eligible_single(3, true, 2048, 2048, c, 16, 0x1000, 0x2000, 0x3000);
        check(e1_16 == (c >= 5 && c <= 16), "mode=1 max16 ncols range");
        check(e1_8 == (c >= 5 && c <= 8), "mode=1 max8 ncols range");
        check(e3_16 == (c >= 9 && c <= 16), "mode=3 max16 ncols range");
    }

    // Alignment, shape, and multi-matrix invariants
    check(!eligible_single(1, true, 224, 2048, 8, 16, 0x1000, 0x2000, 0x3000), "n_in%256!=0 rejected");
    check(!eligible_single(1, true, 0, 2048, 8, 16, 0x1000, 0x2000, 0x3000), "n_in=0 rejected");
    check(!eligible_single(1, true, 2048, 255, 8, 16, 0x1000, 0x2000, 0x3000), "total_out<256 rejected");
    check(eligible_single(1, true, 2048, 256, 8, 16, 0x1000, 0x2000, 0x3000), "total_out=256 accepted");
    check(!eligible_single(1, true, 2048, 2048, 8, 16, 0x1008, 0x2000, 0x3000), "w not 16B aligned rejected");
    check(!eligible_single(1, true, 2048, 2048, 8, 16, 0x1000, 0x2004, 0x3000), "x not 16B aligned rejected");
    check(!eligible_single(1, true, 2048, 2048, 8, 16, 0x1000, 0x2000, 0x3002), "y not 4B aligned rejected");
    check(!eligible_multi(1, true, 2048, 16, 16, 0x2000, 0x1000, 0x3000, 512, 0, 0, 0, 0x1400, 0x3400, 512),
          "gap n1==0 && n2>0 rejected");
    check(eligible_multi(1, true, 2048, 16, 16, 0x2000, 0x1000, 0x3000, 512, 0x1400, 0x3400, 512, 0, 0, 0),
          "2-matrix sh_gate+sh_up [512+512] accepted");
    check(eligible_multi(1, true, 2048, 16, 16, 0x2000, 0x1000, 0x3000, 8192, 0x1400, 0x3400, 512, 0x1800, 0x3800, 512),
          "3-matrix QSA wq+wk+wv [8192+512+512] accepted");

    // BM=8 vs BM=16 tile selection
    check(tile_rows_for(1, 512) == 8 && cta_count(512, 8) == 64, "mode=1 512 -> BM=8 (64 CTAs)");
    check(tile_rows_for(1, 1024) == 8 && cta_count(512, 8) + cta_count(512, 8) == 128,
          "mode=1 sh_gate+sh_up 1024 -> BM=8 (128 CTAs)");
    check(tile_rows_for(1, 2048) == 16 && cta_count(2048, 16) == 128, "mode=1 2048 -> BM=16 (128 CTAs)");
    check(tile_rows_for(2, 2048) == 8 && cta_count(2048, 8) == 256, "mode=2 2048 -> BM=8 (256 CTAs)");
    check(tile_rows_for(2, 2049) == 16, "mode=2 2049 -> BM=16");
    check(tile_rows_for(1, 9216) == 16 && (cta_count(8192, 16) + cta_count(512, 16) + cta_count(512, 16)) == 576,
          "QSA wq+wk+wv -> BM=16 (576 CTAs)");
    check(tile_rows_for(1, 12288) == 16 && (cta_count(8192, 16) + cta_count(4096, 16)) == 768,
          "GDN wqkv+wg -> BM=16 (768 CTAs)");

    // blocks_dense_tc only blocks Q8_0 (type 8), never Q6_K (14) / Q4_K (12)
    check(blocks_dense_tc(1, true, 8, 512, 8, 16), "blocks_dense_tc blocks Q8_0 T=8");
    check(blocks_dense_tc(1, true, 8, 512, 16, 16), "blocks_dense_tc blocks Q8_0 T=16");
    check(!blocks_dense_tc(3, true, 8, 512, 8, 16), "mode=3 does not block T=8");
    check(!blocks_dense_tc(1, true, 14, 248320, 16, 16), "never blocks Q6_K lm_head");
    check(!blocks_dense_tc(1, true, 12, 2048, 16, 16), "never blocks Q4_K");
    check(!blocks_dense_tc(0, true, 8, 2048, 16, 16), "mode=0 never blocks dense_i8_tc");
#endif
}

// ---------------------------------------------------------------------------
// Test 2: Zero-bank-conflict SMEM & cp.async transfer bijections
// ---------------------------------------------------------------------------
template<int BM, int TW>
void verify_layout_bijections() {
    using L = Layout<BM, TW>;
    // Weight transfer bijection
    int w_hits[BM][kSubChunkWU4] = {};
    for (int tid = 0; tid < L::kThreads; ++tid) {
        for (int idx = tid; idx < L::kStageWTransfers; idx += L::kThreads) {
            const int wr = idx / kSubChunkWU4;
            const int ws = idx - wr * kSubChunkWU4;
            check(wr >= 0 && wr < BM && ws >= 0 && ws < kSubChunkWU4, "w transfer in bounds");
            ++w_hits[wr][ws];
        }
    }
    for (int r = 0; r < BM; ++r)
        for (int s = 0; s < kSubChunkWU4; ++s) check(w_hits[r][s] == 1, "each sw 16B chunk hit exactly once");

    // Activation transfer bijection
    int x_hits[L::kTileCols][kSubChunkXU4] = {};
    for (int tid = L::kStageXBaseTid; tid < L::kThreads; ++tid) {
        const int idx = tid - L::kStageXBaseTid;
        const int tk = idx / kSubChunkXU4;
        const int seg = idx - tk * kSubChunkXU4;
        check(tk >= 0 && tk < L::kTileCols && seg >= 0 && seg < kSubChunkXU4, "x transfer in bounds");
        ++x_hits[tk][seg];
    }
    for (int c = 0; c < L::kTileCols; ++c)
        for (int s = 0; s < kSubChunkXU4; ++s) check(x_hits[c][s] == 1, "each sx 16B chunk hit exactly once");

    // 0-way bank conflict verification across all 32 warp lanes for every kw = 0..7
    for (int kw = 0; kw < 8; ++kw) {
        const bool odd_kw = (kw & 1) != 0;
        for (int half = 0; half < 2; ++half) {
            // sw loads (row g = 0..7)
            std::array<int, 32> bank_sw0{}, bank_sw1{}, bank_sx{};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int w_base = g * kSmemWStride + kw * kBlockWBytes;
                if (odd_kw) {
                    const int off = w_base + (half ? 18 : 2) + tig * 4;
                    check((off % 4) == 0 && (off - g * kSmemWStride) + 4 <= kSubChunkWBytes, "odd kw sw 4B aligned");
                    ++bank_sw0[(off / 4) & 31];
                } else {
                    const int off0 = w_base + (half * 4 + tig) * 4;
                    const int off1 = w_base + (half * 4 + tig + 1) * 4;
                    check((off0 % 4) == 0 && (off1 % 4) == 0, "even kw sw 4B aligned");
                    check((off1 - g * kSmemWStride) + 4 <= kSubChunkWBytes, "even kw sw+1 in bounds");
                    ++bank_sw0[(off0 / 4) & 31];
                    ++bank_sw1[(off1 / 4) & 31];
                }
                const int x_off = g * kSmemXStride + kw * kBlockXBytes + (half ? 20 : 4) + tig * 4;
                check((x_off % 4) == 0 && (x_off - g * kSmemXStride) + 4 <= kSubChunkXBytes, "sx 4B aligned");
                ++bank_sx[(x_off / 4) & 31];
            }
            for (int b = 0; b < 32; ++b) {
                check(bank_sw0[b] == 1, "sw load 0 has 0-way bank conflict");
                if (!odd_kw) check(bank_sw1[b] == 1, "sw load 1 (funnelshift hi) has 0-way bank conflict");
                check(bank_sx[b] == 1, "sx load has 0-way bank conflict");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3: LDS.32 + __funnelshift_r byte equivalence across all kw & tig
// ---------------------------------------------------------------------------
void test_funnelshift_byte_equivalence() {
    alignas(16) uint8_t sub_w[kSmemWStride] = {};
    for (int i = 0; i < kSubChunkWBytes; ++i) {
        sub_w[i] = static_cast<uint8_t>((i * 37 + 11) & 0xff);
    }
    for (int kw = 0; kw < 8; ++kw) {
        const uint8_t* blk = sub_w + kw * kBlockWBytes;
        const bool odd_kw = (kw & 1) != 0;
        for (int half = 0; half < 2; ++half) {
            for (int tig = 0; tig < 4; ++tig) {
                const uint32_t expected =
                    uint32_t(blk[2 + half * 16 + tig * 4 + 0]) |
                    (uint32_t(blk[2 + half * 16 + tig * 4 + 1]) << 8) |
                    (uint32_t(blk[2 + half * 16 + tig * 4 + 2]) << 16) |
                    (uint32_t(blk[2 + half * 16 + tig * 4 + 3]) << 24);
                const uint32_t got = odd_kw
                    ? read_u32(blk + (half ? 18 : 2) + tig * 4)
                    : funnelshift_r_cpu(read_u32(blk + (half * 4 + tig) * 4),
                                        read_u32(blk + (half * 4 + tig + 1) * 4), 16u);
                check(got == expected, "LDS.32 + __funnelshift_r exact byte match");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: Paired K_CHUNK=512 stage schedule bijection
// ---------------------------------------------------------------------------
void test_k512_stage_bijection() {
    const int n_ins[] = {256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 3072, 4096, 8192};
    for (int n_in : n_ins) {
        const int chunks = n_in / kSubChunkElems;
        std::vector<int> expected_order;
        for (int w = 0; w < 4; ++w) {
            for (int c = w; c < chunks; c += 4) expected_order.push_back(c);
        }

        std::vector<int> got_order;
        int w_idx = 0, it_idx = 0, stages = 0;
        int first_seen[4] = {}, last_seen[4] = {};
        for (;;) {
            const StageSpec si = stage_spec(w_idx, it_idx, chunks);
            ++stages;
            check(si.w >= 0 && si.w < 4, "stage w in 0..3");
            check(si.chunk0 >= 0 && si.chunk0 < chunks, "stage chunk0 in bounds");
            if (si.is_first) ++first_seen[si.w];
            if (si.is_last) ++last_seen[si.w];
            got_order.push_back(si.chunk0);
            if (si.chunk1 >= 0) {
                check(si.chunk1 == si.chunk0 + 4 && si.chunk1 < chunks, "stage chunk1 == chunk0 + 4");
                got_order.push_back(si.chunk1);
            }
            const StageSpec nxt = next_stage_spec(w_idx, it_idx, chunks);
            if (nxt.chunk0 < 0) break;
            if (si.is_last) {
                ++w_idx;
                it_idx = 0;
            } else {
                it_idx += 2;
            }
        }
        check(got_order == expected_order, "K_CHUNK=512 schedule visits exact stock (w, it) order");
        for (int w = 0; w < 4; ++w) {
            const int expect_flag = (w < chunks) ? 1 : 0;
            check(first_seen[w] == expect_flag && last_seen[w] == expect_flag, "is_first/is_last once per active w");
        }
        if (n_in == 2048) check(stages == 4, "n_in=2048 uses exactly 4 paired stages");
        if (n_in == 4096) check(stages == 8, "n_in=4096 uses exactly 8 paired stages");
    }
}

// ---------------------------------------------------------------------------
// Test 5: Full PTX warp-level 0-ULP parity across all 4 (BM, TW) kernels,
//         T = 5..16, n_in = 256..4096, tail rows, and 1/2/3-matrix fusion
// ---------------------------------------------------------------------------
void test_ptx_warp_0ulp_parity() {
    std::mt19937 rng(20261215u);

    // 5a. Single-matrix parity across T = 5..8 (<16,1> and <8,1>) and T = 9..16 (<16,2> and <8,2>)
    const int n_ins[] = {256, 512, 768, 1024, 1280, 2048, 4096};
    const int n_outs[] = {1, 7, 8, 9, 15, 16, 17, 31};
    for (int n_in : n_ins) {
        const auto xq16 = make_random_q8_1(rng, 16, n_in);
        for (int n_out : n_outs) {
            // Focus full n_out sweep on 256/512/2048 and representative tail 17 on others to stay fast
            if (n_in != 256 && n_in != 512 && n_in != 2048 && n_out != 17) continue;
            const auto w = make_random_q8_0(rng, n_out, n_in);

            // T = 5..8 (both BM=16 and BM=8)
            for (int T : {5, 6, 7, 8}) {
                if (n_in > 512 && T != 5 && T != 8) continue;
                std::vector<float> ref(std::size_t(T) * n_out), out16(ref.size()), out8(ref.size());
                ref_stock_q8_0_mmvq(w.data(), xq16.data(), ref.data(), n_in, n_out, T);
                sim_q8_tc_exact_v2_kernel<16, 1>(w.data(), out16.data(), n_out,
                                                 nullptr, nullptr, 0, nullptr, nullptr, 0, xq16.data(), n_in, T);
                sim_q8_tc_exact_v2_kernel<8, 1>(w.data(), out8.data(), n_out,
                                                nullptr, nullptr, 0, nullptr, nullptr, 0, xq16.data(), n_in, T);
                check(vec_bit_equal(ref, out16), "0-ULP parity BM=16 TW=1 (T=5..8)");
                check(vec_bit_equal(ref, out8), "0-ULP parity BM=8 TW=1 (T=5..8)");
            }

            // T = 9..16 (both BM=16 and BM=8)
            for (int T : {9, 10, 11, 12, 13, 14, 15, 16}) {
                if (n_in > 512 && T != 9 && T != 13 && T != 16) continue;
                std::vector<float> ref(std::size_t(T) * n_out), out16(ref.size()), out8(ref.size());
                ref_stock_q8_0_mmvq(w.data(), xq16.data(), ref.data(), n_in, n_out, T);
                sim_q8_tc_exact_v2_kernel<16, 2>(w.data(), out16.data(), n_out,
                                                 nullptr, nullptr, 0, nullptr, nullptr, 0, xq16.data(), n_in, T);
                sim_q8_tc_exact_v2_kernel<8, 2>(w.data(), out8.data(), n_out,
                                                nullptr, nullptr, 0, nullptr, nullptr, 0, xq16.data(), n_in, T);
                check(vec_bit_equal(ref, out16), "0-ULP parity BM=16 TW=2 (T=9..16)");
                check(vec_bit_equal(ref, out8), "0-ULP parity BM=8 TW=2 (T=9..16)");
            }
        }
    }

    // 5b. 2-matrix (sh_gate+sh_up, GDN wqkv+wg) and 3-matrix (QSA wq+wk+wv) fused parity
    //     including non-multiple tail boundaries across b0 and b1!
    for (int n_in : {512, 2048}) {
        const auto xq = make_random_q8_1(rng, 16, n_in);
        const int n0 = 25, n1 = 19, n2 = 11;  // non-multiples of both 8 and 16
        const auto w0 = make_random_q8_0(rng, n0, n_in);
        const auto w1 = make_random_q8_0(rng, n1, n_in);
        const auto w2 = make_random_q8_0(rng, n2, n_in);

        for (int T : {5, 8, 13, 16}) {
            std::vector<float> r0(std::size_t(T) * n0), r1(std::size_t(T) * n1), r2(std::size_t(T) * n2);
            ref_stock_q8_0_mmvq(w0.data(), xq.data(), r0.data(), n_in, n0, T);
            ref_stock_q8_0_mmvq(w1.data(), xq.data(), r1.data(), n_in, n1, T);
            ref_stock_q8_0_mmvq(w2.data(), xq.data(), r2.data(), n_in, n2, T);

            // 2-matrix fused (both BM=8 and BM=16)
            std::vector<float> o0a(r0.size()), o1a(r1.size()), o0b(r0.size()), o1b(r1.size());
            if (T <= 8) {
                sim_q8_tc_exact_v2_kernel<8, 1>(w0.data(), o0a.data(), n0, w1.data(), o1a.data(), n1,
                                                nullptr, nullptr, 0, xq.data(), n_in, T);
                sim_q8_tc_exact_v2_kernel<16, 1>(w0.data(), o0b.data(), n0, w1.data(), o1b.data(), n1,
                                                 nullptr, nullptr, 0, xq.data(), n_in, T);
            } else {
                sim_q8_tc_exact_v2_kernel<8, 2>(w0.data(), o0a.data(), n0, w1.data(), o1a.data(), n1,
                                                nullptr, nullptr, 0, xq.data(), n_in, T);
                sim_q8_tc_exact_v2_kernel<16, 2>(w0.data(), o0b.data(), n0, w1.data(), o1b.data(), n1,
                                                 nullptr, nullptr, 0, xq.data(), n_in, T);
            }
            check(vec_bit_equal(r0, o0a) && vec_bit_equal(r1, o1a), "2-matrix fused BM=8 0-ULP parity");
            check(vec_bit_equal(r0, o0b) && vec_bit_equal(r1, o1b), "2-matrix fused BM=16 0-ULP parity");

            // 3-matrix fused (both BM=8 and BM=16)
            std::vector<float> p0a(r0.size()), p1a(r1.size()), p2a(r2.size());
            std::vector<float> p0b(r0.size()), p1b(r1.size()), p2b(r2.size());
            if (T <= 8) {
                sim_q8_tc_exact_v2_kernel<8, 1>(w0.data(), p0a.data(), n0, w1.data(), p1a.data(), n1,
                                                w2.data(), p2a.data(), n2, xq.data(), n_in, T);
                sim_q8_tc_exact_v2_kernel<16, 1>(w0.data(), p0b.data(), n0, w1.data(), p1b.data(), n1,
                                                 w2.data(), p2b.data(), n2, xq.data(), n_in, T);
            } else {
                sim_q8_tc_exact_v2_kernel<8, 2>(w0.data(), p0a.data(), n0, w1.data(), p1a.data(), n1,
                                                w2.data(), p2a.data(), n2, xq.data(), n_in, T);
                sim_q8_tc_exact_v2_kernel<16, 2>(w0.data(), p0b.data(), n0, w1.data(), p1b.data(), n1,
                                                 w2.data(), p2b.data(), n2, xq.data(), n_in, T);
            }
            check(vec_bit_equal(r0, p0a) && vec_bit_equal(r1, p1a) && vec_bit_equal(r2, p2a),
                  "3-matrix fused BM=8 0-ULP parity");
            check(vec_bit_equal(r0, p0b) && vec_bit_equal(r1, p1b) && vec_bit_equal(r2, p2b),
                  "3-matrix fused BM=16 0-ULP parity");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 6: Adversarial IEEE-754 edge cases (-0.0f, -128*-128, subnormals/FTZ)
// ---------------------------------------------------------------------------
void test_adversarial_ieee754() {
    // 6a. Signed zero across chunks = 1, 2, 3, 4, 8 (negative scale * 0 == -0.0f)
    for (int n_in : {256, 512, 768, 1024, 2048}) {
        const int nb = n_in / 32;
        const int n_out = 16;
        const int T = 16;
        std::vector<uint8_t> w(std::size_t(n_out) * nb * kBlockWBytes, 0);
        std::vector<uint8_t> x(std::size_t(T) * nb * kBlockXBytes, 0);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = w.data() + (std::size_t(r) * nb + b) * kBlockWBytes;
                write_u16(blk, (r & 1) ? 0xbc00u : 0x8000u);  // -1.0f or -0.0f
            }
        }
        for (int c = 0; c < T; ++c) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = x.data() + (std::size_t(c) * nb + b) * kBlockXBytes;
                write_u16(blk, 0x3c00u);  // +1.0f; qs all 0 -> sc*0 = -0.0f
            }
        }
        std::vector<float> ref(T * n_out), o16(ref.size()), o8(ref.size());
        ref_stock_q8_0_mmvq(w.data(), x.data(), ref.data(), n_in, n_out, T);
        sim_q8_tc_exact_v2_kernel<16, 2>(w.data(), o16.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0,
                                         x.data(), n_in, T);
        sim_q8_tc_exact_v2_kernel<8, 2>(w.data(), o8.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0,
                                        x.data(), n_in, T);
        check(vec_bit_equal(ref, o16), "signed-zero (-0.0f) bitwise parity BM=16");
        check(vec_bit_equal(ref, o8), "signed-zero (-0.0f) bitwise parity BM=8");
        // Verify T=8 too
        std::vector<float> ref8(8 * n_out), o16_8(ref8.size()), o8_8(ref8.size());
        ref_stock_q8_0_mmvq(w.data(), x.data(), ref8.data(), n_in, n_out, 8);
        sim_q8_tc_exact_v2_kernel<16, 1>(w.data(), o16_8.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0,
                                         x.data(), n_in, 8);
        sim_q8_tc_exact_v2_kernel<8, 1>(w.data(), o8_8.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0,
                                        x.data(), n_in, 8);
        check(vec_bit_equal(ref8, o16_8), "signed-zero (-0.0f) bitwise parity BM=16 T=8");
        check(vec_bit_equal(ref8, o8_8), "signed-zero (-0.0f) bitwise parity BM=8 T=8");
    }

    // 6b. Extreme saturation int8 = -128 * -128 (d8 = +131,072) + subnormal FTZ scales
    {
        const int n_in = 1024, n_out = 16, T = 8;
        const int nb = n_in / 32;
        std::vector<uint8_t> w(std::size_t(n_out) * nb * kBlockWBytes, 0);
        std::vector<uint8_t> x(std::size_t(T) * nb * kBlockXBytes, 0);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = w.data() + (std::size_t(r) * nb + b) * kBlockWBytes;
                const uint16_t d = (r < 8) ? ((b & 1) ? 0x3c00u : 0xbc00u) : ((b & 1) ? 0x0001u : 0x8001u);
                write_u16(blk, d);
                std::memset(blk + 2, 0x80, 32);  // int8 = -128
            }
        }
        for (int c = 0; c < T; ++c) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = x.data() + (std::size_t(c) * nb + b) * kBlockXBytes;
                write_u16(blk, (c & 1) ? 0x0001u : 0x3800u);  // subnormal or 0.5f
                std::memset(blk + 4, 0x80, 32);               // int8 = -128
            }
        }
        std::vector<float> ref(T * n_out), o16(ref.size()), o8(ref.size());
        ref_stock_q8_0_mmvq(w.data(), x.data(), ref.data(), n_in, n_out, T);
        sim_q8_tc_exact_v2_kernel<16, 1>(w.data(), o16.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0,
                                         x.data(), n_in, T);
        sim_q8_tc_exact_v2_kernel<8, 1>(w.data(), o8.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0,
                                        x.data(), n_in, T);
        check(vec_bit_equal(ref, o16), "saturation (-128*-128) + subnormal FTZ BM=16 0-ULP");
        check(vec_bit_equal(ref, o8), "saturation (-128*-128) + subnormal FTZ BM=8 0-ULP");
    }
}

// ---------------------------------------------------------------------------
// Test 7: Negative controls (must diverge from stock, proving test sensitivity)
// ---------------------------------------------------------------------------
void test_negative_controls() {
    std::mt19937 rng(99991u);
    const int n_in = 2048, n_out = 64, T = 1;
    const int nb = n_in / 32;
    const auto w = make_random_q8_0(rng, n_out, n_in);
    const auto x = make_random_q8_1(rng, T, n_in);
    std::vector<float> ref(n_out);
    ref_stock_q8_0_mmvq(w.data(), x.data(), ref.data(), n_in, n_out, T);

    int diff_k32 = 0, diff_bad_wfold = 0, diff_naive_ks4 = 0;
    for (int row = 0; row < n_out; ++row) {
        const uint8_t* wrow = w.data() + std::size_t(row) * nb * kBlockWBytes;

        // Neg 1: single 32-elem IMMA (m16n8k32) even with exact NW=4+XOR reduction
        float wp32[4][8] = {};
        for (int wi = 0; wi < 4; ++wi) {
            for (int bw = 0; bw < 8; ++bw) {
                float tmp = 0.0f;
                for (int kbx = bw + 8 * wi; kbx < nb; kbx += 32) {
                    const uint8_t* wb = wrow + std::size_t(kbx) * kBlockWBytes;
                    const uint8_t* xb = x.data() + std::size_t(kbx) * kBlockXBytes;
                    int32_t d32 = 0;
                    for (int i = 0; i < 32; ++i)
                        d32 += int32_t(static_cast<int8_t>(wb[2 + i])) * int32_t(static_cast<int8_t>(xb[4 + i]));
                    tmp = fma_ftz(fmul_ftz(f16_to_f32(read_u16(wb)), f16_to_f32(read_u16(xb))), float(d32), tmp);
                }
                wp32[wi][bw] = tmp;
            }
        }
        float r32[8];
        for (int bw = 0; bw < 8; ++bw)
            r32[bw] = fadd_ftz(fadd_ftz(fadd_ftz(wp32[0][bw], wp32[1][bw]), wp32[2][bw]), wp32[3][bw]);
        const float y_k32 = fadd_ftz(fadd_ftz(fadd_ftz(r32[0], r32[4]), fadd_ftz(r32[2], r32[6])),
                                     fadd_ftz(fadd_ftz(r32[1], r32[5]), fadd_ftz(r32[3], r32[7])));
        if (f2u(y_k32) != f2u(ref[row])) ++diff_k32;

        // Compute exact wp[4][32] for Neg 2 & Neg 3
        float wp[4][32] = {};
        for (int wi = 0; wi < 4; ++wi) {
            for (int lane = 0; lane < 32; ++lane) {
                const int bw = lane >> 2, t = lane & 3;
                float tmp = 0.0f;
                for (int kbx = bw + 8 * wi; kbx < nb; kbx += 32) {
                    const uint8_t* wb = wrow + std::size_t(kbx) * kBlockWBytes;
                    const uint8_t* xb = x.data() + std::size_t(kbx) * kBlockXBytes;
                    int32_t d8 = 0;
                    for (int i = 0; i < 8; ++i)
                        d8 += int32_t(static_cast<int8_t>(wb[2 + 8 * t + i])) *
                              int32_t(static_cast<int8_t>(xb[4 + 8 * t + i]));
                    tmp = fma_ftz(fmul_ftz(f16_to_f32(read_u16(wb)), f16_to_f32(read_u16(xb))), float(d8), tmp);
                }
                wp[wi][lane] = tmp;
            }
        }

        // Neg 2: reversed warp fold (((w3 + w2) + w1) + w0)
        float rev_l[32];
        for (int lane = 0; lane < 32; ++lane) {
            rev_l[lane] = fadd_ftz(fadd_ftz(fadd_ftz(wp[3][lane], wp[2][lane]), wp[1][lane]), wp[0][lane]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = fadd_ftz(rev_l[i], rev_l[i ^ off]);
            for (int i = 0; i < 32; ++i) rev_l[i] = nxt[i];
        }
        if (f2u(rev_l[0]) != f2u(ref[row])) ++diff_bad_wfold;

        // Neg 3: naive scalar-per-warp KS=4 (256 KiB scratch: reduces 32 lanes inside each w BEFORE w=0..3 fold!)
        float ks_scalar[4];
        for (int wi = 0; wi < 4; ++wi) {
            float l[32];
            for (int i = 0; i < 32; ++i) l[i] = wp[wi][i];
            for (int off = 16; off > 0; off >>= 1) {
                float nxt[32];
                for (int i = 0; i < 32; ++i) nxt[i] = fadd_ftz(l[i], l[i ^ off]);
                for (int i = 0; i < 32; ++i) l[i] = nxt[i];
            }
            ks_scalar[wi] = l[0];
        }
        const float y_naive_ks4 =
            fadd_ftz(fadd_ftz(fadd_ftz(ks_scalar[0], ks_scalar[1]), ks_scalar[2]), ks_scalar[3]);
        if (f2u(y_naive_ks4) != f2u(ref[row])) ++diff_naive_ks4;
    }

    std::printf("  negative controls (out of %d rows): m16n8k32_diff=%d bad_wfold_diff=%d naive_scalar_ks4_diff=%d\n",
                n_out, diff_k32, diff_bad_wfold, diff_naive_ks4);
    check(diff_k32 > 0, "NEG1: m16n8k32 must diverge from exact-8 stock");
    check(diff_bad_wfold > 0, "NEG2: wrong warp-fold order must diverge from stock");
    check(diff_naive_ks4 > 0, "NEG3: naive scalar-per-warp KS=4 must diverge from stock");
}

// ---------------------------------------------------------------------------
// Test 9: STRATA_Q8_TC_OP_M16N8K32 (observable-op parity, rel_err < 1e-6,
//         1x mma.m16n8k32 per 32-elem Q8_0 block, mode=1 T=9..64 / mode=2 T=1..64,
//         1/2/3-matrix, odd n_out including DFlash2 106,299, signed/large scales)
// ---------------------------------------------------------------------------
int parse_op_m16n8k32_mode_mirror(const char* v) noexcept {
    if (!kBackendSupported) return 0;
    if (v == nullptr || v[0] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    return 0;
}

bool eligible_op_m16n8k32_multi_mirror(
    int mode, int n_in, int ncols, std::uintptr_t x_ptr,
    std::uintptr_t w0, std::uintptr_t y0, int n0,
    std::uintptr_t w1, std::uintptr_t y1, int n1,
    std::uintptr_t w2, std::uintptr_t y2, int n2,
    bool backend_ok = kBackendSupported) noexcept {
    if (!backend_ok) return false;
    if (mode < 1 || mode > 2) return false;
    const int min_cols = (mode == 1) ? 9 : 1;
    if (ncols < min_cols || ncols > 64) return false;
    if (n_in < 256 || (n_in % 256) != 0) return false;
    if (x_ptr == 0u || (x_ptr & 3u) != 0u) return false;
    if (n0 <= 0 || w0 == 0u || (w0 & 15u) != 0u || y0 == 0u || (y0 & 3u) != 0u) return false;
    if (n1 < 0 || n2 < 0) return false;
    if (n1 == 0 && n2 > 0) return false;
    if (n1 > 0 && (w1 == 0u || (w1 & 15u) != 0u || y1 == 0u || (y1 & 3u) != 0u)) return false;
    if (n2 > 0 && (w2 == 0u || (w2 & 15u) != 0u || y2 == 0u || (y2 & 3u) != 0u)) return false;
    const std::int64_t total_out = std::int64_t(n0) + std::int64_t(n1) + std::int64_t(n2);
    if (total_out <= 0 || total_out > 0x3fffffff) return false;
    return true;
}

// Exact PTX 9.5 warp-level mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (zero C)
void ptx_mma_m16n8k32_z_warp(const std::array<uint32_t, 32>& a0,
                             const std::array<uint32_t, 32>& a1,
                             const std::array<uint32_t, 32>& a2,
                             const std::array<uint32_t, 32>& a3,
                             const std::array<uint32_t, 32>& b0,
                             const std::array<uint32_t, 32>& b1,
                             std::array<std::array<int32_t, 4>, 32>& d) {
    int8_t A[16][32] = {};
    int8_t B[32][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        for (int i = 0; i < 4; ++i) {
            A[g][tig * 4 + i] = static_cast<int8_t>((a0[lane] >> (8 * i)) & 0xffu);
            A[g + 8][tig * 4 + i] = static_cast<int8_t>((a1[lane] >> (8 * i)) & 0xffu);
            A[g][16 + tig * 4 + i] = static_cast<int8_t>((a2[lane] >> (8 * i)) & 0xffu);
            A[g + 8][16 + tig * 4 + i] = static_cast<int8_t>((a3[lane] >> (8 * i)) & 0xffu);
            B[tig * 4 + i][g] = static_cast<int8_t>((b0[lane] >> (8 * i)) & 0xffu);
            B[16 + tig * 4 + i][g] = static_cast<int8_t>((b1[lane] >> (8 * i)) & 0xffu);
        }
    }
    int32_t D[16][8] = {};
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < 32; ++k) acc += int32_t(A[m][k]) * int32_t(B[k][n]);
            D[m][n] = acc;
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        d[lane][0] = D[g][tig * 2];
        d[lane][1] = D[g][tig * 2 + 1];
        d[lane][2] = D[g + 8][tig * 2];
        d[lane][3] = D[g + 8][tig * 2 + 1];
    }
}

void ref_fp64_q8_0_mmvq(const uint8_t* weights, const uint8_t* xq, double* y,
                        int n_in, int n_out, int T) {
    const int nb = n_in / 32;
    const std::size_t w_rbytes = std::size_t(nb) * kBlockWBytes;
    const std::size_t x_rbytes = std::size_t(nb) * kBlockXBytes;
    for (int col = 0; col < T; ++col) {
        const uint8_t* xcol = xq + std::size_t(col) * x_rbytes;
        for (int row = 0; row < n_out; ++row) {
            const uint8_t* wrow = weights + std::size_t(row) * w_rbytes;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = wrow + std::size_t(b) * kBlockWBytes;
                const uint8_t* xb = xcol + std::size_t(b) * kBlockXBytes;
                const double dw = static_cast<double>(f16_to_f32(read_u16(wb)));
                const double dx = static_cast<double>(f16_to_f32(read_u16(xb)));
                int32_t sumi = 0;
                for (int i = 0; i < 32; ++i) {
                    sumi += int32_t(static_cast<int8_t>(wb[2 + i])) *
                            int32_t(static_cast<int8_t>(xb[4 + i]));
                }
                acc += (dw * dx) * static_cast<double>(sumi);
            }
            y[std::size_t(col) * std::size_t(n_out) + std::size_t(row)] = acc;
        }
    }
}

// Cycle/thread-accurate CPU simulator of q8_0_tc_op_m16n8k32_kernel<BM, NTILES>
template<int BM, int NTILES>
void sim_q8_tc_op_m16n8k32_kernel(
    const uint8_t* w0, float* y0, int n0,
    const uint8_t* w1, float* y1, int n1,
    const uint8_t* w2, float* y2, int n2,
    const uint8_t* xq, int n_in, int T) {
    constexpr int BN = NTILES * 8;
    constexpr int kDxStride = BN + 2;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    constexpr int kEpiElems = BN * BM;
    const int b0 = cta_count(n0, BM);
    const int b1 = b0 + cta_count(n1, BM);
    const int total_blocks = b1 + cta_count(n2, BM);
    const int chunks = n_in >> 8;
    const int nb32 = chunks << 3;
    const std::size_t w_rbytes = std::size_t(chunks) * 272u;

    for (int bxi = 0; bxi < total_blocks; ++bxi) {
        const uint8_t* weights = w0;
        float* y = y0;
        int n_out = n0;
        int m0 = bxi * BM;
        if (bxi >= b1) {
            weights = w2; y = y2; n_out = n2; m0 = (bxi - b1) * BM;
        } else if (bxi >= b0) {
            weights = w1; y = y1; n_out = n1; m0 = (bxi - b0) * BM;
        }
        const std::size_t w_total_bytes = std::size_t(n_out) * w_rbytes;

        uint8_t sw[3][BM][272] = {};
        int8_t sxq[3][BN][272] = {};
        uint16_t sdx[3][8][kDxStride] = {};
        float red[8][kEpiElems] = {};

        auto stage_w = [&](int chunk, int slot) {
            int hits[BM][17] = {};
            for (int tid = 0; tid < 256; ++tid) {
                auto copy_seg = [&](int wr, int ws) {
                    check(wr >= 0 && wr < BM && ws >= 0 && ws < 17, "op m16n8k32 stage_w coords in bounds");
                    ++hits[wr][ws];
                    const int gr = m0 + wr;
                    uint8_t* dst = &sw[slot][wr][ws * 16];
                    if (gr < n_out) {
                        const std::size_t off = std::size_t(gr) * w_rbytes + std::size_t(chunk) * 272u + std::size_t(ws) * 16u;
                        check(off + 16u <= w_total_bytes, "op m16n8k32 stage_w zero OOB");
                        std::memcpy(dst, weights + off, 16);
                    } else {
                        std::memset(dst, 0, 16);
                    }
                };
                if constexpr (BM == 16) {
                    copy_seg(tid >> 4, tid & 15);
                    if (tid < 16) copy_seg(tid, 16);
                } else {
                    if (tid < 136) {
                        const bool tail = (tid >= 128);
                        copy_seg(tail ? (tid - 128) : (tid >> 4), tail ? 16 : (tid & 15));
                    }
                }
            }
            for (int r = 0; r < BM; ++r)
                for (int s = 0; s < 17; ++s) check(hits[r][s] == 1, "op m16n8k32 stage_w exact bijection");
        };

        auto zero_inactive_x = [&]() {
            for (int warp = 0; warp < 8; ++warp) {
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + warp;
                    if (tk >= T) {
                        for (int s = 0; s < 3; ++s) {
                            std::memset(sxq[s][tk], 0, 256);
                            for (int b = 0; b < 8; ++b) sdx[s][b][tk] = 0u;
                        }
                    }
                }
            }
        };

        auto stage_x = [&](int chunk, int slot) {
            for (int warp = 0; warp < 8; ++warp) {
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + warp;
                    if (tk < T) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int b = lane >> 2;
                            const int ql = lane & 3;
                            const uint8_t* blk = xq + (std::size_t(tk) * nb32 + chunk * 8 + b) * kBlockXBytes;
                            std::memcpy(&sxq[slot][tk][b * 32 + ql * 8], blk + 4 + ql * 8, 8);
                            if (ql == 0) sdx[slot][b][tk] = read_u16(blk);
                        }
                    }
                }
            }
        };

        stage_w(0, 0);
        if (chunks > 1) stage_w(1, 1);
        zero_inactive_x();
        stage_x(0, 0);
        if (chunks > 1) stage_x(1, 1);

        std::array<std::array<std::array<float, kNR>, 256>, NTILES> acc{};
        int slot = 0;

        for (int step = 0; step < chunks; ++step) {
            if (step + 2 < chunks) {
                const int nslot = (slot == 0) ? 2 : (slot - 1);
                check(nslot != slot, "op m16n8k32 ring3 nslot != slot");
                stage_w(step + 2, nslot);
                stage_x(step + 2, nslot);
            }

            for (int kw = 0; kw < 8; ++kw) {
                const bool odd_kw = (kw & 1) != 0;
                std::array<uint32_t, 32> a0{}, a1{}, a2{}, a3{};
                std::array<float, 32> dw0{}, dw1{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const bool v0 = (m0 + g) < n_out;
                    const uint8_t* blk0 = sw[slot][g] + kw * 34;
                    dw0[lane] = v0 ? f16_to_f32(read_u16(blk0)) : 0.0f;
                    if (v0) {
                        if (odd_kw) {
                            a0[lane] = read_u32(blk0 + 2 + tig * 4);
                            a2[lane] = read_u32(blk0 + 18 + tig * 4);
                        } else {
                            a0[lane] = funnelshift_r_cpu(read_u32(blk0 + tig * 4),
                                                         read_u32(blk0 + (tig + 1) * 4), 16u);
                            a2[lane] = funnelshift_r_cpu(read_u32(blk0 + (4 + tig) * 4),
                                                         read_u32(blk0 + (5 + tig) * 4), 16u);
                        }
                    }
                    if constexpr (BM == 16) {
                        const bool v1 = (m0 + 8 + g) < n_out;
                        const uint8_t* blk1 = sw[slot][g + 8] + kw * 34;
                        if (v1) {
                            dw1[lane] = f16_to_f32(read_u16(blk1));
                            if (odd_kw) {
                                a1[lane] = read_u32(blk1 + 2 + tig * 4);
                                a3[lane] = read_u32(blk1 + 18 + tig * 4);
                            } else {
                                a1[lane] = funnelshift_r_cpu(read_u32(blk1 + tig * 4),
                                                             read_u32(blk1 + (tig + 1) * 4), 16u);
                                a3[lane] = funnelshift_r_cpu(read_u32(blk1 + (4 + tig) * 4),
                                                             read_u32(blk1 + (5 + tig) * 4), 16u);
                            }
                        }
                    }
                }

                for (int nt = 0; nt < NTILES; ++nt) {
                    std::array<uint32_t, 32> b0{}, b1{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int tig = lane & 3;
                        const int tg = nt * 8 + g;
                        b0[lane] = read_u32(reinterpret_cast<const uint8_t*>(&sxq[slot][tg][kw * 32 + tig * 4]));
                        b1[lane] = read_u32(reinterpret_cast<const uint8_t*>(&sxq[slot][tg][kw * 32 + 16 + tig * 4]));
                    }
                    std::array<std::array<int32_t, 4>, 32> d{};
                    ptx_mma_m16n8k32_z_warp(a0, a1, a2, a3, b0, b1, d);
                    float dx_tile[8];
                    for (int c = 0; c < 8; ++c) dx_tile[c] = f16_to_f32(sdx[slot][kw][nt * 8 + c]);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = kw * 32 + lane;
                        const int tig = lane & 3;
                        const float dx0 = dx_tile[2 * tig];
                        const float dx1 = dx_tile[2 * tig + 1];
                        acc[nt][tid][0] = fma_ftz(fmul_ftz(dw0[lane], dx0), i2f_small_cpu(d[lane][0]), acc[nt][tid][0]);
                        acc[nt][tid][1] = fma_ftz(fmul_ftz(dw0[lane], dx1), i2f_small_cpu(d[lane][1]), acc[nt][tid][1]);
                        if constexpr (BM == 16) {
                            acc[nt][tid][2] = fma_ftz(fmul_ftz(dw1[lane], dx0), i2f_small_cpu(d[lane][2]), acc[nt][tid][2]);
                            acc[nt][tid][3] = fma_ftz(fmul_ftz(dw1[lane], dx1), i2f_small_cpu(d[lane][3]), acc[nt][tid][3]);
                        }
                    }
                }
            }
            slot = (slot == 2) ? 0 : (slot + 1);
        }

        // Epilogue XOR-swizzled scatter + balanced 8-way binary tree reduction
        for (int tid = 0; tid < 256; ++tid) {
            const int kw = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (BM == 16) {
                    const int offset = (16 * t0 + g) ^ (tig << 3);
                    red[kw][offset] = acc[nt][tid][0];
                    red[kw][offset ^ 16] = acc[nt][tid][1];
                    red[kw][offset ^ 8] = acc[nt][tid][2];
                    red[kw][offset ^ 24] = acc[nt][tid][3];
                } else {
                    const int offset = (8 * t0 + g) ^ ((tig & 2) << 2);
                    red[kw][offset] = acc[nt][tid][0];
                    red[kw][offset ^ 8] = acc[nt][tid][1];
                }
            }
        }
        for (int idx = 0; idx < kEpiElems; ++idx) {
            const int erow = idx & (BM - 1);
            const int ecol = idx >> ((BM == 16) ? 4 : 3);
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const int addr = (BM == 16) ? (idx ^ ((ecol & 6) << 2)) : (idx ^ ((ecol & 4) << 1));
                const float s = fadd_ftz(
                    fadd_ftz(fadd_ftz(red[0][addr], red[4][addr]), fadd_ftz(red[2][addr], red[6][addr])),
                    fadd_ftz(fadd_ftz(red[1][addr], red[5][addr]), fadd_ftz(red[3][addr], red[7][addr])));
                y[std::size_t(ecol) * std::size_t(n_out) + std::size_t(row)] = s;
            }
        }
    }
}

// Mirror of q8_tc_op_m16n8k32_launch_impl's 32-col chunk loop (T = 1..64, zero new kernel instantiations)
template<int BM>
void sim_q8_tc_op_m16n8k32_dispatch(
    const uint8_t* w0, float* y0, int n0,
    const uint8_t* w1, float* y1, int n1,
    const uint8_t* w2, float* y2, int n2,
    const uint8_t* xq, int n_in, int ncols) {
    const std::size_t x_col_bytes = std::size_t(n_in / 32) * kBlockXBytes;
    for (int col0 = 0; col0 < ncols; col0 += 32) {
        const int rem = std::min(32, ncols - col0);
        const uint8_t* xq_col = xq + std::size_t(col0) * x_col_bytes;
        float* y0_col = y0 + std::size_t(col0) * std::size_t(n0);
        float* y1_col = (n1 > 0) ? (y1 + std::size_t(col0) * std::size_t(n1)) : nullptr;
        float* y2_col = (n2 > 0) ? (y2 + std::size_t(col0) * std::size_t(n2)) : nullptr;
        if (rem <= 8) {
            sim_q8_tc_op_m16n8k32_kernel<BM, 1>(w0, y0_col, n0, w1, y1_col, n1, w2, y2_col, n2, xq_col, n_in, rem);
        } else if (rem <= 16) {
            sim_q8_tc_op_m16n8k32_kernel<BM, 2>(w0, y0_col, n0, w1, y1_col, n1, w2, y2_col, n2, xq_col, n_in, rem);
        } else {
            sim_q8_tc_op_m16n8k32_kernel<BM, 4>(w0, y0_col, n0, w1, y1_col, n1, w2, y2_col, n2, xq_col, n_in, rem);
        }
    }
}

struct OpErrStats {
    double rel_l2 = 0.0;
    double max_rel_inf = 0.0;
    double max_elem_rel = 0.0;
};

template<typename RefT>
OpErrStats measure_op_error(const std::vector<float>& got, const std::vector<RefT>& ref) {
    OpErrStats st{};
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double ref_inf = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double ae = std::fabs(g - r);
        diff_sq += ae * ae;
        ref_sq += r * r;
        if (std::fabs(r) > ref_inf) ref_inf = std::fabs(r);
        if (ae > max_abs) max_abs = ae;
    }
    const double rms = std::sqrt(ref_sq / std::max<std::size_t>(got.size(), 1u));
    const double elem_floor = std::max(0.05 * rms, 1e-12);
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (std::fabs(r) >= elem_floor) {
            const double re = std::fabs(g - r) / std::fabs(r);
            if (re > st.max_elem_rel) st.max_elem_rel = re;
        }
    }
    st.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : max_abs;
    st.max_rel_inf = (ref_inf > 0.0) ? (max_abs / ref_inf) : max_abs;
    return st;
}

void test_op_m16n8k32_observable_parity() {
    // 9a. Env parser, eligibility, and backend guard contract
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    check(parse_op_m16n8k32_mode_mirror("1") == 0, "non-CUDA op_m16n8k32 mode=1 must be 0");
    check(parse_op_m16n8k32_mode_mirror("2") == 0, "non-CUDA op_m16n8k32 mode=2 must be 0");
    check(!eligible_op_m16n8k32_multi_mirror(1, 2048, 8, 0x2000, 0x1000, 0x3000, 2048, 0, 0, 0, 0, 0, 0),
          "non-CUDA op_m16n8k32 must be ineligible");
#else
    check(parse_op_m16n8k32_mode_mirror(nullptr) == 0, "op_m16n8k32 nullptr -> 0");
    check(parse_op_m16n8k32_mode_mirror("") == 0, "op_m16n8k32 empty -> 0");
    check(parse_op_m16n8k32_mode_mirror("0") == 0, "op_m16n8k32 \"0\" -> 0");
    check(parse_op_m16n8k32_mode_mirror("1") == 1, "op_m16n8k32 \"1\" -> 1");
    check(parse_op_m16n8k32_mode_mirror("2") == 2, "op_m16n8k32 \"2\" -> 2");
    check(parse_op_m16n8k32_mode_mirror("3") == 0, "op_m16n8k32 \"3\" rejected");
    check(parse_op_m16n8k32_mode_mirror("1x") == 0, "op_m16n8k32 \"1x\" rejected");
    check(parse_op_m16n8k32_mode_mirror("true") == 0, "op_m16n8k32 \"true\" rejected");

    for (int c = 0; c <= 65; ++c) {
        const bool ok1 = eligible_op_m16n8k32_multi_mirror(1, 2048, c, 0x2004, 0x1000, 0x3000, 106299, 0, 0, 0, 0, 0, 0);
        const bool ok2 = eligible_op_m16n8k32_multi_mirror(2, 2048, c, 0x2004, 0x1000, 0x3000, 106299, 0, 0, 0, 0, 0, 0);
        check(ok1 == (c >= 9 && c <= 64), "op_m16n8k32 mode=1 ncols 9..64 eligibility (1..8 declined)");
        check(ok2 == (c >= 1 && c <= 64), "op_m16n8k32 mode=2 ncols 1..64 eligibility");
    }
    check(!eligible_op_m16n8k32_multi_mirror(0, 2048, 16, 0x2000, 0x1000, 0x3000, 2048, 0, 0, 0, 0, 0, 0),
          "op_m16n8k32 mode=0 ineligible");
    check(!eligible_op_m16n8k32_multi_mirror(1, 2048, 16, 0x2000, 0x1000, 0x3000, 2048, 0, 0, 0, 0, 0, 0, false),
          "op_m16n8k32 backend_ok=false ineligible");
    check(!eligible_op_m16n8k32_multi_mirror(1, 224, 16, 0x2000, 0x1000, 0x3000, 2048, 0, 0, 0, 0, 0, 0),
          "op_m16n8k32 n_in%256!=0 rejected");
    check(!eligible_op_m16n8k32_multi_mirror(1, 2048, 16, 0x2002, 0x1000, 0x3000, 2048, 0, 0, 0, 0, 0, 0),
          "op_m16n8k32 x not 4B-aligned rejected");
    check(!eligible_op_m16n8k32_multi_mirror(1, 2048, 16, 0x2000, 0x1008, 0x3000, 2048, 0, 0, 0, 0, 0, 0),
          "op_m16n8k32 w not 16B-aligned rejected");
    check(!eligible_op_m16n8k32_multi_mirror(1, 2048, 16, 0x2000, 0x1000, 0x3002, 2048, 0, 0, 0, 0, 0, 0),
          "op_m16n8k32 y not 4B-aligned rejected");
    check(!eligible_op_m16n8k32_multi_mirror(1, 2048, 16, 0x2000, 0x1000, 0x3000, 512, 0, 0, 0, 0x1400, 0x3400, 512),
          "op_m16n8k32 gap n1==0 && n2>0 rejected");
    check(eligible_op_m16n8k32_multi_mirror(1, 2048, 64, 0x2000, 0x1000, 0x3000, 8192, 0x1400, 0x3400, 512, 0x1800, 0x3800, 512),
          "op_m16n8k32 3-matrix T=64 accepted");
    check(eligible_op_m16n8k32_multi_mirror(1, 2048, 48, 0x2000, 0x1000, 0x3000, 106299, 0, 0, 0, 0, 0, 0),
          "op_m16n8k32 DFlash2 odd n_out=106,299 T=48 accepted");
    check(eligible_op_m16n8k32_multi_mirror(2, 2048, 7, 0x2000, 0x1000, 0x3000, 106299, 0, 0, 0, 0, 0, 0),
          "op_m16n8k32 mode=2 DFlash2 odd n_out=106,299 T=7 accepted");
#endif

    // 9b. SMEM size budget (<= 48 KiB) and 0-way bank-conflict proofs for all 6 (BM, NTILES)
    const int bms[] = {8, 16};
    const int nts[] = {1, 2, 4};
    for (int bm : bms) {
        for (int nt : nts) {
            const int bn = nt * 8;
            const int dx_stride = bn + 2;
            const std::size_t st_bytes = 3u * std::size_t(bm) * 272u +
                                         3u * std::size_t(bn) * 272u +
                                         3u * 8u * std::size_t(dx_stride) * 2u;
            const std::size_t red_bytes = 8u * std::size_t(bn) * std::size_t(bm) * 4u;
            check(st_bytes <= 49152u && red_bytes <= st_bytes, "op_m16n8k32 SMEM fits <= 48 KiB");

            // sdx write bank-conflict check (ql==0 lanes b=0..7, same tk)
            for (int tk = 0; tk < bn; ++tk) {
                std::array<int, 32> dbanks{};
                for (int b = 0; b < 8; ++b) {
                    const int byte_off = (b * dx_stride + tk) * 2;
                    ++dbanks[(byte_off / 4) & 31];
                }
                for (int bk = 0; bk < 32; ++bk) check(dbanks[bk] <= 1, "op_m16n8k32 sdx write 0-way conflict");
            }
            // sdx half2 read alignment check
            for (int b = 0; b < 8; ++b) {
                for (int t = 0; t < nt; ++t) {
                    for (int tig = 0; tig < 4; ++tig) {
                        const int byte_off = (b * dx_stride + t * 8 + 2 * tig) * 2;
                        check((byte_off % 4) == 0, "op_m16n8k32 sdx half2 read 4B aligned");
                    }
                }
            }
            // red XOR-swizzle write & read 0-way bank-conflict proof
            for (int t = 0; t < nt; ++t) {
                std::array<int, 32> wb0{}, wb1{}, wb2{}, wb3{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const int t0 = t * 8 + 2 * tig;
                    if (bm == 16) {
                        const int off = (16 * t0 + g) ^ (tig << 3);
                        check(off >= 0 && (off ^ 24) < bn * bm, "op_m16n8k32 red BM=16 in bounds");
                        ++wb0[off & 31];
                        ++wb1[(off ^ 16) & 31];
                        ++wb2[(off ^ 8) & 31];
                        ++wb3[(off ^ 24) & 31];
                    } else {
                        const int off = (8 * t0 + g) ^ ((tig & 2) << 2);
                        check(off >= 0 && (off ^ 8) < bn * bm, "op_m16n8k32 red BM=8 in bounds");
                        ++wb0[off & 31];
                        ++wb1[(off ^ 8) & 31];
                    }
                }
                for (int bk = 0; bk < 32; ++bk) {
                    check(wb0[bk] == 1 && wb1[bk] == 1, "op_m16n8k32 red write 0-way bank conflict");
                    if (bm == 16) check(wb2[bk] == 1 && wb3[bk] == 1, "op_m16n8k32 red BM=16 hi write 0-way conflict");
                }
            }
            for (int warp_base = 0; warp_base < bn * bm; warp_base += 32) {
                std::array<int, 32> rb{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int idx = warp_base + lane;
                    const int ecol = idx >> ((bm == 16) ? 4 : 3);
                    const int addr = (bm == 16) ? (idx ^ ((ecol & 6) << 2)) : (idx ^ ((ecol & 4) << 1));
                    ++rb[addr & 31];
                }
                for (int bk = 0; bk < 32; ++bk) check(rb[bk] == 1, "op_m16n8k32 red read 0-way bank conflict");
            }
        }
    }

    // 9c. DFlash2 odd n_out = 106,299 tail CTA OOB check (BM=16: m0=106,288, 11 valid rows; BM=8: m0=106,296, 3 rows)
    for (int bm : {8, 16}) {
        const int n_out = 106299;
        const int chunks = 8;
        const std::size_t w_rbytes = std::size_t(chunks) * 272u;
        const std::size_t total_bytes = std::size_t(n_out) * w_rbytes;
        const int m0 = (cta_count(n_out, bm) - 1) * bm;
        check(m0 < n_out && m0 + bm > n_out, "DFlash2 106,299 tail CTA geometry");
        for (int tid = 0; tid < 256; ++tid) {
            auto chk = [&](int wr, int ws) {
                const int gr = m0 + wr;
                if (gr < n_out) {
                    const std::size_t off = std::size_t(gr) * w_rbytes + std::size_t(chunks - 1) * 272u + std::size_t(ws) * 16u;
                    check(off + 16u <= total_bytes, "op_m16n8k32 DFlash2 106,299 zero OOB");
                }
            };
            if (bm == 16) {
                chk(tid >> 4, tid & 15);
                if (tid < 16) chk(tid, 16);
            } else if (tid < 136) {
                const bool tail = (tid >= 128);
                chk(tail ? (tid - 128) : (tid >> 4), tail ? 16 : (tid & 15));
            }
        }
    }

    // 9d. Bounded observable-op parity (rel_err < 1e-6 vs FP64 and exact stock q8_tc_exact_v2)
    //     across T = 1, 4, 8, 16, 32, 48, 64 (plus odd T = 3, 13, 17, 31, 33, 63), odd n_out, single/pair/triple
    std::mt19937 rng(202612239u);
    double worst_fp64_l2 = 0.0, worst_fp64_inf = 0.0, worst_stock_l2 = 0.0, worst_stock_inf = 0.0;

    // Single-matrix sweep (including odd n_out = 1, 7, 17, 33, 59 and n_in = 256, 512, 2048)
    for (int n_in : {256, 512, 2048}) {
        const auto xq64 = make_random_q8_1(rng, 64, n_in);
        const int n_outs[] = {1, 7, 17, 33, 59};
        for (int n_out : n_outs) {
            if (n_in == 2048 && n_out != 17 && n_out != 59) continue;
            const auto w = make_random_q8_0(rng, n_out, n_in);
            for (int T : {1, 3, 4, 8, 13, 16, 17, 31, 32, 33, 48, 63, 64}) {
                if (n_in == 2048 && T != 1 && T != 4 && T != 8 && T != 16 && T != 32 && T != 48 && T != 64) continue;
                std::vector<double> r64(std::size_t(T) * n_out);
                std::vector<float> rstock(r64.size()), o8(r64.size()), o16(r64.size());
                ref_fp64_q8_0_mmvq(w.data(), xq64.data(), r64.data(), n_in, n_out, T);
                ref_stock_q8_0_mmvq(w.data(), xq64.data(), rstock.data(), n_in, n_out, T);
                sim_q8_tc_op_m16n8k32_dispatch<8>(w.data(), o8.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0, xq64.data(), n_in, T);
                sim_q8_tc_op_m16n8k32_dispatch<16>(w.data(), o16.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0, xq64.data(), n_in, T);
                // BM=8 and BM=16 use identical m16n8k32 per-row reduction -> bitwise identical!
                check(vec_bit_equal(o8, o16), "op_m16n8k32 BM=8 vs BM=16 bitwise identical");
                const OpErrStats e64 = measure_op_error(o16, r64);
                const OpErrStats est = measure_op_error(o16, rstock);
                worst_fp64_l2 = std::max(worst_fp64_l2, e64.rel_l2);
                worst_fp64_inf = std::max(worst_fp64_inf, e64.max_rel_inf);
                worst_stock_l2 = std::max(worst_stock_l2, est.rel_l2);
                worst_stock_inf = std::max(worst_stock_inf, est.max_rel_inf);
                check(e64.rel_l2 < 1e-6 && e64.max_rel_inf < 1e-6, "op_m16n8k32 single vs FP64 rel_err < 1e-6");
                check(est.rel_l2 < 1e-6 && est.max_rel_inf < 1e-6, "op_m16n8k32 single vs exact stock rel_err < 1e-6");
            }
        }
    }

    // Pair (2-matrix) and Triple (3-matrix) fused sweep across T = 1, 4, 8, 16, 32, 48, 64 with odd n0/n1/n2
    for (int n_in : {512, 2048}) {
        const auto xq64 = make_random_q8_1(rng, 64, n_in);
        const int n0 = 25, n1 = 19, n2 = 11;
        const auto w0 = make_random_q8_0(rng, n0, n_in);
        const auto w1 = make_random_q8_0(rng, n1, n_in);
        const auto w2 = make_random_q8_0(rng, n2, n_in);
        for (int T : {1, 4, 8, 16, 32, 48, 64}) {
            std::vector<double> r64_0(std::size_t(T) * n0), r64_1(std::size_t(T) * n1), r64_2(std::size_t(T) * n2);
            std::vector<float> rs0(r64_0.size()), rs1(r64_1.size()), rs2(r64_2.size());
            ref_fp64_q8_0_mmvq(w0.data(), xq64.data(), r64_0.data(), n_in, n0, T);
            ref_fp64_q8_0_mmvq(w1.data(), xq64.data(), r64_1.data(), n_in, n1, T);
            ref_fp64_q8_0_mmvq(w2.data(), xq64.data(), r64_2.data(), n_in, n2, T);
            ref_stock_q8_0_mmvq(w0.data(), xq64.data(), rs0.data(), n_in, n0, T);
            ref_stock_q8_0_mmvq(w1.data(), xq64.data(), rs1.data(), n_in, n1, T);
            ref_stock_q8_0_mmvq(w2.data(), xq64.data(), rs2.data(), n_in, n2, T);

            // Pair
            std::vector<float> p0a(r64_0.size()), p1a(r64_1.size()), p0b(r64_0.size()), p1b(r64_1.size());
            sim_q8_tc_op_m16n8k32_dispatch<8>(w0.data(), p0a.data(), n0, w1.data(), p1a.data(), n1, nullptr, nullptr, 0, xq64.data(), n_in, T);
            sim_q8_tc_op_m16n8k32_dispatch<16>(w0.data(), p0b.data(), n0, w1.data(), p1b.data(), n1, nullptr, nullptr, 0, xq64.data(), n_in, T);
            check(vec_bit_equal(p0a, p0b) && vec_bit_equal(p1a, p1b), "op_m16n8k32 pair BM=8 vs BM=16 identical");
            check(measure_op_error(p0b, r64_0).rel_l2 < 1e-6 && measure_op_error(p1b, r64_1).rel_l2 < 1e-6,
                  "op_m16n8k32 pair vs FP64 rel_err < 1e-6");
            check(measure_op_error(p0b, rs0).rel_l2 < 1e-6 && measure_op_error(p1b, rs1).rel_l2 < 1e-6,
                  "op_m16n8k32 pair vs stock rel_err < 1e-6");

            // Triple
            std::vector<float> t0a(r64_0.size()), t1a(r64_1.size()), t2a(r64_2.size());
            std::vector<float> t0b(r64_0.size()), t1b(r64_1.size()), t2b(r64_2.size());
            sim_q8_tc_op_m16n8k32_dispatch<8>(w0.data(), t0a.data(), n0, w1.data(), t1a.data(), n1, w2.data(), t2a.data(), n2, xq64.data(), n_in, T);
            sim_q8_tc_op_m16n8k32_dispatch<16>(w0.data(), t0b.data(), n0, w1.data(), t1b.data(), n1, w2.data(), t2b.data(), n2, xq64.data(), n_in, T);
            check(vec_bit_equal(t0a, t0b) && vec_bit_equal(t1a, t1b) && vec_bit_equal(t2a, t2b),
                  "op_m16n8k32 triple BM=8 vs BM=16 identical");
            check(measure_op_error(t0b, r64_0).rel_l2 < 1e-6 &&
                  measure_op_error(t1b, r64_1).rel_l2 < 1e-6 &&
                  measure_op_error(t2b, r64_2).rel_l2 < 1e-6,
                  "op_m16n8k32 triple vs FP64 rel_err < 1e-6");
            check(measure_op_error(t0b, rs0).rel_l2 < 1e-6 &&
                  measure_op_error(t1b, rs1).rel_l2 < 1e-6 &&
                  measure_op_error(t2b, rs2).rel_l2 < 1e-6,
                  "op_m16n8k32 triple vs stock rel_err < 1e-6");
        }
    }

    // 9e. Signed/large FP16 scales & max int8 saturation (-128 * -128 -> |d| = 524,288 < 2^22)
    {
        // Verify exact i2f_small_cpu across full m16n8k32 int32 range [-524288, +524288]
        for (int32_t v : {-524288, -524287, -131072, -1, 0, 1, 131072, 524287, 524288}) {
            check(i2f_small_cpu(v) == static_cast<float>(v), "i2f_small exact across full 32-elem int8 dot range");
        }
        const int n_in = 1024, n_out = 27, T = 32;
        const int nb = n_in / 32;
        const float w_scales[] = {-2048.0f, -256.0f, -16.0f, -0.125f, 0.0625f, 16.0f, 512.0f, 4096.0f};
        const float x_scales[] = {-512.0f, -8.0f, -0.25f, 0.5f, 4.0f, 64.0f, 1024.0f, -128.0f};
        std::vector<uint8_t> w(std::size_t(n_out) * nb * kBlockWBytes, 0);
        std::vector<uint8_t> x(std::size_t(T) * nb * kBlockXBytes, 0);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = w.data() + (std::size_t(r) * nb + b) * kBlockWBytes;
                // Keep same sign per row so large scales accumulate coherently without catastrophic cancellation
                const float sw_v = std::fabs(w_scales[(r + b) & 7]) * ((r & 1) ? -1.0f : 1.0f);
                write_u16(blk, f32_to_f16_rn(sw_v));
                const int8_t qv = ((r + b) & 1) ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
                std::memset(blk + 2, static_cast<uint8_t>(qv), 32);
            }
        }
        for (int c = 0; c < T; ++c) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = x.data() + (std::size_t(c) * nb + b) * kBlockXBytes;
                const float sx_v = std::fabs(x_scales[(c + b) & 7]) * ((c & 1) ? -1.0f : 1.0f);
                write_u16(blk, f32_to_f16_rn(sx_v));
                const int8_t qv = ((c + b) & 1) ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
                std::memset(blk + 4, static_cast<uint8_t>(qv), 32);
            }
        }
        std::vector<double> r64(std::size_t(T) * n_out);
        std::vector<float> rs(r64.size()), o8(r64.size()), o16(r64.size());
        ref_fp64_q8_0_mmvq(w.data(), x.data(), r64.data(), n_in, n_out, T);
        ref_stock_q8_0_mmvq(w.data(), x.data(), rs.data(), n_in, n_out, T);
        sim_q8_tc_op_m16n8k32_kernel<8, 4>(w.data(), o8.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0, x.data(), n_in, T);
        sim_q8_tc_op_m16n8k32_kernel<16, 4>(w.data(), o16.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0, x.data(), n_in, T);
        check(vec_bit_equal(o8, o16), "op_m16n8k32 large signed scales BM=8 vs BM=16 identical");
        const OpErrStats e64 = measure_op_error(o16, r64);
        const OpErrStats est = measure_op_error(o16, rs);
        check(e64.rel_l2 < 1e-6 && e64.max_rel_inf < 1e-6 && e64.max_elem_rel < 1e-6,
              "op_m16n8k32 signed/large scales vs FP64 rel_err < 1e-6");
        check(est.rel_l2 < 1e-6 && est.max_rel_inf < 1e-6 && est.max_elem_rel < 1e-6,
              "op_m16n8k32 signed/large scales vs stock rel_err < 1e-6");
        std::printf("  op_m16n8k32 parity: worst_fp64(l2=%.3e inf=%.3e) worst_stock(l2=%.3e inf=%.3e) large_scale_elem=%.3e\n",
                    worst_fp64_l2, worst_fp64_inf, worst_stock_l2, worst_stock_inf, e64.max_elem_rel);
    }
}

// ---------------------------------------------------------------------------
// Test 10: STRATA_Q8_SOA_SM120 lossless in-place Q8_0 SoA + fused multi-matrix
//          mode=1: T=1..4 (0-ULP dp4a) + T=5..8 (0-ULP SoA m16n8k16) +
//                  T=9..64 (observable-op m16n8k32 < 1e-6); mode=2/3 ablations
// ---------------------------------------------------------------------------
int parse_q8_soa_sm120_mode_mirror(const char* v) noexcept {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    (void) v;
    return 0;
#else
    if (v == nullptr || v[0] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == '3' && v[1] == '\0') return 3;
    return 0;
#endif
}

bool q8_soa_sm120_shape_eligible_mirror(int n_in, int n_out) noexcept {
    return n_in >= 512 && (n_in % 256) == 0 && n_out >= 512;
}

bool q8_soa_sm120_is_shexp_mirror(const char* name) noexcept {
    if (name == nullptr) return false;
    const std::size_t len = std::strlen(name);
    const char* suffixes[] = {".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* s : suffixes) {
        const std::size_t sl = std::strlen(s);
        if (len >= sl && std::strcmp(name + (len - sl), s) == 0) return true;
    }
    return false;
}

// Mirror of native_q8_0_pack_host: raw 34B Q8_0 blocks -> split qs[n_out, n_in] + d[n_out, n_in/32].
void pack_q8_0_soa_host_mirror(const uint8_t* raw, uint8_t* out, int n_in, int n_out) {
    const std::size_t count = std::size_t(n_in / 32) * std::size_t(n_out);
    uint8_t* qs = out;
    uint8_t* d = out + std::size_t(n_in) * std::size_t(n_out);
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32u, raw + b * 34u + 2u, 32u);
        std::memcpy(d + b * 2u, raw + b * 34u, 2u);
    }
}

// Exact inverse of pack_q8_0_soa_host_mirror for lossless round-trip verification.
void unpack_q8_0_soa_host_mirror(const uint8_t* soa, uint8_t* raw_out, int n_in, int n_out) {
    const std::size_t count = std::size_t(n_in / 32) * std::size_t(n_out);
    const uint8_t* qs = soa;
    const uint8_t* d = soa + std::size_t(n_in) * std::size_t(n_out);
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(raw_out + b * 34u, d + b * 2u, 2u);
        std::memcpy(raw_out + b * 34u + 2u, qs + b * 32u, 32u);
    }
}

// Cycle/warp-accurate CPU simulator of q8_0_soa_dp4a_multi_kernel<NCOLS> (0-ULP bit-exact).
template<int NCOLS>
void sim_q8_soa_dp4a_multi_kernel(
    const uint8_t* soa0, float* y0, int n0,
    const uint8_t* soa1, float* y1, int n1,
    const uint8_t* soa2, float* y2, int n2,
    const uint8_t* xq, int n_in) {
    constexpr int kRowsPerCta = 4;
    constexpr int kTileBlocks = 128;
    const int nb = n_in >> 5;
    const int tile_nb = std::min(nb, kTileBlocks);
    const int b0 = (n0 + kRowsPerCta - 1) / kRowsPerCta;
    const int b1 = b0 + ((n1 > 0) ? ((n1 + kRowsPerCta - 1) / kRowsPerCta) : 0);
    const int total_blocks = b1 + ((n2 > 0) ? ((n2 + kRowsPerCta - 1) / kRowsPerCta) : 0);

    auto dp4a_s8 = [](uint32_t a, uint32_t b, int32_t c) -> int32_t {
        int32_t s = c;
        for (int i = 0; i < 4; ++i) {
            const int8_t av = static_cast<int8_t>((a >> (8 * i)) & 0xffu);
            const int8_t bv = static_cast<int8_t>((b >> (8 * i)) & 0xffu);
            s += int32_t(av) * int32_t(bv);
        }
        return s;
    };

    std::vector<uint32_t> sx_u32(static_cast<std::size_t>(NCOLS) * tile_nb * 8u, 0u);
    std::vector<float> sdx(static_cast<std::size_t>(NCOLS) * tile_nb, 0.0f);

    for (int bxi = 0; bxi < total_blocks; ++bxi) {
        const uint8_t* soa = soa0;
        float* y = y0;
        int n_out = n0;
        int m0 = bxi * kRowsPerCta;
        if (bxi >= b1) {
            soa = soa2; y = y2; n_out = n2; m0 = (bxi - b1) * kRowsPerCta;
        } else if (bxi >= b0) {
            soa = soa1; y = y1; n_out = n1; m0 = (bxi - b0) * kRowsPerCta;
        }
        const uint8_t* w_qs = soa;
        const uint8_t* w_d = soa + std::size_t(n_out) * std::size_t(n_in);

        float acc[4][32][2][2][NCOLS] = {};

        for (int t_base = 0; t_base < nb; t_base += kTileBlocks) {
            const int t_len = std::min(kTileBlocks, nb - t_base);
            for (int tid = 0; tid < 128; ++tid) {
                const int h = tid & 1;
                for (int blk0 = 0; blk0 < t_len; blk0 += 64) {
                    const int lb = blk0 + (tid >> 1);
                    if (lb < t_len) {
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint8_t* blk = xq + (std::size_t(j) * nb + t_base + lb) * kBlockXBytes;
                            for (int w = 0; w < 4; ++w) {
                                sx_u32[(std::size_t(j) * tile_nb + lb) * 8u + h * 4 + w] =
                                    read_u32(blk + 4 + (h * 4 + w) * 4);
                            }
                            if (h == 0) {
                                sdx[std::size_t(j) * tile_nb + lb] = f16_to_f32(read_u16(blk));
                            }
                        }
                    }
                }
            }
            for (int warp = 0; warp < 4; ++warp) {
                const int row = m0 + warp;
                if (row >= n_out) continue;
                const uint8_t* wrow_qs = w_qs + std::size_t(row) * std::size_t(n_in);
                const uint8_t* wrow_d = w_d + std::size_t(row) * std::size_t(nb) * 2u;
                for (int lane = 0; lane < 32; ++lane) {
                    const int blk_in_16 = lane >> 1;
                    for (int lb = 0; lb < t_len; lb += 32) {
                        const int base = t_base + lb;
                        for (int wp = 0; wp < 2; ++wp) {
                            const int kbx = base + wp * 16 + blk_in_16;
                            if (kbx < nb) {
                                const std::size_t q_off = std::size_t(base + wp * 16) * 32u + std::size_t(lane) * 16u;
                                check(q_off + 16u <= std::size_t(n_in), "soa dp4a qs read in bounds");
                                const uint32_t w0 = read_u32(wrow_qs + q_off + 0);
                                const uint32_t w1 = read_u32(wrow_qs + q_off + 4);
                                const uint32_t w2 = read_u32(wrow_qs + q_off + 8);
                                const uint32_t w3 = read_u32(wrow_qs + q_off + 12);
                                const float dw = f16_to_f32(read_u16(wrow_d + std::size_t(kbx) * 2u));
                                const std::size_t xu4 = std::size_t(lb + wp * 16) * 2u + std::size_t(lane);
                                const std::size_t xd = std::size_t(lb + wp * 16 + blk_in_16);
                                for (int j = 0; j < NCOLS; ++j) {
                                    const std::size_t xb = std::size_t(j) * tile_nb * 8u + xu4 * 4u;
                                    const float sc = fmul_ftz(dw, sdx[std::size_t(j) * tile_nb + xd]);
                                    int32_t s0 = dp4a_s8(w0, sx_u32[xb + 0], 0);
                                    s0 = dp4a_s8(w1, sx_u32[xb + 1], s0);
                                    acc[warp][lane][wp][0][j] = fma_ftz(sc, i2f_small_cpu(s0), acc[warp][lane][wp][0][j]);
                                    int32_t s1 = dp4a_s8(w2, sx_u32[xb + 2], 0);
                                    s1 = dp4a_s8(w3, sx_u32[xb + 3], s1);
                                    acc[warp][lane][wp][1][j] = fma_ftz(sc, i2f_small_cpu(s1), acc[warp][lane][wp][1][j]);
                                }
                            }
                        }
                    }
                }
            }
        }

        for (int warp = 0; warp < 4; ++warp) {
            const int row = m0 + warp;
            if (row >= n_out) continue;
            for (int j = 0; j < NCOLS; ++j) {
                float s0[32], s1[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const float w0_0 = acc[warp][lane][0][0][j];
                    const float w1_0 = acc[warp][lane ^ 16][0][0][j];
                    const float w2_0 = acc[warp][lane][1][0][j];
                    const float w3_0 = acc[warp][lane ^ 16][1][0][j];
                    s0[lane] = fadd_ftz(fadd_ftz(fadd_ftz(w0_0, w1_0), w2_0), w3_0);

                    const float w0_1 = acc[warp][lane][0][1][j];
                    const float w1_1 = acc[warp][lane ^ 16][0][1][j];
                    const float w2_1 = acc[warp][lane][1][1][j];
                    const float w3_1 = acc[warp][lane ^ 16][1][1][j];
                    s1[lane] = fadd_ftz(fadd_ftz(fadd_ftz(w0_1, w1_1), w2_1), w3_1);
                }
                for (int off : {8, 4, 2, 1}) {
                    float n0a[32], n1a[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        n0a[lane] = fadd_ftz(s0[lane], s0[lane ^ off]);
                        n1a[lane] = fadd_ftz(s1[lane], s1[lane ^ off]);
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        s0[lane] = n0a[lane];
                        s1[lane] = n1a[lane];
                    }
                }
                y[std::size_t(j) * std::size_t(n_out) + std::size_t(row)] = fadd_ftz(s0[0], s1[0]);
            }
        }
    }
}

// Cycle/thread-accurate CPU simulator of q8_0_soa_tc_m16n8k32_multi_kernel<BM, NTILES>.
template<int BM, int NTILES>
void sim_q8_soa_tc_m16n8k32_kernel(
    const uint8_t* soa0, float* y0, int n0,
    const uint8_t* soa1, float* y1, int n1,
    const uint8_t* soa2, float* y2, int n2,
    const uint8_t* xq, int n_in, int T) {
    constexpr int BN = NTILES * 8;
    constexpr int kDxStride = BN + 2;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    constexpr int kEpiElems = BN * BM;
    const int b0 = cta_count(n0, BM);
    const int b1 = b0 + cta_count(n1, BM);
    const int total_blocks = b1 + cta_count(n2, BM);
    const int chunks = n_in >> 8;
    const int nb32 = chunks << 3;

    for (int bxi = 0; bxi < total_blocks; ++bxi) {
        const uint8_t* soa = soa0;
        float* y = y0;
        int n_out = n0;
        int m0 = bxi * BM;
        if (bxi >= b1) {
            soa = soa2; y = y2; n_out = n2; m0 = (bxi - b1) * BM;
        } else if (bxi >= b0) {
            soa = soa1; y = y1; n_out = n1; m0 = (bxi - b0) * BM;
        }
        const uint8_t* w_qs = soa;
        const uint8_t* w_d = soa + std::size_t(n_out) * std::size_t(n_in);
        const std::size_t qs_total = std::size_t(n_out) * std::size_t(n_in);
        const std::size_t d_total = std::size_t(n_out) * std::size_t(nb32) * 2u;

        int8_t swq[3][BM][272] = {};
        uint16_t sdw[3][BM][8] = {};
        int8_t sxq[3][BN][272] = {};
        uint16_t sdx[3][8][kDxStride] = {};
        float red[8][kEpiElems] = {};

        auto stage_w = [&](int chunk, int slot) {
            int q_hits[BM][16] = {};
            int d_hits[BM] = {};
            for (int tid = 0; tid < 256; ++tid) {
                if constexpr (BM == 16) {
                    const int wr = tid >> 4;
                    const int ws = tid & 15;
                    ++q_hits[wr][ws];
                    const int gr = m0 + wr;
                    int8_t* dst = &swq[slot][wr][ws * 16];
                    if (gr < n_out) {
                        const std::size_t off = std::size_t(gr) * std::size_t(n_in) + std::size_t(chunk) * 256u + std::size_t(ws) * 16u;
                        check(off + 16u <= qs_total, "soa tc stage_w qs zero OOB");
                        std::memcpy(dst, w_qs + off, 16);
                    } else {
                        std::memset(dst, 0, 16);
                    }
                    if (tid < 16) {
                        ++d_hits[tid];
                        const int gr_d = m0 + tid;
                        if (gr_d < n_out) {
                            const std::size_t doff = (std::size_t(gr_d) * std::size_t(nb32) + std::size_t(chunk) * 8u) * 2u;
                            check(doff + 16u <= d_total, "soa tc stage_w d zero OOB");
                            std::memcpy(sdw[slot][tid], w_d + doff, 16);
                        } else {
                            std::memset(sdw[slot][tid], 0, 16);
                        }
                    }
                } else {
                    if (tid < 128) {
                        const int wr = tid >> 4;
                        const int ws = tid & 15;
                        ++q_hits[wr][ws];
                        const int gr = m0 + wr;
                        int8_t* dst = &swq[slot][wr][ws * 16];
                        if (gr < n_out) {
                            const std::size_t off = std::size_t(gr) * std::size_t(n_in) + std::size_t(chunk) * 256u + std::size_t(ws) * 16u;
                            check(off + 16u <= qs_total, "soa tc BM=8 stage_w qs zero OOB");
                            std::memcpy(dst, w_qs + off, 16);
                        } else {
                            std::memset(dst, 0, 16);
                        }
                    } else if (tid < 136) {
                        const int dr = tid - 128;
                        ++d_hits[dr];
                        const int gr_d = m0 + dr;
                        if (gr_d < n_out) {
                            const std::size_t doff = (std::size_t(gr_d) * std::size_t(nb32) + std::size_t(chunk) * 8u) * 2u;
                            check(doff + 16u <= d_total, "soa tc BM=8 stage_w d zero OOB");
                            std::memcpy(sdw[slot][dr], w_d + doff, 16);
                        } else {
                            std::memset(sdw[slot][dr], 0, 16);
                        }
                    }
                }
            }
            for (int r = 0; r < BM; ++r) {
                check(d_hits[r] == 1, "soa tc stage_w d exact bijection");
                for (int s = 0; s < 16; ++s) check(q_hits[r][s] == 1, "soa tc stage_w qs exact bijection");
            }
        };

        auto zero_inactive_x = [&]() {
            for (int warp = 0; warp < 8; ++warp) {
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + warp;
                    if (tk >= T) {
                        for (int s = 0; s < 3; ++s) {
                            std::memset(sxq[s][tk], 0, 256);
                            for (int b = 0; b < 8; ++b) sdx[s][b][tk] = 0u;
                        }
                    }
                }
            }
        };

        auto stage_x = [&](int chunk, int slot) {
            for (int warp = 0; warp < 8; ++warp) {
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + warp;
                    if (tk < T) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int b = lane >> 2;
                            const int ql = lane & 3;
                            const uint8_t* blk = xq + (std::size_t(tk) * nb32 + chunk * 8 + b) * kBlockXBytes;
                            std::memcpy(&sxq[slot][tk][b * 32 + ql * 8], blk + 4 + ql * 8, 8);
                            if (ql == 0) sdx[slot][b][tk] = read_u16(blk);
                        }
                    }
                }
            }
        };

        stage_w(0, 0);
        if (chunks > 1) stage_w(1, 1);
        zero_inactive_x();
        stage_x(0, 0);
        if (chunks > 1) stage_x(1, 1);

        std::array<std::array<std::array<float, kNR>, 256>, NTILES> acc{};
        int slot = 0;

        for (int step = 0; step < chunks; ++step) {
            if (step + 2 < chunks) {
                const int nslot = (slot == 0) ? 2 : (slot - 1);
                stage_w(step + 2, nslot);
                stage_x(step + 2, nslot);
            }

            for (int kw = 0; kw < 8; ++kw) {
                std::array<uint32_t, 32> a0{}, a1{}, a2{}, a3{};
                std::array<float, 32> dw0{}, dw1{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const bool v0 = (m0 + g) < n_out;
                    dw0[lane] = v0 ? f16_to_f32(sdw[slot][g][kw]) : 0.0f;
                    if (v0) {
                        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(&swq[slot][g][kw * 32]);
                        a0[lane] = read_u32(p0 + tig * 4);
                        a2[lane] = read_u32(p0 + 16 + tig * 4);
                    }
                    if constexpr (BM == 16) {
                        const bool v1 = (m0 + 8 + g) < n_out;
                        if (v1) {
                            dw1[lane] = f16_to_f32(sdw[slot][g + 8][kw]);
                            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&swq[slot][g + 8][kw * 32]);
                            a1[lane] = read_u32(p1 + tig * 4);
                            a3[lane] = read_u32(p1 + 16 + tig * 4);
                        }
                    }
                }

                for (int nt = 0; nt < NTILES; ++nt) {
                    std::array<uint32_t, 32> b0{}, b1{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int tig = lane & 3;
                        const int tg = nt * 8 + g;
                        b0[lane] = read_u32(reinterpret_cast<const uint8_t*>(&sxq[slot][tg][kw * 32 + tig * 4]));
                        b1[lane] = read_u32(reinterpret_cast<const uint8_t*>(&sxq[slot][tg][kw * 32 + 16 + tig * 4]));
                    }
                    std::array<std::array<int32_t, 4>, 32> d{};
                    ptx_mma_m16n8k32_z_warp(a0, a1, a2, a3, b0, b1, d);
                    float dx_tile[8];
                    for (int c = 0; c < 8; ++c) dx_tile[c] = f16_to_f32(sdx[slot][kw][nt * 8 + c]);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = kw * 32 + lane;
                        const int tig = lane & 3;
                        const float dx0 = dx_tile[2 * tig];
                        const float dx1 = dx_tile[2 * tig + 1];
                        acc[nt][tid][0] = fma_ftz(fmul_ftz(dw0[lane], dx0), i2f_small_cpu(d[lane][0]), acc[nt][tid][0]);
                        acc[nt][tid][1] = fma_ftz(fmul_ftz(dw0[lane], dx1), i2f_small_cpu(d[lane][1]), acc[nt][tid][1]);
                        if constexpr (BM == 16) {
                            acc[nt][tid][2] = fma_ftz(fmul_ftz(dw1[lane], dx0), i2f_small_cpu(d[lane][2]), acc[nt][tid][2]);
                            acc[nt][tid][3] = fma_ftz(fmul_ftz(dw1[lane], dx1), i2f_small_cpu(d[lane][3]), acc[nt][tid][3]);
                        }
                    }
                }
            }
            slot = (slot == 2) ? 0 : (slot + 1);
        }

        for (int tid = 0; tid < 256; ++tid) {
            const int kw = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (BM == 16) {
                    const int offset = (16 * t0 + g) ^ (tig << 3);
                    red[kw][offset] = acc[nt][tid][0];
                    red[kw][offset ^ 16] = acc[nt][tid][1];
                    red[kw][offset ^ 8] = acc[nt][tid][2];
                    red[kw][offset ^ 24] = acc[nt][tid][3];
                } else {
                    const int offset = (8 * t0 + g) ^ ((tig & 2) << 2);
                    red[kw][offset] = acc[nt][tid][0];
                    red[kw][offset ^ 8] = acc[nt][tid][1];
                }
            }
        }
        for (int idx = 0; idx < kEpiElems; ++idx) {
            const int erow = idx & (BM - 1);
            const int ecol = idx >> ((BM == 16) ? 4 : 3);
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const int addr = (BM == 16) ? (idx ^ ((ecol & 6) << 2)) : (idx ^ ((ecol & 4) << 1));
                const float s = fadd_ftz(
                    fadd_ftz(fadd_ftz(red[0][addr], red[4][addr]), fadd_ftz(red[2][addr], red[6][addr])),
                    fadd_ftz(fadd_ftz(red[1][addr], red[5][addr]), fadd_ftz(red[3][addr], red[7][addr])));
                y[std::size_t(ecol) * std::size_t(n_out) + std::size_t(row)] = s;
            }
        }
    }
}

// Cycle/thread-accurate CPU simulator of q8_0_soa_tc_exact_m16n8k16_multi_kernel<BM> (0-ULP bit-exact, T=5..8).
template<int BM>
void sim_q8_soa_tc_exact_m16n8k16_kernel(
    const uint8_t* soa0, float* y0, int n0,
    const uint8_t* soa1, float* y1, int n1,
    const uint8_t* soa2, float* y2, int n2,
    const uint8_t* xq, int n_in, int T) {
    static_assert(BM == 8 || BM == 16, "BM must be 8 or 16");
    constexpr int BN = 8;
    constexpr int kDxStride = BN + 2;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    constexpr int kEpiElems = BN * BM;
    const int b0 = cta_count(n0, BM);
    const int b1 = b0 + cta_count(n1, BM);
    const int total_blocks = b1 + cta_count(n2, BM);
    const int chunks = n_in >> 8;
    const int nb32 = chunks << 3;

    for (int bxi = 0; bxi < total_blocks; ++bxi) {
        const uint8_t* soa = soa0;
        float* y = y0;
        int n_out = n0;
        int m0 = bxi * BM;
        if (bxi >= b1) {
            soa = soa2; y = y2; n_out = n2; m0 = (bxi - b1) * BM;
        } else if (bxi >= b0) {
            soa = soa1; y = y1; n_out = n1; m0 = (bxi - b0) * BM;
        }
        const uint8_t* w_qs = soa;
        const uint8_t* w_d = soa + std::size_t(n_out) * std::size_t(n_in);
        const std::size_t qs_total = std::size_t(n_out) * std::size_t(n_in);
        const std::size_t d_total = std::size_t(n_out) * std::size_t(nb32) * 2u;

        int8_t swq[3][BM][272] = {};
        uint16_t sdw[3][BM][8] = {};
        int8_t sxq[3][BN][272] = {};
        uint16_t sdx[3][8][kDxStride] = {};
        float red[8][4][kEpiElems] = {};

        auto stage_w = [&](int chunk, int slot) {
            int q_hits[BM][16] = {};
            int d_hits[BM] = {};
            for (int tid = 0; tid < 256; ++tid) {
                if constexpr (BM == 16) {
                    const int wr = tid >> 4;
                    const int ws = tid & 15;
                    ++q_hits[wr][ws];
                    const int gr = m0 + wr;
                    int8_t* dst = &swq[slot][wr][ws * 16];
                    if (gr < n_out) {
                        const std::size_t off = std::size_t(gr) * std::size_t(n_in) + std::size_t(chunk) * 256u + std::size_t(ws) * 16u;
                        check(off + 16u <= qs_total, "soa tc exact stage_w qs zero OOB");
                        std::memcpy(dst, w_qs + off, 16);
                    } else {
                        std::memset(dst, 0, 16);
                    }
                    if (tid < 16) {
                        ++d_hits[tid];
                        const int gr_d = m0 + tid;
                        if (gr_d < n_out) {
                            const std::size_t doff = (std::size_t(gr_d) * std::size_t(nb32) + std::size_t(chunk) * 8u) * 2u;
                            check(doff + 16u <= d_total, "soa tc exact stage_w d zero OOB");
                            std::memcpy(sdw[slot][tid], w_d + doff, 16);
                        } else {
                            std::memset(sdw[slot][tid], 0, 16);
                        }
                    }
                } else {
                    if (tid < 128) {
                        const int wr = tid >> 4;
                        const int ws = tid & 15;
                        ++q_hits[wr][ws];
                        const int gr = m0 + wr;
                        int8_t* dst = &swq[slot][wr][ws * 16];
                        if (gr < n_out) {
                            const std::size_t off = std::size_t(gr) * std::size_t(n_in) + std::size_t(chunk) * 256u + std::size_t(ws) * 16u;
                            check(off + 16u <= qs_total, "soa tc exact BM=8 stage_w qs zero OOB");
                            std::memcpy(dst, w_qs + off, 16);
                        } else {
                            std::memset(dst, 0, 16);
                        }
                    } else if (tid < 136) {
                        const int dr = tid - 128;
                        ++d_hits[dr];
                        const int gr_d = m0 + dr;
                        if (gr_d < n_out) {
                            const std::size_t doff = (std::size_t(gr_d) * std::size_t(nb32) + std::size_t(chunk) * 8u) * 2u;
                            check(doff + 16u <= d_total, "soa tc exact BM=8 stage_w d zero OOB");
                            std::memcpy(sdw[slot][dr], w_d + doff, 16);
                        } else {
                            std::memset(sdw[slot][dr], 0, 16);
                        }
                    }
                }
            }
            for (int r = 0; r < BM; ++r) {
                check(d_hits[r] == 1, "soa tc exact stage_w d exact bijection");
                for (int s = 0; s < 16; ++s) check(q_hits[r][s] == 1, "soa tc exact stage_w qs exact bijection");
            }
        };

        auto zero_inactive_x = [&]() {
            for (int warp = 0; warp < 8; ++warp) {
                if (warp >= T) {
                    for (int s = 0; s < 3; ++s) {
                        std::memset(sxq[s][warp], 0, 256);
                        for (int b = 0; b < 8; ++b) sdx[s][b][warp] = 0u;
                    }
                }
            }
        };

        auto stage_x = [&](int chunk, int slot) {
            for (int warp = 0; warp < 8; ++warp) {
                if (warp < T) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int b = lane >> 2;
                        const int ql = lane & 3;
                        const uint8_t* blk = xq + (std::size_t(warp) * nb32 + chunk * 8 + b) * kBlockXBytes;
                        std::memcpy(&sxq[slot][warp][b * 32 + ql * 8], blk + 4 + ql * 8, 8);
                        if (ql == 0) sdx[slot][b][warp] = read_u16(blk);
                    }
                }
            }
        };

        auto advance_wc = [&](int& w, int& c) -> bool {
            if (c + 4 < chunks) { c += 4; return true; }
            ++w;
            if (w < 4 && w < chunks) { c = w; return true; }
            return false;
        };

        int w_pf = 0, c_pf = 0;
        const int c0 = c_pf;
        stage_w(c0, 0);
        bool pf_ok = advance_wc(w_pf, c_pf);
        const int c1 = pf_ok ? c_pf : -1;
        if (pf_ok) {
            stage_w(c1, 1);
            pf_ok = advance_wc(w_pf, c_pf);
        }
        zero_inactive_x();
        stage_x(c0, 0);
        if (c1 >= 0) stage_x(c1, 1);

        std::array<std::array<std::array<float, kNR>, 4>, 256> sum_w{};
        std::array<std::array<std::array<float, kNR>, 4>, 256> tmp_w{};

        auto eval_slot = [&](int slot) {
            for (int kw = 0; kw < 8; ++kw) {
                float sc[32][kNR] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const bool v0 = (m0 + g) < n_out;
                    const float dw0 = v0 ? f16_to_f32(sdw[slot][g][kw]) : 0.0f;
                    const float dx0 = f16_to_f32(sdx[slot][kw][2 * tig]);
                    const float dx1 = f16_to_f32(sdx[slot][kw][2 * tig + 1]);
                    sc[lane][0] = fmul_ftz(dw0, dx0);
                    sc[lane][1] = fmul_ftz(dw0, dx1);
                    if constexpr (BM == 16) {
                        const bool v1 = (m0 + 8 + g) < n_out;
                        const float dw1 = v1 ? f16_to_f32(sdw[slot][g + 8][kw]) : 0.0f;
                        sc[lane][2] = fmul_ftz(dw1, dx0);
                        sc[lane][3] = fmul_ftz(dw1, dx1);
                    }
                }
                for (int half = 0; half < 2; ++half) {
                    if constexpr (BM == 16) {
                        std::array<uint32_t, 32> a0_lo{}, a0_hi{}, a1_lo{}, a1_hi{}, b0{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int g = lane >> 2, tig = lane & 3;
                            const bool v0 = (m0 + g) < n_out;
                            const bool v1 = (m0 + 8 + g) < n_out;
                            const uint32_t a0 = v0 ? read_u32(reinterpret_cast<const uint8_t*>(&swq[slot][g][kw * 32 + half * 16 + tig * 4])) : 0u;
                            const uint32_t a1 = v1 ? read_u32(reinterpret_cast<const uint8_t*>(&swq[slot][g + 8][kw * 32 + half * 16 + tig * 4])) : 0u;
                            a0_lo[lane] = (tig < 2) ? a0 : 0u;
                            a0_hi[lane] = (tig >= 2) ? a0 : 0u;
                            a1_lo[lane] = (tig < 2) ? a1 : 0u;
                            a1_hi[lane] = (tig >= 2) ? a1 : 0u;
                            b0[lane] = read_u32(reinterpret_cast<const uint8_t*>(&sxq[slot][g][kw * 32 + half * 16 + tig * 4]));
                        }
                        std::array<std::array<int32_t, 4>, 32> d_lo{}, d_hi{};
                        ptx_mma_m16n8k16_z_warp(a0_lo, a1_lo, b0, d_lo);
                        ptx_mma_m16n8k16_z_warp(a0_hi, a1_hi, b0, d_hi);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = kw * 32 + lane;
                            for (int r = 0; r < 4; ++r) {
                                tmp_w[tid][half * 2 + 0][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_lo[lane][r]), tmp_w[tid][half * 2 + 0][r]);
                                tmp_w[tid][half * 2 + 1][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_hi[lane][r]), tmp_w[tid][half * 2 + 1][r]);
                            }
                        }
                    } else {
                        // BM == 8: single mma.m16n8k16 per 16-elem half (2x total per 32-elem Q8_0 block)
                        std::array<uint32_t, 32> a0_lo{}, a1_hi{}, b0{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int g = lane >> 2, tig = lane & 3;
                            const bool v0 = (m0 + g) < n_out;
                            const uint32_t a0 = v0 ? read_u32(reinterpret_cast<const uint8_t*>(&swq[slot][g][kw * 32 + half * 16 + tig * 4])) : 0u;
                            a0_lo[lane] = (tig < 2) ? a0 : 0u;
                            a1_hi[lane] = (tig >= 2) ? a0 : 0u;
                            b0[lane] = read_u32(reinterpret_cast<const uint8_t*>(&sxq[slot][g][kw * 32 + half * 16 + tig * 4]));
                        }
                        std::array<std::array<int32_t, 4>, 32> d{};
                        ptx_mma_m16n8k16_z_warp(a0_lo, a1_hi, b0, d);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = kw * 32 + lane;
                            tmp_w[tid][half * 2 + 0][0] = fma_ftz(sc[lane][0], i2f_small_cpu(d[lane][0]), tmp_w[tid][half * 2 + 0][0]);
                            tmp_w[tid][half * 2 + 0][1] = fma_ftz(sc[lane][1], i2f_small_cpu(d[lane][1]), tmp_w[tid][half * 2 + 0][1]);
                            tmp_w[tid][half * 2 + 1][0] = fma_ftz(sc[lane][0], i2f_small_cpu(d[lane][2]), tmp_w[tid][half * 2 + 1][0]);
                            tmp_w[tid][half * 2 + 1][1] = fma_ftz(sc[lane][1], i2f_small_cpu(d[lane][3]), tmp_w[tid][half * 2 + 1][1]);
                        }
                    }
                }
            }
        };

        int w_cur = 0, c_cur = 0, slot = 0;
        for (int step = 0; step < chunks; ++step) {
            if (pf_ok) {
                const int nslot = (slot == 0) ? 2 : (slot - 1);
                check(nslot != slot, "soa tc exact ring3 nslot != slot");
                stage_w(c_pf, nslot);
                stage_x(c_pf, nslot);
                pf_ok = advance_wc(w_pf, c_pf);
            }
            if (c_cur < 4) {
                for (int tid = 0; tid < 256; ++tid)
                    for (int t = 0; t < 4; ++t) tmp_w[tid][t].fill(0.0f);
            }
            eval_slot(slot);
            if (c_cur + 4 >= chunks) {
                for (int tid = 0; tid < 256; ++tid) {
                    for (int t = 0; t < 4; ++t) {
                        for (int r = 0; r < kNR; ++r) {
                            if (w_cur == 0) sum_w[tid][t][r] = tmp_w[tid][t][r];
                            else sum_w[tid][t][r] = fadd_ftz(sum_w[tid][t][r], tmp_w[tid][t][r]);
                        }
                    }
                }
            }
            (void) advance_wc(w_cur, c_cur);
            slot = (slot == 2) ? 0 : (slot + 1);
        }

        if (chunks < 4) {
            for (int tid = 0; tid < 256; ++tid)
                for (int t = 0; t < 4; ++t)
                    for (int r = 0; r < kNR; ++r) sum_w[tid][t][r] = fadd_ftz(sum_w[tid][t][r], 0.0f);
        }

        for (int tid = 0; tid < 256; ++tid) {
            const int kw = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int t0 = 2 * tig;
            if constexpr (BM == 16) {
                const int offset = (16 * t0 + g) ^ (tig << 3);
                for (int t = 0; t < 4; ++t) {
                    red[kw][t][offset] = sum_w[tid][t][0];
                    red[kw][t][offset ^ 16] = sum_w[tid][t][1];
                    red[kw][t][offset ^ 8] = sum_w[tid][t][2];
                    red[kw][t][offset ^ 24] = sum_w[tid][t][3];
                }
            } else {
                const int offset = (8 * t0 + g) ^ ((tig & 2) << 2);
                for (int t = 0; t < 4; ++t) {
                    red[kw][t][offset] = sum_w[tid][t][0];
                    red[kw][t][offset ^ 8] = sum_w[tid][t][1];
                }
            }
        }
        for (int tid = 0; tid < kEpiElems; ++tid) {
            const int erow = tid & (BM - 1);
            const int ecol = tid >> ((BM == 16) ? 4 : 3);
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const int addr = (BM == 16) ? (tid ^ ((ecol & 6) << 2)) : (tid ^ ((ecol & 4) << 1));
                float c[4];
                for (int t = 0; t < 4; ++t) {
                    c[t] = fadd_ftz(
                        fadd_ftz(fadd_ftz(red[0][t][addr], red[4][t][addr]), fadd_ftz(red[2][t][addr], red[6][t][addr])),
                        fadd_ftz(fadd_ftz(red[1][t][addr], red[5][t][addr]), fadd_ftz(red[3][t][addr], red[7][t][addr])));
                }
                y[std::size_t(ecol) * std::size_t(n_out) + std::size_t(row)] =
                    fadd_ftz(fadd_ftz(c[0], c[2]), fadd_ftz(c[1], c[3]));
            }
        }
    }
}

void sim_q8_soa_sm120_dispatch(
    int mode,
    const uint8_t* soa0, float* y0, int n0,
    const uint8_t* soa1, float* y1, int n1,
    const uint8_t* soa2, float* y2, int n2,
    const uint8_t* xq, int n_in, int ncols) {
    const std::size_t x_col_bytes = std::size_t(n_in / 32) * kBlockXBytes;
    const bool use_dp4a = (ncols <= 4) || (mode == 3 && ncols <= 8);
    const bool use_exact_tc = (mode == 1 && ncols >= 5 && ncols <= 8);
    if (use_dp4a) {
        for (int col0 = 0; col0 < ncols; col0 += 4) {
            const int rem = std::min(4, ncols - col0);
            const uint8_t* xq_col = xq + std::size_t(col0) * x_col_bytes;
            float* y0_col = y0 + std::size_t(col0) * std::size_t(n0);
            float* y1_col = (n1 > 0) ? (y1 + std::size_t(col0) * std::size_t(n1)) : nullptr;
            float* y2_col = (n2 > 0) ? (y2 + std::size_t(col0) * std::size_t(n2)) : nullptr;
            switch (rem) {
                case 1: sim_q8_soa_dp4a_multi_kernel<1>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in); break;
                case 2: sim_q8_soa_dp4a_multi_kernel<2>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in); break;
                case 3: sim_q8_soa_dp4a_multi_kernel<3>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in); break;
                default: sim_q8_soa_dp4a_multi_kernel<4>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in); break;
            }
        }
        return;
    }
    const bool bm8 = (n0 + n1 + n2) <= 2048;
    if (use_exact_tc) {
        if (bm8) sim_q8_soa_tc_exact_m16n8k16_kernel<8>(soa0, y0, n0, soa1, y1, n1, soa2, y2, n2, xq, n_in, ncols);
        else     sim_q8_soa_tc_exact_m16n8k16_kernel<16>(soa0, y0, n0, soa1, y1, n1, soa2, y2, n2, xq, n_in, ncols);
        return;
    }
    for (int col0 = 0; col0 < ncols; col0 += 32) {
        const int rem = std::min(32, ncols - col0);
        const uint8_t* xq_col = xq + std::size_t(col0) * x_col_bytes;
        float* y0_col = y0 + std::size_t(col0) * std::size_t(n0);
        float* y1_col = (n1 > 0) ? (y1 + std::size_t(col0) * std::size_t(n1)) : nullptr;
        float* y2_col = (n2 > 0) ? (y2 + std::size_t(col0) * std::size_t(n2)) : nullptr;
        if (rem <= 8) {
            if (bm8) sim_q8_soa_tc_m16n8k32_kernel<8, 1>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in, rem);
            else     sim_q8_soa_tc_m16n8k32_kernel<16, 1>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in, rem);
        } else if (rem <= 16) {
            if (bm8) sim_q8_soa_tc_m16n8k32_kernel<8, 2>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in, rem);
            else     sim_q8_soa_tc_m16n8k32_kernel<16, 2>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in, rem);
        } else {
            if (bm8) sim_q8_soa_tc_m16n8k32_kernel<8, 4>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in, rem);
            else     sim_q8_soa_tc_m16n8k32_kernel<16, 4>(soa0, y0_col, n0, soa1, y1_col, n1, soa2, y2_col, n2, xq_col, n_in, rem);
        }
    }
}

void test_q8_soa_sm120() {
    // 10a. Env parser, shexp exclusion, shape eligibility, and 16B qs/d plane alignment
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    check(parse_q8_soa_sm120_mode_mirror("1") == 0, "non-CUDA q8_soa_sm120 mode=1 must be 0");
    check(parse_q8_soa_sm120_mode_mirror("2") == 0, "non-CUDA q8_soa_sm120 mode=2 must be 0");
    check(parse_q8_soa_sm120_mode_mirror("3") == 0, "non-CUDA q8_soa_sm120 mode=3 must be 0");
#else
    check(parse_q8_soa_sm120_mode_mirror(nullptr) == 0, "q8_soa_sm120 nullptr -> 0");
    check(parse_q8_soa_sm120_mode_mirror("") == 0, "q8_soa_sm120 empty -> 0");
    check(parse_q8_soa_sm120_mode_mirror("0") == 0, "q8_soa_sm120 \"0\" -> 0");
    check(parse_q8_soa_sm120_mode_mirror("1") == 1, "q8_soa_sm120 \"1\" -> 1");
    check(parse_q8_soa_sm120_mode_mirror("2") == 2, "q8_soa_sm120 \"2\" -> 2");
    check(parse_q8_soa_sm120_mode_mirror("3") == 3, "q8_soa_sm120 \"3\" -> 3");
    check(parse_q8_soa_sm120_mode_mirror("4") == 0, "q8_soa_sm120 \"4\" rejected");
    check(parse_q8_soa_sm120_mode_mirror("1x") == 0, "q8_soa_sm120 \"1x\" rejected");
#endif

    // shexp exclusion for moe_sh9_q4 compatibility
    check(q8_soa_sm120_is_shexp_mirror("blk.0.ffn_gate_shexp.weight"), "shexp gate excluded");
    check(q8_soa_sm120_is_shexp_mirror("blk.17.ffn_up_shexp.weight"), "shexp up excluded");
    check(q8_soa_sm120_is_shexp_mirror("blk.39.ffn_down_shexp.weight"), "shexp down excluded");
    check(!q8_soa_sm120_is_shexp_mirror("blk.0.attn_qkv.weight"), "attn_qkv included");
    check(!q8_soa_sm120_is_shexp_mirror("blk.0.attn_gate.weight"), "attn_gate included");
    check(!q8_soa_sm120_is_shexp_mirror("blk.0.ssm_out.weight"), "ssm_out included");
    check(!q8_soa_sm120_is_shexp_mirror("blk.3.attn_q.weight"), "attn_q included");
    check(!q8_soa_sm120_is_shexp_mirror("blk.3.attn_k.weight"), "attn_k included");
    check(!q8_soa_sm120_is_shexp_mirror("blk.3.attn_v.weight"), "attn_v included");
    check(!q8_soa_sm120_is_shexp_mirror("blk.3.attn_output.weight"), "attn_output included");

    // Shape eligibility + 16B qs and d plane alignment proofs across all q4_lite + DFlash2 shapes
    check(!q8_soa_sm120_shape_eligible_mirror(256, 512), "n_in=256 rejected");
    check(!q8_soa_sm120_shape_eligible_mirror(512, 256), "n_out=256 rejected");
    check(!q8_soa_sm120_shape_eligible_mirror(640, 2048), "n_in%256!=0 rejected");
    const std::pair<int, int> eligible_shapes[] = {
        {512, 512}, {768, 513}, {2048, 512}, {2048, 2048}, {2048, 4096},
        {2048, 8192}, {4096, 2048}, {8192, 512}, {2048, 106299}
    };
    for (auto [n_in, n_out] : eligible_shapes) {
        check(q8_soa_sm120_shape_eligible_mirror(n_in, n_out), "eligible q4_lite/DFlash2 shape accepted");
        const std::size_t qs_bytes = std::size_t(n_out) * std::size_t(n_in);
        const std::size_t d_row_bytes = std::size_t(n_in / 32) * 2u;
        check((qs_bytes % 16u) == 0u && (qs_bytes % 256u) == 0u, "d plane starts at 16B/256B aligned offset");
        check((std::size_t(n_in) % 16u) == 0u && (d_row_bytes % 16u) == 0u, "every qs and d row is 16B aligned");
    }

    // 10b. Bank-conflict & SMEM budget proofs for SoA TC exact (<= 32 KiB) & m16n8k32 (<= 48 KiB) kernels
    for (int bm : {8, 16}) {
        const std::size_t exact_st_bytes = 3u * std::size_t(bm) * 272u +
                                           3u * std::size_t(bm) * 8u * 2u +
                                           3u * 8u * 272u +
                                           3u * 8u * 10u * 2u;
        const std::size_t exact_red_bytes = 8u * 4u * 8u * std::size_t(bm) * 4u;
        check(exact_st_bytes <= 32768u && exact_red_bytes <= exact_st_bytes,
              "soa tc exact m16n8k16 SMEM fits <= 32 KiB (13.6 / 20.3 KiB)");
        for (int nt : {1, 2, 4}) {
            const int bn = nt * 8;
            const int dx_stride = bn + 2;
            const std::size_t st_bytes = 3u * std::size_t(bm) * 272u +
                                         3u * std::size_t(bm) * 8u * 2u +
                                         3u * std::size_t(bn) * 272u +
                                         3u * 8u * std::size_t(dx_stride) * 2u;
            const std::size_t red_bytes = 8u * std::size_t(bn) * std::size_t(bm) * 4u;
            check(st_bytes <= 49152u && red_bytes <= st_bytes, "soa tc SMEM fits <= 48 KiB");
        }
    }
    for (int kw = 0; kw < 8; ++kw) {
        for (int half = 0; half < 2; ++half) {
            std::array<int, 32> wb{};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2, tig = lane & 3;
                const int word = g * (272 / 4) + kw * 8 + half * 4 + tig;
                ++wb[word & 31];
            }
            for (int b = 0; b < 32; ++b) check(wb[b] == 1, "soa tc swq LDS.32 0-way bank conflict");
        }
        // sdw[slot][g][kw]: 8 distinct g values hit 8 distinct banks (4-lane broadcast per g)
        std::array<int, 32> db{};
        for (int g = 0; g < 8; ++g) {
            const int byte_off = (g * 8 + kw) * 2;
            ++db[(byte_off / 4) & 31];
        }
        for (int b = 0; b < 32; ++b) check(db[b] <= 1, "soa tc sdw 0-way bank conflict across g=0..7");
    }

    // 10c. Lossless in-place SoA repack bit-exact round-trip check across full q4_lite shapes + odd n_out
    std::mt19937 rng(2026122310u);
    for (auto [n_in, n_out] : std::vector<std::pair<int, int>>{
             {2048, 8192}, {2048, 4096}, {4096, 2048}, {2048, 512}, {2048, 2048}, {512, 513}}) {
        const auto raw = make_random_q8_0(rng, n_out, n_in);
        std::vector<uint8_t> buf = raw;  // simulate in-place overwrite of the same byte allocation (+0 B VRAM)
        std::vector<uint8_t> tmp(buf.size());
        pack_q8_0_soa_host_mirror(buf.data(), tmp.data(), n_in, n_out);
        std::memcpy(buf.data(), tmp.data(), buf.size());
        std::vector<uint8_t> roundtrip(buf.size());
        unpack_q8_0_soa_host_mirror(buf.data(), roundtrip.data(), n_in, n_out);
        check(std::memcmp(raw.data(), roundtrip.data(), raw.size()) == 0,
              "in-place Q8_0 SoA repack lossless bit-exact round-trip");
    }

    // 10d. 0-ULP dp4a (T=1..4 & mode=3 T=1..8) + 0-ULP SoA exact m16n8k16 (mode=1 T=5..8, BOTH BM=8 & BM=16)
    //      across n_in=512, 768 (chunks<4), 2048, 4096, 8192 + odd 3-matrix n0=19, n1=13, n2=7
    for (int n_in : {512, 768, 2048, 4096, 8192}) {
        const int n0 = 19, n1 = 13, n2 = 7;
        const auto xq8 = make_random_q8_1(rng, 8, n_in);
        const auto r0w = make_random_q8_0(rng, n0, n_in);
        const auto r1w = make_random_q8_0(rng, n1, n_in);
        const auto r2w = make_random_q8_0(rng, n2, n_in);
        std::vector<uint8_t> s0w(r0w.size()), s1w(r1w.size()), s2w(r2w.size());
        pack_q8_0_soa_host_mirror(r0w.data(), s0w.data(), n_in, n0);
        pack_q8_0_soa_host_mirror(r1w.data(), s1w.data(), n_in, n1);
        pack_q8_0_soa_host_mirror(r2w.data(), s2w.data(), n_in, n2);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
            if (n_in == 8192 && T != 1 && T != 4 && T != 5 && T != 8) continue;
            std::vector<float> ref0(std::size_t(T) * n0), ref1(std::size_t(T) * n1), ref2(std::size_t(T) * n2);
            ref_stock_q8_0_mmvq(r0w.data(), xq8.data(), ref0.data(), n_in, n0, T);
            ref_stock_q8_0_mmvq(r1w.data(), xq8.data(), ref1.data(), n_in, n1, T);
            ref_stock_q8_0_mmvq(r2w.data(), xq8.data(), ref2.data(), n_in, n2, T);

            // mode=1: T=1..4 dp4a, T=5..8 SoA exact m16n8k16 -> 100% 0-ULP across ALL T=1..8!
            std::vector<float> o0(ref0.size()), o1(ref1.size()), o2(ref2.size());
            sim_q8_soa_sm120_dispatch(1, s0w.data(), o0.data(), n0, s1w.data(), o1.data(), n1,
                                      s2w.data(), o2.data(), n2, xq8.data(), n_in, T);
            check(std::memcmp(ref0.data(), o0.data(), ref0.size() * sizeof(float)) == 0 &&
                  std::memcmp(ref1.data(), o1.data(), ref1.size() * sizeof(float)) == 0 &&
                  std::memcmp(ref2.data(), o2.data(), ref2.size() * sizeof(float)) == 0,
                  "q8_soa_sm120 mode=1 3-matrix T=1..8 0-ULP bit-exact parity (memcmp == 0)");

            if (T >= 5) {
                // Explicitly test BOTH BM=8 and BM=16 exact m16n8k16 kernels at T=5,6,7,8
                std::vector<float> e0a(ref0.size()), e1a(ref1.size()), e2a(ref2.size());
                std::vector<float> e0b(ref0.size()), e1b(ref1.size()), e2b(ref2.size());
                sim_q8_soa_tc_exact_m16n8k16_kernel<8>(s0w.data(), e0a.data(), n0, s1w.data(), e1a.data(), n1,
                                                       s2w.data(), e2a.data(), n2, xq8.data(), n_in, T);
                sim_q8_soa_tc_exact_m16n8k16_kernel<16>(s0w.data(), e0b.data(), n0, s1w.data(), e1b.data(), n1,
                                                        s2w.data(), e2b.data(), n2, xq8.data(), n_in, T);
                check(std::memcmp(ref0.data(), e0a.data(), ref0.size() * sizeof(float)) == 0 &&
                      std::memcmp(ref1.data(), e1a.data(), ref1.size() * sizeof(float)) == 0 &&
                      std::memcmp(ref2.data(), e2a.data(), ref2.size() * sizeof(float)) == 0,
                      "q8_soa_tc_exact_m16n8k16<8> 3-matrix T=5..8 bit_diff == 0");
                check(std::memcmp(ref0.data(), e0b.data(), ref0.size() * sizeof(float)) == 0 &&
                      std::memcmp(ref1.data(), e1b.data(), ref1.size() * sizeof(float)) == 0 &&
                      std::memcmp(ref2.data(), e2b.data(), ref2.size() * sizeof(float)) == 0,
                      "q8_soa_tc_exact_m16n8k16<16> 3-matrix T=5..8 bit_diff == 0");

                // mode=3 ablation: dp4a for T=5..8 -> also 0-ULP bit-exact
                std::vector<float> d0(ref0.size()), d1(ref1.size()), d2(ref2.size());
                sim_q8_soa_sm120_dispatch(3, s0w.data(), d0.data(), n0, s1w.data(), d1.data(), n1,
                                          s2w.data(), d2.data(), n2, xq8.data(), n_in, T);
                check(std::memcmp(ref0.data(), d0.data(), ref0.size() * sizeof(float)) == 0 &&
                      std::memcmp(ref1.data(), d1.data(), ref1.size() * sizeof(float)) == 0 &&
                      std::memcmp(ref2.data(), d2.data(), ref2.size() * sizeof(float)) == 0,
                      "q8_soa_sm120 mode=3 dp4a T=5..8 bit_diff == 0");
            }
        }
    }

    // 10e. All 4 q4_lite shapes (1/2/3-matrix) across T = 1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 48, 64:
    //      - Verify mode=1 T=1..8 bit_diff == 0 (memcmp == 0, 0-ULP bit-exact!) for BOTH BM=8 and BM=16
    //      - Verify mode=1 T=9..64 rel_err < 1e-6 vs exact stock & FP64, AND bitwise equal to raw-block m16n8k32
    //      - Verify mode=2 ablation: T=1..4 bit_diff == 0 (dp4a), T=5..8 rel_err < 1e-6 (m16n8k32)
    const int all_Ts[] = {1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 48, 64};
    struct ShapeCase {
        const char* name;
        int n_in;
        int n0, n1, n2;
    };
    const ShapeCase q4_lite_topologies[] = {
        {"GDN qkv+gate (2048->8192+4096 slice)",   2048, 32, 16, 0},
        {"GDN/QSA out  (4096->2048 slice)",        4096, 24, 0,  0},
        {"QSA q+k+v    (2048->8192+512+512 slice)",2048, 32, 16, 16},
        {"Dense square (2048->2048 slice)",        2048, 24, 0,  0},
    };
    double worst_tc_l2 = 0.0, worst_tc_inf = 0.0;
    int m16n8k32_t58_bit_diffs = 0;
    for (const auto& sc : q4_lite_topologies) {
        const auto xq64 = make_random_q8_1(rng, 64, sc.n_in);
        const auto r0 = make_random_q8_0(rng, sc.n0, sc.n_in);
        std::vector<uint8_t> s0(r0.size());
        pack_q8_0_soa_host_mirror(r0.data(), s0.data(), sc.n_in, sc.n0);
        std::vector<uint8_t> r1, s1, r2, s2;
        if (sc.n1 > 0) {
            r1 = make_random_q8_0(rng, sc.n1, sc.n_in);
            s1.resize(r1.size());
            pack_q8_0_soa_host_mirror(r1.data(), s1.data(), sc.n_in, sc.n1);
        }
        if (sc.n2 > 0) {
            r2 = make_random_q8_0(rng, sc.n2, sc.n_in);
            s2.resize(r2.size());
            pack_q8_0_soa_host_mirror(r2.data(), s2.data(), sc.n_in, sc.n2);
        }
        for (int T : all_Ts) {
            std::vector<float> ref0(std::size_t(T) * sc.n0), out0(ref0.size()), raw_tc0(ref0.size());
            std::vector<double> fp64_0(ref0.size());
            ref_stock_q8_0_mmvq(r0.data(), xq64.data(), ref0.data(), sc.n_in, sc.n0, T);
            ref_fp64_q8_0_mmvq(r0.data(), xq64.data(), fp64_0.data(), sc.n_in, sc.n0, T);

            std::vector<float> ref1(std::size_t(T) * sc.n1), out1(ref1.size()), raw_tc1(ref1.size());
            std::vector<double> fp64_1(ref1.size());
            if (sc.n1 > 0) {
                ref_stock_q8_0_mmvq(r1.data(), xq64.data(), ref1.data(), sc.n_in, sc.n1, T);
                ref_fp64_q8_0_mmvq(r1.data(), xq64.data(), fp64_1.data(), sc.n_in, sc.n1, T);
            }
            std::vector<float> ref2(std::size_t(T) * sc.n2), out2(ref2.size()), raw_tc2(ref2.size());
            std::vector<double> fp64_2(ref2.size());
            if (sc.n2 > 0) {
                ref_stock_q8_0_mmvq(r2.data(), xq64.data(), ref2.data(), sc.n_in, sc.n2, T);
                ref_fp64_q8_0_mmvq(r2.data(), xq64.data(), fp64_2.data(), sc.n_in, sc.n2, T);
            }

            // Mode 1 (primary): T=1..4 -> 0-ULP dp4a; T=5..8 -> 0-ULP SoA m16n8k16; T=9..64 -> m16n8k32 TC
            sim_q8_soa_sm120_dispatch(
                1, s0.data(), out0.data(), sc.n0,
                sc.n1 > 0 ? s1.data() : nullptr, sc.n1 > 0 ? out1.data() : nullptr, sc.n1,
                sc.n2 > 0 ? s2.data() : nullptr, sc.n2 > 0 ? out2.data() : nullptr, sc.n2,
                xq64.data(), sc.n_in, T);

            if (T <= 8) {
                check(std::memcmp(ref0.data(), out0.data(), ref0.size() * sizeof(float)) == 0,
                      "q8_soa_sm120 mode=1 T=1..8 mat0 bit_diff == 0 (memcmp == 0)");
                if (sc.n1 > 0) check(std::memcmp(ref1.data(), out1.data(), ref1.size() * sizeof(float)) == 0,
                                     "q8_soa_sm120 mode=1 T=1..8 mat1 bit_diff == 0 (memcmp == 0)");
                if (sc.n2 > 0) check(std::memcmp(ref2.data(), out2.data(), ref2.size() * sizeof(float)) == 0,
                                     "q8_soa_sm120 mode=1 T=1..8 mat2 bit_diff == 0 (memcmp == 0)");

                if (T >= 5) {
                    // Explicitly verify BM=16 as well (slices have total_out <= 2048 -> mode=1 ran BM=8)
                    std::vector<float> b16_0(ref0.size()), b16_1(ref1.size()), b16_2(ref2.size());
                    sim_q8_soa_tc_exact_m16n8k16_kernel<16>(
                        s0.data(), b16_0.data(), sc.n0,
                        sc.n1 > 0 ? s1.data() : nullptr, sc.n1 > 0 ? b16_1.data() : nullptr, sc.n1,
                        sc.n2 > 0 ? s2.data() : nullptr, sc.n2 > 0 ? b16_2.data() : nullptr, sc.n2,
                        xq64.data(), sc.n_in, T);
                    check(std::memcmp(ref0.data(), b16_0.data(), ref0.size() * sizeof(float)) == 0,
                          "q8_soa_tc_exact_m16n8k16<16> q4_lite T=5..8 mat0 memcmp == 0");
                    if (sc.n1 > 0) check(std::memcmp(ref1.data(), b16_1.data(), ref1.size() * sizeof(float)) == 0,
                                         "q8_soa_tc_exact_m16n8k16<16> q4_lite T=5..8 mat1 memcmp == 0");
                    if (sc.n2 > 0) check(std::memcmp(ref2.data(), b16_2.data(), ref2.size() * sizeof(float)) == 0,
                                         "q8_soa_tc_exact_m16n8k16<16> q4_lite T=5..8 mat2 memcmp == 0");

                    // Mode 2 ablation: T=5..8 runs m16n8k32 -> verify rel_err < 1e-6 AND record bit divergence vs exact
                    std::vector<float> m2_0(ref0.size()), m2_1(ref1.size()), m2_2(ref2.size());
                    sim_q8_soa_sm120_dispatch(
                        2, s0.data(), m2_0.data(), sc.n0,
                        sc.n1 > 0 ? s1.data() : nullptr, sc.n1 > 0 ? m2_1.data() : nullptr, sc.n1,
                        sc.n2 > 0 ? s2.data() : nullptr, sc.n2 > 0 ? m2_2.data() : nullptr, sc.n2,
                        xq64.data(), sc.n_in, T);
                    if (!vec_bit_equal(ref0, m2_0)) ++m16n8k32_t58_bit_diffs;
                    check(measure_op_error(m2_0, fp64_0).rel_l2 < 1e-6, "q8_soa_sm120 mode=2 T=5..8 rel_err < 1e-6");
                    if (sc.n1 > 0) check(measure_op_error(m2_1, fp64_1).rel_l2 < 1e-6, "q8_soa_sm120 mode=2 T=5..8 mat1 rel_err < 1e-6");
                    if (sc.n2 > 0) check(measure_op_error(m2_2, fp64_2).rel_l2 < 1e-6, "q8_soa_sm120 mode=2 T=5..8 mat2 rel_err < 1e-6");
                } else {
                    // Mode 2 ablation: T=1..4 runs 0-ULP dp4a too
                    std::vector<float> m2_0(ref0.size()), m2_1(ref1.size()), m2_2(ref2.size());
                    sim_q8_soa_sm120_dispatch(
                        2, s0.data(), m2_0.data(), sc.n0,
                        sc.n1 > 0 ? s1.data() : nullptr, sc.n1 > 0 ? m2_1.data() : nullptr, sc.n1,
                        sc.n2 > 0 ? s2.data() : nullptr, sc.n2 > 0 ? m2_2.data() : nullptr, sc.n2,
                        xq64.data(), sc.n_in, T);
                    check(std::memcmp(ref0.data(), m2_0.data(), ref0.size() * sizeof(float)) == 0,
                          "q8_soa_sm120 mode=2 T=1..4 mat0 dp4a bit_diff == 0");
                    if (sc.n1 > 0) check(std::memcmp(ref1.data(), m2_1.data(), ref1.size() * sizeof(float)) == 0,
                                         "q8_soa_sm120 mode=2 T=1..4 mat1 dp4a bit_diff == 0");
                    if (sc.n2 > 0) check(std::memcmp(ref2.data(), m2_2.data(), ref2.size() * sizeof(float)) == 0,
                                         "q8_soa_sm120 mode=2 T=1..4 mat2 dp4a bit_diff == 0");
                }
            } else {
                // T = 9..64: verify SoA m16n8k32 is bit-exact to raw-block m16n8k32 AND rel_err < 1e-6 vs stock & FP64!
                sim_q8_tc_op_m16n8k32_dispatch<16>(
                    r0.data(), raw_tc0.data(), sc.n0,
                    sc.n1 > 0 ? r1.data() : nullptr, sc.n1 > 0 ? raw_tc1.data() : nullptr, sc.n1,
                    sc.n2 > 0 ? r2.data() : nullptr, sc.n2 > 0 ? raw_tc2.data() : nullptr, sc.n2,
                    xq64.data(), sc.n_in, T);
                check(vec_bit_equal(out0, raw_tc0), "q8_soa_tc mat0 bitwise equal to raw-block m16n8k32");
                if (sc.n1 > 0) check(vec_bit_equal(out1, raw_tc1), "q8_soa_tc mat1 bitwise equal to raw-block m16n8k32");
                if (sc.n2 > 0) check(vec_bit_equal(out2, raw_tc2), "q8_soa_tc mat2 bitwise equal to raw-block m16n8k32");

                auto chk_op = [&](const std::vector<float>& got, const std::vector<float>& rs,
                                  const std::vector<double>& r64) {
                    const OpErrStats e64 = measure_op_error(got, r64);
                    const OpErrStats est = measure_op_error(got, rs);
                    worst_tc_l2 = std::max(worst_tc_l2, std::max(e64.rel_l2, est.rel_l2));
                    worst_tc_inf = std::max(worst_tc_inf, std::max(e64.max_rel_inf, est.max_rel_inf));
                    check(e64.rel_l2 < 1e-6 && e64.max_rel_inf < 1e-6, "q8_soa_tc vs FP64 rel_err < 1e-6");
                    check(est.rel_l2 < 1e-6 && est.max_rel_inf < 1e-6, "q8_soa_tc vs exact stock rel_err < 1e-6");
                };
                chk_op(out0, ref0, fp64_0);
                if (sc.n1 > 0) chk_op(out1, ref1, fp64_1);
                if (sc.n2 > 0) chk_op(out2, ref2, fp64_2);
            }
        }
    }
    check(m16n8k32_t58_bit_diffs > 0, "negative control: mode=2 m16n8k32 diverges at T=5..8 while mode=1 is 0-ULP");

    // 10f. Full-width n_out=512 (attn_k/attn_v) verification across T=4 (dp4a) and T=5..8 (exact BM=8 & BM=16)
    {
        const int n_in = 2048;
        const auto xq8 = make_random_q8_1(rng, 8, n_in);
        const auto r512 = make_random_q8_0(rng, 512, n_in);
        std::vector<uint8_t> s512(r512.size());
        pack_q8_0_soa_host_mirror(r512.data(), s512.data(), n_in, 512);
        std::vector<float> ref_d(4u * 512u), out_d(4u * 512u);
        ref_stock_q8_0_mmvq(r512.data(), xq8.data(), ref_d.data(), n_in, 512, 4);
        sim_q8_soa_sm120_dispatch(1, s512.data(), out_d.data(), 512, nullptr, nullptr, 0, nullptr, nullptr, 0, xq8.data(), n_in, 4);
        check(std::memcmp(ref_d.data(), out_d.data(), ref_d.size() * sizeof(float)) == 0,
              "full n_out=512 (attn_k/attn_v) T=4 0-ULP bit-exact");

        for (int T : {5, 6, 7, 8}) {
            std::vector<float> ref_t(std::size_t(T) * 512u), out_bm8(ref_t.size()), out_bm16(ref_t.size());
            ref_stock_q8_0_mmvq(r512.data(), xq8.data(), ref_t.data(), n_in, 512, T);
            sim_q8_soa_tc_exact_m16n8k16_kernel<8>(s512.data(), out_bm8.data(), 512, nullptr, nullptr, 0, nullptr, nullptr, 0, xq8.data(), n_in, T);
            sim_q8_soa_tc_exact_m16n8k16_kernel<16>(s512.data(), out_bm16.data(), 512, nullptr, nullptr, 0, nullptr, nullptr, 0, xq8.data(), n_in, T);
            check(std::memcmp(ref_t.data(), out_bm8.data(), ref_t.size() * sizeof(float)) == 0,
                  "full n_out=512 SoA exact m16n8k16 BM=8 T=5..8 memcmp == 0");
            check(std::memcmp(ref_t.data(), out_bm16.data(), ref_t.size() * sizeof(float)) == 0,
                  "full n_out=512 SoA exact m16n8k16 BM=16 T=5..8 memcmp == 0");
        }

        std::vector<float> ref_t8(8u * 512u), op_bm8(8u * 512u), op_bm16(8u * 512u);
        ref_stock_q8_0_mmvq(r512.data(), xq8.data(), ref_t8.data(), n_in, 512, 8);
        sim_q8_soa_tc_m16n8k32_kernel<8, 1>(s512.data(), op_bm8.data(), 512, nullptr, nullptr, 0, nullptr, nullptr, 0, xq8.data(), n_in, 8);
        sim_q8_soa_tc_m16n8k32_kernel<16, 1>(s512.data(), op_bm16.data(), 512, nullptr, nullptr, 0, nullptr, nullptr, 0, xq8.data(), n_in, 8);
        check(vec_bit_equal(op_bm8, op_bm16), "full n_out=512 SoA m16n8k32 BM=8 vs BM=16 bitwise identical");
        check(measure_op_error(op_bm8, ref_t8).rel_l2 < 1e-6, "full n_out=512 SoA m16n8k32 T=8 rel_err < 1e-6");
    }

    // 10g. Adversarial signed-zero (-0.0f) and max-int8 (-128 * -128) saturation check
    //      across n_in=512, 768 (chunks<4) and 1024 (chunks==4) for BOTH dp4a (T=4) & exact m16n8k16 (T=5,8, BM=8 & 16)
    for (int n_in : {512, 768, 1024}) {
        const int n_out = 17;
        const int nb = n_in / 32;
        std::vector<uint8_t> w_zero(std::size_t(n_out) * nb * kBlockWBytes, 0);
        std::vector<uint8_t> x_zero(8u * nb * kBlockXBytes, 0);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = w_zero.data() + (std::size_t(r) * nb + b) * kBlockWBytes;
                write_u16(blk, (r & 1) ? 0x8000u : f32_to_f16_rn(-1.0f));  // -0.0f or -1.0f
                std::memset(blk + 2, (r & 1) ? 0x00u : 0x80u, 32);         // 0 or -128
            }
        }
        for (int c = 0; c < 8; ++c) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = x_zero.data() + (std::size_t(c) * nb + b) * kBlockXBytes;
                write_u16(blk, (c & 1) ? 0x8000u : f32_to_f16_rn(1.0f));
                std::memset(blk + 4, (c & 1) ? 0x00u : 0x80u, 32);         // 0 or -128
            }
        }
        std::vector<uint8_t> soa_z(w_zero.size());
        pack_q8_0_soa_host_mirror(w_zero.data(), soa_z.data(), n_in, n_out);

        for (int T : {4, 5, 8}) {
            std::vector<float> ref(std::size_t(T) * n_out), got(ref.size());
            ref_stock_q8_0_mmvq(w_zero.data(), x_zero.data(), ref.data(), n_in, n_out, T);
            sim_q8_soa_sm120_dispatch(1, soa_z.data(), got.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0, x_zero.data(), n_in, T);
            check(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0,
                  "q8_soa_sm120 mode=1 adversarial signed-zero & -128*-128 memcmp == 0");
            if (T >= 5) {
                std::vector<float> got16(ref.size());
                sim_q8_soa_tc_exact_m16n8k16_kernel<16>(soa_z.data(), got16.data(), n_out, nullptr, nullptr, 0, nullptr, nullptr, 0, x_zero.data(), n_in, T);
                check(std::memcmp(ref.data(), got16.data(), ref.size() * sizeof(float)) == 0,
                      "q8_soa_tc_exact_m16n8k16<16> adversarial signed-zero & -128*-128 memcmp == 0");
            }
        }
    }

    std::printf("  q8_soa_sm120 parity: mode=1 T=1..8 bit_diff=0 (0-ULP: dp4a T=1..4 + SoA m16n8k16 T=5..8), T=9..64 m16n8k32 worst(l2=%.3e inf=%.3e)\n",
                worst_tc_l2, worst_tc_inf);
}

// ---------------------------------------------------------------------------
// Test 8: STRATA_Q8_TC_V2_RING3 (zero-div staging, transposed half2 dx,
//         3-stage single-barrier ring, odd n_out OOB check, 0-ULP parity)
// ---------------------------------------------------------------------------
template<int BM, int TW>
void sim_q8_tc_v2_ring3_kernel(
    const uint8_t* w0, float* y0, int n0,
    const uint8_t* w1, float* y1, int n1,
    const uint8_t* w2, float* y2, int n2,
    const uint8_t* xq, int n_in, int T) {
    using L = Layout<BM, TW>;
    constexpr int BN = L::kTileCols;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    const int b0 = cta_count(n0, BM);
    const int b1 = b0 + cta_count(n1, BM);
    const int total_blocks = b1 + cta_count(n2, BM);
    const int chunks = n_in / kSubChunkElems;
    const int nb32 = chunks * 8;
    const std::size_t w_rbytes = std::size_t(chunks) * kSubChunkWBytes;

    for (int bxi = 0; bxi < total_blocks; ++bxi) {
        const uint8_t* weights = w0;
        float* y = y0;
        int n_out = n0;
        int m0 = bxi * BM;
        if (bxi >= b1) {
            weights = w2; y = y2; n_out = n2; m0 = (bxi - b1) * BM;
        } else if (bxi >= b0) {
            weights = w1; y = y1; n_out = n1; m0 = (bxi - b0) * BM;
        }
        const std::size_t w_total_bytes = std::size_t(n_out) * w_rbytes;

        uint8_t sw[3][BM][272] = {};
        int8_t sxq[3][BN][272] = {};
        uint16_t sdx[3][8][BN] = {};
        float red[8][4][BN][BM] = {};

        auto stage_w = [&](int chunk, int slot) {
            int hits[BM][17] = {};
            for (int tid = 0; tid < L::kThreads; ++tid) {
                auto copy_seg = [&](int wr, int ws) {
                    check(wr >= 0 && wr < BM && ws >= 0 && ws < 17, "ring3 stage_w coords in bounds");
                    ++hits[wr][ws];
                    const int gr = m0 + wr;
                    uint8_t* dst = &sw[slot][wr][ws * 16];
                    if (gr < n_out) {
                        const std::size_t off = std::size_t(gr) * w_rbytes + std::size_t(chunk) * 272u + std::size_t(ws) * 16u;
                        check(off + 16u <= w_total_bytes, "ring3 stage_w zero OOB");
                        std::memcpy(dst, weights + off, 16);
                    } else {
                        std::memset(dst, 0, 16);
                    }
                };
                if constexpr (BM == 16 && TW == 1) {
                    copy_seg(tid >> 4, tid & 15);
                    if (tid < 16) copy_seg(tid, 16);
                } else if constexpr (BM == 16 && TW == 2) {
                    if (tid < 272) copy_seg(tid >= 256 ? (tid - 256) : (tid >> 4), tid >= 256 ? 16 : (tid & 15));
                } else {
                    if (tid < 136) copy_seg(tid >= 128 ? (tid - 128) : (tid >> 4), tid >= 128 ? 16 : (tid & 15));
                }
            }
            for (int r = 0; r < BM; ++r)
                for (int s = 0; s < 17; ++s) check(hits[r][s] == 1, "ring3 stage_w exact bijection");
        };

        auto stage_x = [&](int chunk, int slot) {
            constexpr int kWarps = L::kThreads / 32;
            for (int warp = 0; warp < kWarps; ++warp) {
                const int tk = warp;
                for (int lane = 0; lane < 32; ++lane) {
                    const int b = lane >> 2;
                    const int ql = lane & 3;
                    if (tk < T) {
                        const uint8_t* blk = xq + (std::size_t(tk) * nb32 + chunk * 8 + b) * kBlockXBytes;
                        std::memcpy(&sxq[slot][tk][b * 32 + ql * 8], blk + 4 + ql * 8, 8);
                        if (ql == 0) sdx[slot][b][tk] = read_u16(blk);
                    } else {
                        std::memset(&sxq[slot][tk][b * 32 + ql * 8], 0, 8);
                        if (ql == 0) sdx[slot][b][tk] = 0u;
                    }
                }
            }
        };

        auto advance_wc = [&](int& w, int& c) -> bool {
            if (c + 4 < chunks) { c += 4; return true; }
            ++w;
            if (w < 4 && w < chunks) { c = w; return true; }
            return false;
        };

        std::vector<std::array<std::array<float, kNR>, 4>> sum_w(L::kThreads);
        std::vector<std::array<std::array<float, kNR>, 4>> tmp_w(L::kThreads);
        for (int tid = 0; tid < L::kThreads; ++tid) {
            for (int t = 0; t < 4; ++t) { sum_w[tid][t].fill(0.0f); tmp_w[tid][t].fill(0.0f); }
        }

        int w_pf = 0, c_pf = 0;
        const int c0 = c_pf;
        stage_w(c0, 0);
        stage_x(c0, 0);
        bool pf_ok = advance_wc(w_pf, c_pf);
        if (pf_ok) {
            stage_w(c_pf, 1);
            stage_x(c_pf, 1);
            pf_ok = advance_wc(w_pf, c_pf);
        }

        auto eval_slot = [&](int slot) {
            constexpr int kWarps = L::kThreads / 32;
            for (int warp = 0; warp < kWarps; ++warp) {
                const int kw = warp & 7;
                const int tw = (TW == 2) ? (warp >> 3) : 0;
                const bool odd_kw = (kw & 1) != 0;

                float sc[32][kNR] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const bool v0 = (m0 + g) < n_out;
                    const int t0 = tw * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const uint8_t* blk0 = sw[slot][g] + kw * kBlockWBytes;
                    const float dw0 = v0 ? f16_to_f32(read_u16(blk0)) : 0.0f;
                    const float dx0 = f16_to_f32(sdx[slot][kw][t0]);
                    const float dx1 = f16_to_f32(sdx[slot][kw][t1]);
                    sc[lane][0] = fmul_ftz(dw0, dx0);
                    sc[lane][1] = fmul_ftz(dw0, dx1);
                    if constexpr (BM == 16) {
                        const bool v1 = (m0 + 8 + g) < n_out;
                        const uint8_t* blk1 = sw[slot][g + 8] + kw * kBlockWBytes;
                        const float dw1 = v1 ? f16_to_f32(read_u16(blk1)) : 0.0f;
                        sc[lane][2] = fmul_ftz(dw1, dx0);
                        sc[lane][3] = fmul_ftz(dw1, dx1);
                    }
                }
                for (int half = 0; half < 2; ++half) {
                    std::array<uint32_t, 32> a0_lo{}, a0_hi{}, a1_lo{}, a1_hi{}, b0{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, tig = lane & 3, tg = tw * 8 + g;
                        const bool v0 = (m0 + g) < n_out;
                        const uint8_t* blk0 = sw[slot][g] + kw * kBlockWBytes;
                        uint32_t a0 = 0u;
                        if (v0) {
                            a0 = odd_kw ? read_u32(blk0 + (half ? 18 : 2) + tig * 4)
                                        : funnelshift_r_cpu(read_u32(blk0 + (half * 4 + tig) * 4),
                                                            read_u32(blk0 + (half * 4 + tig + 1) * 4), 16u);
                        }
                        a0_lo[lane] = (tig < 2) ? a0 : 0u;
                        a0_hi[lane] = (tig >= 2) ? a0 : 0u;
                        if constexpr (BM == 16) {
                            const bool v1 = (m0 + 8 + g) < n_out;
                            const uint8_t* blk1 = sw[slot][g + 8] + kw * kBlockWBytes;
                            uint32_t a1 = 0u;
                            if (v1) {
                                a1 = odd_kw ? read_u32(blk1 + (half ? 18 : 2) + tig * 4)
                                            : funnelshift_r_cpu(read_u32(blk1 + (half * 4 + tig) * 4),
                                                                read_u32(blk1 + (half * 4 + tig + 1) * 4), 16u);
                            }
                            a1_lo[lane] = (tig < 2) ? a1 : 0u;
                            a1_hi[lane] = (tig >= 2) ? a1 : 0u;
                        }
                        b0[lane] = read_u32(reinterpret_cast<const uint8_t*>(&sxq[slot][tg][kw * 32 + half * 16 + tig * 4]));
                    }
                    if constexpr (BM == 16) {
                        std::array<std::array<int32_t, 4>, 32> d_lo{}, d_hi{};
                        ptx_mma_m16n8k16_z_warp(a0_lo, a1_lo, b0, d_lo);
                        ptx_mma_m16n8k16_z_warp(a0_hi, a1_hi, b0, d_hi);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = warp * 32 + lane;
                            for (int r = 0; r < 4; ++r) {
                                tmp_w[tid][half * 2 + 0][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_lo[lane][r]), tmp_w[tid][half * 2 + 0][r]);
                                tmp_w[tid][half * 2 + 1][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_hi[lane][r]), tmp_w[tid][half * 2 + 1][r]);
                            }
                        }
                    } else {
                        std::array<std::array<int32_t, 2>, 32> d_lo{}, d_hi{};
                        ptx_mma_m8n8k16_z_warp(a0_lo, b0, d_lo);
                        ptx_mma_m8n8k16_z_warp(a0_hi, b0, d_hi);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = warp * 32 + lane;
                            for (int r = 0; r < 2; ++r) {
                                tmp_w[tid][half * 2 + 0][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_lo[lane][r]), tmp_w[tid][half * 2 + 0][r]);
                                tmp_w[tid][half * 2 + 1][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_hi[lane][r]), tmp_w[tid][half * 2 + 1][r]);
                            }
                        }
                    }
                }
            }
        };

        int w_cur = 0, c_cur = 0, slot = 0;
        for (int step = 0; step < chunks; ++step) {
            if (pf_ok) {
                const int nslot = (slot == 0) ? 2 : (slot - 1);
                check(nslot != slot, "ring3 nslot != slot (zero read/write hazard)");
                stage_w(c_pf, nslot);
                stage_x(c_pf, nslot);
                pf_ok = advance_wc(w_pf, c_pf);
            }
            if (c_cur < 4) {
                for (int tid = 0; tid < L::kThreads; ++tid)
                    for (int t = 0; t < 4; ++t) tmp_w[tid][t].fill(0.0f);
            }
            eval_slot(slot);
            if (c_cur + 4 >= chunks) {
                for (int tid = 0; tid < L::kThreads; ++tid) {
                    for (int t = 0; t < 4; ++t) {
                        for (int r = 0; r < kNR; ++r) {
                            if (w_cur == 0) sum_w[tid][t][r] = tmp_w[tid][t][r];
                            else sum_w[tid][t][r] = fadd_ftz(sum_w[tid][t][r], tmp_w[tid][t][r]);
                        }
                    }
                }
            }
            (void) advance_wc(w_cur, c_cur);
            slot = (slot == 2) ? 0 : (slot + 1);
        }

        if (chunks < 4) {
            for (int tid = 0; tid < L::kThreads; ++tid)
                for (int t = 0; t < 4; ++t)
                    for (int r = 0; r < kNR; ++r) sum_w[tid][t][r] = fadd_ftz(sum_w[tid][t][r], 0.0f);
        }

        for (int tid = 0; tid < L::kThreads; ++tid) {
            const int warp = tid >> 5, lane = tid & 31, kw = warp & 7;
            const int tw = (TW == 2) ? (warp >> 3) : 0;
            const int g = lane >> 2, tig = lane & 3, t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
            for (int t = 0; t < 4; ++t) {
                red[kw][t][t0][g] = sum_w[tid][t][0];
                red[kw][t][t1][g] = sum_w[tid][t][1];
                if constexpr (BM == 16) {
                    red[kw][t][t0][g + 8] = sum_w[tid][t][2];
                    red[kw][t][t1][g + 8] = sum_w[tid][t][3];
                }
            }
        }
        auto xor8 = [&](int slice, int ecol, int erow) -> float {
            const float a = fadd_ftz(fadd_ftz(red[0][slice][ecol][erow], red[4][slice][ecol][erow]),
                                     fadd_ftz(red[2][slice][ecol][erow], red[6][slice][ecol][erow]));
            const float b = fadd_ftz(fadd_ftz(red[1][slice][ecol][erow], red[5][slice][ecol][erow]),
                                     fadd_ftz(red[3][slice][ecol][erow], red[7][slice][ecol][erow]));
            return fadd_ftz(a, b);
        };
        for (int tid = 0; tid < BN * BM; ++tid) {
            const int erow = tid & (BM - 1);
            const int ecol = tid >> ((BM == 16) ? 4 : 3);
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const float c0r = xor8(0, ecol, erow), c1r = xor8(1, ecol, erow);
                const float c2r = xor8(2, ecol, erow), c3r = xor8(3, ecol, erow);
                y[std::size_t(ecol) * std::size_t(n_out) + std::size_t(row)] =
                    fadd_ftz(fadd_ftz(c0r, c2r), fadd_ftz(c1r, c3r));
            }
        }
    }
}

template<int BM, int TW>
void sim_q8_tc_v2_splitk_kernel(
    const uint8_t* w0, float* y0, int n0,
    const uint8_t* w1, float* y1, int n1,
    const uint8_t* w2, float* y2, int n2,
    const uint8_t* xq, int n_in, int T) {
    using L = Layout<BM, TW>;
    constexpr int BN = L::kTileCols;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    const int b0 = cta_count(n0, BM);
    const int b1 = b0 + cta_count(n1, BM);
    const int total_blocks = b1 + cta_count(n2, BM);
    const int total_out = n0 + n1 + n2;
    const int chunks = n_in / kSubChunkElems;
    const int nb32 = chunks * 8;
    const std::size_t w_rbytes = std::size_t(chunks) * kSubChunkWBytes;

    std::vector<float> part(std::size_t(T) * std::size_t(total_out) * 128u, 0.0f);

    for (int w_slice = 0; w_slice < 4; ++w_slice) {
        const int n_w = (chunks - 1 - w_slice) / 4 + 1;
        for (int bxi = 0; bxi < total_blocks; ++bxi) {
            const uint8_t* weights = w0;
            int n_out = n0, m0 = bxi * BM, row_off = 0;
            if (bxi >= b1) { weights = w2; n_out = n2; m0 = (bxi - b1) * BM; row_off = n0 + n1; }
            else if (bxi >= b0) { weights = w1; n_out = n1; m0 = (bxi - b0) * BM; row_off = n0; }

            uint8_t sw[3][BM][272] = {};
            int8_t sxq[3][BN][272] = {};
            uint16_t sdx[3][8][BN] = {};
            float epi[BN][BM][32] = {};

            auto stage_wx = [&](int chunk, int slot) {
                for (int wr = 0; wr < BM; ++wr) {
                    const int gr = m0 + wr;
                    if (gr < n_out) std::memcpy(sw[slot][wr], weights + std::size_t(gr) * w_rbytes + std::size_t(chunk) * 272u, 272);
                    else std::memset(sw[slot][wr], 0, 272);
                }
                for (int tk = 0; tk < BN; ++tk) {
                    for (int b = 0; b < 8; ++b) {
                        if (tk < T) {
                            const uint8_t* blk = xq + (std::size_t(tk) * nb32 + chunk * 8 + b) * kBlockXBytes;
                            std::memcpy(&sxq[slot][tk][b * 32], blk + 4, 32);
                            sdx[slot][b][tk] = read_u16(blk);
                        } else {
                            std::memset(&sxq[slot][tk][b * 32], 0, 32);
                            sdx[slot][b][tk] = 0u;
                        }
                    }
                }
            };

            stage_wx(w_slice, 0);
            stage_wx(w_slice + 4, 1);

            std::vector<std::array<std::array<float, kNR>, 4>> tmp_w(L::kThreads);
            for (int tid = 0; tid < L::kThreads; ++tid)
                for (int t = 0; t < 4; ++t) tmp_w[tid][t].fill(0.0f);

            int slot = 0;
            for (int step = 0; step < n_w; ++step) {
                if (step + 2 < n_w) {
                    const int nslot = (slot == 0) ? 2 : (slot - 1);
                    stage_wx(w_slice + 4 * (step + 2), nslot);
                }
                constexpr int kWarps = L::kThreads / 32;
                for (int warp = 0; warp < kWarps; ++warp) {
                    const int kw = warp & 7;
                    const int tw = (TW == 2) ? (warp >> 3) : 0;
                    const bool odd_kw = (kw & 1) != 0;
                    float sc[32][kNR] = {};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, tig = lane & 3, t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
                        const bool v0 = (m0 + g) < n_out;
                        const float dw0 = v0 ? f16_to_f32(read_u16(sw[slot][g] + kw * kBlockWBytes)) : 0.0f;
                        const float dx0 = f16_to_f32(sdx[slot][kw][t0]);
                        const float dx1 = f16_to_f32(sdx[slot][kw][t1]);
                        sc[lane][0] = fmul_ftz(dw0, dx0);
                        sc[lane][1] = fmul_ftz(dw0, dx1);
                        if constexpr (BM == 16) {
                            const bool v1 = (m0 + 8 + g) < n_out;
                            const float dw1 = v1 ? f16_to_f32(read_u16(sw[slot][g + 8] + kw * kBlockWBytes)) : 0.0f;
                            sc[lane][2] = fmul_ftz(dw1, dx0);
                            sc[lane][3] = fmul_ftz(dw1, dx1);
                        }
                    }
                    for (int half = 0; half < 2; ++half) {
                        std::array<uint32_t, 32> a0_lo{}, a0_hi{}, a1_lo{}, a1_hi{}, b0{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int g = lane >> 2, tig = lane & 3, tg = tw * 8 + g;
                            const bool v0 = (m0 + g) < n_out;
                            const uint8_t* blk0 = sw[slot][g] + kw * kBlockWBytes;
                            uint32_t a0 = v0 ? (odd_kw ? read_u32(blk0 + (half ? 18 : 2) + tig * 4)
                                                       : funnelshift_r_cpu(read_u32(blk0 + (half * 4 + tig) * 4),
                                                                           read_u32(blk0 + (half * 4 + tig + 1) * 4), 16u)) : 0u;
                            a0_lo[lane] = (tig < 2) ? a0 : 0u;
                            a0_hi[lane] = (tig >= 2) ? a0 : 0u;
                            if constexpr (BM == 16) {
                                const bool v1 = (m0 + 8 + g) < n_out;
                                const uint8_t* blk1 = sw[slot][g + 8] + kw * kBlockWBytes;
                                uint32_t a1 = v1 ? (odd_kw ? read_u32(blk1 + (half ? 18 : 2) + tig * 4)
                                                           : funnelshift_r_cpu(read_u32(blk1 + (half * 4 + tig) * 4),
                                                                               read_u32(blk1 + (half * 4 + tig + 1) * 4), 16u)) : 0u;
                                a1_lo[lane] = (tig < 2) ? a1 : 0u;
                                a1_hi[lane] = (tig >= 2) ? a1 : 0u;
                            }
                            b0[lane] = read_u32(reinterpret_cast<const uint8_t*>(&sxq[slot][tg][kw * 32 + half * 16 + tig * 4]));
                        }
                        if constexpr (BM == 16) {
                            std::array<std::array<int32_t, 4>, 32> d_lo{}, d_hi{};
                            ptx_mma_m16n8k16_z_warp(a0_lo, a1_lo, b0, d_lo);
                            ptx_mma_m16n8k16_z_warp(a0_hi, a1_hi, b0, d_hi);
                            for (int lane = 0; lane < 32; ++lane) {
                                const int tid = warp * 32 + lane;
                                for (int r = 0; r < 4; ++r) {
                                    tmp_w[tid][half * 2 + 0][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_lo[lane][r]), tmp_w[tid][half * 2 + 0][r]);
                                    tmp_w[tid][half * 2 + 1][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_hi[lane][r]), tmp_w[tid][half * 2 + 1][r]);
                                }
                            }
                        } else {
                            std::array<std::array<int32_t, 2>, 32> d_lo{}, d_hi{};
                            ptx_mma_m8n8k16_z_warp(a0_lo, b0, d_lo);
                            ptx_mma_m8n8k16_z_warp(a0_hi, b0, d_hi);
                            for (int lane = 0; lane < 32; ++lane) {
                                const int tid = warp * 32 + lane;
                                for (int r = 0; r < 2; ++r) {
                                    tmp_w[tid][half * 2 + 0][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_lo[lane][r]), tmp_w[tid][half * 2 + 0][r]);
                                    tmp_w[tid][half * 2 + 1][r] = fma_ftz(sc[lane][r], i2f_small_cpu(d_hi[lane][r]), tmp_w[tid][half * 2 + 1][r]);
                                }
                            }
                        }
                    }
                }
                slot = (slot == 2) ? 0 : (slot + 1);
            }

            // XOR-swizzled scatter into epi[BN][BM][32]
            for (int tid = 0; tid < L::kThreads; ++tid) {
                const int warp = tid >> 5, lane = tid & 31, kw = warp & 7;
                const int tw = (TW == 2) ? (warp >> 3) : 0;
                const int g = lane >> 2, tig = lane & 3, t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
                for (int t = 0; t < 4; ++t) {
                    const int swz = (kw * 4 + t) ^ lane;
                    epi[t0][g][swz] = tmp_w[tid][t][0];
                    epi[t1][g][swz] = tmp_w[tid][t][1];
                    if constexpr (BM == 16) {
                        epi[t0][g + 8][swz] = tmp_w[tid][t][2];
                        epi[t1][g + 8][swz] = tmp_w[tid][t][3];
                    }
                }
            }
            for (int idx = 0; idx < BN * BM; ++idx) {
                const int erow = idx & (BM - 1);
                const int ecol = idx >> ((BM == 16) ? 4 : 3);
                const int local_row = m0 + erow;
                if (ecol < T && local_row < n_out) {
                    const int g_row = row_off + local_row;
                    const int key = ((erow & 7) << 2) | ((ecol & 7) >> 1);
                    for (int lane = 0; lane < 32; ++lane) {
                        part[((std::size_t(ecol) * total_out + g_row) * 4u + w_slice) * 32u + lane] =
                            epi[ecol][erow][lane ^ key];
                    }
                }
            }
        }
    }

    // Stage 2 fold: per-lane (((w0+w1)+w2)+w3) then exact 32-lane XOR warp_sum
    for (int col = 0; col < T; ++col) {
        for (int g_row = 0; g_row < total_out; ++g_row) {
            float lane_s[32];
            const std::size_t base = (std::size_t(col) * total_out + g_row) * 128u;
            for (int lane = 0; lane < 32; ++lane) {
                const float v0 = part[base + 0u + lane];
                const float v1 = part[base + 32u + lane];
                const float v2 = part[base + 64u + lane];
                const float v3 = part[base + 96u + lane];
                lane_s[lane] = fadd_ftz(fadd_ftz(fadd_ftz(v0, v1), v2), v3);
            }
            for (int off = 16; off > 0; off >>= 1) {
                float nxt[32];
                for (int i = 0; i < 32; ++i) nxt[i] = fadd_ftz(lane_s[i], lane_s[i ^ off]);
                for (int i = 0; i < 32; ++i) lane_s[i] = nxt[i];
            }
            if (g_row >= n0 + n1) y2[std::size_t(col) * n2 + (g_row - (n0 + n1))] = lane_s[0];
            else if (g_row >= n0) y1[std::size_t(col) * n1 + (g_row - n0)] = lane_s[0];
            else y0[std::size_t(col) * n0 + g_row] = lane_s[0];
        }
    }
}

void test_ring3_and_splitk_0ulp() {
    // 8a. Bank-conflict check for s_xq[3][BN][272] and Split-K XOR-swizzle epi[BN][BM][32]
    for (int kw = 0; kw < 8; ++kw) {
        for (int half = 0; half < 2; ++half) {
            std::array<int, 32> banks{};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2, tig = lane & 3;
                const int word = g * (272 / 4) + kw * 8 + half * 4 + tig;
                ++banks[word & 31];
            }
            for (int b = 0; b < 32; ++b) check(banks[b] == 1, "ring3 sxq has 0-way bank conflict");
        }
    }
    for (int kw = 0; kw < 8; ++kw) {
        for (int t = 0; t < 4; ++t) {
            std::array<int, 32> wbanks{};
            for (int lane = 0; lane < 32; ++lane) ++wbanks[((kw * 4 + t) ^ lane) & 31];
            for (int b = 0; b < 32; ++b) check(wbanks[b] == 1, "splitk epi write has 0-way bank conflict");
        }
    }
    for (int key = 0; key < 32; ++key) {
        std::array<int, 32> rbanks{};
        for (int lane = 0; lane < 32; ++lane) ++rbanks[(lane ^ key) & 31];
        for (int b = 0; b < 32; ++b) check(rbanks[b] == 1, "splitk epi read has 0-way bank conflict");
    }

    // 8b. Tail CTA OOB check matching odd DFlash2 n_out = 106,299 (last CTA m0 = 106,288, 11 valid rows)
    {
        const int n_out = 106299;
        const int chunks = 8;
        const std::size_t w_rbytes = std::size_t(chunks) * 272u;
        const std::size_t total_bytes = std::size_t(n_out) * w_rbytes;
        const int last_cta = cta_count(n_out, 16) - 1;
        const int m0 = last_cta * 16;
        check(m0 == 106288 && (n_out - m0) == 11, "DFlash2 106,299 tail CTA geometry");
        for (int tid = 0; tid < 512; ++tid) {
            if (tid < 272) {
                const int wr = (tid >= 256) ? (tid - 256) : (tid >> 4);
                const int ws = (tid >= 256) ? 16 : (tid & 15);
                const int gr = m0 + wr;
                if (gr < n_out) {
                    const std::size_t off = std::size_t(gr) * w_rbytes + std::size_t(chunks - 1) * 272u + std::size_t(ws) * 16u;
                    check(off + 16u <= total_bytes, "DFlash2 106,299 tail CTA zero OOB");
                }
            }
        }
    }

    // 8c. Full 0-ULP parity for Ring3 across n_in = 256..4096, odd n_out, 1/2/3-matrix, T = 5..16
    std::mt19937 rng(20261223u);
    for (int n_in : {256, 512, 768, 1024, 2048, 4096}) {
        const auto xq = make_random_q8_1(rng, 16, n_in);
        const int n0 = 25, n1 = 19, n2 = 11;
        const auto w0 = make_random_q8_0(rng, n0, n_in);
        const auto w1 = make_random_q8_0(rng, n1, n_in);
        const auto w2 = make_random_q8_0(rng, n2, n_in);
        for (int T : {5, 8, 13, 16}) {
            std::vector<float> r0(std::size_t(T) * n0), r1(std::size_t(T) * n1), r2(std::size_t(T) * n2);
            ref_stock_q8_0_mmvq(w0.data(), xq.data(), r0.data(), n_in, n0, T);
            ref_stock_q8_0_mmvq(w1.data(), xq.data(), r1.data(), n_in, n1, T);
            ref_stock_q8_0_mmvq(w2.data(), xq.data(), r2.data(), n_in, n2, T);

            std::vector<float> o0a(r0.size()), o1a(r1.size()), o2a(r2.size());
            std::vector<float> o0b(r0.size()), o1b(r1.size()), o2b(r2.size());
            if (T <= 8) {
                sim_q8_tc_v2_ring3_kernel<8, 1>(w0.data(), o0a.data(), n0, w1.data(), o1a.data(), n1, w2.data(), o2a.data(), n2, xq.data(), n_in, T);
                sim_q8_tc_v2_ring3_kernel<16, 1>(w0.data(), o0b.data(), n0, w1.data(), o1b.data(), n1, w2.data(), o2b.data(), n2, xq.data(), n_in, T);
            } else {
                sim_q8_tc_v2_ring3_kernel<8, 2>(w0.data(), o0a.data(), n0, w1.data(), o1a.data(), n1, w2.data(), o2a.data(), n2, xq.data(), n_in, T);
                sim_q8_tc_v2_ring3_kernel<16, 2>(w0.data(), o0b.data(), n0, w1.data(), o1b.data(), n1, w2.data(), o2b.data(), n2, xq.data(), n_in, T);
            }
            check(vec_bit_equal(r0, o0a) && vec_bit_equal(r1, o1a) && vec_bit_equal(r2, o2a), "ring3 3-matrix BM=8 0-ULP parity");
            check(vec_bit_equal(r0, o0b) && vec_bit_equal(r1, o1b) && vec_bit_equal(r2, o2b), "ring3 3-matrix BM=16 0-ULP parity");

            if (n_in >= 2048) {
                std::vector<float> s0a(r0.size()), s1a(r1.size()), s2a(r2.size());
                std::vector<float> s0b(r0.size()), s1b(r1.size()), s2b(r2.size());
                if (T <= 8) {
                    sim_q8_tc_v2_splitk_kernel<8, 1>(w0.data(), s0a.data(), n0, w1.data(), s1a.data(), n1, w2.data(), s2a.data(), n2, xq.data(), n_in, T);
                    sim_q8_tc_v2_splitk_kernel<16, 1>(w0.data(), s0b.data(), n0, w1.data(), s1b.data(), n1, w2.data(), s2b.data(), n2, xq.data(), n_in, T);
                } else {
                    sim_q8_tc_v2_splitk_kernel<8, 2>(w0.data(), s0a.data(), n0, w1.data(), s1a.data(), n1, w2.data(), s2a.data(), n2, xq.data(), n_in, T);
                    sim_q8_tc_v2_splitk_kernel<16, 2>(w0.data(), s0b.data(), n0, w1.data(), s1b.data(), n1, w2.data(), s2b.data(), n2, xq.data(), n_in, T);
                }
                check(vec_bit_equal(r0, s0a) && vec_bit_equal(r1, s1a) && vec_bit_equal(r2, s2a), "splitk4 3-matrix BM=8 0-ULP parity");
                check(vec_bit_equal(r0, s0b) && vec_bit_equal(r1, s1b) && vec_bit_equal(r2, s2b), "splitk4 3-matrix BM=16 0-ULP parity");
            }
        }
    }
}


}  // namespace

int main() {
    test_contract_and_eligibility();
    verify_layout_bijections<16, 2>();
    verify_layout_bijections<8, 2>();
    verify_layout_bijections<16, 1>();
    verify_layout_bijections<8, 1>();
    test_funnelshift_byte_equivalence();
    test_k512_stage_bijection();
    test_ptx_warp_0ulp_parity();
    test_adversarial_ieee754();
    test_negative_controls();
    test_ring3_and_splitk_0ulp();
    test_op_m16n8k32_observable_parity();
    test_q8_soa_sm120();

    if (g_fail != 0) {
        std::fprintf(stderr, "q8_tc_exact_v2_test FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("q8_tc_exact_v2_test PASS (0 failures, 0-ULP v2/Ring3/SplitK4/SoA-dp4a/SoA-m16n8k16[T=1..8] + observable-op m16n8k32/SoA-TC[T=9..64] rel_err < 1e-6)\n");
    return 0;
}
