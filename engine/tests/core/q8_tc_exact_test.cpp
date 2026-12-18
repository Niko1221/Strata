// tests/core/q8_tc_exact_test.cpp - Exhaustive CPU bit-exact (0-ULP) verifier for
// STRATA_Q8_TC_EXACT=1|2 (q8_0_tc_exact_kernel vs SmallTraits<Q80Block, 8> + native_mmvq_multi_kernel).
#include "strata/kernels/q8_tc_exact_contract.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::q8_tc_exact;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

float u2f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE-754 binary16 -> binary32 exact conversion
float f16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return u2f(s);
        float v = std::ldexp(float(m), -24);
        return s ? -v : v;
    }
    if (e == 31) return u2f(s | 0x7F800000u | (m << 13));
    return u2f(s | ((e + 112u) << 23) | (m << 13));
}

uint16_t f32_to_f16(float f) {
    const uint32_t u = f2u(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = int((u >> 23) & 0xFFu) - 127;
    const uint32_t m = u & 0x7FFFFFu;
    if (e == 128) return uint16_t(s | 0x7C00u | (m ? (0x0200u | (m >> 13)) : 0u));
    if (e > 15) return uint16_t(s | 0x7C00u);
    if (e < -24) return uint16_t(s);
    if (e < -14) {
        const uint32_t sig = (0x800000u | m) >> (-14 - e + 13);
        return uint16_t(s | sig);
    }
    const uint32_t r = (m + 0x0FFFu + ((m >> 13) & 1u));
    const uint32_t he = uint32_t(e + 15) + (r >> 23);
    if (he >= 31) return uint16_t(s | 0x7C00u);
    return uint16_t(s | (he << 10) | ((r >> 13) & 0x3FFu));
}

// Match CUDA --use_fast_math (-ftz=true, --fmad=true) explicitly so host tests check BOTH FTZ and non-FTZ modes.
inline float ftz_f32(float x, bool ftz) {
    if (!ftz) return x;
    const uint32_t u = f2u(x);
    if ((u & 0x7F800000u) == 0u) return u2f(u & 0x80000000u);
    return x;
}

inline float fmul_mode(float a, float b, bool ftz) {
    return ftz_f32(ftz_f32(a, ftz) * ftz_f32(b, ftz), ftz);
}

inline float fadd_mode(float a, float b, bool ftz) {
    return ftz_f32(ftz_f32(a, ftz) + ftz_f32(b, ftz), ftz);
}

inline float fma_mode(float a, float b, float c, bool ftz, bool use_fma) {
    a = ftz_f32(a, ftz);
    b = ftz_f32(b, ftz);
    c = ftz_f32(c, ftz);
    return ftz_f32(use_fma ? std::fmaf(a, b, c) : (a * b + c), ftz);
}

inline float i2f_small_ref(int p_plus_magic) {
    return u2f(uint32_t(p_plus_magic)) - 12582912.0f;
}

constexpr int kI2fMagic = 0x4B400000;

inline int32_t dp4a_ref(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = int8_t((a >> (8 * i)) & 0xFFu);
        const int8_t sb = int8_t((b >> (8 * i)) & 0xFFu);
        c += int32_t(sa) * int32_t(sb);
    }
    return c;
}

inline uint32_t ld32_b2(const uint8_t* p) {
    uint16_t lo, hi;
    std::memcpy(&lo, p, 2);
    std::memcpy(&hi, p + 2, 2);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

inline uint32_t ld32_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// Exact bit-for-bit oracle of stock native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NCOLS, 4, 1>
// (and native_small_mmvq_kernel for ncols=1).
void stock_mmvq_q8_0_oracle(const uint8_t* weights, const uint8_t* x_q8_1, float* y,
                            int n_in, int n_out, int ncols, bool ftz, bool use_fma) {
    const int nb = n_in / 32;
    const size_t w_rbytes = size_t(nb) * kBlockWBytes;
    const size_t x_rbytes = size_t(nb) * kBlockXBytes;
    for (int row = 0; row < n_out; ++row) {
        for (int col = 0; col < ncols; ++col) {
            float partial[4][32] = {};
            for (int warp = 0; warp < 4; ++warp) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid = warp * 32 + lane;
                    const int iqs = 2 * (tid % 4);
                    float acc = 0.0f;
                    for (int kbx = tid / 4; kbx < nb; kbx += 32) {
                        const uint8_t* wb = weights + size_t(row) * w_rbytes + size_t(kbx) * kBlockWBytes;
                        const uint8_t* xb = x_q8_1 + size_t(col) * x_rbytes + size_t(kbx) * kBlockXBytes;
                        uint16_t dw_bits, dx_bits;
                        std::memcpy(&dw_bits, wb, 2);
                        std::memcpy(&dx_bits, xb, 2);
                        const float dw = f16_to_f32(dw_bits);
                        const float dx = f16_to_f32(dx_bits);
                        const uint32_t v0 = ld32_b2(wb + 2 + iqs * 4);
                        const uint32_t v1 = ld32_b2(wb + 2 + (iqs + 1) * 4);
                        const uint32_t u0 = ld32_u32(xb + 4 + iqs * 4);
                        const uint32_t u1 = ld32_u32(xb + 4 + (iqs + 1) * 4);
                        int32_t sumi = dp4a_ref(v0, u0, 0);
                        sumi = dp4a_ref(v1, u1, sumi);
                        const float sc = fmul_mode(dw, dx, ftz);
                        acc = fma_mode(sc, float(sumi), acc, ftz, use_fma);
                    }
                    partial[warp][lane] = acc;
                }
            }
            float lane_v[32];
            for (int lane = 0; lane < 32; ++lane) {
                float s = partial[0][lane];
                for (int w = 1; w < 4; ++w) s = fadd_mode(s, partial[w][lane], ftz);
                lane_v[lane] = s;
            }
            // Exact XOR butterfly warp_sum (o = 16, 8, 4, 2, 1)
            for (int o = 16; o > 0; o >>= 1) {
                float nxt[32];
                for (int lane = 0; lane < 32; ++lane) {
                    nxt[lane] = fadd_mode(lane_v[lane], lane_v[lane ^ o], ftz);
                }
                for (int lane = 0; lane < 32; ++lane) lane_v[lane] = nxt[lane];
            }
            y[size_t(col) * size_t(n_out) + size_t(row)] = lane_v[0];
        }
    }
}

// Exact PTX mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 warp simulator.
void sim_mma_m16n8k16(const uint32_t a0[32], const uint32_t a1[32], const uint32_t b0[32],
                      int32_t d[32][4]) {
    int8_t A[16][16] = {};
    int8_t B[16][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        for (int b = 0; b < 4; ++b) {
            A[g][tig * 4 + b] = int8_t((a0[lane] >> (8 * b)) & 0xFFu);
            A[g + 8][tig * 4 + b] = int8_t((a1[lane] >> (8 * b)) & 0xFFu);
            B[tig * 4 + b][g] = int8_t((b0[lane] >> (8 * b)) & 0xFFu);
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int rows[2] = {g, g + 8};
        const int cols[2] = {2 * tig, 2 * tig + 1};
        int out_i = 0;
        for (int ri = 0; ri < 2; ++ri) {
            for (int ci = 0; ci < 2; ++ci) {
                int32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += int32_t(A[rows[ri]][k]) * int32_t(B[k][cols[ci]]);
                d[lane][out_i++] = acc;
            }
        }
    }
}

// Full 512-thread CTA replay of q8_0_tc_exact_kernel (exact cp.async staging, OOB tracking,
// exact PTX mma.m16n8k16, i2f_small, exact (w, it) schedule, and 2-pass u.red epilogue).
void replay_q8_tc_exact(const uint8_t* weights, size_t w_total_bytes,
                        const uint8_t* x_q8_1, size_t x_total_bytes,
                        float* y, int n_in, int n_out, int T,
                        bool ftz, bool use_fma, int* oob_reads) {
    const int chunks = n_in >> 8;
    const size_t w_rbytes = size_t(chunks) * kChunkWBytes;
    const size_t x_rbytes = size_t(chunks) * kChunkXBytes;
    const int grid_x = (n_out + kTileRows - 1) / kTileRows;

    for (int bx = 0; bx < grid_x; ++bx) {
        const int m0 = bx * kTileRows;
        uint8_t sw[2][kTileRows][kChunkWBytes];
        uint8_t sx[2][kTileCols][kSmemXStride];
        std::memset(sw, 0xCC, sizeof(sw));
        std::memset(sx, 0xDD, sizeof(sx));
        float red[kWarpsK][2][kTileCols][kRedStride];

        auto stage_w = [&](int chunk, int slot) {
            for (int tid = 0; tid < kStageWCount; ++tid) {
                const int w_row = tid / kChunkWU4;
                const int w_seg = tid - w_row * kChunkWU4;
                const bool w_ok = (m0 + w_row) < n_out;
                if (w_ok) {
                    const size_t off = size_t(m0 + w_row) * w_rbytes + size_t(chunk) * kChunkWBytes + size_t(w_seg) * 16u;
                    if (off + 16u > w_total_bytes) ++(*oob_reads);
                    else std::memcpy(&sw[slot][w_row][w_seg * 16], weights + off, 16);
                } else {
                    std::memset(&sw[slot][w_row][w_seg * 16], 0, 16);
                }
            }
        };
        auto stage_x = [&](int chunk, int slot) {
            for (int tid = kStageXBaseTid; tid < kThreadsPerCta; ++tid) {
                const int x_idx = tid - kStageXBaseTid;
                const int x_tk = x_idx / kChunkXU4;
                const int x_seg = x_idx - x_tk * kChunkXU4;
                const bool x_ok = x_tk < T;
                if (x_ok) {
                    const size_t off = size_t(x_tk) * x_rbytes + size_t(chunk) * kChunkXBytes + size_t(x_seg) * 16u;
                    if (off + 16u > x_total_bytes) ++(*oob_reads);
                    else std::memcpy(&sx[slot][x_tk][x_seg * 16], x_q8_1 + off, 16);
                } else {
                    std::memset(&sx[slot][x_tk][x_seg * 16], 0, 16);
                }
            }
        };

        stage_w(0, 0);
        stage_x(0, 0);

        // Per-thread register state across 16 warps x 32 lanes
        std::vector<std::array<std::array<float, 4>, 4>> sum_w(kThreadsPerCta);
        std::vector<std::array<std::array<float, 4>, 4>> tmp_w(kThreadsPerCta);
        for (int t = 0; t < kThreadsPerCta; ++t) {
            for (int a = 0; a < 4; ++a) {
                sum_w[size_t(t)][size_t(a)].fill(0.0f);
                tmp_w[size_t(t)][size_t(a)].fill(0.0f);
            }
        }

        int w_idx = 0, it_idx = 0;
        for (int step = 0; step < chunks; ++step) {
            const int cur = step & 1;
            const StepInfo si = step_info(w_idx, it_idx, chunks);
            if (step + 1 < chunks) {
                const int nxt = next_chunk_after(w_idx, it_idx, chunks);
                stage_w(nxt, cur ^ 1);
                stage_x(nxt, cur ^ 1);
            }

            for (int warp = 0; warp < kWarpsK * kWarpsT; ++warp) {
                const int kw = warp & 7;
                const int tw = warp >> 3;
                const bool odd_kw = (kw & 1) != 0;

                float sc[32][4];
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid = warp * 32 + lane;
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const bool v0 = (m0 + g) < n_out;
                    const bool v1 = (m0 + 8 + g) < n_out;
                    const int t0 = tw * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    uint16_t dw0b = 0, dw1b = 0, dx0b = 0, dx1b = 0;
                    if (v0) std::memcpy(&dw0b, sw[cur][g] + kw * kBlockWBytes, 2);
                    if (v1) std::memcpy(&dw1b, sw[cur][g + 8] + kw * kBlockWBytes, 2);
                    if (t0 < T) std::memcpy(&dx0b, sx[cur][t0] + kw * kBlockXBytes, 2);
                    if (t1 < T) std::memcpy(&dx1b, sx[cur][t1] + kw * kBlockXBytes, 2);
                    const float dw0 = v0 ? f16_to_f32(dw0b) : 0.0f;
                    const float dw1 = v1 ? f16_to_f32(dw1b) : 0.0f;
                    const float dx0 = (t0 < T) ? f16_to_f32(dx0b) : 0.0f;
                    const float dx1 = (t1 < T) ? f16_to_f32(dx1b) : 0.0f;
                    sc[lane][0] = fmul_mode(dw0, dx0, ftz);
                    sc[lane][1] = fmul_mode(dw0, dx1, ftz);
                    sc[lane][2] = fmul_mode(dw1, dx0, ftz);
                    sc[lane][3] = fmul_mode(dw1, dx1, ftz);
                    if (si.is_first_it) {
                        for (int a = 0; a < 4; ++a) tmp_w[size_t(tid)][size_t(a)].fill(0.0f);
                    }
                }

                for (int half = 0; half < 2; ++half) {
                    uint32_t a0_lo[32], a1_lo[32], a0_hi[32], a1_hi[32], b0[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int tig = lane & 3;
                        const bool v0 = (m0 + g) < n_out;
                        const bool v1 = (m0 + 8 + g) < n_out;
                        const uint8_t* blk0 = sw[cur][g] + kw * kBlockWBytes;
                        const uint8_t* blk1 = sw[cur][g + 8] + kw * kBlockWBytes;
                        const int woff = 2 + half * 16 + tig * 4;
                        const uint32_t a0 = v0 ? (odd_kw ? ld32_u32(blk0 + woff) : ld32_b2(blk0 + woff)) : 0u;
                        const uint32_t a1 = v1 ? (odd_kw ? ld32_u32(blk1 + woff) : ld32_b2(blk1 + woff)) : 0u;
                        a0_lo[lane] = (tig < 2) ? a0 : 0u;
                        a1_lo[lane] = (tig < 2) ? a1 : 0u;
                        a0_hi[lane] = (tig >= 2) ? a0 : 0u;
                        a1_hi[lane] = (tig >= 2) ? a1 : 0u;
                        b0[lane] = ld32_u32(sx[cur][tw * 8 + g] + kw * kBlockXBytes + 4 + half * 16 + tig * 4);
                    }
                    int32_t d_lo[32][4], d_hi[32][4];
                    sim_mma_m16n8k16(a0_lo, a1_lo, b0, d_lo);
                    sim_mma_m16n8k16(a0_hi, a1_hi, b0, d_hi);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = warp * 32 + lane;
                        for (int k = 0; k < 4; ++k) {
                            tmp_w[size_t(tid)][size_t(half * 2 + 0)][size_t(k)] =
                                fma_mode(sc[lane][k], i2f_small_ref(d_lo[lane][k] + kI2fMagic),
                                         tmp_w[size_t(tid)][size_t(half * 2 + 0)][size_t(k)], ftz, use_fma);
                            tmp_w[size_t(tid)][size_t(half * 2 + 1)][size_t(k)] =
                                fma_mode(sc[lane][k], i2f_small_ref(d_hi[lane][k] + kI2fMagic),
                                         tmp_w[size_t(tid)][size_t(half * 2 + 1)][size_t(k)], ftz, use_fma);
                        }
                    }
                }

                if (si.is_last_it) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = warp * 32 + lane;
                        for (int a = 0; a < 4; ++a) {
                            for (int k = 0; k < 4; ++k) {
                                if (w_idx == 0) sum_w[size_t(tid)][size_t(a)][size_t(k)] = tmp_w[size_t(tid)][size_t(a)][size_t(k)];
                                else sum_w[size_t(tid)][size_t(a)][size_t(k)] =
                                    fadd_mode(sum_w[size_t(tid)][size_t(a)][size_t(k)], tmp_w[size_t(tid)][size_t(a)][size_t(k)], ftz);
                            }
                        }
                    }
                }
            }

            if (si.is_last_it) { ++w_idx; it_idx = 0; }
            else { ++it_idx; }
        }

        if (chunks < 4) {
            for (int wr = chunks; wr < 4; ++wr) {
                for (int tid = 0; tid < kThreadsPerCta; ++tid) {
                    for (int a = 0; a < 4; ++a)
                        for (int k = 0; k < 4; ++k)
                            sum_w[size_t(tid)][size_t(a)][size_t(k)] =
                                fadd_mode(sum_w[size_t(tid)][size_t(a)][size_t(k)], 0.0f, ftz);
                }
            }
        }

        // Epilogue pass 0 (t=0, 2)
        for (int warp = 0; warp < kWarpsK * kWarpsT; ++warp) {
            const int kw = warp & 7, tw = warp >> 3;
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = warp * 32 + lane, g = lane >> 2, tig = lane & 3;
                const int t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
                red[kw][0][t0][g] = sum_w[size_t(tid)][0][0];
                red[kw][0][t1][g] = sum_w[size_t(tid)][0][1];
                red[kw][0][t0][g + 8] = sum_w[size_t(tid)][0][2];
                red[kw][0][t1][g + 8] = sum_w[size_t(tid)][0][3];
                red[kw][1][t0][g] = sum_w[size_t(tid)][2][0];
                red[kw][1][t1][g] = sum_w[size_t(tid)][2][1];
                red[kw][1][t0][g + 8] = sum_w[size_t(tid)][2][2];
                red[kw][1][t1][g + 8] = sum_w[size_t(tid)][2][3];
            }
        }
        float s02[256] = {};
        for (int tid = 0; tid < 256; ++tid) {
            const int erow = tid & 15, ecol = tid >> 4;
            const float c0 = fadd_mode(
                fadd_mode(fadd_mode(red[0][0][ecol][erow], red[4][0][ecol][erow], ftz),
                          fadd_mode(red[2][0][ecol][erow], red[6][0][ecol][erow], ftz), ftz),
                fadd_mode(fadd_mode(red[1][0][ecol][erow], red[5][0][ecol][erow], ftz),
                          fadd_mode(red[3][0][ecol][erow], red[7][0][ecol][erow], ftz), ftz), ftz);
            const float c2 = fadd_mode(
                fadd_mode(fadd_mode(red[0][1][ecol][erow], red[4][1][ecol][erow], ftz),
                          fadd_mode(red[2][1][ecol][erow], red[6][1][ecol][erow], ftz), ftz),
                fadd_mode(fadd_mode(red[1][1][ecol][erow], red[5][1][ecol][erow], ftz),
                          fadd_mode(red[3][1][ecol][erow], red[7][1][ecol][erow], ftz), ftz), ftz);
            s02[tid] = fadd_mode(c0, c2, ftz);
        }

        // Epilogue pass 1 (t=1, 3)
        for (int warp = 0; warp < kWarpsK * kWarpsT; ++warp) {
            const int kw = warp & 7, tw = warp >> 3;
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = warp * 32 + lane, g = lane >> 2, tig = lane & 3;
                const int t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
                red[kw][0][t0][g] = sum_w[size_t(tid)][1][0];
                red[kw][0][t1][g] = sum_w[size_t(tid)][1][1];
                red[kw][0][t0][g + 8] = sum_w[size_t(tid)][1][2];
                red[kw][0][t1][g + 8] = sum_w[size_t(tid)][1][3];
                red[kw][1][t0][g] = sum_w[size_t(tid)][3][0];
                red[kw][1][t1][g] = sum_w[size_t(tid)][3][1];
                red[kw][1][t0][g + 8] = sum_w[size_t(tid)][3][2];
                red[kw][1][t1][g + 8] = sum_w[size_t(tid)][3][3];
            }
        }
        for (int tid = 0; tid < 256; ++tid) {
            const int erow = tid & 15, ecol = tid >> 4;
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const float c1 = fadd_mode(
                    fadd_mode(fadd_mode(red[0][0][ecol][erow], red[4][0][ecol][erow], ftz),
                              fadd_mode(red[2][0][ecol][erow], red[6][0][ecol][erow], ftz), ftz),
                    fadd_mode(fadd_mode(red[1][0][ecol][erow], red[5][0][ecol][erow], ftz),
                              fadd_mode(red[3][0][ecol][erow], red[7][0][ecol][erow], ftz), ftz), ftz);
                const float c3 = fadd_mode(
                    fadd_mode(fadd_mode(red[0][1][ecol][erow], red[4][1][ecol][erow], ftz),
                              fadd_mode(red[2][1][ecol][erow], red[6][1][ecol][erow], ftz), ftz),
                    fadd_mode(fadd_mode(red[1][1][ecol][erow], red[5][1][ecol][erow], ftz),
                              fadd_mode(red[3][1][ecol][erow], red[7][1][ecol][erow], ftz), ftz), ftz);
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = fadd_mode(s02[tid], fadd_mode(c1, c3, ftz), ftz);
            }
        }
    }
}

void test_parser_and_eligibility() {
    check(parse_mode(nullptr) == 0, "unset -> 0 (OFF)");
    check(parse_mode("") == 0, "empty -> 0");
    check(parse_mode("0") == 0, "0 -> 0");
    check(parse_mode("01") == 0, "01 -> 0");
    check(parse_mode("3") == 0, "3 -> 0");
    check(parse_mode("true") == 0, "true -> 0");
    check(parse_mode("1 ") == 0, "trailing space -> 0");
    check(parse_mode("1") == 1, "1 -> mode 1");
    check(parse_mode("2") == 2, "2 -> mode 2");

    // Eligibility positive & negative checks (incl. 4B-aligned y check)
    check(eligible(1, true, 2048, 512, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "mode 1 allows 2048->512 T=16");
    check(!eligible(2, true, 2048, 512, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "mode 2 declines n_out=512");
    check(eligible(2, true, 2048, 1024, 9, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "mode 2 allows n_out=1024 T=9");
    check(!eligible(1, true, 2048, 8192, 8, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "ncols=8 declined");
    check(!eligible(1, true, 2048, 8192, 17, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "ncols=17 declined");
    check(!eligible(1, true, 2048, 8192, 16, 8, 0x1000u, 0x2000u, 0x3000u, true, true), "MAX_NCOLS=8 declined");
    check(!eligible(1, false, 2048, 8192, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "!multi_exact declined");
    check(!eligible(1, true, 128, 8192, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "n_in=128 declined");
    check(!eligible(1, true, 384, 8192, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "n_in%256!=0 declined");
    check(!eligible(1, true, 2048, 8192, 16, 16, 0x1004u, 0x2000u, 0x3000u, true, true), "unaligned w declined");
    check(!eligible(1, true, 2048, 8192, 16, 16, 0x1000u, 0x2004u, 0x3000u, true, true), "unaligned x declined");
    check(!eligible(1, true, 2048, 8192, 16, 16, 0x1000u, 0x2000u, 0x3002u, true, true), "unaligned y declined");
    check(!eligible(1, true, 2048, 8192, 16, 16, 0x1000u, 0x2000u, 0x3000u, false, true), "host mem declined");
    check(!eligible(1, true, 2048, 8192, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, false), "<sm_80 declined");

    // Precedence over dense_i8_tc: blocks Q8_0 (type 8) in ncols=9..16 when active, leaves Q6_K/others untouched!
    check(!blocks_dense_tc(0, 8, 16, 16), "mode 0 does not block dense_i8_tc");
    check(blocks_dense_tc(1, 8, 9, 16), "mode 1 blocks dense_i8_tc for Q8_0 T=9");
    check(blocks_dense_tc(1, 8, 16, 16), "mode 1 blocks dense_i8_tc for Q8_0 T=16");
    check(blocks_dense_tc(2, 8, 16, 16), "mode 2 blocks dense_i8_tc for Q8_0 T=16 (keeps n_out<1024 on 0-ULP fallback)");
    check(!blocks_dense_tc(1, 14, 16, 16), "mode 1 leaves Q6_K lm_head untouched for dense_i8_tc");
    check(!blocks_dense_tc(2, 14, 16, 16), "mode 2 leaves Q6_K lm_head untouched for dense_i8_tc");
    check(!blocks_dense_tc(1, 12, 16, 16), "mode 1 leaves Q4_K untouched for dense_i8_tc");
    check(!blocks_dense_tc(1, 13, 16, 16), "mode 1 leaves Q5_K untouched for dense_i8_tc");
    check(!blocks_dense_tc(1, 23, 16, 16), "mode 1 leaves IQ4_XS untouched for dense_i8_tc");
    check(!blocks_dense_tc(1, 8, 8, 16), "mode 1 does not block dense_i8_tc at T=8");
    check(!blocks_dense_tc(1, 8, 16, 8), "mode 1 does not block dense_i8_tc when MAX_NCOLS=8");
    check(!blocks_dense_tc(1, 8, 32, 32), "mode 1 does not block dense_i8_tc at T=32");
}

void test_i2f_small_exhaustive() {
    // Exhaustively check ALL 262,145 possible 8-elem int8*int8 sums in [-131072, +131072]!
    int mismatches = 0;
    for (int32_t d = -131072; d <= 131072; ++d) {
        if (f2u(i2f_small_ref(d + kI2fMagic)) != f2u(float(d))) ++mismatches;
    }
    check(mismatches == 0, "i2f_small bit-identical to (float)d across all 262,145 values in [-131072, +131072]");
}

void test_schedule_and_bank_conflicts() {
    // Verify step bijection across chunks = 1..20
    for (int chunks = 1; chunks <= 20; ++chunks) {
        std::vector<int> seen(size_t(chunks), 0);
        int w = 0, it = 0;
        for (int step = 0; step < chunks; ++step) {
            const StepInfo si = step_info(w, it, chunks);
            check(si.chunk >= 0 && si.chunk < chunks, "chunk in range");
            ++seen[size_t(si.chunk)];
            if (step + 1 < chunks) {
                const int nxt = next_chunk_after(w, it, chunks);
                check(nxt >= 0 && nxt < chunks, "next_chunk in range");
                if (si.is_last_it) { ++w; it = 0; }
                else { ++it; }
                check(nxt == w + 4 * it, "next_chunk matches advanced (w, it)");
            }
        }
        bool all_once = true;
        for (int c : seen) if (c != 1) all_once = false;
        check(all_once, "every chunk visited exactly once");
    }

    // Verify 32-bank zero conflicts on sw[cur][g] (odd kw LDS.32) and sx[cur][tw*8+g] (LDS.32)
    for (int kw = 0; kw < 8; ++kw) {
        if (kw & 1) {
            for (int half = 0; half < 2; ++half) {
                int bank_hit[32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, tig = lane & 3;
                    const int byte_off = g * kChunkWBytes + kw * kBlockWBytes + 2 + half * 16 + tig * 4;
                    check((byte_off & 3) == 0, "odd kw qs is 4B aligned");
                    ++bank_hit[(byte_off >> 2) & 31];
                }
                bool conflict_free = true;
                for (int b = 0; b < 32; ++b) if (bank_hit[b] != 1) conflict_free = false;
                check(conflict_free, "sw odd-kw LDS.32 is 100% 32-bank conflict-free");
            }
        }
        for (int tw = 0; tw < 2; ++tw) {
            for (int half = 0; half < 2; ++half) {
                int bank_hit[32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, tig = lane & 3;
                    const int byte_off = (tw * 8 + g) * kSmemXStride + kw * kBlockXBytes + 4 + half * 16 + tig * 4;
                    check((byte_off & 3) == 0, "sx qs is 4B aligned");
                    ++bank_hit[(byte_off >> 2) & 31];
                }
                bool conflict_free = true;
                for (int b = 0; b < 32; ++b) if (bank_hit[b] != 1) conflict_free = false;
                check(conflict_free, "sx padded-304B LDS.32 is 100% 32-bank conflict-free");
            }
        }
    }

    // Negative control: unpadded sx stride 288 B has 2-way bank conflicts!
    int unpadded_max = 0;
    {
        int bank_hit[32] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2, tig = lane & 3;
            const int byte_off = g * kChunkXBytes + 4 + tig * 4;
            ++bank_hit[(byte_off >> 2) & 31];
        }
        for (int b = 0; b < 32; ++b) if (bank_hit[b] > unpadded_max) unpadded_max = bank_hit[b];
    }
    check(unpadded_max == 2, "negative control: unpadded 288B sx stride exhibits 2-way bank conflict");

    // Verify u.red read is 100% bank-conflict-free across tid=0..255 warps
    for (int warp = 0; warp < 8; ++warp) {
        int bank_hit[32] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = warp * 32 + lane;
            const int erow = tid & 15, ecol = tid >> 4;
            const int word = ecol * kRedStride + erow;
            ++bank_hit[word & 31];
        }
        bool conflict_free = true;
        for (int b = 0; b < 32; ++b) if (bank_hit[b] != 1) conflict_free = false;
        check(conflict_free, "u.red epilogue read is 100% 32-bank conflict-free");
    }
}

void test_bit_exact_parity_all_shapes() {
    std::mt19937 rng(0x51A7A80u);
    std::uniform_int_distribution<int> q_dist(-128, 127);
    std::normal_distribution<float> d_dist(0.0f, 0.015f);

    struct Case { int n_in; int n_out; int ncols; };
    const Case cases[] = {
        {256,  17,  9},   // chunks=1, odd tail n_out, T=9
        {512,  31, 10},   // chunks=2 (512->2048 geometry), odd tail, T=10
        {768,  16, 11},   // chunks=3, T=11
        {1024, 33, 12},   // chunks=4, odd tail, T=12
        {1280, 19, 13},   // chunks=5 (asymmetric nit per w!), T=13
        {2048, 35, 14},   // chunks=8 (2048->8192/4096/512 geometry), odd tail, T=14
        {2048, 48, 15},   // chunks=8, T=15
        {2048, 64, 16},   // chunks=8, full B=8 wide16 T=16
        {4096, 37, 16},   // chunks=16 (4096->2048 geometry), odd tail, T=16
    };

    for (const auto& cs : cases) {
        const int nb = cs.n_in / 32;
        std::vector<uint8_t> w(size_t(cs.n_out) * size_t(nb) * kBlockWBytes);
        std::vector<uint8_t> x(size_t(cs.ncols) * size_t(nb) * kBlockXBytes);
        for (int r = 0; r < cs.n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = w.data() + (size_t(r) * size_t(nb) + size_t(b)) * kBlockWBytes;
                const uint16_t db = f32_to_f16(d_dist(rng));
                std::memcpy(p, &db, 2);
                for (int i = 0; i < 32; ++i) p[2 + i] = uint8_t(int8_t(q_dist(rng)));
            }
        }
        for (int c = 0; c < cs.ncols; ++c) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = x.data() + (size_t(c) * size_t(nb) + size_t(b)) * kBlockXBytes;
                const uint16_t db = f32_to_f16(d_dist(rng));
                const uint16_t sb = f32_to_f16(0.0f);
                std::memcpy(p, &db, 2);
                std::memcpy(p + 2, &sb, 2);
                for (int i = 0; i < 32; ++i) p[4 + i] = uint8_t(int8_t(q_dist(rng)));
            }
        }

        // Test BOTH CUDA --use_fast_math (ftz=true, fma=true) AND strict IEEE (ftz=false, fma=false)!
        for (int mode = 0; mode < 2; ++mode) {
            const bool ftz = (mode == 0);
            const bool use_fma = (mode == 0);
            const float kCanary = u2f(0xDEADBEEFu);
            const size_t y_elems = size_t(cs.ncols) * size_t(cs.n_out);
            std::vector<float> y_ref(y_elems, 0.0f);
            std::vector<float> y_cand(y_elems + 32, kCanary);
            int oob = 0;
            stock_mmvq_q8_0_oracle(w.data(), x.data(), y_ref.data(), cs.n_in, cs.n_out, cs.ncols, ftz, use_fma);
            replay_q8_tc_exact(w.data(), w.size(), x.data(), x.size(), y_cand.data(),
                               cs.n_in, cs.n_out, cs.ncols, ftz, use_fma, &oob);
            check(oob == 0, "zero OOB reads in cp.async staging");
            int bit_diffs = 0;
            for (size_t i = 0; i < y_elems; ++i) {
                if (f2u(y_ref[i]) != f2u(y_cand[i])) ++bit_diffs;
            }
            check(bit_diffs == 0, "0-ULP bit-for-bit identical to stock SmallTraits<Q80Block, 8>");
            int canary_bad = 0;
            for (size_t i = y_elems; i < y_cand.size(); ++i) {
                if (f2u(y_cand[i]) != f2u(kCanary)) ++canary_bad;
            }
            check(canary_bad == 0, "trailing output canary untouched");
        }
    }
}

void test_special_values_and_negative_control() {
    // Test -0.0f, subnormals, +Inf, -Inf, qNaN across chunks=2 (n_in=512) and chunks=8 (n_in=2048)
    for (int n_in : {512, 2048}) {
        const int n_out = 19, ncols = 11, nb = n_in / 32;
        std::vector<uint8_t> w(size_t(n_out) * size_t(nb) * kBlockWBytes, 0);
        std::vector<uint8_t> x(size_t(ncols) * size_t(nb) * kBlockXBytes, 0);
        // Row 0: all -0.0f scales, zero qs -> must match stock signed-zero bit!
        for (int b = 0; b < nb; ++b) {
            const uint16_t neg0 = 0x8000u;
            std::memcpy(w.data() + size_t(b) * kBlockWBytes, &neg0, 2);
            const uint16_t pos1 = 0x3C00u;
            for (int c = 0; c < ncols; ++c)
                std::memcpy(x.data() + (size_t(c) * size_t(nb) + size_t(b)) * kBlockXBytes, &pos1, 2);
        }
        // Row 1: FP16 subnormal scales (0x0001) + max int8 weights (+127 / -128)
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = w.data() + (size_t(1) * size_t(nb) + size_t(b)) * kBlockWBytes;
            const uint16_t sub = 0x0001u;
            std::memcpy(p, &sub, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = uint8_t(int8_t((i & 1) ? 127 : -128));
            for (int c = 0; c < ncols; ++c) {
                uint8_t* xp = x.data() + (size_t(c) * size_t(nb) + size_t(b)) * kBlockXBytes;
                std::memcpy(xp, &sub, 2);
                for (int i = 0; i < 32; ++i) xp[4 + i] = uint8_t(int8_t((i & 2) ? 127 : -127));
            }
        }
        // Row 2: +Inf on block 3; Row 3: -Inf on block 5; Row 4: qNaN on block 1
        const uint16_t pinf = 0x7C00u, ninf = 0xFC00u, qnan = 0x7E00u;
        std::memcpy(w.data() + (size_t(2) * size_t(nb) + 3) * kBlockWBytes, &pinf, 2);
        w[(size_t(2) * size_t(nb) + 3) * kBlockWBytes + 2] = 1;
        std::memcpy(w.data() + (size_t(3) * size_t(nb) + 5) * kBlockWBytes, &ninf, 2);
        w[(size_t(3) * size_t(nb) + 5) * kBlockWBytes + 2] = 1;
        std::memcpy(w.data() + (size_t(4) * size_t(nb) + 1) * kBlockWBytes, &qnan, 2);
        w[(size_t(4) * size_t(nb) + 1) * kBlockWBytes + 2] = 1;
        for (int c = 0; c < ncols; ++c) {
            for (int b : {1, 3, 5}) {
                uint8_t* xp = x.data() + (size_t(c) * size_t(nb) + size_t(b)) * kBlockXBytes;
                const uint16_t one = 0x3C00u;
                std::memcpy(xp, &one, 2);
                xp[4] = 1;
            }
        }

        std::vector<float> y_ref(size_t(ncols) * size_t(n_out)), y_cand(size_t(ncols) * size_t(n_out));
        int oob = 0;
        stock_mmvq_q8_0_oracle(w.data(), x.data(), y_ref.data(), n_in, n_out, ncols, true, true);
        replay_q8_tc_exact(w.data(), w.size(), x.data(), x.size(), y_cand.data(), n_in, n_out, ncols, true, true, &oob);
        check(oob == 0, "special values zero OOB");
        int diffs = 0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            const bool both_nan = std::isnan(y_ref[i]) && std::isnan(y_cand[i]);
            if (!both_nan && f2u(y_ref[i]) != f2u(y_cand[i])) ++diffs;
        }
        check(diffs == 0, "0-ULP special values (-0.0f, subnormal, +Inf, -Inf, qNaN) parity");
    }

    // Negative control: confirm summing all 32 elements as 1 int32 dot (dense_i8_tc) DOES differ from
    // SmallTraits<Q80Block, 8> 4x 8-element split (proving our 4x exact-8 mma decomposition is necessary!).
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::normal_distribution<float> dd(0.0f, 0.02f);
    const int n_in = 2048, nb = 64;
    std::vector<uint8_t> w(size_t(nb) * kBlockWBytes), x(size_t(nb) * kBlockXBytes);
    for (int b = 0; b < nb; ++b) {
        const uint16_t dw = f32_to_f16(dd(rng)), dx = f32_to_f16(dd(rng));
        std::memcpy(w.data() + size_t(b) * kBlockWBytes, &dw, 2);
        std::memcpy(x.data() + size_t(b) * kBlockXBytes, &dx, 2);
        for (int i = 0; i < 32; ++i) {
            w[size_t(b) * kBlockWBytes + 2 + i] = uint8_t(int8_t(qd(rng)));
            x[size_t(b) * kBlockXBytes + 4 + i] = uint8_t(int8_t(qd(rng)));
        }
    }
    float y_exact = 0.0f;
    stock_mmvq_q8_0_oracle(w.data(), x.data(), &y_exact, n_in, 1, 1, true, true);
    float y_tc32 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        uint16_t dwb, dxb;
        std::memcpy(&dwb, w.data() + size_t(b) * kBlockWBytes, 2);
        std::memcpy(&dxb, x.data() + size_t(b) * kBlockXBytes, 2);
        int32_t s32 = 0;
        for (int i = 0; i < 32; ++i)
            s32 += int32_t(int8_t(w[size_t(b) * kBlockWBytes + 2 + i])) *
                   int32_t(int8_t(x[size_t(b) * kBlockXBytes + 4 + i]));
        y_tc32 = fma_mode(fmul_mode(f16_to_f32(dwb), f16_to_f32(dxb), true), float(s32), y_tc32, true, true);
    }
    check(f2u(y_exact) != f2u(y_tc32), "negative control: 32-elem dense_i8_tc differs from 0-ULP SmallTraits<Q80,8>");
}

}  // namespace

int main() {
    test_parser_and_eligibility();
    test_i2f_small_exhaustive();
    test_schedule_and_bank_conflicts();
    test_bit_exact_parity_all_shapes();
    test_special_values_and_negative_control();
    std::printf("q8_tc_exact_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
