// tests/core/q6k_tc_exact_test.cpp - Exhaustive CPU bit-exact (0-ULP) verifier for
// STRATA_Q6K_TC_EXACT=1|2 (q6k_tc_exact_kernel vs Q6KTraits + q6_q8_dot_sc + native_mmvq_multi_kernel).
#include "strata/kernels/q6k_tc_exact_contract.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::q6k_tc_exact;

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
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float u2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE-754 binary16 <-> binary32 exact conversion (handles zeros, subnormals, normals, Inf, NaN).
float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return u2f(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return u2f(sign | (uint32_t(e + 127) << 23) | (m << 13));
    }
    if (exp == 31) {
        return u2f(sign | 0x7F800000u | (mant << 13) | (mant ? 0x00400000u : 0u));
    }
    return u2f(sign | ((exp + 112u) << 23) | (mant << 13));
}

uint16_t f32_to_f16(float f) {
    const uint32_t u = f2u(f);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const int exp = int((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) {
        return uint16_t(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) return uint16_t(sign | 0x7C00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        const uint32_t full = 0x00800000u | mant;
        const int shift = -14 - exp + 13;
        const uint32_t q = full >> shift;
        const uint32_t rem = full & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        const uint32_t round_up = (rem > half || (rem == half && (q & 1u))) ? 1u : 0u;
        return uint16_t(sign | (q + round_up));
    }
    const uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ? 1u : 0u;
    uint32_t out_mant = q + round_up;
    uint32_t out_exp = uint32_t(exp + 15);
    if (out_mant == 0x0400u) {
        out_mant = 0;
        ++out_exp;
    }
    if (out_exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (out_exp << 10) | out_mant);
}

float ftz_f32(float x, bool ftz) {
    if (!ftz) return x;
    const uint32_t u = f2u(x);
    if ((u & 0x7F800000u) == 0u && (u & 0x007FFFFFu) != 0u) {
        return u2f(u & 0x80000000u);
    }
    return x;
}

float fadd_mode(float a, float b, bool ftz) {
    return ftz_f32(ftz_f32(a, ftz) + ftz_f32(b, ftz), ftz);
}

float fma_mode(float a, float b, float c, bool use_fma, bool ftz) {
    a = ftz_f32(a, ftz);
    b = ftz_f32(b, ftz);
    c = ftz_f32(c, ftz);
    if (use_fma) return ftz_f32(std::fmaf(a, b, c), ftz);
    return ftz_f32(ftz_f32(a * b, ftz) + c, ftz);
}

constexpr int kI2fMagic = 0x4B400000;

float i2f_small_cpu(int32_t p_plus_magic) {
    return u2f(static_cast<uint32_t>(p_plus_magic)) - 12582912.0f;
}

uint32_t sub32_cpu(uint32_t x) {
    return (x + 0x60606060u) ^ 0x80808080u;
}

uint32_t pack_s8_cpu(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    return uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
}

template <int IDX>
int unpack_s8_cpu(uint32_t p) {
    const uint32_t u = (p >> (IDX * 8)) & 0xFFu;
    return int(u ^ 0x80u) - 128;
}

uint32_t load_u32_b2_cpu(const uint8_t* p) {
    uint16_t lo = 0, hi = 0;
    std::memcpy(&lo, p, 2);
    std::memcpy(&hi, p + 2, 2);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

int32_t dp4a_cpu(uint32_t a, uint32_t b) {
    int32_t s = 0;
    for (int k = 0; k < 4; ++k) {
        const int32_t av = int32_t(((a >> (8 * k)) & 0xFFu) ^ 0x80u) - 128;
        const int32_t bv = int32_t(((b >> (8 * k)) & 0xFFu) ^ 0x80u) - 128;
        s += av * bv;
    }
    return s;
}

int32_t vsubss4_sub32_ref(uint32_t x) {
    uint32_t out = 0;
    for (int k = 0; k < 4; ++k) {
        int32_t b = int32_t((x >> (8 * k)) & 0xFFu);
        if (b >= 128) b -= 256;
        int32_t d = b - 32;
        if (d < -128) d = -128;
        if (d > 127) d = 127;
        out |= (uint32_t(d & 0xFF) << (8 * k));
    }
    return static_cast<int32_t>(out);
}

// Verbatim CPU oracle of native_mmvq_multi_kernel<Q6KTraits, NCOLS, WARPS=4, ROWS=1|2>
// + Q6KTraits::load / apply + q6_q8_dot_sc + warp_sum XOR butterfly.
void stock_mmvq_q6k_oracle(const uint8_t* w_bytes, const uint8_t* x_bytes, float* y,
                           int n_in, int n_out, int ncols, bool use_fma, bool ftz) {
    const int blocks_per_row = n_in / kBlockElems;
    const int x_stride = n_in / 32;
    const size_t w_row_bytes = size_t(blocks_per_row) * size_t(kBlockWBytes);
    const size_t x_col_bytes = size_t(x_stride) * size_t(kBlockXBytes);

    for (int row = 0; row < n_out; ++row) {
        for (int col = 0; col < ncols; ++col) {
            std::array<std::array<float, 32>, 4> wtmp{};
            for (int warp = 0; warp < 4; ++warp) {
                for (int lane = 0; lane < 32; ++lane) {
                    float acc = 0.0f;
                    const int iqs = lane;
                    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
                    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
                    const int vh_shift = 2 * ((iqs % 16) / 8);
                    for (int kbx = warp; kbx < blocks_per_row; kbx += 4) {
                        const uint8_t* wb = w_bytes + size_t(row) * w_row_bytes + size_t(kbx) * size_t(kBlockWBytes);
                        const uint32_t vl = load_u32_b2_cpu(wb + 4 * iqs);
                        const uint32_t vh_raw = load_u32_b2_cpu(wb + 128 + 4 * (8 * (iqs / 16) + (iqs % 8)));
                        const uint32_t vh = static_cast<uint32_t>(static_cast<int32_t>(vh_raw) >> vh_shift);
                        const int sc0 = int(static_cast<int8_t>(wb[192 + scale_offset]));
                        const int sc1 = int(static_cast<int8_t>(wb[192 + scale_offset + 4]));
                        uint16_t db = 0;
                        std::memcpy(&db, wb + 208, 2);
                        const float d = f16_to_f32(db);

                        const int kby = kbx * 8;
                        uint32_t u[2];
                        float d8[2];
                        for (int i = 0; i < 2; ++i) {
                            const uint8_t* xb = x_bytes + size_t(col) * x_col_bytes +
                                                size_t(kby + bq8_offset + 2 * i) * size_t(kBlockXBytes);
                            std::memcpy(&u[i], xb + 4 + 4 * (iqs % 8), 4);
                            uint16_t d8b = 0;
                            std::memcpy(&d8b, xb, 2);
                            d8[i] = f16_to_f32(d8b);
                        }

                        // Exact q6_q8_dot_sc:
                        float sumf = 0.0f;
                        const int scs[2] = {sc0, sc1};
                        for (int i = 0; i < 2; ++i) {
                            const uint32_t vil = (vl >> (4 * i)) & 0x0F0F0F0Fu;
                            const uint32_t vih = ((vh >> (4 * i)) << 4) & 0x30303030u;
                            const uint32_t vi = static_cast<uint32_t>(vsubss4_sub32_ref(vil | vih));
                            const int32_t dp = dp4a_cpu(vi, u[i]);
                            const float prod = float(dp * scs[i]);
                            sumf = fma_mode(d8[i], prod, sumf, use_fma, ftz);
                        }
                        acc = fma_mode(d, sumf, acc, use_fma, ftz);
                    }
                    wtmp[warp][lane] = acc;
                }
            }
            // Cross-warp sum in ascending warp order l = 0..2 (warps 1, 2, 3 onto warp 0)
            std::array<float, 32> v{};
            for (int lane = 0; lane < 32; ++lane) {
                float s = wtmp[0][lane];
                for (int w = 1; w < 4; ++w) s = fadd_mode(s, wtmp[w][lane], ftz);
                v[lane] = s;
            }
            // Exact warp_sum XOR butterfly (offset = 16, 8, 4, 2, 1)
            for (int offset = 16; offset > 0; offset >>= 1) {
                std::array<float, 32> nxt{};
                for (int lane = 0; lane < 32; ++lane) {
                    nxt[lane] = fadd_mode(v[lane], v[lane ^ offset], ftz);
                }
                v = nxt;
            }
            y[size_t(col) * size_t(n_out) + size_t(row)] = v[0];
        }
    }
}

// Exact CPU replay of q6k_tc_exact_kernel:
//   - Simulates exact 16B-aligned cp.async.cg staging with arbitrary 2B-aligned w_lo (via raw buffer offset)
//   - Checks every global read against [w_lo, w_hi) and [x_lo, x_hi) to prove 0 OOB accesses
//   - Simulates exact cold-path scalar head/tail boundary fixup
//   - Simulates exact 512-thread CTA (KW=8 x TW=2), exact mma.sync.aligned.m16n8k16 fragment layout,
//     exact i2f_small + half2 + packed int8 scales + exact 2-pass u.red epilogue.
void replay_q6k_tc_exact(const uint8_t* w_buf, size_t w_lo_off, size_t w_valid_bytes,
                         const uint8_t* x_bytes, size_t x_valid_bytes, float* y,
                         int n_in, int n_out, int T, bool use_fma, bool ftz, int* oob_count) {
    const int chunks = n_in / kBlockElems;
    const size_t w_rbytes = size_t(chunks) * size_t(kBlockWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kChunkXBytes);
    const size_t w_lo = w_lo_off;
    const size_t w_hi = w_lo + size_t(n_out) * w_rbytes;
    const size_t safe16 = (w_lo + 15u) & ~size_t(15);
    const int n_ctas = (n_out + kTileRows - 1) / kTileRows;

    if (w_valid_bytes < size_t(n_out) * w_rbytes) {
        *oob_count += 1;
        return;
    }

    for (int cta = 0; cta < n_ctas; ++cta) {
        const int m0 = cta * kTileRows;
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + kTileRows >= n_out);

        std::array<std::array<std::array<uint8_t, kSmemWStride>, kTileRows>, 2> sw{};
        std::array<std::array<uint8_t, kSmemXStride>, kTileCols> sx{};
        std::array<std::array<std::array<std::array<float, kRedStride>, kTileCols>, 4>, kWarpsK> sm_sum{};

        auto stage_w = [&](int c, int slot) {
            for (int tid = 0; tid < kStageWCount; ++tid) {
                const int st_row = tid / kStageWU4;
                const int st_seg = tid - st_row * kStageWU4;
                const bool st_ok = (m0 + st_row) < n_out;
                const size_t st_base = w_lo + size_t(st_ok ? (m0 + st_row) : 0) * w_rbytes;
                const size_t raw = st_base + size_t(c) * size_t(kBlockWBytes);
                const size_t base16 = raw & ~size_t(15);
                const size_t addr = base16 + size_t(st_seg) * 16u;
                const bool full16 = st_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                if (full16) {
                    if ((addr & 15u) != 0u || addr < w_lo || addr + 16u > w_hi) {
                        ++(*oob_count);
                    } else {
                        std::memcpy(&sw[slot][st_row][st_seg * 16], w_buf + addr, 16);
                    }
                } else {
                    if ((safe16 & 15u) != 0u || safe16 < w_lo || safe16 + 16u > w_hi) {
                        ++(*oob_count);
                    }
                    std::memset(&sw[slot][st_row][st_seg * 16], 0, 16);
                }
            }
        };

        auto stage_x = [&](int c) {
            for (int tid = kStageXBaseTid; tid < kThreadsPerCta; ++tid) {
                const int st_idx = tid - kStageXBaseTid;
                const int st_row = st_idx / kChunkXU4;
                const int st_seg = st_idx - st_row * kChunkXU4;
                const bool st_ok = st_row < T;
                if (st_ok) {
                    const size_t addr = size_t(st_row) * x_rbytes + size_t(c) * size_t(kChunkXBytes) +
                                        size_t(st_seg) * 16u;
                    if ((addr & 15u) != 0u || addr + 16u > x_valid_bytes) {
                        ++(*oob_count);
                    } else {
                        std::memcpy(&sx[st_row][st_seg * 16], x_bytes + addr, 16);
                    }
                } else {
                    std::memset(&sx[st_row][st_seg * 16], 0, 16);
                }
            }
        };

        auto edge_fixup = [&](int c, int slot) {
            if (!tile_has_edge || !(c == 0 || c == chunks - 1)) return;
            for (int tid = 0; tid < kStageWCount; ++tid) {
                const int st_row = tid / kStageWU4;
                const int st_seg = tid - st_row * kStageWU4;
                const bool st_ok = (m0 + st_row) < n_out;
                if (!st_ok) continue;
                const size_t st_base = w_lo + size_t(m0 + st_row) * w_rbytes;
                const size_t raw = st_base + size_t(c) * size_t(kBlockWBytes);
                const size_t base16 = raw & ~size_t(15);
                const size_t addr = base16 + size_t(st_seg) * 16u;
                if ((addr < w_lo) || (addr + 16u > w_hi)) {
                    const size_t lo = (addr > raw) ? addr : raw;
                    const size_t hi = (addr + 16u < raw + size_t(kBlockWBytes))
                                          ? (addr + 16u)
                                          : (raw + size_t(kBlockWBytes));
                    for (size_t p = lo; p < hi; ++p) {
                        if (p < w_lo || p >= w_hi) {
                            ++(*oob_count);
                        } else {
                            sw[slot][st_row][int(p - base16)] = w_buf[p];
                        }
                    }
                }
            }
        };

        // Per-thread working accumulators [tid][w4][c] (sum_w lives in sm_sum!)
        std::vector<std::array<std::array<float, 4>, 4>> tmp_w(kThreadsPerCta);
        for (int tid = 0; tid < kThreadsPerCta; ++tid) {
            for (int w4 = 0; w4 < 4; ++w4) {
                tmp_w[tid][w4] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        // Prefetch chunk 0 weights before pdl_wait()
        stage_w(0, 0);
        int chunk = 0;

        for (int step = 0; step < chunks; ++step) {
            const int cur = step & 1;
            const bool is_first_it = chunk_is_first_it(chunk);
            const bool is_last_it = chunk_is_last_it(chunk, chunks);
            const int nxt_chunk = next_chunk(chunk, chunks);

            // Stage current chunk's single-buffered sx while sw[cur] finishes arriving, then edge fixup + sync
            stage_x(chunk);
            edge_fixup(chunk, cur);

            // Overlap NEXT weight prefetch into sw[cur ^ 1] with THIS step's compute
            if (step + 1 < chunks) {
                stage_w(nxt_chunk, cur ^ 1);
            }

            // Simulate all 16 warps (KW=8 x TW=2) executing exact-4 mma.m16n8k16_z
            for (int warp = 0; warp < kWarpsK * kWarpsT; ++warp) {
                const int kw = warp & 7;
                const int tw = warp >> 3;
                const KwCoords kc = kw_coords(kw);

                // Per-lane A and B registers across all 32 lanes of this warp
                std::array<uint32_t, 32> a0_r0{}, a0_r1{}, a1_r0{}, a1_r1{}, xb0{}, xb1{};
                std::array<float, 32> d0_f{}, d1_f{}, d8_00_f{}, d8_01_f{}, d8_10_f{}, d8_11_f{};
                std::array<int, 32> sc0_r0_v{}, sc1_r0_v{}, sc0_r1_v{}, sc1_r1_v{};

                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const int r0 = m0 + g;
                    const int r1 = r0 + 8;
                    const bool v0 = r0 < n_out;
                    const bool v1 = r1 < n_out;
                    const uint32_t off0_base = uint32_t((w_lo + size_t(v0 ? r0 : 0) * w_rbytes) & 15u);
                    const uint32_t off1_base = uint32_t((w_lo + size_t(v1 ? r1 : 0) * w_rbytes) & 15u);
                    const uint32_t c2 = uint32_t(chunk << 1);
                    const uint32_t off0 = (off0_base + c2) & 15u;
                    const uint32_t off1 = (off1_base + c2) & 15u;
                    const uint8_t* blk0 = &sw[cur][g][off0];
                    const uint8_t* blk1 = &sw[cur][g + 8][off1];

                    const int t0 = tw * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const bool vt0 = t0 < T;
                    const bool vt1 = t1 < T;
                    const int tg = tw * 8 + g;

                    auto ld_fp16 = [](const uint8_t* p) {
                        uint16_t h = 0;
                        std::memcpy(&h, p, 2);
                        return f16_to_f32(h);
                    };
                    d0_f[lane] = v0 ? ld_fp16(blk0 + 208) : 0.0f;
                    d1_f[lane] = v1 ? ld_fp16(blk1 + 208) : 0.0f;
                    d8_00_f[lane] = vt0 ? ld_fp16(&sx[t0][kc.b0 * kBlockXBytes]) : 0.0f;
                    d8_01_f[lane] = vt1 ? ld_fp16(&sx[t1][kc.b0 * kBlockXBytes]) : 0.0f;
                    d8_10_f[lane] = vt0 ? ld_fp16(&sx[t0][kc.b1 * kBlockXBytes]) : 0.0f;
                    d8_11_f[lane] = vt1 ? ld_fp16(&sx[t1][kc.b1 * kBlockXBytes]) : 0.0f;

                    sc0_r0_v[lane] = v0 ? int(static_cast<int8_t>(blk0[192 + kc.sc0_idx])) : 0;
                    sc1_r0_v[lane] = v0 ? int(static_cast<int8_t>(blk0[192 + kc.sc1_idx])) : 0;
                    sc0_r1_v[lane] = v1 ? int(static_cast<int8_t>(blk1[192 + kc.sc0_idx])) : 0;
                    sc1_r1_v[lane] = v1 ? int(static_cast<int8_t>(blk1[192 + kc.sc1_idx])) : 0;

                    const uint32_t ql0 = v0 ? load_u32_b2_cpu(blk0 + kc.ql_off + tig * 4) : 0u;
                    const uint32_t ql1 = v1 ? load_u32_b2_cpu(blk1 + kc.ql_off + tig * 4) : 0u;
                    const uint32_t qh0 = v0 ? (load_u32_b2_cpu(blk0 + 128 + kc.qh_off + tig * 4) >> kc.vh_shift) : 0u;
                    const uint32_t qh1 = v1 ? (load_u32_b2_cpu(blk1 + 128 + kc.qh_off + tig * 4) >> kc.vh_shift) : 0u;

                    a0_r0[lane] = sub32_cpu((ql0 & 0x0F0F0F0Fu) | ((qh0 << 4) & 0x30303030u));
                    a0_r1[lane] = sub32_cpu((ql1 & 0x0F0F0F0Fu) | ((qh1 << 4) & 0x30303030u));
                    a1_r0[lane] = sub32_cpu(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u));
                    a1_r1[lane] = sub32_cpu(((ql1 >> 4) & 0x0F0F0F0Fu) | (qh1 & 0x30303030u));

                    std::memcpy(&xb0[lane], &sx[tg][kc.b0 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4], 4);
                    std::memcpy(&xb1[lane], &sx[tg][kc.b1 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4], 4);

                    const int tid = warp * 32 + lane;
                    if (is_first_it) {
                        for (int w4 = 0; w4 < 4; ++w4) tmp_w[tid][w4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    }
                }

                // Exact PTX mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 warp simulator
                auto run_mma = [&](const std::array<uint32_t, 32>& ar0,
                                   const std::array<uint32_t, 32>& ar1,
                                   const std::array<uint32_t, 32>& b_reg,
                                   int mask_w4,
                                   std::array<std::array<int32_t, 4>, 32>& d_out) {
                    int8_t A[16][16]{};
                    int8_t B[16][8]{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int tig = lane & 3;
                        const uint32_t bv = (tig == mask_w4) ? b_reg[lane] : 0u;
                        for (int k = 0; k < 4; ++k) {
                            A[g][tig * 4 + k]     = int8_t(int(((ar0[lane] >> (8 * k)) & 0xFFu) ^ 0x80u) - 128);
                            A[g + 8][tig * 4 + k] = int8_t(int(((ar1[lane] >> (8 * k)) & 0xFFu) ^ 0x80u) - 128);
                            B[tig * 4 + k][g]     = int8_t(int(((bv >> (8 * k)) & 0xFFu) ^ 0x80u) - 128);
                        }
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int tig = lane & 3;
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        for (int k = 0; k < 16; ++k) {
                            d0 += int32_t(A[g][k])     * int32_t(B[k][2 * tig]);
                            d1 += int32_t(A[g][k])     * int32_t(B[k][2 * tig + 1]);
                            d2 += int32_t(A[g + 8][k]) * int32_t(B[k][2 * tig]);
                            d3 += int32_t(A[g + 8][k]) * int32_t(B[k][2 * tig + 1]);
                        }
                        d_out[lane] = {d0, d1, d2, d3};
                    }
                };

                for (int w4 = 0; w4 < 4; ++w4) {
                    std::array<std::array<int32_t, 4>, 32> dp0{}, dp1{};
                    run_mma(a0_r0, a0_r1, xb0, w4, dp0);
                    run_mma(a1_r0, a1_r1, xb1, w4, dp1);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = warp * 32 + lane;
                        float s0 = fma_mode(d8_00_f[lane], i2f_small_cpu(dp0[lane][0] * sc0_r0_v[lane] + kI2fMagic), 0.0f, use_fma, ftz);
                        float s1 = fma_mode(d8_01_f[lane], i2f_small_cpu(dp0[lane][1] * sc0_r0_v[lane] + kI2fMagic), 0.0f, use_fma, ftz);
                        float s2 = fma_mode(d8_00_f[lane], i2f_small_cpu(dp0[lane][2] * sc0_r1_v[lane] + kI2fMagic), 0.0f, use_fma, ftz);
                        float s3 = fma_mode(d8_01_f[lane], i2f_small_cpu(dp0[lane][3] * sc0_r1_v[lane] + kI2fMagic), 0.0f, use_fma, ftz);

                        s0 = fma_mode(d8_10_f[lane], i2f_small_cpu(dp1[lane][0] * sc1_r0_v[lane] + kI2fMagic), s0, use_fma, ftz);
                        s1 = fma_mode(d8_11_f[lane], i2f_small_cpu(dp1[lane][1] * sc1_r0_v[lane] + kI2fMagic), s1, use_fma, ftz);
                        s2 = fma_mode(d8_10_f[lane], i2f_small_cpu(dp1[lane][2] * sc1_r1_v[lane] + kI2fMagic), s2, use_fma, ftz);
                        s3 = fma_mode(d8_11_f[lane], i2f_small_cpu(dp1[lane][3] * sc1_r1_v[lane] + kI2fMagic), s3, use_fma, ftz);

                        tmp_w[tid][w4][0] = fma_mode(d0_f[lane], s0, tmp_w[tid][w4][0], use_fma, ftz);
                        tmp_w[tid][w4][1] = fma_mode(d0_f[lane], s1, tmp_w[tid][w4][1], use_fma, ftz);
                        tmp_w[tid][w4][2] = fma_mode(d1_f[lane], s2, tmp_w[tid][w4][2], use_fma, ftz);
                        tmp_w[tid][w4][3] = fma_mode(d1_f[lane], s3, tmp_w[tid][w4][3], use_fma, ftz);
                    }
                }

                if (is_last_it) {
                    const int w_idx = chunk_warp(chunk);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = warp * 32 + lane;
                        const int g = lane >> 2;
                        const int tig = lane & 3;
                        const int t0 = tw * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        for (int w4 = 0; w4 < 4; ++w4) {
                            if (w_idx == 0) {
                                sm_sum[kw][w4][t0][g]     = tmp_w[tid][w4][0];
                                sm_sum[kw][w4][t1][g]     = tmp_w[tid][w4][1];
                                sm_sum[kw][w4][t0][g + 8] = tmp_w[tid][w4][2];
                                sm_sum[kw][w4][t1][g + 8] = tmp_w[tid][w4][3];
                            } else {
                                sm_sum[kw][w4][t0][g]     = fadd_mode(sm_sum[kw][w4][t0][g],     tmp_w[tid][w4][0], ftz);
                                sm_sum[kw][w4][t1][g]     = fadd_mode(sm_sum[kw][w4][t1][g],     tmp_w[tid][w4][1], ftz);
                                sm_sum[kw][w4][t0][g + 8] = fadd_mode(sm_sum[kw][w4][t0][g + 8], tmp_w[tid][w4][2], ftz);
                                sm_sum[kw][w4][t1][g + 8] = fadd_mode(sm_sum[kw][w4][t1][g + 8], tmp_w[tid][w4][3], ftz);
                            }
                        }
                    }
                }
            }
            chunk = nxt_chunk;
        }

        if (chunks < 4) {
            for (int tid = 0; tid < kThreadsPerCta; ++tid) {
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int kw = warp & 7;
                const int tw = warp >> 3;
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int t0 = tw * 8 + 2 * tig;
                const int t1 = t0 + 1;
                for (int wr = chunks; wr < 4; ++wr) {
                    for (int w4 = 0; w4 < 4; ++w4) {
                        sm_sum[kw][w4][t0][g]     = fadd_mode(sm_sum[kw][w4][t0][g],     0.0f, ftz);
                        sm_sum[kw][w4][t1][g]     = fadd_mode(sm_sum[kw][w4][t1][g],     0.0f, ftz);
                        sm_sum[kw][w4][t0][g + 8] = fadd_mode(sm_sum[kw][w4][t0][g + 8], 0.0f, ftz);
                        sm_sum[kw][w4][t1][g + 8] = fadd_mode(sm_sum[kw][w4][t1][g + 8], 0.0f, ftz);
                    }
                }
            }
        }

        // Single-pass epilogue directly from sm_sum[8][4][16][16]
        for (int tid = 0; tid < 256; ++tid) {
            const int erow = tid & 15;
            const int ecol = tid >> 4;
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                auto red_w4 = [&](int w4) {
                    return fadd_mode(
                        fadd_mode(fadd_mode(sm_sum[0][w4][ecol][erow], sm_sum[4][w4][ecol][erow], ftz),
                                  fadd_mode(sm_sum[2][w4][ecol][erow], sm_sum[6][w4][ecol][erow], ftz), ftz),
                        fadd_mode(fadd_mode(sm_sum[1][w4][ecol][erow], sm_sum[5][w4][ecol][erow], ftz),
                                  fadd_mode(sm_sum[3][w4][ecol][erow], sm_sum[7][w4][ecol][erow], ftz), ftz),
                        ftz);
                };
                const float s02 = fadd_mode(red_w4(0), red_w4(2), ftz);
                const float s13 = fadd_mode(red_w4(1), red_w4(3), ftz);
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = fadd_mode(s02, s13, ftz);
            }
        }
    }
}

void test_parser_and_eligibility() {
    check(parse_mode(nullptr) == 0, "parse_mode(nullptr) == 0");
    check(parse_mode("") == 0, "parse_mode(\"\") == 0");
    check(parse_mode("0") == 0, "parse_mode(\"0\") == 0");
    check(parse_mode("1") == 1, "parse_mode(\"1\") == 1");
    check(parse_mode("2") == 2, "parse_mode(\"2\") == 2");
    check(parse_mode("3") == 0, "parse_mode(\"3\") rejected");
    check(parse_mode("01") == 0, "parse_mode(\"01\") rejected");
    check(parse_mode("10") == 0, "parse_mode(\"10\") rejected");
    check(parse_mode("true") == 0, "parse_mode(\"true\") rejected");
    check(parse_mode("-1") == 0, "parse_mode(\"-1\") rejected");
    check(parse_mode(" 1") == 0, "parse_mode(\" 1\") rejected");

    check(min_n_out_for_mode(0) == 0, "min_n_out_for_mode(0) == 0");
    check(min_n_out_for_mode(1) == 256, "min_n_out_for_mode(1) == 256");
    check(min_n_out_for_mode(2) == 1024, "min_n_out_for_mode(2) == 1024");
    check(min_n_out_for_mode(3) == 0, "min_n_out_for_mode(3) == 0");

    // Positive controls for mode 1 & 2 (all 2B-aligned w_addr residues {0,2,4,6,8,10,12,14})
    for (std::uintptr_t w_off = 0; w_off < 16; w_off += 2) {
        check(eligible(1, true, 2048, 248320, 16, 16, 0x1000u + w_off, 0x2000u, 0x3000u, true, true),
              "eligible mode=1 lm_head even w_addr");
        check(eligible(2, true, 2048, 248320, 16, 16, 0x1000u + w_off, 0x2000u, 0x3000u, true, true),
              "eligible mode=2 lm_head even w_addr");
    }
    for (int nc = 9; nc <= 16; ++nc) {
        check(eligible(1, true, 256, 256, nc, 16, 0x1002u, 0x2000u, 0x3004u, true, true), "eligible mode=1 ncols=9..16");
        check(eligible(2, true, 2048, 1024, nc, 16, 0x100Eu, 0x2000u, 0x3008u, true, true), "eligible mode=2 ncols=9..16");
    }

    // Negative controls
    check(!eligible(0, true, 2048, 248320, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "mode=0 disabled");
    check(!eligible(1, false, 2048, 248320, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "multi_exact=false rejected");
    check(!eligible(1, true, 2048, 248320, 16, 16, 0x1000u, 0x2000u, 0x3000u, false, true), "host mem rejected");
    check(!eligible(1, true, 2048, 248320, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, false), "pre-sm80 rejected");
    check(!eligible(1, true, 128, 248320, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "n_in < 256 rejected");
    check(!eligible(1, true, 384, 248320, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "n_in % 256 != 0 rejected");
    check(!eligible(1, true, 2048, 255, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "mode=1 n_out < 256 rejected");
    check(!eligible(2, true, 2048, 1023, 16, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "mode=2 n_out < 1024 rejected");
    check(!eligible(1, true, 2048, 248320, 8, 16, 0x1000u, 0x2000u, 0x3000u, true, true), "ncols=8 rejected");
    check(!eligible(1, true, 2048, 248320, 17, 32, 0x1000u, 0x2000u, 0x3000u, true, true), "ncols=17 rejected");
    check(!eligible(1, true, 2048, 248320, 16, 8, 0x1000u, 0x2000u, 0x3000u, true, true), "narrow max_cols=8 rejected");
    check(!eligible(1, true, 2048, 248320, 16, 16, 0x1001u, 0x2000u, 0x3000u, true, true), "odd w_addr rejected");
    check(!eligible(1, true, 2048, 248320, 16, 16, 0x1000u, 0x2004u, 0x3000u, true, true), "unaligned x_addr rejected");
    check(!eligible(1, true, 2048, 248320, 16, 16, 0x1000u, 0x2000u, 0x3002u, true, true), "unaligned y_addr rejected");

    // blocks_dense_tc precedence checks (must ONLY fire for Q6_K=14, multi_exact=true, n_out>=min_n_out, ncols=9..16)
    check(blocks_dense_tc(1, true, kTypeQ6K, 256, 9, 16), "blocks_dense_tc mode=1 Q6_K n_out=256 ncols=9");
    check(blocks_dense_tc(2, true, kTypeQ6K, 1024, 16, 16), "blocks_dense_tc mode=2 Q6_K n_out=1024 ncols=16");
    check(blocks_dense_tc(2, true, kTypeQ6K, 248320, 16, 16), "blocks_dense_tc mode=2 lm_head ncols=16");
    check(!blocks_dense_tc(0, true, kTypeQ6K, 248320, 16, 16), "blocks_dense_tc mode=0 false");
    check(!blocks_dense_tc(1, false, kTypeQ6K, 248320, 16, 16), "blocks_dense_tc multi_exact=false does not block");
    check(!blocks_dense_tc(1, true, kTypeQ6K, 255, 16, 16), "blocks_dense_tc mode=1 n_out<256 does not block");
    check(!blocks_dense_tc(2, true, kTypeQ6K, 512, 16, 16), "blocks_dense_tc mode=2 n_out<1024 does not block");
    check(!blocks_dense_tc(2, true, kTypeQ6K, 1023, 16, 16), "blocks_dense_tc mode=2 n_out=1023 does not block");
    check(!blocks_dense_tc(1, true, 8, 2048, 16, 16), "blocks_dense_tc does not block Q8_0");
    check(!blocks_dense_tc(1, true, 12, 2048, 16, 16), "blocks_dense_tc does not block Q4_K");
    check(!blocks_dense_tc(1, true, 13, 2048, 16, 16), "blocks_dense_tc does not block Q5_K");
    check(!blocks_dense_tc(1, true, 23, 2048, 16, 16), "blocks_dense_tc does not block IQ4_XS");
    check(!blocks_dense_tc(1, true, kTypeQ6K, 248320, 8, 16), "blocks_dense_tc ncols=8 false");
    check(!blocks_dense_tc(1, true, kTypeQ6K, 248320, 17, 32), "blocks_dense_tc ncols=17 false");
    check(!blocks_dense_tc(1, true, kTypeQ6K, 248320, 16, 8), "blocks_dense_tc narrow max_cols=8 false");
}

void test_sub32_pack_and_i2f_small_exhaustive() {
    // Exhaustive sub32_bytes check across all 64 6-bit codes in all 4 lanes simultaneously
    int sub32_err = 0;
    for (uint32_t c0 = 0; c0 < 64; ++c0) {
        const uint32_t c1 = (c0 * 7u + 13u) & 63u;
        const uint32_t c2 = (c0 * 19u + 5u) & 63u;
        const uint32_t c3 = 63u - c0;
        const uint32_t packed = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        const uint32_t fast = sub32_cpu(packed);
        const uint32_t ref = static_cast<uint32_t>(vsubss4_sub32_ref(packed));
        if (fast != ref) ++sub32_err;
    }
    check(sub32_err == 0, "sub32_bytes exhaustive 0..63 exact match to __vsubss4(..., 0x20202020)");

    // Exhaustive pack/unpack int8 across all 256 signed values
    int pack_err = 0;
    for (int v = -128; v <= 127; ++v) {
        const uint8_t b = static_cast<uint8_t>(static_cast<int8_t>(v));
        const uint32_t p = pack_s8_cpu(b, uint8_t(b ^ 0x55u), uint8_t(~b), b);
        if (unpack_s8_cpu<0>(p) != v) ++pack_err;
        if (unpack_s8_cpu<1>(p) != int(static_cast<int8_t>(b ^ 0x55u))) ++pack_err;
        if (unpack_s8_cpu<2>(p) != int(static_cast<int8_t>(~b))) ++pack_err;
        if (unpack_s8_cpu<3>(p) != v) ++pack_err;
    }
    check(pack_err == 0, "pack_s8 / unpack_s8 exhaustive [-128..127] exact");

    // Exhaustive i2f_small over full Q6_K dp*sc range [-2^21 .. +2^21] (4,194,305 values!)
    int i2f_err = 0;
    constexpr int32_t kMaxProd = 4 * 32 * 128 * 128;  // 2,097,152 = 2^21
    for (int32_t v = -kMaxProd; v <= kMaxProd; ++v) {
        const float got = i2f_small_cpu(v + kI2fMagic);
        const float exp = static_cast<float>(v);
        if (f2u(got) != f2u(exp)) ++i2f_err;
    }
    check(i2f_err == 0, "i2f_small exhaustive [-2^21, +2^21] bit-exact (incl. +0.0f)");
}

void test_coords_schedule_and_bank_conflicts() {
    // Verify kw_coords(0..7) x w4(0..3) matches Q6KTraits::load for all 32 lanes
    int coord_err = 0;
    for (int kw = 0; kw < 8; ++kw) {
        const KwCoords kc = kw_coords(kw);
        for (int w4 = 0; w4 < 4; ++w4) {
            const int iqs = 4 * kw + w4;
            const int ref_b0 = 4 * (iqs / 16) + (iqs % 16) / 8;
            const int ref_sc0 = 8 * (iqs / 16) + (iqs % 16) / 4;
            const int ref_vhs = 2 * ((iqs % 16) / 8);
            const int ref_ql_byte = 4 * iqs;
            const int ref_qh_byte = 4 * (8 * (iqs / 16) + (iqs % 8));
            if (kc.b0 != ref_b0 || kc.b1 != ref_b0 + 2 || kc.sc0_idx != ref_sc0 ||
                kc.sc1_idx != ref_sc0 + 4 || kc.vh_shift != ref_vhs ||
                (kc.ql_off + 4 * w4) != ref_ql_byte || (kc.qh_off + 4 * w4) != ref_qh_byte) {
                ++coord_err;
            }
        }
    }
    check(coord_err == 0, "kw_coords bijection matches Q6KTraits::load for all 32 lanes");

    // Verify chunk traversal schedule matches native_mmvq_multi_kernel (w=0..3, it=0..nit-1) for chunks=1..64
    int sched_err = 0;
    for (int chunks = 1; chunks <= 64; ++chunks) {
        std::vector<int> expected;
        for (int w = 0; w < 4; ++w) {
            for (int kbx = w; kbx < chunks; kbx += 4) expected.push_back(kbx);
        }
        std::vector<int> got;
        int cur = 0;
        for (int step = 0; step < chunks; ++step) {
            got.push_back(cur);
            const bool first_ref = (cur < 4);
            const bool last_ref = (cur + 4 >= chunks);
            if (chunk_is_first_it(cur) != first_ref || chunk_is_last_it(cur, chunks) != last_ref ||
                chunk_warp(cur) != (cur & 3)) {
                ++sched_err;
            }
            cur = next_chunk(cur, chunks);
        }
        if (got != expected) ++sched_err;
    }
    check(sched_err == 0, "single-register chunk traversal matches WARPS=4 order for chunks=1..64");

    // Verify ZERO SMEM bank conflicts on sw (240B stride), sx (304B stride), and u.red (16-float stride)
    int sw_conflicts = 0;
    for (int off = 0; off < 16; off += 2) {
        std::array<int, 32> banks{};
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int byte_addr = g * kSmemWStride + off + tig * 4;
            const int bank = (byte_addr >> 2) & 31;
            if (++banks[bank] > 1) ++sw_conflicts;
        }
    }
    check(sw_conflicts == 0, "sw stride 240B has 0 bank conflicts across g=0..7, tig=0..3 for all even off");

    int sx_conflicts = 0;
    for (int b = 0; b < 8; ++b) {
        for (int h16 = 0; h16 < 2; ++h16) {
            std::array<int, 32> banks{};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int byte_addr = g * kSmemXStride + b * kBlockXBytes + 4 + h16 * 16 + tig * 4;
                const int bank = (byte_addr >> 2) & 31;
                if (++banks[bank] > 1) ++sx_conflicts;
            }
        }
    }
    check(sx_conflicts == 0, "sx stride 304B has 0 bank conflicts across all b=0..7, half16=0..1");

    int red_conflicts = 0;
    for (int kw = 0; kw < kWarpsK; ++kw) {
        for (int w4 = 0; w4 < 4; ++w4) {
            // Single-pass epilogue read: warp of 32 threads has tid = 32*w + lane -> erow = tid & 15, ecol = tid >> 4
            for (int warp = 0; warp < 8; ++warp) {
                std::array<int, 32> banks{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid = warp * 32 + lane;
                    const int erow = tid & 15;
                    const int ecol = tid >> 4;
                    const int word = ((kw * 4 + w4) * kTileCols + ecol) * kRedStride + erow;
                    if (++banks[word & 31] > 1) ++red_conflicts;
                }
            }
        }
    }
    check(red_conflicts == 0, "sm.sum single-pass epilogue read has 0 bank conflicts across all 32 lanes");
}

void fill_random_q6k_q81(std::mt19937& rng, std::vector<uint8_t>& w_buf, size_t w_lo_off,
                         std::vector<uint8_t>& x_bytes, int n_in, int n_out, int ncols) {
    const int chunks = n_in / kBlockElems;
    const size_t w_total = size_t(n_out) * size_t(chunks) * size_t(kBlockWBytes);
    const size_t x_total = size_t(ncols) * size_t(n_in / 32) * size_t(kBlockXBytes);
    // Surround w with canary bytes (0xA5) before w_lo_off and after w_hi to catch any OOB read
    w_buf.assign(w_lo_off + w_total + 64u, 0xA5u);
    x_bytes.assign(x_total, 0u);

    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> s8_dist(-128, 127);
    std::uniform_int_distribution<int> q8_dist(-127, 127);
    std::normal_distribution<float> scale_dist(0.0f, 0.03f);

    for (size_t blk = 0; blk < size_t(n_out) * size_t(chunks); ++blk) {
        uint8_t* p = w_buf.data() + w_lo_off + blk * size_t(kBlockWBytes);
        for (int i = 0; i < 192; ++i) p[i] = uint8_t(byte_dist(rng));
        for (int i = 0; i < 16; ++i) p[192 + i] = uint8_t(int8_t(s8_dist(rng)));
        const uint16_t d = f32_to_f16(scale_dist(rng));
        std::memcpy(p + 208, &d, 2);
    }
    for (size_t blk = 0; blk < size_t(ncols) * size_t(n_in / 32); ++blk) {
        uint8_t* p = x_bytes.data() + blk * size_t(kBlockXBytes);
        const uint16_t d = f32_to_f16(std::fabs(scale_dist(rng)));
        const uint16_t s = f32_to_f16(scale_dist(rng));
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &s, 2);
        for (int i = 0; i < 32; ++i) p[4 + i] = uint8_t(int8_t(q8_dist(rng)));
    }
}

void test_bit_exact_parity_all_shapes() {
    std::mt19937 rng(20261214);
    struct Shape { int n_in; int n_out; int ncols; size_t w_off; bool fma; bool ftz; };
    const Shape shapes[] = {
        // Edge-case chunks < 4 (signed-zero warp-fold parity) & odd/tail n_out & unaligned w_lo
        {256,   1,  9, 14, true,  false},
        {256,  15, 10,  2, true,  false},
        {256,  16, 11,  6, false, false},
        {512,  17, 12,  4, true,  true },
        {768,  31, 13,  8, true,  false},
        // chunks == 5 (tests chunk == chunks-1 arriving at step=1, NOT final step!)
        {1280, 33, 14, 10, true,  false},
        {1280, 16, 15, 12, true,  true },
        // lm_head K=2048 across all even base alignments + odd/multiple n_out + all ncols 9..16
        {2048, 16,  9,  0, true,  false},
        {2048, 32, 10,  2, true,  false},
        {2048, 17, 11,  4, true,  true },
        {2048, 33, 12,  6, false, false},
        {2048, 48, 13,  8, true,  false},
        {2048, 19, 14, 10, true,  false},
        {2048, 31, 15, 12, true,  true },
        {2048, 48, 16, 14, true,  false},
        // Flash-Next K=2560 (rbytes = 2100 = 4 mod 16 -> varying row offsets!) and K=4096
        {2560, 35, 16,  0, true,  false},
        {2560, 33, 13,  6, true,  true },
        {4096, 19, 16,  0, true,  false},
    };

    for (const auto& s : shapes) {
        std::vector<uint8_t> w_buf, x_bytes;
        fill_random_q6k_q81(rng, w_buf, s.w_off, x_bytes, s.n_in, s.n_out, s.ncols);
        const size_t w_valid = size_t(s.n_out) * size_t(s.n_in / kBlockElems) * size_t(kBlockWBytes);

        std::vector<float> y_ref(size_t(s.ncols) * size_t(s.n_out), -123.0f);
        std::vector<float> y_cand(size_t(s.ncols) * size_t(s.n_out), 456.0f);

        stock_mmvq_q6k_oracle(w_buf.data() + s.w_off, x_bytes.data(), y_ref.data(),
                              s.n_in, s.n_out, s.ncols, s.fma, s.ftz);
        int oob = 0;
        replay_q6k_tc_exact(w_buf.data(), s.w_off, w_valid, x_bytes.data(), x_bytes.size(),
                            y_cand.data(), s.n_in, s.n_out, s.ncols, s.fma, s.ftz, &oob);
        check(oob == 0, "0 OOB global reads on unaligned Q6_K shape");

        int diffs = 0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            if (f2u(y_ref[i]) != f2u(y_cand[i])) ++diffs;
        }
        check(diffs == 0, "0-ULP bit-exact parity vs stock Q6KTraits oracle");
    }
}

void test_special_values_extremes_and_negative_control() {
    // 1. Adversarial extreme int32 range (vi = -32, u = -128, sc = -128 -> dp = +16384, dp*sc = -2^21;
    //    and vi = -32, u = +127, sc = -128) + IEEE specials (-0.0f, subnormals, +Inf, -Inf, qNaN)
    const uint16_t special_h[] = {
        0x0000u,  // +0.0
        0x8000u,  // -0.0
        0x0001u,  // +min subnormal
        0x8001u,  // -min subnormal
        0x3C00u,  // +1.0
        0xBC00u,  // -1.0
        0x7C00u,  // +Inf
        0xFC00u,  // -Inf
        0x7E00u,  // qNaN
    };
    for (int chunks : {1, 2, 3, 4, 8}) {
        const int n_in = chunks * kBlockElems;
        const int n_out = 18;
        const int ncols = 11;
        const size_t w_off = 14u;
        const size_t w_total = size_t(n_out) * size_t(chunks) * size_t(kBlockWBytes);
        std::vector<uint8_t> w_buf(w_off + w_total + 32u, 0xCCu);
        std::vector<uint8_t> x_bytes(size_t(ncols) * size_t(n_in / 32) * size_t(kBlockXBytes), 0u);

        for (int r = 0; r < n_out; ++r) {
            for (int c = 0; c < chunks; ++c) {
                uint8_t* p = w_buf.data() + w_off + (size_t(r) * size_t(chunks) + size_t(c)) * size_t(kBlockWBytes);
                if (r == 0) {
                    // All 6-bit codes == 0 -> vi = -32 everywhere, sc = -128 everywhere -> extreme |dp*sc| = 2^21
                    std::memset(p, 0x00, 192);
                    std::memset(p + 192, 0x80, 16);
                    const uint16_t d = 0x3C00u;  // 1.0
                    std::memcpy(p + 208, &d, 2);
                } else if (r == 1) {
                    // All 6-bit codes == 63 -> vi = +31 everywhere, sc = +127 everywhere
                    std::memset(p, 0xFF, 192);
                    std::memset(p + 192, 0x7F, 16);
                    const uint16_t d = 0x8000u;  // -0.0
                    std::memcpy(p + 208, &d, 2);
                } else {
                    const uint8_t pat = uint8_t((r * 37 + c * 13) & 0xFF);
                    std::memset(p, pat, 192);
                    for (int s = 0; s < 16; ++s) p[192 + s] = uint8_t(int8_t(((r + s + c) & 1) ? -128 : 127));
                    const uint16_t d = special_h[(r + c) % 9];
                    std::memcpy(p + 208, &d, 2);
                }
            }
        }
        for (int col = 0; col < ncols; ++col) {
            for (int b = 0; b < n_in / 32; ++b) {
                uint8_t* p = x_bytes.data() + (size_t(col) * size_t(n_in / 32) + size_t(b)) * size_t(kBlockXBytes);
                const uint16_t dx = (col == 0) ? 0x3C00u : special_h[(col + b) % 9];
                std::memcpy(p, &dx, 2);
                std::memset(p + 4, (col == 0) ? 0x80 : ((col & 1) ? 0x7F : 0x00), 32);
            }
        }

        std::vector<float> y_ref(size_t(ncols) * size_t(n_out)), y_cand(size_t(ncols) * size_t(n_out));
        stock_mmvq_q6k_oracle(w_buf.data() + w_off, x_bytes.data(), y_ref.data(), n_in, n_out, ncols, true, false);
        int oob = 0;
        replay_q6k_tc_exact(w_buf.data(), w_off, w_total, x_bytes.data(), x_bytes.size(),
                            y_cand.data(), n_in, n_out, ncols, true, false, &oob);
        check(oob == 0, "special/extreme values 0 OOB");
        int diffs = 0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            const bool both_nan = std::isnan(y_ref[i]) && std::isnan(y_cand[i]);
            if (!both_nan && f2u(y_ref[i]) != f2u(y_cand[i])) ++diffs;
        }
        check(diffs == 0, "0-ULP special & extreme (-128, -0.0f, subnormal, Inf, NaN) parity");
    }

    // 2. Negative control: prove dense_i8_tc_q6k_bm16_cpasync_kernel's 16-element MMA
    //    (dw = d * sc; acc += (dw * dx) * float(sum_16)) DOES differ from 0-ULP Q6KTraits!
    std::mt19937 rng(42);
    const int n_in = 2048;
    const int n_neg_rows = 16;
    const int chunks = n_in / kBlockElems;
    std::vector<uint8_t> w_buf, x_bytes;
    fill_random_q6k_q81(rng, w_buf, 0, x_bytes, n_in, n_neg_rows, 1);

    std::vector<float> y_exact_v(size_t(n_neg_rows), 0.0f);
    stock_mmvq_q6k_oracle(w_buf.data(), x_bytes.data(), y_exact_v.data(), n_in, n_neg_rows, 1, true, false);

    // Non-exact dense_q6k_cpasync 16-element MMA accumulation:
    int neg_diffs = 0;
    for (int r = 0; r < n_neg_rows; ++r) {
        const uint8_t* w_row = w_buf.data() + size_t(r) * size_t(chunks) * size_t(kBlockWBytes);
        float y_tc16 = 0.0f;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const uint8_t* blk = w_row + size_t(chunk) * size_t(kBlockWBytes);
            uint16_t db = 0;
            std::memcpy(&db, blk + 208, 2);
            const float d_all = f16_to_f32(db);
            for (int n = 0; n < 2; ++n) {
                for (int qid = 0; qid < 4; ++qid) {
                    const int b = 4 * n + qid;
                    const uint8_t* xb = x_bytes.data() + size_t(chunk * 8 + b) * size_t(kBlockXBytes);
                    uint16_t dxb = 0;
                    std::memcpy(&dxb, xb, 2);
                    const float dx = f16_to_f32(dxb);
                    for (int h16 = 0; h16 < 2; ++h16) {
                        const int sub = 2 * b + h16;
                        const float dw = d_all * float(static_cast<int8_t>(blk[192 + sub]));
                        int32_t sum16 = 0;
                        for (int l = 0; l < 16; ++l) {
                            const int pos = h16 * 16 + l;
                            const uint8_t ql = blk[64 * n + ((qid & 1) ? 32 : 0) + pos];
                            const uint8_t qh = blk[128 + 32 * n + pos];
                            const int lo = (qid < 2) ? (ql & 0x0F) : ((ql >> 4) & 0x0F);
                            const int hi = ((qh >> (2 * qid)) & 0x03) << 4;
                            const int q6 = (lo | hi) - 32;
                            const int q8 = int(static_cast<int8_t>(xb[4 + pos]));
                            sum16 += q6 * q8;
                        }
                        y_tc16 = std::fmaf(dw * dx, float(sum16), y_tc16);
                    }
                }
            }
        }
        if (f2u(y_exact_v[size_t(r)]) != f2u(y_tc16)) ++neg_diffs;
    }
    check(neg_diffs >= 8,
          "negative control: 16-elem dense_q6k_cpasync differs from 0-ULP Q6KTraits (proves exact-4 mma needed)");
}

}  // namespace

int main() {
    test_parser_and_eligibility();
    test_sub32_pack_and_i2f_small_exhaustive();
    test_coords_schedule_and_bank_conflicts();
    test_bit_exact_parity_all_shapes();
    test_special_values_extremes_and_negative_control();
    std::printf("q6k_tc_exact_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
