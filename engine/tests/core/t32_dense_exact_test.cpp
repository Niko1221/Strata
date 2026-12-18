// engine/tests/core/t32_dense_exact_test.cpp
// Exhaustive CPU contract, SMEM 0-bank-conflict audit, cp.async coverage audit,
// and full 512-thread PTX mma.m8n8k16_z bitwise 0-ULP simulators for BOTH
// q8_0_tc_exact_w32_fast_kernel and q6k_tc_exact_w32_kernel (STRATA_T32_DENSE_EXACT=1|2|3).
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/t32_dense_exact_contract.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <tuple>
#include <vector>

namespace {

using namespace strata::kernels::t32_dense_exact;

int g_pass = 0;
int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (cond) ++g_pass;
    else { ++g_fail; std::fprintf(stderr, "[FAIL] %s\n", msg); }
}

uint32_t f32_bits(float v) { uint32_t b = 0; std::memcpy(&b, &v, 4); return b; }
float bits_f32(uint32_t b) { float v = 0.0f; std::memcpy(&v, &b, 4); return v; }

float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) return bits_f32(sign);
        float m = float(mant) * (1.0f / 16777216.0f);
        return sign ? -m : m;
    }
    if (exp == 31) return bits_f32(sign | 0x7f800000u | (mant << 13));
    return bits_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

uint16_t f32_to_f16_rn(float f) {
    const uint32_t x = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x7f800000u) return absx == 0x7f800000u ? uint16_t(sign | 0x7c00u) : uint16_t(sign | 0x7e00u);
    if (absx > 0x477fefffu) return uint16_t(sign | 0x7c00u);
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return uint16_t(sign);
        const int exp = int(absx >> 23) - 127;
        const uint32_t mant = (absx & 0x7fffffu) | 0x800000u;
        const int shift = -14 - exp + 13;
        uint32_t hm = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (hm & 1u))) ++hm;
        return uint16_t(sign | hm);
    }
    const uint32_t exp = ((absx >> 23) - 112u) << 10;
    uint32_t mant = (absx >> 13) & 0x3ffu;
    const uint32_t rem = absx & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x400u) return uint16_t(sign | (exp + 0x400u));
    }
    return uint16_t(sign | exp | mant);
}

constexpr int32_t kI2fMagic = 0x4b400000;
float i2f_small_host(int32_t v) { return bits_f32(uint32_t(v)) - 12582912.0f; }
uint32_t funnelshift_r_host(uint32_t lo, uint32_t hi, uint32_t s) {
    s &= 31u; return s == 0u ? lo : ((lo >> s) | (hi << (32u - s)));
}
uint32_t q6_sub32_host(uint32_t u) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = uint8_t(((u >> (8 * i)) & 0xffu) - 32u);
        out |= uint32_t(b) << (8 * i);
    }
    return out;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint32_t next_u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return uint32_t((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    int8_t next_i8() { return int8_t(int32_t(next_u32() & 0xffu) - 128); }
    uint16_t next_f16(bool adv) {
        const uint32_t r = next_u32();
        if (adv && (r & 15u) == 0u) return 0x8000u;
        if ((r & 31u) == 1u) return 0x0000u;
        return f32_to_f16_rn((float(int32_t(r & 0xffffu) - 32768) / 32768.0f) * 0.25f);
    }
};

// Exact PTX 9.5 mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 simulator
void sim_mma_m8n8k16_z(const std::array<uint32_t, 32>& a0_lane,
                       const std::array<uint32_t, 32>& b0_lane,
                       std::array<std::array<int32_t, 2>, 32>& d_lane) {
    int8_t A[8][16] = {}, B[16][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, tig = lane & 3;
        for (int k = 0; k < 4; ++k) {
            A[g][tig * 4 + k] = int8_t((a0_lane[size_t(lane)] >> (k * 8)) & 0xffu);
            B[tig * 4 + k][g] = int8_t((b0_lane[size_t(lane)] >> (k * 8)) & 0xffu);
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, tig = lane & 3;
        for (int ci = 0; ci < 2; ++ci) {
            int32_t acc = 0;
            for (int k = 0; k < 16; ++k) acc += int32_t(A[g][k]) * int32_t(B[k][2 * tig + ci]);
            d_lane[size_t(lane)][size_t(ci)] = acc;
        }
    }
}

bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_bits(a[i]) != f32_bits(b[i])) return false;
    return true;
}

// ============================================================================
// Part 1: Env parsing, eligibility, cp.async bijections & 0-bank-conflict audit
// ============================================================================
void test_contract_and_smem() {
    expect(parse_mode(nullptr, true) == 0, "nullptr -> 0");
    expect(parse_mode("", true) == 0, "empty -> 0");
    expect(parse_mode("0", true) == 0, "'0' -> 0");
    expect(parse_mode("4", true) == 0, "'4' -> 0");
    expect(parse_mode("1a", true) == 0, "'1a' -> 0");
    expect(parse_mode("1", false) == 0, "non-CUDA -> 0");
    expect(parse_mode("1", true) == 1 && q8_enabled(1) && q6_enabled(1), "mode 1 enables both Q8 & Q6K");
    expect(parse_mode("2", true) == 2 && !q8_enabled(2) && q6_enabled(2), "mode 2 enables Q6K only");
    expect(parse_mode("3", true) == 3 && q8_enabled(3) && !q6_enabled(3), "mode 3 enables Q8 only");

    const std::uintptr_t A16 = 0x10000u;
    expect(!eligible_q8_multi(0, true, 2048, 32, 32, A16, A16, A16, 2048, 0, 0, 0, 0, 0, 0, true), "Q8 mode=0 -> false");
    expect(!eligible_q8_multi(2, true, 2048, 32, 32, A16, A16, A16, 2048, 0, 0, 0, 0, 0, 0, true), "Q8 mode=2 -> false");
    expect(!eligible_q8_multi(1, true, 2048, 16, 32, A16, A16, A16, 2048, 0, 0, 0, 0, 0, 0, true), "Q8 ncols=16 -> false");
    expect(!eligible_q8_multi(1, true, 2048, 32, 16, A16, A16, A16, 2048, 0, 0, 0, 0, 0, 0, true), "Q8 MAX_T=16 -> false");
    expect(eligible_q8_multi(1, true, 2048, 32, 32, A16, A16, A16, 8192, A16, A16, 512, A16, A16, 512, true), "Q8 3-mat eligible");

    expect(!eligible_q6_single(0, true, 2048, 248320, 32, 32, A16 + 2u, A16, A16, true), "Q6 mode=0 -> false");
    expect(!eligible_q6_single(3, true, 2048, 248320, 32, 32, A16 + 2u, A16, A16, true), "Q6 mode=3 -> false");
    expect(!eligible_q6_single(1, true, 2048, 248320, 16, 32, A16 + 2u, A16, A16, true), "Q6 ncols=16 -> false");
    expect(!eligible_q6_single(1, true, 2048, 248320, 32, 16, A16 + 2u, A16, A16, true), "Q6 MAX_T=16 -> false");
    expect(!eligible_q6_single(1, true, 2048, 248320, 32, 32, A16 + 1u, A16, A16, true), "Q6 odd W ptr -> false");
    expect(eligible_q6_single(1, true, 2048, 248320, 32, 32, A16 + 2u, A16, A16, true), "Q6 2B-aligned lm_head eligible");
    expect(eligible_q6_single(2, true, 2048, 248320, 17, 32, A16, A16, A16, true), "Q6 mode=2 T=17 eligible");

    // Verify 1:1 X staging coverage (576 uint4s across 512 threads)
    std::vector<int> x_cov(kStageXTotal, 0);
    for (int tid = 0; tid < kThreads; ++tid) {
        ++x_cov[size_t(tid)];
        if (tid < kStageXTotal - kThreads) ++x_cov[size_t(tid + kThreads)];
    }
    for (int v : x_cov) expect(v == 1, "512-thr X staging covers all 576 uint4s exactly once");

    // Verify 0-way SMEM bank conflicts on epilogue read (tid < 256 -> erow = tid&7, ecol = tid>>3)
    for (int w0 = 0; w0 < 256; w0 += 32) {
        std::array<std::set<int>, 32> banks{};
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = w0 + lane;
            const int addr = (tid >> 3) * kTileRows + (tid & 7);
            banks[size_t(addr & 31)].insert(addr);
        }
        for (int b = 0; b < 32; ++b) expect(banks[size_t(b)].size() <= 1, "epilogue 0-way bank conflict");
    }
}

// ============================================================================
// Part 2: Q8_0 Fast 512-thr 0-ULP Reference & Full Simulator
// ============================================================================
std::vector<float> ref_q8_0(const std::vector<uint8_t>& w, const std::vector<uint8_t>& x, int n_in, int n_out, int T) {
    const int chunks = n_in >> 8;
    const size_t wrb = size_t(chunks) * kQ8ChunkWBytes, xrb = size_t(chunks) * kChunkXBytes;
    std::vector<float> out(size_t(T) * size_t(n_out), 0.0f);
    for (int col = 0; col < T; ++col) {
        for (int row = 0; row < n_out; ++row) {
            float wa[4][8][4] = {};
            for (int wi = 0; wi < 4; ++wi)
                for (int c = wi; c < chunks; c += 4)
                    for (int kw = 0; kw < 8; ++kw) {
                        const uint8_t* wb = w.data() + size_t(row) * wrb + size_t(c) * kQ8ChunkWBytes + kw * kQ8BlockWBytes;
                        const uint8_t* xb = x.data() + size_t(col) * xrb + size_t(c) * kChunkXBytes + kw * kBlockXBytes;
                        uint16_t dw = 0, dx = 0; std::memcpy(&dw, wb, 2); std::memcpy(&dx, xb, 2);
                        const float sc = f16_to_f32(dw) * f16_to_f32(dx);
                        for (int t = 0; t < 4; ++t) {
                            int32_t dp = 0;
                            for (int i = 0; i < 8; ++i) dp += int32_t(int8_t(wb[2 + t * 8 + i])) * int32_t(int8_t(xb[4 + t * 8 + i]));
                            wa[wi][kw][t] += sc * i2f_small_host(dp + kI2fMagic);
                        }
                    }
            float ls[8][4] = {}, c4[4] = {};
            for (int kw = 0; kw < 8; ++kw)
                for (int t = 0; t < 4; ++t)
                    ls[kw][t] = ((wa[0][kw][t] + wa[1][kw][t]) + wa[2][kw][t]) + wa[3][kw][t];
            for (int t = 0; t < 4; ++t)
                c4[t] = ((ls[0][t] + ls[4][t]) + (ls[2][t] + ls[6][t])) + ((ls[1][t] + ls[5][t]) + (ls[3][t] + ls[7][t]));
            out[size_t(col) * size_t(n_out) + size_t(row)] = (c4[0] + c4[2]) + (c4[1] + c4[3]);
        }
    }
    return out;
}

void sim_q8_fast(const uint8_t* w0, float* y0, int n0, int b0,
                 const uint8_t* w1, float* y1, int n1, int b1,
                 const uint8_t* w2, float* y2, int n2,
                 const uint8_t* x_bytes, int n_in, int T, bool bad_order = false) {
    const MultiGrid mg = compute_multi_grid(n0, n1, n2);
    const int chunks = n_in >> 8;
    const size_t wrb = size_t(chunks) * kQ8ChunkWBytes, xrb = size_t(chunks) * kChunkXBytes;
    auto sm_f16 = [](const uint8_t* p) { uint16_t h = 0; std::memcpy(&h, p, 2); return f16_to_f32(h); };
    auto ld_even = [](const uint8_t* blk, int wi) {
        uint32_t lo = 0, hi = 0; std::memcpy(&lo, blk + wi * 4, 4); std::memcpy(&hi, blk + (wi + 1) * 4, 4);
        return funnelshift_r_host(lo, hi, 16u);
    };
    auto ld_odd = [](const uint8_t* blk, int off) { uint32_t v = 0; std::memcpy(&v, blk + off, 4); return v; };

    for (int bxi = 0; bxi < mg.total; ++bxi) {
        const uint8_t* weights = w0; float* y = y0; int n_out = n0; int m0 = bxi * kTileRows;
        if (bxi >= b1) { weights = w2; y = y2; n_out = n2; m0 = (bxi - b1) * kTileRows; }
        else if (bxi >= b0) { weights = w1; y = y1; n_out = n1; m0 = (bxi - b0) * kTileRows; }

        std::vector<uint8_t> sw(2 * kTileRows * kQ8SmemWStride, 0), sx(2 * kTileCols * kSmemXStride, 0);
        auto sw_at = [&](int sl, int r) { return sw.data() + (size_t(sl) * kTileRows + size_t(r)) * kQ8SmemWStride; };
        auto sx_at = [&](int sl, int tk) { return sx.data() + (size_t(sl) * kTileCols + size_t(tk)) * kSmemXStride; };

        auto stage = [&](int c, int sl) {
            for (int tid = 0; tid < kThreads; ++tid) {
                if (tid < kQ8StageWCount) {
                    const int wr = tid / kQ8ChunkWU4, ws = tid - wr * kQ8ChunkWU4;
                    uint8_t* dst = sw_at(sl, wr) + ws * 16;
                    if (m0 + wr < n_out) std::memcpy(dst, weights + size_t(m0 + wr) * wrb + size_t(c) * kQ8ChunkWBytes + ws * 16, 16);
                    else std::memset(dst, 0, 16);
                }
                auto sx_one = [&](int idx) {
                    const int tk = idx / kChunkXU4, seg = idx - tk * kChunkXU4;
                    uint8_t* dst = sx_at(sl, tk) + seg * 16;
                    if (tk < T) std::memcpy(dst, x_bytes + size_t(tk) * xrb + size_t(c) * kChunkXBytes + seg * 16, 16);
                    else std::memset(dst, 0, 16);
                };
                sx_one(tid);
                if (tid < kStageXTotal - kThreads) sx_one(tid + kThreads);
            }
        };

        std::vector<std::array<std::array<float, 4>, 4>> sum_w(kThreads), tmp_w(kThreads);
        for (int tid = 0; tid < kThreads; ++tid)
            for (int t = 0; t < 4; ++t) { sum_w[tid][t].fill(0.0f); tmp_w[tid][t].fill(0.0f); }

        int chunk = 0;
        stage(0, 0);
        for (int step = 0; step < chunks; ++step) {
            const int cur = step & 1;
            const bool is_first = chunk_is_first_it(chunk), is_last = chunk_is_last_it(chunk, chunks);
            const int nxt = next_chunk(chunk, chunks);
            int c_use = chunk;
            if (bad_order && chunks >= 4) {
                if ((chunk & 3) == 0) c_use = chunk + 2;
                else if ((chunk & 3) == 2) c_use = chunk - 2;
            }
            stage(c_use, cur);
            if (is_first)
                for (int tid = 0; tid < kThreads; ++tid)
                    for (int t = 0; t < 4; ++t) tmp_w[tid][t].fill(0.0f);

            for (int warp = 0; warp < 16; ++warp) {
                const int kw = warp & 7, tw = warp >> 3;
                const bool odd = (kw & 1) != 0;
                std::array<float, 32> s0a{}, s1a{}, s0b{}, s1b{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, tig = lane & 3;
                    const int t0a = tw * 16 + 2 * tig, t1a = t0a + 1, t0b = t0a + 8, t1b = t0b + 1;
                    const float dw0 = (m0 + g < n_out) ? sm_f16(sw_at(cur, g) + kw * kQ8BlockWBytes) : 0.0f;
                    s0a[lane] = dw0 * (t0a < T ? sm_f16(sx_at(cur, t0a) + kw * kBlockXBytes) : 0.0f);
                    s1a[lane] = dw0 * (t1a < T ? sm_f16(sx_at(cur, t1a) + kw * kBlockXBytes) : 0.0f);
                    s0b[lane] = dw0 * (t0b < T ? sm_f16(sx_at(cur, t0b) + kw * kBlockXBytes) : 0.0f);
                    s1b[lane] = dw0 * (t1b < T ? sm_f16(sx_at(cur, t1b) + kw * kBlockXBytes) : 0.0f);
                }
                for (int half = 0; half < 2; ++half) {
                    std::array<uint32_t, 32> a_raw{}, ba{}, bb{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, tig = lane & 3;
                        const uint8_t* blk = sw_at(cur, g) + kw * kQ8BlockWBytes;
                        a_raw[lane] = (m0 + g < n_out) ? (odd ? ld_odd(blk, 2 + half * 16 + tig * 4)
                                                              : ld_even(blk, half * 4 + tig)) : 0u;
                        std::memcpy(&ba[lane], sx_at(cur, tw * 16 + g) + kw * kBlockXBytes + 4 + half * 16 + tig * 4, 4);
                        std::memcpy(&bb[lane], sx_at(cur, tw * 16 + 8 + g) + kw * kBlockXBytes + 4 + half * 16 + tig * 4, 4);
                    }
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ts = half * 2 + sub;
                        std::array<uint32_t, 32> am{};
                        for (int lane = 0; lane < 32; ++lane)
                            am[lane] = ((sub == 0 ? (lane & 3) < 2 : (lane & 3) >= 2)) ? a_raw[lane] : 0u;
                        std::array<std::array<int32_t, 2>, 32> da{}, db{};
                        sim_mma_m8n8k16_z(am, ba, da);
                        sim_mma_m8n8k16_z(am, bb, db);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tid = warp * 32 + lane;
                            tmp_w[tid][ts][0] += s0a[lane] * i2f_small_host(da[lane][0] + kI2fMagic);
                            tmp_w[tid][ts][1] += s1a[lane] * i2f_small_host(da[lane][1] + kI2fMagic);
                            tmp_w[tid][ts][2] += s0b[lane] * i2f_small_host(db[lane][0] + kI2fMagic);
                            tmp_w[tid][ts][3] += s1b[lane] * i2f_small_host(db[lane][1] + kI2fMagic);
                        }
                    }
                }
            }
            if (is_last) {
                for (int tid = 0; tid < kThreads; ++tid)
                    for (int t = 0; t < 4; ++t)
                        for (int r = 0; r < 4; ++r)
                            if (chunk_warp(chunk) == 0) sum_w[tid][t][r] = tmp_w[tid][t][r];
                            else sum_w[tid][t][r] += tmp_w[tid][t][r];
            }
            chunk = nxt;
        }
        if (chunks < 4)
            for (int tid = 0; tid < kThreads; ++tid)
                for (int t = 0; t < 4; ++t)
                    for (int r = 0; r < 4; ++r) sum_w[tid][t][r] += 0.0f;

        std::vector<float> red(kWarpsK * 2 * kTileCols * kTileRows, 0.0f);
        auto red_at = [&](int kw, int sl, int col, int r) -> float& {
            return red[(((size_t(kw) * 2 + size_t(sl)) * kTileCols + size_t(col)) * kTileRows) + size_t(r)];
        };
        std::array<float, 256> c0v{}, c1v{};
        for (int pass = 0; pass < 2; ++pass) {
            for (int tid = 0; tid < kThreads; ++tid) {
                const int warp = tid >> 5, lane = tid & 31, kw = warp & 7, tw = warp >> 3;
                const int g = lane >> 2, tig = lane & 3;
                const int t0a = tw * 16 + 2 * tig, t1a = t0a + 1, t0b = t0a + 8, t1b = t0b + 1;
                for (int sl = 0; sl < 2; ++sl) {
                    const int t = pass * 2 + sl;
                    red_at(kw, sl, t0a, g) = sum_w[tid][t][0]; red_at(kw, sl, t1a, g) = sum_w[tid][t][1];
                    red_at(kw, sl, t0b, g) = sum_w[tid][t][2]; red_at(kw, sl, t1b, g) = sum_w[tid][t][3];
                }
            }
            for (int tid = 0; tid < 256; ++tid) {
                const int er = tid & 7, ec = tid >> 3, row = m0 + er;
                if (ec < T && row < n_out) {
                    auto rsum = [&](int sl) {
                        return ((red_at(0, sl, ec, er) + red_at(4, sl, ec, er)) + (red_at(2, sl, ec, er) + red_at(6, sl, ec, er))) +
                               ((red_at(1, sl, ec, er) + red_at(5, sl, ec, er)) + (red_at(3, sl, ec, er) + red_at(7, sl, ec, er)));
                    };
                    if (pass == 0) { c0v[tid] = rsum(0); c1v[tid] = rsum(1); }
                    else y[size_t(ec) * size_t(n_out) + size_t(row)] = (c0v[tid] + rsum(0)) + (c1v[tid] + rsum(1));
                }
            }
        }
    }
}

// ============================================================================
// Part 3: Q6_K w32 512-thr 0-ULP Reference & Full Simulator (incl. 2B edge!)
// ============================================================================
std::vector<float> ref_q6_k(const uint8_t* w, const uint8_t* x, int n_in, int n_out, int T) {
    const int chunks = n_in >> 8;
    const size_t wrb = size_t(chunks) * kQ6BlockWBytes, xrb = size_t(chunks) * kChunkXBytes;
    std::vector<float> out(size_t(T) * size_t(n_out), 0.0f);
    for (int col = 0; col < T; ++col) {
        for (int row = 0; row < n_out; ++row) {
            float wa[4][8][4] = {};
            for (int wi = 0; wi < 4; ++wi)
                for (int c = wi; c < chunks; c += 4) {
                    const uint8_t* wb = w + size_t(row) * wrb + size_t(c) * kQ6BlockWBytes;
                    uint16_t dh = 0; std::memcpy(&dh, wb + 208, 2);
                    const float d0 = f16_to_f32(dh);
                    for (int kw = 0; kw < 8; ++kw) {
                        const Q6KwCoords kc = q6_kw_coords(kw);
                        const int sc0 = int(int8_t(wb[192 + kc.sc0_idx]));
                        const int sc1 = int(int8_t(wb[192 + kc.sc1_idx]));
                        const uint8_t* xb0 = x + size_t(col) * xrb + size_t(c) * kChunkXBytes + kc.b0 * kBlockXBytes;
                        const uint8_t* xb1 = x + size_t(col) * xrb + size_t(c) * kChunkXBytes + kc.b1 * kBlockXBytes;
                        uint16_t d80h = 0, d81h = 0; std::memcpy(&d80h, xb0, 2); std::memcpy(&d81h, xb1, 2);
                        const float d80 = f16_to_f32(d80h), d81 = f16_to_f32(d81h);
                        for (int w4 = 0; w4 < 4; ++w4) {
                            int32_t dp0 = 0, dp1 = 0;
                            for (int i = 0; i < 4; ++i) {
                                const uint8_t ql = wb[kc.ql_off + w4 * 4 + i];
                                const uint8_t qh = uint8_t(wb[128 + kc.qh_off + w4 * 4 + i] >> kc.vh_shift);
                                const int8_t q0 = int8_t(int((ql & 0x0fu) | ((qh << 4) & 0x30u)) - 32);
                                const int8_t q1 = int8_t(int(((ql >> 4) & 0x0fu) | (qh & 0x30u)) - 32);
                                const int8_t x0 = int8_t(xb0[4 + kc.half16 * 16 + w4 * 4 + i]);
                                const int8_t x1 = int8_t(xb1[4 + kc.half16 * 16 + w4 * 4 + i]);
                                dp0 += int32_t(q0) * int32_t(x0);
                                dp1 += int32_t(q1) * int32_t(x1);
                            }
                            float s = 0.0f;
                            s += d80 * i2f_small_host(dp0 * sc0 + kI2fMagic);
                            s += d81 * i2f_small_host(dp1 * sc1 + kI2fMagic);
                            wa[wi][kw][w4] += d0 * s;
                        }
                    }
                }
            float ls[8][4] = {}, c4[4] = {};
            for (int kw = 0; kw < 8; ++kw)
                for (int w4 = 0; w4 < 4; ++w4)
                    ls[kw][w4] = ((wa[0][kw][w4] + wa[1][kw][w4]) + wa[2][kw][w4]) + wa[3][kw][w4];
            for (int w4 = 0; w4 < 4; ++w4)
                c4[w4] = ((ls[0][w4] + ls[4][w4]) + (ls[2][w4] + ls[6][w4])) + ((ls[1][w4] + ls[5][w4]) + (ls[3][w4] + ls[7][w4]));
            out[size_t(col) * size_t(n_out) + size_t(row)] = (c4[0] + c4[2]) + (c4[1] + c4[3]);
        }
    }
    return out;
}

void sim_q6_w32(const uint8_t* w_ptr, const uint8_t* x_ptr, float* y, int n_in, int n_out, int T, bool bad_order = false) {
    const int chunks = n_in >> 8;
    const size_t wrb = size_t(chunks) * kQ6BlockWBytes, xrb = size_t(chunks) * kChunkXBytes;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(w_ptr);
    const uintptr_t w_hi = w_lo + size_t(n_out) * wrb;
    const int n_cta = (n_out + kTileRows - 1) / kTileRows;
    auto sm_f16 = [](const uint8_t* p) { uint16_t h = 0; std::memcpy(&h, p, 2); return f16_to_f32(h); };
    auto ld32_b2 = [](const uint8_t* p) {
        uint16_t h0 = 0, h1 = 0; std::memcpy(&h0, p, 2); std::memcpy(&h1, p + 2, 2);
        return uint32_t(h0) | (uint32_t(h1) << 16);
    };

    for (int bxi = 0; bxi < n_cta; ++bxi) {
        const int m0 = bxi * kTileRows;
        std::vector<uint8_t> sw(2 * kTileRows * kQ6SmemWStride, 0), sx(kTileCols * kSmemXStride, 0);
        std::vector<float> sm_sum(kWarpsK * 4 * kTileCols * kTileRows, 0.0f);
        auto sw_at = [&](int sl, int r) { return sw.data() + (size_t(sl) * kTileRows + size_t(r)) * kQ6SmemWStride; };
        auto sx_at = [&](int tk) { return sx.data() + size_t(tk) * kSmemXStride; };
        auto sum_at = [&](int kw, int w4, int col, int r) -> float& {
            return sm_sum[(((size_t(kw) * 4 + size_t(w4)) * kTileCols + size_t(col)) * kTileRows) + size_t(r)];
        };

        auto stage_w = [&](int c, int sl) {
            for (int tid = 0; tid < kQ6StageWCount; ++tid) {
                const int wr = tid / kQ6StageWU4, ws = tid - wr * kQ6StageWU4;
                uint8_t* dst = sw_at(sl, wr) + ws * 16;
                if (m0 + wr >= n_out) { std::memset(dst, 0, 16); continue; }
                const uintptr_t raw = w_lo + size_t(m0 + wr) * wrb + size_t(c) * kQ6BlockWBytes;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + size_t(ws * 16);
                if (addr >= w_lo && addr + 16u <= w_hi) {
                    std::memcpy(dst, reinterpret_cast<const uint8_t*>(addr), 16);
                } else {
                    std::memset(dst, 0, 16);
                    const uintptr_t lo = (addr > raw) ? addr : raw;
                    const uintptr_t hi = (addr + 16u < raw + size_t(kQ6BlockWBytes))
                                             ? (addr + 16u) : (raw + size_t(kQ6BlockWBytes));
                    for (uintptr_t p = lo; p < hi; ++p)
                        sw_at(sl, wr)[int(p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        };
        auto stage_x = [&](int c) {
            auto one = [&](int idx) {
                const int tk = idx / kChunkXU4, seg = idx - tk * kChunkXU4;
                uint8_t* dst = sx_at(tk) + seg * 16;
                if (tk < T) std::memcpy(dst, x_ptr + size_t(tk) * xrb + size_t(c) * kChunkXBytes + seg * 16, 16);
                else std::memset(dst, 0, 16);
            };
            for (int tid = 0; tid < kThreads; ++tid) {
                one(tid);
                if (tid < kStageXTotal - kThreads) one(tid + kThreads);
            }
        };

        std::vector<std::array<std::array<float, 4>, 4>> tmp_w(kThreads);
        int chunk = 0;
        for (int step = 0; step < chunks; ++step) {
            const int cur = step & 1;
            const bool is_first = chunk_is_first_it(chunk), is_last = chunk_is_last_it(chunk, chunks);
            const int nxt = next_chunk(chunk, chunks);
            int c_use = chunk;
            if (bad_order && chunks >= 4) {
                if ((chunk & 3) == 0) c_use = chunk + 2;
                else if ((chunk & 3) == 2) c_use = chunk - 2;
            }
            stage_w(c_use, cur);
            stage_x(c_use);

            if (is_first)
                for (int tid = 0; tid < kThreads; ++tid)
                    for (int w4 = 0; w4 < 4; ++w4) tmp_w[tid][w4].fill(0.0f);

            for (int warp = 0; warp < 16; ++warp) {
                const int kw = warp & 7, tw = warp >> 3;
                const Q6KwCoords kc = q6_kw_coords(kw);
                std::array<float, 32> d0{}, d800a{}, d801a{}, d810a{}, d811a{}, d800b{}, d801b{}, d810b{}, d811b{};
                std::array<int, 32> sc0{}, sc1{};
                std::array<uint32_t, 32> a0{}, a1{}, xb0a{}, xb1a{}, xb0b{}, xb1b{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, tig = lane & 3;
                    const bool v0 = (m0 + g) < n_out;
                    const uint32_t off0 = uint32_t(((w_lo + size_t(v0 ? (m0 + g) : 0) * wrb) & 15u) + uint32_t(c_use << 1)) & 15u;
                    const uint8_t* swr = sw_at(cur, g) + off0;
                    d0[lane] = v0 ? sm_f16(swr + 208) : 0.0f;
                    sc0[lane] = v0 ? int(int8_t(swr[192 + kc.sc0_idx])) : 0;
                    sc1[lane] = v0 ? int(int8_t(swr[192 + kc.sc1_idx])) : 0;
                    const uint32_t ql0 = v0 ? ld32_b2(swr + kc.ql_off + tig * 4) : 0u;
                    const uint32_t qh0 = v0 ? (ld32_b2(swr + 128 + kc.qh_off + tig * 4) >> kc.vh_shift) : 0u;
                    a0[lane] = q6_sub32_host((ql0 & 0x0f0f0f0fu) | ((qh0 << 4) & 0x30303030u));
                    a1[lane] = q6_sub32_host(((ql0 >> 4) & 0x0f0f0f0fu) | (qh0 & 0x30303030u));

                    const int t0a = tw * 16 + 2 * tig, t1a = t0a + 1, t0b = t0a + 8, t1b = t0b + 1;
                    d800a[lane] = t0a < T ? sm_f16(sx_at(t0a) + kc.b0 * kBlockXBytes) : 0.0f;
                    d801a[lane] = t1a < T ? sm_f16(sx_at(t1a) + kc.b0 * kBlockXBytes) : 0.0f;
                    d810a[lane] = t0a < T ? sm_f16(sx_at(t0a) + kc.b1 * kBlockXBytes) : 0.0f;
                    d811a[lane] = t1a < T ? sm_f16(sx_at(t1a) + kc.b1 * kBlockXBytes) : 0.0f;
                    d800b[lane] = t0b < T ? sm_f16(sx_at(t0b) + kc.b0 * kBlockXBytes) : 0.0f;
                    d801b[lane] = t1b < T ? sm_f16(sx_at(t1b) + kc.b0 * kBlockXBytes) : 0.0f;
                    d810b[lane] = t0b < T ? sm_f16(sx_at(t0b) + kc.b1 * kBlockXBytes) : 0.0f;
                    d811b[lane] = t1b < T ? sm_f16(sx_at(t1b) + kc.b1 * kBlockXBytes) : 0.0f;
                    std::memcpy(&xb0a[lane], sx_at(tw * 16 + g) + kc.b0 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4, 4);
                    std::memcpy(&xb1a[lane], sx_at(tw * 16 + g) + kc.b1 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4, 4);
                    std::memcpy(&xb0b[lane], sx_at(tw * 16 + 8 + g) + kc.b0 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4, 4);
                    std::memcpy(&xb1b[lane], sx_at(tw * 16 + 8 + g) + kc.b1 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4, 4);
                }
                for (int w4 = 0; w4 < 4; ++w4) {
                    std::array<uint32_t, 32> m0a{}, m0b{}, m1a{}, m1b{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const bool keep = ((lane & 3) == w4);
                        m0a[lane] = keep ? xb0a[lane] : 0u; m0b[lane] = keep ? xb0b[lane] : 0u;
                        m1a[lane] = keep ? xb1a[lane] : 0u; m1b[lane] = keep ? xb1b[lane] : 0u;
                    }
                    std::array<std::array<int32_t, 2>, 32> dp0a{}, dp0b{}, dp1a{}, dp1b{};
                    sim_mma_m8n8k16_z(a0, m0a, dp0a); sim_mma_m8n8k16_z(a0, m0b, dp0b);
                    sim_mma_m8n8k16_z(a1, m1a, dp1a); sim_mma_m8n8k16_z(a1, m1b, dp1b);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = warp * 32 + lane;
                        float s0a = d800a[lane] * i2f_small_host(dp0a[lane][0] * sc0[lane] + kI2fMagic);
                        float s1a = d801a[lane] * i2f_small_host(dp0a[lane][1] * sc0[lane] + kI2fMagic);
                        float s0b = d800b[lane] * i2f_small_host(dp0b[lane][0] * sc0[lane] + kI2fMagic);
                        float s1b = d801b[lane] * i2f_small_host(dp0b[lane][1] * sc0[lane] + kI2fMagic);
                        s0a += d810a[lane] * i2f_small_host(dp1a[lane][0] * sc1[lane] + kI2fMagic);
                        s1a += d811a[lane] * i2f_small_host(dp1a[lane][1] * sc1[lane] + kI2fMagic);
                        s0b += d810b[lane] * i2f_small_host(dp1b[lane][0] * sc1[lane] + kI2fMagic);
                        s1b += d811b[lane] * i2f_small_host(dp1b[lane][1] * sc1[lane] + kI2fMagic);
                        tmp_w[tid][w4][0] += d0[lane] * s0a;
                        tmp_w[tid][w4][1] += d0[lane] * s1a;
                        tmp_w[tid][w4][2] += d0[lane] * s0b;
                        tmp_w[tid][w4][3] += d0[lane] * s1b;
                    }
                }
            }
            if (is_last) {
                for (int tid = 0; tid < kThreads; ++tid) {
                    const int warp = tid >> 5, lane = tid & 31, kw = warp & 7, tw = warp >> 3;
                    const int g = lane >> 2, tig = lane & 3;
                    const int t0a = tw * 16 + 2 * tig, t1a = t0a + 1, t0b = t0a + 8, t1b = t0b + 1;
                    for (int w4 = 0; w4 < 4; ++w4) {
                        if (chunk_warp(chunk) == 0) {
                            sum_at(kw, w4, t0a, g) = tmp_w[tid][w4][0]; sum_at(kw, w4, t1a, g) = tmp_w[tid][w4][1];
                            sum_at(kw, w4, t0b, g) = tmp_w[tid][w4][2]; sum_at(kw, w4, t1b, g) = tmp_w[tid][w4][3];
                        } else {
                            sum_at(kw, w4, t0a, g) += tmp_w[tid][w4][0]; sum_at(kw, w4, t1a, g) += tmp_w[tid][w4][1];
                            sum_at(kw, w4, t0b, g) += tmp_w[tid][w4][2]; sum_at(kw, w4, t1b, g) += tmp_w[tid][w4][3];
                        }
                    }
                }
            }
            chunk = nxt;
        }
        if (chunks < 4) {
            for (int wr = chunks; wr < 4; ++wr)
                for (int kw = 0; kw < 8; ++kw)
                    for (int w4 = 0; w4 < 4; ++w4)
                        for (int col = 0; col < kTileCols; ++col)
                            for (int r = 0; r < kTileRows; ++r)
                                sum_at(kw, w4, col, r) += 0.0f;
        }
        for (int tid = 0; tid < 256; ++tid) {
            const int er = tid & 7, ec = tid >> 3, row = m0 + er;
            if (ec < T && row < n_out) {
                auto red_w4 = [&](int w4) {
                    return ((sum_at(0, w4, ec, er) + sum_at(4, w4, ec, er)) + (sum_at(2, w4, ec, er) + sum_at(6, w4, ec, er))) +
                           ((sum_at(1, w4, ec, er) + sum_at(5, w4, ec, er)) + (sum_at(3, w4, ec, er) + sum_at(7, w4, ec, er)));
                };
                y[size_t(ec) * size_t(n_out) + size_t(row)] = (red_w4(0) + red_w4(2)) + (red_w4(1) + red_w4(3));
            }
        }
    }
}

void test_simulators() {
    Rng rng(0x732DE05E2026ull);
    auto make_x = [&](int T, int n_in, bool adv) {
        const int nb = n_in / 32;
        std::vector<uint8_t> buf(size_t(T) * size_t(nb) * kBlockXBytes, 0);
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + (size_t(t) * nb + size_t(b)) * kBlockXBytes;
                const uint16_t d = (adv && t == 0) ? 0x3c00u : rng.next_f16(adv);
                std::memcpy(p, &d, 2);
                for (int i = 0; i < 32; ++i) p[4 + i] = uint8_t((adv && t == 0) ? int8_t(-128) : rng.next_i8());
            }
        return buf;
    };
    auto make_q8 = [&](int n_out, int n_in, bool adv) {
        const int nb = n_in / 32;
        std::vector<uint8_t> buf(size_t(n_out) * size_t(nb) * kQ8BlockWBytes, 0);
        for (int r = 0; r < n_out; ++r)
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + (size_t(r) * nb + size_t(b)) * kQ8BlockWBytes;
                const uint16_t d = (adv && r == 0) ? 0x8000u : (adv && r == 1) ? 0x3c00u : rng.next_f16(adv);
                std::memcpy(p, &d, 2);
                for (int i = 0; i < 32; ++i) p[2 + i] = uint8_t((adv && r == 1) ? int8_t(-128) : rng.next_i8());
            }
        return buf;
    };
    auto make_q6 = [&](int n_out, int n_in, bool adv) {
        const int chunks = n_in >> 8;
        // Allocate +16B padding so we can test 2B-unaligned start offsets (base + 2, base + 14)!
        std::vector<uint8_t> buf(size_t(n_out) * size_t(chunks) * kQ6BlockWBytes + 16u, 0);
        uint8_t* base = buf.data() + 2u;  // deliberate 2B unaligned start to stress edge fixup!
        for (int r = 0; r < n_out; ++r)
            for (int c = 0; c < chunks; ++c) {
                uint8_t* p = base + (size_t(r) * chunks + size_t(c)) * kQ6BlockWBytes;
                for (int i = 0; i < 192; ++i) p[i] = uint8_t(rng.next_u32() & 0xffu);
                for (int i = 0; i < 16; ++i) p[192 + i] = uint8_t(rng.next_i8());
                const uint16_t d = (adv && r == 0) ? 0x8000u : rng.next_f16(adv);
                std::memcpy(p + 208, &d, 2);
            }
        return buf;
    };

    // 1. Q8_0 fast 512-thr 2-CTA/SM: chunks = 1, 2, 3 (<4 signed-zero), 4, 8; T = 17, 24, 31, 32; tail rows & 3-matrix
    for (auto [n_in, n_out, T, adv] : std::vector<std::tuple<int,int,int,bool>>{
             {256, 11, 17, true}, {512, 19, 24, true}, {768, 16, 31, true}, {1024, 21, 32, true}, {2048, 17, 32, false}}) {
        const auto w = make_q8(n_out, n_in, adv), x = make_x(T, n_in, adv);
        const auto ref = ref_q8_0(w, x, n_in, n_out, T);
        std::vector<float> got(ref.size(), -1.0f);
        const auto mg = compute_multi_grid(n_out, 0, 0);
        sim_q8_fast(w.data(), got.data(), n_out, mg.b0, nullptr, nullptr, 0, mg.b1, nullptr, nullptr, 0, x.data(), n_in, T);
        expect(vec_bit_equal(ref, got), "q8_0_tc_exact_w32_fast single-matrix 0-ULP bit-exact");
    }
    // 3-matrix QSA/GDN/ShExp CTA routing
    {
        const int n_in = 1024, T = 32, n0 = 13, n1 = 9, n2 = 11;
        const auto w0 = make_q8(n0, n_in, true), w1 = make_q8(n1, n_in, false), w2 = make_q8(n2, n_in, true);
        const auto x = make_x(T, n_in, true);
        const auto r0 = ref_q8_0(w0, x, n_in, n0, T), r1 = ref_q8_0(w1, x, n_in, n1, T), r2 = ref_q8_0(w2, x, n_in, n2, T);
        std::vector<float> g0(r0.size()), g1(r1.size()), g2(r2.size());
        const auto mg = compute_multi_grid(n0, n1, n2);
        sim_q8_fast(w0.data(), g0.data(), n0, mg.b0, w1.data(), g1.data(), n1, mg.b1, w2.data(), g2.data(), n2, x.data(), n_in, T);
        expect(vec_bit_equal(r0, g0) && vec_bit_equal(r1, g1) && vec_bit_equal(r2, g2), "q8_0_tc_exact_w32_fast 3-matrix 0-ULP");
    }
    // Q8_0 negative control (swapped warp-slice order)
    {
        const auto w = make_q8(16, 1024, false), x = make_x(32, 1024, false);
        const auto ref = ref_q8_0(w, x, 1024, 16, 32);
        std::vector<float> bad(ref.size());
        const auto mg = compute_multi_grid(16, 0, 0);
        sim_q8_fast(w.data(), bad.data(), 16, mg.b0, nullptr, nullptr, 0, mg.b1, nullptr, nullptr, 0, x.data(), 1024, 32, true);
        expect(!vec_bit_equal(ref, bad), "Q8_0 negative control detects swapped warp-slice order");
    }

    // 2. Q6_K w32 512-thr 2-CTA/SM: chunks = 1, 2, 3 (<4 signed-zero), 4, 8; T = 17, 24, 31, 32; 2B-unaligned edge + tail rows
    for (auto [n_in, n_out, T, adv] : std::vector<std::tuple<int,int,int,bool>>{
             {256, 11, 17, true}, {512, 19, 24, true}, {768, 16, 31, true}, {1024, 21, 32, true}, {2048, 13, 32, true}}) {
        const auto wbuf = make_q6(n_out, n_in, adv), x = make_x(T, n_in, adv);
        const uint8_t* wp = wbuf.data() + 2u;  // 2B-unaligned base!
        const auto ref = ref_q6_k(wp, x.data(), n_in, n_out, T);
        std::vector<float> got(ref.size(), -1.0f);
        sim_q6_w32(wp, x.data(), got.data(), n_in, n_out, T);
        expect(vec_bit_equal(ref, got), "q6k_tc_exact_w32 0-ULP bit-exact (incl. 2B edge, -0.0h, tail rows)");
    }
    // Q6_K negative control (swapped warp-slice order)
    {
        const auto wbuf = make_q6(16, 1024, false), x = make_x(32, 1024, false);
        const uint8_t* wp = wbuf.data() + 2u;
        const auto ref = ref_q6_k(wp, x.data(), 1024, 16, 32);
        std::vector<float> bad(ref.size());
        sim_q6_w32(wp, x.data(), bad.data(), 1024, 16, 32, true);
        expect(!vec_bit_equal(ref, bad), "Q6_K negative control detects swapped warp-slice order");
    }
}

}  // namespace

int main() {
    test_contract_and_smem();
    test_simulators();
    std::printf("t32_dense_exact_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
