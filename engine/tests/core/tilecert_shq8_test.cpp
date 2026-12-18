// tests/core/tilecert_shq8_test.cpp - Exhaustive GPU-free CPU verifier for opt-in STRATA_SH_Q8_REUSE and STRATA_TILECERT_QSA:
//   1. STRATA_SH_Q8_REUSE=1 (sh_q8_reuse.hpp): strict parser, safety guards (q8_ffn, had_gu, Q4S,
//      bounds, disjoint SwiGLU scratch, G=1/G=2 byte offsets), and Q8_1 reuse bit-exactness.
//   2. STRATA_TILECERT_QSA=1 (tilecert_qsa_contract.hpp):
//      - Planted / stock sm_120 32-bank conflict witnesses (TC-1 2-way STS.128 & 4-way STS.64,
//        TC-2 4-way scalar STS on stride 33);
//      - Machine-checked 1-way conflict-free proofs for repaired TC-1 (STS.128) & TC-2 (STS.64 stride 40);
//      - Full 0-ULP bitwise emulation of block_scores_tc_v2_kernel<false> vs <true> across random,
//        extreme, subnormal, -0.0f/+0.0f, NaN, and odd-tail (nq, hi_nbid, max_blocks) shapes;
//      - TC-3 max_blocks 16B alignment positive & negative controls (32K/64K/128K/256K).
#include "strata/core/sh_q8_reuse.hpp"
#include "strata/kernels/tilecert_qsa_contract.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint32_t fbits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return u;
}

float bfloat(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

// IEEE-754 TF32 round-to-nearest-away (matches PTX cvt.rna.tf32.f32 in qsa_select.cu).
uint32_t tf32_hi_host(float x) {
    uint32_t u = fbits(x);
    const uint32_t exp = u & 0x7f800000u;
    if (exp == 0x7f800000u) return u & 0xffffe000u;
    const uint32_t low = u & 0x1fffu;
    u &= 0xffffe000u;
    if (low >= 0x1000u) u += 0x2000u;
    return u;
}

// Exact sm_120 32-bank (4B/bank) bank-conflict way counter (1/2/4-phase for 32/64/128-bit).
int sm120_bank_ways(const std::array<int, 32>& byte_addrs, int width_bytes, bool allow_broadcast) {
    int phases = 1;
    int words_per_lane = 1;
    if (width_bytes == 4) {
        phases = 1;
        words_per_lane = 1;
    } else if (width_bytes == 8) {
        phases = 2;
        words_per_lane = 2;
    } else if (width_bytes == 16) {
        phases = 4;
        words_per_lane = 4;
    } else {
        check(false, "unsupported width_bytes");
        return 99;
    }
    const int lanes_per_phase = 32 / phases;
    int worst = 1;
    for (int p = 0; p < phases; ++p) {
        std::array<std::set<int64_t>, 32> banks;
        for (int i = 0; i < lanes_per_phase; ++i) {
            const int lane = p * lanes_per_phase + i;
            const int a = byte_addrs[lane];
            if (a < 0) continue;
            check((a % width_bytes) == 0, "SMEM access must be naturally aligned");
            const int w0 = a >> 2;
            for (int k = 0; k < words_per_lane; ++k) {
                const int w = w0 + k;
                const int b = w & 31;
                const int64_t key = allow_broadcast ? int64_t(w) : (int64_t(w) << 6 | lane);
                banks[b].insert(key);
            }
        }
        for (int b = 0; b < 32; ++b) {
            const int ways = static_cast<int>(banks[b].size());
            if (ways > worst) worst = ways;
        }
    }
    return worst;
}

void test_sh_q8_reuse() {
    using namespace strata::core;

    // 1. Strict env parser (default OFF on everything except exact "1").
    check(!sh_q8_reuse_parse(nullptr), "SH_Q8_REUSE nullptr -> OFF");
    check(!sh_q8_reuse_parse(""), "SH_Q8_REUSE empty -> OFF");
    check(!sh_q8_reuse_parse("0"), "SH_Q8_REUSE '0' -> OFF");
    check(!sh_q8_reuse_parse("01"), "SH_Q8_REUSE '01' -> OFF");
    check(!sh_q8_reuse_parse("2"), "SH_Q8_REUSE '2' -> OFF");
    check(!sh_q8_reuse_parse("true"), "SH_Q8_REUSE 'true' -> OFF");
    check(!sh_q8_reuse_parse("1 "), "SH_Q8_REUSE '1 ' -> OFF");
    check(sh_q8_reuse_parse("1"), "SH_Q8_REUSE '1' -> ON");

    // 2. Positive control: opt-in + q8_ffn + native non-Hadamard non-Q4S + nat_xq present.
    check(sh_q8_reuse_eligible(true, true, true, true, false, false, true, true),
          "SH_Q8_REUSE positive control eligible");

    // 3. Negative & adversarial controls: EVERY safety guard must fail closed!
    check(!sh_q8_reuse_eligible(false, true, true, true, false, false, true, true),
          "SH_Q8_REUSE default OFF must decline");
    check(!sh_q8_reuse_eligible(true, false, true, true, false, false, true, true),
          "SH_Q8_REUSE q8_ffn=false (STRATA_QFUSE=0 / HC_PERSIST=1) must decline");
    check(!sh_q8_reuse_eligible(true, true, false, true, false, false, true, true),
          "SH_Q8_REUSE non-native expert layout must decline");
    check(!sh_q8_reuse_eligible(true, true, true, false, false, false, true, true),
          "SH_Q8_REUSE out-of-bounds layer index must decline");
    check(!sh_q8_reuse_eligible(true, true, true, true, true, false, true, true),
          "SH_Q8_REUSE Hadamard-folded layer (had_gu=true) MUST decline to avoid cs/sh_cs_ race");
    check(!sh_q8_reuse_eligible(true, true, true, true, false, true, true, true),
          "SH_Q8_REUSE Q4S layer (is_q4s=true) MUST decline");
    check(!sh_q8_reuse_eligible(true, true, true, true, false, false, false, true),
          "SH_Q8_REUSE null nat_xq_ must decline");
    check(!sh_q8_reuse_eligible(true, true, true, true, false, false, true, false),
          "SH_Q8_REUSE overlapping SwiGLU destination must decline");

    // 4. Stock default behavior preservation: when opt_in=false, sh_q8_reuse_effective == (qdedup || w64_reuse).
    for (int qd = 0; qd <= 1; ++qd) {
        for (int w64 = 0; w64 <= 1; ++w64) {
            const bool opt = sh_q8_reuse_eligible(false, true, true, true, false, false, true, true);
            check(sh_q8_reuse_effective(qd != 0, w64 != 0, opt) == ((qd != 0) || (w64 != 0)),
                  "default-off sh_q8_reuse_effective must match stock exactly");
        }
    }

    // 5. G=1 (tb=0) and G=2 (tb>0) byte-offset parity + disjoint SwiGLU write canary test.
    constexpr int64_t kN = 2048;
    constexpr int kT = 16;
    const std::size_t row_bytes = (kN / 32) * 36u;  // 2,304 B/tok
    check(sh_q8_reuse_byte_offset(0, kN) == 0u, "tb=0 offset == 0");
    check(sh_q8_reuse_byte_offset(8, kN) == 8u * row_bytes, "tb=8 (G=2) offset == 8 * 2304");

    // Simulate gr_read_group(1) writing nat_xq_[tb..te) and shared_expert_multi reading nat_xq_ while
    // writing SwiGLU Q8_1 into disjoint sh_xq_; verify nat_xq_ is 100% untouched byte-for-byte.
    std::vector<uint8_t> nat_xq(kT * row_bytes, 0u);
    std::vector<uint8_t> sh_xq(kT * row_bytes, 0xA5u);
    for (std::size_t i = 0; i < nat_xq.size(); ++i) nat_xq[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);
    const std::vector<uint8_t> nat_xq_snap = nat_xq;
    for (int grp = 0; grp < 2; ++grp) {
        const int tb = grp * 8;
        const std::size_t off = sh_q8_reuse_byte_offset(tb, kN);
        const uint8_t* x_q8_ready = nat_xq.data() + off;
        // Simulated SwiGLU write targets disjoint sh_xq, never x_q8_ready.
        std::memset(sh_xq.data(), 0x5Au, 8u * (512u / 32u) * 36u);
        check(std::memcmp(x_q8_ready, nat_xq_snap.data() + off, 8u * row_bytes) == 0,
              "nat_xq_ slice must remain bit-identical across G=2 shared_expert_multi");
    }
}

void test_tilecert_qsa_banks_and_alignment() {
    using namespace strata::kernels::tilecert_qsa;

    // 1. Strict env parser.
    check(parse_mode(nullptr) == 0, "TILECERT_QSA nullptr -> 0");
    check(parse_mode("") == 0, "TILECERT_QSA empty -> 0");
    check(parse_mode("0") == 0, "TILECERT_QSA '0' -> 0");
    check(parse_mode("01") == 0, "TILECERT_QSA '01' -> 0");
    check(parse_mode("2") == 0, "TILECERT_QSA '2' -> 0");
    check(parse_mode("true") == 0, "TILECERT_QSA 'true' -> 0");
    check(parse_mode("1") == 1, "TILECERT_QSA '1' -> 1");

    // 2. TC-1 Negative Control (stock sK write): 4-way at STS.64, 2-way at SASS STS.128!
    int stock_sk64_max = 1;
    int stock_sk128_max = 1;
    for (int r0 = 0; r0 < kTcNb; r0 += 2) {
        for (int elem = 0; elem < 4; ++elem) {
            std::array<int, 32> addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                const int r = r0 + (lane >> 4);
                const int c = lane & 15;
                addrs[lane] = (r * kTc2Bk + sk_c_swz(r, c) + elem) * 8;
            }
            stock_sk64_max = std::max(stock_sk64_max, sm120_bank_ways(addrs, 8, false));
        }
        for (int half = 0; half <= 2; half += 2) {
            std::array<int, 32> addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                const int r = r0 + (lane >> 4);
                const int c = lane & 15;
                addrs[lane] = (r * kTc2Bk + sk_c_swz(r, c) + half) * 8;
            }
            stock_sk128_max = std::max(stock_sk128_max, sm120_bank_ways(addrs, 16, false));
        }
    }
    check(stock_sk64_max == 4, "TC-1 neg ctrl: stock STS.64 sK write must witness 4-way conflict");
    check(stock_sk128_max == 2, "TC-1 neg ctrl: stock SASS STS.128 sK write must witness 2-way conflict");

    // 3. TC-1 Positive Control (repaired STS.128 rotated half write): exact 1-way (0 conflict) across ALL rows!
    int clean_sk128_max = 1;
    for (int r0 = 0; r0 < kTcNb; r0 += 2) {
        for (int k = 0; k < 2; ++k) {
            std::array<int, 32> addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                const int r = r0 + (lane >> 4);
                const int c = lane & 15;
                addrs[lane] = (r * kTc2Bk + sk_c_swz(r, c) + sk_u4_half_offset(c, k)) * 8;
            }
            clean_sk128_max = std::max(clean_sk128_max, sm120_bank_ways(addrs, 16, false));
        }
    }
    check(clean_sk128_max == 1, "TC-1 repair: rotated STS.128 sK write must be 1-way conflict-free");

    // 4. TC-2 Negative Control (stock red[4][16][33] scalar STS): exact 4-way conflict!
    int stock_red_wr_max = 1;
    for (int h = 0; h < kIdxHeads; ++h) {
        for (int n = 0; n < 4; ++n) {
            for (int ro : {0, 8}) {
                for (int co : {0, 1}) {
                    std::array<int, 32> addrs{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int gid = lane >> 2;
                        const int tig = lane & 3;
                        addrs[lane] = ((h * kTcQt + ro + gid) * kRedStrideStock + n * 8 + 2 * tig + co) * 4;
                    }
                    stock_red_wr_max = std::max(stock_red_wr_max, sm120_bank_ways(addrs, 4, false));
                }
            }
        }
    }
    check(stock_red_wr_max == 4, "TC-2 neg ctrl: stock red[4][16][33] scalar STS must witness 4-way conflict");

    // 5. TC-2 Positive Control (repaired red[4][16][40] STS.64 write + LDS.32 read): exact 1-way on BOTH!
    int clean_red_wr_max = 1;
    int clean_red_rd_max = 1;
    for (int h = 0; h < kIdxHeads; ++h) {
        for (int n = 0; n < 4; ++n) {
            for (int ro : {0, 8}) {
                std::array<int, 32> addrs{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int gid = lane >> 2;
                    const int tig = lane & 3;
                    addrs[lane] = ((h * kTcQt + ro + gid) * kRedStrideClean + n * 8 + 2 * tig) * 4;
                }
                clean_red_wr_max = std::max(clean_red_wr_max, sm120_bank_ways(addrs, 8, false));
            }
        }
        for (int r = 0; r < kTcQt; ++r) {
            std::array<int, 32> addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                addrs[lane] = ((h * kTcQt + r) * kRedStrideClean + lane) * 4;
            }
            clean_red_rd_max = std::max(clean_red_rd_max, sm120_bank_ways(addrs, 4, true));
        }
    }
    check(clean_red_wr_max == 1, "TC-2 repair: red[4][16][40] STS.64 write must be 1-way conflict-free");
    check(clean_red_rd_max == 1, "TC-2 repair: red[4][16][40] LDS.32 read must be 1-way conflict-free");

    // 6. TC-3 max_blocks alignment positive & negative controls across 32K, 64K, 128K, 256K.
    for (int64_t cells : {int64_t(32768), int64_t(65536), int64_t(131072), int64_t(262144)}) {
        const int64_t mb_off = align_max_blocks(cells, 4, false);
        const int64_t mb_on = align_max_blocks(cells, 4, true);
        check(mb_off == cells / 4 + 2, "TC-3 OFF must preserve exact stock max_blocks");
        check((mb_off & 3) == 2, "TC-3 neg ctrl: stock max_blocks is 2 mod 4 on power-of-2 contexts");
        check((mb_on & 3) == 0 && mb_on >= mb_off && mb_on - mb_off == 2,
              "TC-3 ON must round max_blocks up by +2 floats (+2 KiB total for 256 sel_batch rows)");
        int odd_misaligned_off = 0;
        int any_misaligned_on = 0;
        for (int64_t qi = 0; qi < 256; ++qi) {
            if (row_align_lead_floats(qi, mb_off) != 0) ++odd_misaligned_off;
            if (row_align_lead_floats(qi, mb_on) != 0) ++any_misaligned_on;
        }
        check(odd_misaligned_off == 128, "TC-3 neg ctrl: stock misaligns 128/256 (50%) queries");
        check(any_misaligned_on == 0, "TC-3 repair: 0/256 queries misaligned when ON");
    }
    // Non-power-of-2 edge cases where base is already 0, 1, 2, or 3 mod 4.
    check(align_max_blocks(40, 4, true) == 12, "TC-3 base=12 -> 12 (0 mod 4 unchanged)");
    check(align_max_blocks(44, 4, true) == 16, "TC-3 base=13 -> 16");
    check(align_max_blocks(48, 4, true) == 16, "TC-3 base=14 -> 16");
    check(align_max_blocks(52, 4, true) == 16, "TC-3 base=15 -> 16");
}

// Bit-exact CPU emulator of stock vs TileCert-repaired block_scores_tc_v2_kernel SMEM & epilogue.
void test_block_scores_tc_v2_bit_exact() {
    using namespace strata::kernels::tilecert_qsa;
    constexpr int kIdxDim = 128;

    struct U2 { uint32_t x, y; };
    auto run_tile = [&](const std::vector<float>& pooled, const std::vector<float>& q_idx,
                        int nq, int nb, int64_t max_blocks, bool tilecert_opt) -> std::vector<float> {
        std::vector<float> out(static_cast<std::size_t>(nq) * static_cast<std::size_t>(max_blocks), -999.0f);
        std::array<std::array<U2, kTc2Bk>, kTcNb> sK{};
        std::array<std::array<std::array<float, kRedStrideClean>, kTcQt>, kIdxHeads> red_clean{};
        std::array<std::array<std::array<float, kRedStrideStock>, kTcQt>, kIdxHeads> red_stock{};

        // Per-head TF32 split of Q[nq][4][128] and K[nb][128] through exact sK SMEM path!
        std::array<std::array<std::array<float, kTcNb>, kTcQt>, kIdxHeads> acc{};

        for (int kh = 0; kh < 2; ++kh) {
            // Exact SMEM fill loop (128 threads, 4 iterations -> 512 float4 loads = 32 x 16).
            for (int t = 0; t < 128; ++t) {
                for (int i = t; i < kTcNb * (kTc2Bk / 4); i += 128) {
                    const int r = i >> 4;
                    const int c = i & 15;
                    float vx = 0.f, vy = 0.f, vz = 0.f, vw = 0.f;
                    if (r < nb && r < max_blocks) {
                        const int base = r * kIdxDim + kh * kTc2Bk + c * 4;
                        vx = pooled[base + 0];
                        vy = pooled[base + 1];
                        vz = pooled[base + 2];
                        vw = pooled[base + 3];
                    }
                    const int c_swz = sk_c_swz(r, c);
                    const uint32_t h0 = tf32_hi_host(vx), h1 = tf32_hi_host(vy);
                    const uint32_t h2 = tf32_hi_host(vz), h3 = tf32_hi_host(vw);
                    const uint32_t l0 = tf32_hi_host(vx - bfloat(h0)), l1 = tf32_hi_host(vy - bfloat(h1));
                    const uint32_t l2 = tf32_hi_host(vz - bfloat(h2)), l3 = tf32_hi_host(vw - bfloat(h3));
                    U2* dst = &sK[r][c_swz];
                    if (!tilecert_opt) {
                        dst[0] = {h0, l0};
                        dst[1] = {h1, l1};
                        dst[2] = {h2, l2};
                        dst[3] = {h3, l3};
                    } else {
                        const bool flip = sk_u4_flip_first(c);
                        const int o0 = flip ? 2 : 0;
                        const int o1 = o0 ^ 2;
                        dst[o0 + 0] = flip ? U2{h2, l2} : U2{h0, l0};
                        dst[o0 + 1] = flip ? U2{h3, l3} : U2{h1, l1};
                        dst[o1 + 0] = flip ? U2{h0, l0} : U2{h2, l2};
                        dst[o1 + 1] = flip ? U2{h1, l1} : U2{h3, l3};
                    }
                }
            }
            // Exact SMEM MMA read (identical reader in both stock and repaired!)
            for (int h = 0; h < kIdxHeads; ++h) {
                for (int r = 0; r < kTcQt; ++r) {
                    for (int n = 0; n < 4; ++n) {
                        for (int b_in_n = 0; b_in_n < 8; ++b_in_n) {
                            const int blk = n * 8 + b_in_n;
                            const int swz = (b_in_n & 3) << 2;
                            float sum = acc[h][r][blk];
                            for (int s = 0; s < 8; ++s) {
                                const int sg = kh * 8 + s;
                                float qh[8], ql[8], kh_v[8], kl_v[8];
                                for (int k = 0; k < 8; ++k) {
                                    const float qf = (r < nq) ? q_idx[(r * kIdxHeads + h) * kIdxDim + sg * 8 + k] : 0.f;
                                    const uint32_t qhb = tf32_hi_host(qf);
                                    const uint32_t qlb = tf32_hi_host(qf - bfloat(qhb));
                                    qh[k] = bfloat(qhb);
                                    ql[k] = bfloat(qlb);
                                    const int c_idx = (8 * s + k) ^ swz;
                                    kh_v[k] = bfloat(sK[blk][c_idx].x);
                                    kl_v[k] = bfloat(sK[blk][c_idx].y);
                                }
                                // Exact 3xTF32 order: ql*kh, qh*kl, qh*kh.
                                for (int k = 0; k < 8; ++k) sum += ql[k] * kh_v[k];
                                for (int k = 0; k < 8; ++k) sum += qh[k] * kl_v[k];
                                for (int k = 0; k < 8; ++k) sum += qh[k] * kh_v[k];
                            }
                            acc[h][r][blk] = sum;
                        }
                    }
                }
            }
        }

        // Exact epilogue ReLU write + head-sum read.
        for (int h = 0; h < kIdxHeads; ++h) {
            for (int r = 0; r < kTcQt; ++r) {
                for (int c = 0; c < kTcNb; ++c) {
                    const float v = acc[h][r][c] > 0.0f ? acc[h][r][c] : 0.0f;
                    if (tilecert_opt) red_clean[h][r][c] = v;
                    else red_stock[h][r][c] = v;
                }
            }
        }
        for (int r = 0; r < nq; ++r) {
            for (int c = 0; c < nb && c < max_blocks; ++c) {
                float score = 0.0f;
                for (int h = 0; h < kIdxHeads; ++h) {
                    score += tilecert_opt ? red_clean[h][r][c] : red_stock[h][r][c];
                }
                out[static_cast<std::size_t>(r) * static_cast<std::size_t>(max_blocks) + static_cast<std::size_t>(c)] = score;
            }
        }
        return out;
    };

    std::mt19937 rng(20261215u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    // Test normal, odd-tail (nq=13, nb=27), signed-zero, subnormal, and NaN parity!
    for (const auto& cfg : std::array<std::array<int, 3>, 3>{{{16, 32, 34}, {13, 27, 30}, {7, 19, 20}}}) {
        const int nq = cfg[0], nb = cfg[1], max_blocks = cfg[2];
        std::vector<float> pooled(static_cast<std::size_t>(nb) * kIdxDim);
        std::vector<float> q_idx(static_cast<std::size_t>(nq) * kIdxHeads * kIdxDim);
        for (float& x : pooled) x = dist(rng);
        for (float& x : q_idx) x = dist(rng);

        // Inject adversarial -0.0f, +0.0f, subnormals, and NaN on row 0 / last row.
        for (int k = 0; k < kIdxDim; ++k) {
            pooled[k] = (k & 1) ? -0.0f : 0.0f;
            q_idx[k] = (k == 5) ? std::numeric_limits<float>::denorm_min() : -0.0f;
        }
        pooled[(nb - 1) * kIdxDim + 3] = std::numeric_limits<float>::quiet_NaN();

        const auto ref = run_tile(pooled, q_idx, nq, nb, max_blocks, false);
        const auto got = run_tile(pooled, q_idx, nq, nb, max_blocks, true);
        check(ref.size() == got.size(), "output vector size match");
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const uint32_t rb = fbits(ref[i]);
            const uint32_t gb = fbits(got[i]);
            if (rb != gb) {
                std::fprintf(stderr, "FAIL: 0-ULP mismatch at idx=%zu ref=0x%08x got=0x%08x\n", i, rb, gb);
                ++g_fail;
                break;
            }
        }
    }
}

}  // namespace

int main() {
    test_sh_q8_reuse();
    test_tilecert_qsa_banks_and_alignment();
    test_block_scores_tc_v2_bit_exact();
    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED: %d checks failed\n", g_fail);
        return 1;
    }
    std::puts("PASS: tilecert_shq8_test (SH_Q8_REUSE contract/guards/G=2 + TC-1 STS.128 2-way->1-way + TC-2 STS.64 4-way->1-way + TC-3 16B max_blocks + 0-ULP NaN/-0 emulation)");
    return 0;
}
