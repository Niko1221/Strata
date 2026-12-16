// src/kernels/hc_soa128_contract_test.cpp - CPU-only deterministic verifier for STRATA_HC_SOA128:
//   1. Bijection of gr_repack_hc_down_soa128 + gr_dequant_hc_soa_down + down kernel lane loads (D=8192, LR=256)
//   2. Bijection of gr_repack_hc_up4_soa128 + gr_dequant_hc_soa_up4 + up4 mma.m16n8k32 fragment/scale loads
//   3. Locked gr_ssp4_locked FP32 contraction order invariance vs unconstrained NVVM FMA re-association drift
//   4. AoS-on-SoA128 BUG B reproduction (proving unguarded wide AoS reads see NaN/Inf FP16 scales)

#include "strata/kernels/hc_soa128_contract.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::hc_soa128_contract;

std::vector<uint8_t> make_random_q8_0(int64_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> exp_dist(8, 16);   // finite normal FP16 scales (~7.8e-3 .. ~2.0)
    std::uniform_int_distribution<int> mant_dist(0, 1023);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::uniform_int_distribution<int> q_dist(-127, 127);
    std::vector<uint8_t> buf((size_t) n_blocks * kQ8B);
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + (size_t) b * kQ8B;
        const uint16_t d = (uint16_t) ((sign_dist(rng) << 15) | (exp_dist(rng) << 10) | mant_dist(rng));
        write_u16_le(p, d);
        for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) q_dist(rng);
    }
    return buf;
}

int verify_down_bijection(const std::vector<uint8_t>& aos) {
    const int64_t nb = (int64_t) kLR * (kD / 32);
    const auto soa = repack_hc_down_soa128(aos);
    const auto bf_ref = dequant_aos_q8_0(aos, nb);
    const auto bf_soa = dequant_hc_soa_down(soa, nb);
    if (bf_ref != bf_soa) {
        std::printf("FAIL: down dequant bijection mismatch\n");
        return 1;
    }

    // Verify exact kernel lane load addressing in gr_down_q8_soa128_kernel
    const uint8_t* d_base = soa.data() + (size_t) kLR * kD;
    for (int row = 0; row < kLR; ++row) {
        for (int kc = 0; kc < kQ8Nkc; ++kc) {
            const uint8_t* q4_base = soa.data() + (size_t) row * kD + (size_t) kc * kQ8Kc;
            const uint8_t* dd_base = d_base + ((size_t) row * (kD / 32) + (size_t) kc * (kQ8Kc / 32)) * 2u;
            for (int lane = 0; lane < 32; ++lane) {
                const int sub = lane & 7;
                const int bl = lane >> 3;
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int bidx = 4 * s + bl;
                    const uint16_t dw_soa = read_u16_le(dd_base + (size_t) bidx * 2u);
                    const int chunk = s >> 2;
                    const int word = s & 3;
                    const uint32_t qw_soa = read_u32_le(q4_base + (size_t) (chunk * 32 + lane) * 16u + (size_t) word * 4u);
                    const uint8_t* aos_blk = aos.data() + (size_t) row * (kD / 32) * kQ8B +
                                             (size_t) kc * (kQ8Kc / 32) * kQ8B + (size_t) bidx * kQ8B;
                    const uint16_t dw_aos = read_u16_le(aos_blk);
                    const uint32_t qw_aos = read_u32_le(aos_blk + 2 + 4 * sub);
                    if (dw_soa != dw_aos || qw_soa != qw_aos) {
                        std::printf("FAIL: down kernel load mismatch row=%d kc=%d lane=%d s=%d\n", row, kc, lane, s);
                        return 1;
                    }
                }
            }
        }
    }

    // Negative check reproducing BUG B: interpreting SoA128-repacked bytes as AoS Q8_0 produces NaN/Inf FP16 scales
    size_t nan_inf_scales = 0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint16_t raw_h = read_u16_le(soa.data() + (size_t) b * kQ8B);
        if ((raw_h & 0x7c00u) == 0x7c00u) ++nan_inf_scales;
    }
    if (nan_inf_scales == 0) {
        std::printf("FAIL: expected non-zero NaN/Inf FP16 scales when reading SoA128 as AoS (BUG B witness)\n");
        return 1;
    }
    std::printf("  down SoA128 bijection (%lld blocks, 0 mismatches; AoS-as-SoA witness=%zu NaN/Inf scales): pass\n",
                (long long) nb, nan_inf_scales);
    return 0;
}

int verify_up4_bijection(const std::vector<uint8_t>& aos) {
    const int64_t nb = (int64_t) kD * kNbUp;
    const auto soa = repack_hc_up4_soa128(aos);
    const auto bf_ref = dequant_aos_q8_0(aos, nb);
    const auto bf_soa = dequant_hc_soa_up4(soa, nb);
    if (bf_ref != bf_soa) {
        std::printf("FAIL: up4 dequant bijection mismatch\n");
        return 1;
    }

    // Verify exact mma.m16n8k32 fragment + scale shuffle addressing in gr_up_q8_soa4_kernel
    const uint8_t* d_base = soa.data() + (size_t) kHC * kN * kLR;
    for (int blk_x = 0; blk_x < kN / 4; ++blk_x) {
        const int d0 = blk_x * 4;
        for (int warp = 0; warp < 4; ++warp) {
            const int b0 = warp * 2;
            const uint8_t* warp_d = d_base + ((size_t) blk_x * 4u + (size_t) warp) * 32u * 2u;
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int s0 = g >> 2;
                const int s1 = 2 + s0;
                const int dd = g & 3;
                const size_t widx = ((size_t) blk_x * 4u + (size_t) warp) * 32u + (size_t) lane;
                const uint8_t* qptr = soa.data() + widx * 32u;
                for (int bi = 0; bi < 2; ++bi) {
                    const int b = b0 + bi;
                    const uint8_t* blk0 = aos.data() + (size_t) (s0 * kN + d0 + dd) * kNbUp * kQ8B + (size_t) b * kQ8B;
                    const uint8_t* blk1 = aos.data() + (size_t) (s1 * kN + d0 + dd) * kNbUp * kQ8B + (size_t) b * kQ8B;
                    const uint16_t dw0_soa = read_u16_le(warp_d + (size_t) (bi * 16 + g) * 2u);
                    const uint16_t dw1_soa = read_u16_le(warp_d + (size_t) (bi * 16 + 8 + g) * 2u);
                    if (dw0_soa != read_u16_le(blk0) || dw1_soa != read_u16_le(blk1)) {
                        std::printf("FAIL: up4 scale shuffle mismatch blk=%d warp=%d lane=%d bi=%d\n", blk_x, warp, lane, bi);
                        return 1;
                    }
                    const uint32_t a0 = read_u32_le(qptr + (size_t) bi * 16u + 0u);
                    const uint32_t a1 = read_u32_le(qptr + (size_t) bi * 16u + 4u);
                    const uint32_t a2 = read_u32_le(qptr + (size_t) bi * 16u + 8u);
                    const uint32_t a3 = read_u32_le(qptr + (size_t) bi * 16u + 12u);
                    if (a0 != read_u32_le(blk0 + 2 + tig * 4) || a1 != read_u32_le(blk1 + 2 + tig * 4) ||
                        a2 != read_u32_le(blk0 + 18 + tig * 4) || a3 != read_u32_le(blk1 + 18 + tig * 4)) {
                        std::printf("FAIL: up4 mma fragment mismatch blk=%d warp=%d lane=%d bi=%d\n", blk_x, warp, lane, bi);
                        return 1;
                    }
                }
            }
        }
    }
    std::printf("  up4 SoA128 bijection + mma.m16n8k32 fragment/scale check (%lld blocks, 0 mismatches): pass\n",
                (long long) nb);
    return 0;
}

int verify_ssp4_locked_contract() {
    std::mt19937 rng(0x50a128u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    constexpr int kTrials = 128;
    constexpr float kEps = 1e-6f;
    int locked_diffs = 0;
    int alt_xyzw_diffs = 0;
    int alt_pair_diffs = 0;

    for (int trial = 0; trial < kTrials; ++trial) {
        std::vector<float> R(kN);
        for (float& x : R) x = dist(rng);

        auto compute_rs = [&](auto ssp_fn) {
            constexpr int kWarps = (kQ8Kc / 4) / 32;
            float ss_chunks[kQ8Nkc / kHC]{};
            for (int c_kc = 0; c_kc < kQ8Nkc / kHC; ++c_kc) {
                float warp_red[kWarps]{};
                for (int t = 0; t < kQ8Kc / 4; ++t) {
                    const int col = c_kc * kQ8Kc + 4 * t;
                    warp_red[t >> 5] += ssp_fn(R[col], R[col + 1], R[col + 2], R[col + 3]);
                }
                float chunk_sum = 0.0f;
                for (int w = 0; w < kWarps; ++w) chunk_sum += warp_red[w];
                ss_chunks[c_kc] = chunk_sum;
            }
            float ss = 0.0f;
            for (float s : ss_chunks) ss += s;
            return 1.0f / std::sqrt(std::fmaf(ss, 1.0f / (float) kN, kEps));
        };

        const float rs_locked_a = compute_rs(ssp4_locked);
        const float rs_locked_b = compute_rs(ssp4_locked);
        const float rs_alt_xyzw = compute_rs(ssp4_alt_xyzw_fma);
        const float rs_alt_pair = compute_rs(ssp4_alt_pairwise);
        if (f32_bits(rs_locked_a) != f32_bits(rs_locked_b)) ++locked_diffs;
        if (f32_bits(rs_locked_a) != f32_bits(rs_alt_xyzw)) ++alt_xyzw_diffs;
        if (f32_bits(rs_locked_a) != f32_bits(rs_alt_pair)) ++alt_pair_diffs;
    }

    if (locked_diffs != 0) {
        std::printf("FAIL: ssp4_locked not deterministic (%d diffs)\n", locked_diffs);
        return 1;
    }
    if (alt_xyzw_diffs == 0 && alt_pair_diffs == 0) {
        std::printf("FAIL: contraction drift witness did not fire (expected non-zero 1-ULP diffs)\n");
        return 1;
    }
    std::printf("  ssp4_locked FP32 contraction contract (locked diffs=%d/%d, alt_xyzw=%d/%d, alt_pair=%d/%d): pass\n",
                locked_diffs, kTrials, alt_xyzw_diffs, kTrials, alt_pair_diffs, kTrials);
    return 0;
}

}  // namespace

int main() {
    std::printf("hc_soa128_contract_test:\n");
    int bad = 0;
    bad += verify_down_bijection(make_random_q8_0((int64_t) kLR * (kD / 32), 0x11223344u));
    bad += verify_up4_bijection(make_random_q8_0((int64_t) kD * kNbUp, 0x55667788u));
    bad += verify_ssp4_locked_contract();
    std::printf("hc_soa128_contract_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
