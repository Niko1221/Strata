// (asserts stay on in a Release build: the test is its own check)
#undef NDEBUG
// STRATA_ROUTE_TAIL_SKIP is off when it is not set, on every backend (owner decision 2026-11-19, engine 0.1.63).  0.1.42 to 0.1.62 had rank 7
// as the CUDA / HIP gfx1200 / gfx1201 default; this test fails on that rule.
// Also verifies the progressive SSD-aware tail skip math (route_ssd_tail_params, route_token_weight_sum, compute_route_tail_skip).
#include "strata/core/tail_skip_default.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using strata::core::compute_route_tail_skip;
using strata::core::kTailSkipUnsetRank;
using strata::core::kTailTierFile;
using strata::core::kTailTierGpu;
using strata::core::kTailTierRam;
using strata::core::route_ssd_tail_params;
using strata::core::route_token_weight_sum;
using strata::core::route_weight_rank;
using strata::core::tail_skip_rank_from_text;

static void simulate_window(const std::vector<int32_t>& ids, const std::vector<float>& w,
                            const std::vector<uint8_t>& expert_tier, int k, int R, float file_frac,
                            std::vector<uint8_t>& dropped_out, long& ram_drop, long& file_drop, long& rank0_drop) {
    const int n = (int) ids.size();
    std::vector<uint8_t> entry_tier((size_t) n, kTailTierGpu);
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[(size_t) i];
        if (e >= 0 && e < (int32_t) expert_tier.size()) entry_tier[(size_t) i] = expert_tier[(size_t) e];
    }
    dropped_out.assign((size_t) n, 0);
    compute_route_tail_skip(ids.data(), w.empty() ? nullptr : w.data(), entry_tier.data(), n, k, R, file_frac,
                            dropped_out.data());
    for (int i = 0; i < n; ++i) {
        if (dropped_out[(size_t) i] == 0) continue;
        const int rk = w.empty() ? (i % k) : route_weight_rank(w.data(), i, k);
        if (rk == 0) ++rank0_drop;
        if (entry_tier[(size_t) i] == kTailTierFile) ++file_drop;
        else if (entry_tier[(size_t) i] == kTailTierRam) ++ram_drop;
    }
}

static void test_ssd_aware_tail_skip() {
    // 1. Parameter monotonicity & bounds across MoE geometries.
    for (int k : {6, 8, 10, 16}) {
        for (float f : {0.01f, 0.05f, 0.15f, 0.35f, 0.50f, 0.80f, 1.0f}) {
            float prev_rc = 1.01f, prev_sb = 1.01f;
            for (int R = 1; R < k; ++R) {
                float rc = 0.0f, ss = 0.0f, sb = 0.0f, sc = 0.0f;
                route_ssd_tail_params(R, k, f, rc, ss, sb, sc);
                assert(rc >= 0.0f && rc <= prev_rc + 1e-6f);
                assert(sb > 0.0f && sb <= 0.5f + 1e-6f && sb <= prev_sb + 1e-6f);
                assert(ss > 0.0f && ss <= sb + 1e-6f);
                assert(sc >= 1.0f && sc <= 1.5f + 1e-6f);
                prev_rc = rc;
                prev_sb = sb;
            }
        }
    }

    // 2. Exact identity vs rank-only when file_frac == 0 or weights == nullptr (including 16-token x 10 = 160 entries).
    std::mt19937 rng(42);
    const int E = 64;
    for (int k : {6, 8, 10, 16}) {
        const int R = k - 1;
        std::vector<uint8_t> t_ram(E, kTailTierRam);
        for (int e = 0; e < 16; ++e) t_ram[(size_t) e] = kTailTierGpu;
        long ram_d = 0, file_d = 0, r0_old = 0, r0_new = 0;
        for (int it = 0; it < 200; ++it) {
            const int n_tok = (k == 10 && it == 0) ? 16 : 2;
            const int n = n_tok * k;
            std::vector<int32_t> ids((size_t) n);
            std::vector<float> w((size_t) n);
            for (int t = 0; t < n_tok; ++t) {
                for (int j = 0; j < k; ++j) {
                    ids[(size_t) (t * k + j)] = (int32_t) (rng() % E);
                    w[(size_t) (t * k + j)] = std::pow(0.80f, (float) j);
                }
            }
            std::vector<uint8_t> d0, d_null;
            simulate_window(ids, w, t_ram, k, R, 0.0f, d0, ram_d, file_d, r0_old);
            simulate_window(ids, {}, t_ram, k, R, 0.80f, d_null, ram_d, file_d, r0_old);
            for (int i = 0; i < n; ++i) {
                bool any_non_tail = false;
                for (int q = 0; q < n; ++q) any_non_tail |= ids[(size_t) q] == ids[(size_t) i] && (q % k) < R;
                const bool want = t_ram[(size_t) ids[(size_t) i]] != kTailTierGpu && (i % k) >= R && !any_non_tail;
                assert((d0[(size_t) i] != 0) == want);
                assert((d_null[(size_t) i] != 0) == want);
            }
        }

        // 3. Randomized 50% and 80%-SSD shift + L1/L2 budget proofs.
        for (float f : {0.50f, 0.80f}) {
            std::vector<uint8_t> t_ssd(E, kTailTierRam);
            const int n_gpu = 16;
            const int n_file = (int) std::lround((double) (E - n_gpu) * (double) f);
            for (int e = 0; e < n_gpu; ++e) t_ssd[(size_t) e] = kTailTierGpu;
            for (int e = E - n_file; e < E; ++e) t_ssd[(size_t) e] = kTailTierFile;
            long old_ram = 0, old_file = 0, ssd_ram = 0, ssd_file = 0;
            r0_old = r0_new = 0;
            for (int it = 0; it < 500; ++it) {
                std::vector<int32_t> ids((size_t) k);
                std::vector<float> w((size_t) k);
                for (int j = 0; j < k; ++j) {
                    ids[(size_t) j] = (int32_t) (rng() % E);
                    w[(size_t) j] = std::pow(0.80f, (float) j) * (0.85f + 0.3f * (float) (rng() % 100) / 100.0f);
                }
                std::vector<uint8_t> d_old, d_ssd;
                simulate_window(ids, w, t_ssd, k, R, 0.0f, d_old, old_ram, old_file, r0_old);
                simulate_window(ids, w, t_ssd, k, R, f, d_ssd, ssd_ram, ssd_file, r0_new);
                float rc = 0.0f, ss = 0.0f, sb = 0.0f, sc = 0.0f;
                float wsum = 0.0f, wtail2 = 0.0f, dw = 0.0f, dw2 = 0.0f;
                bool any_ssd = false;
                route_ssd_tail_params(R, k, f, rc, ss, sb, sc);
                for (int j = 0; j < k; ++j) {
                    wsum += w[(size_t) j];
                    if (route_weight_rank(w.data(), j, k) >= R) wtail2 = std::fmaf(w[(size_t) j], w[(size_t) j], wtail2);
                    if (d_ssd[(size_t) j]) {
                        dw += w[(size_t) j];
                        dw2 = std::fmaf(w[(size_t) j], w[(size_t) j], dw2);
                        any_ssd |= t_ssd[(size_t) ids[(size_t) j]] == kTailTierFile;
                    }
                }
                if (any_ssd) {
                    assert(dw <= sb * wsum + 1e-5f);
                    assert(dw2 <= sc * wtail2 + 1e-5f);
                }
            }
            assert(r0_new == 0);
            assert(ssd_file > old_file);
            assert(ssd_ram < old_ram);
        }
    }

    // 4. NaN / +Inf / negative / zero-sum rejection.
    for (const std::vector<float>& r : {
             std::vector<float>{0.5f, std::numeric_limits<float>::quiet_NaN(), 0.1f, 0.1f, 0.1f, 0.1f},
             {0.5f, std::numeric_limits<float>::infinity(), 0.1f, 0.1f, 0.1f, 0.1f},
             {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
             {-0.1f, 0.5f, 0.2f, 0.2f, 0.1f, 0.1f},
         }) {
        float wsum = 0.0f;
        assert(!route_token_weight_sum(r.data(), 0, 6, 6, wsum));
        std::vector<uint8_t> d;
        long rd = 0, fd = 0, r0 = 0;
        simulate_window({1, 2, 3, 4, 5, 6}, r, std::vector<uint8_t>(64, kTailTierFile), 6, 5, 0.80f, d, rd, fd, r0);
        assert(rd == 0 && fd == 0 && r0 == 0);
    }

    // 5-8. Targeted edge invariants: peaked cumulative L2 cap, SSD-first RAM backoff, cross-token rank-0 rescue, peaked k=10 guard.
    std::vector<uint8_t> d;
    long rd = 0, fd = 0, r0 = 0;
    simulate_window({1, 2, 3, 4, 5, 6, 7, 8}, {0.55f, 0.07f, 0.07f, 0.07f, 0.06f, 0.06f, 0.06f, 0.06f},
                    std::vector<uint8_t>(64, kTailTierFile), 8, 7, 0.80f, d, rd, fd, r0);
    assert(fd == 1 && d[7] == 1 && d[6] == 0 && r0 == 0);

    std::vector<uint8_t> t_mix(64, kTailTierRam);
    t_mix[20] = kTailTierFile;
    rd = fd = r0 = 0;
    simulate_window({1, 20, 2, 3, 4, 5}, {0.49f, 0.07f, 0.16f, 0.12f, 0.10f, 0.06f}, t_mix, 6, 5, 0.806f, d, rd, fd, r0);
    assert(d[1] == 1 && d[5] == 0 && fd == 1 && rd == 0);

    rd = fd = r0 = 0;
    simulate_window({1, 20, 2, 3, 4, 5, 20, 6, 7, 8, 9, 10},
                    {0.50f, 0.05f, 0.15f, 0.12f, 0.10f, 0.08f, 0.50f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f},
                    std::vector<uint8_t>(64, kTailTierFile), 6, 5, 0.80f, d, rd, fd, r0);
    assert(d[1] == 0 && d[6] == 0 && r0 == 0);

    rd = fd = r0 = 0;
    simulate_window({1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                    {0.45f, 0.20f, 0.12f, 0.08f, 0.05f, 0.04f, 0.03f, 0.015f, 0.010f, 0.005f},
                    std::vector<uint8_t>(64, kTailTierFile), 10, 9, 0.85f, d, rd, fd, r0);
    assert(fd == 1 && d[9] == 1 && d[8] == 0 && d[4] == 0 && r0 == 0);
}

int main() {
    // not set: off (the rule of 0.1.42 to 0.1.62 gave 7 on CUDA)
    static_assert(kTailSkipUnsetRank == 0, "the unset rank is off");
    assert(tail_skip_rank_from_text(nullptr) == 0);

    // set: a rank from 1 to 9 is itself, so STRATA_ROUTE_TAIL_SKIP=7 turns the skip on and any other rank is chosen the same way
    for (int r = 1; r <= 9; ++r) {
        const char text[2] = {static_cast<char>('0' + r), 0};
        assert(tail_skip_rank_from_text(text) == r);
    }
    // set to off, or to something that is not a rank 1 to 9: off, as before
    for (const char* off : {"0", "", "00", "10", "99", "-1", "-7", "off", "on", "abc", " "})
        assert(tail_skip_rank_from_text(off) == 0);
    // text that starts with a number is read as atoi reads it, as before
    assert(tail_skip_rank_from_text("7") == 7);
    assert(tail_skip_rank_from_text("7x") == 7);
    assert(tail_skip_rank_from_text(" 7") == 7);

    test_ssd_aware_tail_skip();
    {
        uint8_t drop[4] = {1, 1, 1, 1};
        const int32_t ids[4] = {1, 2, 3, 4};
        const float w[4] = {0.4f, 0.3f, 0.2f, 0.1f};
        const uint8_t gpu[4] = {kTailTierGpu, kTailTierGpu, kTailTierGpu, kTailTierGpu};
        const uint8_t ssd[4] = {kTailTierFile, kTailTierFile, kTailTierFile, kTailTierFile};
        compute_route_tail_skip(ids, w, ssd, 0, 4, 3, 0.8f, drop);
        compute_route_tail_skip(ids, w, ssd, 1, 1, 1, 0.8f, drop); assert(drop[0] == 0);
        compute_route_tail_skip(ids, w, ssd, 4, 4, 0, 0.8f, drop); assert(drop[0] == 0 && drop[3] == 0);
        compute_route_tail_skip(ids, w, ssd, 4, 4, 4, 0.8f, drop); assert(drop[0] == 0 && drop[3] == 0);
        compute_route_tail_skip(ids, w, gpu, 4, 4, 2, 0.9f, drop); assert(drop[0] == 0 && drop[3] == 0);
        for (float ff : {-0.5f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
            compute_route_tail_skip(ids, w, ssd, 4, 4, 3, ff, drop); assert(drop[0] == 0);
        }
    }

    std::cout << "tail_skip_default_test: ok\n";
    return 0;
}
