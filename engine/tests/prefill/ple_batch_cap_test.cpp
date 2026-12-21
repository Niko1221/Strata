// tests/prefill/ple_batch_cap_test.cpp - standalone CPU unit tests for STRATA_PLE_BATCH_CAP (ple_batch_cap.hpp).
#include "strata/prefill/ple_batch_cap.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, line, expr);
        ++g_fails;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<int64_t> ple_schedule(int64_t T, uint64_t region_bytes, uint64_t per_token, int64_t cap) {
    std::vector<int64_t> out;
    const int64_t sb = strata::prefill::ple_batch_size(T, region_bytes, per_token, cap);
    if (sb <= 0) return out;
    for (int64_t s0 = 0; s0 < T; s0 += sb) {
        const int64_t nb = (T - s0) < sb ? (T - s0) : sb;
        out.push_back(nb);
    }
    return out;
}

std::vector<int64_t> draft_schedule(int64_t n_rem, uint64_t region_bytes, uint64_t per_row, int64_t cap,
                                    int64_t ring_max = -1) {
    std::vector<int64_t> out;
    const int64_t fit = static_cast<int64_t>(region_bytes / per_row) & ~int64_t(63);
    int64_t B = n_rem < fit ? n_rem : fit;
    if (ring_max >= 0) {
        const int64_t rlim = ring_max & ~int64_t(63);
        if (rlim < B) B = rlim;
    }
    B = strata::prefill::draft_kv_batch_size(B, cap);
    if (B < 64) return out;   // mirrors Prefill::draft_kv 64-row decline guard
    for (int64_t r = 0; r < n_rem; r += B) {
        const int64_t nb = (n_rem - r) < B ? (n_rem - r) : B;
        out.push_back(nb);
    }
    return out;
}

uint64_t take256(uint64_t used, uint64_t n, uint64_t sz) {
    return (used + n * sz + 256ull + 255ull) & ~255ull;
}

struct Geom {
    int64_t N, HC, HV, C, ZV, NH, NKV, HD_Q, N_EXP, K, kFF;
};

constexpr Geom kQ4Lite = {2048, 4, 32, 8192, 4096, 16, 2, 256, 256, 8, 512};
constexpr Geom kFlashNext = {2560, 4, 48, 10240, 6144, 24, 2, 256, 512, 10, 640};

// Exact region_bytes model matching prefill.cpp (STRATA_PF_ALIAS=1 or 0, own-only fused layout, tail=-1 or 0).
uint64_t region_bytes_for(const Geom& g, int64_t mT, bool pf_alias, int64_t tail) {
    const uint64_t T = static_cast<uint64_t>(mT);
    const uint64_t kKvW = static_cast<uint64_t>(g.NKV * g.HD_Q);
    const uint64_t kQW = static_cast<uint64_t>(g.NH * g.HD_Q);
    const uint64_t kQFull = 2 * kQW;
    const uint64_t cap = 2048;
    const uint64_t max_blocks = 65536 / 4 + 2;
    const uint64_t attn_sf = ((cap + 63) / 64) * static_cast<uint64_t>(g.NH) * static_cast<uint64_t>(g.HD_Q + 2) + 64;

    uint64_t gdn = 0;
    if (pf_alias) {
        gdn = take256(gdn, T * g.ZV, 4);
        gdn = take256(gdn, T * 2 * g.HV, 4);
        gdn = take256(gdn, T * g.HV, 4);
        gdn = take256(gdn, T * g.HV, 4);
        gdn = take256(gdn, T * g.C, 4);
        const uint64_t p1 = take256(0, T * g.C, 4);
        const uint64_t p2 = take256(take256(0, T * g.ZV, 4), T * g.ZV, 2);
        gdn = take256(gdn, p1 > p2 ? p1 : p2, 1);
    } else {
        gdn = take256(gdn, T * g.C, 4);
        gdn = take256(gdn, T * g.ZV, 4);
        gdn = take256(gdn, T * 2 * g.HV, 4);
        gdn = take256(gdn, T * g.HV, 4);
        gdn = take256(gdn, T * g.HV, 4);
        gdn = take256(gdn, T * g.C, 4);
        gdn = take256(gdn, T * g.ZV, 4);
        gdn = take256(gdn, T * g.ZV, 2);
    }

    uint64_t qsa = 0;
    if (pf_alias) {
        qsa = take256(qsa, T * kQFull, 4);
        qsa = take256(qsa, T * kQW, 4);
        qsa = take256(qsa, T * kQW, 4);
        qsa = take256(qsa, T * cap, 4);
        uint64_t p1 = 0;
        p1 = take256(p1, T * kKvW, 4);
        p1 = take256(p1, T * kKvW, 4);
        p1 = take256(p1, T * 128, 4);
        p1 = take256(p1, T * 512, 4);
        p1 = take256(p1, 256 * max_blocks, 4);
        uint64_t p2 = 0;
        p2 = take256(p2, T * g.ZV, 2);
        p2 = take256(p2, 32 * attn_sf, 4);
        qsa = take256(qsa, p1 > p2 ? p1 : p2, 1);
    } else {
        qsa = take256(qsa, T * kKvW, 4);
        qsa = take256(qsa, T * kKvW, 4);
        qsa = take256(qsa, T * kQFull, 4);
        qsa = take256(qsa, T * kQW, 4);
        qsa = take256(qsa, T * 128, 4);
        qsa = take256(qsa, T * 512, 4);
        qsa = take256(qsa, T * kQW, 4);
        qsa = take256(qsa, T * g.ZV, 2);
        qsa = take256(qsa, T * cap, 4);
        qsa = take256(qsa, 256 * max_blocks, 4);
        qsa = take256(qsa, 32 * attn_sf, 4);
    }

    uint64_t moe = 0;
    const uint64_t ts = tail >= 0 ? (T < static_cast<uint64_t>(tail) ? T : static_cast<uint64_t>(tail))
                                  : (T < 1023ull ? T : 1023ull);
    const uint64_t tf = T < 1023ull ? T : 1023ull;
    const uint64_t act_h = T * g.K * (static_cast<uint64_t>(g.kFF) / 64) * 80;
    const uint64_t act_x = T * (static_cast<uint64_t>(g.N) / 64) * 80;
    const uint64_t gu_a = ts * g.K * (2 * g.kFF);
    const uint64_t gu_b = (T * g.K * 8 + g.N_EXP * 32) / 4;
    const uint64_t gu = gu_a > gu_b ? gu_a : gu_b;
    const uint64_t h_a = ts * g.K * g.kFF;
    const uint64_t h_b = (act_h + 3) / 4;
    const uint64_t h = h_a > h_b ? h_a : h_b;
    moe = take256(moe, T * g.N_EXP, 4);
    moe = take256(moe, T * g.K, 4);
    moe = take256(moe, T * g.K, 4);
    moe = take256(moe, T * g.K, 4);
    moe = take256(moe, T * g.K, 4);
    moe = take256(moe, tf * g.K * g.N, 2);
    moe = take256(moe, gu, 4);
    moe = take256(moe, tf * g.K * g.kFF, 2);
    moe = take256(moe, T * g.K * g.N, 4);
    moe = take256(moe, T * g.kFF, 4);
    moe = take256(moe, T * g.kFF, 4);
    moe = take256(moe, T * g.kFF, 2);
    moe = take256(moe, T * g.N, 4);
    moe = take256(moe, T, 4);
    moe = take256(moe, act_x, 1);
    moe = take256(moe, h, 4);
    moe = take256(moe, T * g.K, 4);
    moe = take256(moe, T * g.K, 4);
    moe = take256(moe, 64, 4);
    moe = take256(moe, T * g.K, 4);

    uint64_t reg = gdn > qsa ? gdn : qsa;
    if (moe > reg) reg = moe;
    return reg;
}

uint64_t ple_per_token(const Geom& g, bool bf16x2_on) {
    const uint64_t hd = static_cast<uint64_t>(g.HC * g.N);
    return (3 * hd + static_cast<uint64_t>(g.N) + 4) * 4 +
           static_cast<uint64_t>(g.N) * (bf16x2_on ? 4ull : 2ull) + 4096ull;
}

uint64_t draft_per_row(const Geom& g) {
    const uint64_t nn = static_cast<uint64_t>(g.N);
    const uint64_t hcn = static_cast<uint64_t>(g.HC * g.N);
    const uint64_t lr = (g.N == 2048) ? 256ull : 320ull;
    const uint64_t kv = static_cast<uint64_t>(g.NKV * g.HD_Q);
    return 4 * (2 * nn + 4 * hcn + lr + static_cast<uint64_t>(g.HC) + nn + 2 * kv + 1) +
           2 * (nn + 2 * hcn + lr + nn) + 64;
}

void test_parser() {
    using strata::prefill::ple_batch_cap_parse;
    // Disabled / invalid inputs -> 0
    CHECK(ple_batch_cap_parse(nullptr) == 0);
    CHECK(ple_batch_cap_parse("") == 0);
    CHECK(ple_batch_cap_parse("0") == 0);
    CHECK(ple_batch_cap_parse("00") == 0);
    CHECK(ple_batch_cap_parse("02048") == 0);
    CHECK(ple_batch_cap_parse("-1") == 0);
    CHECK(ple_batch_cap_parse("-2048") == 0);
    CHECK(ple_batch_cap_parse("+2048") == 0);
    CHECK(ple_batch_cap_parse(" 2048") == 0);
    CHECK(ple_batch_cap_parse("2048 ") == 0);
    CHECK(ple_batch_cap_parse("2048x") == 0);
    CHECK(ple_batch_cap_parse("0x800") == 0);
    CHECK(ple_batch_cap_parse("abc") == 0);
    CHECK(ple_batch_cap_parse("9223372036854775808") == 0);          // INT64_MAX + 1 -> ERANGE
    CHECK(ple_batch_cap_parse("99999999999999999999999999") == 0);   // overflow -> ERANGE

    // Valid positive caps
    CHECK(ple_batch_cap_parse("1") == 1);
    CHECK(ple_batch_cap_parse("64") == 64);
    CHECK(ple_batch_cap_parse("127") == 127);
    CHECK(ple_batch_cap_parse("128") == 128);
    CHECK(ple_batch_cap_parse("1024") == 1024);
    CHECK(ple_batch_cap_parse("2048") == 2048);
    CHECK(ple_batch_cap_parse("4096") == 4096);
    CHECK(ple_batch_cap_parse("9223372036854775807") == (std::numeric_limits<int64_t>::max)());
}

void test_default_off_matches_stock() {
    using strata::prefill::draft_kv_batch_size;
    using strata::prefill::ple_batch_size;
    const int64_t Ts[] = {1, 63, 64, 500, 1024, 2048, 4096, 8192, 16384};
    const int64_t mTs[] = {1024, 2048, 4096, 8192, 16384};
    for (const Geom& g : {kQ4Lite, kFlashNext}) {
        for (bool x2 : {false, true}) {
            const uint64_t pt = ple_per_token(g, x2);
            for (int64_t mT : mTs) {
                for (bool alias : {false, true}) {
                    const uint64_t reg = region_bytes_for(g, mT, alias, -1);
                    for (int64_t T : Ts) {
                        const int64_t stock = T < static_cast<int64_t>(reg / pt) ? T : static_cast<int64_t>(reg / pt);
                        CHECK(ple_batch_size(T, reg, pt, 0) == stock);
                        CHECK(ple_batch_size(T, reg, pt, -1024) == stock);
                    }
                }
            }
        }
    }
    for (int64_t B : {-1, 0, 32, 63, 64, 100, 1024, 2112, 3904, 8192}) {
        CHECK(draft_kv_batch_size(B, 0) == B);
        CHECK(draft_kv_batch_size(B, -2048) == B);
    }
}

void test_edge_cases_and_safety() {
    using strata::prefill::draft_kv_batch_cap;
    using strata::prefill::draft_kv_batch_size;
    using strata::prefill::ple_batch_size;
    constexpr int64_t kMaxI64 = (std::numeric_limits<int64_t>::max)();
    constexpr uint64_t kMaxU64 = (std::numeric_limits<uint64_t>::max)();

    // Zero / negative T, zero per_token, and region_bytes < per_token -> 0 (never divides by 0 or exceeds scratch)
    CHECK(ple_batch_size(0, 1024 * 1024, 114704, 2048) == 0);
    CHECK(ple_batch_size(-16, 1024 * 1024, 114704, 2048) == 0);
    CHECK(ple_batch_size(4096, 1024 * 1024, 0, 2048) == 0);
    CHECK(ple_batch_size(4096, 0, 114704, 2048) == 0);
    CHECK(ple_batch_size(4096, 114703, 114704, 2048) == 0);
    CHECK(ple_batch_size(4096, 114704, 114704, 2048) == 1);

    // uint64_t -> int64_t overflow safety when region_bytes == UINT64_MAX and per_token == 1
    CHECK(ple_batch_size(4096, kMaxU64, 1, 0) == 4096);
    CHECK(ple_batch_size(4096, kMaxU64, 1, 2048) == 2048);
    CHECK(ple_batch_size(4096, kMaxU64, 1, kMaxI64) == 4096);

    // draft_kv_batch_cap boundaries
    CHECK(draft_kv_batch_cap(0) == 0);
    CHECK(draft_kv_batch_cap(1) == 0);
    CHECK(draft_kv_batch_cap(64) == 0);
    CHECK(draft_kv_batch_cap(127) == 0);
    CHECK(draft_kv_batch_cap(128) == 64);
    CHECK(draft_kv_batch_cap(191) == 64);
    CHECK(draft_kv_batch_cap(255) == 64);
    CHECK(draft_kv_batch_cap(256) == 128);
    CHECK(draft_kv_batch_cap(1024) == 512);
    CHECK(draft_kv_batch_cap(2048) == 1024);
    CHECK(draft_kv_batch_cap(4096) == 2048);
    CHECK(draft_kv_batch_cap(kMaxI64) == ((kMaxI64 / 2) & ~int64_t(63)));

    // CRITICAL SAFETY: B < 64 MUST NEVER be inflated to 64 (preserves Prefill::draft_kv 64-row decline & avoids OOB)
    for (int64_t cap : {int64_t(128), int64_t(1024), int64_t(2048)}) {
        CHECK(draft_kv_batch_size(0, cap) == 0);
        CHECK(draft_kv_batch_size(1, cap) == 1);
        CHECK(draft_kv_batch_size(32, cap) == 32);
        CHECK(draft_kv_batch_size(63, cap) == 63);
        CHECK(draft_kv_batch_size(64, cap) == 64);
    }
    // Small n - r0 (e.g. 100) below draft_cap stays 100, not truncated to 64
    CHECK(draft_kv_batch_size(100, 2048) == 100);
    CHECK(draft_kv_batch_size(100, 128) == 64);
    // Uncapped when 0 < cap < 128
    CHECK(draft_kv_batch_size(3904, 64) == 3904);
    CHECK(draft_kv_batch_size(3904, 127) == 3904);
}

void test_suffix_layout_invariance_controls() {
    const uint64_t pt_q4 = ple_per_token(kQ4Lite, false);
    const uint64_t dr_q4 = draft_per_row(kQ4Lite);
    CHECK(pt_q4 == 114704ull);
    CHECK(dr_q4 == 202324ull);

    const uint64_t reg_ctrl_4k = region_bytes_for(kQ4Lite, 4096, true, -1);   // Control relayout(4096)
    const uint64_t reg_trial_8k = region_bytes_for(kQ4Lite, 8192, true, -1);  // Trial permanent owned(8192)

    // NEGATIVE CONTROL (cap == 0, stock): reproduces 4K suffix layout-dependent schedule split.
    const auto ple_ctrl_stock = ple_schedule(4096, reg_ctrl_4k, pt_q4, 0);
    const auto ple_trial_stock = ple_schedule(4096, reg_trial_8k, pt_q4, 0);
    CHECK(ple_ctrl_stock.size() == 2);       // unaligned split (~3792 + ~304)
    CHECK(ple_trial_stock.size() == 1);      // single 4096 GEMM
    CHECK(ple_ctrl_stock != ple_trial_stock);

    const auto dk_ctrl_stock = draft_schedule(4096, reg_ctrl_4k, dr_q4, 0);
    const auto dk_trial_stock = draft_schedule(4096, reg_trial_8k, dr_q4, 0);
    CHECK(dk_ctrl_stock != dk_trial_stock);  // 2112+1984 vs 3904+192

    // POSITIVE CONTROL (STRATA_PLE_BATCH_CAP=2048): 100% identical PLE & draft_kv schedules across
    // m.T in {4096, 8192, 16384}, tail in {-1, 0}, PF_ALIAS in {0, 1}, on BOTH q4_lite and Flash-Next!
    const std::vector<int64_t> want_ple_4k = {2048, 2048};
    const std::vector<int64_t> want_ple_8k = {2048, 2048, 2048, 2048};
    const std::vector<int64_t> want_dk_4k = {1024, 1024, 1024, 1024};

    for (const Geom& g : {kQ4Lite, kFlashNext}) {
        const uint64_t pt = ple_per_token(g, false);
        const uint64_t pt_x2 = ple_per_token(g, true);
        const uint64_t dr = draft_per_row(g);
        for (int64_t mT : {int64_t(4096), int64_t(8192), int64_t(16384)}) {
            for (bool alias : {false, true}) {
                for (int64_t tail : {int64_t(-1), int64_t(0)}) {
                    const uint64_t reg = region_bytes_for(g, mT, alias, tail);
                    CHECK(ple_schedule(4096, reg, pt, 2048) == want_ple_4k);
                    CHECK(ple_schedule(4096, reg, pt_x2, 2048) == want_ple_4k);
                    CHECK(draft_schedule(4096, reg, dr, 2048) == want_dk_4k);
                    if (mT >= 8192) {
                        CHECK(ple_schedule(8192, reg, pt, 2048) == want_ple_8k);
                    }
                }
            }
        }
        // cap=1024 is invariant all the way down to m.T=2048 (tail=0) and m.T=1024 (tail=-1)!
        const std::vector<int64_t> want_ple_1k = {1024, 1024, 1024, 1024};
        CHECK(ple_schedule(4096, region_bytes_for(g, 1024, true, -1), pt, 1024) == want_ple_1k);
        CHECK(ple_schedule(4096, region_bytes_for(g, 2048, true, 0), pt, 1024) == want_ple_1k);
        CHECK(ple_schedule(4096, region_bytes_for(g, 8192, true, -1), pt, 1024) == want_ple_1k);
    }

    // Ring-mode kv_mode==2 constraint: smaller ring limit still wins cleanly
    CHECK(draft_schedule(4096, reg_trial_8k, dr_q4, 2048, 512) == std::vector<int64_t>(8, 512));
    // Ring too small (< 64) still triggers decline cleanly (empty schedule, never inflated!)
    CHECK(draft_schedule(4096, reg_trial_8k, dr_q4, 2048, 32).empty());
}

void test_live_env_default_off() {
    // Unless STRATA_PLE_BATCH_CAP is explicitly set in the caller's environment, default is 0 (off).
    if (std::getenv("STRATA_PLE_BATCH_CAP") == nullptr) {
        CHECK(strata::prefill::ple_batch_cap() == 0);
        // Must emit nothing and do nothing when cap == 0.
        strata::prefill::ple_batch_cap_log_once(0);
    }
}

}  // namespace

int main() {
    test_parser();
    test_default_off_matches_stock();
    test_edge_cases_and_safety();
    test_suffix_layout_invariance_controls();
    test_live_env_default_off();
    if (g_fails != 0) {
        std::fprintf(stderr, "ple_batch_cap_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("ple_batch_cap_test: ALL PASS\n");
    return 0;
}
