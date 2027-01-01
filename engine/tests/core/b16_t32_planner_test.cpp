// engine/tests/core/b16_t32_planner_test.cpp
// Exhaustive CPU contract, epoch-partitioner simulation, QSA/w64-TC gating,
// SMEM bank-conflict analysis, and full 1024-thread PTX mma.{m16n8k16,m8n8k16}
// bitwise 0-ULP simulator for STRATA_BATCH_WINDOW_PLANNER & STRATA_BATCH_WINDOW_CAP.
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/q8_tc_exact_w32_contract.hpp"
#include "strata/program/batch_window_planner.hpp"
#include "strata/program/serve_execution.hpp"
#include "strata/program/runtime_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace strata::program::batch_window_planner;
using namespace strata::kernels::q8_tc_exact_w32;

int g_pass = 0;
int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

// ============================================================================
// Exact IEEE-754 FP16 <-> FP32 & Q8_0 / Q8_1 helpers (matching CUDA hardware)
// ============================================================================

uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

float bits_f32(uint32_t b) {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) return bits_f32(sign);
        float m = float(mant) * (1.0f / 16777216.0f);  // mant * 2^-24
        return sign ? -m : m;
    }
    if (exp == 31) {
        return bits_f32(sign | 0x7f800000u | (mant << 13));
    }
    const uint32_t f_exp = (exp + 112u) << 23;
    return bits_f32(sign | f_exp | (mant << 13));
}

uint16_t f32_to_f16_rn(float f) {
    const uint32_t x = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x7f800000u) {
        if (absx == 0x7f800000u) return uint16_t(sign | 0x7c00u);
        return uint16_t(sign | 0x7e00u);
    }
    if (absx > 0x477fefffu) return uint16_t(sign | 0x7c00u);
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return uint16_t(sign);
        const int exp = int(absx >> 23) - 127;
        const uint32_t mant = (absx & 0x7fffffu) | 0x800000u;
        const int shift = -14 - exp + 13;
        uint32_t half_m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half_m & 1u))) ++half_m;
        return uint16_t(sign | half_m);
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

// Mirrors native_mmvq.cu i2f_small + kI2fMagic (exact for |v| <= 2^19)
constexpr int32_t kI2fMagic = 0x4b400000;
float i2f_small_host(int32_t v_plus_magic) {
    return bits_f32(uint32_t(v_plus_magic)) - 12582912.0f;
}

uint32_t funnelshift_r_host(uint32_t lo, uint32_t hi, uint32_t shift) {
    const uint32_t s = shift & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return uint32_t((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    int8_t next_i8() { return int8_t(int32_t(next_u32() & 0xffu) - 128); }
    uint16_t next_f16_scale(bool allow_neg_zero) {
        const uint32_t r = next_u32();
        if (allow_neg_zero && (r & 15u) == 0u) return 0x8000u;  // -0.0h
        if ((r & 31u) == 1u) return 0x0000u;                    // +0.0h
        if ((r & 31u) == 2u) return uint16_t((r & 0x8000u) | (1u + (r & 0x3fu)));  // subnormal
        const float v = (float(int32_t(r & 0xffffu) - 32768) / 32768.0f) * 0.25f;
        return f32_to_f16_rn(v);
    }
};

// ============================================================================
// Part 1: Env parsing, decoupled slots, arena right-sizing, reduced-precision and QSA gates
// ============================================================================

void test_env_and_caps() {
    // Strict default-OFF / fail-closed STRATA_BATCH_WINDOW_PLANNER
    expect(parse_planner_mode(nullptr) == 0, "planner nullptr -> 0");
    expect(parse_planner_mode("") == 0, "planner empty -> 0");
    expect(parse_planner_mode("0") == 0, "planner '0' -> 0");
    expect(parse_planner_mode("-1") == 0, "planner '-1' -> 0");
    expect(parse_planner_mode("3") == 0, "planner '3' -> 0 (fail-closed)");
    expect(parse_planner_mode("10") == 0, "planner '10' -> 0 (fail-closed)");
    expect(parse_planner_mode("1a") == 0, "planner '1a' -> 0 (trailing junk)");
    expect(parse_planner_mode(" 1") == 0, "planner ' 1' -> 0 (leading space)");
    expect(parse_planner_mode("true") == 0, "planner 'true' -> 0");
    expect(parse_planner_mode("1") == 1, "planner '1' -> 1 (Track-A 0-ULP)");
    expect(parse_planner_mode("2") == 2, "planner '2' -> 2 (Track-B w64 TC)");

    // Strict fail-closed STRATA_BATCH_WINDOW_CAP
    expect(parse_window_cap(nullptr, 32) == 0, "cap nullptr -> 0 (auto)");
    expect(parse_window_cap("", 32) == 0, "cap empty -> 0 (auto)");
    expect(parse_window_cap("0", 32) == 0, "cap '0' -> 0 (auto)");
    expect(parse_window_cap("-16", 32) == 0, "cap '-16' -> 0");
    expect(parse_window_cap("16x", 32) == 0, "cap '16x' -> 0");
    expect(parse_window_cap("99999999", 32) == 0, "cap overflow -> 0");
    expect(parse_window_cap("1", 32) == 8, "cap '1' on MAX_T=32 clamps to 8");
    expect(parse_window_cap("8", 32) == 8, "cap '8' on MAX_T=32 -> 8");
    expect(parse_window_cap("16", 32) == 16, "cap '16' on MAX_T=32 -> 16");
    expect(parse_window_cap("24", 32) == 24, "cap '24' on MAX_T=32 -> 24");
    expect(parse_window_cap("32", 32) == 32, "cap '32' on MAX_T=32 -> 32");
    expect(parse_window_cap("64", 32) == 32, "cap '64' on MAX_T=32 clamps to 32");
    expect(parse_window_cap("16", 8) == 8, "cap '16' on MAX_T=8 clamps to 8");

    // effective_window_cap
    expect(effective_window_cap(32, 0) == 32, "effective cap auto on MAX_T=32 -> 32");
    expect(effective_window_cap(32, 16) == 16, "effective cap 16 on MAX_T=32 -> 16");
    expect(effective_window_cap(16, 32) == 16, "effective cap 32 on MAX_T=16 -> 16");

    // Decoupled batch slot count vs verify_max_t
    expect(decoupled_max_slots(32, 16, 64, true, false) == 16, "planner OFF clamps B=32 to MAX_T=16");
    expect(decoupled_max_slots(32, 16, 64, false, true) == 16, "multi-stage clamps B=32 to MAX_T=16");
    expect(decoupled_max_slots(32, 16, 64, true, true) == 32, "planner ON decouples B=32 on MAX_T=16");
    expect(decoupled_max_slots(64, 32, 64, true, true) == 64, "planner ON allows B=64 on MAX_T=32");
    expect(decoupled_max_slots(96, 32, 64, true, true) == 64, "planner ON clamps B=96 to kBatchMaxSlots=64");

    // Verifier arena right-sizing: +0 MiB on B=1 solo and +0 MiB on B=8+MTP in MAX_T=32 builds!
    expect(verifier_window_max_t(4, 0, false, false, 32, 0) == 4, "B=1 solo spec=4 untouched on MAX_T=32");
    expect(verifier_window_max_t(8, 0, false, false, 32, 0) == 8, "B=1 solo spec=8 untouched on MAX_T=32");
    expect(verifier_window_max_t(2, 8, true, false, 32, 0) == 16, "B=8+MTP on MAX_T=32 right-sizes to 16 (+0 MiB!)");
    expect(verifier_window_max_t(2, 16, true, false, 32, 0) == 32, "B=16+MTP on MAX_T=32 auto -> 32 (single window)");
    expect(verifier_window_max_t(2, 16, true, false, 32, 16) == 16, "B=16+MTP on MAX_T=32 CAP=16 -> 16 (2x16 ablation)");
    expect(verifier_window_max_t(2, 16, false, false, 32, 0) == 16, "B=16 plain on MAX_T=32 right-sizes to 16");
    expect(verifier_window_max_t(2, 32, false, false, 32, 0) == 32, "B=32 plain on MAX_T=32 -> 32");
    expect(verifier_window_max_t(4, 8, true, true, 32, 0) == 32, "B=8 DF2 on MAX_T=32 -> 32");
    expect(verifier_window_max_t(4, 8, true, true, 32, 16) == 16, "B=8 DF2 on MAX_T=32 CAP=16 -> 16");

    // Check when the planner allows reduced-precision w64 TC kernels.
    expect(allow_tier2_w64_tc(-1, 0), "stock (planner=0) keeps sm_120 default w64 TC");
    expect(!allow_tier2_w64_tc(-1, 1), "Track-A (planner=1) blocks silent auto w64 TC for strict 0-ULP");
    expect(allow_tier2_w64_tc(-1, 2), "Track-B (planner=2) allows auto w64 TC for T=32 A/B");
    expect(allow_tier2_w64_tc(1, 1), "explicit user STRATA_*_W64_TC=1 overrides Track-A");
    expect(allow_tier2_w64_tc(2, 1), "explicit user STRATA_*_W64_TC=2 overrides Track-A");
    expect(!allow_tier2_w64_tc(0, 2), "explicit user STRATA_*_W64_TC=0 always disables");

    // dense_i8_tc decode 0-ULP gate (prevents dense_i8_tc from shadowing q8_tc_exact_w32 in mode 1)
    expect(allow_dense_i8_tc_decode(-1, 0), "stock (planner=0) keeps default dense_i8_tc decode unchanged");
    expect(!allow_dense_i8_tc_decode(-1, 1), "Track-A (planner=1) disables auto dense_i8_tc so q8_tc_exact_w32 is never shadowed");
    expect(allow_dense_i8_tc_decode(-1, 2), "Track-B (planner=2) keeps auto dense_i8_tc decode enabled");
    expect(allow_dense_i8_tc_decode(1, 1), "explicit STRATA_DENSE_I8_TC=1 overrides Track-A");
    expect(!allow_dense_i8_tc_decode(0, 0), "explicit STRATA_DENSE_I8_TC=0 disables even under stock");
    expect(!allow_dense_i8_tc_decode(0, 2), "explicit STRATA_DENSE_I8_TC=0 disables under Track-B");

    // fixed_graph_max_slots regression (PLANNER=1|2 + CAP=16 on MAX_T=32 + plain --batch 32 + FIXED_GRAPH=1)
    expect(fixed_graph_max_slots(false, 32, 16, 16) == 32, "planner OFF preserves stock kVerifyMaxT fixed_graph limit");
    expect(fixed_graph_max_slots(true, 32, 16, 16) == 16, "planner ON + CAP=16 clamps fixed_graph limit to 16 (blocks B=32 S>ver.max_t_ abort)");
    expect(fixed_graph_max_slots(true, 32, 32, 16) == 16, "planner ON clamps fixed_graph limit to min(win_cap, ver_max_t)");
    expect(fixed_graph_max_slots(true, 32, 32, 32) == 32, "planner ON + CAP=32 allows fixed_graph up to 32 slots");
    expect(!(32 <= fixed_graph_max_slots(true, 32, 16, verifier_window_max_t(2, 32, false, false, 32, 16))),
           "regression: plain --batch 32 with CAP=16 on MAX_T=32 never enables fixed_graph");

    // QSA grouped append & stream_opt / batch64 gates
    expect(!qsa_append_groups_allowed(32, 16, false), "negative control: stock rejects 32-row QSA grouped append");
    expect(qsa_append_groups_allowed(16, 16, false), "stock allows 16-row QSA grouped append");
    expect(qsa_append_groups_allowed(32, 16, true), "planner ON allows entering 32-row QSA grouped append loop");
    expect(!qsa_stream_opt_wanted(false, 32, 16, false), "stock keeps stream_opt OFF when env unset");
    expect(!qsa_stream_opt_wanted(false, 16, 16, true), "planner ON keeps rows_ok at T<=16");
    expect(qsa_stream_opt_wanted(false, 17, 16, true), "planner ON enables stream_opt at T=17..32");
    expect(qsa_stream_opt_wanted(false, 32, 16, true), "planner ON enables stream_opt at T=32");
    expect(!qsa_attn_batch64_wanted(false, false), "stock keeps legacy 8-slot attn chunk when both OFF");
    expect(qsa_attn_batch64_wanted(true, false), "explicit STRATA_QSA_ATTN_BATCH64=1 enables batch64");
    expect(qsa_attn_batch64_wanted(false, true), "planner ON enables QsaAttnSlotPtrs64 single-launch attn");

    // Simulate verify.cpp slot-run grouping loop bounds check (16 slots x 2 rows = PASS; 17 slots = fail-closed!)
    auto sim_qsa_group_runs = [](const std::vector<int>& brow, int max_groups, bool planner_on, int& ng_out) -> bool {
        ng_out = 0;
        const int n_rows = int(brow.size());
        if (!qsa_append_groups_allowed(n_rows, max_groups, planner_on)) return false;
        std::vector<int> seen;
        bool ok = true;
        for (int t = 0; t < n_rows && ok;) {
            const int first = t;
            while (t < n_rows && brow[size_t(t)] == brow[size_t(first)]) ++t;
            if (ng_out >= max_groups) {
                ok = false;
                break;
            }
            for (int prev : seen) {
                if (prev == brow[size_t(first)]) { ok = false; break; }
            }
            if (!ok) break;
            seen.push_back(brow[size_t(first)]);
            ++ng_out;
        }
        return ok;
    };
    {
        std::vector<int> b16_mtp;
        for (int s = 0; s < 16; ++s) { b16_mtp.push_back(s); b16_mtp.push_back(s); }
        int ng = 0;
        expect(!sim_qsa_group_runs(b16_mtp, 16, false, ng), "negative control: B=16+MTP fails stock QSA append groups");
        expect(sim_qsa_group_runs(b16_mtp, 16, true, ng) && ng == 16, "B=16+MTP (32 rows, 16 slots) packs into 16 groups in 1 launch");

        // Adversarial: 17 distinct slots in 32 rows -> MUST fail-closed without OOB!
        std::vector<int> b17_slots;
        for (int s = 0; s < 17; ++s) b17_slots.push_back(s);
        expect(!sim_qsa_group_runs(b17_slots, 16, true, ng) && ng == 16, "adversarial: 17 distinct slots fails closed at ng==16 (no OOB)");
    }
}

// ============================================================================
// Part 2: Canonical Epoch Window Partitioner (positive, negative, adversarial)
// ============================================================================

std::string layout_key(const int* slots, const int* rows, int count) {
    std::string k;
    for (int i = 0; i < count; ++i) {
        if (i > 0) k.push_back(',');
        k += std::to_string(slots[i]);
        k.push_back(':');
        k += std::to_string(rows[i]);
    }
    return k;
}

void test_epoch_window_planner() {
    // 1. Full-fit B=16+MTP on win_cap=32 -> strictly canonical [0..15], 1 graph even with non-zero cursor!
    {
        bool act[16];
        int req[16];
        for (int i = 0; i < 16; ++i) { act[i] = true; req[i] = 2; }
        std::set<std::string> graphs;
        std::size_t cursor = 9;
        for (int step = 0; step < 50; ++step) {
            const auto p = plan_epoch_window(act, req, 16, 32, cursor);
            expect(p.full_fit && p.epoch_done && p.count == 16 && p.total_rows == 32 && p.next_cursor == 0,
                   "B=16+MTP full-fit on win_cap=32");
            for (int i = 0; i < 16; ++i) expect(p.slots[i] == i && p.rows[i] == 2, "canonical ascending slot order");
            graphs.insert(layout_key(p.slots, p.rows, p.count));
            cursor = p.next_cursor;
        }
        expect(graphs.size() == 1, "B=16+MTP on win_cap=32 captures exactly 1 graph");
    }

    // 2. Negative control vs EpochWindowPlanner on 15 active MTP slots (30 rows) with win_cap=16:
    //    Stock cyclic next_slot produces 15 unique graphs; EpochWindowPlanner produces 2!
    {
        bool act[16];
        int req[16];
        for (int i = 0; i < 16; ++i) { act[i] = (i < 15); req[i] = 2; }

        // Stock cyclic simulation (mirrors generate.cpp:19971-19997)
        std::set<std::string> stock_graphs;
        std::size_t stock_next = 0;
        for (int step = 0; step < 100; ++step) {
            int slots[32], rows[32], A = 0, S = 0;
            for (int off = 0; off < 16; ++off) {
                const int b = int((stock_next + std::size_t(off)) % 16u);
                if (!act[b]) continue;
                if (S + req[b] > 16) break;
                slots[A] = b;
                rows[A] = req[b];
                S += req[b];
                ++A;
            }
            if (A > 0) stock_next = std::size_t((slots[A - 1] + 1) % 16);
            stock_graphs.insert(layout_key(slots, rows, A));
        }
        expect(stock_graphs.size() == 15, "negative control: stock cyclic rotation creates 15 unique graphs on 15 MTP slots");

        // EpochWindowPlanner simulation
        std::set<std::string> epoch_graphs;
        std::array<int, 16> served{};
        std::size_t cursor = 0;
        for (int step = 0; step < 100; ++step) {
            const auto p = plan_epoch_window(act, req, 16, 16, cursor);
            expect(!p.full_fit && p.count >= 7 && p.count <= 8 && p.total_rows <= 16, "15 MTP slots on win_cap=16");
            for (int i = 1; i < p.count; ++i) expect(p.slots[i] > p.slots[i - 1], "strictly ascending slots in epoch window");
            for (int i = 0; i < p.count; ++i) ++served[size_t(p.slots[i])];
            epoch_graphs.insert(layout_key(p.slots, p.rows, p.count));
            cursor = p.next_cursor;
        }
        expect(epoch_graphs.size() == 2, "EpochWindowPlanner collapses 15 cyclic graphs down to 2 canonical graphs (7.5x)");
        for (int i = 0; i < 15; ++i) expect(served[size_t(i)] == 50, "100% fair service (50 windows each, 0 starvation)");
        expect(served[15] == 0, "inactive slot 15 never scheduled");
    }

    // 3. Decoupled plain B=24 on win_cap=16 -> 2 canonical graphs ([0..15], [16..23]) vs 24 cyclic!
    {
        bool act[24];
        int req[24];
        for (int i = 0; i < 24; ++i) { act[i] = true; req[i] = 1; }
        std::set<std::string> epoch_graphs;
        std::array<int, 24> served{};
        std::size_t cursor = 0;
        for (int step = 0; step < 80; ++step) {
            const auto p = plan_epoch_window(act, req, 24, 16, cursor);
            for (int i = 0; i < p.count; ++i) ++served[size_t(p.slots[i])];
            epoch_graphs.insert(layout_key(p.slots, p.rows, p.count));
            cursor = p.next_cursor;
        }
        expect(epoch_graphs.size() == 2, "B=24 plain on win_cap=16 -> 2 canonical graphs (12x vs cyclic)");
        for (int i = 0; i < 24; ++i) expect(served[size_t(i)] == 40, "B=24 plain 100% fair service");
    }

    // 4. Adversarial mid-epoch tail completion: cursor at 14, slots 14 & 15 finish -> immediate wrap to 0!
    {
        bool act[16];
        int req[16];
        for (int i = 0; i < 16; ++i) { act[i] = (i < 14); req[i] = 2; }
        const auto p = plan_epoch_window(act, req, 16, 16, 14);
        expect(p.count == 8 && p.slots[0] == 0 && p.slots[7] == 7 && p.next_cursor == 8,
               "mid-epoch tail completion cleanly resets cursor to 0 with no empty window");
    }

    // 5. Variable-row DFlash2/Suffix packing
    {
        bool act[6] = {true, true, true, true, true, true};
        int req[6] = {4, 2, 6, 4, 3, 5};
        const auto p0 = plan_epoch_window(act, req, 6, 16, 0);
        expect(p0.count == 4 && p0.total_rows == 16 && p0.next_cursor == 4 && !p0.epoch_done, "DF2 var-row window 0");
        const auto p1 = plan_epoch_window(act, req, 6, 16, p0.next_cursor);
        expect(p1.count == 2 && p1.slots[0] == 4 && p1.slots[1] == 5 && p1.total_rows == 8 && p1.next_cursor == 0 && p1.epoch_done,
               "DF2 var-row window 1 completes epoch");
    }

    // 6. Adversarial single oversized slot & empty/null inputs
    {
        bool act[2] = {true, false};
        int req[2] = {20, 1};
        const auto p = plan_epoch_window(act, req, 2, 16, 0);
        expect(p.count == 1 && p.slots[0] == 0 && p.rows[0] == 16 && p.total_rows == 16 && p.epoch_done,
               "oversized single slot clamps to win_cap for guaranteed forward progress");

        bool none[4] = {false, false, false, false};
        int r0[4] = {2, 2, 2, 2};
        const auto pe = plan_epoch_window(none, r0, 4, 16, 3);
        expect(pe.count == 0 && pe.total_rows == 0 && pe.next_cursor == 0 && pe.epoch_done, "no active slots -> empty plan");

        const auto pn = plan_epoch_window(nullptr, nullptr, 0, 0, 0);
        expect(pn.count == 0 && pn.epoch_done, "null/zero inputs -> safe empty plan");
    }
}

// ============================================================================
// Part 3: q8_tc_exact_w32 Contract, SMEM Bank Conflicts & Disjoint cp.async
// ============================================================================

void test_w32_contract_and_smem() {
    // Disjoint cp.async bijections for BM=16 and BM=8
    auto check_cp_async = [&](int bm, int w_transfers, int x_base) {
        expect(w_transfers <= x_base, "W and X cp.async thread ranges strictly disjoint");
        std::vector<int> w_seen(size_t(bm * kSubChunkWU4), 0);
        std::vector<int> x_seen(size_t(kTileCols * kSubChunkXU4), 0);
        for (int tid = 0; tid < kThreads; ++tid) {
            const bool is_w = tid < w_transfers;
            const bool is_x = tid >= x_base;
            expect(!(is_w && is_x), "no thread issues both W and X cp.async");
            if (is_w) {
                const int row = tid / kSubChunkWU4;
                const int seg = tid - row * kSubChunkWU4;
                ++w_seen[size_t(row * kSubChunkWU4 + seg)];
            }
            if (is_x) {
                const int xi = tid - x_base;
                const int tk = xi / kSubChunkXU4;
                const int seg = xi - tk * kSubChunkXU4;
                ++x_seen[size_t(tk * kSubChunkXU4 + seg)];
            }
        }
        for (int v : w_seen) expect(v == 1, "bijective 1:1 W cp.async coverage");
        for (int v : x_seen) expect(v == 1, "bijective 1:1 X cp.async coverage");
    };
    check_cp_async(16, Layout<16>::kStageWTransfers, Layout<16>::kStageXBaseTid);
    check_cp_async(8, Layout<8>::kStageWTransfers, Layout<8>::kStageXBaseTid);

    // Zero-bank-conflict check for sw, sx, and u.red epilogue
    auto check_banks_zero_conflict = [](const std::array<int, 32>& word_addrs, const char* label) {
        std::array<std::set<int>, 32> bank_words{};
        for (int lane = 0; lane < 32; ++lane) {
            const int w = word_addrs[size_t(lane)];
            bank_words[size_t(w & 31)].insert(w);
        }
        int max_way = 0;
        for (int b = 0; b < 32; ++b) {
            const int sz = int(bank_words[size_t(b)].size());
            if (sz > max_way) max_way = sz;
        }
        expect(max_way == 1, label);
    };

    // sw even kw (u[word_idx] & u[word_idx+1]) and odd kw (direct uint32_t)
    for (int kw = 0; kw < 8; ++kw) {
        for (int half = 0; half < 2; ++half) {
            const bool odd = (kw & 1) != 0;
            std::array<int, 32> addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int base_bytes = g * kSmemWStride + kw * kBlockWBytes;
                const int byte_off = odd ? (base_bytes + 2 + half * 16 + tig * 4)
                                         : (base_bytes + (half * 4 + tig) * 4);
                expect((byte_off & 3) == 0, "sw LDS.32 4B-aligned");
                addrs[size_t(lane)] = byte_off >> 2;
            }
            check_banks_zero_conflict(addrs, "sw LDS.32 0-way bank conflict");
        }
    }
    // sx loads (tg = tw*8 + g, tig = 0..3)
    for (int kw = 0; kw < 8; ++kw) {
        for (int tw = 0; tw < 4; ++tw) {
            std::array<int, 32> addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int tg = tw * 8 + g;
                const int byte_off = tg * kSmemXStride + kw * kBlockXBytes + 4 + tig * 4;
                expect((byte_off & 3) == 0, "sx LDS.32 4B-aligned");
                addrs[size_t(lane)] = byte_off >> 2;
            }
            check_banks_zero_conflict(addrs, "sx LDS.32 0-way bank conflict");
        }
    }
    // u.red epilogue loads (BM=8: 256 thr; BM=16: 512 thr)
    for (int bm : {8, 16}) {
        const int epi_threads = kTileCols * bm;
        const int shift = (bm == 16) ? 4 : 3;
        for (int w0 = 0; w0 < epi_threads; w0 += 32) {
            std::array<int, 32> addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = w0 + lane;
                const int erow = tid & (bm - 1);
                const int ecol = tid >> shift;
                addrs[size_t(lane)] = ecol * bm + erow;
            }
            check_banks_zero_conflict(addrs, "u.red epilogue 0-way bank conflict");
        }
    }

    // Eligibility contract (positive & negative controls)
    const std::uintptr_t kAlign = 0x10000u;
    expect(!eligible_single(0, true, 2048, 2048, 32, 32, kAlign, kAlign, kAlign, true), "planner=0 -> ineligible");
    expect(!eligible_single(1, true, 2048, 2048, 32, 16, kAlign, kAlign, kAlign, true), "MAX_T=16 -> ineligible");
    expect(!eligible_single(1, true, 2048, 2048, 16, 32, kAlign, kAlign, kAlign, true), "ncols=16 -> ineligible (handled by v2/stock)");
    expect(!eligible_single(1, true, 2048, 2048, 33, 32, kAlign, kAlign, kAlign, true), "ncols=33 -> ineligible");
    expect(!eligible_single(1, false, 2048, 2048, 32, 32, kAlign, kAlign, kAlign, true), "multi_exact=false -> ineligible");
    expect(!eligible_single(1, true, 2048, 2048, 32, 32, kAlign, kAlign, kAlign, false), "non-CUDA backend_ok=false -> ineligible");
    expect(!eligible_single(1, true, 2048, 2048, 32, 32, kAlign + 8u, kAlign, kAlign, true), "misaligned W -> ineligible");
    expect(!eligible_single(1, true, 2048, 2048, 32, 32, kAlign, kAlign + 8u, kAlign, true), "misaligned X -> ineligible");
    expect(!eligible_single(1, true, 2048, 2048, 32, 32, kAlign, kAlign, kAlign + 2u, true), "misaligned Y -> ineligible");
    expect(!eligible_single(1, true, 128, 2048, 32, 32, kAlign, kAlign, kAlign, true), "n_in=128 < 256 -> ineligible");
    expect(!eligible_single(1, true, 2048, 128, 32, 32, kAlign, kAlign, kAlign, true), "n_out=128 < 256 -> ineligible");
    expect(eligible_single(1, true, 2048, 2048, 17, 32, kAlign, kAlign, kAlign, true), "T=17 on MAX_T=32 -> eligible");
    expect(eligible_single(1, true, 2048, 248320, 32, 32, kAlign, kAlign, kAlign, true), "T=32 lm_head -> eligible");
    expect(eligible_multi(2, true, 2048, 32, 32, kAlign, kAlign, kAlign, 8192, kAlign, kAlign, 512, kAlign, kAlign, 512, true),
           "T=32 3-matrix QSA wq+wk+wv -> eligible");
    expect(!eligible_multi(1, true, 2048, 32, 32, kAlign, kAlign, kAlign, 8192, 0u, 0u, 0, kAlign, kAlign, 512, true),
           "n1==0 && n2>0 -> ineligible");

    expect(tile_rows_for(1024) == 8 && tile_rows_for(2048) == 8 && tile_rows_for(2049) == 16 && tile_rows_for(248320) == 16,
           "BM=8 for total_out<=2048, BM=16 for >2048");

    // stage_spec exact partition of [0, chunks)
    for (int chunks : {1, 2, 3, 4, 5, 8, 12, 16, 32}) {
        std::vector<int> seen(size_t(chunks), 0);
        int w = 0, it = 0, visited = 0;
        for (;;) {
            const StageSpec s = stage_spec(w, it, chunks);
            expect(s.chunk >= 0 && s.chunk < chunks, "stage_spec chunk in range");
            ++seen[size_t(s.chunk)];
            ++visited;
            const StageSpec nxt = next_stage_spec(w, it, chunks);
            if (nxt.chunk < 0) break;
            if (s.is_last) { ++w; it = 0; } else { ++it; }
        }
        expect(visited == chunks, "stage_spec visits exact chunk count");
        for (int c : seen) expect(c == 1, "every chunk visited exactly once");
    }
}

// ============================================================================
// Part 4: Full 1024-Thread PTX mma.{m16n8k16,m8n8k16} 0-ULP Bitwise Simulator
// ============================================================================

// Exact reference matching native_mmvq.cu SmallTraits<Q80Block, 8> + native_mmvq_multi_kernel
std::vector<float> ref_native_q8_0_mmvq(const std::vector<uint8_t>& w_bytes,
                                        const std::vector<uint8_t>& x_bytes,
                                        int n_in, int n_out, int T) {
    const int chunks = n_in / kSubChunkElems;
    const size_t w_rbytes = size_t(chunks) * size_t(kSubChunkWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kSubChunkXBytes);
    std::vector<float> out(size_t(T) * size_t(n_out), 0.0f);

    for (int col = 0; col < T; ++col) {
        const uint8_t* x_col = x_bytes.data() + size_t(col) * x_rbytes;
        for (int row = 0; row < n_out; ++row) {
            const uint8_t* w_row = w_bytes.data() + size_t(row) * w_rbytes;
            // 4 warps (w = 0..3) x 32 lanes (lane = kw * 4 + t)
            float warp_acc[4][8][4] = {};
            for (int w = 0; w < 4; ++w) {
                for (int chunk = w; chunk < chunks; chunk += 4) {
                    for (int kw = 0; kw < 8; ++kw) {
                        const uint8_t* wb = w_row + size_t(chunk) * kSubChunkWBytes + kw * kBlockWBytes;
                        const uint8_t* xb = x_col + size_t(chunk) * kSubChunkXBytes + kw * kBlockXBytes;
                        uint16_t dw_h = 0, dx_h = 0;
                        std::memcpy(&dw_h, wb, 2);
                        std::memcpy(&dx_h, xb, 2);
                        const float sc = f16_to_f32(dw_h) * f16_to_f32(dx_h);
                        for (int t = 0; t < 4; ++t) {
                            int32_t dp = 0;
                            for (int i = 0; i < 8; ++i) {
                                const int8_t wq = int8_t(wb[2 + t * 8 + i]);
                                const int8_t xq = int8_t(xb[4 + t * 8 + i]);
                                dp += int32_t(wq) * int32_t(xq);
                            }
                            warp_acc[w][kw][t] += sc * i2f_small_host(dp + kI2fMagic);
                        }
                    }
                }
            }
            // Sum across the 4 warp-slices w = 0..3
            float lane_sum[8][4] = {};
            for (int kw = 0; kw < 8; ++kw) {
                for (int t = 0; t < 4; ++t) {
                    float s = warp_acc[0][kw][t];
                    s += warp_acc[1][kw][t];
                    s += warp_acc[2][kw][t];
                    s += warp_acc[3][kw][t];
                    lane_sum[kw][t] = s;
                }
            }
            // Exact XOR butterfly matching warp_sum / s26ts::tsum
            float c[4] = {};
            for (int t = 0; t < 4; ++t) {
                const float a04 = lane_sum[0][t] + lane_sum[4][t];
                const float a26 = lane_sum[2][t] + lane_sum[6][t];
                const float a15 = lane_sum[1][t] + lane_sum[5][t];
                const float a37 = lane_sum[3][t] + lane_sum[7][t];
                c[t] = (a04 + a26) + (a15 + a37);
            }
            out[size_t(col) * size_t(n_out) + size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
        }
    }
    return out;
}

// Exact PTX 9.5 mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 warp-level simulator
void sim_mma_m16n8k16_z(const std::array<uint32_t, 32>& a0_lane,
                        const std::array<uint32_t, 32>& a1_lane,
                        const std::array<uint32_t, 32>& b0_lane,
                        std::array<std::array<int32_t, 4>, 32>& d_lane) {
    int8_t A[16][16] = {};
    int8_t B[16][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        for (int k = 0; k < 4; ++k) {
            A[g][tig * 4 + k] = int8_t((a0_lane[size_t(lane)] >> (k * 8)) & 0xffu);
            A[g + 8][tig * 4 + k] = int8_t((a1_lane[size_t(lane)] >> (k * 8)) & 0xffu);
            B[tig * 4 + k][g] = int8_t((b0_lane[size_t(lane)] >> (k * 8)) & 0xffu);
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int rows[2] = {g, g + 8};
        const int cols[2] = {2 * tig, 2 * tig + 1};
        for (int ri = 0; ri < 2; ++ri) {
            for (int ci = 0; ci < 2; ++ci) {
                int32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += int32_t(A[rows[ri]][k]) * int32_t(B[k][cols[ci]]);
                d_lane[size_t(lane)][size_t(ri * 2 + ci)] = acc;
            }
        }
    }
}

// Exact PTX 9.5 mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 warp-level simulator
void sim_mma_m8n8k16_z(const std::array<uint32_t, 32>& a0_lane,
                       const std::array<uint32_t, 32>& b0_lane,
                       std::array<std::array<int32_t, 2>, 32>& d_lane) {
    int8_t A[8][16] = {};
    int8_t B[16][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        for (int k = 0; k < 4; ++k) {
            A[g][tig * 4 + k] = int8_t((a0_lane[size_t(lane)] >> (k * 8)) & 0xffu);
            B[tig * 4 + k][g] = int8_t((b0_lane[size_t(lane)] >> (k * 8)) & 0xffu);
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int tig = lane & 3;
        for (int ci = 0; ci < 2; ++ci) {
            int32_t acc = 0;
            for (int k = 0; k < 16; ++k) acc += int32_t(A[g][k]) * int32_t(B[k][2 * tig + ci]);
            d_lane[size_t(lane)][size_t(ci)] = acc;
        }
    }
}

// Full 1024-thread CTA simulator mirroring q8_0_tc_exact_w32_kernel<BM> line-for-line
template<int BM>
void sim_q8_w32_kernel(const uint8_t* w0, float* y0, int n0, int b0,
                       const uint8_t* w1, float* y1, int n1, int b1,
                       const uint8_t* w2, float* y2, int n2,
                       const uint8_t* x_bytes, int n_in, int T,
                       bool inject_bad_order = false) {
    using L = Layout<BM>;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    const MultiGrid mg = compute_multi_grid(BM, n0, n1, n2);
    const int chunks = n_in / kSubChunkElems;
    const size_t w_rbytes = size_t(chunks) * size_t(kSubChunkWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kSubChunkXBytes);

    auto ld32_even = [](const uint8_t* blk, int word_idx) -> uint32_t {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, blk + word_idx * 4, 4);
        std::memcpy(&hi, blk + (word_idx + 1) * 4, 4);
        return funnelshift_r_host(lo, hi, 16u);
    };
    auto ld32_odd = [](const uint8_t* blk, int byte_off) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, blk + byte_off, 4);
        return v;
    };
    auto smem_f16 = [](const uint8_t* p) -> float {
        uint16_t h = 0;
        std::memcpy(&h, p, 2);
        return f16_to_f32(h);
    };

    for (int bxi = 0; bxi < mg.total; ++bxi) {
        const uint8_t* weights = w0;
        float* y = y0;
        int n_out = n0;
        int m0 = bxi * BM;
        if (bxi >= b1) {
            weights = w2; y = y2; n_out = n2; m0 = (bxi - b1) * BM;
        } else if (bxi >= b0) {
            weights = w1; y = y1; n_out = n1; m0 = (bxi - b0) * BM;
        }

        // Static SMEM buffers
        std::vector<uint8_t> sw(size_t(2 * BM * kSmemWStride), 0);
        std::vector<uint8_t> sx(size_t(2 * kTileCols * kSmemXStride), 0);
        auto sw_at = [&](int slot, int row) -> uint8_t* {
            return sw.data() + (size_t(slot) * BM + size_t(row)) * kSmemWStride;
        };
        auto sx_at = [&](int slot, int tk) -> uint8_t* {
            return sx.data() + (size_t(slot) * kTileCols + size_t(tk)) * kSmemXStride;
        };

        auto stage_chunk = [&](int chunk, int slot) {
            for (int tid = 0; tid < kThreads; ++tid) {
                if (tid < L::kStageWTransfers) {
                    const int wr = tid / kSubChunkWU4;
                    const int ws = tid - wr * kSubChunkWU4;
                    uint8_t* dst = sw_at(slot, wr) + ws * 16;
                    if (m0 + wr < n_out) {
                        const uint8_t* src = weights + size_t(m0 + wr) * w_rbytes +
                                             size_t(chunk) * kSubChunkWBytes + size_t(ws) * 16u;
                        std::memcpy(dst, src, 16);
                    } else {
                        std::memset(dst, 0, 16);
                    }
                }
                if (tid >= L::kStageXBaseTid) {
                    const int xi = tid - L::kStageXBaseTid;
                    const int xt = xi / kSubChunkXU4;
                    const int xs = xi - xt * kSubChunkXU4;
                    uint8_t* dst = sx_at(slot, xt) + xs * 16;
                    if (xt < T) {
                        const uint8_t* src = x_bytes + size_t(xt) * x_rbytes +
                                             size_t(chunk) * kSubChunkXBytes + size_t(xs) * 16u;
                        std::memcpy(dst, src, 16);
                    } else {
                        std::memset(dst, 0, 16);
                    }
                }
            }
        };

        // Per-thread accumulators [tid][4][kNR]
        std::vector<std::array<std::array<float, kNR>, 4>> sum_w(kThreads);
        std::vector<std::array<std::array<float, kNR>, 4>> tmp_w(kThreads);
        for (int tid = 0; tid < kThreads; ++tid) {
            for (int t = 0; t < 4; ++t) { sum_w[tid][t].fill(0.0f); tmp_w[tid][t].fill(0.0f); }
        }

        const StageSpec st0 = stage_spec(0, 0, chunks);
        stage_chunk(st0.chunk, 0);

        int w_idx = 0, it_idx = 0, cur = 0;
        for (;;) {
            StageSpec si = stage_spec(w_idx, it_idx, chunks);
            const StageSpec nxt = next_stage_spec(w_idx, it_idx, chunks);
            if (inject_bad_order && chunks >= 4) {
                if (si.w == 0) si.chunk = 1 + 4 * it_idx;
                else if (si.w == 1) si.chunk = 0 + 4 * it_idx;
            }
            if (nxt.chunk >= 0) {
                int nc = nxt.chunk;
                if (inject_bad_order && chunks >= 4) {
                    const int nw = nxt.w;
                    const int nit = (nxt.chunk - nw) / 4;
                    if (nw == 0) nc = 1 + 4 * nit;
                    else if (nw == 1) nc = 0 + 4 * nit;
                }
                stage_chunk(nc, cur ^ 1);
            }

            if (si.is_first) {
                for (int tid = 0; tid < kThreads; ++tid)
                    for (int t = 0; t < 4; ++t) tmp_w[tid][t].fill(0.0f);
            }

            // Evaluate all 32 warps (8 KW x 4 TW)
            for (int warp = 0; warp < 32; ++warp) {
                const int kw = warp & 7;
                const int tw = warp >> 3;
                const bool odd_kw = (kw & 1) != 0;

                std::array<float, 32> sc0{}, sc1{}, sc2{}, sc3{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int tig = lane & 3;
                    const int t0 = tw * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const bool v0 = (m0 + g) < n_out;
                    const bool vt0 = t0 < T;
                    const bool vt1 = t1 < T;
                    const float dw0 = v0 ? smem_f16(sw_at(cur, g) + kw * kBlockWBytes) : 0.0f;
                    const float dx0 = vt0 ? smem_f16(sx_at(cur, t0) + kw * kBlockXBytes) : 0.0f;
                    const float dx1 = vt1 ? smem_f16(sx_at(cur, t1) + kw * kBlockXBytes) : 0.0f;
                    sc0[size_t(lane)] = dw0 * dx0;
                    sc1[size_t(lane)] = dw0 * dx1;
                    if constexpr (BM == 16) {
                        const bool v1 = (m0 + 8 + g) < n_out;
                        const float dw1 = v1 ? smem_f16(sw_at(cur, g + 8) + kw * kBlockWBytes) : 0.0f;
                        sc2[size_t(lane)] = dw1 * dx0;
                        sc3[size_t(lane)] = dw1 * dx1;
                    }
                }

                for (int half = 0; half < 2; ++half) {
                    std::array<uint32_t, 32> a0_raw{}, a1_raw{}, b0_raw{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int tig = lane & 3;
                        const int tg = tw * 8 + g;
                        const bool v0 = (m0 + g) < n_out;
                        const uint8_t* blk0 = sw_at(cur, g) + kw * kBlockWBytes;
                        a0_raw[size_t(lane)] = v0 ? (odd_kw ? ld32_odd(blk0, 2 + half * 16 + tig * 4)
                                                            : ld32_even(blk0, half * 4 + tig))
                                                  : 0u;
                        if constexpr (BM == 16) {
                            const bool v1 = (m0 + 8 + g) < n_out;
                            const uint8_t* blk1 = sw_at(cur, g + 8) + kw * kBlockWBytes;
                            a1_raw[size_t(lane)] = v1 ? (odd_kw ? ld32_odd(blk1, 2 + half * 16 + tig * 4)
                                                                : ld32_even(blk1, half * 4 + tig))
                                                      : 0u;
                        }
                        std::memcpy(&b0_raw[size_t(lane)],
                                    sx_at(cur, tg) + kw * kBlockXBytes + 4 + half * 16 + tig * 4, 4);
                    }

                    for (int sub = 0; sub < 2; ++sub) {
                        const int t_slot = half * 2 + sub;
                        std::array<uint32_t, 32> a0_m{}, a1_m{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int tig = lane & 3;
                            const bool keep = (sub == 0) ? (tig < 2) : (tig >= 2);
                            a0_m[size_t(lane)] = keep ? a0_raw[size_t(lane)] : 0u;
                            a1_m[size_t(lane)] = keep ? a1_raw[size_t(lane)] : 0u;
                        }
                        if constexpr (BM == 16) {
                            std::array<std::array<int32_t, 4>, 32> d_lane{};
                            sim_mma_m16n8k16_z(a0_m, a1_m, b0_raw, d_lane);
                            for (int lane = 0; lane < 32; ++lane) {
                                const int tid = warp * 32 + lane;
                                tmp_w[size_t(tid)][size_t(t_slot)][0] += sc0[size_t(lane)] * i2f_small_host(d_lane[size_t(lane)][0] + kI2fMagic);
                                tmp_w[size_t(tid)][size_t(t_slot)][1] += sc1[size_t(lane)] * i2f_small_host(d_lane[size_t(lane)][1] + kI2fMagic);
                                tmp_w[size_t(tid)][size_t(t_slot)][2] += sc2[size_t(lane)] * i2f_small_host(d_lane[size_t(lane)][2] + kI2fMagic);
                                tmp_w[size_t(tid)][size_t(t_slot)][3] += sc3[size_t(lane)] * i2f_small_host(d_lane[size_t(lane)][3] + kI2fMagic);
                            }
                        } else {
                            std::array<std::array<int32_t, 2>, 32> d_lane{};
                            sim_mma_m8n8k16_z(a0_m, b0_raw, d_lane);
                            for (int lane = 0; lane < 32; ++lane) {
                                const int tid = warp * 32 + lane;
                                tmp_w[size_t(tid)][size_t(t_slot)][0] += sc0[size_t(lane)] * i2f_small_host(d_lane[size_t(lane)][0] + kI2fMagic);
                                tmp_w[size_t(tid)][size_t(t_slot)][1] += sc1[size_t(lane)] * i2f_small_host(d_lane[size_t(lane)][1] + kI2fMagic);
                            }
                        }
                    }
                }
            }

            if (si.is_last) {
                for (int tid = 0; tid < kThreads; ++tid) {
                    for (int t = 0; t < 4; ++t) {
                        for (int r = 0; r < kNR; ++r) {
                            if (si.w == 0) sum_w[size_t(tid)][size_t(t)][size_t(r)] = tmp_w[size_t(tid)][size_t(t)][size_t(r)];
                            else sum_w[size_t(tid)][size_t(t)][size_t(r)] += tmp_w[size_t(tid)][size_t(t)][size_t(r)];
                        }
                    }
                }
            }

            if (nxt.chunk < 0) break;
            if (si.is_last) { ++w_idx; it_idx = 0; } else { ++it_idx; }
            cur ^= 1;
        }

        if (chunks < 4) {
            for (int tid = 0; tid < kThreads; ++tid)
                for (int t = 0; t < 4; ++t)
                    for (int r = 0; r < kNR; ++r)
                        sum_w[size_t(tid)][size_t(t)][size_t(r)] += 0.0f;
        }

        // Epilogue (1-pass for BM=8, 2-pass for BM=16)
        std::vector<float> red(size_t(8 * L::kRedSlices * kTileCols * BM), 0.0f);
        auto red_at = [&](int kw, int sl, int col, int r) -> float& {
            return red[(((size_t(kw) * L::kRedSlices + size_t(sl)) * kTileCols + size_t(col)) * BM) + size_t(r)];
        };

        if constexpr (L::kSinglePassEpilogue) {
            for (int tid = 0; tid < kThreads; ++tid) {
                const int warp = tid >> 5, lane = tid & 31;
                const int kw = warp & 7, tw = warp >> 3;
                const int g = lane >> 2, tig = lane & 3;
                const int t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
                for (int t = 0; t < 4; ++t) {
                    red_at(kw, t, t0, g) = sum_w[size_t(tid)][size_t(t)][0];
                    red_at(kw, t, t1, g) = sum_w[size_t(tid)][size_t(t)][1];
                }
            }
            for (int tid = 0; tid < kTileCols * BM; ++tid) {
                const int erow = tid & 7, ecol = tid >> 3, row = m0 + erow;
                if (ecol < T && row < n_out) {
                    float c[4];
                    for (int t = 0; t < 4; ++t) {
                        const float a04 = red_at(0, t, ecol, erow) + red_at(4, t, ecol, erow);
                        const float a26 = red_at(2, t, ecol, erow) + red_at(6, t, ecol, erow);
                        const float a15 = red_at(1, t, ecol, erow) + red_at(5, t, ecol, erow);
                        const float a37 = red_at(3, t, ecol, erow) + red_at(7, t, ecol, erow);
                        c[t] = (a04 + a26) + (a15 + a37);
                    }
                    y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
                }
            }
        } else {
            std::vector<float> c0_v(size_t(kTileCols * BM), 0.0f);
            std::vector<float> c1_v(size_t(kTileCols * BM), 0.0f);
            for (int pass = 0; pass < 2; ++pass) {
                for (int tid = 0; tid < kThreads; ++tid) {
                    const int warp = tid >> 5, lane = tid & 31;
                    const int kw = warp & 7, tw = warp >> 3;
                    const int g = lane >> 2, tig = lane & 3;
                    const int t0 = tw * 8 + 2 * tig, t1 = t0 + 1;
                    for (int sl = 0; sl < 2; ++sl) {
                        const int t = pass * 2 + sl;
                        red_at(kw, sl, t0, g) = sum_w[size_t(tid)][size_t(t)][0];
                        red_at(kw, sl, t1, g) = sum_w[size_t(tid)][size_t(t)][1];
                        red_at(kw, sl, t0, g + 8) = sum_w[size_t(tid)][size_t(t)][2];
                        red_at(kw, sl, t1, g + 8) = sum_w[size_t(tid)][size_t(t)][3];
                    }
                }
                for (int tid = 0; tid < kTileCols * BM; ++tid) {
                    const int erow = tid & 15, ecol = tid >> 4, row = m0 + erow;
                    if (ecol < T && row < n_out) {
                        const float a04 = red_at(0, 0, ecol, erow) + red_at(4, 0, ecol, erow);
                        const float a26 = red_at(2, 0, ecol, erow) + red_at(6, 0, ecol, erow);
                        const float a15 = red_at(1, 0, ecol, erow) + red_at(5, 0, ecol, erow);
                        const float a37 = red_at(3, 0, ecol, erow) + red_at(7, 0, ecol, erow);
                        const float ra = (a04 + a26) + (a15 + a37);

                        const float b04 = red_at(0, 1, ecol, erow) + red_at(4, 1, ecol, erow);
                        const float b26 = red_at(2, 1, ecol, erow) + red_at(6, 1, ecol, erow);
                        const float b15 = red_at(1, 1, ecol, erow) + red_at(5, 1, ecol, erow);
                        const float b37 = red_at(3, 1, ecol, erow) + red_at(7, 1, ecol, erow);
                        const float rb = (b04 + b26) + (b15 + b37);
                        if (pass == 0) {
                            c0_v[size_t(tid)] = ra;
                            c1_v[size_t(tid)] = rb;
                        } else {
                            y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c0_v[size_t(tid)] + ra) + (c1_v[size_t(tid)] + rb);
                        }
                    }
                }
            }
        }
    }
}

std::vector<uint8_t> make_q8_0_weights(int n_out, int n_in, Rng& rng, bool adversarial) {
    const int nb = n_in / 32;
    std::vector<uint8_t> buf(size_t(n_out) * size_t(nb) * kBlockWBytes, 0);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + (size_t(r) * nb + size_t(b)) * kBlockWBytes;
            const uint16_t d = (adversarial && r == 0) ? 0x8000u  // -0.0h row
                               : (adversarial && r == 1) ? 0x3c00u  // 1.0h extreme int8 row
                               : rng.next_f16_scale(adversarial);
            std::memcpy(p, &d, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t q = (adversarial && r == 1) ? int8_t(-128) : rng.next_i8();
                p[2 + i] = uint8_t(q);
            }
        }
    }
    return buf;
}

std::vector<uint8_t> make_q8_1_acts(int T, int n_in, Rng& rng, bool adversarial) {
    const int nb = n_in / 32;
    std::vector<uint8_t> buf(size_t(T) * size_t(nb) * kBlockXBytes, 0);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + (size_t(t) * nb + size_t(b)) * kBlockXBytes;
            const uint16_t d = (adversarial && t == 0) ? 0x3c00u : rng.next_f16_scale(adversarial);
            const uint16_t s = 0x0000u;
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &s, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t q = (adversarial && t == 0) ? int8_t(-128) : rng.next_i8();
                p[4 + i] = uint8_t(q);
            }
        }
    }
    return buf;
}

bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) return false;
    }
    return true;
}

void test_w32_ptx_0ulp_simulator() {
    Rng rng(0xB16322026ull);

    // 1. Single-matrix sweep across T = 17, 18, 24, 25, 31, 32, n_in = 256..2048 (including chunks < 4 signed-zero!)
    //    and both BM=8 (n_out <= 2048, tail row 19) and BM=16 (tail row 27).
    struct Case { int n_in; int n_out; int T; bool bm8; bool adv; };
    const Case cases[] = {
        {256,  19, 17, true,  true},   // chunks=1 (<4 signed-zero), tail row, T=17, BM=8
        {512,  27, 18, false, true},   // chunks=2 (<4 signed-zero), tail row, T=18, BM=16
        {768,  24, 24, true,  true},   // chunks=3 (<4 signed-zero), T=24, BM=8
        {1024, 33, 25, false, true},   // chunks=4, tail row, T=25, BM=16
        {2048, 35, 31, true,  false},  // chunks=8, tail row, T=31, BM=8
        {2048, 37, 32, false, true},   // chunks=8, tail row, T=32, BM=16 + adversarial -128*-128 & -0.0h
        {4096, 17, 32, false, false},  // chunks=16, tail row, T=32, BM=16
    };
    for (const auto& c : cases) {
        const auto w = make_q8_0_weights(c.n_out, c.n_in, rng, c.adv);
        const auto x = make_q8_1_acts(c.T, c.n_in, rng, c.adv);
        const auto ref = ref_native_q8_0_mmvq(w, x, c.n_in, c.n_out, c.T);
        std::vector<float> got(ref.size(), -999.0f);
        if (c.bm8) {
            const auto mg = compute_multi_grid(8, c.n_out, 0, 0);
            sim_q8_w32_kernel<8>(w.data(), got.data(), c.n_out, mg.b0, nullptr, nullptr, 0, mg.b1,
                                 nullptr, nullptr, 0, x.data(), c.n_in, c.T);
        } else {
            const auto mg = compute_multi_grid(16, c.n_out, 0, 0);
            sim_q8_w32_kernel<16>(w.data(), got.data(), c.n_out, mg.b0, nullptr, nullptr, 0, mg.b1,
                                  nullptr, nullptr, 0, x.data(), c.n_in, c.T);
        }
        expect(vec_bit_equal(ref, got), "q8_0_tc_exact_w32 single-matrix 0-ULP bit-exact (incl. -0.0 & tail rows)");
    }

    // 2. Multi-matrix (2-matrix sh_gate+sh_up / GDN wqkv+wg, 3-matrix QSA wq+wk+wv) for BOTH BM=8 and BM=16!
    for (bool bm8 : {true, false}) {
        const int n_in = 1024;
        const int T = 32;
        const int n0 = 21, n1 = 13, n2 = 19;  // non-multiples of 8 and 16 to stress CTA routing boundaries!
        const auto w0 = make_q8_0_weights(n0, n_in, rng, true);
        const auto w1 = make_q8_0_weights(n1, n_in, rng, false);
        const auto w2 = make_q8_0_weights(n2, n_in, rng, true);
        const auto x = make_q8_1_acts(T, n_in, rng, true);

        const auto ref0 = ref_native_q8_0_mmvq(w0, x, n_in, n0, T);
        const auto ref1 = ref_native_q8_0_mmvq(w1, x, n_in, n1, T);
        const auto ref2 = ref_native_q8_0_mmvq(w2, x, n_in, n2, T);

        std::vector<float> g0(ref0.size(), 0.0f), g1(ref1.size(), 0.0f), g2(ref2.size(), 0.0f);
        if (bm8) {
            const auto mg = compute_multi_grid(8, n0, n1, n2);
            sim_q8_w32_kernel<8>(w0.data(), g0.data(), n0, mg.b0,
                                 w1.data(), g1.data(), n1, mg.b1,
                                 w2.data(), g2.data(), n2, x.data(), n_in, T);
        } else {
            const auto mg = compute_multi_grid(16, n0, n1, n2);
            sim_q8_w32_kernel<16>(w0.data(), g0.data(), n0, mg.b0,
                                  w1.data(), g1.data(), n1, mg.b1,
                                  w2.data(), g2.data(), n2, x.data(), n_in, T);
        }
        expect(vec_bit_equal(ref0, g0) && vec_bit_equal(ref1, g1) && vec_bit_equal(ref2, g2),
               "q8_0_tc_exact_w32 3-matrix fused 0-ULP bit-exact (BM=8 & BM=16)");
    }

    // 3. Negative control: inject reduction-order swap (w=0 <-> w=1) and prove bit-comparator catches non-0-ULP!
    {
        const int n_in = 1024, n_out = 16, T = 32;
        const auto w = make_q8_0_weights(n_out, n_in, rng, false);
        const auto x = make_q8_1_acts(T, n_in, rng, false);
        const auto ref = ref_native_q8_0_mmvq(w, x, n_in, n_out, T);
        std::vector<float> bad(ref.size(), 0.0f);
        const auto mg = compute_multi_grid(16, n_out, 0, 0);
        sim_q8_w32_kernel<16>(w.data(), bad.data(), n_out, mg.b0, nullptr, nullptr, 0, mg.b1,
                              nullptr, nullptr, 0, x.data(), n_in, T, /*inject_bad_order=*/true);
        expect(!vec_bit_equal(ref, bad), "negative control: swapped warp-slice order detected as non-0-ULP");
    }
}

}  // namespace

int main() {
    {
        using strata::program::serve_execution;
        using strata::execution::Kernel;
        strata::execution::BuiltExecutionPlan plan{};
        plan.verification = {Kernel::slot_rows, 16};
        plan.backend = strata::execution::Backend::cuda;
        using strata::program::serve_window_rows;
        using strata::program::serve_kv;
        using strata::execution::Backend;
        strata::core::QsaState state{};
        const auto fp16 = serve_kv(Backend::cuda, &state, false);
        const auto metal = serve_kv(Backend::metal, nullptr, false);
        expect(metal == "int8" && !serve_execution(plan, 1, 1, 8, false, "fp16", metal), "reject Metal fallback");
        expect(!serve_execution(plan, 1, 1, 8, false, "q4_0", fp16), "Q4 is not FP16");
        expect(!serve_execution(plan, 1, 1, 8, false, "k8v4", fp16), "hybrid is not FP16");
        // A matching allocation cannot make an FP16 plan valid for a packed cache.
        // Resolve the selected format just as generate.cpp does before allocation.
        const auto check_packed = [&](std::string_view requested, bool fp8) {
            const auto actual = serve_kv(Backend::cuda, &state, fp8);
            expect(actual == requested, "packed allocation agrees with the request");
            expect(!serve_execution(plan, 1, 1, 8, false, requested, actual),
                   "packed allocation rejects a stale FP16 plan");
            const auto format = strata::memory::kv_format(requested);
            expect(bool(format), "known packed KV format");
            if (!format) return;
            const strata::memory::Placement facts{false, false, true, false, false, 64, 1, 64, *format};
            const auto policy = strata::program::RuntimeConfig(nullptr).resolve(16, facts, {16}, 64);
            expect(bool(policy), "packed KV policy resolves");
            if (!policy) return;
            auto packed = plan;
            packed.runtime_policy = *policy;
            expect(bool(serve_execution(packed, 1, 1, 8, false, requested, actual)),
                   "allocated packed format matches its prepared plan");
        };
        state.kv_q4 = true;
        check_packed("q4_0", false);
        state.kv_q4 = false;
        state.kv_hybrid = true;
        check_packed("k8v4", false);
        state.kv_hybrid = false;
        state.kv_int8 = true;
        check_packed("fp8", true);
        expect(serve_kv(Backend::hip, &state, false) == "int8", "INT8 storage");
        expect(serve_kv(Backend::cuda, &state, true) == "fp8", "FP8 reuses the INT8 layout");
        expect(!serve_execution(plan, 1, 1, 8, false, "fp16", {}), "missing allocation");
        const int cap = serve_window_rows(Backend::cuda, 16, 16, true, 8);
        expect(serve_window_rows(Backend::metal, 8, 16, true, 16) == 8, "Metal kernel ceiling");
        expect(serve_window_rows(Backend::hip, 16, 32, true, 32) == 32, "HIP planner replaces stock cap");
        expect(serve_window_rows(Backend::cuda, 16, 16, false, 8) == 16, "disabled planner preserves stock width");
        const auto waves = serve_execution(plan, 64, 64, cap, true, "fp16", "fp16");
        expect(waves && waves.decode_rows == 8 && waves.split(), "64 live slots in 8-row groups");
        expect(!serve_execution(plan, 64, 64, 8, false, "fp16", "fp16"), "no eligible split route");
        expect(!serve_execution(plan, 4, 3, 16, true, "fp16", "fp16"), "memory fit lost a session");
        expect(!serve_execution(plan, 4, 1, 16, false, "fp16", "fp16"), "batch fell back to serial");
        expect(!serve_execution(plan, 65, 65, 8, true, "fp16", "fp16"), "compiled slot limit");
        expect(serve_execution(plan, 32, 32, 32, true, "fp16", "fp16").decode_rows == 16, "verifier cap");
        // Four conversations stay resident. Two can advance at a time, and
        // their drafts may still use the rest of the verifier.
        plan.verification = {Kernel::slot_rows, 8};
        expect(!serve_execution(plan, 8, 8, 2, true, "fp16", "fp16", 4),
               "reject a fixed pipeline group wider than the fitted decode budget");
        expect(bool(serve_execution(plan, 8, 8, 2, true, "fp16", "fp16", 2)),
               "four independently runnable two-writer pipeline groups fit");
        const auto split = serve_execution(plan, 4, 4, 2, true, "fp16", "fp16");
        expect(split && split.sequences == 4 && split.decode_rows == 2, "fit two of four writers");
        bool live[] = {true, true, true, true};
        for (int rows : {1, 3}) {
            const int need[] = {rows, rows, rows, rows};
            const auto next = [&](size_t cursor) {
                return plan_epoch_window(live, need, 4, plan.verification.rows, cursor, plan.execution.decode_rows);
            };
            const auto first = next(0);
            expect(first.count == 2 && first.slots[0] == 0 && first.slots[1] == 1 &&
                   first.total_rows == 2 * rows && !first.full_fit && !first.epoch_done, "respect both budgets");
            const auto second = next(first.next_cursor);
            expect(second.count == 2 && second.slots[0] == 2 && second.slots[1] == 3 &&
                   second.total_rows == 2 * rows && second.epoch_done, "finish all four once");
            live[2] = false;
            const auto after_cancel = next(first.next_cursor);
            expect(after_cancel.count == 1 && after_cancel.slots[0] == 3 && after_cancel.epoch_done,
                   "skip a cancellation at the cursor");
            live[2] = true;
        }
        plan.verification = {Kernel::gen, 8};
        expect(!serve_execution(plan, 2, 2, 8, false, "fp16", "fp16"), "no private rows");
        expect(bool(serve_execution(plan, 1, 1, 8, false, "fp16", "fp16")), "solo");
        plan.runtime_policy.memory.kv = strata::memory::KvFormat::Bf16;
        expect(!serve_execution(plan, 1, 1, 8, false, "fp16", "fp16"), "prepared and allocated KV disagree");

        // Q4-2: batch_df2 participates explicitly in split-window eligibility, and Checkpoint III
        // forbids EngineBuilder batch_df2 OOM shrink below the approved decode row floor.
        using strata::program::serve_can_split_windows;
        using strata::program::serve_df2_shrink_allowed;
        using strata::program::serve_batch_groups_allowed;
        expect(serve_can_split_windows(false, true, 1, false, false),
               "Q4-2: batch_df2 enables split-window eligibility independently of batch_mtp");
        expect(!serve_can_split_windows(false, false, 1, false, false),
               "Q4-2: no split route stays non-splitting");
        expect(serve_can_split_windows(false, false, 2, false, false),
               "Q4-2: multi-group pipeline enables split-window eligibility");
        expect(serve_can_split_windows(false, false, 1, true, false),
               "Q4-2: epoch planner enables split-window eligibility");
        expect(serve_can_split_windows(false, false, 1, false, true),
               "Q4-2: KQP/halo wave batching enables split-window eligibility");

        // Under EngineBuilder, shrinking batch_df2_win_cap may trim opportunistic draft rows above
        // the approved decode budget, but MUST reject shrinking below planned or min decode rows.
        expect(serve_df2_shrink_allowed(true, 15, 1, 8),
               "Q4-2: EngineBuilder allows trimming speculative draft rows above approved decode_rows");
        expect(serve_df2_shrink_allowed(true, 8, 1, 8),
               "Q4-2: EngineBuilder allows shrinking down to exact approved decode_rows");
        expect(!serve_df2_shrink_allowed(true, 7, 1, 8),
               "Q4-2: EngineBuilder rejects shrinking below approved decode_rows (Checkpoint III)");
        expect(!serve_df2_shrink_allowed(true, 3, 4, 2),
               "Q4-2: EngineBuilder rejects shrinking below mandatory min_decode_rows group width");
        expect(!serve_df2_shrink_allowed(true, 0, 1, 1),
               "Q4-2: EngineBuilder rejects shrinking to zero rows");
        expect(serve_df2_shrink_allowed(false, 3, 4, 8),
               "Q4-2: legacy path without EngineBuilder keeps OOM shrink allowed for >= 1 row");
        expect(!serve_df2_shrink_allowed(false, 0, 1, 1),
               "Q4-2: legacy path still rejects zero-row shrink");

        // Q4-3: under EngineBuilder, explicit non-divisible or single-stage --batch-groups > 1
        // must fail closed rather than silently collapsing to 1 group.
        expect(serve_batch_groups_allowed(true, true, 2, 8, true),
               "Q4-3: EngineBuilder accepts explicit divisible multi-stage --batch-groups");
        expect(serve_batch_groups_allowed(true, true, 1, 7, false),
               "Q4-3: EngineBuilder accepts explicit --batch-groups 1 on single stage");
        expect(!serve_batch_groups_allowed(true, true, 3, 7, true),
               "Q4-3: EngineBuilder rejects explicit non-divisible --batch-groups");
        expect(!serve_batch_groups_allowed(true, true, 2, 8, false),
               "Q4-3: EngineBuilder rejects explicit --batch-groups > 1 without layer split");
        expect(!serve_batch_groups_allowed(true, true, 0, 8, true),
               "Q4-3: EngineBuilder rejects explicit non-positive --batch-groups");
        expect(serve_batch_groups_allowed(true, false, 3, 7, false),
               "Q4-3: EngineBuilder keeps --batch-groups auto / unset eligible for auto resolution");
        expect(serve_batch_groups_allowed(false, true, 3, 7, false),
               "Q4-3: legacy path without EngineBuilder preserves warning + collapse to 1");
    }
    test_env_and_caps();
    test_epoch_window_planner();
    test_w32_contract_and_smem();
    test_w32_ptx_0ulp_simulator();
    std::printf("b16_t32_planner_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
