// tests/core/layer_ar_and_batch_u70_test.cpp - pure C++ unit & protocol simulation tests for
// STRATA_VERIFY_LAYER_AR=1 (per-layer zero-doorbell AR + per-layer PDL + PLE Bug-2A guard) and
// STRATA_BATCH_U70=1 (batch-mode U70 on-device PCIe lookup+fill + dense ring composition).
// Header-only, no GPU required.

#include "strata/core/device_hits_plan.hpp"
#include "strata/core/layer_ar_plan.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <thread>
#include <vector>

using namespace strata::core;

namespace {

int g_checks = 0;
#define CHECK(cond)                                                                                          \
    do {                                                                                                     \
        ++g_checks;                                                                                          \
        if (!(cond)) {                                                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                             \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (0)

// Deterministic float32 expert output tag so any missing/duplicated/stale-row/wrong-layer bug is caught at 0-ULP.
float synthetic_expert_out(int64_t layer, int32_t expert, int tok, int r) {
    const uint32_t h = (uint32_t) (layer * 1000003ll + expert * 9176 + tok * 131 + r * 17 + 1);
    return (float) (h & 0xffffu) * 0.0009765625f + 0.125f;
}

int test_env_parsers() {
    CHECK(!verify_layer_ar_env_on(nullptr));
    CHECK(!verify_layer_ar_env_on(""));
    CHECK(!verify_layer_ar_env_on("0"));
    CHECK(verify_layer_ar_env_on("1"));
    CHECK(verify_layer_ar_env_on("2"));

    CHECK(verify_layer_ar_pdl_env_on(nullptr));
    CHECK(verify_layer_ar_pdl_env_on(""));
    CHECK(verify_layer_ar_pdl_env_on("1"));
    CHECK(!verify_layer_ar_pdl_env_on("0"));

    CHECK(!batch_u70_env_on(nullptr));
    CHECK(!batch_u70_env_on(""));
    CHECK(!batch_u70_env_on("0"));
    CHECK(batch_u70_env_on("1"));

    // Full truth table for (STRATA_DEVICE_PCIE_FILL, STRATA_BATCH_U70)
    struct Case {
        const char* pf;
        const char* bu;
        bool exp_solo;
        bool exp_batch;
    };
    const Case cases[] = {
        {nullptr, nullptr, false, false},
        {"", "", false, false},
        {"0", nullptr, false, false},
        {"0", "0", false, false},
        {"0", "1", false, false},   // explicit STRATA_DEVICE_PCIE_FILL=0 disables both
        {"1", nullptr, true, false},
        {"1", "", true, false},
        {"1", "0", true, false},
        {"1", "1", true, true},
        {nullptr, "1", false, true},
        {"", "1", false, true},
    };
    for (const auto& c : cases) {
        bool solo = true, batch = true;
        resolve_pcie_fill_modes(c.pf, c.bu, solo, batch);
        CHECK(solo == c.exp_solo);
        CHECK(batch == c.exp_batch);
    }
    return 0;
}

int test_layer_ar_eligibility() {
    // Baseline all-valid call
    CHECK(layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, true, 0, 40, 256));
    CHECK(layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, true, 0, 48, 512));
    CHECK(layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, true, 0, 64, 256));
    CHECK(layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, true, 20, 40, 256));

    // Exhaustive single-guard negative controls
    CHECK(!layer_ar_eligible(false, false, false, false, false, false, false, false, false, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, true, false, false, false, false, false, false, false, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, true, false, false, false, false, false, false, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, true, false, false, false, false, false, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, true, false, false, false, false, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, true, false, false, false, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, true, false, false, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, true, false, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, false, true, true, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, false, false, false, true, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, false, true, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, false, 0, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, true, -1, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, true, 40, 40, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, true, 0, 65, 256));
    CHECK(!layer_ar_eligible(true, false, false, false, false, false, false, false, false, true, true, true, 0, 40, 0));
    return 0;
}

int test_schedules_and_rings() {
    // 3A: Qwen4-35B-A3B 10,088/10,240 (layers 0..38 resident, layer 39 partial)
    {
        const int64_t L = 40, NE = 256;
        std::vector<int32_t> h_res((size_t) (L * NE), 0);
        for (int64_t i = 0; i < L * NE; ++i) h_res[(size_t) i] = (int32_t) i;
        for (int64_t e = 104; e < NE; ++e) h_res[(size_t) (39 * NE + e)] = -1;

        const LayerArSchedule s = build_layer_ar_schedule(true, h_res.data(), 0, L, NE);
        CHECK(s.active);
        CHECK(s.resident_count == 39);
        CHECK(s.n_partial == 1);
        CHECK(s.mask == ((1ull << 39) - 1ull));
        for (int64_t l = 0; l < 39; ++l) {
            CHECK(s.layer_is_ar(l));
            CHECK(s.partial_ordinal(l) == -1);
            CHECK(s.ring_for(l, 0, 1) == 0u);
        }
        CHECK(!s.layer_is_ar(39));
        CHECK(s.partial_ordinal(39) == 0);
        CHECK(s.ring_for(39, 0, 1) == 1u);
        CHECK(s.step_count(1) == 1);
        CHECK(s.layer_for_step(0, 1) == 39);
        CHECK(s.layer_for_step(1, 1) == -1);
        CHECK(layer_ar_pre_gather_ple(s, /*ar_on=*/false, /*do_ple=*/true));
        CHECK(!layer_ar_pre_gather_ple(s, /*ar_on=*/true, /*do_ple=*/true));
        CHECK(!layer_ar_pre_gather_ple(s, /*ar_on=*/false, /*do_ple=*/false));
    }

    // 3B: Spread evictions across ALL 40 layers -> 0 resident -> inactive (100% stock identity)
    {
        const int64_t L = 40, NE = 256;
        std::vector<int32_t> h_res((size_t) (L * NE), 1);
        for (int64_t l = 0; l < L; ++l) h_res[(size_t) (l * NE + 255)] = -1;

        const LayerArSchedule s = build_layer_ar_schedule(true, h_res.data(), 0, L, NE);
        CHECK(!s.active);
        CHECK(s.mask == 0ull);
        CHECK(s.resident_count == 0);
        CHECK(s.n_partial == 0);
        CHECK(s.step_count(1) == 40);
        for (int64_t l = 0; l < L; ++l) {
            CHECK(!s.layer_is_ar(l));
            CHECK(s.ring_for(l, 0, 1) == (uint32_t) (l + 1));
            CHECK(s.layer_for_step(l, 1) == l);
        }
        CHECK(!layer_ar_pre_gather_ple(s, false, true));
    }

    // 3C: STRATA_VERIFY_ALL_RESIDENT=0 + 40/40 resident -> n_partial == 0, step_count == 0, PLE pre-gathered
    {
        const int64_t L = 40, NE = 256;
        std::vector<int32_t> h_res((size_t) (L * NE), 0);
        const LayerArSchedule s = build_layer_ar_schedule(true, h_res.data(), 0, L, NE);
        CHECK(s.active);
        CHECK(s.resident_count == 40);
        CHECK(s.n_partial == 0);
        CHECK(s.mask == ((1ull << 40) - 1ull));
        CHECK(s.step_count(1) == 0);
        CHECK(s.step_count(2) == 0);
        CHECK(layer_ar_pre_gather_ple(s, false, true));
    }

    // 3D: Layer 0 partial, layers 1..39 resident -> PLE pre-gather NOT needed (layer 0 is k=0 ring=1)
    {
        const int64_t L = 40, NE = 256;
        std::vector<int32_t> h_res((size_t) (L * NE), 0);
        h_res[7] = -1;
        const LayerArSchedule s = build_layer_ar_schedule(true, h_res.data(), 0, L, NE);
        CHECK(s.active);
        CHECK(!s.layer_is_ar(0));
        CHECK(s.layer_is_ar(1));
        CHECK(s.partial_ordinal(0) == 0);
        CHECK(s.ring_for(0, 0, 1) == 1u);
        CHECK(s.step_count(1) == 1);
        CHECK(s.layer_for_step(0, 1) == 0);
        CHECK(!layer_ar_pre_gather_ple(s, false, true));
    }

    // 3E: Flash-Next 48-layer alternating + G=2 split window
    {
        const int64_t L = 48, NE = 512;
        std::vector<int32_t> h_res((size_t) (L * NE), 0);
        for (int64_t l = 1; l < L; l += 2) h_res[(size_t) (l * NE)] = -1;
        const LayerArSchedule s = build_layer_ar_schedule(true, h_res.data(), 0, L, NE);
        CHECK(s.active);
        CHECK(s.resident_count == 24);
        CHECK(s.n_partial == 24);
        CHECK(s.step_count(2) == 48);
        for (int64_t k = 0; k < 48; ++k) {
            const int64_t l = s.layer_for_step(k, 2);
            const int grp = (int) (k % 2);
            CHECK(l == (k / 2) * 2 + 1);
            CHECK(s.ring_for(l, grp, 2) == (uint32_t) (k + 1));
        }
    }

    // 3F: 64-layer boundary (tests 1ull << 63 under UBSan!) + non-zero lb stage [20, 40)
    {
        const int64_t L = 64, NE = 8;
        std::vector<int32_t> h_res((size_t) (L * NE), -1);
        for (int64_t e = 0; e < NE; ++e) h_res[(size_t) (63 * NE + e)] = (int32_t) e;
        const LayerArSchedule s = build_layer_ar_schedule(true, h_res.data(), 0, L, NE);
        CHECK(s.active);
        CHECK(s.mask == (1ull << 63));
        CHECK(s.layer_is_ar(63));
        CHECK(!s.layer_is_ar(62));
        CHECK(s.n_partial == 63);
        CHECK(s.ring_for(62, 0, 1) == 63u);

        std::vector<int32_t> h_res2((size_t) (40 * NE), -1);
        for (int64_t e = 0; e < NE; ++e) {
            h_res2[(size_t) (20 * NE + e)] = 0;
            h_res2[(size_t) (39 * NE + e)] = 0;
        }
        const LayerArSchedule s2 = build_layer_ar_schedule(true, h_res2.data(), 20, 40, NE);
        CHECK(s2.active);
        CHECK(!s2.layer_is_ar(19));
        CHECK(s2.layer_is_ar(20));
        CHECK(!s2.layer_is_ar(21));
        CHECK(s2.layer_is_ar(39));
        CHECK(!s2.layer_is_ar(40));
        CHECK(s2.n_partial == 18);
        CHECK(s2.layer_for_step(0, 1) == 21);
        CHECK(s2.layer_for_step(17, 1) == 38);
        CHECK(s2.ring_for(21, 0, 1) == 1u);
        CHECK(s2.ring_for(38, 0, 1) == 18u);
    }
    return 0;
}

int test_bkey_staleness_and_pdl() {
    LayerArSchedule inactive{};
    std::vector<int> k_base = {0, 0, 1, 2, 0};
    std::vector<int> k0 = k_base;
    append_layer_ar_bkey(k0, inactive);
    CHECK(k0 == k_base);   // default-off: byte-identical key

    LayerArSchedule m1{};
    m1.active = true;
    m1.lb = 0;
    m1.le = 64;
    m1.mask = (1ull << 39) | 1ull;
    LayerArSchedule m2 = m1;
    m2.mask = (1ull << 63) | 1ull;   // differs ONLY in upper 32 bits

    std::vector<int> k1 = k_base, k2 = k_base;
    append_layer_ar_bkey(k1, m1);
    append_layer_ar_bkey(k2, m2);
    CHECK(k1.size() == k_base.size() + 3);   // sentinel (-1) + lo + hi
    CHECK(k1[k_base.size()] == -1);
    CHECK(k1 != k_base);
    CHECK(k1 != k2);

    // Explicit regression for review c5a946d7 #1: active S=1, rows=[0], ar_off=0, mask=0x1
    // MUST NOT collide with inactive S=3, rows=[0, 0, 1], ar_off=0 (nor with any cross-S key,
    // including masks whose lo/hi halves equal -1 = 0xffffffff).
    {
        auto make_key = [](int hbase, const std::vector<int>& rows, int ar_off, const LayerArSchedule& s) {
            std::vector<int> k;
            k.push_back(hbase);
            for (int r : rows) k.push_back(r);
            k.push_back(ar_off);
            append_layer_ar_bkey(k, s);
            return k;
        };
        LayerArSchedule m_one{};
        m_one.active = true;
        m_one.mask = 0x1ull;
        const auto k_act_s1 = make_key(0, {0}, 0, m_one);
        const auto k_inact_s3 = make_key(0, {0, 0, 1}, 0, inactive);
        CHECK(k_act_s1 != k_inact_s3);

        // Exhaustive injectivity across inactive + active with lo==-1 and hi==-1 across S=1..4
        LayerArSchedule m_lo_neg1{};
        m_lo_neg1.active = true;
        m_lo_neg1.mask = 0x00000001ffffffffull;   // lo = -1, hi = 1
        LayerArSchedule m_all_neg1{};
        m_all_neg1.active = true;
        m_all_neg1.mask = 0xffffffffffffffffull;   // lo = -1, hi = -1
        const LayerArSchedule scheds[] = {inactive, m_one, m_lo_neg1, m_all_neg1};
        const std::vector<std::vector<int>> row_sets = {{0}, {0, 0}, {0, 0, 1}, {0, 0, 0, 1}};
        std::vector<std::vector<int>> all_keys;
        for (const auto& sc : scheds) {
            for (const auto& rs : row_sets) {
                for (int ar_off = 0; ar_off <= 1; ++ar_off) {
                    all_keys.push_back(make_key(0, rs, ar_off, sc));
                }
            }
        }
        for (size_t i = 0; i < all_keys.size(); ++i) {
            for (size_t j = i + 1; j < all_keys.size(); ++j) {
                CHECK(all_keys[i] != all_keys[j]);
            }
        }
    }

    // Solo graph staleness
    CHECK(!layer_ar_solo_graphs_stale(false, false, 0ull, m1));
    CHECK(layer_ar_solo_graphs_stale(true, false, 0ull, m1));
    CHECK(layer_ar_solo_graphs_stale(true, true, m1.mask, inactive));
    CHECK(!layer_ar_solo_graphs_stale(true, true, m1.mask, m1));
    CHECK(layer_ar_solo_graphs_stale(true, true, m1.mask, m2));

    // Per-layer PDL rules
    CHECK(layer_ar_pdl_for_layer(false, true, true, 1, m1, 0));     // resident layer 0 -> PDL ON
    CHECK(layer_ar_pdl_for_layer(false, true, true, 1, m1, 39));    // resident layer 39 -> PDL ON
    CHECK(!layer_ar_pdl_for_layer(false, true, true, 1, m1, 1));    // partial layer 1 -> PDL OFF
    CHECK(!layer_ar_pdl_for_layer(false, false, true, 1, m1, 0));   // STRATA_VERIFY_LAYER_AR_PDL=0 ablation -> OFF
    CHECK(!layer_ar_pdl_for_layer(false, true, false, 1, m1, 0));   // !pdl_supported -> OFF
    CHECK(!layer_ar_pdl_for_layer(false, true, true, 2, m1, 0));    // G=2 -> OFF
    CHECK(layer_ar_pdl_for_layer(true, false, false, 2, inactive, 5));   // window_pdl_on preserved
    return 0;
}

int test_batch_u70_eligibility() {
    // 19-arg backward compatibility: batch_rec=true rejected, batch_rec=false allowed
    CHECK(device_pcie_fill_eligible(true, false, false, false, false, false, false, true, 2,
                                    false, false, false, false, true, true, true, true, true, 0));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2,
                                     false, false, false, false, true, true, true, true, true, 0));

    // 21-arg solo/batch matrix
    CHECK(device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2,
                                    false, false, false, false, true, true, true, true, true, 0,
                                    /*batch_u70_on=*/true, /*solo_env_on=*/false));
    CHECK(!device_pcie_fill_eligible(true, false, false, false, false, false, false, true, 2,
                                     false, false, false, false, true, true, true, true, true, 0,
                                     /*batch_u70_on=*/true, /*solo_env_on=*/false));
    CHECK(device_pcie_fill_eligible(true, false, false, false, false, false, false, true, 2,
                                    false, false, false, false, true, true, true, true, true, 0,
                                    /*batch_u70_on=*/true, /*solo_env_on=*/true));

    // Every single guard must reject batch_rec=true when violated
    CHECK(!device_pcie_fill_eligible(false, false, false, true, false, false, false, true, 2, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, true, false, true, false, false, false, true, 2, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, true, true, false, false, false, true, 2, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, true, false, false, true, 2, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, true, false, true, 2, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, true, true, 2, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, false, 2, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 0, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 1, false, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, true, false, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, true, false, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, false, true, false, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, false, false, true, true, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, false, false, false, false, true, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, false, false, false, true, false, true, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, false, false, false, true, true, false, true, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, false, false, false, true, true, true, false, true, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, false, false, false, true, true, true, true, false, 0, true, false));
    CHECK(!device_pcie_fill_eligible(true, false, false, true, false, false, false, true, 2, false, false, false, false, true, true, true, true, true, 7, true, false));
    return 0;
}

// End-to-end GPU+Host protocol simulator verifying:
//   - 0-ULP bit-exact parts_out parity across Stock AR=0, LAYER_AR=1, BATCH_U70=1, and LAYER_AR+BATCH_U70
//   - ZERO Bug 2A PLE race & ZERO Bug 2B m_ids_/m_x_ overwrite race
//   - Negative controls: missing host_zeroes_hits corrupts output; missing PLE pre-gather corrupts PLE;
//     non-dense ring breaks LAYER_AR + BATCH_U70 composition.
struct SimResult {
    std::vector<float> parts_all;      // [L * T * K]
    bool ple_valid = true;
    bool race_detected = false;
    int host_pool_calls = 0;
    int u70_fast_skips = 0;
    int resident_zero_doorbell_layers = 0;
};

SimResult simulate_window(int64_t L, int64_t NE, int T, int K, int max_m,
                          const std::vector<int32_t>& h_res,
                          const std::vector<unsigned long long>& host_alias,
                          const std::vector<int32_t>& routed_ids,   // [L * T * K]
                          bool use_layer_ar, bool use_batch_u70, bool is_batch,
                          bool inject_bug_no_host_zeroes = false,
                          bool inject_bug_no_ple_pregather = false,
                          bool inject_bug_nondense_ring = false) {
    SimResult res;
    const int n_ent = T * K;
    const long long capx = n_ent;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const long long dst2_off = ((ptr_off + 4 * capx + (capx + 1)) + 1) & ~1ll;
    const long long plan_i32 = dst2_off + 2 * capx + 16;

    const LayerArSchedule sched = build_layer_ar_schedule(use_layer_ar, h_res.data(), 0, L, NE);
    res.parts_all.assign((size_t) (L * n_ent), 0.0f);

    // Mapped state shared between simulated GPU and host
    uint32_t h_seq = 0;
    uint32_t h_flag = 0;
    std::vector<uint32_t> h_dev_skip((size_t) L, 0u);
    std::vector<int32_t> m_ids((size_t) n_ent, -1);
    std::vector<float> h_ymiss((size_t) n_ent, 777.0f);   // deliberately poisoned with non-zero sentinel!
    std::vector<uint64_t> m_plan_buf((size_t) ((plan_i32 + 1) / 2), 0ull);
    std::vector<uint64_t> dev_plan_buf((size_t) ((plan_i32 + 1) / 2), 0ull);
    int32_t* const m_plan = reinterpret_cast<int32_t*>(m_plan_buf.data());
    int32_t* const dev_plan = reinterpret_cast<int32_t*>(dev_plan_buf.data());

    // Track PLE readiness (Bug 2A model)
    bool ple_ready = is_batch;   // stage_batch always pre-gathers when !ar_on
    const bool need_pre_ple = !is_batch && (use_batch_u70 || layer_ar_pre_gather_ple(sched, false, true));
    if (need_pre_ple && !inject_bug_no_ple_pregather) ple_ready = true;

    // Host service cursor (models run_slot_rows / batch_serve / run)
    const int64_t host_steps = sched.active ? sched.step_count(1) : L;
    int64_t host_k = 0;
    bool m_ids_unconsumed_by_host = false;

    auto host_poll_step = [&](int64_t want_k) -> bool {
        if (want_k >= host_steps) return true;
        const uint32_t want = (uint32_t) (want_k + 1);
        if (h_seq < want) return false;
        const int64_t hl = sched.active ? sched.layer_for_step(want_k, 1) : want_k;
        if (use_batch_u70 && h_dev_skip[(size_t) want_k] != 0u) {
            ++res.u70_fast_skips;
            return true;
        }
        // Host serves fallback / normal layer hl reading m_ids!
        m_ids_unconsumed_by_host = false;
        ++res.host_pool_calls;
        const int32_t* res_l = h_res.data() + hl * NE;
        const unsigned long long* alias_l = host_alias.data() + hl * NE;

        // Poison h_ymiss with sentinel values first (models prior-layer residual garbage in mapped buffer!)
        std::fill(h_ymiss.begin(), h_ymiss.end(), 999.5f);

        // Host expert_pool_dispatch_multi: hits -> ptr, up to max_m pinned misses -> ptr2, rest -> CPU in h_ymiss
        int32_t* counts = m_plan;
        int32_t* start = m_plan + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        auto* ptr = reinterpret_cast<unsigned long long*>(m_plan + ptr_off);
        auto* ptr2 = ptr + capx;
        int32_t* start2 = m_plan + ptr_off + 4 * capx;
        int groups = 0, entries = 0, fetches = 0;

        for (int i = 0; i < n_ent; ++i) {
            const int32_t e = m_ids[(size_t) i];
            if (res_l[e] < 0) continue;
            bool seen = false;
            for (int j = 0; j < i; ++j) if (m_ids[(size_t) j] == e) { seen = true; break; }
            if (seen) continue;
            ptr[groups] = (unsigned long long) (hl * NE + e) + 1ull;   // encodes (hl, e)
            start[groups] = entries;
            for (int m = i; m < n_ent; ++m) {
                if (m_ids[(size_t) m] == e) {
                    dst[entries] = m;
                    tok[entries] = m / K;
                    if (!inject_bug_no_host_zeroes && use_batch_u70) h_ymiss[(size_t) m] = 0.0f;
                    ++entries;
                }
            }
            ++groups;
        }
        start[groups] = entries;

        for (int i = 0; i < n_ent; ++i) {
            const int32_t e = m_ids[(size_t) i];
            if (res_l[e] >= 0) continue;
            bool seen = false;
            for (int j = 0; j < i; ++j) if (m_ids[(size_t) j] == e) { seen = true; break; }
            if (seen) continue;
            if (fetches < max_m && alias_l[e] != 0ull) {
                ptr2[fetches] = alias_l[e];
                start2[fetches] = entries;
                for (int m = i; m < n_ent; ++m) {
                    if (m_ids[(size_t) m] == e) {
                        dst[entries] = m;
                        tok[entries] = m / K;
                        if (!inject_bug_no_host_zeroes && use_batch_u70) h_ymiss[(size_t) m] = 0.0f;
                        ++entries;
                    }
                }
                ++fetches;
            } else {
                // Overflow / unpinned miss computed on CPU into h_ymiss
                for (int m = i; m < n_ent; ++m) {
                    if (m_ids[(size_t) m] == e) {
                        h_ymiss[(size_t) m] = synthetic_expert_out(hl, e, m / K, m % K);
                    }
                }
            }
        }
        start2[fetches] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = fetches;

        if (!is_batch && want_k == 0 && !need_pre_ple) ple_ready = true;
        h_flag = want;
        return true;
    };

    // Execute GPU layers 0..L-1
    for (int64_t l = 0; l < L; ++l) {
        if (l == 1 && !ple_ready) res.ple_valid = false;
        const int32_t* ids_l = routed_ids.data() + l * n_ent;
        const int32_t* res_l = h_res.data() + l * NE;
        const unsigned long long* alias_l = host_alias.data() + l * NE;
        float* parts_out = res.parts_all.data() + l * n_ent;

        if (sched.layer_is_ar(l)) {
            // Resident layer: zero doorbell, direct write into parts_out
            ++res.resident_zero_doorbell_layers;
            for (int i = 0; i < n_ent; ++i) {
                const int32_t e = ids_l[i];
                if (res_l[e] < 0) res.race_detected = true;
                parts_out[i] = synthetic_expert_out(l, e, i / K, i % K);
            }
            continue;
        }

        const uint32_t ring = inject_bug_nondense_ring
            ? (uint32_t) (l + 1)
            : (sched.active ? sched.ring_for(l, 0, 1) : (uint32_t) (l + 1));

        bool skipped = false;
        if (use_batch_u70) {
            // Device runs resident_plan_pcie
            // Use cache_base = 1, blob = 1 so ptr[g] == (l*NE + e) + 1 matching host encoding!
            const bool ok = build_device_pcie_fill_plan(ids_l, n_ent, K, res_l, (int) NE,
                                                        /*cache_base=*/(uintptr_t) 1, nullptr, /*blob=*/1,
                                                        alias_l, max_m, dev_plan, capx, dst2_off);
            if (ok) {
                skipped = true;
                if ((size_t) (ring - 1) >= h_dev_skip.size()) {
                    res.race_detected = true;
                } else {
                    h_dev_skip[(size_t) (ring - 1)] = 1u;
                }
                // doorbell_publish_skip: does NOT touch m_ids_! Only stores h_seq = ring.
                h_seq = ring;
            } else {
                skipped = false;
                if ((size_t) (ring - 1) >= h_dev_skip.size()) {
                    res.race_detected = true;
                } else {
                    h_dev_skip[(size_t) (ring - 1)] = 0u;
                }
                // Bug 2B check: writing m_ids_ while host still hasn't read previous fallback is a data race!
                if (m_ids_unconsumed_by_host) res.race_detected = true;
                std::memcpy(m_ids.data(), ids_l, (size_t) n_ent * sizeof(int32_t));
                m_ids_unconsumed_by_host = true;
                h_seq = ring;
            }
        } else {
            if (m_ids_unconsumed_by_host) res.race_detected = true;
            std::memcpy(m_ids.data(), ids_l, (size_t) n_ent * sizeof(int32_t));
            m_ids_unconsumed_by_host = true;
            h_seq = ring;
        }

        // If GPU did NOT skip, GPU blocks on flagA/flag until host catches up through this ring!
        if (!skipped) {
            while (host_k < host_steps && h_flag < ring) {
                if (!host_poll_step(host_k)) {
                    res.race_detected = true;   // deadlock!
                    break;
                }
                ++host_k;
            }
            if (h_flag < ring) res.race_detected = true;
            dev_plan_buf = m_plan_buf;
        }

        // GPU executes VRAM hits + PCIe misses into hit_out, then combines with parts_out
        std::vector<float> hit_out((size_t) n_ent, 0.0f);
        const int32_t* p_counts = dev_plan;
        const int32_t* p_start = dev_plan + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const auto* p_ptr = reinterpret_cast<const unsigned long long*>(dev_plan + ptr_off);
        const auto* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = dev_plan + ptr_off + 4 * capx;

        // Decode (layer, expert) from pointer encoding
        for (int g = 0; g < p_counts[0]; ++g) {
            const uint64_t code = (uint64_t) p_ptr[g] - 1ull;
            const int64_t gl = (int64_t) (code / (uint64_t) NE);
            const int32_t ge = (int32_t) (code % (uint64_t) NE);
            for (int idx = p_start[g]; idx < p_start[g + 1]; ++idx) {
                const int d = p_dst[idx];
                hit_out[(size_t) d] = synthetic_expert_out(gl, ge, d / K, d % K);
            }
        }
        for (int f = 0; f < p_counts[2]; ++f) {
            const uint64_t code = (uint64_t) p_ptr2[f] - 1000000ull;
            const int64_t gl = (int64_t) (code / (uint64_t) NE);
            const int32_t ge = (int32_t) (code % (uint64_t) NE);
            for (int idx = p_start2[f]; idx < p_start2[f + 1]; ++idx) {
                const int d = p_dst[idx];
                hit_out[(size_t) d] = synthetic_expert_out(gl, ge, d / K, d % K);
            }
        }

        // copy_or_zero_from_mapped (U70) vs copy_rows_from_mapped (stock)
        if (use_batch_u70) {
            if (skipped) {
                std::fill(parts_out, parts_out + n_ent, 0.0f);
            } else {
                // Full copy of m_ymiss_ (requires sink_.host_zeroes_hits == true!)
                std::memcpy(parts_out, h_ymiss.data(), (size_t) n_ent * sizeof(float));
            }
        } else {
            // Stock copy_rows_from_mapped zeroes GPU rows (p_dst[0..counts[1])) and copies CPU rows
            std::vector<uint8_t> is_gpu((size_t) n_ent, 0);
            for (int idx = 0; idx < p_counts[1]; ++idx) is_gpu[(size_t) p_dst[idx]] = 1;
            for (int d = 0; d < n_ent; ++d) parts_out[d] = is_gpu[(size_t) d] ? 0.0f : h_ymiss[(size_t) d];
        }
        // moe_hit_add
        for (int idx = 0; idx < p_counts[1]; ++idx) {
            const int d = p_dst[idx];
            parts_out[d] += hit_out[(size_t) d];
        }
    }

    // Drain any trailing host steps (fast-path skips after the last fallback layer)
    while (host_k < host_steps) {
        if (!host_poll_step(host_k)) {
            res.race_detected = true;
            break;
        }
        ++host_k;
    }
    return res;
}

int test_protocol_parity_and_negative_controls() {
    auto run_shape = [](int64_t L, int64_t NE, int T, int K, int max_m, uint32_t seed) -> int {
        std::mt19937 rng(seed);
        // Mixed residency:
        //   - layers 0..29: 100% resident
        //   - layers 30..L-1: partial (some misses pinned, one layer with >max_m distinct misses, one unpinned)
        std::vector<int32_t> h_res((size_t) (L * NE), 0);
        std::vector<unsigned long long> host_alias((size_t) (L * NE), 0ull);
        for (int64_t l = 0; l < L; ++l) {
            for (int64_t e = 0; e < NE; ++e) {
                h_res[(size_t) (l * NE + e)] = (int32_t) (l * NE + e);
                host_alias[(size_t) (l * NE + e)] = 1000000ull + (unsigned long long) (l * NE + e);
            }
        }
        for (int64_t l = 30; l < L; ++l) {
            for (int64_t e = NE - 64; e < NE; ++e) h_res[(size_t) (l * NE + e)] = -1;
        }
        // Make one expert unpinned in layer L-2 to force unpinned fallback
        host_alias[(size_t) ((L - 2) * NE + (NE - 1))] = 0ull;

        std::vector<int32_t> routed((size_t) (L * T * K), 0);
        for (int64_t l = 0; l < L; ++l) {
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < K; ++r) {
                    int32_t e = 0;
                    if (l == L - 3) {
                        // Force > max_m distinct misses (overflow fallback!)
                        e = (int32_t) (NE - 64 + ((t * K + r) % 32));
                    } else if (l == L - 2 && t == 0 && r == 0) {
                        // Force unpinned miss fallback
                        e = (int32_t) (NE - 1);
                    } else if (l >= 30 && (t % 4 == 0) && r < 2) {
                        // Force 1..8 pinned misses (U70 fast path!)
                        e = (int32_t) (NE - 64 + ((t + r) % 6));
                    } else {
                        e = (int32_t) (rng() % (uint32_t) (NE - 64));
                    }
                    routed[(size_t) ((l * T + t) * K + r)] = e;
                }
            }
        }

        // 1. Stock AR=0 reference
        const SimResult ref = simulate_window(L, NE, T, K, max_m, h_res, host_alias, routed, false, false, true);
        CHECK(ref.ple_valid && !ref.race_detected);
        CHECK(ref.host_pool_calls == (int) L);

        // 2. STRATA_VERIFY_LAYER_AR=1 alone (batch & solo)
        const SimResult lar_batch = simulate_window(L, NE, T, K, max_m, h_res, host_alias, routed, true, false, true);
        CHECK(lar_batch.ple_valid && !lar_batch.race_detected);
        CHECK(lar_batch.resident_zero_doorbell_layers == 30);
        CHECK(lar_batch.host_pool_calls == (int) (L - 30));
        CHECK(std::memcmp(ref.parts_all.data(), lar_batch.parts_all.data(), ref.parts_all.size() * sizeof(float)) == 0);

        const SimResult lar_solo = simulate_window(L, NE, T, K, max_m, h_res, host_alias, routed, true, false, false);
        CHECK(lar_solo.ple_valid && !lar_solo.race_detected);
        CHECK(std::memcmp(ref.parts_all.data(), lar_solo.parts_all.data(), ref.parts_all.size() * sizeof(float)) == 0);

        // 3. STRATA_BATCH_U70=1 alone (including spread-eviction 0-resident-layer stress!)
        const SimResult bu70 = simulate_window(L, NE, T, K, max_m, h_res, host_alias, routed, false, true, true);
        CHECK(bu70.ple_valid && !bu70.race_detected);
        CHECK(bu70.u70_fast_skips == (int) L - 2);   // all except L-3 (overflow) and L-2 (unpinned)
        CHECK(bu70.host_pool_calls == 2);
        CHECK(std::memcmp(ref.parts_all.data(), bu70.parts_all.data(), ref.parts_all.size() * sizeof(float)) == 0);

        // 4. Composed STRATA_VERIFY_LAYER_AR=1 + STRATA_BATCH_U70=1
        const SimResult both = simulate_window(L, NE, T, K, max_m, h_res, host_alias, routed, true, true, true);
        CHECK(both.ple_valid && !both.race_detected);
        CHECK(both.resident_zero_doorbell_layers == 30);
        CHECK(both.u70_fast_skips == (int) (L - 30) - 2);
        CHECK(both.host_pool_calls == 2);
        CHECK(std::memcmp(ref.parts_all.data(), both.parts_all.data(), ref.parts_all.size() * sizeof(float)) == 0);

        // 5. Negative controls (verify our test detects EVERY real bug class!)
        const SimResult neg_zero = simulate_window(L, NE, T, K, max_m, h_res, host_alias, routed, false, true, true,
                                                   /*inject_bug_no_host_zeroes=*/true);
        CHECK(std::memcmp(ref.parts_all.data(), neg_zero.parts_all.data(), ref.parts_all.size() * sizeof(float)) != 0);

        const SimResult neg_ple = simulate_window(L, NE, T, K, max_m, h_res, host_alias, routed, true, false, false,
                                                  false, /*inject_bug_no_ple_pregather=*/true);
        CHECK(!neg_ple.ple_valid);

        const SimResult neg_ring = simulate_window(L, NE, T, K, max_m, h_res, host_alias, routed, true, true, true,
                                                   false, false, /*inject_bug_nondense_ring=*/true);
        CHECK(neg_ring.race_detected ||
              std::memcmp(ref.parts_all.data(), neg_ring.parts_all.data(), ref.parts_all.size() * sizeof(float)) != 0);

        // 6. Spread-eviction 0-resident-layer batch U70 (40/40 partial layers, alternating fast/fallback)
        std::vector<int32_t> h_res_spread = h_res;
        for (int64_t l = 0; l < 30; ++l) h_res_spread[(size_t) (l * NE + (NE - 1))] = -1;
        const SimResult spread_ref = simulate_window(L, NE, T, K, max_m, h_res_spread, host_alias, routed, false, false, true);
        const SimResult spread_both = simulate_window(L, NE, T, K, max_m, h_res_spread, host_alias, routed, true, true, true);
        CHECK(spread_both.ple_valid && !spread_both.race_detected);
        CHECK(spread_both.resident_zero_doorbell_layers == 0);
        CHECK(spread_both.u70_fast_skips == (int) L - 2);
        CHECK(spread_both.host_pool_calls == 2);
        CHECK(std::memcmp(spread_ref.parts_all.data(), spread_both.parts_all.data(),
                          spread_ref.parts_all.size() * sizeof(float)) == 0);
        return 0;
    };

    // Qwen4-35B-A3B B=8 wide16 (T=16, K=8 -> 128 entries) & B=8 T=8 (64 entries)
    if (run_shape(40, 256, 16, 8, 16, 42u) != 0) return 1;
    if (run_shape(40, 256, 8, 8, 16, 1337u) != 0) return 1;
    // Flash-Next 48L B=8 wide16 (T=16, K=10 -> 160 entries)
    if (run_shape(48, 512, 16, 10, 16, 9001u) != 0) return 1;
    return 0;
}

int test_batch_state_atomic_transitions() {
    // 1. Pure pack/unpack boundaries & monotonic fetch_add(1ull) without high-32 carry
    CHECK(batch_state_pack(0, 0) == 0ull);
    CHECK(batch_state_steps(batch_state_pack(0, 0)) == 0);
    CHECK(batch_state_k(batch_state_pack(0, 0)) == 0);
    CHECK(batch_state_steps(batch_state_pack(-5, -9)) == 0);
    CHECK(batch_state_k(batch_state_pack(-5, -9)) == 0);
    CHECK(batch_state_steps(batch_state_pack(0x100000005ll, 0x100000007ll)) == 0xffffffffll);
    CHECK(batch_state_k(batch_state_pack(0x100000005ll, 0x100000007ll)) == 0xffffffffll);
    for (int64_t s : {0ll, 1ll, 3ll, 16ll, 40ll, 64ll}) {
        std::atomic<uint64_t> st{batch_state_pack(s, 0)};
        for (int64_t k = 0; k < s; ++k) {
            const uint64_t cur = st.load(std::memory_order_acquire);
            CHECK(batch_state_steps(cur) == s);
            CHECK(batch_state_k(cur) == k);
            st.fetch_add(1ull, std::memory_order_release);
        }
        const uint64_t end = st.load(std::memory_order_acquire);
        CHECK(batch_state_steps(end) == s);
        CHECK(batch_state_k(end) == s);
    }

    // 2. Negative control: demonstrate why non-atomic two-field `(b_steps_ = S2; /*preempt*/ b_k_ = 0)`
    //    fails on S1 < S2 (e.g. S1=1 partial layer -> S2=40 partial layers after loan/eviction).
    {
        int64_t old_b_steps = 1;
        int64_t old_b_k = 1;   // Window 1 (S1=1) finished
        old_b_steps = 40;      // Window 2 writes steps before resetting k -> torn (40, 1)
        const bool torn_enters_step1_skipping_step0 = (old_b_k < old_b_steps && old_b_k != 0);
        CHECK(torn_enters_step1_skipping_step0);
    }

    // 3. Multi-threaded external-serve stress test (TSan/ASan/UBSan):
    //    Alternates S1 < S2 and S1 > S2 across 1200 windows with non-atomic LayerArSchedule mutations
    //    between windows, verifying zero torn (steps, k), zero skipped steps, and zero data races.
    constexpr int64_t kL = 40;
    constexpr int64_t kNE = 16;
    const int64_t pattern[6] = {1, 40, 3, 0, 16, 40};   // hits S1<S2 (1->40, 0->16, 16->40) & S1>S2 (40->3, 3->0, 40->1)
    std::vector<LayerArSchedule> scheds(6);
    for (int p = 0; p < 6; ++p) {
        std::vector<int32_t> h_res((size_t) (kL * kNE), 0);
        // Make the last `pattern[p]` layers partial (so step_count(1) == pattern[p], or 0 when all-resident)
        for (int64_t l = kL - pattern[p]; l < kL; ++l) {
            h_res[(size_t) (l * kNE + 0)] = -1;
        }
        const bool all_res = (pattern[p] == 0);
        scheds[(size_t) p] = build_layer_ar_schedule(!all_res, h_res.data(), 0, kL, kNE);
        if (!all_res && pattern[p] < kL) {
            CHECK(scheds[(size_t) p].active);
            CHECK(scheds[(size_t) p].step_count(1) == pattern[p]);
        }
    }

    constexpr int kWindows = 1200;
    std::atomic<bool> b_running{false};
    std::atomic<uint64_t> b_state{0};
    std::atomic<uint32_t> h_seq{0};
    std::atomic<bool> done{false};
    std::atomic<int> failures{0};

    // Non-atomic per-window payload mutated by stage_batch() on producer thread, read by batch_serve() on server thread
    LayerArSchedule cur_sched{};
    int cur_pat = 0;
    int cur_win = -1;
    std::vector<uint64_t> served_masks((size_t) kWindows, 0ull);

    std::thread server([&]() {
        while (!done.load(std::memory_order_acquire)) {
            if (!b_running.load(std::memory_order_acquire)) {
                std::this_thread::yield();
                continue;
            }
            for (;;) {
                const uint64_t st = b_state.load(std::memory_order_acquire);
                const int64_t steps = batch_state_steps(st);
                const int64_t k = batch_state_k(st);
                if (k >= steps) break;
                const uint32_t want = (uint32_t) (k + 1);
                if (h_seq.load(std::memory_order_acquire) < want) break;
                const int p = cur_pat;
                const int w = cur_win;
                const int64_t expected_steps = pattern[p];
                const int64_t l = cur_sched.active ? cur_sched.layer_for_step(k, 1) : k;
                const int64_t expected_l = (kL - expected_steps) + k;
                if (steps != expected_steps || w < 0 || w >= kWindows || l != expected_l ||
                    (served_masks[(size_t) w] & (1ull << (uint64_t) k)) != 0ull) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                } else {
                    served_masks[(size_t) w] |= (1ull << (uint64_t) k);
                }
                b_state.fetch_add(1ull, std::memory_order_release);
            }
        }
    });

    for (int w = 0; w < kWindows; ++w) {
        const int p = w % 6;
        const int64_t steps = pattern[p];
        // stage_batch(): mutate non-atomic window schedule + zero h_seq
        cur_sched = scheds[(size_t) p];
        cur_pat = p;
        cur_win = w;
        h_seq.store(0u, std::memory_order_relaxed);
        // batch_launch(): publish packed (steps, 0) atomically, then b_running_=true
        b_state.store(batch_state_pack(steps, 0), std::memory_order_release);
        b_running.store(true, std::memory_order_release);

        // Simulated GPU ringing sequential doorbells 1..steps, waiting for host flag after each step
        for (int64_t k = 0; k < steps; ++k) {
            h_seq.store((uint32_t) (k + 1), std::memory_order_release);
            while (batch_state_k(b_state.load(std::memory_order_acquire)) < k + 1) {
                if (failures.load(std::memory_order_relaxed) != 0) break;
                std::this_thread::yield();
            }
        }
        // batch_poll(): wait until k >= steps, then clear b_running_
        while (batch_state_k(b_state.load(std::memory_order_acquire)) < steps) {
            if (failures.load(std::memory_order_relaxed) != 0) break;
            std::this_thread::yield();
        }
        b_running.store(false, std::memory_order_release);
    }

    done.store(true, std::memory_order_release);
    server.join();

    CHECK(failures.load(std::memory_order_acquire) == 0);
    for (int w = 0; w < kWindows; ++w) {
        const int64_t steps = pattern[w % 6];
        const uint64_t expect_mask = steps == 0 ? 0ull : ((1ull << (uint64_t) steps) - 1ull);
        CHECK(served_masks[(size_t) w] == expect_mask);
    }
    return 0;
}

}  // namespace

int main() {
    if (test_env_parsers() != 0) return 1;
    if (test_layer_ar_eligibility() != 0) return 1;
    if (test_schedules_and_rings() != 0) return 1;
    if (test_bkey_staleness_and_pdl() != 0) return 1;
    if (test_batch_u70_eligibility() != 0) return 1;
    if (test_protocol_parity_and_negative_controls() != 0) return 1;
    if (test_batch_state_atomic_transitions() != 0) return 1;
    std::printf("PASS: layer_ar_and_batch_u70_test (%d checks)\n", g_checks);
    return 0;
}
