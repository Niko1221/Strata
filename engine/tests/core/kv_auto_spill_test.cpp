// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/core/kv_auto_spill_test.cpp - Pure-CPU unit tests for universal auto VRAM->RAM KV spill &
// multi-slot (C8/C16/C32) hot-MoE-expert protection (strata/program/kv_auto_spill.hpp).
#include "strata/program/kv_auto_spill.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

namespace kas = strata::program::kv_auto_spill;
namespace kve3 = strata::program::kve3_auto;

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (cond) {                                                              \
            ++g_pass;                                                            \
        } else {                                                                 \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t MiB = 1ull << 20;

// Exact q4_lite (Qwen4-35B-A3B: 10 QSA + 30 GDN, 2 KV heads, head_dim=256) total sessions bytes
// with slot_slim=true for batch slots (main keeps RoPE + scratch; batch slots share RoPE + borrow scratch).
uint64_t mock_q4lite_total_sessions(int64_t max_context, int64_t kv_res_cells, int batch,
                                    bool int8 = true, int64_t min_res = 4096) {
    const int64_t n_qsa = 10;
    const int64_t ps = 4;
    const uint64_t bpc = kve3::kv_bytes_per_cell_per_layer(2, 256, false, false, int8);
    const int64_t pages = (max_context + ps - 1) / ps;
    int64_t slots = pages;
    int mode = 0;
    if (kv_res_cells > 0) {
        const int64_t r = ((std::max)(kv_res_cells, min_res) + ps - 1) / ps;
        if (r < pages) {
            mode = 1;
            slots = r;
        }
    }
    const uint64_t kv_pool = (uint64_t) n_qsa * ((uint64_t) slots * (uint64_t) ps * bpc + 128ull);
    const uint64_t idx_pooled = (uint64_t) n_qsa * (uint64_t) (max_context / 4 + 2) * 128ull * 4ull;
    const uint64_t map_bytes = mode == 1 ? ((uint64_t) n_qsa * (uint64_t) slots * 20ull) : 0ull;
    const uint64_t gdn = 63ull * MiB;
    const uint64_t main_extra = (uint64_t) max_context * 256ull + 12ull * MiB;
    const uint64_t one_slot = kv_pool + idx_pooled + map_bytes + gdn;
    const uint64_t main_sess = one_slot + main_extra;
    return main_sess + (uint64_t) (batch > 0 ? batch : 0) * one_slot;
}

kas::AutoKvSpillInput make_q4_case(uint64_t total_vram_gib, int64_t max_context, int batch,
                                   uint64_t avail_ram_gib, uint64_t total_ram_gib,
                                   uint64_t experts_gib = 15, bool is_windows = false,
                                   bool lazy_linux = true) {
    kas::AutoKvSpillInput in{};
    in.auto_enabled = true;
    in.is_unified_or_metal = false;
    in.single_gpu = true;
    in.split_same = false;
    in.auto_cache = true;
    in.kv_grow_effective = false;
    in.shared_kv_pool_active = false;
    in.slot_kv_elastic_active = false;
    in.vram_elastic = false;
    in.lazy_host_supported = !is_windows && lazy_linux;
    in.batch = batch;
    in.n_kv_sessions = 1 + (batch > 0 ? batch : 0);
    in.batch_mtp = (batch >= 2);
    in.ntok_per_slot = (batch >= 2) ? 2 : 1;
    in.asked_kv_resident = 0;
    in.kv_resident_min = 4096;
    in.max_context = max_context;
    in.selection_cap = 2051;
    in.page_size = 4;
    in.n_qsa_layers = 10;
    in.kv_bytes_per_cell_per_layer = kve3::kv_bytes_per_cell_per_layer(2, 256, false, false, true);

    const uint64_t total_b = total_vram_gib * GiB;
    const uint64_t dense_trunk = 3000ull * MiB;
    in.free_vram_before_sessions = total_b > dense_trunk ? (total_b - dense_trunk) : 0;
    in.non_session_fixed_vram = 2200ull * MiB;  // reserve + late + head + drafter
    in.total_experts = 10240;
    in.experts_all_bytes = experts_gib * GiB;
    in.avg_expert_blob = in.experts_all_bytes / (uint64_t) in.total_experts;

    in.host_ceiling.host_mem_known = true;
    in.host_ceiling.avail_host_ram = avail_ram_gib * GiB;
    in.host_ceiling.total_phys_ram = total_ram_gib * GiB;
    in.host_ceiling.is_windows = is_windows;
    in.host_ceiling.later_host_bytes = in.experts_all_bytes;
    return in;
}

void test_8gb_12gb_c1_long_context() {
    // 8 GB card at C1 128K & 256K (no --kv-grow): must auto-spill KV to protect hot experts and prevent OOM.
    for (const int64_t ctx : {131072LL, 262144LL}) {
        auto in = make_q4_case(8, ctx, 0, 24, 32, 12, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(ctx, w, 0); });
        CHECK(res.auto_enabled);
        CHECK(res.chosen_kv_resident > 0 && res.chosen_kv_resident <= 16384);
        CHECK(res.chosen_expert_slots > res.full_kv_expert_slots);
        CHECK(res.vram_saved_bytes > 1ull * GiB);
    }

    // 12 GB card (RTX 5070 / RTX 3060 / RX 6700 XT) at C1 128K & 256K (static KV, e.g. Linux RDNA2 / GGUF):
    for (const int64_t ctx : {131072LL, 262144LL}) {
        auto in = make_q4_case(12, ctx, 0, 48, 64, 12, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(ctx, w, 0); });
        CHECK(res.auto_enabled);
        CHECK(res.chosen_kv_resident == 16384 || res.chosen_kv_resident == 8192);
        CHECK(res.chosen_expert_slots >= res.full_kv_expert_slots + 800);
    }

    // 12 GB card with --kv-grow ACTUALLY active at C1 128K vs 256K:
    // - At 128K: full KV (~1.5 GiB) is <35% of post-fixed VRAM (~6.8 GiB) and above hot floor -> keep --kv-grow.
    {
        auto in = make_q4_case(12, 131072, 0, 48, 64, 12, false, true);
        in.kv_grow_effective = true;
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
        CHECK(!res.auto_enabled);
        CHECK(std::strcmp(res.reason, "kv_grow_preferred") == 0);
    }
    // - At 256K: full KV (~3.0 GiB) dominates >35% of post-fixed VRAM (~6.8 GiB) -> override --kv-grow with auto spill!
    {
        auto in = make_q4_case(12, 262144, 0, 48, 64, 12, false, true);
        in.kv_grow_effective = true;
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(262144, w, 0); });
        CHECK(res.auto_enabled);
        CHECK(res.disable_kv_grow);
        CHECK(res.chosen_kv_resident > 0 && res.chosen_kv_resident <= 16384);
    }
}

void test_24gb_32gb_c8_c16_c32_and_512k_1m() {
    // 24 GB card (RTX 4090 / 3090) running Compact-v3 (12 GiB experts) at C8 & C16 @ 128K:
    // Full KV (13.6 / 25.7 GiB) starves experts or OOMs -> auto --kv-resident recovers 100% or near-100% experts!
    {
        auto in = make_q4_case(24, 131072, 8, 64, 96, 12, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 8); });
        CHECK(res.auto_enabled);
        CHECK(res.hits_all_resident);
        CHECK(res.chosen_expert_slots == 10240);
        CHECK(res.chosen_kv_resident >= 8192);
        CHECK(res.enable_lazy_host);  // 9 * 1.29 GiB = 11.6 GiB > 4 GiB -> lazy host pinning ON!
    }
    {
        auto in = make_q4_case(24, 131072, 16, 64, 96, 12, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 16); });
        CHECK(res.auto_enabled);
        CHECK(res.full_kv_expert_slots == 0);   // Full KV OOMed!
        CHECK(res.chosen_expert_slots >= 9000); // Rescued almost all experts!
        CHECK(res.chosen_kv_resident >= 8192);
        CHECK(res.enable_lazy_host);
    }

    // 32 GB card (RTX 5090 / R9700 / Arc Pro B70) running Balanced-v3 (21 GiB experts):
    // - C1 @ 128K: full KV (1.5 GiB) + 21 GiB experts + 5.2 GiB trunk/fixed = 27.7 GiB <= 32 GiB -> NO spill!
    {
        auto in = make_q4_case(32, 131072, 0, 96, 128, 21, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
        CHECK(!res.auto_enabled);
        CHECK(res.hits_all_resident);
        CHECK(std::strcmp(res.reason, "already_all_resident") == 0);
    }
    // - C1 @ 512K & 1M: full KV (6.1 / 12.1 GiB) starves Balanced-v3 experts -> auto-spill restores 100% experts!
    for (const int64_t ctx : {524288LL, 1048576LL}) {
        auto in = make_q4_case(32, ctx, 0, 96, 128, 21, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(ctx, w, 0); });
        CHECK(res.auto_enabled);
        CHECK(res.chosen_kv_resident >= 16384);
        CHECK(res.chosen_expert_slots > res.full_kv_expert_slots);
        CHECK(res.enable_lazy_host);
    }
    // - C8 @ 128K: 9 sessions full KV = 13.6 GiB -> auto-spill restores 100% experts (10,240/10,240)!
    {
        auto in = make_q4_case(32, 131072, 8, 96, 128, 21, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 8); });
        CHECK(res.auto_enabled);
        CHECK(res.hits_all_resident);
        CHECK(res.chosen_expert_slots == 10240);
        CHECK(res.chosen_kv_resident == 32768 || res.chosen_kv_resident == 16384);
    }
    // - C32 @ 128K: 33 sessions full KV = 49.8 GiB (OOM!) -> auto-spill rescues with 8192 window + high experts!
    {
        auto in = make_q4_case(32, 131072, 32, 96, 128, 12, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 32); });
        CHECK(res.auto_enabled);
        CHECK(res.full_kv_expert_slots == 0);
        CHECK(res.hits_all_resident);
        CHECK(res.chosen_expert_slots == 10240);
        CHECK(res.chosen_kv_resident == 16384 || res.chosen_kv_resident == 8192);
        CHECK(res.enable_lazy_host);
        // Lazy startup pinned host RAM for 33 slots is ~5.3 GiB instead of 42.6 GiB!
        CHECK(res.host_kv_startup_bytes < 7ull * GiB);
        CHECK(res.host_kv_full_bytes > 40ull * GiB);
    }
}

void test_dflash2_stream_opt_floor() {
    // DFlash2 --spec 6 in batch mode needs ntok=6 -> 6 * 514 = 3084 slots -> >= 12336 cells -> picks 16384!
    auto in = make_q4_case(32, 131072, 8, 96, 128, 21, false, true);
    in.batch_mtp = true;
    in.ntok_per_slot = 6;
    auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 8); });
    CHECK(res.auto_enabled);
    CHECK(res.chosen_kv_resident >= 16384);

    // Explicit --kv-resident 4096 under DFlash2 batch must be lifted to >= 12336.
    in.asked_kv_resident = 4096;
    auto lifted = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 8); });
    CHECK(lifted.lifted_explicit);
    CHECK(lifted.chosen_kv_resident >= 12336);
}

void test_4tier_host_ram_wddm_ttm_and_uma_guards() {
    // 1. 16-32 GB host RAM running large Ultra (28 GiB) / UD-Q8_K_XL (40 GiB) on 12 GB GPU at C1 128K:
    //    Expert arena already spills via 4-tier (pageable/SSD), so 1.29 GiB host KV MUST STILL BE ALLOWED!
    {
        auto in = make_q4_case(12, 131072, 0, 12, 16, 28, false, true);
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
        CHECK(res.auto_enabled);
        CHECK(res.host_pin_ceiling_bytes >= 2ull * GiB);
        CHECK(res.chosen_kv_resident > 0);
    }
    // 2. Windows WDDM shared-memory budget ceiling: 32 GB RAM box with only 4 GiB free in DXGI shared segment
    //    must block a 12 GiB eager C8 host KV allocation (fail-closed -> host_ram_insufficient).
    {
        auto in = make_q4_case(32, 131072, 8, 24, 32, 15, /*is_windows=*/true, /*lazy_linux=*/false);
        in.host_ceiling.wddm_shared_budget = 16ull * GiB;
        in.host_ceiling.wddm_shared_usage = 12ull * GiB;  // only 4 GiB left, minus 3 GiB headroom = 1 GiB!
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 8); });
        CHECK(!res.auto_enabled);
        CHECK(std::strcmp(res.reason, "host_ram_insufficient") == 0);
    }
    // 3. Linux AMDGPU ttm.pages_limit: 8 GiB TTM limit (75% = 6 GiB) allows C1 256K (~2.6 GiB) on 12 GB 6700 XT,
    //    and blocks a 20 GiB non-lazy host KV!
    {
        kas::HostKvCeilingInput h{};
        h.host_mem_known = true;
        h.avail_host_ram = 64ull * GiB;
        h.total_phys_ram = 64ull * GiB;
        h.ttm_pages_limit = (8ull * GiB) / 4096ull;
        const uint64_t ceil_b = kas::compute_host_kv_pin_ceiling(h);
        CHECK(ceil_b == 6ull * GiB);
    }
    // 4. UMA / Metal / Strix Halo / DGX Spark: NEVER spills KV!
    {
        auto in = make_q4_case(32, 262144, 8, 96, 128, 21, false, true);
        in.is_unified_or_metal = true;
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(262144, w, 8); });
        CHECK(!res.auto_enabled);
        CHECK(res.chosen_kv_resident == 0);
        CHECK(std::strcmp(res.reason, "uma_skip") == 0);
    }
    // 5. Explicit opt-out STRATA_KV_AUTO_RESIDENT=0:
    {
        CHECK(kas::auto_resident_enabled(nullptr));
        CHECK(kas::auto_resident_enabled(""));
        CHECK(kas::auto_resident_enabled("1"));
        CHECK(!kas::auto_resident_enabled("0"));
        auto in = make_q4_case(12, 262144, 0, 48, 64, 12, false, true);
        in.auto_enabled = false;
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(262144, w, 0); });
        CHECK(!res.auto_enabled);
        CHECK(std::strcmp(res.reason, "disabled") == 0);
    }
}

void test_10908_ram_delta_monotonic_boundary() {
    // #10908 regression: crossing `full_arena_need = later_host_bytes + os_reserve` by +0.6 GiB
    // MUST NEVER collapse `compute_host_kv_pin_ceiling()` or flip KV streaming off!
    kas::HostKvCeilingInput h{};
    h.host_mem_known = true;
    h.total_phys_ram = 32ull * GiB;
    h.later_host_bytes = 16ull * GiB;  // full_arena_need = 16 + 4 = 20 GiB
    h.is_windows = false;

    uint64_t prev = 0;
    for (uint64_t mib = 16 * 1024; mib <= 28 * 1024; mib += 128) {
        h.avail_host_ram = mib * MiB;
        const uint64_t cur = kas::compute_host_kv_pin_ceiling(h);
        CHECK(cur >= prev);
        prev = cur;
    }

    // Exact +0.6 GiB step across the 20 GiB full_arena_need boundary:
    h.avail_host_ram = 19ull * GiB + 819ull * MiB;   // 19.8 GiB (just below 20 GiB)
    const uint64_t below = kas::compute_host_kv_pin_ceiling(h);
    h.avail_host_ram = 20ull * GiB + 410ull * MiB;   // 20.4 GiB (+0.6 GiB, just above 20 GiB)
    const uint64_t above = kas::compute_host_kv_pin_ceiling(h);
    CHECK(below > 4ull * GiB);
    CHECK(above >= below);

    // End-to-end plan_auto_kv_spill across the same +0.6 GiB boundary: KV streaming must stay ON!
    auto in_lo = make_q4_case(8, 131072, 0, 19, 32, 16, false, false);
    in_lo.host_ceiling.avail_host_ram = 19ull * GiB + 819ull * MiB;
    auto in_hi = in_lo;
    in_hi.host_ceiling.avail_host_ram = 20ull * GiB + 410ull * MiB;
    const auto res_lo = kas::plan_auto_kv_spill(in_lo, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
    const auto res_hi = kas::plan_auto_kv_spill(in_hi, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
    CHECK(res_lo.auto_enabled && res_hi.auto_enabled);
    CHECK(res_hi.chosen_kv_resident == res_lo.chosen_kv_resident);
    CHECK(res_hi.chosen_expert_slots == res_lo.chosen_expert_slots);
}

}  // namespace

int main() {
    test_8gb_12gb_c1_long_context();
    test_24gb_32gb_c8_c16_c32_and_512k_1m();
    test_dflash2_stream_opt_floor();
    test_4tier_host_ram_wddm_ttm_and_uma_guards();
    test_10908_ram_delta_monotonic_boundary();
    std::printf("kv_auto_spill_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
