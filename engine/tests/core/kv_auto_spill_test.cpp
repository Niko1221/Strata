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
    // 6. Explicit --kv-resident 0 (kv_resident_given=true, asked_kv_resident=0) disables auto KV-spill:
    {
        for (const int batch : {0, 16}) {
            auto in = make_q4_case(batch ? 24 : 8, 262144, batch, 64, 96, 12, false, true);
            in.asked_kv_resident = 0;
            in.kv_resident_given = true;
            auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(262144, w, batch); });
            CHECK(!res.auto_enabled);
            CHECK(!res.lifted_explicit);
            CHECK(res.chosen_kv_resident == 0);
            CHECK(std::strcmp(res.reason, "explicit_off") == 0);
        }
    }
}

void test_10908_and_11275_unified_ram_rule() {
    // Unified rule (#10908 + #11275 / Q4-74):
    // 1. 32 GB laptop (#10908): 15.0 GiB experts, 18.4..19.0 GiB free -> experts fit alone,
    //    so KV gets avail - experts - 2 GiB = 1.4..2.0 GiB (easily keeping its 0.70 GiB KV,
    //    and strictly monotonic non-decreasing with no cliff across experts + os_res!).
    {
        kas::HostKvCeilingInput h{};
        h.host_mem_known = true;
        h.total_phys_ram = 31ull * GiB;   // 30.6 GiB usable on a 32 GB laptop
        h.later_host_bytes = 15ull * GiB;
        h.is_windows = false;

        uint64_t prev = 0;
        for (uint64_t mib = 15 * 1024; mib <= 28 * 1024; mib += 128) {
            h.avail_host_ram = mib * MiB;
            const uint64_t cur = kas::compute_host_kv_pin_ceiling(h);
            CHECK(cur >= prev);
            prev = cur;
        }
        h.avail_host_ram = 18ull * GiB + 410ull * MiB;   // 18.4 GiB
        const uint64_t cap_184 = kas::compute_host_kv_pin_ceiling(h);
        h.avail_host_ram = 19ull * GiB;                  // 19.0 GiB
        const uint64_t cap_190 = kas::compute_host_kv_pin_ceiling(h);
        CHECK(cap_184 >= 1400ull * MiB && cap_184 < 1500ull * MiB);   // ~1.4 GiB >= 0.70 GiB KV
        CHECK(cap_190 == 2ull * GiB);                                 // 19 - 15 - 2 = 2.0 GiB
        CHECK(cap_190 >= cap_184);

        // End-to-end across +0.6 GiB step at 19.8 -> 20.4 GiB with 16 GiB experts: KV streaming stays ON!
        auto in_lo = make_q4_case(8, 131072, 0, 19, 32, 16, false, false);
        in_lo.host_ceiling.avail_host_ram = 19ull * GiB + 819ull * MiB;   // 19.8 GiB -> 1.8 GiB cap (>= 1.29 GiB 128K KV)
        auto in_hi = in_lo;
        in_hi.host_ceiling.avail_host_ram = 20ull * GiB + 410ull * MiB;   // 20.4 GiB -> 2.4 GiB cap
        const auto res_lo = kas::plan_auto_kv_spill(in_lo, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
        const auto res_hi = kas::plan_auto_kv_spill(in_hi, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
        CHECK(res_lo.auto_enabled && res_hi.auto_enabled);
        CHECK(res_hi.chosen_kv_resident == res_lo.chosen_kv_resident);
        CHECK(res_hi.chosen_expert_slots == res_lo.chosen_expert_slots);
    }

    // 2. 48 GB RAM PC (#11275): 39.97 GiB full expert arena, ~41-44 GiB available RAM, 3.09 GiB KV demand.
    //    Old max(full_cap, spill_cap) gave 40% share (~14.8 GiB) and evicted the full expert arena (-30% decode)!
    //    Unified rule sees experts fit alone (±1 GiB) and limits KV to avail - experts - 2 GiB (< 3.09 GiB),
    //    protecting 100% RAM expert residency until >= ~45.1 GiB is genuinely free.
    {
        kas::HostKvCeilingInput h{};
        h.host_mem_known = true;
        h.total_phys_ram = 48ull * GiB;
        h.later_host_bytes = 39ull * GiB + 993ull * MiB;  // 39.97 GiB
        h.is_windows = false;
        const uint64_t kv_need_11275 = 3ull * GiB + 92ull * MiB;  // 3.09 GiB

        // Within ±1 GiB tolerance below experts (39.2 GiB free): still treated as experts-fit-alone -> 0 GiB KV cap!
        h.avail_host_ram = 39ull * GiB + 205ull * MiB;
        CHECK(kas::compute_host_kv_pin_ceiling(h) == 0);

        // 43 GiB free: 43 - 39.97 - 2 = 1.03 GiB < 3.09 GiB -> refuses 3.09 GiB KV, experts stay in RAM!
        h.avail_host_ram = 43ull * GiB;
        const uint64_t cap_43 = kas::compute_host_kv_pin_ceiling(h);
        CHECK(cap_43 < kv_need_11275);
        CHECK(cap_43 > 1000ull * MiB && cap_43 < 1100ull * MiB);

        // 45.5 GiB free: 45.5 - 39.97 - 2 = 3.53 GiB >= 3.09 GiB -> both full experts and KV fit cleanly!
        h.avail_host_ram = 45ull * GiB + 512ull * MiB;
        CHECK(kas::compute_host_kv_pin_ceiling(h) >= kv_need_11275);

        // End-to-end 48 GB PC (non-lazy e.g. Windows / eager 256K C1 ~2.58 GiB KV on 16 GB GPU with 40 GiB experts, 43 GiB free):
        // 43 - 40 - 2 = 1.0 GiB < 2.58 GiB -> keeps full KV in VRAM (host_ram_insufficient) instead of evicting experts!
        auto in48 = make_q4_case(16, 262144, 0, 43, 48, 40, false, false);
        const auto res48 = kas::plan_auto_kv_spill(in48, [&](int64_t w) { return mock_q4lite_total_sessions(262144, w, 0); });
        CHECK(!res48.auto_enabled);
        CHECK(std::strcmp(res48.reason, "host_ram_insufficient") == 0);
    }

    // 3. 32 GB RAM PC when experts do NOT fit alone (e.g. Ultra 28 GiB on 32 GB host, 22 GiB free):
    //    22 + 1 = 23 < 28 -> 40% share cap applies -> min(22 - 6, 40% * (22 - 4)) = 7.2 GiB -> allows KV spill!
    {
        kas::HostKvCeilingInput h{};
        h.host_mem_known = true;
        h.total_phys_ram = 32ull * GiB;
        h.avail_host_ram = 22ull * GiB;
        h.later_host_bytes = 28ull * GiB;
        const uint64_t cap = kas::compute_host_kv_pin_ceiling(h);
        CHECK(cap == (18ull * GiB) * 2ull / 5ull);  // 7.2 GiB
    }

    // 4. 64 GB and 96 GB RAM PCs: ample room beside full experts -> allows full KV spill (C1 512K & C8/C16)!
    {
        kas::HostKvCeilingInput h64{};
        h64.host_mem_known = true;
        h64.total_phys_ram = 64ull * GiB;
        h64.avail_host_ram = 52ull * GiB;
        h64.later_host_bytes = 21ull * GiB;  // Balanced
        CHECK(kas::compute_host_kv_pin_ceiling(h64) == 29ull * GiB);  // 52 - 21 - 2

        kas::HostKvCeilingInput h96{};
        h96.host_mem_known = true;
        h96.total_phys_ram = 96ull * GiB;
        h96.avail_host_ram = 80ull * GiB;
        h96.later_host_bytes = 40ull * GiB;  // UD-Q8_K_XL
        CHECK(kas::compute_host_kv_pin_ceiling(h96) == 38ull * GiB);  // 80 - 40 - 2
    }
}

void test_f5_vram_elastic_allows_auto_kv_spill() {
    // Explicit typed opt-in (allow_vram_elastic_spill) controls --vram-elastic compatibility
    // independently of the compiled geometry default.
    {
        auto in = make_q4_case(24, 131072, 0, 48, 64, 20, false, true);
        in.vram_elastic = true;
        in.allow_vram_elastic_spill = false;
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
        CHECK(!res.auto_enabled);
        CHECK(std::strcmp(res.reason, "ineligible") == 0);
    }

    // F5: 24 GB RTX 3090 running with --vram-elastic and allow_vram_elastic_spill=true at 64K & 128K
    // must still engage auto KV-spill so hot MoE experts are protected.
    for (const int64_t ctx : {65536LL, 131072LL, 262144LL}) {
        auto in = make_q4_case(24, ctx, 0, 48, 64, 20, false, true);
        in.vram_elastic = true;
        in.allow_vram_elastic_spill = true;
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(ctx, w, 0); });
        CHECK(res.auto_enabled);
        CHECK(res.chosen_kv_resident > 0 && res.chosen_kv_resident < ctx);
        CHECK(res.chosen_expert_slots > res.full_kv_expert_slots);
    }
    // 32 GB RTX 5090 running Balanced-v3 (21 GiB) with --vram-elastic at 512K: auto-spill recovers hot experts!
    {
        auto in = make_q4_case(32, 524288, 0, 96, 128, 21, false, true);
        in.vram_elastic = true;
        in.allow_vram_elastic_spill = true;
        auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(524288, w, 0); });
        CHECK(res.auto_enabled);
        CHECK(res.chosen_expert_slots > res.full_kv_expert_slots);
    }
}

void test_e12_cold_kv_ssd_spill() {
    // E12: tight-RAM host (16 GB RAM, 8 GB available) with 16 GB GPU at 256K context:
    // host pin ceiling is too tight for pure-RAM KV copy, so E12 enables SSD-backed cold KV spill
    // when the spill volume has >= host_kv_full + 4 GiB free, and fails closed when disk is full.
    auto in = make_q4_case(16, 262144, 0, 8, 16, 15, false, false);
    in.host_ceiling.later_host_bytes = 15ull * GiB;
    in.ssd_kv_spill_supported = true;
    in.ssd_spill_free_bytes = 32ull * GiB;
    auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(262144, w, 0); });
    CHECK(res.auto_enabled);
    CHECK(res.enable_ssd_kv_spill);
    CHECK(res.chosen_kv_resident > 0 && res.chosen_kv_resident < 262144);
    CHECK(res.chosen_expert_slots > res.full_kv_expert_slots);

    // Insufficient disk space -> fail closed (host_ram_insufficient)
    in.ssd_spill_free_bytes = 1ull * GiB;
    auto res_no_disk = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(262144, w, 0); });
    CHECK(!res_no_disk.auto_enabled);
    CHECK(!res_no_disk.enable_ssd_kv_spill);
    CHECK(std::strcmp(res_no_disk.reason, "host_ram_insufficient") == 0);
}

void test_windows_wddm_later_host_and_pin_reserve() {
    // 32 GiB Windows 11 laptop (e.g. RTX 4060 8 GB, Qwen4 IQ3_XXS 11.28 GiB arena, 1.71 GiB pin_reserve,
    // DXGI shared budget 15.8 GiB): auto KV-spill must NOT grab 1.29 GiB of WDDM pinned budget and starve
    // arena cudaHostRegister / cuBLAS; it keeps full KV in VRAM (or preserves explicit --kv-grow).
    {
        auto in = make_q4_case(8, 131072, 0, 22, 32, 11, /*is_windows=*/true, /*lazy_linux=*/false);
        in.kv_grow_effective = false;
        in.host_ceiling.deduct_later_host_from_wddm = true;
        in.host_ceiling.wddm_shared_budget = 15ull * GiB + 819ull * MiB;
        in.host_ceiling.wddm_shared_usage = 0;
        in.host_ceiling.later_host_bytes = 11ull * GiB + 287ull * MiB;
        in.host_ceiling.pin_reserve_bytes = 1750ull * MiB;
        const uint64_t ceil_b = kas::compute_host_kv_pin_ceiling(in.host_ceiling);
        CHECK(ceil_b == 0);
        const auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(131072, w, 0); });
        CHECK(!res.auto_enabled);
        CHECK(std::strcmp(res.reason, "host_ram_insufficient") == 0);
    }

    // Fallback when DXGI budget is unavailable (total_phys_ram / 2 - headroom - pin_reserve - later_host_bytes).
    {
        kas::HostKvCeilingInput h{};
        h.host_mem_known = true;
        h.is_windows = true;
        h.deduct_later_host_from_wddm = true;
        h.total_phys_ram = 64ull * GiB;
        h.avail_host_ram = 50ull * GiB;
        h.later_host_bytes = 21ull * GiB;
        h.pin_reserve_bytes = 800ull * MiB;
        // WDDM half = 32 GiB; minus 3 GiB headroom, 800 MiB pin reserve, 21 GiB experts = 7.22 GiB.
        const uint64_t cap = kas::compute_host_kv_pin_ceiling(h);
        const uint64_t expected = 32ull * GiB - 3ull * GiB - 800ull * MiB - 21ull * GiB;
        CHECK(cap == expected);
        // With deduct_later_host_from_wddm=false (flash_next default), WDDM cap is total_phys_ram / 2 - 3 GiB = 29 GiB,
        // leaving ram_cap = 50 - 21 - 2 = 27 GiB as the tighter ceiling.
        h.deduct_later_host_from_wddm = false;
        CHECK(kas::compute_host_kv_pin_ceiling(h) == 27ull * GiB);
    }

    // 64 GiB Windows host with ample WDDM headroom beside full experts still allows C1 256K KV spill.
    {
        auto in = make_q4_case(12, 262144, 0, 50, 64, 21, /*is_windows=*/true, /*lazy_linux=*/false);
        in.host_ceiling.deduct_later_host_from_wddm = true;
        in.host_ceiling.wddm_shared_budget = 31ull * GiB;
        in.host_ceiling.wddm_shared_usage = 512ull * MiB;
        in.host_ceiling.pin_reserve_bytes = 800ull * MiB;
        const auto res = kas::plan_auto_kv_spill(in, [&](int64_t w) { return mock_q4lite_total_sessions(262144, w, 0); });
        CHECK(res.auto_enabled);
        CHECK(res.host_pin_ceiling_bytes >= 5ull * GiB);
    }
}

}  // namespace

int main() {
    test_8gb_12gb_c1_long_context();
    test_24gb_32gb_c8_c16_c32_and_512k_1m();
    test_dflash2_stream_opt_floor();
    test_4tier_host_ram_wddm_ttm_and_uma_guards();
    test_10908_and_11275_unified_ram_rule();
    test_f5_vram_elastic_allows_auto_kv_spill();
    test_e12_cold_kv_ssd_spill();
    test_windows_wddm_later_host_and_pin_reserve();
    std::printf("kv_auto_spill_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
