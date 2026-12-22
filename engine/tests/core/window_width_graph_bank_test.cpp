// SPDX-License-Identifier: MIT
// tests/core/window_width_graph_bank_test.cpp - Standalone CPU test for width tiers and LRU graph bank.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/execution/graph_budget.hpp"
#include "strata/execution/window_width_contract.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::execution;

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "window_width_graph_bank_test line %d failed: %s\n", __LINE__, \
                         #expr);                                                            \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace {

void test_vhead_width_and_scratch_tiers() {
    const std::size_t base = vhead_narrow_baseline_bytes(15500);
    CHECK(base == 15500u * 16u * sizeof(std::uint32_t));

    const auto t8 = select_kernel_width_tier(8, 8, WidthKernelFamily::vhead_bitplane, 15500);
    CHECK(t8.tile_cols == 8);
    CHECK(t8.n_passes == 1);
    CHECK(t8.single_pass);
    CHECK(t8.scratch_bytes == base);
    CHECK(vhead_extra_scratch_bytes(8, 15500) == 0u);

    const auto t16 = select_kernel_width_tier(16, 16, WidthKernelFamily::vhead_bitplane, 15500);
    CHECK(t16.tile_cols == 16);
    CHECK(t16.n_passes == 1);
    CHECK(t16.single_pass);
    CHECK(t16.scratch_bytes == base);
    CHECK(vhead_extra_scratch_bytes(16, 15500) == 0u);

    const auto t32 = select_kernel_width_tier(32, 24, WidthKernelFamily::vhead_bitplane, 15500);
    CHECK(t32.tile_cols == 32);
    CHECK(t32.n_passes == 1);
    CHECK(t32.single_pass);
    CHECK(t32.scratch_bytes > t16.scratch_bytes);
    CHECK(vhead_extra_scratch_bytes(32, 15500) == 15500u * 16u * sizeof(std::uint32_t));

    const auto t64 = select_kernel_width_tier(64, 48, WidthKernelFamily::vhead_bitplane, 15500);
    CHECK(t64.tile_cols == 64);
    CHECK(t64.n_passes == 1);
    CHECK(t64.single_pass);
    CHECK(t64.scratch_bytes == 15500u * 64u * sizeof(std::uint32_t));
    // Exact delta vs narrow kMaxT=16 baseline: 15500 * 48 * 4 = 2,976,000 B (~2.84 MiB).
    CHECK(t64.scratch_bytes - t16.scratch_bytes == 2976000u);
    CHECK(vhead_extra_scratch_bytes(64, 15500) == 2976000u);

    // Request exceeding runtime_max_rows splits cleanly into multiple passes.
    const auto t_multi = select_kernel_width_tier(8, 20, WidthKernelFamily::vhead_bitplane, 15500);
    CHECK(t_multi.tile_cols == 8);
    CHECK(t_multi.n_passes == 3);
    CHECK(!t_multi.single_pass);
}

void test_fused_gr_and_moe_nvfp4_tiers() {
    CHECK(select_kernel_width_tier(64, 8, WidthKernelFamily::fused_gr).gr_groups == 1);
    CHECK(select_kernel_width_tier(64, 16, WidthKernelFamily::fused_gr).gr_groups == 2);
    CHECK(select_kernel_width_tier(64, 24, WidthKernelFamily::fused_gr).gr_groups == 3);
    CHECK(select_kernel_width_tier(64, 32, WidthKernelFamily::fused_gr).gr_groups == 4);
    CHECK(select_kernel_width_tier(64, 64, WidthKernelFamily::fused_gr).gr_groups == 8);

    const auto gr_24 = select_kernel_width_tier(24, 24, WidthKernelFamily::fused_gr);
    CHECK(gr_24.n_passes == 1);
    CHECK(gr_24.single_pass);

    const auto gr_32 = select_kernel_width_tier(64, 32, WidthKernelFamily::fused_gr);
    CHECK(gr_32.n_passes == 2);
    CHECK(!gr_32.single_pass);

    const auto gr_narrow_sliced = select_kernel_width_tier(8, 16, WidthKernelFamily::fused_gr);
    CHECK(gr_narrow_sliced.n_passes == 2);
    CHECK(!gr_narrow_sliced.single_pass);

    const auto nv_sub = select_kernel_width_tier(16, 4, WidthKernelFamily::moe_nvfp4);
    CHECK(nv_sub.tile_cols == 4);
    CHECK(nv_sub.single_pass);

    const auto nv_sub_cap = select_kernel_width_tier(4, 16, WidthKernelFamily::moe_nvfp4);
    CHECK(nv_sub_cap.tile_cols == 4);
    CHECK(nv_sub_cap.n_passes == 4);
    CHECK(!nv_sub_cap.single_pass);

    const auto nv_tc = select_kernel_width_tier(32, 16, WidthKernelFamily::moe_nvfp4);
    CHECK(nv_tc.tile_cols == 16);
    CHECK(nv_tc.single_pass);
    CHECK(nv_tc.scratch_bytes > nv_sub.scratch_bytes);
}

void test_graph_bank_lru_and_budget() {
    GraphBankPolicy bank(1000);
    const GraphKey k1{8, 0x1u, 111};
    const GraphKey k2{12, 0x1u, 222};
    const GraphKey k3{16, 0x1u, 333};
    const GraphKey k4{24, 0x2u, 444};
    const GraphKey k_huge{32, 0x3u, 555};

    // Initial captures fit within budget.
    auto r = bank.acquire(k1, 400);
    CHECK(r.action == GraphAction::capture);
    CHECK(r.evicted.empty());
    CHECK(r.resident_bytes == 400);

    r = bank.acquire(k2, 400);
    CHECK(r.action == GraphAction::capture);
    CHECK(r.resident_bytes == 800);

    // Hit on k1 moves k1 to MRU; k2 becomes LRU oldest.
    r = bank.acquire(k1, 400);
    CHECK(r.action == GraphAction::hit);
    CHECK(r.evicted.empty());
    CHECK(r.resident_bytes == 800);

    // Acquiring k3 (300 B) exceeds 1000 B -> evicts k2 (LRU), keeps k1.
    r = bank.acquire(k3, 300);
    CHECK(r.action == GraphAction::capture);
    CHECK(r.evicted.size() == 1);
    CHECK(r.evicted[0] == k2);
    CHECK(r.resident_bytes == 700);
    CHECK(bank.contains(k1));
    CHECK(!bank.contains(k2));
    CHECK(bank.contains(k3));

    // Over-budget single request rejects without evicting anything.
    r = bank.acquire(k_huge, 1001);
    CHECK(r.action == GraphAction::reject_over_budget);
    CHECK(r.evicted.empty());
    CHECK(r.resident_bytes == 700);
    CHECK(bank.contains(k1) && bank.contains(k3));

    // Overflow-safe huge size also rejects cleanly.
    r = bank.acquire(k_huge, (std::numeric_limits<std::size_t>::max)());
    CHECK(r.action == GraphAction::reject_over_budget);
    CHECK(r.resident_bytes == 700);

    // Acquiring k4 (750 B) evicts both k1 (400 B) and k3 (300 B) in LRU order
    // (evicting only k1 would leave 300 + 750 = 1050 > 1000).
    r = bank.acquire(k4, 750);
    CHECK(r.action == GraphAction::capture);
    CHECK(r.evicted.size() == 2);
    CHECK(r.evicted[0] == k1);
    CHECK(r.evicted[1] == k3);
    CHECK(r.resident_bytes == 750);
    CHECK(bank.size() == 1);

    CHECK(bank.hits() == 1);
    CHECK(bank.captures() == 4);
    CHECK(bank.evictions() == 3);
    CHECK(bank.rejects() == 2);

    bank.clear();
    CHECK(bank.size() == 0);
    CHECK(bank.resident_bytes() == 0);
    CHECK(!bank.contains(k4));
}

} // namespace

int main() {
    test_vhead_width_and_scratch_tiers();
    test_fused_gr_and_moe_nvfp4_tiers();
    test_graph_bank_lru_and_budget();
    std::printf("window_width_graph_bank_test: PASS\n");
    return 0;
}
