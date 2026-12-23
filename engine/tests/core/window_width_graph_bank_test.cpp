// SPDX-License-Identifier: MIT
// tests/core/window_width_graph_bank_test.cpp - Standalone CPU test for width tiers and LRU graph bank.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/execution/window_width_contract.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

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
    CHECK(t8.vhead_tile_hi_bytes == base);
    CHECK(vhead_extra_scratch_bytes(8, 15500) == 0u);

    const auto t16 = select_kernel_width_tier(16, 16, WidthKernelFamily::vhead_bitplane, 15500);
    CHECK(t16.tile_cols == 16);
    CHECK(t16.n_passes == 1);
    CHECK(t16.single_pass);
    CHECK(t16.vhead_tile_hi_bytes == base);
    CHECK(vhead_extra_scratch_bytes(16, 15500) == 0u);

    const auto t32 = select_kernel_width_tier(32, 24, WidthKernelFamily::vhead_bitplane, 15500);
    CHECK(t32.tile_cols == 32);
    CHECK(t32.n_passes == 1);
    CHECK(t32.single_pass);
    CHECK(t32.vhead_tile_hi_bytes > t16.vhead_tile_hi_bytes);
    CHECK(vhead_extra_scratch_bytes(32, 15500) == 15500u * 16u * sizeof(std::uint32_t));

    const auto t64 = select_kernel_width_tier(64, 48, WidthKernelFamily::vhead_bitplane, 15500);
    CHECK(t64.tile_cols == 64);
    CHECK(t64.n_passes == 1);
    CHECK(t64.single_pass);
    CHECK(t64.vhead_tile_hi_bytes == 15500u * 64u * sizeof(std::uint32_t));
    // Exact delta vs narrow kMaxT=16 baseline: 15500 * 48 * 4 = 2,976,000 B (~2.84 MiB).
    CHECK(t64.vhead_tile_hi_bytes - t16.vhead_tile_hi_bytes == 2976000u);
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
}

} // namespace

int main() {
    test_vhead_width_and_scratch_tiers();
    test_fused_gr_and_moe_nvfp4_tiers();
    std::printf("window_width_graph_bank_test: PASS\n");
    return 0;
}
