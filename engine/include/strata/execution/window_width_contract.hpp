// SPDX-License-Identifier: MIT
// include/strata/execution/window_width_contract.hpp - Pure C++17 kernel width & scratch tiering.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header: zero GPU headers, zero virtual dispatch, zero getenv/setenv,
// zero mutable global or thread_local state.
// Maps (runtime_max_rows, t, family, vocab_tiles) to exact tile columns, pass counts,
// GR group counts, and scratch footprints so narrow runs pay zero wide-buffer overhead.
#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::execution {

enum class WidthKernelFamily : std::uint8_t {
    vhead_bitplane = 0,
    fused_gr = 1,
    moe_nvfp4 = 2,
};

struct KernelWidthTier {
    int runtime_max_rows = 8;
    int tile_cols = 8;
    int n_passes = 1;
    int gr_groups = 1;
    std::size_t scratch_bytes = 0;
    bool single_pass = true;
};

namespace width_contract_detail {

inline constexpr int vhead_tile_bucket(int rows) noexcept {
    if (rows <= 8) return 8;
    if (rows <= 16) return 16;
    if (rows <= 32) return 32;
    return 64;
}

inline constexpr int vhead_scratch_rows(int runtime_max_rows) noexcept {
    if (runtime_max_rows <= 16) return 16;
    if (runtime_max_rows <= 32) return 32;
    return 64;
}

inline constexpr int fused_gr_groups_for(int rows) noexcept {
    if (rows <= 8) return 1;
    if (rows <= 16) return 2;
    if (rows <= 24) return 3;
    if (rows <= 32) return 4;
    return 8;
}

} // namespace width_contract_detail

inline constexpr std::size_t vhead_narrow_baseline_bytes(int vocab_tiles = 15500) noexcept {
    const int vt = (vocab_tiles > 0) ? vocab_tiles : 1;
    return static_cast<std::size_t>(vt) * 16u * sizeof(std::uint32_t);
}

inline constexpr std::size_t vhead_extra_scratch_bytes(int runtime_max_rows,
                                                       int vocab_tiles = 15500) noexcept {
    const int vt = (vocab_tiles > 0) ? vocab_tiles : 1;
    const std::size_t baseline = vhead_narrow_baseline_bytes(vt);
    const std::size_t full =
        static_cast<std::size_t>(vt) *
        static_cast<std::size_t>(width_contract_detail::vhead_scratch_rows(runtime_max_rows)) *
        sizeof(std::uint32_t);
    return (full > baseline) ? (full - baseline) : 0u;
}

inline KernelWidthTier select_kernel_width_tier(int runtime_max_rows,
                                                int t,
                                                WidthKernelFamily family,
                                                int vocab_tiles = 15500) noexcept {
    const int max_r = (std::max)(1, runtime_max_rows);
    const int rows = (std::max)(1, t);
    const int vtiles = (std::max)(1, vocab_tiles);

    KernelWidthTier tier{};
    tier.runtime_max_rows = max_r;

    switch (family) {
    case WidthKernelFamily::vhead_bitplane: {
        const int cap_r = (std::min)(max_r, 64);
        const int pass_rows = (std::min)(rows, cap_r);
        tier.tile_cols = width_contract_detail::vhead_tile_bucket(pass_rows);
        tier.n_passes = (rows + cap_r - 1) / cap_r;
        tier.single_pass = (tier.n_passes == 1);
        tier.gr_groups = 1;
        tier.scratch_bytes =
            static_cast<std::size_t>(vtiles) *
            static_cast<std::size_t>(width_contract_detail::vhead_scratch_rows(max_r)) *
            sizeof(std::uint32_t);
        break;
    }
    case WidthKernelFamily::fused_gr: {
        const int max_per_pass = (std::min)(max_r, 24);
        const int pass_rows = (std::min)(rows, max_per_pass);
        tier.gr_groups = width_contract_detail::fused_gr_groups_for(rows);
        tier.n_passes = (rows + max_per_pass - 1) / max_per_pass;
        tier.single_pass = (tier.n_passes == 1);
        tier.tile_cols = pass_rows;
        tier.scratch_bytes =
            static_cast<std::size_t>(width_contract_detail::fused_gr_groups_for(max_r)) *
            8u * 256u * sizeof(float);
        break;
    }
    case WidthKernelFamily::moe_nvfp4: {
        const int cap_r = (std::min)(max_r, 64);
        const bool use_tc = (rows >= 8 && max_r >= 8);
        tier.tile_cols = use_tc ? 16 : 4;
        tier.n_passes = (rows + cap_r - 1) / cap_r;
        tier.single_pass = (tier.n_passes == 1);
        tier.gr_groups = 1;
        tier.scratch_bytes =
            static_cast<std::size_t>(tier.tile_cols) * 2048u * sizeof(std::uint16_t);
        break;
    }
    }

    return tier;
}

} // namespace strata::execution

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
