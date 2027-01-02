// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/gfx103_extra.hpp - Dedicated defaults for discrete RDNA2
// (gfx1030 RX 6800/6900 XT, gfx1031 RX 6700/6750 XT, gfx1032 RX 6600/6650 XT),
// kept strictly separate from RDNA3 (gfx11), RDNA3.5 (gfx1151), and RDNA4 (gfx12).
//
// Off switches:
//   - STRATA_GFX103_DEFAULTS=0       turns off all discrete RDNA2 defaults
//   - STRATA_GFX103_FAST_DEFAULTS=0  turns off only the fast decode/HC switches while keeping exact switches
//   - STRATA_DEFAULTS=026            restores v0.2.6 behaviour
//   - Any explicit NAME=0 / NAME=val set by the user always wins and is never overridden.
#pragma once

#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/defaults_026.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

inline bool gfx_arch_is_discrete_rdna2(const char* gcn_arch) noexcept {
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1030") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1031") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1032");
}

inline bool gfx103_defaults_disabled(bool defaults026) noexcept {
    if (defaults026) return true;
    const char* off = std::getenv("STRATA_GFX103_DEFAULTS");
    return off != nullptr && off[0] == '0';
}

inline bool gfx103_fast_defaults_disabled(bool defaults026) noexcept {
    if (gfx103_defaults_disabled(defaults026)) return true;
    const char* foff = std::getenv("STRATA_GFX103_FAST_DEFAULTS");
    return foff != nullptr && foff[0] == '0';
}

/// Bitwise-exact prompt and decode switches for discrete RDNA2 (gfx1030 / gfx1031 / gfx1032).
inline std::vector<std::pair<std::string, std::string>> gfx103_discrete_exact_env(
    const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!gfx_arch_is_discrete_rdna2(gcn_arch)) return t;
    if (gfx103_defaults_disabled(defaults026)) return t;
    t = {
        // Prompt (exact)
        {"STRATA_GDN_HEAD", "1"},
        {"STRATA_GDN_PP", "2"},
        {"STRATA_GDN_CONVL2", "1"},
        {"STRATA_GDN_NOY", "1"},
        {"STRATA_CVEC_FUSE", "1"},
        {"STRATA_PF_PAD", "1"},
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},
        // Decode (exact): Q8/Q6 packed copies take ~1.7 GiB VRAM, so reserve them for 16 GB gfx1030 only;
        // 8-12 GB gfx1031/gfx1032 keep that VRAM in the expert cache (+1,228 slots, +8.5% hit rate).
        {"STRATA_MMVF_ROWS", "1"},
        {"STRATA_ATTN_MERGE_V2", "1"},
        {"STRATA_ATTN_V3", "1"},
        {"STRATA_SELECT_LONG", "1"},
        {"STRATA_EXPERT_V2", "1"},
        {"STRATA_EXPERT_V2K", "1"},
        {"STRATA_EXPDEC", "1"},
        {"STRATA_TSUM", "1"},
        {"STRATA_LFUSE", "1"},
        {"STRATA_GDN_SPLIT", "1"},
        {"STRATA_QFUSE", "1"},
        {"STRATA_PLE_BATCH", "1"},
        {"STRATA_HEAD_MIX_MULTI", "1"},
        {"STRATA_SMALL_UNR", "3"},
        {"STRATA_GR_Q32_G", "2"},
        {"STRATA_GR_Q8_PFS", "1"},
#if defined(STRATA_Q4_LITE)
        // #12358 / #12488: single-pass 0-ULP wide MMVQ (T=9..16, groups=1) prevents Win11 gfx1030
        // split_wide_lookup (groups=2) 122 s warmup deadlock and improves edit throughput (+22%).
        {"STRATA_MMVQ_WIDE_EXACT", "1"},
#else
        {"STRATA_PCIE_SIDE", "1"},
#endif
        // STRATA_VERIFY_ASYNC_LAUNCH and GPU_ENABLE_PAL_SDMA stay opt-in: enabling them by default
        // caused a -22%..-29% MTP decode regression on discrete RDNA2 (#10752, #10720).
        // STRATA_PCIE_SIDE runs the PCIe expert share beside the VRAM-hit experts instead of serially
        // after them: +5-6% decode TG on Linux gfx1030, but regresses Windows WDDM RDNA2 decode
        // by -19%..-26% (+44.2 MiB DXGI shared excess, #12248), so gate it to Linux on Q4-Lite.
    };
#if defined(STRATA_Q4_LITE)
    if (!windows) {
        t.push_back({"STRATA_PCIE_SIDE", "1"});
    }
#else
    (void) windows;
#endif
    if (strata::kernels::gfx_arch_is(gcn_arch, "gfx1030")) {
        t.push_back({"STRATA_Q8_PACKED", "1"});
        t.push_back({"STRATA_Q6_PACKED", "1"});
    }
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx103_discrete_exact_env(const char* gcn_arch, bool windows) {
    return gfx103_discrete_exact_env(gcn_arch, strata::qwen_defaults_026(), windows);
}

/// KL-validated RDNA2 fast decode / HC switches (Wave32 sdot4/dp4a decode + fused HC upmix).
inline std::vector<std::pair<std::string, std::string>> gfx103_discrete_fast_env(
    const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!gfx_arch_is_discrete_rdna2(gcn_arch)) return t;
    if (gfx103_fast_defaults_disabled(defaults026)) return t;
    t = {
        {"STRATA_HIP_FAST_DEC", "1"},
        {"STRATA_HC_UPMIX", "1"},
    };
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx103_discrete_fast_env(const char* gcn_arch) {
    return gfx103_discrete_fast_env(gcn_arch, strata::qwen_defaults_026());
}

}  // namespace strata::core
