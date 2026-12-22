// SPDX-License-Identifier: MIT
// include/strata/execution/decode_window_planner.hpp - Pure C++17 unified decode window planner.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header: zero GPU headers, zero virtual dispatch, zero getenv/setenv,
// zero mutable global or thread_local state.
// Computes per-(layer, group) routed, HC, and QSA decode paths plus the output head pass plan
// from an immutable CompiledEngine value without shadowing nvfp4_tc_sm120 or losing the
// hc_writes_q8 producer/consumer invariant.
#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include "strata/execution/qwen4_engine.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::execution {

enum class HcKernelPath : std::uint8_t {
    slice8 = 0,
    bf16_tc_narrow = 1,
    bf16_tc_wide = 2,
    q8_wide_k11a = 3,
};

enum class QsaDecodePath : std::uint8_t {
    batch = 0,
    split = 1,
    split_gated_q8 = 2,
};

enum class RoutedDecodePath : std::uint8_t {
    legacy_passthrough = 0,
    nvfp4_subwarp_m8 = 1,
    nvfp4_tc_sm120 = 2,
    fused_gu_m8 = 3,
    split_m4 = 4,
    split_m0 = 5,
};

struct DecodeWindowPlanRequest {
    int rows = 0;
    int groups_per_layer = 1;
    bool strided = false;
    bool force_legacy = false;
    bool hc_bf16tc_enabled = false;
    bool hc_is_q8 = false;
    bool hc_q8_wide_eligible = false;
    bool q8_mixed_available = false;
    bool q8_cnt_available = false;
    bool qsa_split_attn_enabled = false;
    bool qsa_kv_is_int8 = false;
    bool output_hc_is_bf16 = true;
    bool output_hc_q8_all = false;
    bool allow_nvfp4_tc_sm120 = false;
    int nvfp4_tc_min_rows = 8;
    bool single_pass_head_requested = true;
    int vhead_vocab_tiles = 15500;
};

struct LayerDecodePlan {
    int layer_index = 0;
    int group_index = 0;
    RoutedDecodePath routed = RoutedDecodePath::legacy_passthrough;
    int routed_threads = 0;
    bool routed_use_lds = false;
    bool nvfp4_tail_required = false;
    HcKernelPath hc_path = HcKernelPath::slice8;
    bool hc_writes_q8 = false;
    bool sh_q8_reuse = false;
    QsaDecodePath qsa_path = QsaDecodePath::batch;
};

struct HeadDecodePlan {
    int h_step = 0;
    bool single_pass_head = false;
    int vhead_tile_cols = 8;
    int vhead_n_passes = 1;
};

struct FullDecodeWindowPlan {
    bool valid = false;
    const char* error = "";
    int rows = 0;
    int groups_per_layer = 0;
    std::vector<LayerDecodePlan> entries{}; // Flat [layer * groups_per_layer + group]
    HeadDecodePlan head{};

    const LayerDecodePlan* at(int layer, int group) const noexcept {
        if (layer < 0 || group < 0 || group >= groups_per_layer) return nullptr;
        const std::size_t idx =
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(groups_per_layer) +
            static_cast<std::size_t>(group);
        if (idx >= entries.size()) return nullptr;
        return &entries[idx];
    }
};

namespace decode_plan_detail {

inline bool has_valid_nvfp4_tail(const LayerWeightFact& lf) noexcept {
    return lf.scale_layout == quant::Nvfp4ScaleLayout::blob_tail_16b &&
           lf.tail_off != 0 &&
           lf.blob_bytes >= lf.tail_off + quant::Nvfp4ScaleTail::kBytes;
}

inline int vhead_tile_cols_for(int step_rows) noexcept {
    if (step_rows <= 8) return 8;
    if (step_rows <= 16) return 16;
    if (step_rows <= 32) return 32;
    return 64;
}

inline HcKernelPath select_hc_path(const DecodeWindowPlanRequest& req) noexcept {
    if (req.rows <= 8) {
        return (req.hc_bf16tc_enabled && !req.hc_is_q8)
                   ? HcKernelPath::bf16_tc_narrow
                   : HcKernelPath::slice8;
    }
    if (req.hc_is_q8 && req.hc_q8_wide_eligible) {
        return HcKernelPath::q8_wide_k11a;
    }
    if (req.hc_bf16tc_enabled && !req.hc_is_q8 && req.rows <= 24) {
        return HcKernelPath::bf16_tc_wide;
    }
    return HcKernelPath::slice8;
}

inline QsaDecodePath select_qsa_path(const DecodeWindowPlanRequest& req) noexcept {
    if (req.qsa_split_attn_enabled && req.qsa_kv_is_int8) {
        return QsaDecodePath::split_gated_q8;
    }
    if (req.qsa_split_attn_enabled) {
        return QsaDecodePath::split;
    }
    return QsaDecodePath::batch;
}

inline HeadDecodePlan select_head_plan(const DecodeWindowPlanRequest& req) noexcept {
    const bool single_pass_eligible =
        req.single_pass_head_requested &&
        (req.output_hc_q8_all || (req.output_hc_is_bf16 && req.hc_bf16tc_enabled)) &&
        req.rows <= 24;
    const int h_step = single_pass_eligible ? req.rows : (std::min)(req.rows, 8);
    const int n_passes = (req.rows + h_step - 1) / h_step;
    HeadDecodePlan head{};
    head.h_step = h_step;
    head.single_pass_head = (n_passes == 1);
    head.vhead_tile_cols = vhead_tile_cols_for(h_step);
    head.vhead_n_passes = n_passes;
    return head;
}

} // namespace decode_plan_detail

inline FullDecodeWindowPlan plan_decode_window(const CompiledEngine& engine,
                                               const DecodeWindowPlanRequest& req) {
    FullDecodeWindowPlan out{};
    if (!engine.ok()) {
        out.error = "compiled engine is not valid";
        return out;
    }
    if (req.rows <= 0) {
        out.error = "rows must be positive";
        return out;
    }
    if (req.groups_per_layer <= 0) {
        out.error = "groups_per_layer must be positive";
        return out;
    }
    if (req.rows > engine.plan.effective_window_rows) {
        out.error = "rows exceeds engine effective_window_rows";
        return out;
    }

    const HcKernelPath hc_path = decode_plan_detail::select_hc_path(req);
    const bool hc_writes_q8 =
        req.q8_mixed_available && req.q8_cnt_available &&
        (hc_path == HcKernelPath::bf16_tc_wide ||
         hc_path == HcKernelPath::bf16_tc_narrow ||
         hc_path == HcKernelPath::q8_wide_k11a);
    const bool sh_q8_reuse = hc_writes_q8;
    const QsaDecodePath qsa_path = decode_plan_detail::select_qsa_path(req);

    out.valid = true;
    out.error = "";
    out.rows = req.rows;
    out.groups_per_layer = req.groups_per_layer;
    out.head = decode_plan_detail::select_head_plan(req);
    out.entries.reserve(engine.layer_facts.size() * static_cast<std::size_t>(req.groups_per_layer));

    for (const auto& lf : engine.layer_facts) {
        RoutedDecodePath routed = RoutedDecodePath::legacy_passthrough;
        int routed_threads = 0;
        bool routed_use_lds = false;
        bool nvfp4_tail_required = false;

        const bool is_nv_pair = qwen4_detail::is_nvfp4_type(lf.gate_up_type) &&
                                qwen4_detail::is_nvfp4_type(lf.down_type);

        if (req.force_legacy || engine.legacy_routes) {
            routed = RoutedDecodePath::legacy_passthrough;
        } else if (is_nv_pair && engine.provider_nvfp4_routed_decode &&
                   decode_plan_detail::has_valid_nvfp4_tail(lf) && !req.strided) {
            // Non-shadowed nvfp4_tc_sm120 selection: checked before expert_mode == 8 subwarp.
            if (req.allow_nvfp4_tc_sm120 && req.rows >= req.nvfp4_tc_min_rows) {
                routed = RoutedDecodePath::nvfp4_tc_sm120;
                routed_threads = 256;
                routed_use_lds = true;
                nvfp4_tail_required = true;
            } else if (engine.expert_mode == 8) {
                routed = RoutedDecodePath::nvfp4_subwarp_m8;
                routed_threads = 256;
                routed_use_lds = true;
                nvfp4_tail_required = true;
            }
        } else if (qwen4_detail::is_kquant_pair(lf.gate_up_type, lf.down_type)) {
            if (engine.expert_mode == 8) {
                routed = RoutedDecodePath::fused_gu_m8;
                routed_threads = engine.nt512 ? 512 : 256;
                routed_use_lds = true;
            } else if (engine.expert_mode == 4) {
                routed = RoutedDecodePath::split_m4;
                routed_threads = 256;
                routed_use_lds = true;
            } else if (engine.expert_mode == 0) {
                routed = RoutedDecodePath::split_m0;
                routed_threads = 256;
                routed_use_lds = false;
            }
        }

        for (int g = 0; g < req.groups_per_layer; ++g) {
            LayerDecodePlan entry{};
            entry.layer_index = lf.layer_index;
            entry.group_index = g;
            entry.routed = routed;
            entry.routed_threads = routed_threads;
            entry.routed_use_lds = routed_use_lds;
            entry.nvfp4_tail_required = nvfp4_tail_required;
            entry.hc_path = hc_path;
            entry.hc_writes_q8 = hc_writes_q8;
            entry.sh_q8_reuse = sh_q8_reuse;
            entry.qsa_path = qsa_path;
            out.entries.push_back(entry);
        }
    }

    return out;
}

} // namespace strata::execution

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
