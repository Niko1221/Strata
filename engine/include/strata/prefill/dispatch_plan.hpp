// SPDX-License-Identifier: MIT
// include/strata/prefill/dispatch_plan.hpp - Pure C++17 prefill kernel dispatch planner.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header: zero GPU headers, zero std::getenv, zero virtual dispatch,
// zero mutable global or thread_local state.
#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include "strata/execution/qwen4_engine.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::prefill {

enum class PrefillExecMode : std::uint8_t {
    long_chunk = 0,
    fz_staged = 1,
    suffix_batch = 2,
    layer_major = 3,
};

enum class GdnKernelPath : std::uint8_t {
    cols = 0,
    tc_split = 1,
    inline_tc = 2,
    double_stage = 3,
};

enum class QsaAttnPath : std::uint8_t {
    reference = 0,
    i8_v3 = 1,
    int8_staged = 2,
    int8_tr = 3,
    int8_v4 = 4,
    int8_union = 5,
    int8_staged_gated = 6,
    int8_tr_gated = 7,
    int8_v4_gated = 8,
};

struct ChunkDispatchRequest {
    const execution::CompiledEngine* engine = nullptr;
    PrefillExecMode mode = PrefillExecMode::long_chunk;
    int cc = 0;
    int sms = 0;
    int cudart_version = 0;
    std::size_t optin_smem_bytes = 0;
    bool single_gpu = true;
    bool emulated = false;
    bool gdn_qkv_y_disjoint = false;
    bool q4_opt = false;
    bool gdn_tc_requested = false;
    int gdn_convl2_mode = 0;
    int gdn_tc_np = 0;
    int gdn_tc_tiles = 0;
    std::int64_t chunk_tokens = 0;
    bool kv_is_int8 = false;
    bool qsa_gated = false;
    bool qsa_try_union = false;
    bool qsa_int8_staged_requested = false;
    int qsa_tr_mode = 0;
    int qsa_p2_mode = 0;
    int qsa_cap = 0;
    int qsa_page_size = 0;
    int qsa_kv_heads = 0;
    bool allow_dm16 = false;
    bool allow_r16 = false;
    bool allow_fuse_combine_write = false;
    bool allow_fp4_row_scale = false;
    bool allow_fp4_wide_batch = false;
};

struct PlanDiagnostic {
    int layer_index = -1;
    const char* code = "";
    const char* message = "";
};

struct LayerDispatchPlan {
    int layer_index = 0;
    execution::PrefillExpertKind moe_kind = execution::PrefillExpertKind::fallback_reference;
    bool moe_dm16 = false;
    bool moe_row_scale = false;
    bool moe_wide_batch = false;
    int moe_max_batch = 128;
    GdnKernelPath gdn_path = GdnKernelPath::cols;
    QsaAttnPath qsa_attn_path = QsaAttnPath::reference;
    bool hc_r16 = false;
    bool hc_fuse_combine_write = false;
    bool hc_fuse_inject = false;
    bool dense_fp4_enabled = false;
};

struct PrefillDispatchPlan {
    bool valid = false;
    const char* error = "";
    std::vector<LayerDispatchPlan> layers{};
    std::vector<PlanDiagnostic> diagnostics{};
};

namespace dispatch_detail {

inline GdnKernelPath select_gdn_path(const ChunkDispatchRequest& req) noexcept {
    const bool tc_shape_ok = req.gdn_tc_requested && req.gdn_convl2_mode == 2 &&
                             req.gdn_tc_np == 3 && req.gdn_tc_tiles == 4 &&
                             req.chunk_tokens >= 2048 && req.chunk_tokens <= 32768;
    if (!req.emulated && req.cc >= 120 && req.cudart_version >= 13000 &&
        req.optin_smem_bytes >= 100464 && req.gdn_qkv_y_disjoint && tc_shape_ok) {
        return GdnKernelPath::double_stage;
    }
    if (!req.emulated && req.cc >= 120 && req.cudart_version >= 13000 && tc_shape_ok) {
        return GdnKernelPath::inline_tc;
    }
    if (req.gdn_tc_requested && req.cc >= 80 && req.chunk_tokens >= 512) {
        return GdnKernelPath::tc_split;
    }
    return GdnKernelPath::cols;
}

inline QsaAttnPath select_qsa_attn_path(const ChunkDispatchRequest& req) noexcept {
    if (!req.kv_is_int8) return QsaAttnPath::reference;
    if (req.qsa_try_union) return QsaAttnPath::int8_union;
    if (req.qsa_p2_mode >= 3) {
        return req.qsa_gated ? QsaAttnPath::int8_v4_gated : QsaAttnPath::int8_v4;
    }
    if (req.q4_opt && req.qsa_int8_staged_requested && req.optin_smem_bytes >= 49152 && req.cc >= 80) {
        return req.qsa_gated ? QsaAttnPath::int8_staged_gated : QsaAttnPath::int8_staged;
    }
    if (req.qsa_tr_mode > 0 && req.cc >= 80) {
        return req.qsa_gated ? QsaAttnPath::int8_tr_gated : QsaAttnPath::int8_tr;
    }
    return QsaAttnPath::i8_v3;
}

} // namespace dispatch_detail

inline PrefillDispatchPlan plan_prefill_dispatch(const ChunkDispatchRequest& req) {
    PrefillDispatchPlan plan{};
    if (req.engine == nullptr || !req.engine->ok()) {
        plan.valid = false;
        plan.error = "compiled engine is null or invalid";
        return plan;
    }
    if (req.chunk_tokens <= 0) {
        plan.valid = false;
        plan.error = "chunk_tokens must be positive";
        return plan;
    }

    const GdnKernelPath gdn_path = dispatch_detail::select_gdn_path(req);
    const QsaAttnPath qsa_path = dispatch_detail::select_qsa_attn_path(req);
    if (req.kv_is_int8 && !req.qsa_try_union && req.qsa_p2_mode < 3 && req.qsa_int8_staged_requested &&
        (!req.q4_opt || req.optin_smem_bytes < 49152 || req.cc < 80)) {
        plan.diagnostics.push_back(
            {-1, "qsa_staged_ineligible", "qsa int8_staged requires q4_opt, cc >= 80, and optin_smem_bytes >= 49152"});
    }

    const bool mode_allows_dm16 = (req.mode == PrefillExecMode::long_chunk);
    const bool dense_fp4 = req.engine->frozen.dense_fp4_enabled;

    plan.layers.reserve(req.engine->prefill_layers.size());
    for (const auto& pp : req.engine->prefill_layers) {
        LayerDispatchPlan lp{};
        lp.layer_index = pp.layer_index;
        lp.moe_kind = pp.kind;

        // Defense in depth: never dispatch mxf4nvf4 W4A4 on sm_100 or emulated devices.
        if (lp.moe_kind == execution::PrefillExpertKind::nvfp4_w4a4_tc && (req.cc == 100 || req.emulated)) {
            lp.moe_kind = req.engine->provider_nvfp4_prefill_w4a8
                              ? execution::PrefillExpertKind::fused_int8
                              : execution::PrefillExpertKind::fallback_reference;
            plan.diagnostics.push_back(
                {pp.layer_index, "sm100_w4a4_rejected",
                 "W4A4 mxf4nvf4 is disallowed on sm_100 or emulated devices; downgraded"});
        }

        lp.moe_dm16 = req.allow_dm16 && mode_allows_dm16;
        // q4_lite has 256 experts and fused::kMaxBatch == 256; never cap NVFP4 down to 128.
        lp.moe_wide_batch = req.allow_fp4_wide_batch &&
                            (lp.moe_kind == execution::PrefillExpertKind::nvfp4_w4a4_tc);
        lp.moe_max_batch = (lp.moe_kind == execution::PrefillExpertKind::nvfp4_w4a4_tc)
                               ? 256
                               : (lp.moe_wide_batch ? 256 : 128);
        lp.moe_row_scale = req.allow_fp4_row_scale &&
                           (lp.moe_kind == execution::PrefillExpertKind::nvfp4_w4a4_tc);
        lp.gdn_path = gdn_path;
        lp.qsa_attn_path = qsa_path;
        lp.hc_r16 = req.allow_r16;
        lp.hc_fuse_combine_write = req.allow_fuse_combine_write && req.chunk_tokens >= 64;
        lp.hc_fuse_inject = lp.hc_fuse_combine_write;
        lp.dense_fp4_enabled = dense_fp4;
        plan.layers.push_back(lp);
    }

    plan.valid = true;
    plan.error = "";
    return plan;
}

} // namespace strata::prefill

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
