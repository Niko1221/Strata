// SPDX-License-Identifier: MIT
// include/strata/prefill/moe_runner.hpp - Value-typed, stateless MoE prefill expert runner seam.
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

namespace strata::prefill {

struct MoeLaunchOptions {
    execution::PrefillExpertKind kind = execution::PrefillExpertKind::fallback_reference;
    bool want_dm16 = false;
    bool row_scale = false;
    bool wide_batch = false;
    int max_batch = 128;
    const void* p1a_x16 = nullptr;
    std::size_t p1a_h_bytes = 0;
    const float* down_rot_signs = nullptr;
};

struct MoeLaunchResult {
    bool ok = false;
    bool dm_is_f16 = false;
    bool p1a_used = false;
    int batches_run = 0;
};

struct MoeBatchView {
    int e0 = 0;
    int e1 = 0;
    const std::uint8_t* const* blobs = nullptr;
};

struct MoeGeomView {
    int gu_type = -1;
    int d_type = -1;
    int gu_row = 0;
    int d_row = 0;
    std::size_t up_off = 0;
    std::size_t down_off = 0;
};

struct MoeExpertAdapter {
    void* ctx = nullptr;
    bool (*quantize_act)(void* ctx, const float* x_fp32, std::int64_t x_rows, std::int64_t x_cols,
                         void* xa, void* stream) = nullptr;
    MoeLaunchResult (*run_batch)(void* ctx, const MoeLaunchOptions& opts, const MoeGeomView& geom,
                                 const MoeBatchView& batch, int n_expert, std::int64_t n_rows,
                                 const void* scratch, const void* xa, const std::int32_t* src,
                                 void* ha, float* dm, void* stream) = nullptr;
};

namespace moe_runner_detail {

inline bool valid_expert_kind(execution::PrefillExpertKind k) noexcept {
    switch (k) {
    case execution::PrefillExpertKind::fallback_reference:
    case execution::PrefillExpertKind::fused_int8:
    case execution::PrefillExpertKind::mxfp8_tc:
    case execution::PrefillExpertKind::nvfp4_w4a4_tc:
        return true;
    }
    return false;
}

inline int clamp_batch_size(int requested, bool wide_batch) noexcept {
    const int cap = wide_batch ? 256 : 128;
    const int lo = requested < 1 ? 1 : requested;
    return lo > cap ? cap : lo;
}

} // namespace moe_runner_detail

inline MoeLaunchResult run_moe_experts(const MoeExpertAdapter& adapter,
                                       const MoeLaunchOptions& opts,
                                       const MoeGeomView& geom,
                                       int n_expert,
                                       const std::uint8_t* const* expert_blobs,
                                       std::int64_t n_rows,
                                       const float* x_fp32,
                                       std::int64_t x_rows,
                                       std::int64_t x_cols,
                                       const void* scratch,
                                       void* xa,
                                       const std::int32_t* src,
                                       void* ha,
                                       float* dm,
                                       void* stream) noexcept {
    MoeLaunchResult out{};
    if (adapter.run_batch == nullptr) return out;
    if (!moe_runner_detail::valid_expert_kind(opts.kind)) return out;
    if (n_expert < 0 || n_rows < 0 || x_rows < 0 || x_cols < 0) return out;
    if (n_expert > 0 && expert_blobs == nullptr) return out;
    if (opts.max_batch <= 0) return out;

    if (x_fp32 != nullptr && x_rows > 0 && adapter.quantize_act != nullptr) {
        if (!adapter.quantize_act(adapter.ctx, x_fp32, x_rows, x_cols, xa, stream)) {
            return out;
        }
    }

    if (n_expert == 0) {
        out.ok = true;
        return out;
    }

    const int batch_size = moe_runner_detail::clamp_batch_size(opts.max_batch, opts.wide_batch);
    bool all_f16 = opts.want_dm16;
    bool all_p1a = true;
    int batches_run = 0;

    for (int e0 = 0; e0 < n_expert; e0 += batch_size) {
        const int rem = n_expert - e0;
        const int e1 = e0 + (rem < batch_size ? rem : batch_size);
        const MoeBatchView view{e0, e1, expert_blobs + e0};
        const MoeLaunchResult br =
            adapter.run_batch(adapter.ctx, opts, geom, view, n_expert, n_rows, scratch, xa, src, ha, dm, stream);
        if (!br.ok) {
            return MoeLaunchResult{false, false, false, batches_run};
        }
        ++batches_run;
        all_f16 = all_f16 && br.dm_is_f16;
        all_p1a = all_p1a && br.p1a_used;
    }

    out.ok = true;
    out.dm_is_f16 = all_f16;
    out.p1a_used = all_p1a;
    out.batches_run = batches_run;
    return out;
}

inline execution::PrefillExpertKind classify_prefill_expert_kind(bool fp4_nat,
                                                                 bool fp8_nat,
                                                                 bool fused_nat) noexcept {
    if (fp4_nat) return execution::PrefillExpertKind::nvfp4_w4a4_tc;
    if (fp8_nat) return execution::PrefillExpertKind::mxfp8_tc;
    if (fused_nat) return execution::PrefillExpertKind::fused_int8;
    return execution::PrefillExpertKind::fallback_reference;
}

inline int select_moe_batch_limit(int requested_batch, int default_batch, int max_room,
                                  bool allow_wide) noexcept {
    const int n = (requested_batch > 0)
        ? ((requested_batch < max_room) ? requested_batch : max_room)
        : default_batch;
    if (allow_wide && n > default_batch) return n;
    return (n < default_batch) ? n : default_batch;
}

} // namespace strata::prefill

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
