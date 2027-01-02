// SPDX-License-Identifier: MIT
// include/strata/execution/qwen4_engine.hpp - Minimalist 3-entry-point execution seam for Qwen4 + NVFP4.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header: zero GPU headers, zero virtual dispatch, zero getenv/setenv.
// Collapses split-brain startup planning into one immutable CompiledEngine value that feeds
// both decode window preparation and O(1) prefill layer binding.
#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include "strata/backends/provider.hpp"
#include "strata/execution/engine_builder.hpp"
#include "strata/models/types.hpp"
#include "strata/quant/nvfp4_math.hpp"
#include "strata/quant/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string_view>
#include <vector>

namespace strata::execution {

template <typename T>
struct Slice {
    const T* ptr = nullptr;
    std::size_t count = 0;

    constexpr const T* data() const noexcept { return ptr; }
    constexpr std::size_t size() const noexcept { return count; }
    constexpr bool empty() const noexcept { return count == 0; }
    constexpr const T& operator[](std::size_t i) const noexcept { return ptr[i]; }
    constexpr const T* begin() const noexcept { return ptr; }
    constexpr const T* end() const noexcept { return ptr + count; }
};

struct SettingKV {
    std::string_view name{};
    std::string_view value{};
};

struct LayerWeightFact {
    int layer_index = 0;
    int gate_up_type = -1;
    int down_type = -1;
    int gu_row_bytes = 0;
    int down_row_bytes = 0;
    std::size_t up_off = 0;
    std::size_t down_off = 0;
    std::size_t tail_off = 0;
    std::size_t blob_bytes = 0;
    quant::Nvfp4ScaleLayout scale_layout = quant::Nvfp4ScaleLayout::none;
    quant::CalibrationState calibration_state = quant::CalibrationState::not_required;
    bool sensitive_tensor_nvfp4 = false;
    bool had_gu = false;
    bool had_down = false;
    bool had_block = false;
    bool fused_int8_supported = false;
    bool fp8_mxf_supported = false;
    bool h11p_supported = false;
};

struct EngineSpec {
    Slice<SettingKV> settings{};
    const backends::ProviderContract* provider = nullptr;
    models::ModelFamilyDescriptor model{};
    ExecutionContract contract{};
    SchedulerConfig scheduler{};
    Slice<LayerWeightFact> layers{};
    bool native_pack = false;
    bool fp4_tc_runnable = false;
    int expert_mode = 0;
    bool explicit_expert_mode = false;
    bool legacy_routes = false;
    bool nt512 = false;
    std::uint64_t free_bytes = 0;
    std::uint64_t reserve_bytes = 0;
    bool has_moe_geometry = false;
    int moe_top_k = 0;
    int moe_hidden_dim = 0;
    int moe_intermediate_dim = 0;
    int moe_num_experts = 0;
    std::optional<ExecutionCapabilities> capabilities;
    backends::OptimizationTier required_tier = backends::OptimizationTier::portable;
    backends::OperationMask required_ops = backends::kAllOperationMask;
};

enum class PrefillExpertKind : std::uint8_t {
    fallback_reference = 0,
    fused_int8 = 1,
    mxfp8_tc = 2,
    nvfp4_w4a4_tc = 3,
};

enum class RoutedPathKind : std::uint8_t {
    legacy_passthrough = 0,
    fused_gu_m8 = 1,
    split_m0 = 2,
    split_m4 = 3,
    turing_m4_d0 = 4,
    nvfp4_subwarp_m8 = 5,
};

struct PrefillLayerPlan {
    int layer_index = 0;
    PrefillExpertKind kind = PrefillExpertKind::fallback_reference;
    int gate_up_type = -1;
    int down_type = -1;
    bool has_nvfp4 = false;
    bool calibrated_w4a4 = false;
    bool requires_scale_tail = false;
    std::size_t tail_off = 0;
    bool use_wide_batch = false;
};

struct RoutedDispatch {
    RoutedPathKind kind = RoutedPathKind::legacy_passthrough;
    int threads = 0;
    bool use_lds = false;
    bool nvfp4_tail_required = false;
};

struct LayerGroupPlan {
    int layer_index = 0;
    int group_index = 0;
    RoutedDispatch dispatch{};
};

enum class NoticeSeverity : std::uint8_t {
    info = 0,
    warning = 1,
};

struct PlanNotice {
    NoticeSeverity severity = NoticeSeverity::info;
    int layer_index = -1;
    const char* code = "";
    const char* message = "";
};

struct FrozenSettings {
    Nvfp4PrefillPolicy requested_nvfp4_prefill = Nvfp4PrefillPolicy::w4a8;
    bool has_explicit_nvfp4_prefill = false;
    bool dense_fp4_enabled = true;
};

struct CampaignKnobs {
    int q8_tc_exact_v2 = -1;
    int sh_q8_reuse = -1;
    int gdn_pipe_t8 = -1;
    int qsa_split_attn = -1;
    int select_f16_exact = -1;
    int pf_mxfp8_n512 = -1;
    int pf_mxfp8_hcup = -1;
    int nvfp4_dec_sm120 = 0;

    constexpr bool any_override() const noexcept {
        return q8_tc_exact_v2 >= 0 || sh_q8_reuse >= 0 || gdn_pipe_t8 >= 0 ||
               qsa_split_attn >= 0 || select_f16_exact >= 0 || pf_mxfp8_n512 >= 0 ||
               pf_mxfp8_hcup >= 0 || nvfp4_dec_sm120 != 0;
    }
};

struct CompiledEngine {
    bool valid = false;
    BuildError error = BuildError::ok;
    const char* reason = "";
    BuiltExecutionPlan plan{};
    Backend provider_backend = Backend::cpu;
    int provider_hardware_code = 0;
    bool provider_emulated = false;
    bool provider_nvfp4_routed_decode = false;
    bool provider_nvfp4_prefill_w4a8 = false;
    bool provider_nvfp4_prefill_w4a4 = false;
    FrozenSettings frozen{};
    CampaignKnobs knobs{};
    std::vector<PrefillLayerPlan> prefill_layers{};
    std::vector<LayerWeightFact> layer_facts{};
    std::vector<PlanNotice> notices{};
    bool any_nvfp4 = false;
    bool all_layers_have_valid_input_scale = false;
    bool all_layers_calibrated_w4a4 = false;
    bool fp4_tc_runnable = false;
    int expert_mode = 0;
    bool explicit_expert_mode = false;
    bool legacy_routes = false;
    bool nt512 = false;

    constexpr bool ok() const noexcept { return valid && error == BuildError::ok; }
    constexpr explicit operator bool() const noexcept { return ok(); }

    const PrefillLayerPlan* prefill_for(int layer) const noexcept {
        if (layer < 0 || static_cast<std::size_t>(layer) >= prefill_layers.size()) return nullptr;
        return &prefill_layers[static_cast<std::size_t>(layer)];
    }
};

struct DecodeWindowRequest {
    int rows = 0;
    int groups_per_layer = 1;
    bool strided = false;
    bool force_legacy = false;
};

struct DecodeWindowPlan {
    bool valid = false;
    int rows = 0;
    int groups_per_layer = 0;
    std::vector<LayerGroupPlan> entries{}; // Flat [layer * groups_per_layer + group]

    const LayerGroupPlan* at(int layer, int group) const noexcept {
        if (layer < 0 || group < 0 || group >= groups_per_layer) return nullptr;
        const std::size_t idx = static_cast<std::size_t>(layer) * static_cast<std::size_t>(groups_per_layer) +
                                static_cast<std::size_t>(group);
        if (idx >= entries.size()) return nullptr;
        return &entries[idx];
    }
};

struct PrefillSegment {
    std::int64_t offset = 0;
    std::int64_t length = 0;
};

struct PrefillBatchDesc {
    int layer_index = 0;
    const float* hidden = nullptr;
    float* out = nullptr;
    const std::int32_t* expert_ids = nullptr;
    const float* expert_weights = nullptr;
    std::int64_t total_tokens = 0;
    int top_k = 0;
    Slice<PrefillSegment> segments{};
};

using PrefillKernelFn = bool (*)(void* user_ctx, const PrefillLayerPlan& plan, const PrefillBatchDesc& batch);

struct PrefillKernelOps {
    // Indexed directly by PrefillExpertKind [0..3].
    PrefillKernelFn dispatch[4] = {nullptr, nullptr, nullptr, nullptr};
    void* user_ctx = nullptr;
};

struct PrefillLayerExec {
    bool bound = false;
    PrefillLayerPlan plan{};
    PrefillKernelFn fn = nullptr;
    void* user_ctx = nullptr;

    bool run(const PrefillBatchDesc& batch) const {
        if (!bound || fn == nullptr) return false;
        return fn(user_ctx, plan, batch);
    }
};

namespace qwen4_detail {

inline bool is_nvfp4_type(int t) noexcept {
    return t == static_cast<int>(quant::Type::NVFP4);
}

inline bool is_kquant_pair(int gu_type, int down_type) noexcept {
    const auto is_kq = [](int t) noexcept {
        return t == static_cast<int>(quant::Type::Q2_K) ||
               t == static_cast<int>(quant::Type::Q3_K) ||
               t == static_cast<int>(quant::Type::Q4_K) ||
               t == static_cast<int>(quant::Type::Q5_K) ||
               t == static_cast<int>(quant::Type::Q6_K);
    };
    return is_kq(gu_type) && is_kq(down_type);
}

inline FrozenSettings parse_frozen_settings(Slice<SettingKV> settings) noexcept {
    FrozenSettings fs{};
    for (const auto& setting : settings) {
        if (setting.name == "STRATA_PREFILL_NVFP4") {
            if (!setting.value.empty()) {
                fs.has_explicit_nvfp4_prefill = true;
                if (setting.value == "w4a4") {
                    fs.requested_nvfp4_prefill = Nvfp4PrefillPolicy::w4a4;
                } else if (setting.value == "w4a8") {
                    fs.requested_nvfp4_prefill = Nvfp4PrefillPolicy::w4a8;
                } else {
                    fs.requested_nvfp4_prefill = Nvfp4PrefillPolicy::fp16_reference;
                }
            }
        } else if (setting.name == "STRATA_PF_DENSE_FP4") {
            if (setting.value == "0") {
                fs.dense_fp4_enabled = false;
            } else if (!setting.value.empty()) {
                fs.dense_fp4_enabled = true;
            }
        }
    }
    return fs;
}

inline CompiledEngine fail_engine(BuildError err, const char* reason) {
    CompiledEngine ce{};
    ce.valid = false;
    ce.error = err;
    ce.reason = reason;
    return ce;
}

} // namespace qwen4_detail

// Entry point 1: validate provider, model, settings, and every layer once into an immutable CompiledEngine.
inline CompiledEngine compile_engine(const EngineSpec& spec) {
    if (spec.provider == nullptr || !spec.provider->consistent()) {
        return qwen4_detail::fail_engine(BuildError::backend_mismatch, "provider contract is inconsistent");
    }
    const backends::ProviderContract& provider = *spec.provider;
    // Consistency checks the declaration itself. Even a plain Q4 pack needs
    // every operation in the Qwen4 graph, independently of NVFP4 support.
    if (spec.model.id == models::FamilyId::qwen4_moe) {
        using Op = backends::OperationKind;
        for (const auto op : {Op::moe, Op::projection, Op::recurrence, Op::attention, Op::lm_head, Op::norms_rope}) {
            if (!provider.supports(op))
                return qwen4_detail::fail_engine(BuildError::backend_mismatch, "provider lacks a required Qwen4 operation");
        }
    }

    const FrozenSettings frozen = qwen4_detail::parse_frozen_settings(spec.settings);

    bool any_nvfp4 = false;
    bool all_tail_ok = true;
    bool all_cal_ok = true;
    bool any_invalid_cal = false;
    bool any_sensitive_nvfp4 = false;
    int first_nv_gu = -1;
    int first_nv_dn = -1;

    for (const auto& lf : spec.layers) {
        if (lf.sensitive_tensor_nvfp4) {
            any_sensitive_nvfp4 = true;
            break;
        }
        const bool gu_nv = qwen4_detail::is_nvfp4_type(lf.gate_up_type);
        const bool dn_nv = qwen4_detail::is_nvfp4_type(lf.down_type);
        if (gu_nv || dn_nv) {
            if (!any_nvfp4) {
                any_nvfp4 = true;
                first_nv_gu = lf.gate_up_type;
                first_nv_dn = lf.down_type;
            }
            if (lf.scale_layout != quant::Nvfp4ScaleLayout::blob_tail_16b ||
                lf.tail_off == 0 ||
                lf.blob_bytes < lf.tail_off + quant::Nvfp4ScaleTail::kBytes) {
                all_tail_ok = false;
            }
            if (lf.calibration_state == quant::CalibrationState::invalid) {
                any_invalid_cal = true;
            }
            if (lf.calibration_state != quant::CalibrationState::valid) {
                all_cal_ok = false;
            }
        }
    }

    if (any_sensitive_nvfp4) {
        return qwen4_detail::fail_engine(BuildError::sensitive_tensor_nvfp4,
                                         "sensitive tensor must not be quantized to NVFP4");
    }

    if (any_nvfp4) {
        if (spec.model.id != models::FamilyId::unknown && !spec.model.supports_nvfp4) {
            return qwen4_detail::fail_engine(BuildError::invalid_nvfp4_contract,
                                             "model family does not support NVFP4");
        }
        if (!provider.supports_nvfp4_routed_decode()) {
            return qwen4_detail::fail_engine(BuildError::backend_unsupported_nvfp4,
                                             "backend provider does not support NVFP4 routed decode");
        }
        if (any_invalid_cal) {
            return qwen4_detail::fail_engine(BuildError::invalid_nvfp4_contract,
                                             "invalid non-finite or non-positive NVFP4 input_scale");
        }
        if (!all_tail_ok) {
            return qwen4_detail::fail_engine(BuildError::invalid_nvfp4_contract,
                                             "NVFP4 routed expert layer missing valid 16-byte global scale tail");
        }
    }

    SchedulerConfig sched = spec.scheduler;
    if (sched.reported_device_code == 0 && provider.profile.hardware_code != 0) {
        sched.reported_device_code = provider.profile.hardware_code;
    }

    EngineBuilder builder;
    if (spec.capabilities) builder.with_capabilities(*spec.capabilities);
    builder.with_provider(provider, spec.required_tier, spec.required_ops)
           .with_contract(spec.contract)
           .with_scheduler(sched)
           .with_free_bytes(spec.free_bytes, spec.reserve_bytes);

    if (spec.model.id != models::FamilyId::unknown) {
        builder.with_model(spec.model);
    }

    const int top_k = spec.has_moe_geometry ? spec.moe_top_k : spec.model.moe.top_k;
    const int hidden = spec.has_moe_geometry ? spec.moe_hidden_dim : spec.model.moe.hidden_dim;
    const int inter = spec.has_moe_geometry ? spec.moe_intermediate_dim : spec.model.moe.intermediate_dim;
    const int n_exp = spec.has_moe_geometry ? spec.moe_num_experts : spec.model.moe.num_experts;

    if (any_nvfp4 || spec.has_moe_geometry) {
        operations::MoEBlockDesc moe_desc{};
        moe_desc.rows = spec.contract.acceptance.max_verify_rows;
        moe_desc.geometry = operations::Geometry{top_k, hidden, inter};
        moe_desc.gate_up_type = any_nvfp4 ? first_nv_gu : (spec.layers.empty() ? 0 : spec.layers[0].gate_up_type);
        moe_desc.down_type = any_nvfp4 ? first_nv_dn : (spec.layers.empty() ? 0 : spec.layers[0].down_type);
        moe_desc.num_experts = n_exp;
        moe_desc.shared = operations::SharedExpert{true, true, 0, 0, 0};
        moe_desc.all_resident = sched.placement_facts.eligible();
        moe_desc.contract = spec.contract.numerical;
        builder.with_moe(moe_desc);
    }

    if (any_nvfp4) {
        Nvfp4WeightConfig nv_cfg{};
        nv_cfg.enabled = true;
        nv_cfg.gate_up_type = first_nv_gu;
        nv_cfg.down_type = first_nv_dn;
        nv_cfg.has_scale_tail = all_tail_ok;
        nv_cfg.has_input_scale = all_cal_ok;
        nv_cfg.input_scale_valid = !any_invalid_cal;
        nv_cfg.fp4_tc_available = spec.fp4_tc_runnable && provider.supports_nvfp4_prefill_w4a4();
        nv_cfg.requested_prefill = frozen.requested_nvfp4_prefill;
        builder.with_nvfp4(nv_cfg);
    }

    const BuildResult built = builder.build();
    if (!built) {
        return qwen4_detail::fail_engine(built.error, built.reason);
    }

    CompiledEngine out{};
    out.valid = true;
    out.error = BuildError::ok;
    out.plan = built.plan;
    out.provider_backend = provider.backend;
    out.provider_hardware_code = provider.profile.hardware_code;
    out.provider_emulated = provider.profile.emulated;
    out.provider_nvfp4_routed_decode = provider.supports_nvfp4_routed_decode();
    out.provider_nvfp4_prefill_w4a8 = provider.supports_nvfp4_prefill_w4a8();
    out.provider_nvfp4_prefill_w4a4 = provider.supports_nvfp4_prefill_w4a4();
    out.frozen = frozen;
    out.any_nvfp4 = any_nvfp4;
    out.fp4_tc_runnable = spec.fp4_tc_runnable;
    out.expert_mode = spec.expert_mode;
    out.explicit_expert_mode = spec.explicit_expert_mode;
    out.legacy_routes = spec.legacy_routes;
    out.nt512 = spec.nt512;

    const bool provider_w4a4 = out.provider_nvfp4_prefill_w4a4 && spec.fp4_tc_runnable;
    const bool provider_w4a8 = out.provider_nvfp4_prefill_w4a8;

    out.layer_facts.reserve(spec.layers.size());
    out.prefill_layers.reserve(spec.layers.size());

    int nvfp4_layer_count = 0;
    int calibrated_w4a4_layers = 0;

    for (const auto& lf : spec.layers) {
        out.layer_facts.push_back(lf);
        PrefillLayerPlan pp{};
        pp.layer_index = lf.layer_index;
        pp.gate_up_type = lf.gate_up_type;
        pp.down_type = lf.down_type;
        const bool gu_nv = qwen4_detail::is_nvfp4_type(lf.gate_up_type);
        const bool dn_nv = qwen4_detail::is_nvfp4_type(lf.down_type);
        pp.has_nvfp4 = gu_nv || dn_nv;
        pp.requires_scale_tail = pp.has_nvfp4;
        pp.tail_off = lf.tail_off;

        if (pp.has_nvfp4) {
            ++nvfp4_layer_count;
            const bool pair_nv = gu_nv && dn_nv;
            const bool no_had = !lf.had_gu && !lf.had_down;
            const bool layer_cal = (lf.calibration_state == quant::CalibrationState::valid);
            const bool can_layer_w4a4 = pair_nv && no_had && layer_cal && provider_w4a4 &&
                                        frozen.requested_nvfp4_prefill == Nvfp4PrefillPolicy::w4a4;

            if (can_layer_w4a4) {
                pp.kind = PrefillExpertKind::nvfp4_w4a4_tc;
                pp.calibrated_w4a4 = true;
                ++calibrated_w4a4_layers;
            } else if (frozen.requested_nvfp4_prefill == Nvfp4PrefillPolicy::fp16_reference) {
                pp.kind = PrefillExpertKind::fallback_reference;
                out.notices.push_back({NoticeSeverity::info, lf.layer_index, "nvfp4_fp16_ref",
                                       "NVFP4 prefill explicitly set to fallback reference"});
            } else if (provider_w4a8 && lf.fused_int8_supported) {
                pp.kind = PrefillExpertKind::fused_int8;
                if (frozen.requested_nvfp4_prefill == Nvfp4PrefillPolicy::w4a4) {
                    const char* why = !layer_cal
                                          ? "missing calibrated input_scale; downgraded to W4A8"
                                          : (!provider_w4a4
                                                 ? "backend lacks non-emulated mxf4nvf4 W4A4; downgraded to W4A8"
                                                 : "Hadamard-folded or mixed NVFP4 layer; downgraded to W4A8");
                    out.notices.push_back({NoticeSeverity::warning, lf.layer_index, "nvfp4_w4a4_degraded", why});
                }
            } else {
                pp.kind = PrefillExpertKind::fallback_reference;
                out.notices.push_back({NoticeSeverity::warning, lf.layer_index, "nvfp4_fallback_ref",
                                       "backend lacks routed W4A8 prefill; using fallback reference"});
            }
        } else if (lf.fp8_mxf_supported) {
            pp.kind = PrefillExpertKind::mxfp8_tc;
        } else if (lf.fused_int8_supported) {
            pp.kind = PrefillExpertKind::fused_int8;
            pp.use_wide_batch = true;
        } else {
            pp.kind = PrefillExpertKind::fallback_reference;
        }

        out.prefill_layers.push_back(pp);
    }

    out.all_layers_have_valid_input_scale = (nvfp4_layer_count > 0 && all_cal_ok);
    out.all_layers_calibrated_w4a4 = (nvfp4_layer_count > 0 && calibrated_w4a4_layers == nvfp4_layer_count);
    return out;
}

// Entry point 2: emit flat [layer * groups + group] decode routing plan.
inline DecodeWindowPlan prepare_decode_window(const CompiledEngine& engine, const DecodeWindowRequest& req) {
    DecodeWindowPlan plan{};
    if (!engine.ok() || req.rows <= 0 || req.groups_per_layer <= 0) {
        return plan;
    }
    if (req.rows > engine.plan.effective_window_rows) {
        return plan;
    }

    plan.valid = true;
    plan.rows = req.rows;
    plan.groups_per_layer = req.groups_per_layer;
    plan.entries.reserve(engine.layer_facts.size() * static_cast<std::size_t>(req.groups_per_layer));

    const bool provider_nv_decode = engine.provider_nvfp4_routed_decode;

    for (const auto& lf : engine.layer_facts) {
        RoutedDispatch d{};
        const bool is_nv_pair = qwen4_detail::is_nvfp4_type(lf.gate_up_type) &&
                                qwen4_detail::is_nvfp4_type(lf.down_type);

        if (req.force_legacy || engine.legacy_routes) {
            d.kind = RoutedPathKind::legacy_passthrough;
        } else if (is_nv_pair && provider_nv_decode &&
                   lf.scale_layout == quant::Nvfp4ScaleLayout::blob_tail_16b &&
                   lf.tail_off != 0 &&
                   engine.expert_mode == 8 &&
                   !req.strided) {
            d.kind = RoutedPathKind::nvfp4_subwarp_m8;
            d.threads = 256;
            d.use_lds = true;
            d.nvfp4_tail_required = true;
        } else if (qwen4_detail::is_kquant_pair(lf.gate_up_type, lf.down_type)) {
            if (engine.expert_mode == 8) {
                d.kind = RoutedPathKind::fused_gu_m8;
                d.threads = engine.nt512 ? 512 : 256;
                d.use_lds = true;
            } else if (engine.expert_mode == 4) {
                d.kind = RoutedPathKind::split_m4;
                d.threads = 256;
                d.use_lds = true;
            } else if (engine.expert_mode == 0) {
                d.kind = RoutedPathKind::split_m0;
                d.threads = 256;
                d.use_lds = false;
            } else {
                d.kind = RoutedPathKind::legacy_passthrough;
            }
        } else {
            d.kind = RoutedPathKind::legacy_passthrough;
        }

        for (int g = 0; g < req.groups_per_layer; ++g) {
            plan.entries.push_back({lf.layer_index, g, d});
        }
    }

    return plan;
}

// Entry point 3: O(1) POD binding of one prefill layer plan to concrete kernel function pointers.
inline PrefillLayerExec bind_prefill_layer(const CompiledEngine& engine, int layer, const PrefillKernelOps& ops) {
    PrefillLayerExec exec{};
    const PrefillLayerPlan* pp = engine.prefill_for(layer);
    if (!engine.ok() || pp == nullptr) return exec;
    const std::size_t k = static_cast<std::size_t>(pp->kind);
    if (k >= 4 || ops.dispatch[k] == nullptr) return exec;
    exec.bound = true;
    exec.plan = *pp;
    exec.fn = ops.dispatch[k];
    exec.user_ctx = ops.user_ctx;
    return exec;
}

} // namespace strata::execution

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
