#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

// Portable execution planning builder wiring #10198 execution contracts,
// scheduler admission/window policy, memory placement, and MoE descriptors
// into a validated ExecutionPlan without any GPU backend dependency.

#include "strata/backends/provider.hpp"
#include "strata/execution/capabilities.hpp"
#include "strata/execution/execution_capabilities.hpp"
#include "strata/execution/numerical_contract.hpp"
#include "strata/execution/plan.hpp"
#include "strata/execution/runtime_policy.hpp"
#include "strata/memory/kv_format.hpp"
#include "strata/memory/placement.hpp"
#include "strata/models/types.hpp"
#include "strata/operations/moe_block.hpp"
#include "strata/operations/prefill.hpp"
#include "strata/operations/prefill_schedule.hpp"
#include "strata/operations/prepared_prefill.hpp"
#include "strata/operations/selector.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#include "strata/quant/nvfp4_recipe.hpp"
#include "strata/scheduler/admission.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::execution {

enum class EvidenceKind : std::uint8_t {
    none = 0,
    bitwise_parity = 1,
    bounded_drift_gate = 2,
};

struct AcceptancePolicy {
    Acceptance mode = Acceptance::greedy;
    int max_verify_rows = 16;
    int max_slots = 1;
    bool indexed_slots = false;
    Precision residual_precision = Precision::fp32;
    std::int64_t fixed_chunk = 0;

    constexpr bool valid() const noexcept {
        return mode == Acceptance::greedy && max_verify_rows > 0 && max_slots >= 1 &&
               residual_precision == Precision::fp32;
    }
};

struct ExecutionContract {
    NumericalContract numerical{};
    AcceptancePolicy acceptance{};
    EvidenceKind evidence_required = EvidenceKind::none;
    BoundedDrift drift_limits{};
    std::optional<ExecutionFeatures> features;

    constexpr bool evidence_satisfied() const noexcept {
        switch (numerical.quality) {
        case Quality::unchecked:
            return true;
        case Quality::bitwise:
            return evidence_required == EvidenceKind::bitwise_parity;
        case Quality::bounded_drift:
            return evidence_required == EvidenceKind::bounded_drift_gate && drift_limits.valid();
        }
        return false;
    }

    constexpr bool accepts(Backend backend, bool all_resident) const noexcept {
        if (!acceptance.valid() || !evidence_satisfied()) return false;
        if (numerical.quality == Quality::bounded_drift) {
            const auto expected = all_resident ? Placement::all_gpu : Placement::hybrid;
            if (!numerical.reference && numerical.profile.placement == Placement::unspecified) {
                return !numerical.profile.placement_id && numerical.profile.backend == backend;
            }
            return numerical.profile.backend == backend && numerical.profile.placement == expected &&
                   (!numerical.reference || numerical.profile.placement_id != 0);
        }
        return numerical.accepts(backend, all_resident);
    }
};

struct DrafterPolicy {
    using Kind = DrafterKind;
    Kind kind = Kind::none;
    int max_draft_tokens = 0;
    SpecPolicy spec{};

    bool valid() const noexcept {
        if (kind == Kind::none) return max_draft_tokens == 0 && spec.valid();
        return max_draft_tokens > 0 && max_draft_tokens <= 64 && spec.valid();
    }
};

struct SchedulerConfig {
    DrafterPolicy drafter{};
    memory::Placement placement_facts{};
    memory::PlacementPolicy memory_policy{};
    operations::SelectorOp selector{};
    operations::PrefillOp prefill{};
    operations::PreparedPrefill prepared{};
    operations::PrefillSchedule schedule{};
    scheduler::AdmissionPlan admission{};
    BackendCapabilities backend_caps{};
    ExecutionBudget budget{};
    bool dense_off = false;
    bool paired_q8 = false;
    int window_cap = 0;
    bool has_device_caps = false;
    DeviceLimits device_limits{};
    int reported_device_code = 0;
    bool unified_memory = false;
};

enum class Nvfp4DecodePath : std::uint8_t {
    none = 0,
    w4a8_dp4a = 1, // Lossless W4A8 sub-warp/DP4A (mxf4nvf4 MoE decode was falsified in PR #9314)
};

enum class Nvfp4PrefillPolicy : std::uint8_t {
    none = 0,
    w4a8 = 1,
    w4a4 = 2,
    fp16_reference = 3,
};

struct Nvfp4WeightConfig {
    bool enabled = false;
    int gate_up_type = -1;
    int down_type = -1;
    bool has_scale_tail = false;
    bool has_input_scale = false;
    bool input_scale_valid = true;
    bool fp4_tc_available = false;
    Nvfp4PrefillPolicy requested_prefill = Nvfp4PrefillPolicy::w4a8;
};

struct Nvfp4ExecutionPlan {
    bool enabled = false;
    Nvfp4DecodePath decode = Nvfp4DecodePath::none;
    Nvfp4PrefillPolicy prefill = Nvfp4PrefillPolicy::none;
    bool calibrated_w4a4 = false;
    bool degraded_to_w4a8 = false;
    bool requires_scale_tail = false;
};

enum class BuildError : std::uint8_t {
    ok = 0,
    invalid_contract,
    backend_mismatch,
    evidence_missing,
    invalid_drafter,
    invalid_window_budget,
    invalid_runtime_policy,
    budget_exhausted,
    invalid_moe_descriptor,
    verification_unavailable,
    invalid_nvfp4_contract,
    model_geometry_mismatch,
    backend_unsupported_nvfp4,
    sensitive_tensor_nvfp4,
    unsupported_execution,
};

struct BuiltExecutionPlan {
    ExecutionPlan verification{};
    RuntimePolicy runtime_policy{};
    int effective_window_rows = 0;
    std::uint64_t allocatable_bytes = 0;
    Backend backend = Backend::cpu;
    EvidenceKind evidence = EvidenceKind::none;
    bool all_resident = false;
    int moe_max_active_groups = 0;
    models::FamilyId family = models::FamilyId::unknown;
    Nvfp4ExecutionPlan nvfp4{};
    ExecutionSchedule execution{};
};

struct BuildResult {
    BuildError error = BuildError::ok;
    const char* reason = "";
    BuiltExecutionPlan plan{};

    constexpr bool ok() const noexcept { return error == BuildError::ok; }
    constexpr explicit operator bool() const noexcept { return ok(); }
};

class EngineBuilder {
public:
    EngineBuilder& with_capabilities(const ExecutionCapabilities& caps) noexcept {
        capabilities_ = caps;
        return *this;
    }

    // Engines with a native verifier can resolve the schedule alone. No
    // kernel, memory placement or numerical evidence is inferred here.
    ExecutionSchedule build_schedule(const ExecutionRequest& request, int available_rows) const noexcept {
        if (!capabilities_) return {0, 0, "missing execution capabilities"};
        return resolve_execution(*capabilities_, request, available_rows);
    }

    EngineBuilder& with_contract(ExecutionContract contract) noexcept {
        contract_ = contract;
        has_contract_ = true;
        return *this;
    }

    EngineBuilder& with_scheduler(SchedulerConfig config) noexcept {
        config_ = std::move(config);
        has_config_ = true;
        return *this;
    }

    EngineBuilder& with_moe(const operations::MoEBlockDesc& moe) noexcept {
        moe_ = moe;
        has_moe_ = true;
        return *this;
    }

    EngineBuilder& with_model(const models::ModelFamilyDescriptor& model) noexcept {
        model_ = model;
        has_model_ = true;
        return *this;
    }

    EngineBuilder& with_nvfp4(const Nvfp4WeightConfig& nvfp4) noexcept {
        nvfp4_ = nvfp4;
        has_nvfp4_ = true;
        return *this;
    }

    EngineBuilder& with_free_bytes(std::uint64_t free_bytes, std::uint64_t reserve_bytes = 0) noexcept {
        free_bytes_ = free_bytes;
        reserve_bytes_ = reserve_bytes;
        return *this;
    }

    static constexpr bool supports_backend(Backend expected, const BackendCapabilities& caps) noexcept {
        return caps.backend == expected;
    }

    static constexpr bool validate_against_provider(
        const backends::ProviderContract& provider,
        const ExecutionContract& contract,
        bool all_resident,
        backends::OptimizationTier tier = backends::OptimizationTier::portable) noexcept {
        if (!provider.consistent() || !contract.accepts(provider.backend, all_resident)) return false;
        for (const auto op : backends::kAllOperations) {
            if (!provider.supports(op, tier, contract.numerical.quality, all_resident)) return false;
        }
        return true;
    }

    static constexpr bool validate_nvfp4_against_provider(
        const backends::ProviderContract& provider,
        const Nvfp4WeightConfig& nvfp4) noexcept {
        if (!nvfp4.enabled) return provider.consistent();
        if (!provider.supports_nvfp4_routed_decode()) return false;
        if (!nvfp4.input_scale_valid) return false;
        constexpr int kNvfp4 = static_cast<int>(quant::Type::NVFP4);
        if ((nvfp4.gate_up_type == kNvfp4 || nvfp4.down_type == kNvfp4) && !nvfp4.has_scale_tail) {
            return false;
        }
        return true;
    }

    static constexpr bool provider_supports_calibrated_w4a4(
        const backends::ProviderContract& provider,
        const Nvfp4WeightConfig& nvfp4) noexcept {
        constexpr int kNvfp4 = static_cast<int>(quant::Type::NVFP4);
        return nvfp4.enabled &&
               provider.supports_nvfp4_prefill_w4a4() &&
               nvfp4.has_input_scale &&
               nvfp4.input_scale_valid &&
               nvfp4.has_scale_tail &&
               nvfp4.gate_up_type == kNvfp4 &&
               nvfp4.down_type == kNvfp4;
    }

    BuildResult build() const {
        if (!has_contract_ || !has_config_) {
            return {BuildError::invalid_contract, "contract and scheduler config are required", {}};
        }
        if (!contract_.acceptance.valid()) {
            return {BuildError::invalid_contract, "invalid acceptance policy", {}};
        }
        if (config_.budget.reserved_bytes > config_.budget.available_bytes) {
            return {BuildError::budget_exhausted, "reserved bytes exceed available budget", {}};
        }
        if (!supports_backend(contract_.numerical.profile.backend, config_.backend_caps)) {
            return {BuildError::backend_mismatch, "contract backend does not match backend capabilities", {}};
        }
        if (!contract_.evidence_satisfied()) {
            return {BuildError::evidence_missing, "required numerical evidence policy is missing or invalid", {}};
        }

        const bool all_resident = config_.placement_facts.eligible();
        if (!contract_.accepts(config_.backend_caps.backend, all_resident)) {
            return {BuildError::invalid_contract, "numerical contract rejected for backend/placement", {}};
        }
        if (!config_.drafter.valid()) {
            return {BuildError::invalid_drafter, "invalid drafter policy", {}};
        }
        if (config_.window_cap < 0) {
            return {BuildError::invalid_window_budget, "window cap cannot be negative", {}};
        }

        const int window_limit = scheduler::WindowBudget{config_.backend_caps.max_rows, config_.window_cap}.limit();
        const int effective_rows = (std::min)(window_limit, contract_.acceptance.max_verify_rows);
        if (effective_rows <= 0) {
            return {BuildError::invalid_window_budget, "effective verify window is empty", {}};
        }

        RuntimePolicy policy{};
        policy.selector = config_.selector;
        policy.prefill = config_.prefill;
        policy.prepared = config_.prepared;
        policy.memory = config_.memory_policy;
        policy.admission = config_.admission;
        policy.spec = config_.drafter.spec;
        policy.dense_off = config_.dense_off;
        policy.schedule = config_.schedule;
        policy.paired_q8 = config_.paired_q8;

        if (!policy.valid(contract_.numerical.quality, effective_rows, config_.placement_facts,
                          contract_.acceptance.fixed_chunk)) {
            return {BuildError::invalid_runtime_policy, "runtime policy failed contract validation", {}};
        }

        int moe_groups = 0;
        if (has_moe_) {
            moe_groups = moe_.max_active_groups();
            if (!moe_.geometry.valid() || !moe_.shared.valid() || moe_groups <= 0) {
                return {BuildError::invalid_moe_descriptor, "invalid MoE block descriptor", {}};
            }
            if (moe_.contract.quality != Quality::unchecked && !(moe_.contract == contract_.numerical)) {
                return {BuildError::invalid_moe_descriptor, "MoE numerical contract conflicts with engine contract", {}};
            }
        }

        if (has_model_) {
            if (!model_.valid()) {
                return {BuildError::model_geometry_mismatch, "invalid model family descriptor", {}};
            }
            if (has_moe_) {
                const bool inter_ok = model_.moe.intermediate_dim == 0 ||
                                      moe_.geometry.intermediate == model_.moe.intermediate_dim;
                if (moe_.geometry.routes != model_.moe.top_k ||
                    moe_.geometry.hidden != model_.moe.hidden_dim ||
                    moe_.num_experts != model_.moe.num_experts ||
                    !inter_ok) {
                    return {BuildError::model_geometry_mismatch,
                            "MoE geometry does not match model family descriptor", {}};
                }
            }
        }

        Nvfp4ExecutionPlan nvfp4_plan{};
        if (has_nvfp4_ && nvfp4_.enabled) {
            if (has_model_ && !model_.supports_nvfp4) {
                return {BuildError::invalid_nvfp4_contract, "model family does not support NVFP4", {}};
            }
            if (!nvfp4_.input_scale_valid) {
                return {BuildError::invalid_nvfp4_contract,
                        "invalid non-finite or non-positive NVFP4 input_scale", {}};
            }
            constexpr int kNvfp4 = static_cast<int>(quant::Type::NVFP4);
            if (nvfp4_.gate_up_type != kNvfp4 && nvfp4_.down_type != kNvfp4) {
                return {BuildError::invalid_nvfp4_contract,
                        "NVFP4 config requires at least one NVFP4 projection type", {}};
            }
            if (has_moe_ &&
                (moe_.gate_up_type != nvfp4_.gate_up_type || moe_.down_type != nvfp4_.down_type)) {
                return {BuildError::invalid_nvfp4_contract,
                        "NVFP4 weight types do not match MoE block descriptor", {}};
            }
            if (!nvfp4_.has_scale_tail) {
                return {BuildError::invalid_nvfp4_contract,
                        "NVFP4 routed experts require 16-byte global scale tail", {}};
            }

            const bool sm120_family = config_.backend_caps.backend == Backend::cuda &&
                                      (config_.reported_device_code == 120 || config_.reported_device_code == 121);
            const bool pair_nvfp4 = nvfp4_.gate_up_type == kNvfp4 && nvfp4_.down_type == kNvfp4;
            const bool can_w4a4 = sm120_family && nvfp4_.fp4_tc_available && pair_nvfp4;
            const char* req_env = "w4a8";
            if (nvfp4_.requested_prefill == Nvfp4PrefillPolicy::w4a4) {
                req_env = "w4a4";
            } else if (nvfp4_.requested_prefill == Nvfp4PrefillPolicy::fp16_reference) {
                req_env = "fp16";
            }
            bool degraded = false;
            const prefill::Nvfp4PrefillPath path = prefill::resolve_nvfp4_prefill_path(
                req_env, can_w4a4, false, &degraded, nvfp4_.has_input_scale);
            Nvfp4PrefillPolicy resolved_prefill = Nvfp4PrefillPolicy::w4a8;
            if (path == prefill::Nvfp4PrefillPath::FusedW4A4) {
                resolved_prefill = Nvfp4PrefillPolicy::w4a4;
            } else if (path == prefill::Nvfp4PrefillPath::LegacyMmqOrF16) {
                resolved_prefill = Nvfp4PrefillPolicy::fp16_reference;
            }
            nvfp4_plan.enabled = true;
            nvfp4_plan.decode = Nvfp4DecodePath::w4a8_dp4a;
            nvfp4_plan.prefill = resolved_prefill;
            nvfp4_plan.calibrated_w4a4 = (resolved_prefill == Nvfp4PrefillPolicy::w4a4);
            nvfp4_plan.degraded_to_w4a8 = degraded;
            nvfp4_plan.requires_scale_tail = true;
        }

        // Contract enforcement has already run above. Pass an unchecked
        // NumericalContract into the low-level plan_verification adapter, which
        // has no online reference scorer and checks geometry/alignment/slots only.
        Verification verify_req{};
        verify_req.slots = contract_.acceptance.max_slots;
        verify_req.scheduler_rows = effective_rows;
        verify_req.indexed = contract_.acceptance.indexed_slots;
        verify_req.residual = contract_.acceptance.residual_precision;
        verify_req.acceptance = contract_.acceptance.mode;
        verify_req.contract = NumericalContract{};

        const ExecutionPlan verification = plan_verification(config_.backend_caps, config_.budget, verify_req);
        if (verification.kernel == Kernel::unavailable || verification.rows <= 0) {
            return {BuildError::verification_unavailable, "backend cannot execute requested verification plan", {}};
        }

        ExecutionSchedule execution{};
        if (capabilities_) {
            ExecutionRequest req{};
            req.backend = config_.backend_caps.backend;
            req.sequences = contract_.acceptance.max_slots;
            req.required = contract_.features.value_or(ExecutionFeatures{});
            req.required.shared_prefix |= config_.admission.allow_clone;
            req.kv = policy.kv_format();
            req.drafter = config_.drafter.kind;
            req.draft_tokens = config_.drafter.max_draft_tokens;
            req.quality = contract_.numerical.quality;
            execution = build_schedule(req, verification.rows);
            if (!execution) return {BuildError::unsupported_execution, execution.error, {}};
        } else if (contract_.features) {
            return {BuildError::unsupported_execution, "missing execution capabilities", {}};
        }

        std::uint64_t allocatable = 0;
        if (config_.has_device_caps) {
            const DeviceCapabilities dev(config_.backend_caps.backend, config_.reported_device_code,
                                         config_.device_limits, config_.unified_memory);
            allocatable = dev.allocatable(free_bytes_, reserve_bytes_);
        }

        BuiltExecutionPlan built{};
        built.verification = verification;
        built.runtime_policy = std::move(policy);
        // The decode adapter must honor a narrower route. Speculative
        // verification keeps its own token-row budget in verification.rows.
        built.effective_window_rows = capabilities_ ? execution.decode_rows : verification.rows;
        built.execution = execution;
        built.allocatable_bytes = allocatable;
        built.backend = config_.backend_caps.backend;
        built.evidence = contract_.evidence_required;
        built.all_resident = all_resident;
        built.moe_max_active_groups = moe_groups;
        built.family = has_model_ ? model_.id : models::FamilyId::unknown;
        built.nvfp4 = nvfp4_plan;
        return {BuildError::ok, "", std::move(built)};
    }

private:
    std::optional<ExecutionCapabilities> capabilities_;
    ExecutionContract contract_{};
    SchedulerConfig config_{};
    operations::MoEBlockDesc moe_{};
    models::ModelFamilyDescriptor model_{};
    Nvfp4WeightConfig nvfp4_{};
    std::uint64_t free_bytes_ = 0;
    std::uint64_t reserve_bytes_ = 0;
    bool has_contract_ = false;
    bool has_config_ = false;
    bool has_moe_ = false;
    bool has_model_ = false;
    bool has_nvfp4_ = false;
};

} // namespace strata::execution

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
