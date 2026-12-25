#pragma once

// Portable execution planning builder wiring #10198 execution contracts,
// scheduler admission/window policy, memory placement, and MoE descriptors
// into a validated ExecutionPlan without any GPU backend dependency.

#include "strata/backends/provider.hpp"
#include "strata/execution/capabilities.hpp"
#include "strata/execution/numerical_contract.hpp"
#include "strata/execution/plan.hpp"
#include "strata/execution/runtime_policy.hpp"
#include "strata/memory/kv_format.hpp"
#include "strata/memory/placement.hpp"
#include "strata/operations/moe_block.hpp"
#include "strata/operations/prefill.hpp"
#include "strata/operations/prefill_schedule.hpp"
#include "strata/operations/prepared_prefill.hpp"
#include "strata/operations/selector.hpp"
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
    enum class Kind : std::uint8_t { none, mtp, dfly2, dspark, dmtp, suffix, external };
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

        std::uint64_t allocatable = 0;
        if (config_.has_device_caps) {
            const DeviceCapabilities dev(config_.backend_caps.backend, config_.reported_device_code,
                                         config_.device_limits, config_.unified_memory);
            allocatable = dev.allocatable(free_bytes_, reserve_bytes_);
        }

        BuiltExecutionPlan built{};
        built.verification = verification;
        built.runtime_policy = std::move(policy);
        built.effective_window_rows = effective_rows;
        built.allocatable_bytes = allocatable;
        built.backend = config_.backend_caps.backend;
        built.evidence = contract_.evidence_required;
        built.all_resident = all_resident;
        built.moe_max_active_groups = moe_groups;
        return {BuildError::ok, "", std::move(built)};
    }

private:
    ExecutionContract contract_{};
    SchedulerConfig config_{};
    operations::MoEBlockDesc moe_{};
    std::uint64_t free_bytes_ = 0;
    std::uint64_t reserve_bytes_ = 0;
    bool has_contract_ = false;
    bool has_config_ = false;
    bool has_moe_ = false;
};

} // namespace strata::execution
