#include "strata/execution/engine_builder.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata;
using namespace strata::execution;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "engine_builder_test line %d failed: %s\n", __LINE__,  \
                         #expr);                                                        \
            std::exit(1);                                                               \
        }                                                                               \
    } while (false)

namespace {

SchedulerConfig make_valid_scheduler(Backend backend = Backend::cpu, bool resident = true) {
    SchedulerConfig cfg{};
    cfg.placement_facts.multiple = false;
    cfg.placement_facts.peer = false;
    cfg.placement_facts.native = resident;
    cfg.placement_facts.nibble = false;
    cfg.placement_facts.alias = false;
    cfg.placement_facts.slots = 1024;
    cfg.placement_facts.total_slots = 1024;
    cfg.placement_facts.batch = 1;
    cfg.placement_facts.kv = memory::KvFormat::Fp16;

    cfg.memory_policy.kv = memory::KvFormat::Fp16;
    cfg.memory_policy.total_slots = 1024;
    cfg.prepared.kv = memory::KvFormat::Fp16;

    cfg.backend_caps = BackendCapabilities{backend, 32, 8, true, true, 16};
    cfg.budget = ExecutionBudget{24, 8ull << 30, 1ull << 30};
    cfg.prefill.depth = 16;
    cfg.window_cap = 20;
    cfg.has_device_caps = true;
    cfg.device_limits = DeviceLimits{64, 32, 65536, 49152, 4ull << 20, 24ull << 30, 512};
    cfg.reported_device_code = 120;
    return cfg;
}

ExecutionContract make_bitwise_contract(Backend backend = Backend::cpu, bool resident = true) {
    ExecutionContract c{};
    c.numerical = NumericalContract::stock(backend, resident);
    c.acceptance.mode = Acceptance::greedy;
    c.acceptance.max_verify_rows = 16;
    c.acceptance.max_slots = 4;
    c.acceptance.indexed_slots = true;
    c.acceptance.residual_precision = Precision::fp32;
    c.acceptance.fixed_chunk = 256;
    c.evidence_required = EvidenceKind::bitwise_parity;
    return c;
}

} // namespace

int main() {
    // Missing inputs rejected cleanly.
    {
        EngineBuilder empty;
        const auto res = empty.build();
        CHECK(!res && res.error == BuildError::invalid_contract);
    }

    // Valid bitwise plan builds cleanly and computes effective window & allocatable VRAM.
    {
        auto cfg = make_valid_scheduler(Backend::cpu, true);
        cfg.drafter.kind = DrafterPolicy::Kind::mtp;
        cfg.drafter.max_draft_tokens = 4;
        cfg.drafter.spec.proposers = "record,verbatim";

        operations::MoEBlockDesc moe{};
        moe.rows = 8;
        moe.geometry = operations::Geometry{8, 2048, 512};
        moe.gate_up_type = 4;
        moe.down_type = 4;
        moe.num_experts = 256;
        moe.shared = operations::SharedExpert{true, true, 4, 4, 4};
        moe.all_resident = true;
        moe.contract = NumericalContract::stock(Backend::cpu, true);

        const auto res = EngineBuilder{}
                             .with_contract(make_bitwise_contract(Backend::cpu, true))
                             .with_scheduler(cfg)
                             .with_moe(moe)
                             .with_free_bytes(20ull << 30, 2ull << 30)
                             .build();
        CHECK(res.ok());
        CHECK(res.plan.verification.kernel == Kernel::slot_rows);
        CHECK(res.plan.verification.rows == 16);
        CHECK(res.plan.effective_window_rows == 16);
        CHECK(res.plan.allocatable_bytes == (18ull << 30));
        CHECK(res.plan.backend == Backend::cpu);
        CHECK(res.plan.all_resident);
        CHECK(res.plan.moe_max_active_groups == 64);
    }

    // Missing bitwise evidence rejected.
    {
        auto c = make_bitwise_contract(Backend::cpu, true);
        c.evidence_required = EvidenceKind::none;
        const auto res = EngineBuilder{}.with_contract(c).with_scheduler(make_valid_scheduler()).build();
        CHECK(!res && res.error == BuildError::evidence_missing);
    }

    // Backend mismatch rejected.
    {
        const auto res = EngineBuilder{}
                             .with_contract(make_bitwise_contract(Backend::cuda, true))
                             .with_scheduler(make_valid_scheduler(Backend::cpu, true))
                             .build();
        CHECK(!res && res.error == BuildError::backend_mismatch);
    }

    // Bounded drift requires explicit drift gate evidence, valid drift limits, and non-exact prepared prefill.
    {
        auto cfg = make_valid_scheduler(Backend::cuda, true);
        cfg.placement_facts.kv = memory::KvFormat::Int8;
        cfg.memory_policy.kv = memory::KvFormat::Int8;
        cfg.prepared.kv = memory::KvFormat::Int8;
        cfg.prepared.experts = operations::ExpertPrecision::W4A8;
        cfg.prepared.contract = BoundedDrift{0.008, 1.0};
        cfg.prepared.scales.push_back({1.0f, 1.0f});

        ExecutionContract drift{};
        drift.numerical = {Quality::bounded_drift, 0, {Backend::cuda, Placement::all_gpu, 0}};
        drift.acceptance.max_verify_rows = 12;
        drift.acceptance.max_slots = 1;
        drift.acceptance.indexed_slots = false;
        drift.evidence_required = EvidenceKind::bounded_drift_gate;
        drift.drift_limits = BoundedDrift{0.008, 1.0};

        const auto ok_res = EngineBuilder{}.with_contract(drift).with_scheduler(cfg).build();
        CHECK(ok_res.ok());
        CHECK(ok_res.plan.verification.kernel == Kernel::gen);
        CHECK(ok_res.plan.verification.rows == 12);

        drift.drift_limits.needle_recall = 0.99;
        const auto bad_recall = EngineBuilder{}.with_contract(drift).with_scheduler(cfg).build();
        CHECK(!bad_recall && bad_recall.error == BuildError::evidence_missing);
    }

    // Invalid drafter, negative window cap, exhausted budget, and conflicting MoE contract are rejected.
    {
        auto cfg = make_valid_scheduler();
        cfg.drafter.kind = DrafterPolicy::Kind::dfly2;
        cfg.drafter.max_draft_tokens = 0;
        const auto bad_draft = EngineBuilder{}
                                   .with_contract(make_bitwise_contract())
                                   .with_scheduler(cfg)
                                   .build();
        CHECK(!bad_draft && bad_draft.error == BuildError::invalid_drafter);

        cfg = make_valid_scheduler();
        cfg.window_cap = -1;
        const auto bad_win = EngineBuilder{}
                                 .with_contract(make_bitwise_contract())
                                 .with_scheduler(cfg)
                                 .build();
        CHECK(!bad_win && bad_win.error == BuildError::invalid_window_budget);

        cfg = make_valid_scheduler();
        cfg.budget.reserved_bytes = cfg.budget.available_bytes + 1;
        const auto bad_budget = EngineBuilder{}
                                    .with_contract(make_bitwise_contract())
                                    .with_scheduler(cfg)
                                    .build();
        CHECK(!bad_budget && bad_budget.error == BuildError::budget_exhausted);

        operations::MoEBlockDesc bad_moe{};
        bad_moe.rows = 4;
        bad_moe.geometry = operations::Geometry{8, 2048, 512};
        bad_moe.num_experts = 256;
        bad_moe.shared = operations::SharedExpert{false, false, -1, -1, -1};
        bad_moe.contract = NumericalContract::stock(Backend::cuda, false);
        const auto conflict = EngineBuilder{}
                                  .with_contract(make_bitwise_contract(Backend::cpu, true))
                                  .with_scheduler(make_valid_scheduler(Backend::cpu, true))
                                  .with_moe(bad_moe)
                                  .build();
        CHECK(!conflict && conflict.error == BuildError::invalid_moe_descriptor);
    }

    // Non-indexed multi-slot request fails at low-level verification check.
    {
        auto c = make_bitwise_contract();
        c.acceptance.indexed_slots = false;
        c.acceptance.max_slots = 2;
        const auto res = EngineBuilder{}.with_contract(c).with_scheduler(make_valid_scheduler()).build();
        CHECK(!res && res.error == BuildError::verification_unavailable);
    }

    // ProviderContract interop matches Track 1-4 backend provider contracts.
    {
        const DeviceCapabilities dev{Backend::cuda, 120, DeviceLimits{64, 32, 65536, 49152, 0, 24ull << 30, 512}, false};
        const backends::ProviderContract cuda_provider{
            Backend::cuda,
            backends::BackendProfile{dev, "sm_120", 120, 120, 512, 49152, false, backends::OptimizationTier::device},
            backends::make_operations(true, true, true, true, true, true,
                                      backends::OptimizationTier::device, Quality::bitwise, true),
        };
        CHECK(EngineBuilder::validate_against_provider(
            cuda_provider, make_bitwise_contract(Backend::cuda, true), true, backends::OptimizationTier::family));
        CHECK(!EngineBuilder::validate_against_provider(
            cuda_provider, make_bitwise_contract(Backend::hip, true), true, backends::OptimizationTier::portable));
    }

    std::printf("engine_builder_test passed\n");
    return 0;
}
