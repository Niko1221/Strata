#include "strata/execution/compiled_backend.hpp"
#include "strata/execution/engine_builder.hpp"
#include "strata/models/model_family.hpp"
#include "backends/cuda/provider.hpp"
#include "backends/hip/provider.hpp"
#include "backends/metal/provider.hpp"
#include "backends/sycl/provider.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

using namespace strata;
using namespace strata::execution;

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "predictive_contract_matrix_test line %d failed: %s\n",    \
                         __LINE__, #expr);                                                  \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace {

SchedulerConfig make_valid_scheduler(Backend backend, bool resident,
                                     memory::KvFormat kv = memory::KvFormat::Fp16) {
    SchedulerConfig cfg{};
    cfg.placement_facts.multiple = false;
    cfg.placement_facts.peer = false;
    cfg.placement_facts.native = resident;
    cfg.placement_facts.nibble = false;
    cfg.placement_facts.alias = false;
    cfg.placement_facts.slots = 1024;
    cfg.placement_facts.total_slots = 1024;
    cfg.placement_facts.batch = 1;
    cfg.placement_facts.kv = kv;

    cfg.memory_policy.kv = kv;
    cfg.memory_policy.total_slots = 1024;
    cfg.prepared.kv = kv;

    cfg.backend_caps = BackendCapabilities{backend, 32, 8, true, true, 16};
    cfg.budget = ExecutionBudget{24, 8ull << 30, 1ull << 30};
    cfg.prefill.depth = 16;
    cfg.window_cap = 20;
    cfg.has_device_caps = true;
    cfg.device_limits = DeviceLimits{64, 32, 65536, 49152, 4ull << 20, 24ull << 30, 512};
    cfg.reported_device_code = 120;
    return cfg;
}

ExecutionContract make_bitwise_contract(Backend backend, bool resident) {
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

operations::MoEBlockDesc make_nvfp4_moe(Backend backend) {
    operations::MoEBlockDesc moe{};
    moe.rows = 16;
    moe.geometry = operations::Geometry{8, 2048, 512};
    moe.gate_up_type = static_cast<int>(quant::Type::NVFP4);
    moe.down_type = static_cast<int>(quant::Type::NVFP4);
    moe.num_experts = 256;
    moe.shared = operations::SharedExpert{true, true, 8, 8, 8};
    moe.all_resident = true;
    moe.contract = NumericalContract::stock(backend, true);
    return moe;
}

} // namespace

int main() {
    // 1. Exhaustive 15x15 pairwise KV substitution & legacy-plan residency downgrade matrix
    // across both reconcile_allocation(ExecutionSchedule, ...) and reconcile_allocation(BuiltExecutionPlan, ...).
    {
        constexpr std::array<memory::KvFormat, 15> kAllKv{{
            memory::KvFormat::Int8, memory::KvFormat::Fp16, memory::KvFormat::Bf16,
            memory::KvFormat::Fp32, memory::KvFormat::Fp8, memory::KvFormat::K8V8,
            memory::KvFormat::K8V4, memory::KvFormat::Q5_0, memory::KvFormat::Q4_0,
            memory::KvFormat::Q4_1, memory::KvFormat::NvFp4, memory::KvFormat::CompressedLatentFp4,
            memory::KvFormat::MlaLatent, memory::KvFormat::Q8_0, memory::KvFormat::F16X2,
        }};
        for (const auto planned_kv : kAllKv) {
            const auto s = make_valid_scheduler(Backend::cuda, true, planned_kv);
            ExecutionCapabilities caps{};
            caps.backend = Backend::cuda;
            caps.max_sequences = 4;
            caps.max_decode_rows = 4;
            caps.max_verify_rows = 16;
            caps.features.private_state = true;
            caps.kv = planned_kv;
            caps.quality = Quality::bitwise;

            const auto with_exec = EngineBuilder{}
                                       .with_capabilities(caps)
                                       .with_contract(make_bitwise_contract(Backend::cuda, true))
                                       .with_scheduler(s)
                                       .build();
            const auto legacy_plan = EngineBuilder{}
                                         .with_contract(make_bitwise_contract(Backend::cuda, true))
                                         .with_scheduler(s)
                                         .build();
            CHECK(with_exec.ok() && legacy_plan.ok());

            AllocationSnapshot base{};
            base.allocated_sequences = 4;
            base.allocated_decode_writers = 4;
            base.allocated_verify_rows = 16;
            base.allocated_kv = planned_kv;
            base.all_resident_actual = true;
            CHECK(reconcile_allocation(with_exec.plan, base).ok());
            CHECK(reconcile_allocation(with_exec.plan.execution, base).ok());
            CHECK(reconcile_allocation(legacy_plan.plan, base).ok());

            // Residency downgrade (all_resident -> hybrid) must fail on both execution and legacy plans.
            auto down_res = base;
            down_res.all_resident_actual = false;
            CHECK(reconcile_allocation(with_exec.plan, down_res).error == ReconcileError::residency_downgrade);
            CHECK(reconcile_allocation(legacy_plan.plan, down_res).error == ReconcileError::residency_downgrade);

            // Out-of-range KvFormat(255) must fail closed on both overloads.
            auto bad_oob = base;
            bad_oob.allocated_kv = static_cast<memory::KvFormat>(255);
            CHECK(reconcile_allocation(with_exec.plan, bad_oob).error == ReconcileError::kv_format_mismatch);
            CHECK(reconcile_allocation(with_exec.plan.execution, bad_oob).error == ReconcileError::kv_format_mismatch);
            CHECK(reconcile_allocation(legacy_plan.plan, bad_oob).error == ReconcileError::kv_format_mismatch);

            // Unspecified allocated_kv (std::nullopt) must fail closed.
            auto missing_kv = base;
            missing_kv.allocated_kv.reset();
            CHECK(reconcile_allocation(with_exec.plan, missing_kv).error == ReconcileError::kv_format_mismatch);
            CHECK(reconcile_allocation(legacy_plan.plan, missing_kv).error == ReconcileError::kv_format_mismatch);

            for (const auto actual_kv : kAllKv) {
                auto snap = base;
                snap.allocated_kv = actual_kv;
                const auto rp = reconcile_allocation(with_exec.plan, snap);
                const auto rs = reconcile_allocation(with_exec.plan.execution, snap);
                const auto rl = reconcile_allocation(legacy_plan.plan, snap);
                if (planned_kv == actual_kv) {
                    CHECK(rp.ok() && rs.ok() && rl.ok());
                } else {
                    CHECK(rp.error == ReconcileError::kv_format_mismatch &&
                          rs.error == ReconcileError::kv_format_mismatch &&
                          rl.error == ReconcileError::kv_format_mismatch);
                }
            }
        }
    }

    // 2. Multi-backend unsupported NVFP4 hardware rejection & sm_103 / emulated sm_120 degradation.
    {
        constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
        const DeviceLimits cuda_lim{170, 48, 102400, 101376, 96ull << 20, 32ull << 30, 1024};
        Nvfp4WeightConfig nv{};
        nv.enabled = true;
        nv.gate_up_type = static_cast<int>(quant::Type::NVFP4);
        nv.down_type = static_cast<int>(quant::Type::NVFP4);
        nv.has_scale_tail = true;
        nv.has_input_scale = true;
        nv.input_scale_valid = true;
        nv.fp4_tc_available = true;
        nv.requested_prefill = Nvfp4PrefillPolicy::w4a4;

        const std::array<backends::ProviderContract, 7> unsupp{{
            cuda_provider::to_provider_contract(cuda_provider::snapshot({Backend::cuda, 52, cuda_lim, false}, {false, 0}), "sm_52"),
            cuda_provider::to_provider_contract(cuda_provider::snapshot({Backend::cuda, 60, cuda_lim, false}, {false, 0}), "sm_60"),
            hip_provider::to_provider_contract({"gfx906", "MI50", 60, 64, 32 * kGiB, false, true, 0, 6, 906}),
            hip_provider::to_provider_contract({"gfx1010", "RX 5700 XT", 40, 32, 8 * kGiB, false, true, 0, 6, 1010}),
            metal_provider::to_provider_contract({"apple-m4", 10, 32000000000ull, 24000000000ull, 0, 32768, 1024, true, true, true}),
            sycl_provider::to_provider_contract({"mtl-u", 8, 16, 16 * kGiB, true, 65536, 1024, false}),
            sycl_provider::to_provider_contract({"pvc", 64, 16, 64 * kGiB, false, 65536, 1024, true}),
        }};
        for (const auto& prov : unsupp) {
            auto s = make_valid_scheduler(prov.backend, true);
            s.reported_device_code = prov.profile.hardware_code;
            const auto res = EngineBuilder{}
                                 .with_provider(prov)
                                 .with_contract(make_bitwise_contract(prov.backend, true))
                                 .with_scheduler(s)
                                 .with_model(models::qwen4::kDescriptor)
                                 .with_moe(make_nvfp4_moe(prov.backend))
                                 .with_nvfp4(nv)
                                 .build();
            CHECK(!res.ok() && res.error == BuildError::backend_unsupported_nvfp4);
        }

        const auto c103 = cuda_provider::to_provider_contract(
            cuda_provider::snapshot({Backend::cuda, 103, cuda_lim, false}, {false, 0}), "sm_103");
        const auto c120_emu = cuda_provider::to_provider_contract(
            cuda_provider::snapshot({Backend::cuda, 120, cuda_lim, false}, {false, 86}), "sm_120");
        for (const auto& deg_p : {c103, c120_emu}) {
            auto s = make_valid_scheduler(Backend::cuda, true);
            s.reported_device_code = deg_p.profile.hardware_code;
            const auto res = EngineBuilder{}
                                 .with_provider(deg_p)
                                 .with_contract(make_bitwise_contract(Backend::cuda, true))
                                 .with_scheduler(s)
                                 .with_model(models::qwen4::kDescriptor)
                                 .with_moe(make_nvfp4_moe(Backend::cuda))
                                 .with_nvfp4(nv)
                                 .build();
            CHECK(res.ok() && res.plan.nvfp4.prefill == Nvfp4PrefillPolicy::w4a8 && !res.plan.nvfp4.calibrated_w4a4);
        }

        // Native sm_120 with calibrated input scales must admit W4A4 prefill while decode stays W4A8.
        const auto c120_native = cuda_provider::to_provider_contract(
            cuda_provider::snapshot({Backend::cuda, 120, cuda_lim, false}, {false, 0}), "sm_120");
        auto s120 = make_valid_scheduler(Backend::cuda, true);
        s120.reported_device_code = 120;
        const auto ok120 = EngineBuilder{}
                               .with_provider(c120_native)
                               .with_contract(make_bitwise_contract(Backend::cuda, true))
                               .with_scheduler(s120)
                               .with_model(models::qwen4::kDescriptor)
                               .with_moe(make_nvfp4_moe(Backend::cuda))
                               .with_nvfp4(nv)
                               .build();
        CHECK(ok120.ok() && ok120.plan.nvfp4.prefill == Nvfp4PrefillPolicy::w4a4 &&
              ok120.plan.nvfp4.decode == Nvfp4DecodePath::w4a8_dp4a &&
              ok120.plan.nvfp4.calibrated_w4a4);
    }

    // 3. Checkpoint III check_runtime_step invariants across all 3 SpeculationReservation modes.
    {
        // (a) mandatory_per_writer
        ExecutionSchedule sched{};
        sched.sequences = 4;
        sched.decode_rows = 2;
        sched.verify_rows = 8;
        sched.kv = memory::KvFormat::Fp16;
        sched.drafter = DrafterKind::mtp;
        sched.draft_tokens = 3;
        sched.draft_reservation = SpeculationReservation::mandatory_per_writer;

        RuntimeStepState step{};
        step.active_sequences = 4;
        step.staged_writers = 2;
        step.step_verify_rows = 8; // 2 * (1 + 3)
        step.draft_tokens_per_writer = 3;
        CHECK(check_runtime_step(sched, step).ok());

        auto over_seq = step;
        over_seq.active_sequences = 5;
        CHECK(check_runtime_step(sched, over_seq).violation == RuntimeViolation::sequence_limit_exceeded);

        auto over_wr = step;
        over_wr.staged_writers = 3;
        CHECK(check_runtime_step(sched, over_wr).violation == RuntimeViolation::writer_limit_exceeded);

        auto over_ver = step;
        over_ver.step_verify_rows = 9;
        CHECK(check_runtime_step(sched, over_ver).violation == RuntimeViolation::verify_row_limit_exceeded);

        auto under_ver = step;
        under_ver.step_verify_rows = 7;
        CHECK(check_runtime_step(sched, under_ver).violation == RuntimeViolation::verify_row_limit_exceeded);

        auto over_dr = step;
        over_dr.draft_tokens_per_writer = 4;
        CHECK(check_runtime_step(sched, over_dr).violation == RuntimeViolation::drafter_budget_exceeded);

        // (b) opportunistic_spare_rows: 8 writers leave 0 spare verify rows -> draft_tokens_per_writer=1 fails.
        ExecutionSchedule opp{};
        opp.sequences = 8;
        opp.decode_rows = 8;
        opp.verify_rows = 8;
        opp.kv = memory::KvFormat::Fp16;
        opp.drafter = DrafterKind::mtp;
        opp.draft_tokens = 1;
        opp.draft_reservation = SpeculationReservation::opportunistic_spare_rows;

        RuntimeStepState opp_full{};
        opp_full.active_sequences = 8;
        opp_full.staged_writers = 8;
        opp_full.step_verify_rows = 8;
        opp_full.draft_tokens_per_writer = 1;
        CHECK(check_runtime_step(opp, opp_full).violation == RuntimeViolation::drafter_budget_exceeded);

        RuntimeStepState opp_ok{};
        opp_ok.active_sequences = 8;
        opp_ok.staged_writers = 4;
        opp_ok.step_verify_rows = 8;
        opp_ok.draft_tokens_per_writer = 1;
        CHECK(check_runtime_step(opp, opp_ok).ok());

        // (c) solo_only_in_batch: >1 staged writer with proposals must fail.
        ExecutionSchedule sso{};
        sso.sequences = 4;
        sso.decode_rows = 4;
        sso.verify_rows = 8;
        sso.kv = memory::KvFormat::Fp16;
        sso.drafter = DrafterKind::dfly2;
        sso.draft_tokens = 4;
        sso.draft_reservation = SpeculationReservation::solo_only_in_batch;

        RuntimeStepState sso_one{};
        sso_one.active_sequences = 4;
        sso_one.staged_writers = 1;
        sso_one.step_verify_rows = 5;
        sso_one.draft_tokens_per_writer = 4;
        CHECK(check_runtime_step(sso, sso_one).ok());

        RuntimeStepState sso_two = sso_one;
        sso_two.staged_writers = 2;
        sso_two.step_verify_rows = 6;
        CHECK(check_runtime_step(sso, sso_two).violation == RuntimeViolation::drafter_budget_exceeded);
    }

    std::printf("predictive_contract_matrix_test passed\n");
    return 0;
}
