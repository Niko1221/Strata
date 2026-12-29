#include "strata/execution/engine_builder.hpp"
#include "strata/models/model_family.hpp"
#include "backends/cuda/provider.hpp"
#include "backends/hip/provider.hpp"
#include "backends/metal/provider.hpp"
#include "backends/sycl/provider.hpp"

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
    // With an explicit route, scheduling must resolve against the same
    // acceptance, memory, admission and evidence policies as verification.
    {
        auto c = make_bitwise_contract();
        auto s = make_valid_scheduler();
        s.budget.verifier_rows = 3;
        c.features.emplace().cancel = true;
        CHECK(!EngineBuilder{}.with_contract(c).with_scheduler(s).build());

        ExecutionCapabilities caps{};
        caps.max_sequences = caps.max_decode_rows = 4;
        caps.features.private_state = caps.features.cancel = true;
        caps.quality = Quality::bitwise;
        caps.kv = memory::KvFormat::Fp16;
        const auto build = [&] {
            return EngineBuilder{}.with_capabilities(caps).with_contract(c).with_scheduler(s).build();
        };
        CHECK(build().error == BuildError::unsupported_execution);
        caps.split_windows = true;
        auto split = build();
        CHECK(split && split.plan.execution.split());
        CHECK(split.plan.execution.sequences == 4 && split.plan.execution.decode_rows == 3);
        caps.max_decode_rows = 2;
        CHECK(build().plan.execution.decode_rows == 2);
        caps.features.cancel = false;
        CHECK(!build());
        caps.features.cancel = true;
        caps.kv = memory::KvFormat::Bf16;
        CHECK(!build());
        caps.kv = memory::KvFormat::Fp16;
        caps.quality = Quality::unchecked;
        CHECK(!build());
        caps.quality = Quality::bitwise;
        c.evidence_required = EvidenceKind::none;
        CHECK(build().error == BuildError::evidence_missing);
        c.evidence_required = EvidenceKind::bitwise_parity;
        s.admission.allow_clone = true;
        s.admission.block = 256;
        CHECK(build().error == BuildError::unsupported_execution);
        caps.features.shared_prefix = true;
        CHECK(build());
        s.drafter.kind = DrafterKind::mtp;
        s.drafter.max_draft_tokens = 1;
        CHECK(!build());
        caps.draft = {DrafterKind::mtp, 1, true, false};
        CHECK(build());
    }

    // The compiled window must fit the actual verifier, including for callers
    // that have not yet supplied a per-route capability declaration.
    {
        auto c = make_bitwise_contract();
        auto s = make_valid_scheduler();
        s.budget.verifier_rows = 3;
        auto legacy = EngineBuilder{}.with_contract(c).with_scheduler(s).build();
        CHECK(legacy && legacy.plan.verification.rows == 3);
        CHECK(legacy.plan.effective_window_rows == 3);
    }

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

    // Qwen4-35B-A3B NVFP4 planning & validation via EngineBuilder + ModelFamilyDescriptor + ProviderContract.
    {
        auto make_qwen4_nvfp4_moe = [](Backend backend, bool resident) {
            operations::MoEBlockDesc moe{};
            moe.rows = 16;
            moe.geometry = operations::Geometry{8, 2048, 512};
            moe.gate_up_type = static_cast<int>(quant::Type::NVFP4);
            moe.down_type = static_cast<int>(quant::Type::NVFP4);
            moe.num_experts = 256;
            moe.shared = operations::SharedExpert{true, true, 8, 8, 8};
            moe.all_resident = resident;
            moe.contract = NumericalContract::stock(backend, resident);
            return moe;
        };

        auto make_qwen4_cfg = [](Backend backend, int cc) {
            auto cfg = make_valid_scheduler(backend, true);
            cfg.reported_device_code = cc;
            return cfg;
        };

        Nvfp4WeightConfig nv_w4a4{};
        nv_w4a4.enabled = true;
        nv_w4a4.gate_up_type = static_cast<int>(quant::Type::NVFP4);
        nv_w4a4.down_type = static_cast<int>(quant::Type::NVFP4);
        nv_w4a4.has_scale_tail = true;
        nv_w4a4.has_input_scale = true;
        nv_w4a4.input_scale_valid = true;
        nv_w4a4.fp4_tc_available = true;
        nv_w4a4.requested_prefill = Nvfp4PrefillPolicy::w4a4;

        // sm_120 calibrated Qwen4 NVFP4: W4A8 decode + W4A4 prefill.
        const auto res_120 = EngineBuilder{}
                                 .with_contract(make_bitwise_contract(Backend::cuda, true))
                                 .with_scheduler(make_qwen4_cfg(Backend::cuda, 120))
                                 .with_model(models::qwen4::kDescriptor)
                                 .with_moe(make_qwen4_nvfp4_moe(Backend::cuda, true))
                                 .with_nvfp4(nv_w4a4)
                                 .build();
        CHECK(res_120.ok());
        CHECK(res_120.plan.family == models::FamilyId::qwen4_moe);
        CHECK(res_120.plan.nvfp4.enabled);
        CHECK(res_120.plan.nvfp4.decode == Nvfp4DecodePath::w4a8_dp4a);
        CHECK(res_120.plan.nvfp4.prefill == Nvfp4PrefillPolicy::w4a4);
        CHECK(res_120.plan.nvfp4.calibrated_w4a4);
        CHECK(!res_120.plan.nvfp4.degraded_to_w4a8);
        CHECK(res_120.plan.nvfp4.requires_scale_tail);

        // sm_120 without <stem>.input_scale cleanly degrades W4A4 -> W4A8.
        auto nv_no_iscale = nv_w4a4;
        nv_no_iscale.has_input_scale = false;
        const auto res_no_is = EngineBuilder{}
                                   .with_contract(make_bitwise_contract(Backend::cuda, true))
                                   .with_scheduler(make_qwen4_cfg(Backend::cuda, 120))
                                   .with_model(models::qwen4::kDescriptor)
                                   .with_moe(make_qwen4_nvfp4_moe(Backend::cuda, true))
                                   .with_nvfp4(nv_no_iscale)
                                   .build();
        CHECK(res_no_is.ok());
        CHECK(res_no_is.plan.nvfp4.prefill == Nvfp4PrefillPolicy::w4a8);
        CHECK(!res_no_is.plan.nvfp4.calibrated_w4a4);
        CHECK(res_no_is.plan.nvfp4.degraded_to_w4a8);

        // sm_100 (datacenter Blackwell lacks warp mxf4nvf4) cleanly degrades W4A4 -> W4A8.
        const auto res_100 = EngineBuilder{}
                                 .with_contract(make_bitwise_contract(Backend::cuda, true))
                                 .with_scheduler(make_qwen4_cfg(Backend::cuda, 100))
                                 .with_model(models::qwen4::kDescriptor)
                                 .with_moe(make_qwen4_nvfp4_moe(Backend::cuda, true))
                                 .with_nvfp4(nv_w4a4)
                                 .build();
        CHECK(res_100.ok());
        CHECK(res_100.plan.nvfp4.prefill == Nvfp4PrefillPolicy::w4a8);
        CHECK(!res_100.plan.nvfp4.calibrated_w4a4);
        CHECK(res_100.plan.nvfp4.degraded_to_w4a8);

        // Invalid non-finite/non-positive input_scale rejected.
        auto nv_bad_is = nv_w4a4;
        nv_bad_is.input_scale_valid = false;
        const auto res_bad_is = EngineBuilder{}
                                    .with_contract(make_bitwise_contract(Backend::cuda, true))
                                    .with_scheduler(make_qwen4_cfg(Backend::cuda, 120))
                                    .with_model(models::qwen4::kDescriptor)
                                    .with_moe(make_qwen4_nvfp4_moe(Backend::cuda, true))
                                    .with_nvfp4(nv_bad_is)
                                    .build();
        CHECK(!res_bad_is && res_bad_is.error == BuildError::invalid_nvfp4_contract);

        // Missing 16-byte global scale tail rejected.
        auto nv_no_tail = nv_w4a4;
        nv_no_tail.has_scale_tail = false;
        const auto res_no_tail = EngineBuilder{}
                                     .with_contract(make_bitwise_contract(Backend::cuda, true))
                                     .with_scheduler(make_qwen4_cfg(Backend::cuda, 120))
                                     .with_model(models::qwen4::kDescriptor)
                                     .with_moe(make_qwen4_nvfp4_moe(Backend::cuda, true))
                                     .with_nvfp4(nv_no_tail)
                                     .build();
        CHECK(!res_no_tail && res_no_tail.error == BuildError::invalid_nvfp4_contract);

        // Flash-Next (hidden=2560) MoE geometry rejected against Qwen4 descriptor (hidden=2048).
        auto bad_geo_moe = make_qwen4_nvfp4_moe(Backend::cuda, true);
        bad_geo_moe.geometry.hidden = 2560;
        const auto res_bad_geo = EngineBuilder{}
                                     .with_contract(make_bitwise_contract(Backend::cuda, true))
                                     .with_scheduler(make_qwen4_cfg(Backend::cuda, 120))
                                     .with_model(models::qwen4::kDescriptor)
                                     .with_moe(bad_geo_moe)
                                     .with_nvfp4(nv_w4a4)
                                     .build();
        CHECK(!res_bad_geo && res_bad_geo.error == BuildError::model_geometry_mismatch);

        // Non-NVFP4 family descriptor (ling32) rejected when NVFP4 enabled.
        auto ling_moe = make_qwen4_nvfp4_moe(Backend::cuda, true);
        ling_moe.geometry = operations::Geometry{8, 2560, 768};
        ling_moe.num_experts = 512;
        const auto res_ling = EngineBuilder{}
                                  .with_contract(make_bitwise_contract(Backend::cuda, true))
                                  .with_scheduler(make_qwen4_cfg(Backend::cuda, 120))
                                  .with_model(models::ling32::kDescriptor)
                                  .with_moe(ling_moe)
                                  .with_nvfp4(nv_w4a4)
                                  .build();
        CHECK(!res_ling && res_ling.error == BuildError::invalid_nvfp4_contract);

        // Cross-provider honest NVFP4 capability matrix.
        const DeviceLimits cuda_lim{170, 48, 102400, 101376, 96ull << 20, 32ull << 30, 1024};
        const auto c120 = cuda_provider::to_provider_contract(
            cuda_provider::snapshot({Backend::cuda, 120, cuda_lim, false}, {false, 0}), "sm_120");
        const auto c100 = cuda_provider::to_provider_contract(
            cuda_provider::snapshot({Backend::cuda, 100, cuda_lim, false}, {false, 0}), "sm_100");
        CHECK(EngineBuilder::validate_nvfp4_against_provider(c120, nv_w4a4));
        CHECK(EngineBuilder::provider_supports_calibrated_w4a4(c120, nv_w4a4));
        CHECK(EngineBuilder::validate_nvfp4_against_provider(c100, nv_w4a4));
        CHECK(!EngineBuilder::provider_supports_calibrated_w4a4(c100, nv_w4a4));

        constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
        const auto h1100 = hip_provider::to_provider_contract(
            {"gfx1100", "AMD Radeon RX 7900 XTX", 96, 32, 24 * kGiB, false, true, 0x744c, 6, 1100});
        const auto h1201 = hip_provider::to_provider_contract(
            {"gfx1201", "AMD Radeon AI PRO R9700", 64, 32, 32 * kGiB, false, true, 0x7550, 7, 1201});
        CHECK(EngineBuilder::validate_nvfp4_against_provider(h1100, nv_w4a4));
        CHECK(h1100.supports_nvfp4_prefill_w4a8() && !h1100.supports_nvfp4_prefill_w4a4());
        CHECK(EngineBuilder::validate_nvfp4_against_provider(h1201, nv_w4a4));
        CHECK(!h1201.supports_nvfp4_prefill_w4a8() && !h1201.supports_nvfp4_prefill_w4a4());

        const auto sycl_bmg = sycl_provider::to_provider_contract(
            {"bmg-g21", 20, 16, 12 * kGiB, false, 65536, 1024, true});
        CHECK(EngineBuilder::validate_nvfp4_against_provider(sycl_bmg, nv_w4a4));
        CHECK(!sycl_bmg.supports_nvfp4_prefill_w4a8() && !sycl_bmg.supports_nvfp4_prefill_w4a4());

        const auto metal_m4 = metal_provider::to_provider_contract(
            {"apple-m4", 10, 32000000000ull, 24000000000ull, 0, 32768, 1024, true, true, true});
        CHECK(!EngineBuilder::validate_nvfp4_against_provider(metal_m4, nv_w4a4));
        CHECK(!metal_m4.supports_nvfp4_routed_decode());
    }

    std::printf("engine_builder_test passed\n");
    return 0;
}
