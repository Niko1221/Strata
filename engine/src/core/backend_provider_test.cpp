#include "strata/backends/provider.hpp"
#include "strata/execution/compiled_backend.hpp"
#include "strata/execution/engine_builder.hpp"
#include "strata/execution/qwen4_engine.hpp"
#include "strata/models/qwen4/descriptor.hpp"
#include "backends/cuda/provider.hpp"
#include "backends/metal/provider.hpp"

#include <cstdio>
#include <cstdlib>
#include <type_traits>

using namespace strata::backends;
using strata::execution::Backend;
using strata::execution::DeviceCapabilities;
using strata::execution::DeviceLimits;
using strata::execution::Quality;

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
        std::exit(1); \
    } \
} while (false)

int main() {
    static_assert(std::is_same_v<BackendKind, Backend>);
    static_assert(std::is_trivially_copyable_v<OperationSupport>);
    static_assert(std::is_trivially_copyable_v<BackendProfile>);
    static_assert(std::is_trivially_copyable_v<ProviderContract>);

    CHECK(backend_kind_name(BackendKind::cuda) == "cuda");
    CHECK(backend_kind_name(BackendKind::hip) == "hip");
    CHECK(backend_kind_name(BackendKind::metal) == "metal");
    CHECK(backend_kind_name(BackendKind::sycl) == "sycl");
    CHECK(backend_kind_name(BackendKind::cpu) == "cpu");

    CHECK(optimization_tier_name(OptimizationTier::portable) == "portable");
    CHECK(optimization_tier_name(OptimizationTier::family) == "family");
    CHECK(optimization_tier_name(OptimizationTier::device) == "device");

    CHECK(operation_kind_name(OperationKind::moe) == "moe");
    CHECK(operation_kind_name(OperationKind::projection) == "projection");
    CHECK(operation_kind_name(OperationKind::recurrence) == "recurrence");
    CHECK(operation_kind_name(OperationKind::attention) == "attention");
    CHECK(operation_kind_name(OperationKind::lm_head) == "lm_head");
    CHECK(operation_kind_name(OperationKind::norms_rope) == "norms_rope");

    // Default contract is CPU, consistent, and advertises no operations.
    constexpr ProviderContract empty{};
    static_assert(empty.consistent());
    static_assert(empty.supported_count() == 0);
    static_assert(!empty.supports(OperationKind::moe));

    // CUDA adapter preserves Profile facts and exposes all 6 operation families.
    const DeviceLimits limits{170, 48, 102400, 101376, 96ull << 20, 32ull << 30, 1024};
    const DeviceCapabilities caps{Backend::cuda, 120, limits, false};
    const auto cuda_profile = strata::cuda_provider::snapshot(caps, {false, 0});
    const auto contract = strata::cuda_provider::to_provider_contract(cuda_profile, "sm_120");
    CHECK(contract.consistent());
    CHECK(contract.backend == BackendKind::cuda);
    CHECK(contract.profile.arch_name == "sm_120");
    CHECK(contract.profile.hardware_code == 120);
    CHECK(contract.profile.policy_code == 120);
    CHECK(contract.profile.graph_threads == 1024);
    CHECK(contract.profile.shared_per_block == 101376);
    CHECK(!contract.profile.emulated);
    CHECK(contract.profile.max_tier == OptimizationTier::device);
    CHECK(contract.supported_count() == kOperationCount);
    for (auto op : kAllOperations) {
        CHECK(contract.supports(op));
        CHECK(contract.supports(op, OptimizationTier::device, Quality::bitwise, true));
        CHECK(contract.supports(op, OptimizationTier::portable, Quality::bitwise, false));
    }

    // Emulated CUDA profile narrows max_tier back to portable.
    const auto emu_profile = strata::cuda_provider::snapshot(caps, {false, 86});
    const auto emu_contract = strata::cuda_provider::to_provider_contract(emu_profile, "sm_86");
    CHECK(emu_contract.consistent());
    CHECK(emu_contract.profile.emulated);
    CHECK(emu_contract.profile.max_tier == OptimizationTier::portable);
    CHECK(emu_contract.supports(OperationKind::moe, OptimizationTier::portable, Quality::bitwise, true));
    CHECK(!emu_contract.supports(OperationKind::moe, OptimizationTier::device, Quality::bitwise, true));

    // Honest NVFP4 capabilities: sm_120 supports mxf4nvf4 W4A4 prefill; emulated and sm_100 do not.
    CHECK(contract.supports_nvfp4_routed_decode());
    CHECK(contract.supports_nvfp4_prefill_w4a8());
    CHECK(contract.supports_nvfp4_prefill_w4a4());
    CHECK(contract.profile.nvfp4.dense_prefill_w4a4_tc);
    CHECK(!contract.profile.nvfp4.dense_decode);
    CHECK(emu_contract.supports_nvfp4_routed_decode());
    CHECK(emu_contract.supports_nvfp4_prefill_w4a8());
    CHECK(!emu_contract.supports_nvfp4_prefill_w4a4());
    const auto sm100_contract = strata::cuda_provider::to_provider_contract(
        strata::cuda_provider::snapshot({Backend::cuda, 100, limits, false}, {false, 0}), "sm_100");
    CHECK(sm100_contract.consistent());
    CHECK(sm100_contract.profile.max_tier == OptimizationTier::family);
    CHECK(sm100_contract.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, true));
    CHECK(!sm100_contract.supports(OperationKind::norms_rope, OptimizationTier::family, Quality::bitwise, true));
    CHECK(sm100_contract.supports(OperationKind::norms_rope, OptimizationTier::portable, Quality::bitwise, true));
    CHECK(sm100_contract.supports_nvfp4_routed_decode());
    CHECK(sm100_contract.supports_nvfp4_prefill_w4a8());
    CHECK(!sm100_contract.supports_nvfp4_prefill_w4a4());

    // Maxwell (sm_52) and Pascal sm_60 lack DP4A: portable tier only and no NVFP4 routed decode.
    const auto sm52_contract = strata::cuda_provider::to_provider_contract(
        strata::cuda_provider::snapshot({Backend::cuda, 52, limits, false}, {false, 0}), "sm_52");
    CHECK(sm52_contract.consistent());
    CHECK(sm52_contract.profile.max_tier == OptimizationTier::portable);
    CHECK(!sm52_contract.supports_nvfp4_routed_decode());
    CHECK(!sm52_contract.supports_nvfp4_prefill_w4a8());
    const auto sm60_contract = strata::cuda_provider::to_provider_contract(
        strata::cuda_provider::snapshot({Backend::cuda, 60, limits, false}, {false, 0}), "sm_60");
    CHECK(sm60_contract.consistent());
    CHECK(sm60_contract.profile.max_tier == OptimizationTier::portable);
    CHECK(!sm60_contract.supports_nvfp4_routed_decode());

    // C5: zero-SM or zero-VRAM CUDA snapshots fail closed (0 supported ops), and
    // unified-memory sm_121 (DGX Spark) does not advertise discrete hybrid VRAM/RAM split.
    DeviceLimits zero_sm = limits;
    zero_sm.processors = 0;
    const auto sm89_zero_sm = strata::cuda_provider::to_provider_contract(
        strata::cuda_provider::snapshot({Backend::cuda, 89, zero_sm, false}, {false, 0}), "sm_89");
    CHECK(sm89_zero_sm.consistent() && sm89_zero_sm.supported_count() == 0);
    DeviceLimits zero_vram = limits;
    zero_vram.memory_bytes = 0;
    const auto sm120_zero_vram = strata::cuda_provider::to_provider_contract(
        strata::cuda_provider::snapshot({Backend::cuda, 120, zero_vram, false}, {false, 0}), "sm_120");
    CHECK(sm120_zero_vram.consistent() && sm120_zero_vram.supported_count() == 0);
    const auto spark_uma = strata::cuda_provider::to_provider_contract(
        strata::cuda_provider::snapshot({Backend::cuda, 121, limits, true}, {false, 0}), "sm_121");
    CHECK(spark_uma.consistent() && spark_uma.profile.unified_memory());
    CHECK(spark_uma.supports(OperationKind::moe, OptimizationTier::device, Quality::bitwise, true));
    CHECK(!spark_uma.supports(OperationKind::moe, OptimizationTier::portable, Quality::bitwise, false));

    // Non-CUDA device rejected by CUDA adapter reports zero supported operations.
    const auto wrong = strata::cuda_provider::snapshot({Backend::hip, 1100, limits, false}, {});
    const auto wrong_contract = strata::cuda_provider::to_provider_contract(wrong, "gfx1100");
    CHECK(wrong_contract.backend == BackendKind::cuda);
    CHECK(wrong_contract.supported_count() == 0);
    CHECK(!wrong_contract.consistent());

    // Tier conversion matches cuda_provider::Tier ordering.
    CHECK(strata::cuda_provider::to_optimization_tier(strata::cuda_provider::Tier::portable) == OptimizationTier::portable);
    CHECK(strata::cuda_provider::to_optimization_tier(strata::cuda_provider::Tier::family) == OptimizationTier::family);
    CHECK(strata::cuda_provider::to_optimization_tier(strata::cuda_provider::Tier::device) == OptimizationTier::device);

    // Consistency check rejects a mismatched op tier exceeding profile max_tier.
    auto bad = contract;
    bad.profile.max_tier = OptimizationTier::portable;
    CHECK(!bad.consistent());

    // bounded_drift is accepted when max_quality is bitwise or bounded_drift, never unchecked.
    constexpr OperationSupport drift_only{
        OperationKind::attention, true, OptimizationTier::family, Quality::bounded_drift, false};
    static_assert(drift_only.accepts(OptimizationTier::family, Quality::bounded_drift, true));
    static_assert(!drift_only.accepts(OptimizationTier::family, Quality::bitwise, true));
    static_assert(!drift_only.accepts(OptimizationTier::family, Quality::bounded_drift, false));

    // qualify_schedule accepts CUDA 13.0+ sm_120+ with >= 160 SMs and rejects older/smaller/emulated devices.
    const strata::operations::PrefillSchedule req{true, true, true, true, true};
    const auto q_base = strata::cuda_provider::qualify_schedule(req, {120, 170, 13000, true, false, false, 101376});
    CHECK(q_base.routed_whole_stage);
    CHECK(q_base.gdn_inline_double_stage);
    const auto q_cuda131 = strata::cuda_provider::qualify_schedule(req, {120, 170, 13010, true, false, false, 101376});
    CHECK(q_cuda131.routed_whole_stage);
    CHECK(q_cuda131.gdn_inline_double_stage);
    const auto q_188sm = strata::cuda_provider::qualify_schedule(req, {120, 188, 13000, true, false, false, 101376});
    CHECK(q_188sm.routed_whole_stage);
    CHECK(q_188sm.gdn_inline_double_stage);
    const auto q_sm121 = strata::cuda_provider::qualify_schedule(req, {121, 160, 13010, true, false, false, 101376});
    CHECK(q_sm121.routed_whole_stage);
    CHECK(q_sm121.gdn_inline_double_stage);
    CHECK(!strata::cuda_provider::qualify_schedule(req, {100, 170, 13000, true, false, false, 101376}).any());
    CHECK(!strata::cuda_provider::qualify_schedule(req, {120, 84, 13000, true, false, false, 101376}).any());
    CHECK(!strata::cuda_provider::qualify_schedule(req, {120, 159, 13000, true, false, false, 101376}).any());
    CHECK(!strata::cuda_provider::qualify_schedule(req, {120, 170, 12080, true, false, false, 101376}).any());
    CHECK(!strata::cuda_provider::qualify_schedule(req, {120, 170, 13000, true, true, false, 101376}).any());
    CHECK(!strata::cuda_provider::qualify_schedule(req, {120, 170, 13000, false, false, false, 101376}).any());

    // Canonical compiled_backend() contract consistency.
    constexpr Backend cb = strata::execution::compiled_backend();
    static_assert(strata::execution::compiled_for(cb));
    static_assert(strata::execution::compiled_has_gpu() == (cb != Backend::cpu));
    CHECK(!strata::execution::compiled_backend_name().empty() &&
          strata::execution::compiled_backend_name() != "unknown");

    // EngineBuilder::with_provider() and qwen4_engine::compile_engine() enforce
    // OperationMask, optimization tier, quality, residency, and NVFP4 provider contracts.
    {
        using namespace strata::execution;
        ExecutionContract ec{};
        ec.numerical = NumericalContract::stock(Backend::cuda, true);
        ec.acceptance.max_verify_rows = 16;
        ec.acceptance.max_slots = 4;
        ec.acceptance.indexed_slots = true;
        ec.evidence_required = EvidenceKind::bitwise_parity;

        SchedulerConfig sched{};
        sched.backend_caps = {Backend::cuda, 32, 8, true, true, 16};
        sched.budget = {16, 24ull << 30, 1ull << 30};
        sched.placement_facts.native = true;
        sched.placement_facts.slots = 256;
        sched.placement_facts.total_slots = 256;
        sched.placement_facts.batch = 4;
        sched.placement_facts.kv = strata::memory::KvFormat::Fp16;
        sched.memory_policy.kv = strata::memory::KvFormat::Fp16;
        sched.memory_policy.total_slots = 256;
        sched.prepared.kv = strata::memory::KvFormat::Fp16;
        sched.prefill.depth = 16;
        sched.reported_device_code = 120;

        CHECK(EngineBuilder{}.with_provider(contract, OptimizationTier::family)
                             .with_contract(ec).with_scheduler(sched).build().ok());

        auto missing_rec = contract;
        missing_rec.operations[static_cast<std::size_t>(OperationKind::recurrence)].supported = false;
        CHECK(EngineBuilder{}.with_provider(missing_rec).with_contract(ec).with_scheduler(sched).build().error ==
              BuildError::backend_mismatch);

        const OperationMask no_rec = static_cast<OperationMask>(
            kAllOperationMask & ~operation_bit(OperationKind::recurrence));
        CHECK(EngineBuilder{}.with_provider(missing_rec, OptimizationTier::portable, no_rec)
                             .with_contract(ec).with_scheduler(sched).build().ok());

        // Empty or unknown-bit operation masks fail closed.
        CHECK(!EngineBuilder::validate_against_provider(contract, ec, true, OptimizationTier::portable, OperationMask{0}));
        CHECK(!EngineBuilder::validate_against_provider(contract, ec, true, OptimizationTier::portable, OperationMask{0x40u}));

        // Tier, quality, and hybrid residency mismatches rejected.
        auto low_tier = contract;
        low_tier.operations[static_cast<std::size_t>(OperationKind::norms_rope)].max_tier = OptimizationTier::portable;
        CHECK(EngineBuilder{}.with_provider(low_tier, OptimizationTier::device)
                             .with_contract(ec).with_scheduler(sched).build().error == BuildError::backend_mismatch);
        auto low_qual = contract;
        low_qual.operations[static_cast<std::size_t>(OperationKind::attention)].max_quality = Quality::bounded_drift;
        CHECK(EngineBuilder{}.with_provider(low_qual)
                             .with_contract(ec).with_scheduler(sched).build().error == BuildError::backend_mismatch);

        auto no_hyb = contract;
        no_hyb.operations[static_cast<std::size_t>(OperationKind::moe)].supports_hybrid = false;
        auto hyb_ec = ec;
        hyb_ec.numerical = NumericalContract::stock(Backend::cuda, false);
        auto hyb_sched = sched;
        hyb_sched.placement_facts.slots = 64;
        CHECK(EngineBuilder{}.with_provider(no_hyb)
                             .with_contract(hyb_ec).with_scheduler(hyb_sched).build().error == BuildError::backend_mismatch);

        // NVFP4 provider enforcement through EngineBuilder::build() (sm_52 / Metal rejected).
        Nvfp4WeightConfig nv{};
        nv.enabled = true;
        nv.gate_up_type = static_cast<int>(strata::quant::Type::NVFP4);
        nv.down_type = static_cast<int>(strata::quant::Type::NVFP4);
        nv.has_scale_tail = true;
        nv.has_input_scale = true;
        nv.input_scale_valid = true;
        nv.fp4_tc_available = true;
        nv.requested_prefill = Nvfp4PrefillPolicy::w4a4;

        auto sm52_sched = sched; sm52_sched.reported_device_code = 52;
        CHECK(EngineBuilder{}.with_provider(sm52_contract).with_contract(ec).with_scheduler(sm52_sched)
                             .with_model(strata::models::qwen4::kDescriptor).with_nvfp4(nv).build().error ==
              BuildError::backend_unsupported_nvfp4);

        const auto metal_m4 = strata::metal_provider::to_provider_contract(
            {"apple-m4", 10, 32000000000ull, 24000000000ull, 0, 32768, 1024, true, true, true});
        auto m4_ec = ec; m4_ec.numerical = NumericalContract::stock(Backend::metal, true);
        auto m4_sched = sched; m4_sched.backend_caps.backend = Backend::metal; m4_sched.reported_device_code = 10;
        CHECK(EngineBuilder{}.with_provider(metal_m4).with_contract(m4_ec).with_scheduler(m4_sched)
                             .with_model(strata::models::qwen4::kDescriptor).with_nvfp4(nv).build().error ==
              BuildError::backend_unsupported_nvfp4);

        // qwen4_engine::compile_engine() forwards required_tier and required_ops into with_provider().
        EngineSpec sp{};
        sp.provider = &missing_rec;
        sp.model = strata::models::qwen4::kDescriptor;
        sp.contract = ec;
        sp.scheduler = sched;
        CHECK(compile_engine(sp).error == BuildError::backend_mismatch);
        // Non-Qwen4 model requiring only non-recurrence ops passes when recurrence is absent.
        sp.model = strata::models::ModelFamilyDescriptor{};
        sp.required_ops = no_rec;
        CHECK(compile_engine(sp).ok());
        sp.model = strata::models::qwen4::kDescriptor;
        sp.provider = &low_tier;
        sp.required_ops = kAllOperationMask;
        sp.required_tier = OptimizationTier::device;
        CHECK(compile_engine(sp).error == BuildError::backend_mismatch);
    }

    std::printf("backend_provider_test: ok\n");
    return 0;
}
