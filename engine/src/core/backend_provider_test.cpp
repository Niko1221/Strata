#include "strata/backends/provider.hpp"
#include "backends/cuda/provider.hpp"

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
    CHECK(sm100_contract.supports_nvfp4_routed_decode());
    CHECK(sm100_contract.supports_nvfp4_prefill_w4a8());
    CHECK(!sm100_contract.supports_nvfp4_prefill_w4a4());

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

    std::printf("backend_provider_test: ok\n");
    return 0;
}
