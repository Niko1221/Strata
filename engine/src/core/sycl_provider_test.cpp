#include "backends/sycl/provider.hpp"

#include <cstdio>
#include <cstdlib>
#include <type_traits>

using namespace strata::backends;
using namespace strata::sycl_provider;
using strata::execution::Quality;

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
        std::exit(1); \
    } \
} while (false)

int main() {
    static_assert(std::is_trivially_copyable_v<ConvergenceEntry>);
    static_assert(std::is_trivially_copyable_v<DeviceSnapshot>);
    static_assert(std::is_trivially_copyable_v<DispatchPolicy>);

    // Verify forked-file convergence manifest counts and uniqueness.
    static_assert(kConvergenceManifest.size() == 15);
    static_assert(count_convergence(ConvergenceKind::hand_merged_host) == 3);
    static_assert(count_convergence(ConvergenceKind::forked_host) == 7);
    static_assert(count_convergence(ConvergenceKind::dpct_migrated) == 2);
    static_assert(count_convergence(ConvergenceKind::sycl_only_kernel) == 3);
    for (std::size_t i = 0; i < kConvergenceManifest.size(); ++i) {
        CHECK(kConvergenceManifest[i].sycl_path.find("engine/sycl/src/") == 0);
        for (std::size_t j = i + 1; j < kConvergenceManifest.size(); ++j) {
            CHECK(kConvergenceManifest[i].sycl_path != kConvergenceManifest[j].sycl_path);
        }
    }

    constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

    // Battlemage (Arc Pro B70 / bmg-g31) with Level Zero loader: Xe2 ESIMD + TLA eligible.
    const DeviceSnapshot b70{"bmg-g31", 32, 16, 32 * kGiB, false, 65536, 1024, true};
    const auto b70_p = resolve_policy(b70);
    CHECK(b70_p.family == DeviceFamily::battlemage);
    CHECK(!b70_p.xmx_sg8_only && b70_p.xmx_sg16_xe2 && b70_p.esimd_i8_eligible && b70_p.tla_bmg_eligible);
    CHECK(!b70_p.igpu_conservative_chunks && b70_p.max_prompt_chunk == 2048);
    CHECK(b70_p.default_window_max_t == 8);
    const auto b70_c = to_provider_contract(b70);
    CHECK(b70_c.consistent());
    CHECK(b70_c.backend == BackendKind::sycl);
    CHECK(b70_c.profile.max_tier == OptimizationTier::device);
    CHECK(b70_c.supported_count() == kOperationCount);
    CHECK(b70_c.supports(OperationKind::moe, OptimizationTier::device, Quality::bitwise, true));
    CHECK(b70_c.supports(OperationKind::norms_rope, OptimizationTier::portable, Quality::bitwise, true));
    CHECK(!b70_c.supports(OperationKind::norms_rope, OptimizationTier::device, Quality::bitwise, true));
    CHECK(b70_c.supports_nvfp4_routed_decode());
    CHECK(b70_c.profile.nvfp4.dense_decode);
    CHECK(!b70_c.supports_nvfp4_prefill_w4a8() && !b70_c.supports_nvfp4_prefill_w4a4());

    // Battlemage without Level Zero loader disables TLA while keeping ESIMD.
    DeviceSnapshot b70_no_ze = b70;
    b70_no_ze.ze_loader_available = false;
    CHECK(!resolve_policy(b70_no_ze).tla_bmg_eligible && resolve_policy(b70_no_ze).esimd_i8_eligible);

    // Alchemist (acm-g10): SG8 only, no Xe2 ESIMD, no TLA, family tier.
    const DeviceSnapshot acm{"acm-g10", 32, 8, 16 * kGiB, false, 65536, 1024, true};
    const auto acm_p = resolve_policy(acm);
    CHECK(acm_p.family == DeviceFamily::alchemist);
    CHECK(acm_p.xmx_sg8_only && !acm_p.xmx_sg16_xe2 && !acm_p.esimd_i8_eligible && !acm_p.tla_bmg_eligible);
    const auto acm_c = to_provider_contract(acm);
    CHECK(acm_c.consistent() && acm_c.profile.max_tier == OptimizationTier::family);

    // Lunar Lake Xe2 iGPU: unified memory, conservative chunking & larger host reserve.
    const DeviceSnapshot lnl{"lnl-m", 8, 16, 16 * kGiB, true, 65536, 1024, true};
    const auto lnl_p = resolve_policy(lnl);
    CHECK(lnl_p.family == DeviceFamily::igpu_xe2);
    CHECK(lnl_p.igpu_conservative_chunks && lnl_p.max_prompt_chunk == 512);
    CHECK(lnl_p.cache_reserve_bytes == 4 * kGiB);
    const auto lnl_c = to_provider_contract(lnl);
    CHECK(lnl_c.consistent() && lnl_c.profile.unified_memory());
    CHECK(!lnl_c.supports(OperationKind::moe, OptimizationTier::portable, Quality::bitwise, false));

    // Legacy Intel iGPU (Meteor Lake / Arrow Lake): portable tier only, no NVFP4.
    const DeviceSnapshot mtl{"mtl-u", 8, 16, 16 * kGiB, true, 65536, 1024, false};
    const auto mtl_c = to_provider_contract(mtl);
    CHECK(mtl_c.consistent() && mtl_c.profile.max_tier == OptimizationTier::portable);
    CHECK(!mtl_c.supports_nvfp4_routed_decode());
    CHECK(!mtl_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, true));

    // Xe-HPC (PVC): family tier, no Battlemage/Alchemist NVFP4 decode.
    const DeviceSnapshot pvc{"pvc", 64, 16, 64 * kGiB, false, 65536, 1024, true};
    const auto pvc_c = to_provider_contract(pvc);
    CHECK(pvc_c.consistent() && pvc_c.profile.max_tier == OptimizationTier::family);
    CHECK(!pvc_c.supports_nvfp4_routed_decode());

    // Unsupported target or zero-VRAM snapshot advertises zero operations.
    const DeviceSnapshot unk{"", 0, 16, 0, false, 0, 0, false};
    const auto unk_c = to_provider_contract(unk);
    CHECK(unk_c.consistent() && unk_c.supported_count() == 0);
    DeviceSnapshot b70_nomem = b70;
    b70_nomem.memory_bytes = 0;
    CHECK(to_provider_contract(b70_nomem).supported_count() == 0);

    std::printf("sycl_provider_test: ok\n");
    return 0;
}
