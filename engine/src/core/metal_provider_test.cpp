#include "backends/metal/provider.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

using namespace strata::backends;
using namespace strata::metal_provider;
using strata::execution::Quality;

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
        std::exit(1); \
    } \
} while (false)

static bool approx(double a, double b, double tol = 1e6) {
    return std::fabs(a - b) <= tol;
}

int main() {
    static_assert(std::is_trivially_copyable_v<StubManifestEntry>);
    static_assert(std::is_trivially_copyable_v<DeviceSnapshot>);
    static_assert(std::is_trivially_copyable_v<ResidencyCapabilities>);

    // Verify stub retirement manifest counts and uniqueness.
    static_assert(kStubManifest.size() == 18);
    static_assert(count_stubs(StubCategory::generated) == 1);
    static_assert(count_stubs(StubCategory::version_bridge) == 6);
    static_assert(count_stubs(StubCategory::feature_noop) == 3);
    static_assert(count_stubs(StubCategory::cuda_only_noop) == 8);
    for (std::size_t i = 0; i < kStubManifest.size(); ++i) {
        CHECK(!kStubManifest[i].path.empty());
        CHECK(kStubManifest[i].path.find("engine/metal/src/engine/stubs") == 0);
        for (std::size_t j = i + 1; j < kStubManifest.size(); ++j) {
            CHECK(kStubManifest[i].path != kStubManifest[j].path);
        }
    }

    // 32 GB M4 unified-memory profile (< kBigMacBytes uses max(7 GB, 15% RAM)).
    const DeviceSnapshot m4{"apple-m4", 10, 32000000000ull, 24000000000ull, 0, 32768, 1024, true, true, true};
    const auto m4_res = resolve_residency(m4);
    CHECK(m4_res.unified_memory && m4_res.residency_sets && m4_res.ssd_streaming);
    CHECK(approx(m4_res.keep_free_bytes, 7.0 * kGB));
    CHECK(approx(m4_res.anonymous_footprint_cap_bytes, 24.0 * kGB));
    CHECK(approx(m4_res.resident_cap_bytes, 24.0 * kGB));

    const auto m4_c = to_provider_contract(m4);
    CHECK(m4_c.consistent());
    CHECK(m4_c.backend == BackendKind::metal);
    CHECK(m4_c.profile.unified_memory());
    CHECK(m4_c.profile.max_tier == OptimizationTier::family);
    CHECK(m4_c.supported_count() == kOperationCount);
    CHECK(m4_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, false));
    CHECK(!m4_c.supports_nvfp4_routed_decode());
    CHECK(!m4_c.supports_nvfp4_prefill_w4a8());
    CHECK(!m4_c.supports_nvfp4_prefill_w4a4());

    // 128 GB M5 Max profile (>= kBigMacBytes respects 40% leave share and file-cache floor + 12 GB).
    const DeviceSnapshot m5{"apple-m5-max", 40, 128000000000ull, 96000000000ull, 37200000000ull, 32768, 1024, true, true, true};
    const auto m5_res = resolve_residency(m5);
    CHECK(approx(m5_res.keep_free_bytes, 0.15 * 128.0 * kGB));
    CHECK(approx(m5_res.anonymous_footprint_cap_bytes, 128.0 * kGB - 0.40 * 128.0 * kGB));
    CHECK(approx(m5_res.resident_cap_bytes, 128.0 * kGB - 0.30 * 128.0 * kGB));

    // High filecache_min pushes footprint cap lower than the 40% rule.
    const auto m5_floor = footprint_cap_bytes(128000000000ull, 96000000000ull, 60000000000ull);
    CHECK(approx(m5_floor, 128.0 * kGB - 72.0 * kGB));

    // Device without SSD streaming rejects hybrid placement.
    DeviceSnapshot no_stream = m4;
    no_stream.supports_ssd_streaming = false;
    const auto ns_c = to_provider_contract(no_stream);
    CHECK(ns_c.consistent());
    CHECK(ns_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, true));
    CHECK(!ns_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, false));

    // Norms/RoPE and recurrence honestly declare portable tier (not family).
    CHECK(m4_c.supports(OperationKind::norms_rope, OptimizationTier::portable, Quality::bitwise, false));
    CHECK(!m4_c.supports(OperationKind::norms_rope, OptimizationTier::family, Quality::bitwise, false));

    // Device without BF16 support degrades honestly to bounded_drift quality.
    DeviceSnapshot no_bf16 = m4;
    no_bf16.supports_bfloat16 = false;
    const auto nbf_c = to_provider_contract(no_bf16);
    CHECK(nbf_c.consistent());
    CHECK(!nbf_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, true));
    CHECK(nbf_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bounded_drift, true));

    // Device without Metal residency sets caps tier honestly at portable.
    DeviceSnapshot no_res = m4;
    no_res.supports_residency_sets = false;
    const auto nres_c = to_provider_contract(no_res);
    CHECK(nres_c.consistent() && nres_c.profile.max_tier == OptimizationTier::portable);
    CHECK(!nres_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, true));
    CHECK(nres_c.supports(OperationKind::moe, OptimizationTier::portable, Quality::bitwise, true));

    // Uninitialized device reports zero supported operations.
    const DeviceSnapshot empty{};
    const auto empty_c = to_provider_contract(empty);
    CHECK(empty_c.consistent() && empty_c.supported_count() == 0);

    std::printf("metal_provider_test: ok\n");
    return 0;
}
