#include "backends/hip/provider.hpp"

#include <cstdio>
#include <cstdlib>
#include <type_traits>

using namespace strata::backends;
using namespace strata::hip_provider;
using strata::execution::Quality;

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
        std::exit(1); \
    } \
} while (false)

int main() {
    static_assert(std::is_trivially_copyable_v<DeviceSnapshot>);
    static_assert(std::is_trivially_copyable_v<RoutingPolicy>);

    constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

    // Family classification covers RDNA1/2/3/3.5/4, CDNA, gfx906, and feature suffixes.
    CHECK(classify_family("gfx1010") == ArchFamily::rdna1);
    CHECK(classify_family("gfx1030:xnack-") == ArchFamily::rdna2);
    CHECK(classify_family("gfx1031") == ArchFamily::rdna2);
    CHECK(classify_family("gfx1100") == ArchFamily::rdna3);
    CHECK(classify_family("gfx1151:sramecc-:xnack-") == ArchFamily::rdna3_5);
    CHECK(classify_family("gfx1201") == ArchFamily::rdna4);
    CHECK(classify_family("gfx942") == ArchFamily::cdna);
    CHECK(classify_family("gfx906") == ArchFamily::gfx906);
    CHECK(classify_family("gfx9999") == ArchFamily::unsupported);

    // RX 7900 XTX: xtx_q4 eligible, NOT r9700, NOT rdna23, VMM default ON on Linux ROCm 6+.
    const DeviceSnapshot xtx{"gfx1100", "AMD Radeon RX 7900 XTX", 96, 32, 24 * kGiB, false, true, 0x744c, 6, 1100};
    const auto xtx_r = resolve_routing(xtx);
    CHECK(xtx_r.family == ArchFamily::rdna3);
    CHECK(xtx_r.wmma && !xtx_r.wave64_compat);
    CHECK(!xtx_r.rdna23_default && !xtx_r.rdna23_eligible);
    CHECK(xtx_r.xtx_q4_eligible && !xtx_r.r9700_q4_eligible);
    CHECK(xtx_r.vmm_default_on && !xtx_r.community_simt2_default);
    const auto xtx_c = to_provider_contract(xtx);
    CHECK(xtx_c.consistent());
    CHECK(xtx_c.backend == BackendKind::hip);
    CHECK(xtx_c.profile.max_tier == OptimizationTier::device);
    CHECK(xtx_c.supported_count() == kOperationCount);
    CHECK(xtx_c.supports(OperationKind::moe, OptimizationTier::device, Quality::bitwise, true));
    CHECK(xtx_c.supports(OperationKind::norms_rope, OptimizationTier::portable, Quality::bitwise, true));
    CHECK(!xtx_c.supports(OperationKind::norms_rope, OptimizationTier::device, Quality::bitwise, true));
    CHECK(xtx_c.supports_nvfp4_routed_decode());
    CHECK(xtx_c.supports_nvfp4_prefill_w4a8());
    CHECK(!xtx_c.supports_nvfp4_prefill_w4a4());

    // RX 7900 XT: rdna23 eligible (still OFF by default), NOT xtx_q4.
    const DeviceSnapshot xt{"gfx1100", "AMD Radeon RX 7900 XT", 84, 32, 20 * kGiB, false, true, 0x744c, 6, 1100};
    const auto xt_r = resolve_routing(xt);
    CHECK(!xt_r.rdna23_default && xt_r.rdna23_eligible && !xt_r.xtx_q4_eligible);

    // RX 6700 XT (gfx1031): RDNA2, VMM default OFF on Linux, simt2 default ON, rdna23 eligible.
    const DeviceSnapshot rx6700xt{"gfx1031", "AMD Radeon RX 6700 XT", 40, 32, 12 * kGiB, false, true, 0x73df, 7, 1031};
    const auto r67_r = resolve_routing(rx6700xt);
    CHECK(r67_r.family == ArchFamily::rdna2);
    CHECK(!r67_r.wmma && r67_r.rdna23_eligible && !r67_r.rdna23_default);
    CHECK(!r67_r.vmm_default_on && r67_r.community_simt2_default);
    // Windows does not enable HIP VMM by default either.
    DeviceSnapshot xtx_win = xtx;
    xtx_win.linux_host = false;
    CHECK(!vmm_default_on(xtx_win));

    // Radeon AI PRO R9700 (gfx1201, 64 CUs, 32 GiB discrete): r9700_q4 eligible.
    const DeviceSnapshot r9700{"gfx1201", "AMD Radeon AI PRO R9700", 64, 32, 32 * kGiB, false, true, 0x7550, 7, 1201};
    const auto r97_r = resolve_routing(r9700);
    CHECK(r97_r.family == ArchFamily::rdna4 && r97_r.wmma && r97_r.r9700_q4_eligible && r97_r.vmm_default_on);
    const auto r97_c = to_provider_contract(r9700);
    CHECK(r97_c.supports_nvfp4_routed_decode());
    CHECK(!r97_c.supports_nvfp4_prefill_w4a8() && !r97_c.supports_nvfp4_prefill_w4a4());
    // RX 9070 XT (16 GiB) is NOT R9700 eligible.
    DeviceSnapshot rx9070xt = r9700;
    rx9070xt.memory_bytes = 16 * kGiB;
    CHECK(!r9700_q4_eligible(rx9070xt));

    // Strix Halo (gfx1151, integrated): WMMA enabled, unified memory true, family tier.
    const DeviceSnapshot strix{"gfx1151", "AMD Radeon 8060S", 40, 32, 96 * kGiB, true, true, 0, 7, 1151};
    const auto strix_c = to_provider_contract(strix);
    CHECK(strix_c.consistent() && strix_c.profile.unified_memory());
    CHECK(strix_c.profile.max_tier == OptimizationTier::family);
    CHECK(resolve_routing(strix).wmma && !resolve_routing(strix).r9700_q4_eligible);

    // gfx906: wave64 compat, no WMMA, VMM default OFF, portable tier, no NVFP4 routed decode.
    const DeviceSnapshot vega{"gfx906:sramecc+:xnack-", "MI50", 60, 64, 32 * kGiB, false, true, 0, 6, 906};
    const auto vega_r = resolve_routing(vega);
    CHECK(vega_r.family == ArchFamily::gfx906 && vega_r.wave64_compat && !vega_r.wmma && !vega_r.vmm_default_on);
    const auto vega_c = to_provider_contract(vega);
    CHECK(vega_c.consistent());
    CHECK(vega_c.profile.max_tier == OptimizationTier::portable);
    CHECK(!vega_c.supports_nvfp4_routed_decode());
    CHECK(!vega_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, true));

    // RDNA1 (gfx1010): portable tier only, no NVFP4 routed decode.
    const DeviceSnapshot rdna1{"gfx1010", "AMD Radeon RX 5700 XT", 40, 32, 8 * kGiB, false, true, 0, 6, 1010};
    const auto rdna1_c = to_provider_contract(rdna1);
    CHECK(rdna1_c.consistent() && rdna1_c.profile.max_tier == OptimizationTier::portable);
    CHECK(!rdna1_c.supports_nvfp4_routed_decode());

    // Unified Strix Halo does not advertise discrete hybrid VRAM/RAM split.
    CHECK(!strix_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, false));
    CHECK(strix_c.supports(OperationKind::moe, OptimizationTier::family, Quality::bitwise, true));

    // Unsupported gfx target or zero-CU/zero-VRAM snapshot advertises zero operations.
    const DeviceSnapshot unk{"gfx1152", "Unknown", 16, 32, 8 * kGiB, true, true, 0, 7, 1152};
    const auto unk_c = to_provider_contract(unk);
    CHECK(unk_c.consistent() && unk_c.supported_count() == 0);
    DeviceSnapshot zero_cu = xtx;
    zero_cu.processors = 0;
    CHECK(to_provider_contract(zero_cu).supported_count() == 0);
    DeviceSnapshot zero_mem = xtx;
    zero_mem.memory_bytes = 0;
    CHECK(to_provider_contract(zero_mem).supported_count() == 0);

    std::printf("hip_provider_test: ok\n");
    return 0;
}
