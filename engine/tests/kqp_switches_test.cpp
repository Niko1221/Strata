// Host unit test for strata/core/kqp_switches.hpp (no GPU required).
#include "strata/core/kqp_switches.hpp"

#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>

using namespace strata::core;

int main() {
    // 1. Device matching and clean refusal on unsupported devices
    assert(kqp_metal_device_ok("Apple M5 Max"));
    assert(kqp_metal_device_ok("Apple M4 Max"));
    assert(kqp_metal_device_ok("Apple M1 Ultra"));
    assert(!kqp_metal_device_ok("NVIDIA GeForce RTX 5080"));
    assert(!kqp_metal_device_ok("AMD Radeon RX 7900 XTX"));
    assert(!kqp_metal_device_ok(""));

    assert(kqp_spill_device_ok(true, 16ull << 30));
    assert(kqp_spill_device_ok(true, 8ull << 30));
    assert(!kqp_spill_device_ok(false, 128ull << 30));  // UMA / integrated must refuse cleanly
    assert(!kqp_spill_device_ok(true, 0));

    // 2. Uniform vs calibrated STRP detection (40 x 256)
    const int64_t NL = 40, NE = 256;
    std::vector<std::pair<int32_t, int32_t>> empty_prof;
    assert(kqp_profile_is_uniform(empty_prof, NL, NE));

    std::vector<std::pair<int32_t, int32_t>> exp_major;
    exp_major.reserve((size_t) (NL * NE));
    for (int32_t e = 0; e < NE; ++e)
        for (int32_t l = 0; l < NL; ++l) exp_major.emplace_back(l, e);
    assert(kqp_profile_is_uniform(exp_major, NL, NE));

    std::vector<std::pair<int32_t, int32_t>> lay_major;
    lay_major.reserve((size_t) (NL * NE));
    for (int32_t l = 0; l < NL; ++l)
        for (int32_t e = 0; e < NE; ++e) lay_major.emplace_back(l, e);
    assert(kqp_profile_is_uniform(lay_major, NL, NE));

    auto calibrated = exp_major;
    std::swap(calibrated[0], calibrated[500]);
    assert(!kqp_profile_is_uniform(calibrated, NL, NE));

    // 3. Extended fast-adapt coverage & Zipf-head hot-set pin rules
    assert(!kqp_spill_fast_adapt_applies(0.10));
    assert(kqp_spill_fast_adapt_applies(0.38));  // 8 GB Q3_K_XXS
    assert(kqp_spill_fast_adapt_applies(0.63));  // 16 GB Q4_K_S
    assert(kqp_spill_fast_adapt_applies(0.73));  // 16 GB Q3_K_XL
    assert(kqp_spill_fast_adapt_applies(0.85));  // 16 GB Q3_K
    assert(!kqp_spill_fast_adapt_applies(1.00)); // all-resident

    assert(kqp_spill_pin_frac(0.63, false) == 0.0);  // never pin uniform placeholder
    assert(kqp_spill_pin_frac(0.63, true) == 0.35);  // 16 GB spill
    assert(kqp_spill_pin_frac(0.38, true) == 0.20);  // 8 GB spill
    assert(kqp_spill_pin_frac(0.10, true) == 0.0);   // tiny cache: no blind pin

    // 4. Hybrid CPU+PCIe in fast mode vs all-GPU in EXACT mode
    assert(kqp_spill_want_all_gpu(true, 0, 0.38, 8.0));    // EXACT always forces all-GPU (0% CPU rounding)
    assert(kqp_spill_want_all_gpu(true, 16, 0.38, 8.0));   // EXACT in batch too
    assert(!kqp_spill_want_all_gpu(false, 0, 0.63, 44.5)); // Fast mode keeps CPU+GPU resident overlap
    assert(!kqp_spill_want_all_gpu(false, 0, 0.63, 8.0));  // RTX 5060 Ti PCIe 3.0 x8 -> hybrid CPU+PCIe
    assert(!kqp_spill_want_all_gpu(false, 0, 0.38, 44.5)); // 8 GB cap C1 -> hybrid CPU+PCIe (~2x miss BW)
    assert(!kqp_spill_want_all_gpu(false, 16, 0.63, 44.5));// Parallel batch -> hybrid CPU+PCIe

    std::printf("kqp_switches_test: ALL PASS\n");
    return 0;
}
