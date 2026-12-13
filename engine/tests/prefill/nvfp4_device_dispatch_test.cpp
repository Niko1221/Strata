// Host policy test: alternating heterogeneous device capabilities must not change the resolved path.
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>

int main() {
    using strata::prefill::Nvfp4PrefillPath;
    using strata::prefill::resolve_nvfp4_prefill_path;
    for (int first = 0; first < 2; ++first) {
        for (int i = 0; i < 10; ++i) {
            const bool blackwell = ((i + first) & 1) != 0;
            bool degraded = false;
            const auto path = resolve_nvfp4_prefill_path("w4a4", blackwell, false, &degraded, true);
            assert(path == (blackwell ? Nvfp4PrefillPath::FusedW4A4 : Nvfp4PrefillPath::FusedW4A8));
            assert(degraded == !blackwell);
            assert(resolve_nvfp4_prefill_path("w4a8", blackwell, false) == Nvfp4PrefillPath::FusedW4A8);
            assert(resolve_nvfp4_prefill_path("fp16", blackwell, false) == Nvfp4PrefillPath::LegacyMmqOrF16);
        }
    }
    bool degraded = false;
    assert(resolve_nvfp4_prefill_path("w4a4", true, false, &degraded, false) == Nvfp4PrefillPath::FusedW4A8);
    assert(degraded);
    std::puts("PASS: alternating NVFP4 capability policy, both orders and input-scale guard");
}
