#include "strata/prefill/dense_dp4a_rule.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using namespace strata::prefill::dense_dp4a;

    // Measured non-TC Turing sm_75 cards (GTX 16xx) -> auto ON
    assert(enabled(-1, 7, 5, "NVIDIA GeForce GTX 1660 SUPER"));
    assert(enabled(-1, 7, 5, "NVIDIA GeForce GTX 1660 Ti"));
    assert(enabled(-1, 7, 5, "NVIDIA GeForce GTX 1650"));

    // Tensor-Core sm_75 cards -> auto OFF
    assert(!enabled(-1, 7, 5, "NVIDIA GeForce RTX 2080 Ti"));
    assert(!enabled(-1, 7, 5, "NVIDIA GeForce RTX 2060"));
    assert(!enabled(-1, 7, 5, "Tesla T4"));
    assert(!enabled(-1, 7, 5, "Quadro RTX 5000"));
    assert(!enabled(-1, 7, 5, "NVIDIA TITAN RTX"));

    // Unmeasured cards stay OFF by default (opt-in via STRATA_PREFILL_DENSE_DP4A=1 on sm_61+)
    assert(!enabled(-1, 7, 5, "Quadro T1000"));
    assert(enabled(1,   7, 5, "Quadro T1000"));
    assert(!enabled(-1, 6, 1, "NVIDIA GeForce GTX 1080 Ti"));
    assert(enabled(1,   6, 1, "NVIDIA GeForce GTX 1080 Ti"));
    assert(!enabled(-1, 6, 0, "Tesla P100-PCIE-16GB"));
    assert(!enabled(1,  6, 0, "Tesla P100-PCIE-16GB")); // sm_60 lacks __dp4a

    // Volta / Ampere / Ada / Hopper / Blackwell -> auto OFF
    assert(!enabled(-1, 7, 0, "Tesla V100-SXM2-32GB"));
    assert(!enabled(-1, 8, 6, "NVIDIA GeForce RTX 3060"));
    assert(!enabled(-1, 8, 9, "NVIDIA GeForce RTX 4090"));
    assert(!enabled(-1, 12, 0, "NVIDIA GeForce RTX 5090"));

    // Explicit env overrides
    assert(!enabled(0, 7, 5, "NVIDIA GeForce GTX 1660 SUPER"));
    assert(enabled(1,  8, 6, "NVIDIA GeForce RTX 3060"));

    // Shape checks
    assert(shape_ok(8, 2048, 2048, 4096, 0));
    assert(shape_ok(13, 2048, 8192, 2048, 0));
    assert(!shape_ok(8, 16, 2048, 4096, 0));
    assert(!shape_ok(23, 2048, 512, 2048, 0));
    assert(!shape_ok(8, 2048, 2048, 4096, 4160));

    std::printf("dense_dp4a_rule_test: ALL PASSED\n");
    return 0;
}
