// engine/tests/q4lite/q4_specmoeoff_test.cpp - Unit tests for Phase 2 PR 2.3 (SpecMoEOff++ & MoRE):
//   1. Switch default-OFF contract (STRATA_Q4_ARCH unset -> all switches OFF).
//   2. CPU MoE pool (AVX-512 / AVX2 / NEON / Scalar) parity vs scalar reference & GPU q4_moe.cu across ALL 8 S_K codecs (1..8).
//   3. Batch PLE row hash (EOS cut + ple_image_token_id rules) & compact 72-B IQ4_NL GPU dequant 0-ULP bit-exactness.
//   4. SpecMoEOff DynDraftKController rolling-EMA solver k*(s) in {2, 3, 4, 6, 8}.
#include "q4_specmoeoff.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>

int main() {
    // 1. Default-OFF switch check (when env vars are unset in test environment)
    if (!std::getenv("STRATA_Q4_ARCH") && !std::getenv("STRATA_Q4_SPECMOEOFF") &&
        !std::getenv("STRATA_Q4_MORE_PREFETCH") && !std::getenv("STRATA_Q4_PLE_SPEC_BATCH") &&
        !std::getenv("STRATA_Q4_ASYNC_ELASTIC") && !std::getenv("STRATA_Q4_DYN_DRAFT_K")) {
        if (strata::q4lite::specmoeoff::specmoeoff_on() ||
            strata::q4lite::specmoeoff::more_prefetch_on() ||
            strata::q4lite::specmoeoff::ple_spec_batch_on() ||
            strata::q4lite::specmoeoff::async_elastic_on() ||
            strata::q4lite::specmoeoff::dyn_draft_k_on()) {
            std::fprintf(stderr, "q4_specmoeoff_test: FAIL default-OFF contract violated!\n");
            return 1;
        }
        std::printf("[PASS] Default-OFF switch contract verified\n");
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("q4_specmoeoff_test: no GPU available, running CPU-only checks\n");
        strata::q4lite::specmoeoff::DynDraftKController c(true);
        c.set_latency_priors(0.65, 0.0, 12.0, 1.5, 0.02);
        for (int r = 0; r < 10; ++r) c.observe(6, 7, 0.65, 22.5, 4096);
        if (c.choose_k(4096, 8) < 6) return 1;
        return 0;
    }

    std::string report;
    const bool ok = strata::q4lite::specmoeoff::specmoeoff_selftest(0, report);
    std::printf("%s", report.c_str());
    if (!ok) {
        std::fprintf(stderr, "q4_specmoeoff_test: FAILED\n");
        return 1;
    }
    std::printf("q4_specmoeoff_test: ALL PASS\n");
    return 0;
}
