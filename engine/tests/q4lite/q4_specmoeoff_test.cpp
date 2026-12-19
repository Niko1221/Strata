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

    // 1b. Verify-window graph capture guard (both linear MTP win_req and DFlash2 tree_req must stay eager when SpecMoEOff++ hybrid MoE is active,
    //     while full-VRAM cards [experts_host == 0] and switch-off runs keep verify CUDA graphs).
#ifdef Q4_SPECMOEOFF_HAS_WIN_GRAPH_GUARD
    {
        using strata::q4lite::specmoeoff::hybrid_verify_window_active;
        using strata::q4lite::specmoeoff::verify_window_graphs_allowed;
        const bool partial_t8  = hybrid_verify_window_active(true, true, 6912, false, 8);
        const bool partial_t16 = hybrid_verify_window_active(true, true, 6912, false, 16);
        const bool full_vram   = hybrid_verify_window_active(true, true, 0,    false, 16);
        const bool switch_off  = hybrid_verify_window_active(false, true, 6912, false, 16);
        const bool ssd_stager  = hybrid_verify_window_active(true, true, 6912, true,  16);
        const bool single_tok  = hybrid_verify_window_active(true, true, 6912, false, 1);
        const bool wide_win    = hybrid_verify_window_active(true, true, 6912, false, 32);
        if (!partial_t8 || !partial_t16 || full_vram || switch_off || ssd_stager || single_tok || wide_win ||
            verify_window_graphs_allowed(true, false, partial_t8) ||
            verify_window_graphs_allowed(true, false, partial_t16) ||
            !verify_window_graphs_allowed(true, false, full_vram) ||
            !verify_window_graphs_allowed(true, false, switch_off) ||
            verify_window_graphs_allowed(false, false, false) ||
            verify_window_graphs_allowed(true, true, false)) {
            std::fprintf(stderr, "q4_specmoeoff_test: FAIL verify-window graph guard predicate mismatch!\n");
            return 1;
        }
        std::printf("[PASS] Verify-window graph guard verified (partial-VRAM eager, full-VRAM & switch-off graphed)\n");
    }
#else
    std::fprintf(stderr, "q4_specmoeoff_test: FAIL Q4_SPECMOEOFF_HAS_WIN_GRAPH_GUARD missing (tree_req captures PCIe UVA graph on round 2)\n");
    return 1;
#endif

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
