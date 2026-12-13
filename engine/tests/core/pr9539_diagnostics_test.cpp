#include "strata/core/pr9539_diagnostics.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const bool expect_enabled = std::strcmp(argv[1], "on") == 0;
    if (!expect_enabled && std::strcmp(argv[1], "off") != 0) return 2;

    using namespace strata::core::pr9539_diag;
    if (enabled() != expect_enabled) {
        std::fprintf(stderr, "diagnostics enabled state did not match test mode\n");
        return 1;
    }

    note_zero_copy_combine(3);
    note_adaptive_fetch_admission();
    note_dma_submission(5, 2);

    const uint64_t zc_batches = counters.zero_copy_combine_batches.load(std::memory_order_relaxed);
    const uint64_t zc_tokens = counters.zero_copy_combine_tokens.load(std::memory_order_relaxed);
    const uint64_t admissions = counters.adaptive_fetch_admissions.load(std::memory_order_relaxed);
    const uint64_t dma = counters.dma_blobs_submitted.load(std::memory_order_relaxed);
    const uint64_t dst2 = counters.adaptive_dst2_blobs_submitted.load(std::memory_order_relaxed);

    const uint64_t scale = expect_enabled ? 1 : 0;
    if (zc_batches != scale || zc_tokens != 3 * scale || admissions != scale ||
        dma != 5 * scale || dst2 != 2 * scale) {
        std::fprintf(stderr, "unexpected counters: zc_batches=%llu zc_tokens=%llu admissions=%llu dma=%llu dst2=%llu\n",
                     (unsigned long long)zc_batches, (unsigned long long)zc_tokens,
                     (unsigned long long)admissions, (unsigned long long)dma, (unsigned long long)dst2);
        return 1;
    }
    return 0;
}
