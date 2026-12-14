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
    note_adaptive_file_pin(4096);
    note_adaptive_file_pin_dma_blob();
    note_adaptive_file_unpin();

    const uint64_t zc_batches = counters.zero_copy_combine_batches.load(std::memory_order_relaxed);
    const uint64_t zc_tokens = counters.zero_copy_combine_tokens.load(std::memory_order_relaxed);
    const uint64_t admissions = counters.adaptive_fetch_admissions.load(std::memory_order_relaxed);
    const uint64_t dma = counters.dma_blobs_submitted.load(std::memory_order_relaxed);
    const uint64_t dst2 = counters.adaptive_dst2_blobs_submitted.load(std::memory_order_relaxed);
    const uint64_t pin_layers = counters.adaptive_file_pin_layers.load(std::memory_order_relaxed);
    const uint64_t pin_bytes = counters.adaptive_file_pin_bytes.load(std::memory_order_relaxed);
    const uint64_t pin_dma = counters.adaptive_file_pin_dma_blobs.load(std::memory_order_relaxed);
    const uint64_t unpins = counters.adaptive_file_unpins.load(std::memory_order_relaxed);

    const uint64_t scale = expect_enabled ? 1 : 0;
    if (zc_batches != scale || zc_tokens != 3 * scale || admissions != scale ||
        dma != 5 * scale || dst2 != 2 * scale || pin_layers != scale || pin_bytes != 4096 * scale ||
        pin_dma != scale || unpins != scale) {
        std::fprintf(stderr, "unexpected counters: zc_batches=%llu zc_tokens=%llu admissions=%llu dma=%llu dst2=%llu "
                     "pin_layers=%llu pin_bytes=%llu pin_dma=%llu unpins=%llu\n",
                     (unsigned long long)zc_batches, (unsigned long long)zc_tokens,
                     (unsigned long long)admissions, (unsigned long long)dma, (unsigned long long)dst2, (unsigned long long)pin_layers,
                     (unsigned long long)pin_bytes, (unsigned long long)pin_dma, (unsigned long long)unpins);
        return 1;
    }
    return 0;
}
