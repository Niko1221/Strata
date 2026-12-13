// PR #9539 opt-in route diagnostics. No counters are touched unless STRATA_PR9539_DIAG=1.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::core::pr9539_diag {

struct Counters {
    std::atomic<uint64_t> zero_copy_combine_batches{0};
    std::atomic<uint64_t> zero_copy_combine_tokens{0};
    std::atomic<uint64_t> adaptive_fetch_admissions{0};
    std::atomic<uint64_t> dma_blobs_submitted{0};
    std::atomic<uint64_t> adaptive_dst2_blobs_submitted{0};
};

inline Counters counters;

inline bool enabled() {
    static const bool on = [] {
        const char* value = std::getenv("STRATA_PR9539_DIAG");
        return value != nullptr && std::atoi(value) != 0;
    }();
    return on;
}

inline void note_zero_copy_combine(uint64_t tokens) {
    if (!enabled()) return;
    counters.zero_copy_combine_batches.fetch_add(1, std::memory_order_relaxed);
    counters.zero_copy_combine_tokens.fetch_add(tokens, std::memory_order_relaxed);
}

inline void note_adaptive_fetch_admission() {
    if (enabled()) counters.adaptive_fetch_admissions.fetch_add(1, std::memory_order_relaxed);
}

inline void note_dma_submission(uint64_t blobs, uint64_t dst2_blobs) {
    if (!enabled()) return;
    counters.dma_blobs_submitted.fetch_add(blobs, std::memory_order_relaxed);
    counters.adaptive_dst2_blobs_submitted.fetch_add(dst2_blobs, std::memory_order_relaxed);
}

struct Reporter {
    ~Reporter() {
        if (!enabled()) return;
        std::fprintf(stderr,
            "strata PR9539 diagnostics: zero_copy_combine_batches=%llu zero_copy_combine_tokens=%llu "
            "adaptive_fetch_admissions=%llu dma_blobs_submitted=%llu adaptive_dst2_blobs_submitted=%llu\n",
            (unsigned long long)counters.zero_copy_combine_batches.load(std::memory_order_relaxed),
            (unsigned long long)counters.zero_copy_combine_tokens.load(std::memory_order_relaxed),
            (unsigned long long)counters.adaptive_fetch_admissions.load(std::memory_order_relaxed),
            (unsigned long long)counters.dma_blobs_submitted.load(std::memory_order_relaxed),
            (unsigned long long)counters.adaptive_dst2_blobs_submitted.load(std::memory_order_relaxed));
        std::fflush(stderr);
    }
};

inline Reporter reporter;

} // namespace strata::core::pr9539_diag
