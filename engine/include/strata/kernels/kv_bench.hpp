#pragma once

#include "strata/kernels/kv_stream.hpp"

#include <cstdlib>

namespace strata::kernels {

// Benchmarks take deltas between idle points. Counters belong to a physical
// layer and slot, and survive request resets and conversation restores.
inline bool kv_bench_enabled() {
#if defined(STRATA_HAS_KV_EXT)
    static const bool enabled = [] {
        const char* s = std::getenv("STRATA_KV_BENCH");
        return s && s[0] == '1' && !s[1];
    }();
    return enabled;
#else
    return false;
#endif
}

#if defined(STRATA_HAS_KV_EXT)
struct KvBenchCounters {
    uint64_t reads = 0, misses = 0, bytes = 0, evictions = 0, overflow = 0, fallback = 0;
};
bool kv_bench_accumulate(const KvStreamMap& map, uint64_t block_bytes, KvBenchCounters& total);
void kv_bench_reset_map(const KvStreamMap& map, void* stream);
#endif

// Initial allocation always calls kv_stream_reset to clear the entire map.
inline void kv_stream_invalidate(const KvStreamMap& map, void* stream) {
#if defined(STRATA_HAS_KV_EXT)
    if (kv_bench_enabled()) return kv_bench_reset_map(map, stream);
#endif
    kv_stream_reset(map, stream);
}

} // namespace strata::kernels
