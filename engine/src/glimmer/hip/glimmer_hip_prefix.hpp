#pragma once

#include <algorithm>

namespace strata::glimmer::hip_prefix {

// A short tail would switch from BF16 prefill to quantized verify (<=64 rows)
// and possibly from WMMA attention to split KV (<=16). Keep the same dispatch
// as a fresh prompt, including the four-query tile origin for sliding attention.
inline int resume(int matched, int previous_prompt, int prompt, int cap, bool direct = false) noexcept {
    const int end = std::min(matched, previous_prompt);
    const int base = end / cap * cap;
    const int span = std::min(cap, prompt - base);
    constexpr int wide = 65;
    if (direct && span >= wide && previous_prompt - base >= wide) {
        // Keep complete attention groups only. A shorter tail still needs
        // sixteen rows for the prefill attention kernel.
        return base + std::min(end - base, span - 16) / 4 * 4;
    }
    if (direct && span > 16 && span < wide && previous_prompt - base > 16 &&
        previous_prompt - base < wide) {
        // Both chunks use the non-split quantised prefill path.
        return base + std::min(end - base, span - 17) / 4 * 4;
    }
    if (span < wide || previous_prompt - base < wide) return base;
    const int keep = std::min(end - base, span - wide);
    return base + keep / 4 * 4;
}

// Stop the first partial chunk at the original boundary. Otherwise the final
// chunk can still pick a different projection kernel.
inline int next_chunk(int off, int prompt, int cap) noexcept {
    return std::min(cap - off % cap, prompt - off);
}

} // namespace strata::glimmer::hip_prefix
